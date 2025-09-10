import os
from typing import List, Tuple, Optional
from dataclasses import dataclass, field

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import logging
import shutil

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

import accelerate
from accelerate import Accelerator
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    TrainerCallback,
    HfArgumentParser,
    PreTrainedModel,
    PretrainedConfig,
)

from data import KaldiSpeechDataset
from qformer_projector import EncoderProjectorLinear, SegmentLevelQFormer
from speech_encoder import ZipformerEncoderWrapper
import evaluate

def seed_everything(seed: int = 42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

@dataclass
class ModelArguments:
    zipformer_encoder_path: str = field(
        metadata={"help": "Path to the JIT-compiled Zipformer ASR model (e.g., jit_script.pt)."}
    )
    model_name_or_path: str = field(
        default="meta-llama/Llama-3.2-1B-Instruct",
        metadata={"help": "Hugging Face model identifier for the Llama 3 decoder."}
    )
    start_of_speech_token: str = field(
        default="<|begin_of_text|>",
        metadata={"help": "Token used to mark the start of speech."}
    )
    end_of_speech_token: str = field(
        default="<|end_of_text|>",
        metadata={"help": "Token used to mark the end of speech."}
    )
    time_reduction_stride: int = field(default=5, metadata={"help": "Downsampling factor before Q-Former."})
    projector_type: str = field(default="linear", metadata={"help": "Projection layer type: 'qformer' or 'linear'."})
    llm_train_mode: str = field(
        default="lora",
        metadata={
            "help": "LLM training mode: 'none' (freeze), 'lora' (adapter), or 'full' (all LLM params)."
        },
    )
    lora_r: int = field(default=8, metadata={"help": "LoRA rank."})
    lora_alpha: int = field(default=16, metadata={"help": "LoRA alpha."})
    lora_dropout: float = field(default=0.05, metadata={"help": "LoRA dropout."})
    lora_target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "v_proj"],
        metadata={"help": "Modules to apply LoRA to."}
    )
    qformer_layers: int = field(default=2, metadata={"help": "Number of Q-Former layers."})
    query_len: int = field(default=1, metadata={"help": "Q-Former query length."})
    finetune_start_step: int = field(
        default=-1,
        metadata={"help": "Iteration to enable LLM finetuning; -1 enables immediately."},
    )
    llm_grad_ckpt: bool = field(default=False, metadata={"help": "Enable gradient checkpointing on LLM."})
    projector_padding: int = field(default=0, metadata={"help": "Context frames on both sides for linear projector windows."})


@dataclass
class DataArguments:
    train_wav_scp: str = field(metadata={"help": "Path to Kaldi-style wav.scp for training."})
    train_text: str = field(metadata={"help": "Training word alignments or transcripts (utt text)."})
    eval_wav_scp: Optional[str] = field(default=None, metadata={"help": "Optional eval wav.scp."})
    eval_text: Optional[str] = field(default=None, metadata={"help": "Optional eval transcripts."})
    max_train_samples: Optional[int] = field(default=None, metadata={"help": "Truncate train examples for debugging."})
    max_eval_samples: Optional[int] = field(default=None, metadata={"help": "Truncate eval examples for debugging."})

class AttrDict:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)




def pad_sequence(seqs: List[torch.Tensor], pad_value: float = 0.0) -> Tuple[torch.Tensor, torch.Tensor]:
    lengths = torch.tensor([s.numel() for s in seqs], dtype=torch.long)
    max_len = int(lengths.max().item()) if len(seqs) > 0 else 0
    if max_len == 0:
        return torch.zeros(0, 0), torch.zeros(0, dtype=torch.long)
    out = torch.full((len(seqs), max_len), pad_value, dtype=seqs[0].dtype)
    for i, s in enumerate(seqs):
        out[i, : s.numel()] = s
    return out, lengths


def build_single_prompt_with_speech(
    tokenizer,
    llm,
    prompt: str,
    start_token: str,
    end_token: str,
    speech_embed_i: torch.Tensor,
    q_len: int,
    *,
    assistant_text: Optional[str] = None,
    add_generation_prompt: bool = False,
):
    device = speech_embed_i.device
    embed_layer = llm.get_input_embeddings()
    if speech_embed_i.dim() == 2:
        speech_embed_i = speech_embed_i.unsqueeze(0)
    dummy_speech_tokens = (q_len + 1) * start_token + end_token
    user_text = f"{prompt}{dummy_speech_tokens}".strip()
    messages = [{"role": "user", "content": user_text}]
    if assistant_text is not None:
        messages.append({"role": "assistant", "content": assistant_text})
    ids_list = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=add_generation_prompt, return_tensors=None
    )
    full_ids = torch.tensor(ids_list, dtype=torch.long, device=device)
    start_id = tokenizer.convert_tokens_to_ids(start_token)
    pos = (full_ids == start_id).nonzero(as_tuple=False).flatten()
    if pos.numel() == 0:
        raise RuntimeError("Start-of-speech token not found in prompt ids.")
    s_idx = int(pos[0].item())
    full_embeds = embed_layer(full_ids.unsqueeze(0)).clone()
    end_pos = s_idx + 1 + q_len
    if end_pos > full_embeds.size(1):
        raise RuntimeError("Insufficient placeholders in prompt to insert speech embeddings.")
    full_embeds[:, s_idx + 1 : end_pos, :] = speech_embed_i[:, :q_len, :]
    return full_embeds, full_ids, s_idx, end_pos



def build_inputs_and_labels(
    tokenizer,
    llm,
    prompts: List[str],
    start_token: str,
    end_token: str,
    speech_embeds: torch.Tensor,
    speech_lengths: torch.Tensor,
    transcripts: List[str],
):
    """
    Build inputs using tokenizer.apply_chat_template for instruction-tuned LLMs.
    Inserts speech embeddings between start/end speech tokens inside the user message.
    Labels are computed only over the assistant transcript tokens.
    """
    B, Q, D = speech_embeds.shape
    device = speech_embeds.device
    embed_layer = llm.get_input_embeddings()

    inputs_embeds_list = []
    labels_list = []

    for i in range(B):
        Q = int(speech_lengths[i].item())
        full_embeds, full_ids, s_idx, end_pos = build_single_prompt_with_speech(
            tokenizer,
            llm,
            prompts[i],
            start_token,
            end_token,
            speech_embeds[i : i + 1],
            Q,
            assistant_text=transcripts[i],
            add_generation_prompt=False,
        )

        a_start = end_pos + 2  # Assistant text starts after end_token+2
        
        # Labels supervise only assistant transcript tokens (positions unchanged)
        L_total = full_embeds.size(1)
        lab = torch.full((L_total,), -100, dtype=torch.long, device=device)
        lab[a_start : ] = full_ids[a_start : ]

        inputs_embeds_list.append(full_embeds)
        labels_list.append(lab)
        #breakpoint()

    max_len = max(t.size(1) for t in inputs_embeds_list)
    emb_dim = inputs_embeds_list[0].size(-1)
    padded_embeds = torch.zeros(B, max_len, emb_dim, device=device)
    padded_labels = torch.full((B, max_len), -100, dtype=torch.long, device=device)
    attention_mask = torch.zeros((B, max_len), dtype=torch.long, device=device)

    for i, (ie, lb) in enumerate(zip(inputs_embeds_list, labels_list)):
        L = ie.size(1)
        padded_embeds[i, :L] = ie[0]
        padded_labels[i, : lb.numel()] = lb
        attention_mask[i, :L] = 1
    #breakpoint()
    return padded_embeds, padded_labels, attention_mask


def ensure_tokens_exist(tokenizer, tokens: List[str]):
    vocab = tokenizer.get_vocab()
    missing = [t for t in tokens if t not in vocab]
    if missing:
        raise ValueError(
            f"Missing required tokens in tokenizer vocab: {missing}. Please choose existing tokens."
        )


class SpeechToLLMConfig(PretrainedConfig):
    model_type = "speech_to_llm"

    def __init__(
        self,
        model_name_or_path: str = "meta-llama/Llama-3.2-1B-Instruct",
        zipformer_encoder_path: Optional[str] = None,
        start_of_speech_token: str = "<speech>",
        end_of_speech_token: str = "</speech>",
        time_reduction_stride: int = 5,
        projector_type: str = "qformer",
        projector_padding: int = 0,
        qformer_layers: int = 4,
        query_len: int = 64,
        llm_train_mode: str = "lora",
        lora_r: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.05,
        lora_target_modules: Optional[List[str]] = None,
        llm_grad_ckpt: bool = False,
        prompt: str = "Transcribe this Estonian speech to text:",
        finetune_start_step: int = -1,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.model_name_or_path = model_name_or_path
        self.zipformer_encoder_path = zipformer_encoder_path
        self.start_of_speech_token = start_of_speech_token
        self.end_of_speech_token = end_of_speech_token
        self.time_reduction_stride = int(time_reduction_stride)
        self.projector_type = str(projector_type)
        self.projector_padding = int(projector_padding)
        self.qformer_layers = int(qformer_layers)
        self.query_len = int(query_len)
        self.llm_train_mode = str(llm_train_mode)
        self.lora_r = int(lora_r)
        self.lora_alpha = float(lora_alpha)
        self.lora_dropout = float(lora_dropout)
        self.lora_target_modules = lora_target_modules or ["q_proj", "v_proj"]
        self.llm_grad_ckpt = bool(llm_grad_ckpt)
        self.prompt = prompt
        self.finetune_start_step = int(finetune_start_step)


class SpeechToLLMModel(PreTrainedModel):
    config_class = SpeechToLLMConfig

    def __init__(self, config: SpeechToLLMConfig,  **kwargs):
        super().__init__(config)
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_name_or_path, use_fast=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token


        self.llm = AutoModelForCausalLM.from_pretrained(config.model_name_or_path)
        if config.llm_grad_ckpt:
            self.llm.gradient_checkpointing_enable()

        # Resolve training mode
        mode = getattr(config, "llm_train_mode", "lora").lower()
        if mode not in {"none", "lora", "full"}:
            raise ValueError(f"Invalid llm_train_mode: {mode}")
        self.training_mode = mode
        self._finetune_start_step = getattr(config, "finetune_start_step", -1)

        # Apply initial freezing based on mode
        if mode in {"none", "lora"}:
            # Freeze base LLM weights
            for p in self.llm.parameters():
                p.requires_grad = False
        elif mode == "full":
            # In full mode we train all LLM params, unless start step defers
            if self._finetune_start_step is not None and self._finetune_start_step >= 0:
                for p in self.llm.parameters():
                    p.requires_grad = False

        # Ensure boundary tokens exist
        if self.tokenizer is None:
            raise ValueError("SpeechToLLMModel requires a tokenizer passed at init.")
        ensure_tokens_exist(self.tokenizer, [config.start_of_speech_token, config.end_of_speech_token])

        jit_model_full_path = ""
        if hasattr(config, "_name_or_path") and os.path.isdir(config._name_or_path):
            jit_model_full_path = os.path.join(config._name_or_path, config.zipformer_encoder_path)
        else:
            jit_model_full_path = config.zipformer_encoder_path

        # Build speech encoder and projector inside
        self.speech_encoder = ZipformerEncoderWrapper(jit_path=jit_model_full_path, device="cpu")
        
        if str(config.projector_type).lower() == "linear":
            
            self.projector = EncoderProjectorLinear(
                encoder_dim=self.speech_encoder.output_dim,
                llm_dim=self.llm.config.hidden_size,
                time_reduction_stride=self.downsample_factor,
                padding=config.projector_padding,
            )
        else:

            self.projector = SegmentLevelQFormer(
                in_feature_dim=self.speech_encoder.output_dim,
                num_queries=config.query_len,
                query_dim=self.speech_encoder.output_dim,
                num_layers=config.qformer_layers,
                num_heads=4,
                output_dim=self.llm.config.hidden_size,
                segment_length=self.downsample_factor)

        # Optional LoRA on LLM
        self.lora_on = (self.training_mode == "lora")
        if self.lora_on:
            from peft import LoraConfig, get_peft_model

            target_modules = [s.strip() for s in self.config.lora_target_modules if str(s).strip()]
            lora_cfg = LoraConfig(
                r=self.config.lora_r,
                lora_alpha=self.config.lora_alpha,
                lora_dropout=self.config.lora_dropout,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=target_modules,
            )
            self.llm = get_peft_model(self.llm, lora_cfg)
            # Optionally delay enabling LoRA grads
            if self._finetune_start_step is not None and self._finetune_start_step >= 0:
                for n, p in self.llm.named_parameters():
                    if "lora_" in n:
                        p.requires_grad = False
        self.post_init()

    def save_pretrained(
        self,
        save_directory: str,
        **kwargs,
    ):
        """
        Overrides the default `save_pretrained` to save the JIT model with a
        standardized name and update the config accordingly.
        """
        if not os.path.isdir(save_directory):
            os.makedirs(save_directory, exist_ok=True)

        # 1. Define the standardized filename for the JIT model.
        standard_jit_filename = "jit_audio_encoder.pt"
        destination_jit_path = os.path.join(save_directory, standard_jit_filename)

        # 2. Copy the original JIT file to the destination with the new standard name.
        source_jit_path = self.config.zipformer_encoder_path
        shutil.copyfile(source_jit_path, destination_jit_path)
        logging.info(f"Copied JIT model to a standardized path: {destination_jit_path}")

        # 3. Modify the config *in memory* before saving it.
        # This is the critical step to make `from_pretrained` work.
        original_filename = self.config.zipformer_encoder_path
        self.config.zipformer_encoder_path = standard_jit_filename

        try:
            # 4. Call the parent's `save_pretrained`. It will now save the
            # modified config (with the new standardized filename) to config.json.
            super().save_pretrained(save_directory, **kwargs)
        finally:
            # 5. (Good practice) Restore the in-memory config to its original state
            # to avoid side-effects if the model object is used further.
            self.config.zipformer_encoder_path = original_filename


    def tie_weights(self):
        self.llm.tie_weights()

    @property
    def prompt(self) -> str:
        return self.config.prompt

    @property
    def start_token(self) -> str:
        return self.config.start_of_speech_token

    @property
    def end_token(self) -> str:
        return self.config.end_of_speech_token

    @property
    def downsample_factor(self) -> int:
        return self.config.time_reduction_stride

    def enable_lora_grads(self):
        if not self.lora_on:
            return
        for n, p in self.llm.named_parameters():
            if "lora_" in n:
                p.requires_grad = True

    def enable_llm_grads(self):
        # Unfreeze all LLM parameters (used for 'full' mode deferral)
        for p in self.llm.parameters():
            p.requires_grad = True

    def _build_prompt_ids(
        self,
        prompt: str,
        q_len: int,
        *,
        add_generation_prompt: bool,
        assistant_text: Optional[str] = None,
    ) -> torch.Tensor:
        """
        Build chat-formatted token ids for a single example using current
        training logic for dummy speech tokens: (Q+1)*start + end.
        If assistant_text is provided (train), include it; otherwise (infer)
        set add_generation_prompt=True to prime generation.
        Returns 1D tensor of token ids on model device.
        """
        tokenizer = self.tokenizer
        device = next(self.parameters()).device

        dummy_speech_tokens = (q_len + 1) * self.start_token + self.end_token
        user_text = f"{prompt}{dummy_speech_tokens}".strip()
        messages = [{"role": "user", "content": user_text}]
        if assistant_text is not None:
            messages.append({"role": "assistant", "content": assistant_text})
        ids = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=add_generation_prompt,
            return_tensors=None,
        )
        return torch.tensor(ids, dtype=torch.long, device=device)

    @torch.no_grad()
    def generate_from_audio(
        self,
        wav: torch.Tensor,
        lengths: torch.Tensor,
        prompt: Optional[str] = None,
        max_new_tokens: int = 128,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_p: float = 0.9,
    ) -> List[str]:
        """
        Generate assistant responses given raw audio and an optional prompt.
        Builds user message with repeated start/end placeholders and replaces
        placeholder embeddings at first start+1..start+Q with speech embeddings.
        """
        self.eval()
        device = next(self.parameters()).device
        wav = wav.to(device)
        lengths = lengths.to(device)

        feats, feat_lengths = self.speech_encoder(wav, lengths)
        speech_embeddings, speech_lengths = self.projector(feats, feat_lengths)

        B, Qmax, D = speech_embeddings.shape

        prompts = [prompt or self.prompt] * B
        


        # Build prompt embeddings per sample and pad
        per_embeds = []
        for i in range(B):
            Q_i = int(speech_lengths[i].item())
            prom_emb, _, _, _ = build_single_prompt_with_speech(
                self.tokenizer,
                self.llm,
                prompts[i],
                self.start_token,
                self.end_token,
                speech_embeddings[i : i + 1],
                Q_i,
                assistant_text=None,
                add_generation_prompt=True,
            )
            per_embeds.append(prom_emb)

        max_len = max(pe.size(1) for pe in per_embeds)
        inputs_embeds = torch.zeros(B, max_len, D, device=device)
        attention_mask = torch.zeros(B, max_len, dtype=torch.long, device=device)
        for i, pe in enumerate(per_embeds):
            L = pe.size(1)
            inputs_embeds[i, :L] = pe[0]
            attention_mask[i, :L] = 1

        gen_out = self.llm.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            no_repeat_ngram_size=3,
            return_dict_in_generate=False,
        )
        #breakpoint()
        results = []
        for i in range(gen_out.size(0)):
            results.append(self.tokenizer.decode(gen_out[0], skip_special_tokens=True).strip())
        return results

    def forward(self, wav, lengths, sampling_rate, texts, return_dict=True):
        feats, feat_lengths = self.speech_encoder(wav, lengths)
        # Projector returns (features, speech_lengths). Linear handles downsampling internally.
        speech_embeddings, lengths_in = self.projector(feats, feat_lengths)
        prompts = [self.prompt] * wav.size(0)
        inputs_embeds, labels, attention_mask = build_inputs_and_labels(
            self.tokenizer,
            self.llm,
            prompts,
            self.start_token,
            self.end_token,
            speech_embeddings,
            lengths_in,
            texts,
        )
        outputs = self.llm(inputs_embeds=inputs_embeds, attention_mask=attention_mask, labels=labels, return_dict=True)
        #return {"loss": outputs.loss, "logits": outputs.logits}
        return outputs


class LLMFinetuneEnableCallback(TrainerCallback):
    def __init__(self, start_step: int):
        self.start_step = start_step
        self.enabled = start_step < 0

    def on_step_begin(self, args, state, control, model=None, **kwargs):
        if self.enabled:
            return
        if state.global_step >= self.start_step:
            if hasattr(model, "training_mode"):
                if model.training_mode == "lora" and hasattr(model, "enable_lora_grads"):
                    model.enable_lora_grads()
                elif model.training_mode == "full" and hasattr(model, "enable_llm_grads"):
                    model.enable_llm_grads()
            self.enabled = True
        return


def enable_lora_grads(model: nn.Module):
    for n, p in model.named_parameters():
        if "lora_" in n:
            p.requires_grad = True


def main():
    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    seed_everything(getattr(training_args, "seed", 42))
    accelerator = Accelerator()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Data
    ds = KaldiSpeechDataset(
        data_args.train_wav_scp,
        data_args.train_text,
        max_size=data_args.max_train_samples,
    )

    def collate(examples):
        wavs = [torch.from_numpy(ex["audio"]) for ex in examples]
        srs = [ex["sampling_rate"] for ex in examples]
        # Ensure all same sampling rate within batch; use first
        sr = int(srs[0])
        wavs = [w.float() for w in wavs]
        wav_pad, lengths = pad_sequence(wavs, 0.0)
        texts = [ex["text"] for ex in examples]
        return {
            "wav": wav_pad,
            "lengths": lengths,
            "sampling_rate": sr,
            "texts": texts,
        }

    # Trainer handles batching via a data_collator

    # Tokenizer

    # Build config and model (model constructs LLM, encoder, projector internally)
    # Determine mode and start step
    effective_mode = (model_args.llm_train_mode or "").lower().strip()
    if effective_mode not in {"none", "lora", "full"}:
        raise ValueError(f"Invalid --llm_train_mode: {model_args.llm_train_mode}")

    start_step = model_args.finetune_start_step if model_args.finetune_start_step is not None else -1

    stl_config = SpeechToLLMConfig(
        model_name_or_path=model_args.model_name_or_path,
        zipformer_encoder_path=model_args.zipformer_encoder_path,
        start_of_speech_token=model_args.start_of_speech_token,
        end_of_speech_token=model_args.end_of_speech_token,
        time_reduction_stride=model_args.time_reduction_stride,
        projector_type=model_args.projector_type,
        projector_padding=model_args.projector_padding,
        qformer_layers=model_args.qformer_layers,
        query_len=model_args.query_len,
        llm_train_mode=effective_mode,
        lora_r=model_args.lora_r,
        lora_alpha=model_args.lora_alpha,
        lora_dropout=model_args.lora_dropout,
        lora_target_modules=model_args.lora_target_modules,
        llm_grad_ckpt=model_args.llm_grad_ckpt,
        prompt="Transcribe this Estonian speech to text:",
        finetune_start_step=start_step,
    )

    wrapper = SpeechToLLMModel(config=stl_config).to(device)

    def data_collator(examples):
        wavs = [torch.from_numpy(ex["audio"]) for ex in examples]
        srs = [ex["sampling_rate"] for ex in examples]
        sr = int(srs[0])
        wavs = [w.float() for w in wavs]
        wav_pad, lengths = pad_sequence(wavs, 0.0)
        texts = [ex["text"] for ex in examples]
        # Return CPU tensors; Trainer will move to device
        return {
            "wav": wav_pad,
            "lengths": lengths,
            "sampling_rate": sr,
            "texts": texts,
        }

    # Ensure Trainer sees our custom input keys
    training_args.remove_unused_columns = False
    if not hasattr(training_args, "logging_steps") or training_args.logging_steps is None:
        training_args.logging_steps = 50

    # Optional eval dataset
    eval_ds = None
    if data_args.eval_wav_scp and data_args.eval_text:
        eval_ds = KaldiSpeechDataset(
            data_args.eval_wav_scp,   
            data_args.eval_text,
            max_size=data_args.max_eval_samples,
        )
        # If evaluation_strategy not set, default to epoch when eval data present
        if getattr(training_args, "evaluation_strategy", "no") == "no":
            training_args.evaluation_strategy = "epoch"

    trainer = Trainer(
        model=wrapper,
        args=training_args,
        train_dataset=ds,
        eval_dataset=eval_ds,
        data_collator=data_collator,        
    )
    trainer.can_return_loss = True

    # Optionally enable LLM finetuning at a specific step (for lora/full)
    if effective_mode in {"lora", "full"} and start_step is not None and start_step >= 0:
        trainer.add_callback(LLMFinetuneEnableCallback(start_step))
    

    trainer.train()

    # Save final wrapper (contains projector, encoder, and LLM/LoRA adapters)
    trainer.save_model(training_args.output_dir)



if __name__ == "__main__":
    main()
