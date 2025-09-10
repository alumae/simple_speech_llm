import argparse
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Tuple, Union

import librosa
import pandas as pd
import torch
from tqdm import tqdm

# --- Setup Logging ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- Helper for Phi4: Copied from training script ---
from transformers import StoppingCriteria, StoppingCriteriaList

class MultipleTokenBatchStoppingCriteria(StoppingCriteria):
    """Stopping criteria capable of receiving multiple stop-tokens and handling batched inputs."""
    def __init__(self, stop_tokens: torch.LongTensor, batch_size: int = 1) -> None:
        self.stop_tokens = stop_tokens
        self.max_stop_tokens = stop_tokens.shape[-1]
        self.stop_tokens_idx = torch.zeros(batch_size, dtype=torch.long, device=stop_tokens.device)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        generated_inputs = torch.eq(input_ids[:, -self.max_stop_tokens:].unsqueeze(1), self.stop_tokens)
        equal_generated_inputs = torch.all(generated_inputs, dim=2)
        sequence_idx = torch.any(equal_generated_inputs, dim=1)
        sequence_set_mask = self.stop_tokens_idx == 0
        self.stop_tokens_idx[sequence_idx & sequence_set_mask] = input_ids.shape[-1]
        return torch.all(self.stop_tokens_idx)


# --- Abstract Base Class for ASR Models ---

class ASRModel(ABC):
    """Abstract base class for a generic ASR model."""
    def __init__(self, model_path: str, device: str, **kwargs):
        self.model_path = model_path
        self.device = torch.device(device)
        self.model = None
        self.kwargs = kwargs
        self.sample_rate = 16000

    @abstractmethod
    def load_model(self):
        """Loads the model and any necessary processors into memory."""
        pass

    @abstractmethod
    def transcribe_segment(self, audio_segment: torch.Tensor) -> str:
        """Transcribes a single audio segment tensor."""
        pass

# --- Concrete Model Implementations ---

class Gemma3nModel(ASRModel):
    """ASR implementation for Gemma-3n models."""
    def __init__(self, model_path: str, device: str, **kwargs):
        super().__init__(model_path, device, **kwargs)
        self.processor = None
        self.prompt_text = self.kwargs.get("transcription_prompt", "Transcribe the audio.")

    def load_model(self):
        logging.info(f"Loading Gemma-3n model from: {self.model_path}")
        from transformers import Gemma3nForConditionalGeneration, AutoProcessor
        
        self.processor = AutoProcessor.from_pretrained(self.model_path)
        self.model = Gemma3nForConditionalGeneration.from_pretrained(
            self.model_path,
            device_map="auto", # Recommended for large models
            torch_dtype=torch.bfloat16
        )
        self.sample_rate = 16000 # Gemma-3n requires 16kHz
        logging.info("Gemma-3n model loaded successfully.")

    @torch.inference_mode()
    def transcribe_segment(self, audio_segment: torch.Tensor) -> str:
        # Gemma-3n expects audio as a numpy array
        audio_array = audio_segment.cpu().numpy()
        
        messages = [
            {"role": "system", "content": [{"type": "text", "text": ""}]},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": self.prompt_text},
                    {"type": "audio", "audio": audio_array},
                ]
            }
        ]
        
        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device, dtype=torch.bfloat16)

        input_len = inputs["input_ids"].shape[-1]
        
        generation = self.model.generate(**inputs, max_new_tokens=256, do_sample=False)
        generation = generation[0][input_len:]
        
        decoded = self.processor.decode(generation, skip_special_tokens=True)
        return decoded.strip()


class Phi4Model(ASRModel):
    """ASR implementation for Phi-4-multimodal models."""
    def __init__(self, model_path: str, device: str, **kwargs):
        super().__init__(model_path, device, **kwargs)
        self.processor = None
        self.prompt = None
        self.prompt_text = self.kwargs.get("transcription_prompt", "Transcribe the audio.")

    def load_model(self):
        logging.info(f"Loading Phi-4 model from: {self.model_path}")
        from transformers import AutoModelForCausalLM, AutoProcessor

        use_flash_attention = self.kwargs.get("use_flash_attention", False)
        torch_dtype = torch.bfloat16 if use_flash_attention else torch.float32
        attn_implementation = 'flash_attention_2' if use_flash_attention else 'sdpa'
        
        self.processor = AutoProcessor.from_pretrained(self.model_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            torch_dtype=torch_dtype,
            trust_remote_code=True,
            attn_implementation=attn_implementation,
        ).to(self.device)
        
        user_message = {'role': 'user', 'content': f'<|audio_1|>\n{self.prompt_text}'}
        self.prompt = self.processor.tokenizer.apply_chat_template(
            [user_message], tokenize=False, add_generation_prompt=True
        )
        self.sample_rate = self.processor.feature_extractor.sampling_rate
        logging.info("Phi-4 model loaded successfully.")

    @torch.no_grad()
    def transcribe_segment(self, audio_segment: torch.Tensor) -> str:
        audio_array = audio_segment.cpu().numpy()

        inputs = self.processor(
            text=self.prompt,
            audios=[(audio_array, self.sample_rate)],
            return_tensors='pt'
        ).to(self.device)

        generated_ids = self.model.generate(
            **inputs,
            eos_token_id=self.processor.tokenizer.eos_token_id,
            max_new_tokens=256,
            num_logits_to_keep=0            
        )
        
        input_len = inputs["input_ids"].shape[1]
        result_tokens = generated_ids[0][input_len:]
        
        transcription = self.processor.decode(
            result_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
        ).strip()
        
        return transcription

class SeamlessModel(ASRModel):
    """ASR implementation for Seamless M4T models."""
    def load_model(self):
        logging.info(f"Loading Seamless model from: {self.model_path}")
        from seamless_communication.inference import Translator, Modality
        
        self.model = Translator(
            model_name_or_card=self.model_path,
            vocoder_name_or_card="vocoder_v2",
            device=self.device,
            dtype=torch.float16,
            apply_mintox=False,
            input_modality=Modality.SPEECH,
            output_modality=Modality.TEXT
        )
        if self.kwargs.get("load_checkpoint"):
            logging.info(f"Loading custom checkpoint from: {self.kwargs['load_checkpoint']}")
            state_dict = torch.load(self.kwargs['load_checkpoint'], map_location=self.device)["model"]
            self.model.model.load_state_dict(state_dict, strict=False)
        logging.info("Seamless model loaded successfully.")

    def transcribe_segment(self, audio_segment: torch.Tensor) -> str:
        src_lang = self.kwargs.get("src_lang", "eng")
        tgt_lang = self.kwargs.get("tgt_lang", "eng")
        out_texts, _ = self.model.predict(
            input=audio_segment, task_str="S2TT", src_lang=src_lang, tgt_lang=tgt_lang
        )
        return str(out_texts[0])

class ESPNetModel(ASRModel):
    """ASR implementation for ESPNet models."""
    def load_model(self):
        logging.info(f"Loading ESPnet model from: {self.model_path}")
        from espnet2.bin.s2t_inference import Speech2Text

        src_lang = self.kwargs.get("src_lang", "eng")
        tgt_lang = self.kwargs.get("tgt_lang", "eng")

        if Path(self.model_path).exists():
            model_config_file = Path(self.model_path).parent / "config.yaml"
            self.model = Speech2Text(
                model_config_file, self.model_path, device=str(self.device),
                lang_sym=f"<{src_lang}>", task_sym=f"<st_{tgt_lang}>",
                beam_size=1, ctc_weight=0.0, maxlenratio=0.0,
            )
        else:
            self.model = Speech2Text.from_pretrained(
                model_tag=self.model_path, device=str(self.device),
                beam_size=1, ctc_weight=0.0, maxlenratio=0.0,
                lang_sym=f"<{src_lang}>", task_sym=f"<st_{tgt_lang}>",
            )
        logging.info("ESPNet model loaded successfully.")

    def transcribe_segment(self, audio_segment: torch.Tensor) -> str:
        self.model.maxlenratio = -min(300, int((len(audio_segment) / self.sample_rate) * 10))
        utts = self.model.decode_long(
            audio_segment, condition_on_prev_text=False,
            init_text="", end_time_threshold="<29.00>"
        )
        return " ".join([utt[2] for utt in utts])


# --- Our Speech-to-LLM Model Wrapper (lazy import) ---
class SpeechLLMModel(ASRModel):
    """ASR implementation that wraps our SpeechToLLMModel for inference.

    Loads a trained SpeechToLLMModel from a directory created via
    SpeechToLLMModel.save_pretrained(). Import is done lazily inside load_model
    so this dependency is only required when this model type is requested.
    """
    def __init__(self, model_path: str, device: str, **kwargs):
        super().__init__(model_path, device, **kwargs)
        self.prompt_text = self.kwargs.get("transcription_prompt", "Transcribe this speech to text:")

    def load_model(self):
        logging.info(f"Loading SpeechToLLMModel from: {self.model_path}")
        # Lazy import to avoid pulling dependencies unless requested
        from train_speech_llm import SpeechToLLMModel, SpeechToLLMConfig

        # Load config and optionally override the prompt
        try:
            cfg = SpeechToLLMConfig.from_pretrained(self.model_path)
        except Exception:
            # Fallback: construct minimal config if not a pretrained dir
            cfg = SpeechToLLMConfig(model_name_or_path=self.model_path)
        if self.prompt_text:
            cfg.prompt = self.prompt_text

        self.model = SpeechToLLMModel.from_pretrained(self.model_path, config=cfg).to(self.device)
        # The internal speech encoder operates at 16 kHz
        self.sample_rate = 16000
        logging.info("SpeechToLLMModel loaded successfully.")

    @torch.no_grad()
    def transcribe_segment(self, audio_segment: torch.Tensor) -> str:
        if audio_segment.dim() == 0:
            return ""
        wav = audio_segment.float().unsqueeze(0)  # [1, T]
        lengths = torch.tensor([wav.shape[1]], dtype=torch.long, device=wav.device)
        results = self.model.generate_from_audio(
            wav=wav.to(self.device),
            lengths=lengths,
            prompt=self.prompt_text,
            max_new_tokens=256,
            do_sample=False,
        )
        return results[0] if results else ""

# --- Model Registry ---
MODEL_REGISTRY: Dict[str, ASRModel] = {
    "gemma3n": Gemma3nModel,
    "phi4": Phi4Model,
    "seamless": SeamlessModel,
    "espnet": ESPNetModel,
    "speech_llm": SpeechLLMModel,
}


def construct_segments(
    rttm_path: str,
    max_len: float = 30.0,
    max_silence: float = 3.0,
) -> Union[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """
    Parse an RTTM diarization file and return merged segments as a pandas DataFrame
    with columns ['start', 'end'].

    Rules:
      - Work per file-id in RTTM.
      - Sort by start time; ignore speakers (merge across all speakers).
      - Merge adjacent segments if the inter-segment gap < `max_silence`
        *and* the merged duration would be ≤ `max_len`.
      - If adding a segment would push duration over `max_len`, flush current
        merged chunk and start a new one at that segment.
      - Never split inside an original segment. If a single segment exceeds
        `max_len`, keep it as-is.

    Returns:
      - Single file-id -> DataFrame(['start', 'end'])
      - Multiple file-ids -> dict[file_id] = DataFrame(['start', 'end'])
    """
    # --- Parse RTTM into per-file simple (start, end) lists ---
    per_file: Dict[str, List[Tuple[float, float]]] = {}
    with open(rttm_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if parts[0].upper() != "SPEAKER" or len(parts) < 5:
                continue
            fid = parts[1]
            try:
                tbeg = float(parts[3])
                tdur = float(parts[4])
            except ValueError:
                continue
            if tdur <= 0:
                continue
            per_file.setdefault(fid, []).append((tbeg, tbeg + tdur))

    if not per_file:
        return pd.DataFrame(columns=["start", "end"])

    # --- Merge helper (respecting original boundaries) ---
    def merge_segments(segments: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        if not segments:
            return []
        segs = sorted(segments, key=lambda x: (x[0], x[1]))
        merged: List[Tuple[float, float]] = []

        cur_start, cur_end = segs[0]

        for s, e in segs[1:]:
            # Treat overlaps as zero gap
            gap = max(0.0, s - cur_end)

            if gap >= max_silence:
                # Long pause: flush current
                merged.append((cur_start, cur_end))
                cur_start, cur_end = s, e
                continue

            # Small/zero gap: attempt to merge if it won't exceed max_len
            new_start = cur_start
            new_end = max(cur_end, e)
            if (new_end - new_start) <= max_len:
                cur_end = new_end
            else:
                # Would exceed cap -> flush current, start new at this segment
                merged.append((cur_start, cur_end))
                cur_start, cur_end = s, e

        merged.append((cur_start, cur_end))

        # Clean and ensure valid intervals
        return [(float(max(0.0, s)), float(max(s, e))) for s, e in merged if e > s]

    # --- Build outputs per file-id ---
    out: Dict[str, pd.DataFrame] = {
        fid: pd.DataFrame(merge_segments(segs), columns=["start", "end"])
        for fid, segs in per_file.items()
    }

    return next(iter(out.values())) if len(out) == 1 else out

# --- Main Execution ---

def get_args():
    parser = argparse.ArgumentParser(description="Decode long audio file using various ASR models.")
    # Model selection
    parser.add_argument("--model-type", type=str, required=True, choices=MODEL_REGISTRY.keys(),
                        help="Type of the model to use.")
    parser.add_argument("model", type=str, help="Path or name of the pretrained model.")
    # Input/Output
    parser.add_argument("audio_file", type=Path, help="Path to the input audio file.")
    parser.add_argument("rttm_file", type=Path, help="Path to the RTTM file for diarization.")
    parser.add_argument("output_file", type=Path, help="Path to save the transcribed text.")
    # General options
    parser.add_argument("--device", type=str, default="cuda", help="Device to run inference on (e.g., 'cuda', 'cpu').")
    
    # Prompting models (Gemma/Phi)
    parser.add_argument("--transcription-prompt", type=str, default="Transcribe the audio.",
                        help="The text prompt to use for transcription for models like Gemma-3n or Phi-4.")
    # Seamless/ESPNet specific
    parser.add_argument("--src-lang", type=str, default="est", help="Source language (for Seamless/ESPNet).")
    parser.add_argument("--tgt-lang", type=str, default="eng", help="Target language (for Seamless/ESPNet).")
    parser.add_argument("--load-checkpoint", type=str, default=None, help="Path to a custom checkpoint (for Seamless).")
    # Phi-4 specific
    parser.add_argument("--use-flash-attention", action='store_true', help="Use Flash Attention 2 (for Phi-4).")
    
    return parser.parse_args()

def main():
    args = get_args()

    # Select the model class from the registry
    model_class = MODEL_REGISTRY.get(args.model_type)
    if not model_class:
        raise ValueError(f"Unknown model type: {args.model_type}")
    
    # Instantiate the model with its specific arguments
    asr_model = model_class(
        model_path=args.model,
        device=args.device,
        src_lang=args.src_lang,
        tgt_lang=args.tgt_lang,
        load_checkpoint=args.load_checkpoint,
        use_flash_attention=args.use_flash_attention,
        transcription_prompt=args.transcription_prompt
    )
    
    # Load model into memory
    asr_model.load_model()
    
    # Load audio file, ensuring it matches the model's expected sample rate
    logging.info(f"Loading audio from: {args.audio_file}")
    audio, rate = librosa.load(args.audio_file, sr=asr_model.sample_rate)
    
    # Process RTTM file to get diarized segments
    logging.info(f"Constructing segments from: {args.rttm_file}")
    diarized_segments = construct_segments(args.rttm_file)
    if diarized_segments.empty:
        logging.warning("RTTM file resulted in no segments to process. Exiting.")
        return

    # Process each segment and write to output
    logging.info(f"Starting transcription, writing to {args.output_file}")
    with open(args.output_file, "w", encoding="utf-8") as f:
        for _, row in tqdm(diarized_segments.iterrows(), total=len(diarized_segments), desc="Transcribing"):
            start_sample = int(row["start"] * asr_model.sample_rate)
            end_sample = int(row["end"] * asr_model.sample_rate)
            
            audio_segment = torch.from_numpy(audio[start_sample:end_sample]).to(asr_model.device)
            
            transcription = asr_model.transcribe_segment(audio_segment)
            
            # You might want to format the output with speaker and timestamp info
            output_line = f"{row['start']:.2f}\t{row['end']:.2f}\t{transcription}"
            logging.info(output_line)
            
            print(transcription, file=f, flush=True)
            
    logging.info("Transcription complete.")


if __name__ == "__main__":
    main()
