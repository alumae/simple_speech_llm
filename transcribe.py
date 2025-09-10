import argparse
import os
from typing import List

import torch

import torchaudio


from train_speech_llm import SpeechToLLMModel


def pad_sequence(seqs: List[torch.Tensor], pad_value: float = 0.0):
    lengths = torch.tensor([s.numel() for s in seqs], dtype=torch.long)
    max_len = int(lengths.max().item()) if len(seqs) > 0 else 0
    if max_len == 0:
        return torch.zeros(0, 0), torch.zeros(0, dtype=torch.long)
    out = torch.full((len(seqs), max_len), pad_value, dtype=seqs[0].dtype)
    for i, s in enumerate(seqs):
        out[i, : s.numel()] = s
    return out, lengths


def load_wav(path: str, target_sr: int = 16000) -> torch.Tensor:
    wav, sr = torchaudio.load(path)
    if wav.size(0) > 1:
        wav = wav.mean(dim=0, keepdim=True)
    wav = wav.squeeze(0)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
    return wav.float()


def main():
    parser = argparse.ArgumentParser(description="Transcribe WAV files with a pretrained SpeechToLLMModel")
    parser.add_argument("model", type=str, help="Path to pretrained model directory (save_pretrained output)")
    parser.add_argument("wavs", type=str, nargs="+", help="One or more WAV file paths")
    parser.add_argument("--prompt", type=str, default=None, help="Override default prompt for transcription")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--do_sample", action="store_true")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_p", type=float, default=0.9)

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SpeechToLLMModel.from_pretrained(args.model).to(device)
    model.eval()

    files = args.wavs
    for i in range(0, len(files), args.batch_size):
        batch_files = files[i : i + args.batch_size]
        wavs = [load_wav(p) for p in batch_files]
        wav_pad, lengths = pad_sequence(wavs, 0.0)

        with torch.no_grad():
            texts = model.generate_from_audio(
                wav_pad,
                lengths,
                prompt=args.prompt,
                max_new_tokens=args.max_new_tokens,
                do_sample=args.do_sample,
                temperature=args.temperature,
                top_p=args.top_p,
            )

        for path, text in zip(batch_files, texts):
            print(f"{os.path.basename(path)}\t{text}")


if __name__ == "__main__":
    main()

