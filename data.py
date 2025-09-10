import re
from torch.utils.data import Dataset
import torch
import torchaudio
import kaldiio
import numpy as np

class KaldiSpeechDataset(Dataset):
    def __init__(self, wav_scp_path, text_path, rank=0, world_size=1, max_size=None):
        """
        Dataset for Kaldi-style speech data.
        
        Args:
            processor: The processor for the model
            wav_scp_path: Path to wav.scp file (format: "uttid /path/to/audio.wav")
            text_path: Path to text file (format: "uttid transcript")
            split: "train" or "eval"
            rank: Current process rank for distributed training
            world_size: Total number of processes for distributed training
            max_size: Maximum number of samples to use
        """
        
        # Read wav.scp file
        self.wav_dict = {}
        with open(wav_scp_path, 'r') as f:
            for line in f:
                parts = line.strip().split(' ', 1)
                if len(parts) == 2:
                    utt_id, wav_path = parts
                    self.wav_dict[utt_id] = wav_path
        
        # Read text file
        self.text_dict = {}
        with open(text_path, 'r') as f:
            for line in f:
                parts = line.strip().split(' ', 1)
                if len(parts) == 2:
                    utt_id, transcript = parts
                    self.text_dict[utt_id] = transcript
        
        # Get common utterance IDs
        self.utt_ids = sorted(list(set(self.wav_dict.keys()) & set(self.text_dict.keys())))
        
        if max_size is not None:
            self.utt_ids = self.utt_ids[:max_size]
        
        # Shard for distributed training
        if world_size > 1:
            shard_size = len(self.utt_ids) // world_size
            start_idx = rank * shard_size
            end_idx = start_idx + shard_size if rank < world_size - 1 else len(self.utt_ids)
            self.utt_ids = self.utt_ids[start_idx:end_idx]
    
    def load_audio(self, path):
        """
        Load audio from either a regular audio file or Kaldi ark file
        """
        if re.match(".*\.ark:\d+$", path):
            sample_rate, wav = kaldiio.load_mat(path)
            wav = torch.from_numpy(wav)
        else:
            wav, sample_rate = torchaudio.load(path)
        return wav, sample_rate
    
    def __len__(self):
        return len(self.utt_ids)
    
    def __getitem__(self, idx):
        """
        Returns a dictionary with model-specific inputs for audio processing
        """
        utt_id = self.utt_ids[idx]
        
        # Read audio file using the appropriate loader
        audio_path = self.wav_dict[utt_id]
        wav, sampling_rate = self.load_audio(audio_path)
        
        # Convert to numpy array and ensure mono
        if wav.dim() > 1 and wav.size(0) > 1:  # Multi-channel
            audio_array = wav.mean(dim=0).numpy()
        else:
            audio_array = wav.squeeze().numpy()
        
        # Ensure float32 type
        audio_array = audio_array.astype(np.float32)
        
        # Get transcript: strip of whitespace and compress multiple spaces inside string
        transcript = self.text_dict[utt_id].strip()
        transcript = re.sub(r'\s+', ' ', transcript)
        
        
        return {
            'audio': audio_array,
            'text': transcript,
            'sampling_rate': sampling_rate,
            'utt_id': utt_id
        }
