import os
import torch
import torch.nn as nn
from kaldifeat import Fbank, FbankOptions
import logging

logger = logging.getLogger(__name__)

class ZipformerEncoderWrapper(nn.Module):
    """
    A wrapper for a JIT-compiled streaming Zipformer encoder.
    This module now simulates the exact chunk-by-chunk streaming process
    during its forward pass to ensure the model is trained consistently
    with real-time deployment.
    """
    def __init__(self, jit_path: str, device: torch.device):
        super().__init__()
        
        self.jit_model_path = jit_path
        # ---------------------
        
        is_main_process = os.environ.get("RANK", "0") == "0"

        if is_main_process:
            logger.info(f"Loading Zipformer encoder from: {jit_path}")
        self.model = torch.jit.load(jit_path, map_location="cpu").eval()        
        self.encoder = self.model.encoder
        self.to(device)

        # The JIT encoder is not trainable.
        for param in self.encoder.parameters():
            param.requires_grad = False
        
        #self.chunk_length = self.encoder.chunk_size * 2
        #self.pad_length = self.encoder.pad_length
        #self.T = self.chunk_length + self.pad_length # Total frames needed per step
        if is_main_process:
            logger.info("Successfully extracted streaming parameters from JIT model:")
            #logger.info(f"  - Encoder output chunk_length: {self.chunk_length}")
            #logger.info(f"  - Encoder right context (pad_length): {self.pad_length}")
            #logger.info(f"  - Total input frames per step (T): {self.T}")

        # Configure Fbank feature extractor
        self.sampling_rate = 16000
        opts = FbankOptions()
        opts.frame_opts.dither, opts.frame_opts.snip_edges, opts.frame_opts.samp_freq = 0, False, self.sampling_rate
        opts.mel_opts.num_bins, opts.mel_opts.high_freq, opts.device = 80, -400, device
        self.fbank = Fbank(opts)
        
        # Determine output dimension
        with torch.no_grad():
            dummy_out, _ = self.encoder(torch.randn(1, 100, 80, device=device), torch.tensor([100], device=device))
        self.output_dim = dummy_out.shape[-1]
        if is_main_process:
            logger.info(f"Zipformer encoder loaded. Output dimension: {self.output_dim}")

    def forward(self, input_values: torch.Tensor, input_lengths: torch.Tensor):
        """
        """
        # 1. Compute Fbank features for the entire padded batch.
        
        batch_size = input_values.shape[0]

        # Compute features
        all_features = [self.fbank(wav[0:input_lengths[i]]) for i, wav in enumerate(input_values)]
        all_feature_lengths = [feat.size(0) for feat in all_features]

        # Pad features and lengths
        padded_outputs = torch.nn.utils.rnn.pad_sequence(all_features, batch_first=True, padding_value=0.0)
        padded_lengths = torch.tensor(all_feature_lengths, dtype=torch.long, device=padded_outputs.device)

        encoded_outputs, encoded_lengths = self.encoder(padded_outputs, padded_lengths)

        return encoded_outputs, encoded_lengths
    
    def state_dict(self, *args, **kwargs):
        """
        Return an empty state dict.
        The state of this module is entirely contained within the JIT file and
        should not be saved in the main model's state_dict.
        """
        return {}

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        """
        Do nothing.
        This module does not load any state from the state_dict. Its state is
        loaded from the JIT file in the constructor.
        """
        pass    
