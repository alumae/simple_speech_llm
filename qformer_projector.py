import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Tuple, Optional


class EncoderProjectorLinear(nn.Module):
    """
    Projects encoder hidden states into LLM embedding space using a simple
    MLP applied on strided, optionally-overlapped time windows.

    - Windowing: builds windows of length `time_reduction_stride + 2*padding`
      with stride `time_reduction_stride`. Padding uses zeros at sequence
      boundaries so each output window has the same size. This provides
      left/right context (overlap) of `padding` frames on both sides.

    Inputs:
    - x: (B, T, encoder_dim)
    - lengths: (B,) valid frame counts
    Outputs:
    - (B, ceil(T/stride), llm_dim), ceil division applied per-sample on lengths
    """

    def __init__(self,
                 encoder_dim: int,
                 llm_dim: int,
                 time_reduction_stride: int = 5,
                 hidden_dim: int = 2048,
                 padding: int = 0):
        super().__init__()
        self.encoder_dim = int(encoder_dim)
        self.llm_dim = int(llm_dim)
        self.time_reduction_stride = int(time_reduction_stride)
        self.padding = int(padding)

        if self.time_reduction_stride <= 0:
            raise ValueError("time_reduction_stride must be >= 1")
        if self.padding < 0:
            raise ValueError("padding must be >= 0")

        window_size = self.time_reduction_stride + 2 * self.padding
        self.proj1 = nn.Linear(self.encoder_dim * window_size, hidden_dim)
        self.act = nn.SiLU()
        self.proj2 = nn.Linear(hidden_dim, self.llm_dim)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor):
        # x: (B, T, C)
        s = int(self.time_reduction_stride)
        p = int(self.padding)
        B, T, C = x.shape

        # Number of output windows (ceil division per-batch length)
        # We compute using the global T for tensor ops, and adjust lengths separately.
        N = (T + s - 1) // s

        # Total padding: left = p, right = p + r to align to N windows
        # Ensure unfold yields exactly N windows even if T is not multiple of s.
        r_extra = s * N - T  # 0..(s-1)

        if p > 0 or r_extra > 0:
            pad_left = p
            pad_right = p + r_extra
            # pad along time dimension using zeros; x is (B, T, C)
            left_zeros = x.new_zeros(B, pad_left, C)
            right_zeros = x.new_zeros(B, pad_right, C)
            x = torch.cat([left_zeros, x, right_zeros], dim=1)
            T = x.shape[1]

        # Build windows of size k with stride s
        k = s + 2 * p
        # x.unfold over time (dim=1) -> (B, N, k, C)
        windows = x.unfold(dimension=1, size=k, step=s)
        # Safety: some PyTorch versions return shape (B, N, k, C) already; ensure contiguous
        windows = windows.contiguous()
        # Flatten per-window features
        windows = windows.view(B, -1, k * C)

        # Project
        y = self.proj1(windows)
        y = self.act(y)
        y = self.proj2(y)

        # Per-sample new lengths (ceil division)
        new_lengths = (lengths + s - 1) // s
        return y, new_lengths
    

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        position = torch.arange(max_len).unsqueeze(1)  # (max_len, 1), long is fine
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)  # float32 by default
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)  # will move with module

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pe = self.pe[:x.size(1)].to(dtype=x.dtype, device=x.device)  # avoid dtype/device surprises
        x = x + pe
        return self.dropout(x)


class QFormer(nn.Module):
    def __init__(self, num_queries: int, query_dim: int, cross_attention_dim: int,
                 num_layers: int, num_heads: int, dim_feedforward: int = 2048,
                 dropout: float = 0.1):
        super().__init__()
        self.num_queries = num_queries
        self.query_dim = query_dim
        self.query_tokens = nn.Parameter(torch.randn(num_queries, query_dim))
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=query_dim, nhead=num_heads, dim_feedforward=dim_feedforward,
            dropout=dropout, activation='relu', batch_first=True
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.input_ln = nn.LayerNorm(cross_attention_dim)
        self.input_proj = nn.Linear(cross_attention_dim, query_dim) if cross_attention_dim != query_dim else nn.Identity()

    def forward(self, features: torch.Tensor, memory_key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B = features.shape[0]
        features = self.input_proj(self.input_ln(features))
        queries = self.query_tokens.unsqueeze(0).expand(B, -1, -1)
        return self.transformer_decoder(tgt=queries, memory=features, memory_key_padding_mask=memory_key_padding_mask)


class SegmentLevelQFormer(nn.Module):
    def __init__(self, segment_length: int, in_feature_dim: int, output_dim: int,
                 num_queries: int, query_dim: int, num_layers: int, num_heads: int,
                 dim_feedforward: int = 2048, dropout: float = 0.1, max_segments: int = 1000):
        super().__init__()
        self.segment_length = segment_length
        self.num_queries = num_queries
        self.query_dim = query_dim
        self.output_dim = output_dim

        self.qformer = QFormer(
            num_queries=num_queries, query_dim=query_dim, cross_attention_dim=in_feature_dim,
            num_layers=num_layers, num_heads=num_heads, dim_feedforward=dim_feedforward, dropout=dropout
        )

        # Segment-level PE (length = max_segments)
        self.segment_pos_embed = PositionalEncoding(d_model=in_feature_dim, max_len=max_segments)
        # NEW: Within-segment (frame-level) PE (length = segment_length)
        self.frame_pos_embed = PositionalEncoding(d_model=in_feature_dim, max_len=segment_length)

        self.output_proj = nn.Linear(num_queries * query_dim, output_dim)

    def forward(self, features: torch.Tensor, lengths: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, C = features.shape
        device, dtype = features.device, features.dtype

        # valid segment counts per sample
        new_lengths = (lengths + self.segment_length - 1) // self.segment_length

        # pad frames to multiple of segment_length
        rem = T % self.segment_length
        if rem != 0:
            pad_len = self.segment_length - rem
            padding = torch.zeros(B, pad_len, C, device=device, dtype=dtype)
            features = torch.cat([features, padding], dim=1)

        T_pad = features.shape[1]
        N = T_pad // self.segment_length

        # guard: ensure we have enough segment-level PE capacity
        if N > self.segment_pos_embed.pe.size(0):
            raise ValueError(
                f"num_segments={N} exceeds max_segments={self.segment_pos_embed.pe.size(0)}"
            )

        # build memory (key) padding mask: True => ignore
        arange_vec = torch.arange(T_pad, device=device)
        attention_mask = (arange_vec.unsqueeze(0) >= lengths.unsqueeze(1))  # (B, T_pad), bool

        # reshape into segments
        segments = features.contiguous().view(B, N, self.segment_length, C)
        mask_segments = attention_mask.contiguous().view(B, N, self.segment_length)

        # === NEW: add both segment-level and frame-level PE ===
        seg_pos = self.segment_pos_embed.pe[:N].to(device=device, dtype=dtype)                # (N, C)
        frm_pos = self.frame_pos_embed.pe[:self.segment_length].to(device=device, dtype=dtype) # (L, C)

        segments_with_pos = segments \
            + seg_pos.view(1, N, 1, C) \
            + frm_pos.view(1, 1, self.segment_length, C)

        # flatten segments for batched Q-Former cross-attn
        mem = segments_with_pos.view(B * N, self.segment_length, C)
        mem_mask = mask_segments.view(B * N, self.segment_length)  # bool

        # TransformerDecoder uses memory_key_padding_mask with shape (B, S), True=masked. 
        q = self.qformer(mem, memory_key_padding_mask=mem_mask)    # (B*N, num_queries, query_dim)

        flat_q = q.view(B, N, self.num_queries * self.query_dim)
        projected = self.output_proj(flat_q)

        # zero-out padded segments past new_lengths for each sample
        seg_pad = (torch.arange(N, device=device).unsqueeze(0) >= new_lengths.unsqueeze(1))  # (B, N)
        projected = projected.masked_fill(seg_pad.unsqueeze(-1), 0)

        return projected, new_lengths
