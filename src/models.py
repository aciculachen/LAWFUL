import torch
import math
import torch.nn as nn
import torch.nn.functional as F

from typing import Dict, List, Optional, Sequence, Union

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(1))
    def forward(self, x):  # x: [S, B, E]
        return self.dropout(x + self.pe[:x.size(0)])

class SpatialTransformerLayer(nn.Module):
    """Single layer of spatial transformer (for stacking)."""
    def __init__(self, spatial_dim, num_heads, dropout):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = spatial_dim // num_heads
        self.spatial_dim = spatial_dim
        self.ln1 = nn.LayerNorm(spatial_dim)
        self.self_attn = nn.MultiheadAttention(spatial_dim, num_heads, dropout=dropout, batch_first=False)
        self.dropout = nn.Dropout(dropout)
        self.ln2 = nn.LayerNorm(spatial_dim)
        self.ffn = nn.Sequential(
            nn.Linear(spatial_dim, spatial_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(spatial_dim * 4, spatial_dim),
        )
        self._capture_per_head = False
        self.per_head_output = None  # [bsz, num_heads, N, head_dim] when captured
        self._capture_residual_stream = False
        self.attn_delta = None   # [N, B*L, E] when captured
        self.ffn_delta = None    # [N, B*L, E] when captured

    def forward(self, x, need_attn=False, average_attn_weights=False):
        # Pre-LN pattern
        h = self.ln1(x)
        if self._capture_per_head:
            attn_out, attn_w = self._forward_capture_heads(h)
        else:
            attn_out, attn_w = self.self_attn(h, h, h, need_weights=need_attn, average_attn_weights=average_attn_weights)
        attn_d = self.dropout(attn_out)
        if self._capture_residual_stream:
            self.attn_delta = attn_d.detach().cpu()
        x = x + attn_d
        ffn_d = self.ffn(self.ln2(x))
        if self._capture_residual_stream:
            self.ffn_delta = ffn_d.detach().cpu()
        x = x + ffn_d
        return x, attn_out, attn_w

    def _forward_capture_heads(self, h):
        """Manual MHA forward that captures per-head output before out_proj.

        Stores self.per_head_output: [bsz, num_heads, N_seq, head_dim]
        where bsz = B*L in the spatial transformer context, N_seq = N (markers).
        """
        N_seq, bsz, E = h.shape

        qkv = F.linear(h, self.self_attn.in_proj_weight, self.self_attn.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(N_seq, bsz, self.num_heads, self.head_dim).permute(1, 2, 0, 3)
        k = k.view(N_seq, bsz, self.num_heads, self.head_dim).permute(1, 2, 0, 3)
        v = v.view(N_seq, bsz, self.num_heads, self.head_dim).permute(1, 2, 0, 3)

        drop_p = 0.0 if not self.training else self.dropout.p
        attn_out_heads = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p)
        # attn_out_heads: [bsz, num_heads, N_seq, head_dim]

        self.per_head_output = attn_out_heads.detach().cpu()

        attn_out = attn_out_heads.permute(2, 0, 1, 3).contiguous().view(N_seq, bsz, E)
        attn_out = F.linear(attn_out, self.self_attn.out_proj.weight,
                            self.self_attn.out_proj.bias)

        return attn_out, None

    def _forward_qkov_split(self, h, frozen_attn_weights=None, frozen_v=None,
                            frozen_z=None, target_heads=None):
        """Manual MHA forward with optional QK/OV freezing for specific heads.

        Mirrors TemporalTransformerLayer._forward_qkov_split. See that method
        for argument documentation. Sequence axis here is N (markers).
        frozen_z patches per-head z = A @ V (post-attn-weighted, pre-W_O).
        """
        N_seq, bsz, E = h.shape
        if target_heads is None:
            target_heads = list(range(self.num_heads))

        qkv = F.linear(h, self.self_attn.in_proj_weight, self.self_attn.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(N_seq, bsz, self.num_heads, self.head_dim).permute(1, 2, 0, 3)
        k = k.view(N_seq, bsz, self.num_heads, self.head_dim).permute(1, 2, 0, 3)
        v = v.view(N_seq, bsz, self.num_heads, self.head_dim).permute(1, 2, 0, 3)

        scale = self.head_dim ** -0.5
        attn_weights_all = torch.matmul(q, k.transpose(-2, -1)) * scale
        attn_weights_all = torch.softmax(attn_weights_all, dim=-1)

        if frozen_v is not None:
            frozen_v_dev = frozen_v.to(v.device)
            for hi in target_heads:
                v[:, hi] = frozen_v_dev[:, hi]

        if frozen_attn_weights is not None:
            frozen_a_dev = frozen_attn_weights.to(attn_weights_all.device)
            for hi in target_heads:
                attn_weights_all[:, hi] = frozen_a_dev[:, hi]

        attn_out_heads = torch.matmul(attn_weights_all, v)

        if frozen_z is not None:
            frozen_z_dev = frozen_z.to(attn_out_heads.device)
            for hi in target_heads:
                attn_out_heads[:, hi] = frozen_z_dev[:, hi]

        self.per_head_output = attn_out_heads.detach().cpu()

        attn_out = attn_out_heads.permute(2, 0, 1, 3).contiguous().view(N_seq, bsz, E)
        attn_out = F.linear(attn_out, self.self_attn.out_proj.weight,
                            self.self_attn.out_proj.bias)

        return attn_out, attn_weights_all.detach().cpu(), v.detach().cpu()


class SpatialTransformer(nn.Module):
    def __init__(self, marker_dim, spatial_dim, num_heads, dropout, num_markers=None, num_layers=1):
        super().__init__()
        self.num_layers = num_layers
        self.input_projection = nn.Linear(marker_dim, spatial_dim)
        self.marker_embed = nn.Embedding(num_markers, spatial_dim) if num_markers is not None else None

        # Stack multiple layers
        self.layers = nn.ModuleList([
            SpatialTransformerLayer(spatial_dim, num_heads, dropout)
            for _ in range(num_layers)
        ])

        self.attn_weights = None  # Only stores last layer's attention
        self.attn_output = None
        self.ffn_activations = None  # Deprecated, kept for compatibility
        self._capture_residual_stream = False
        self.input_proj_output = None  # [N, B*L, E] when captured

    def forward(self, x, need_attn=False, average_attn_weights=False, capture_attn_output=False):
        # x: [B, L, N, D]
        B, L, N, D = x.size()
        x = x.view(B * L, N, D).transpose(0, 1).contiguous()   # [N, B*L, D]
        x = self.input_projection(x)                            # [N, B*L, E]

        if self.marker_embed is not None:
            ids = torch.arange(N, device=x.device)              # [N]
            x = x + self.marker_embed(ids).unsqueeze(1)         # [N, 1, E]

        if self._capture_residual_stream:
            self.input_proj_output = x.detach().cpu()  # [N, B*L, E]

        # Process through all layers
        attn_out_last = None
        attn_w_last = None
        for layer in self.layers:
            x, attn_out_last, attn_w_last = layer(x, need_attn=need_attn, average_attn_weights=average_attn_weights)

        # Capture attention from last layer only
        if capture_attn_output and attn_out_last is not None:
            self.attn_output = (
                attn_out_last.detach()
                .transpose(0, 1)
                .contiguous()
                .view(B, L, N, -1)
                .cpu()
            )
        else:
            self.attn_output = None

        x = x.transpose(0, 1).contiguous().view(B, L, N, -1)
        if need_attn and attn_w_last is not None:
            self.attn_weights = (
                attn_w_last.detach()
                .view(B, L, self.layers[-1].self_attn.num_heads, N, N)
                .cpu()
            )
        else:
            self.attn_weights = None
        return x

    def enable_per_head_capture(self):
        """Enable capturing per-head attention output before out_proj."""
        for layer in self.layers:
            layer._capture_per_head = True

    def disable_per_head_capture(self):
        """Disable per-head capture and free stored outputs."""
        for layer in self.layers:
            layer._capture_per_head = False
            layer.per_head_output = None

    def get_per_head_output(self, B, L, N):
        """Reshape stored per-head outputs to [B, L, N, num_heads, head_dim].

        The internal per_head_output is [B*L, num_heads, N, head_dim] because
        the spatial transformer merges B and L into the batch dimension.
        """
        results = []
        for layer in self.layers:
            if layer.per_head_output is None:
                results.append(None)
                continue
            raw = layer.per_head_output  # [B*L, num_heads, N, head_dim]
            nh = layer.num_heads
            hd = layer.head_dim
            out = raw.view(B, L, nh, N, hd)       # [B, L, H, N, hd]
            out = out.permute(0, 1, 3, 2, 4)       # [B, L, N, H, hd]
            results.append(out)
        return results

    def enable_residual_capture(self):
        """Enable capturing residual stream components (input_proj, attn_delta, ffn_delta)."""
        self._capture_residual_stream = True
        for layer in self.layers:
            layer._capture_residual_stream = True

    def disable_residual_capture(self):
        """Disable residual stream capture and free stored outputs."""
        self._capture_residual_stream = False
        self.input_proj_output = None
        for layer in self.layers:
            layer._capture_residual_stream = False
            layer.attn_delta = None
            layer.ffn_delta = None


class TemporalTransformerLayer(nn.Module):
    """Single layer of temporal transformer (for stacking)."""
    def __init__(self, temporal_dim, num_heads, dropout):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = temporal_dim // num_heads
        self.temporal_dim = temporal_dim
        self.ln1 = nn.LayerNorm(temporal_dim)
        self.self_attn = nn.MultiheadAttention(temporal_dim, num_heads, dropout=dropout, batch_first=False)
        self.dropout = nn.Dropout(dropout)
        self.ln2 = nn.LayerNorm(temporal_dim)
        # Store FFN components separately for MLP probing
        self.ffn_linear1 = nn.Linear(temporal_dim, temporal_dim * 4)
        self.ffn_act = nn.GELU()
        self.ffn_dropout = nn.Dropout(dropout)
        self.ffn_linear2 = nn.Linear(temporal_dim * 4, temporal_dim)
        # Legacy ffn Sequential for compatibility
        self.ffn = nn.Sequential(
            self.ffn_linear1,
            self.ffn_act,
            self.ffn_dropout,
            self.ffn_linear2,
        )
        self._capture_per_head = False
        self.per_head_output = None  # [bsz, num_heads, L, head_dim] when captured
        # Per-head ablation params (for downstream causal ablation)
        # Dict mapping head_idx (int) -> [head_dim, k] basis tensor.
        # Supports ablating multiple heads simultaneously.
        self._ablation_map = {}   # {head_idx: basis_tensor}
        # MLP probing storage
        self._capture_mlp_probes = False
        self.attn_out_raw = None # Raw attention output before dropout [L, bsz, E]
        self.mlp_before = None   # Residual stream before MLP [L, bsz, E]
        self.mlp_hidden = None   # After GELU activation [L, bsz, 4*E]
        self.mlp_delta = None    # MLP output before residual add [L, bsz, E]

    def forward(self, x, need_attn=False, average_attn_weights=False):
        h = self.ln1(x)
        if self._capture_per_head:
            attn_out, attn_w = self._forward_capture_heads(h)
        else:
            attn_out, attn_w = self.self_attn(h, h, h, need_weights=need_attn, average_attn_weights=average_attn_weights)

        # Capture raw attention output if MLP probing enabled
        if self._capture_mlp_probes:
            self.attn_out_raw = attn_out.detach().cpu()
        else:
            self.attn_out_raw = None

        x = x + self.dropout(attn_out)

        # MLP forward with optional probing
        if self._capture_mlp_probes:
            # Capture: residual stream before MLP
            self.mlp_before = x.detach().cpu()
            # Manual FFN forward to capture intermediate
            h2 = self.ln2(x)
            hidden = self.ffn_linear1(h2)
            hidden = self.ffn_act(hidden)
            # Capture: after GELU activation
            self.mlp_hidden = hidden.detach().cpu()
            hidden = self.ffn_dropout(hidden)
            delta = self.ffn_linear2(hidden)
            # Capture: MLP output (delta) before residual add
            self.mlp_delta = delta.detach().cpu()
            x = x + delta
        else:
            x = x + self.ffn(self.ln2(x))
            self.mlp_before = None
            self.mlp_hidden = None
            self.mlp_delta = None

        return x, attn_out, attn_w

    def set_head_ablation(self, head_idx, basis):
        """Configure per-head ablation for downstream causal ablation.

        Supports two call signatures for backward compatibility:
          - set_head_ablation(int, Tensor)              -> single head
          - set_head_ablation(list[int], list[Tensor])   -> multiple heads

        Args:
            head_idx: which attention head(s) to ablate.
            basis: [head_dim, k] orthonormal basis (or list thereof).
        """
        if isinstance(head_idx, (list, tuple)):
            for h, b in zip(head_idx, basis):
                self._ablation_map[h] = b
        else:
            self._ablation_map[head_idx] = basis

    def clear_head_ablation(self):
        """Remove all per-head ablation configurations."""
        self._ablation_map.clear()

    def _forward_capture_heads(self, h):
        """Manual MHA forward that captures per-head output before out_proj.

        Stores self.per_head_output: [bsz, num_heads, L, head_dim]
        where bsz = N*B in the temporal transformer context.
        """
        L_seq, bsz, E = h.shape

        # In-projection (Q, K, V) using existing weights
        qkv = F.linear(h, self.self_attn.in_proj_weight, self.self_attn.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)

        # Reshape: [L, bsz, E] -> [bsz, num_heads, L, head_dim]
        q = q.view(L_seq, bsz, self.num_heads, self.head_dim).permute(1, 2, 0, 3)
        k = k.view(L_seq, bsz, self.num_heads, self.head_dim).permute(1, 2, 0, 3)
        v = v.view(L_seq, bsz, self.num_heads, self.head_dim).permute(1, 2, 0, 3)

        # Scaled dot-product attention
        drop_p = 0.0 if not self.training else self.dropout.p
        attn_out_heads = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p)
        # attn_out_heads: [bsz, num_heads, L, head_dim]

        # Apply per-head ablation if configured (project out velocity subspace)
        # Supports ablating multiple heads simultaneously.
        if self._ablation_map:
            attn_out_heads = attn_out_heads.clone()
            for h_idx, basis in self._ablation_map.items():
                emb = attn_out_heads[:, h_idx, :, :]  # [N*B, L, head_dim]
                proj = (emb @ basis) @ basis.T
                attn_out_heads[:, h_idx, :, :] = emb - proj

        # Store per-head output (before out_proj)
        self.per_head_output = attn_out_heads.detach().cpu()

        # Concat heads + out_proj (same as nn.MHA)
        attn_out = attn_out_heads.permute(2, 0, 1, 3).contiguous().view(L_seq, bsz, E)
        attn_out = F.linear(attn_out, self.self_attn.out_proj.weight,
                            self.self_attn.out_proj.bias)

        return attn_out, None

    def _forward_qkov_split(self, h, frozen_attn_weights=None, frozen_v=None,
                            frozen_z=None, target_heads=None):
        """Manual MHA forward with optional QK/OV freezing for specific heads.

        Args:
            h: [L, bsz, E] input after LN1.
            frozen_attn_weights: [bsz, num_heads, L, L] cached attention patterns.
                If provided, target_heads will use these instead of computing Q@K.
            frozen_v: [bsz, num_heads, L, head_dim] cached value projections.
                If provided, target_heads will use these instead of computing V.
            frozen_z: [bsz, num_heads, L, head_dim] cached per-head attn output
                z = A @ V (post-attn-weighting, pre-W_O). If provided, target
                heads' z is replaced after attn @ V is computed.
            target_heads: list of head indices to apply freezing to.
                If None, apply to all heads.

        Returns:
            attn_out: [L, bsz, E] attention output after out_proj.
            attn_weights_all: [bsz, num_heads, L, L] attention weights (for caching).
            v_all: [bsz, num_heads, L, head_dim] value projections (for caching).
        """
        L_seq, bsz, E = h.shape
        if target_heads is None:
            target_heads = list(range(self.num_heads))

        # In-projection (Q, K, V)
        qkv = F.linear(h, self.self_attn.in_proj_weight, self.self_attn.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)

        # Reshape: [L, bsz, E] -> [bsz, num_heads, L, head_dim]
        q = q.view(L_seq, bsz, self.num_heads, self.head_dim).permute(1, 2, 0, 3)
        k = k.view(L_seq, bsz, self.num_heads, self.head_dim).permute(1, 2, 0, 3)
        v = v.view(L_seq, bsz, self.num_heads, self.head_dim).permute(1, 2, 0, 3)

        # Compute attention weights: [bsz, num_heads, L, L]
        scale = self.head_dim ** -0.5
        attn_weights_all = torch.matmul(q, k.transpose(-2, -1)) * scale
        attn_weights_all = torch.softmax(attn_weights_all, dim=-1)

        # V-frozen (hook_v): replace V for target heads with cached V
        if frozen_v is not None:
            frozen_v_dev = frozen_v.to(v.device)
            for hi in target_heads:
                v[:, hi] = frozen_v_dev[:, hi]

        # QK-frozen (hook_pattern): replace attention weights for target heads
        if frozen_attn_weights is not None:
            frozen_a_dev = frozen_attn_weights.to(attn_weights_all.device)
            for hi in target_heads:
                attn_weights_all[:, hi] = frozen_a_dev[:, hi]

        # Weighted sum: H_i = A_i @ V_i = z_i
        attn_out_heads = torch.matmul(attn_weights_all, v)
        # attn_out_heads: [bsz, num_heads, L, head_dim]

        # Z-frozen (hook_z): replace per-head z output before W_O
        if frozen_z is not None:
            frozen_z_dev = frozen_z.to(attn_out_heads.device)
            for hi in target_heads:
                attn_out_heads[:, hi] = frozen_z_dev[:, hi]

        # Store per-head output
        self.per_head_output = attn_out_heads.detach().cpu()

        # Concat heads + out_proj
        attn_out = attn_out_heads.permute(2, 0, 1, 3).contiguous().view(L_seq, bsz, E)
        attn_out = F.linear(attn_out, self.self_attn.out_proj.weight,
                            self.self_attn.out_proj.bias)

        return attn_out, attn_weights_all.detach().cpu(), v.detach().cpu()


class TemporalTransformer(nn.Module):
    def __init__(self, input_dim, temporal_dim, num_heads, dropout, num_layers=1):
        super().__init__()
        self.num_layers = num_layers
        self.input_projection = nn.Linear(input_dim, temporal_dim)
        self.positional_encoding = PositionalEncoding(temporal_dim, dropout)

        # Stack multiple layers
        self.layers = nn.ModuleList([
            TemporalTransformerLayer(temporal_dim, num_heads, dropout)
            for _ in range(num_layers)
        ])

        self.attn_weights = None  # Only stores last layer's attention
        self.attn_output = None
        self.ffn_activations = None  # Deprecated, kept for compatibility

    def forward(self, x, need_attn=False, average_attn_weights=False, capture_attn_output=False):
        # x: [B, L, N, E]
        B, L, N, E = x.size()
        x = x.permute(2, 0, 1, 3).contiguous().view(N * B, L, E).transpose(0, 1)  # [L, N*B, E]
        x = self.input_projection(x)
        x = self.positional_encoding(x)

        # Process through all layers
        attn_out_last = None
        attn_w_last = None
        for layer in self.layers:
            x, attn_out_last, attn_w_last = layer(x, need_attn=need_attn, average_attn_weights=average_attn_weights)

        # Capture attention from last layer only
        if capture_attn_output and attn_out_last is not None:
            self.attn_output = (
                attn_out_last.detach()
                .transpose(0, 1)
                .contiguous()
                .view(N, B, L, -1)
                .permute(1, 2, 0, 3)
                .cpu()
            )
        else:
            self.attn_output = None

        x = x.transpose(0, 1).contiguous().view(N, B, L, -1).permute(1, 2, 0, 3)
        if need_attn and attn_w_last is not None:
            self.attn_weights = (
                attn_w_last.detach()
                .view(N, B, self.layers[-1].self_attn.num_heads, L, L)
                .permute(1, 0, 2, 3, 4)
                .cpu()
            )
        else:
            self.attn_weights = None
        return x

    # --- Per-head capture API (for linear probing) ---

    def enable_per_head_capture(self):
        """Enable capturing per-head attention output before out_proj."""
        for layer in self.layers:
            layer._capture_per_head = True

    def disable_per_head_capture(self):
        """Disable per-head capture and free stored outputs."""
        for layer in self.layers:
            layer._capture_per_head = False
            layer.per_head_output = None

    def get_per_head_output(self, B, L, N):
        """Reshape stored per-head outputs to [B, L, N, num_heads, head_dim].

        The internal per_head_output is [N*B, num_heads, L, head_dim] because
        the temporal transformer merges N and B into the batch dimension
        (via permute(2,0,1,3).view(N*B, L, E) with N as outer dim).
        """
        results = []
        for layer in self.layers:
            if layer.per_head_output is None:
                results.append(None)
                continue
            raw = layer.per_head_output  # [N*B, num_heads, L, head_dim]
            nh = layer.num_heads
            hd = layer.head_dim
            out = raw.view(N, B, nh, L, hd)       # [N, B, H, L, D]
            out = out.permute(1, 3, 0, 2, 4)       # [B, L, N, H, D]
            results.append(out.contiguous())
        return results

    # --- MLP probe capture API (for linear probing) ---

    def enable_mlp_probe_capture(self):
        """Enable capturing MLP intermediate activations."""
        for layer in self.layers:
            layer._capture_mlp_probes = True

    def disable_mlp_probe_capture(self):
        """Disable MLP probe capture and free stored outputs."""
        for layer in self.layers:
            layer._capture_mlp_probes = False
            layer.attn_out_raw = None
            layer.mlp_before = None
            layer.mlp_hidden = None
            layer.mlp_delta = None

    def get_mlp_probe_output(self, B, L, N, probe_type):
        """Reshape stored MLP probe outputs to [B, L, N, E].

        The internal storage is [L, N*B, E] because the temporal transformer
        uses sequence-first format with merged N*B batch dimension.

        Args:
            B: batch size
            L: sequence length
            N: number of markers
            probe_type: one of 'attn_out_raw', 'mlp_before', 'mlp_hidden', 'mlp_delta'

        Returns:
            list of tensors [B, L, N, E] for each layer (E varies for mlp_hidden)
        """
        results = []
        for layer in self.layers:
            raw = getattr(layer, probe_type, None)
            if raw is None:
                results.append(None)
                continue
            # raw: [L, N*B, E] -> [B, L, N, E]
            L_seq, NB, E = raw.shape
            out = raw.view(L_seq, N, B, E)       # [L, N, B, E]
            out = out.permute(2, 0, 1, 3)         # [B, L, N, E]
            results.append(out.contiguous())
        return results


class FrequencyDecoderLayer(nn.Module):
    """Single pre-LN cross-attention block for spectrum decoding."""

    def __init__(self, embed_dim, num_heads, dropout):
        super().__init__()
        self.num_heads = num_heads
        self.ln_query = nn.LayerNorm(embed_dim)
        self.ln_memory = nn.LayerNorm(embed_dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=False
        )
        self.dropout = nn.Dropout(dropout)
        self.ln_ffn = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
        )

    def forward(self, query, memory, need_attn=False, average_attn_weights=False):
        q = self.ln_query(query)
        m = self.ln_memory(memory)
        attn_out, attn_w = self.cross_attn(
            q,
            m,
            m,
            need_weights=need_attn,
            average_attn_weights=average_attn_weights,
        )
        x = query + self.dropout(attn_out)
        x = x + self.ffn(self.ln_ffn(x))
        return x, attn_out, attn_w


class FrequencyTokenSpectrumHead(nn.Module):
    """Decode frame tokens into a spectrum using frequency-specific queries."""

    def __init__(self, embed_dim, num_heads, fc_dim, output_dim, dropout):
        super().__init__()
        self.output_dim = output_dim
        self.frequency_queries = nn.Parameter(torch.randn(output_dim, 1, embed_dim))
        self.decoder = FrequencyDecoderLayer(embed_dim, num_heads, dropout)
        self.output_head = nn.Sequential(
            nn.Linear(embed_dim, fc_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fc_dim, 1),
        )
        self.attn_weights = None
        self.attn_output = None

    def forward(
        self,
        frame_tokens,
        need_attn=False,
        average_attn_weights=False,
        capture_attn_output=False,
        query_tokens=None,
    ):
        # frame_tokens: [B, L, E]
        B, L, E = frame_tokens.shape
        memory = frame_tokens.transpose(0, 1).contiguous()  # [L, B, E]
        if query_tokens is None:
            query = self.frequency_queries.expand(-1, B, -1)    # [F, B, E]
        else:
            if query_tokens.ndim != 3:
                raise ValueError(
                    f"query_tokens must have shape [B, F, E], got ndim={query_tokens.ndim}."
                )
            if query_tokens.shape != (B, self.output_dim, E):
                raise ValueError(
                    f"query_tokens must have shape {(B, self.output_dim, E)}, got {tuple(query_tokens.shape)}."
                )
            query = query_tokens.transpose(0, 1).contiguous()   # [F, B, E]
        decoded, attn_out, attn_w = self.decoder(
            query,
            memory,
            need_attn=need_attn,
            average_attn_weights=average_attn_weights,
        )

        if capture_attn_output and attn_out is not None:
            self.attn_output = attn_out.detach().transpose(0, 1).contiguous().cpu()
        else:
            self.attn_output = None

        if need_attn and attn_w is not None:
            self.attn_weights = attn_w.detach().cpu()  # [B, H, F, L]
        else:
            self.attn_weights = None

        decoded_tokens = decoded.transpose(0, 1).contiguous()  # [B, F, E]
        return self.output_head(decoded_tokens).squeeze(-1)    # [B, F]


class SpatialTemporalTransformer(nn.Module):
    def __init__(self, marker_dim, spatial_dim, temporal_dim, spatial_num_heads, temporal_num_heads,
                 fc_dim, output_dim, dropout, num_markers=None, agg_num_heads=4,
                 num_spatial_layers=1, num_temporal_layers=1):
        super().__init__()
        self.output_dim = output_dim
        self.agg_num_heads = agg_num_heads
        self.spatial_transformer = SpatialTransformer(
            marker_dim, spatial_dim, spatial_num_heads, dropout,
            num_markers=num_markers, num_layers=num_spatial_layers
        )
        self.temporal_transformer = TemporalTransformer(
            spatial_dim, temporal_dim, temporal_num_heads, dropout,
            num_layers=num_temporal_layers
        )
        
        # attention aggregation
        #self.agg_query = nn.Parameter(torch.randn(1, 1, temporal_dim)) # dot product query 
        self.agg_attn = nn.MultiheadAttention(
            embed_dim=temporal_dim,
            num_heads=agg_num_heads,
            dropout=dropout,
            batch_first=False # 這裡我們將手動處理維度
        )
        self.agg_query_token = nn.Parameter(torch.randn(1, 1, temporal_dim))
        # if us MLP for pooling
        #self.agg_attn = nn.Sequential(
        #    nn.Linear(temporal_dim, 64),
        #    nn.GELU(),
        #    nn.Linear(64, 1)
        #)

        self.fc = nn.Sequential(
            nn.Linear(temporal_dim, fc_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fc_dim, output_dim)
        )

        self.spatial_attn_weights = None
        self.spatial_attn_output = None
        self.temporal_attn_weights = None
        self.temporal_attn_output = None
        self.aggregation_attn_weights = None 
        self.aggregation_attn_output = None

    def forward(self, x, need_attn=False, average_attn_weights=False, capture_attn_output=False):
        # x: [B, L, N, D]
        s = self.spatial_transformer(
            x,
            need_attn=need_attn,
            average_attn_weights=average_attn_weights,
            capture_attn_output=capture_attn_output,
        )
        t = self.temporal_transformer(
            s,
            need_attn=need_attn,
            average_attn_weights=average_attn_weights,
            capture_attn_output=capture_attn_output,
        )
        
        B, L, N, E = t.shape
        
        # --- 注意力池化聚合 (使用 MHA) ---
        # 1. 重塑為 MHA 期望的 Key/Value 格式: [N, B*L, E]
        kv_input = t.permute(2, 0, 1, 3).contiguous().view(N, B * L, E)
        
        # 2. 擴展查詢向量
        # Query: [1, 1, E] -> [1, B*L, E]
        query = self.agg_query_token.expand(-1, B * L, -1)
        agg_out, agg_attn_w = self.agg_attn(
            query=query, 
            key=kv_input, 
            value=kv_input, 
            need_weights=need_attn,
            average_attn_weights=average_attn_weights
        )
        agg = agg_out.squeeze(0).view(B, L, E)
        if capture_attn_output:
            self.aggregation_attn_output = agg.detach().cpu()
        else:
            self.aggregation_attn_output = None

        # --- 注意力池化聚合 ---------------
        # 1. 重塑張量以便批次化計算
        #t_reshaped = t.contiguous().view(B * L, N, E)
        
        # 2. 擴展查詢向量以匹配批次大小
        #query = self.agg_query.expand(B * L, -1, -1)
        
        # 3. 計算注意力分數
        #attn_scores = torch.bmm(query, t_reshaped.transpose(1, 2))
        #attn_scores = torch.bmm(query, t_reshaped.transpose(1, 2)) / math.sqrt(E)  if need 
        #attn_weights = torch.softmax(attn_scores, dim=-1) # 形狀: [B*L, 1, N]

        # 4. 根據權重進行加權求和
        #agg_reshaped = torch.bmm(attn_weights, t_reshaped).squeeze(1)
        
        # 5. 將結果恢復為 [B, L, E]
        #agg = agg_reshaped.view(B, L, E)
        #--------------------------------

        if need_attn:
            num_heads = self.agg_attn.num_heads
            key_len = kv_input.size(0)
            self.aggregation_attn_weights = (
                agg_attn_w.detach()
                .view(B, L, num_heads, 1, key_len)
                .squeeze(3)
                .cpu()
            )
            self.spatial_attn_weights = self.spatial_transformer.attn_weights
            self.temporal_attn_weights = self.temporal_transformer.attn_weights
        else:
            self.aggregation_attn_weights = None
            self.spatial_attn_weights = None
            self.temporal_attn_weights = None

        if capture_attn_output:
            self.spatial_attn_output = self.spatial_transformer.attn_output
            self.temporal_attn_output = self.temporal_transformer.attn_output
        else:
            self.spatial_attn_output = None
            self.temporal_attn_output = None

        # 
        out = self.fc(agg)   # [B, L, output_dim]
        
        return out.squeeze(-1) if self.output_dim == 1 else out

class TwoStageSpatialAttention(nn.Module):
    """
    執行兩階段層級空間注意力：
    1. 局部 (Intra-Part): 每個 Part 內部的 N_part * N_part 注意力。
    2. 全局 (Inter-Part): Part Token 之間的 P * P 注意力。
    """
    def __init__(self, marker_dim, spatial_dim, num_heads, dropout, 
                 part_mapping: Union[Dict[str, List[int]], List[List[int]]]):
        super().__init__()
        
        # --- 參數設定 ---
        if isinstance(part_mapping, dict):
            self.part_indices = list(part_mapping.values())
        else:
            self.part_indices = part_mapping
        
        self.num_parts = len(self.part_indices)
        
        # --- 1. Markers 輸入投影 ---
        self.input_projection = nn.Linear(marker_dim, spatial_dim)
        self.ln_in = nn.LayerNorm(spatial_dim)
        
        # --- 2. 局部注意力 (Intra-Part Attention) ---
        # 由於需要對每個 Part 單獨計算 N*N，我們使用一個共享的 MHA 層和一個 LayerNorm
        self.intra_attn = nn.MultiheadAttention(spatial_dim, num_heads, dropout=dropout, batch_first=False)
        self.intra_ln1 = nn.LayerNorm(spatial_dim) # 用於 MHA 前
        self.intra_ln2 = nn.LayerNorm(spatial_dim) # 用於 FFN 前
        self.intra_ffn = nn.Sequential(
            nn.Linear(spatial_dim, spatial_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(spatial_dim * 4, spatial_dim)
        )
        
        # --- 3. 全局注意力 (Inter-Part Attention) ---
        # Part Token 之間的 P*P 注意力 (可以沿用你 PartAsToken 中的 TransformerEncoderLayer)
        #encoder_layer = nn.TransformerEncoderLayer(
        #    d_model=spatial_dim, nhead=num_heads, dim_feedforward=spatial_dim * 4,
        #    dropout=dropout, activation='gelu', batch_first=False, norm_first=True
        #)
        #self.inter_part_attention = nn.TransformerEncoder(encoder_layer, num_layers=1)
        #self.inter_mha_layer = self.inter_part_attention.layers[0].self_attn # 用於 Hook
        
        self.inter_ln1 = nn.LayerNorm(spatial_dim) 
        self.inter_attn = nn.MultiheadAttention(spatial_dim, num_heads, dropout=dropout, batch_first=False)
        self.inter_ln2 = nn.LayerNorm(spatial_dim)
        self.inter_ffn = nn.Sequential(
            nn.Linear(spatial_dim, spatial_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(spatial_dim * 4, spatial_dim)
        )
        # --- 4. 輸出層 ---
        self.ln_out = nn.LayerNorm(spatial_dim) 

        # --- 5. 權重儲存 ---
        self.intra_attn_weights = {} # 儲存每個 Part 的 {part_index: weights}
        self.inter_attn_weights = None # 儲存 Part-to-Part 的 P*P 權重
        self.intra_attn_outputs = {}
        self.inter_attn_outputs = None


    def forward(self, x, need_attn=False, capture_attn_output=False, part_mask=None):
        B, L, N, D = x.shape
        E = self.input_projection.out_features
        
        # 1. 投影和初始 LayerNorm
        x_proj = self.ln_in(self.input_projection(x)) # [B, L, N, E]
        x_out = torch.zeros_like(x_proj)

        if part_mask is None:
            part_keep = torch.ones(self.num_parts, dtype=torch.bool, device=x.device)
        else:
            part_keep = torch.as_tensor(part_mask, dtype=torch.bool, device=x.device)
            if part_keep.numel() != self.num_parts:
                raise ValueError(
                    f"part_mask length {part_keep.numel()} does not match num_parts {self.num_parts}."
                )

        idx_tensor = None
        if not part_keep.all():
            masked_marker_indices = []
            for keep_flag, marker_idxs in zip(part_keep.tolist(), self.part_indices):
                if not keep_flag:
                    masked_marker_indices.extend(int(idx) for idx in marker_idxs)
            if masked_marker_indices:
                idx_tensor = torch.as_tensor(masked_marker_indices, dtype=torch.long, device=x.device)
                x_proj = x_proj.clone()
                x_proj.index_fill_(2, idx_tensor, 0.0)
        
        # --- 階段一：局部自注意力 (Intra-Part Attention) ---
        if need_attn:
            self.intra_attn_weights.clear()
        else:
            self.intra_attn_weights = {}
        if capture_attn_output:
            self.intra_attn_outputs.clear()
        else:
            self.intra_attn_outputs = {}
            
        for i, part_idxs in enumerate(self.part_indices):
            # i-1. 提取當前 Part 的 Markers
            part_features = x_proj[:, :, part_idxs, :]      # [B, L, N_part, E]
            N_part = part_features.shape[2]

            if not part_keep[i]:
                if need_attn:
                    zero_weights = torch.zeros(
                        B, L, self.intra_attn.num_heads, N_part, N_part,
                        device=x.device
                    )
                    self.intra_attn_weights[i] = zero_weights.cpu()
                if capture_attn_output:
                    zero_out = torch.zeros(B, L, N_part, E, device=x.device)
                    self.intra_attn_outputs[i] = zero_out.cpu()
                continue
            
            # i-2. 重塑維度以進行 MHA 計算：[N_part, B*L, E]
            mha_input = part_features.view(B * L, N_part, E).transpose(0, 1) 
            
            # i-3. 執行 MHA
            # Pre-LN pattern
            h = self.intra_ln1(mha_input) 
            attn_out, attn_w = self.intra_attn(
                h,
                h,
                h,
                need_weights=need_attn,
                average_attn_weights=False,  # 確保不平均頭部權重
            )
            
            # i-4. 殘差連接 + FFN
            intra_output = mha_input + attn_out
            intra_output = intra_output + self.intra_ffn(self.intra_ln2(intra_output))
            # i-5. 儲存結果和權重
            intra_output_reshaped = intra_output.transpose(0, 1).view(B, L, N_part, E) # [B, L, N_part, E]
            x_out[:, :, part_idxs, :] = intra_output_reshaped
            
            if need_attn:
                # 保留完整頭部資訊: [B, L, H, N_part, N_part]
                attn_w_reshaped = (
                    attn_w.detach()
                    .view(B, L, self.intra_attn.num_heads, N_part, N_part)
                    .cpu()
                )
                self.intra_attn_weights[i] = attn_w_reshaped
            if capture_attn_output:
                attn_out_reshaped = (
                    attn_out.detach()
                    .transpose(0, 1)
                    .contiguous()
                    .view(B, L, N_part, E)
                    .cpu()
                )
                self.intra_attn_outputs[i] = attn_out_reshaped
                
        # --- 階段二：Part Token 協調 (Inter-Part Attention) ---
        
        # 2a. 創建 Part Token (對階段一的輸出進行池化)
        part_tokens_list = []
        for part_idxs in self.part_indices:
            # 對已經包含局部資訊的 x_out 進行平均
            pooled_features = x_out[:, :, part_idxs, :].mean(dim=2) # [B, L, E] 
            part_tokens_list.append(pooled_features)
        part_tokens = torch.stack(part_tokens_list, dim=2) # [B, L, P, E]

        # 2b. 全局注意力
        part_tokens_reshaped = part_tokens.view(B * L, self.num_parts, E).transpose(0, 1) # [P, B*L, E]
        if part_keep.any():
            h = self.inter_ln1(part_tokens_reshaped) 
            key_padding_mask = None
            if not part_keep.all():
                key_padding_mask = (~part_keep).unsqueeze(0).expand(B * L, -1)
            updated_part_tokens_attn_out, inter_attn_w = self.inter_attn(
                h, h, h,
                need_weights=need_attn,                       # <-- 顯式設定為 True!
                average_attn_weights=False,                   # <-- 確保不平均頭部權重
                key_padding_mask=key_padding_mask
            )
            updated_part_tokens = part_tokens_reshaped + updated_part_tokens_attn_out
            # Pre-LN pattern: LN2 + FFN
            h = self.inter_ln2(updated_part_tokens)
            ffn_out = self.inter_ffn(h)
            # 殘差連接 2
            updated_part_tokens = updated_part_tokens + ffn_out
        else:
            updated_part_tokens_attn_out = torch.zeros_like(part_tokens_reshaped)
            inter_attn_w = None
            updated_part_tokens = part_tokens_reshaped

        updated_part_tokens = updated_part_tokens.transpose(0, 1).view(B, L, self.num_parts, E)
        if not part_keep.all():
            keep_mask = part_keep.to(updated_part_tokens.dtype).view(1, 1, -1, 1)
            updated_part_tokens = updated_part_tokens * keep_mask

        if need_attn:
            # 儲存 Part-to-Part 權重，保留頭部維度 [B, L, H, P, P]
            if inter_attn_w is None:
                inter_weights = torch.zeros(
                    B, L, self.inter_attn.num_heads, self.num_parts, self.num_parts,
                    device=x.device
                )
            else:
                inter_weights = (
                    inter_attn_w.detach()
                    .view(B, L, self.inter_attn.num_heads, self.num_parts, self.num_parts)
                )
                if not part_keep.all():
                    mask = part_keep.to(inter_weights.dtype)
                    inter_weights = inter_weights * mask.view(1, 1, 1, -1, 1)
                    inter_weights = inter_weights * mask.view(1, 1, 1, 1, -1)
            self.inter_attn_weights = inter_weights.cpu()
        else:
            self.inter_attn_weights = None  # 清理權重
        if capture_attn_output:
            self.inter_attn_outputs = (
                updated_part_tokens_attn_out.detach()
                .transpose(0, 1)
                .contiguous()
                .view(B, L, self.num_parts, E)
            )
            if not part_keep.all():
                keep_mask = part_keep.to(self.inter_attn_outputs.dtype)
                self.inter_attn_outputs = self.inter_attn_outputs * keep_mask.view(1, 1, -1, 1)
            self.inter_attn_outputs = self.inter_attn_outputs.cpu()
        else:
            self.inter_attn_outputs = None


        # 2c. 資訊分發 (Information Distribution)
        # 將全局資訊加回 Part 內部的所有 Markers
        distributed_info = torch.zeros_like(x_out)
        for i, part_idxs in enumerate(self.part_indices):
            # 取得 Part Token 的更新資訊 [B, L, E]
            part_update_info = updated_part_tokens[:, :, i, :]
            # 廣播回 Markers
            distributed_info[:, :, part_idxs, :] = part_update_info.unsqueeze(2)
            if not part_keep[i]:
                distributed_info[:, :, part_idxs, :] = 0.0

        # 3. 最終輸出 (殘差連接)
        final_output = self.ln_out(x_out + distributed_info)

        if idx_tensor is not None:
            final_output = final_output.clone()
            final_output.index_fill_(2, idx_tensor, 0.0)
        
        return final_output

class HierarchicalSpatialTemporalTransformer(nn.Module):
    def __init__(self, marker_dim, spatial_dim, temporal_dim, spatial_num_heads, temporal_num_heads,
                 fc_dim, output_dim, dropout, part_mapping, agg_num_heads=4,
                 num_temporal_layers=1):
        super().__init__()
        self.output_dim = output_dim

        # <<< 替換點: 使用 TwoStageSpatialAttention 作為空間層 >>>
        # Note: TwoStageSpatialAttention 使用固定的兩階段架構 (intra-part + inter-part)
        self.spatial_transformer = TwoStageSpatialAttention(
            marker_dim=marker_dim,
            spatial_dim=spatial_dim,
            num_heads=spatial_num_heads,
            dropout=dropout,
            part_mapping=part_mapping
        )

        # <<< TemporalTransformer 支援可調層數 >>>
        self.temporal_transformer = TemporalTransformer(
            spatial_dim, temporal_dim, temporal_num_heads, dropout,
            num_layers=num_temporal_layers
        )
        
        self.agg_query_token = nn.Parameter(torch.randn(1, 1, temporal_dim))
        self.agg_attn = nn.MultiheadAttention(
            embed_dim=temporal_dim,
            num_heads=agg_num_heads,
            dropout=dropout,
            batch_first=False
        )
        
        self.fc = nn.Sequential(
            nn.Linear(temporal_dim, fc_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fc_dim, output_dim)
        )
        self.intra_attn_weights = {}
        self.inter_attn_weights = None
        self.intra_attn_outputs = {}
        self.inter_attn_outputs = None
        self.temporal_attn_weights = None      
        self.temporal_attn_output = None
        self.aggregation_attn_weights = None   
        self.aggregation_attn_output = None

    def forward(
        self,
        x,
        need_attn=False,
        average_attn_weights=False,
        capture_attn_output=False,
        part_mask=None,
        temporal_zero_parts: Optional[Sequence[int]] = None,
    ):
        # x: [B, L, N, D]
        part_mask_tensor = None
        masked_marker_idx_tensor = None
        if part_mask is not None:
            part_mask_tensor = torch.as_tensor(part_mask, dtype=torch.bool, device=x.device)
            expected_parts = len(self.spatial_transformer.part_indices)
            if part_mask_tensor.numel() != expected_parts:
                raise ValueError(
                    f"part_mask length {part_mask_tensor.numel()} does not match expected parts {expected_parts}."
                )
            masked_markers = []
            for keep_flag, marker_idxs in zip(part_mask_tensor.tolist(), self.spatial_transformer.part_indices):
                if not keep_flag:
                    masked_markers.extend(int(idx) for idx in marker_idxs)
            if masked_markers:
                masked_marker_idx_tensor = torch.as_tensor(masked_markers, dtype=torch.long, device=x.device)
        temporal_zero_marker_idx_tensor = None
        if temporal_zero_parts is not None:
            temporal_zero_list: List[int] = []
            for part_idx in temporal_zero_parts:
                if part_idx < 0 or part_idx >= len(self.spatial_transformer.part_indices):
                    raise IndexError(
                        f"temporal_zero_parts index {part_idx} out of range (0-{len(self.spatial_transformer.part_indices) - 1})."
                    )
                temporal_zero_list.extend(int(idx) for idx in self.spatial_transformer.part_indices[part_idx])
            if temporal_zero_list:
                temporal_zero_marker_idx_tensor = torch.as_tensor(
                    sorted(set(temporal_zero_list)), dtype=torch.long, device=x.device
                )

        # 1. Hierarchical Spatial Attention
        s = self.spatial_transformer(
            x,
            need_attn=need_attn,
            capture_attn_output=capture_attn_output,
            part_mask=part_mask_tensor,
        ) 
        if masked_marker_idx_tensor is not None and masked_marker_idx_tensor.numel() > 0:
            s = s.clone()
            s.index_fill_(2, masked_marker_idx_tensor, 0.0)
        if temporal_zero_marker_idx_tensor is not None and temporal_zero_marker_idx_tensor.numel() > 0:
            s = s.clone()
            s.index_fill_(2, temporal_zero_marker_idx_tensor, 0.0)

        # 2. Temporal Attention
        t = self.temporal_transformer(
            s,
            need_attn=need_attn,
            average_attn_weights=average_attn_weights,
            capture_attn_output=capture_attn_output,
        )
        if masked_marker_idx_tensor is not None and masked_marker_idx_tensor.numel() > 0:
            t = t.clone()
            t.index_fill_(2, masked_marker_idx_tensor, 0.0)
        if temporal_zero_marker_idx_tensor is not None and temporal_zero_marker_idx_tensor.numel() > 0:
            t = t.clone()
            t.index_fill_(2, temporal_zero_marker_idx_tensor, 0.0)

        # 3. Aggregation (與原 SpatialTemporalTransformer 相同)
        B, L, N, E = t.shape
        kv_input = t.permute(2, 0, 1, 3).contiguous().view(N, B * L, E)
        query = self.agg_query_token.expand(-1, B * L, -1)
        key_padding_mask = None
        marker_mask = None
        combined_mask_idx_tensor = None
        if masked_marker_idx_tensor is not None and masked_marker_idx_tensor.numel() > 0:
            combined_mask_idx_tensor = masked_marker_idx_tensor
        if temporal_zero_marker_idx_tensor is not None and temporal_zero_marker_idx_tensor.numel() > 0:
            if combined_mask_idx_tensor is None:
                combined_mask_idx_tensor = temporal_zero_marker_idx_tensor
            else:
                combined_mask_idx_tensor = torch.unique(
                    torch.cat([combined_mask_idx_tensor, temporal_zero_marker_idx_tensor])
                )
        if combined_mask_idx_tensor is not None and combined_mask_idx_tensor.numel() > 0:
            marker_mask = torch.zeros(N, dtype=torch.bool, device=x.device)
            marker_mask[combined_mask_idx_tensor] = True
            key_padding_mask = marker_mask.unsqueeze(0).expand(B * L, -1)
        agg_out, agg_attn_w = self.agg_attn(
            query=query,
            key=kv_input,
            value=kv_input,
            need_weights=need_attn,
            average_attn_weights=average_attn_weights,
            key_padding_mask=key_padding_mask,
        )
        if marker_mask is not None and bool(marker_mask.all()):
            agg_out = torch.zeros_like(agg_out)
            if need_attn and agg_attn_w is not None:
                agg_attn_w = torch.zeros_like(agg_attn_w)
        agg = agg_out.squeeze(0).view(B, L, E)
        if capture_attn_output:
            self.aggregation_attn_output = agg.detach().cpu()
        else:
            self.aggregation_attn_output = None

        # 4. FC Output
        out = self.fc(agg)

        if need_attn:
            # 儲存 Part 內部的 N*N 權重 (字典)
            self.intra_attn_weights = self.spatial_transformer.intra_attn_weights 
            # 儲存 Part 間的 P*P 權重
            self.inter_attn_weights = self.spatial_transformer.inter_attn_weights
            # 儲存 Temporal 和 Aggregation 權重
            self.temporal_attn_weights = self.temporal_transformer.attn_weights 
            num_heads = self.agg_attn.num_heads
            key_len = kv_input.size(0)
            self.aggregation_attn_weights = (
                agg_attn_w.detach()
                .view(B, L, num_heads, 1, key_len)
                .squeeze(3)
                .cpu()
            )
            if combined_mask_idx_tensor is not None and combined_mask_idx_tensor.numel() > 0:
                idx_cpu = combined_mask_idx_tensor.cpu()
                self.aggregation_attn_weights[:, :, :, idx_cpu] = 0
        else:
            self.intra_attn_weights = {}
            self.inter_attn_weights = None
            self.temporal_attn_weights = None
            self.aggregation_attn_weights = None

        if capture_attn_output:
            self.intra_attn_outputs = self.spatial_transformer.intra_attn_outputs
            self.inter_attn_outputs = self.spatial_transformer.inter_attn_outputs
            self.temporal_attn_output = self.temporal_transformer.attn_output
        else:
            self.intra_attn_outputs = {}
            self.inter_attn_outputs = None
            self.temporal_attn_output = None

        return out.squeeze(-1) if self.output_dim == 1 else out


class HierarchicalWindowToSpectrumTransformer(nn.Module):
    """Hierarchical encoder with frequency-token decoding to spectrum bins."""

    def __init__(
        self,
        marker_dim,
        spatial_dim,
        temporal_dim,
        spatial_num_heads,
        temporal_num_heads,
        fc_dim,
        output_dim,
        dropout,
        part_mapping,
        agg_num_heads=4,
        num_temporal_layers=1,
    ):
        super().__init__()
        self.output_dim = output_dim

        self.spatial_transformer = TwoStageSpatialAttention(
            marker_dim=marker_dim,
            spatial_dim=spatial_dim,
            num_heads=spatial_num_heads,
            dropout=dropout,
            part_mapping=part_mapping,
        )
        self.temporal_transformer = TemporalTransformer(
            spatial_dim,
            temporal_dim,
            temporal_num_heads,
            dropout,
            num_layers=num_temporal_layers,
        )
        self.agg_query_token = nn.Parameter(torch.randn(1, 1, temporal_dim))
        self.agg_attn = nn.MultiheadAttention(
            embed_dim=temporal_dim,
            num_heads=agg_num_heads,
            dropout=dropout,
            batch_first=False,
        )
        self.frequency_decoder = FrequencyTokenSpectrumHead(
            embed_dim=temporal_dim,
            num_heads=agg_num_heads,
            fc_dim=fc_dim,
            output_dim=output_dim,
            dropout=dropout,
        )

        self.intra_attn_weights = {}
        self.inter_attn_weights = None
        self.temporal_attn_weights = None
        self.aggregation_attn_weights = None
        self.frequency_attn_weights = None

        self.intra_attn_outputs = {}
        self.inter_attn_outputs = None
        self.temporal_attn_output = None
        self.aggregation_attn_output = None
        self.frequency_attn_output = None

    def forward(
        self,
        x,
        need_attn=False,
        average_attn_weights=False,
        capture_attn_output=False,
        part_mask=None,
        temporal_zero_parts: Optional[Sequence[int]] = None,
    ):
        part_mask_tensor = None
        masked_marker_idx_tensor = None
        if part_mask is not None:
            part_mask_tensor = torch.as_tensor(part_mask, dtype=torch.bool, device=x.device)
            expected_parts = len(self.spatial_transformer.part_indices)
            if part_mask_tensor.numel() != expected_parts:
                raise ValueError(
                    f"part_mask length {part_mask_tensor.numel()} does not match expected parts {expected_parts}."
                )
            masked_markers = []
            for keep_flag, marker_idxs in zip(part_mask_tensor.tolist(), self.spatial_transformer.part_indices):
                if not keep_flag:
                    masked_markers.extend(int(idx) for idx in marker_idxs)
            if masked_markers:
                masked_marker_idx_tensor = torch.as_tensor(masked_markers, dtype=torch.long, device=x.device)

        temporal_zero_marker_idx_tensor = None
        if temporal_zero_parts is not None:
            temporal_zero_list: List[int] = []
            for part_idx in temporal_zero_parts:
                if part_idx < 0 or part_idx >= len(self.spatial_transformer.part_indices):
                    raise IndexError(
                        f"temporal_zero_parts index {part_idx} out of range (0-{len(self.spatial_transformer.part_indices) - 1})."
                    )
                temporal_zero_list.extend(int(idx) for idx in self.spatial_transformer.part_indices[part_idx])
            if temporal_zero_list:
                temporal_zero_marker_idx_tensor = torch.as_tensor(
                    sorted(set(temporal_zero_list)), dtype=torch.long, device=x.device
                )

        s = self.spatial_transformer(
            x,
            need_attn=need_attn,
            capture_attn_output=capture_attn_output,
            part_mask=part_mask_tensor,
        )
        if masked_marker_idx_tensor is not None and masked_marker_idx_tensor.numel() > 0:
            s = s.clone()
            s.index_fill_(2, masked_marker_idx_tensor, 0.0)
        if temporal_zero_marker_idx_tensor is not None and temporal_zero_marker_idx_tensor.numel() > 0:
            s = s.clone()
            s.index_fill_(2, temporal_zero_marker_idx_tensor, 0.0)

        t = self.temporal_transformer(
            s,
            need_attn=need_attn,
            average_attn_weights=average_attn_weights,
            capture_attn_output=capture_attn_output,
        )
        if masked_marker_idx_tensor is not None and masked_marker_idx_tensor.numel() > 0:
            t = t.clone()
            t.index_fill_(2, masked_marker_idx_tensor, 0.0)
        if temporal_zero_marker_idx_tensor is not None and temporal_zero_marker_idx_tensor.numel() > 0:
            t = t.clone()
            t.index_fill_(2, temporal_zero_marker_idx_tensor, 0.0)

        B, L, N, E = t.shape
        kv_input = t.permute(2, 0, 1, 3).contiguous().view(N, B * L, E)
        query = self.agg_query_token.expand(-1, B * L, -1)
        key_padding_mask = None
        marker_mask = None
        combined_mask_idx_tensor = None
        if masked_marker_idx_tensor is not None and masked_marker_idx_tensor.numel() > 0:
            combined_mask_idx_tensor = masked_marker_idx_tensor
        if temporal_zero_marker_idx_tensor is not None and temporal_zero_marker_idx_tensor.numel() > 0:
            if combined_mask_idx_tensor is None:
                combined_mask_idx_tensor = temporal_zero_marker_idx_tensor
            else:
                combined_mask_idx_tensor = torch.unique(
                    torch.cat([combined_mask_idx_tensor, temporal_zero_marker_idx_tensor])
                )
        if combined_mask_idx_tensor is not None and combined_mask_idx_tensor.numel() > 0:
            marker_mask = torch.zeros(N, dtype=torch.bool, device=x.device)
            marker_mask[combined_mask_idx_tensor] = True
            key_padding_mask = marker_mask.unsqueeze(0).expand(B * L, -1)

        agg_out, agg_attn_w = self.agg_attn(
            query=query,
            key=kv_input,
            value=kv_input,
            need_weights=need_attn,
            average_attn_weights=average_attn_weights,
            key_padding_mask=key_padding_mask,
        )
        if marker_mask is not None and bool(marker_mask.all()):
            agg_out = torch.zeros_like(agg_out)
            if need_attn and agg_attn_w is not None:
                agg_attn_w = torch.zeros_like(agg_attn_w)
        frame_tokens = agg_out.squeeze(0).view(B, L, E)
        if capture_attn_output:
            self.aggregation_attn_output = frame_tokens.detach().cpu()
        else:
            self.aggregation_attn_output = None

        spectrum = self.frequency_decoder(
            frame_tokens,
            need_attn=need_attn,
            average_attn_weights=average_attn_weights,
            capture_attn_output=capture_attn_output,
        )

        if need_attn:
            self.intra_attn_weights = self.spatial_transformer.intra_attn_weights
            self.inter_attn_weights = self.spatial_transformer.inter_attn_weights
            self.temporal_attn_weights = self.temporal_transformer.attn_weights
            self.frequency_attn_weights = self.frequency_decoder.attn_weights
            num_heads = self.agg_attn.num_heads
            key_len = kv_input.size(0)
            self.aggregation_attn_weights = (
                agg_attn_w.detach()
                .view(B, L, num_heads, 1, key_len)
                .squeeze(3)
                .cpu()
            )
            if combined_mask_idx_tensor is not None and combined_mask_idx_tensor.numel() > 0:
                idx_cpu = combined_mask_idx_tensor.cpu()
                self.aggregation_attn_weights[:, :, :, idx_cpu] = 0
        else:
            self.intra_attn_weights = {}
            self.inter_attn_weights = None
            self.temporal_attn_weights = None
            self.aggregation_attn_weights = None
            self.frequency_attn_weights = None

        if capture_attn_output:
            self.intra_attn_outputs = self.spatial_transformer.intra_attn_outputs
            self.inter_attn_outputs = self.spatial_transformer.inter_attn_outputs
            self.temporal_attn_output = self.temporal_transformer.attn_output
            self.frequency_attn_output = self.frequency_decoder.attn_output
        else:
            self.intra_attn_outputs = {}
            self.inter_attn_outputs = None
            self.temporal_attn_output = None
            self.frequency_attn_output = None

        return spectrum


class HierarchicalCoarseToFineSpectrumTransformer(nn.Module):
    """Hierarchical encoder with explicit coarse-to-fine spectrum decoding."""

    def __init__(
        self,
        marker_dim,
        spatial_dim,
        temporal_dim,
        spatial_num_heads,
        temporal_num_heads,
        fc_dim,
        output_dim,
        dropout,
        part_mapping,
        agg_num_heads=4,
        num_temporal_layers=1,
        coarse_output_dim=64,
    ):
        super().__init__()
        self.output_dim = output_dim
        self.coarse_output_dim = coarse_output_dim

        self.spatial_transformer = TwoStageSpatialAttention(
            marker_dim=marker_dim,
            spatial_dim=spatial_dim,
            num_heads=spatial_num_heads,
            dropout=dropout,
            part_mapping=part_mapping,
        )
        self.temporal_transformer = TemporalTransformer(
            spatial_dim,
            temporal_dim,
            temporal_num_heads,
            dropout,
            num_layers=num_temporal_layers,
        )
        self.agg_query_token = nn.Parameter(torch.randn(1, 1, temporal_dim))
        self.agg_attn = nn.MultiheadAttention(
            embed_dim=temporal_dim,
            num_heads=agg_num_heads,
            dropout=dropout,
            batch_first=False,
        )
        self.coarse_frequency_decoder = FrequencyTokenSpectrumHead(
            embed_dim=temporal_dim,
            num_heads=agg_num_heads,
            fc_dim=fc_dim,
            output_dim=coarse_output_dim,
            dropout=dropout,
        )
        self.detail_frequency_decoder = FrequencyTokenSpectrumHead(
            embed_dim=temporal_dim,
            num_heads=agg_num_heads,
            fc_dim=fc_dim,
            output_dim=output_dim,
            dropout=dropout,
        )
        self.detail_query_projection = nn.Linear(1, temporal_dim)

        self.intra_attn_weights = {}
        self.inter_attn_weights = None
        self.temporal_attn_weights = None
        self.aggregation_attn_weights = None
        self.frequency_attn_weights = None
        self.coarse_frequency_attn_weights = None
        self.detail_frequency_attn_weights = None

        self.intra_attn_outputs = {}
        self.inter_attn_outputs = None
        self.temporal_attn_output = None
        self.aggregation_attn_output = None
        self.frequency_attn_output = None
        self.coarse_frequency_attn_output = None
        self.detail_frequency_attn_output = None

        self.coarse_pred_low = None
        self.coarse_pred = None
        self.detail_pred = None

    def forward(
        self,
        x,
        need_attn=False,
        average_attn_weights=False,
        capture_attn_output=False,
        part_mask=None,
        temporal_zero_parts: Optional[Sequence[int]] = None,
    ):
        part_mask_tensor = None
        masked_marker_idx_tensor = None
        if part_mask is not None:
            part_mask_tensor = torch.as_tensor(part_mask, dtype=torch.bool, device=x.device)
            expected_parts = len(self.spatial_transformer.part_indices)
            if part_mask_tensor.numel() != expected_parts:
                raise ValueError(
                    f"part_mask length {part_mask_tensor.numel()} does not match expected parts {expected_parts}."
                )
            masked_markers = []
            for keep_flag, marker_idxs in zip(part_mask_tensor.tolist(), self.spatial_transformer.part_indices):
                if not keep_flag:
                    masked_markers.extend(int(idx) for idx in marker_idxs)
            if masked_markers:
                masked_marker_idx_tensor = torch.as_tensor(masked_markers, dtype=torch.long, device=x.device)

        temporal_zero_marker_idx_tensor = None
        if temporal_zero_parts is not None:
            temporal_zero_list: List[int] = []
            for part_idx in temporal_zero_parts:
                if part_idx < 0 or part_idx >= len(self.spatial_transformer.part_indices):
                    raise IndexError(
                        f"temporal_zero_parts index {part_idx} out of range (0-{len(self.spatial_transformer.part_indices) - 1})."
                    )
                temporal_zero_list.extend(int(idx) for idx in self.spatial_transformer.part_indices[part_idx])
            if temporal_zero_list:
                temporal_zero_marker_idx_tensor = torch.as_tensor(
                    sorted(set(temporal_zero_list)), dtype=torch.long, device=x.device
                )

        s = self.spatial_transformer(
            x,
            need_attn=need_attn,
            capture_attn_output=capture_attn_output,
            part_mask=part_mask_tensor,
        )
        if masked_marker_idx_tensor is not None and masked_marker_idx_tensor.numel() > 0:
            s = s.clone()
            s.index_fill_(2, masked_marker_idx_tensor, 0.0)
        if temporal_zero_marker_idx_tensor is not None and temporal_zero_marker_idx_tensor.numel() > 0:
            s = s.clone()
            s.index_fill_(2, temporal_zero_marker_idx_tensor, 0.0)

        t = self.temporal_transformer(
            s,
            need_attn=need_attn,
            average_attn_weights=average_attn_weights,
            capture_attn_output=capture_attn_output,
        )
        if masked_marker_idx_tensor is not None and masked_marker_idx_tensor.numel() > 0:
            t = t.clone()
            t.index_fill_(2, masked_marker_idx_tensor, 0.0)
        if temporal_zero_marker_idx_tensor is not None and temporal_zero_marker_idx_tensor.numel() > 0:
            t = t.clone()
            t.index_fill_(2, temporal_zero_marker_idx_tensor, 0.0)

        B, L, N, E = t.shape
        kv_input = t.permute(2, 0, 1, 3).contiguous().view(N, B * L, E)
        query = self.agg_query_token.expand(-1, B * L, -1)
        key_padding_mask = None
        marker_mask = None
        combined_mask_idx_tensor = None
        if masked_marker_idx_tensor is not None and masked_marker_idx_tensor.numel() > 0:
            combined_mask_idx_tensor = masked_marker_idx_tensor
        if temporal_zero_marker_idx_tensor is not None and temporal_zero_marker_idx_tensor.numel() > 0:
            if combined_mask_idx_tensor is None:
                combined_mask_idx_tensor = temporal_zero_marker_idx_tensor
            else:
                combined_mask_idx_tensor = torch.unique(
                    torch.cat([combined_mask_idx_tensor, temporal_zero_marker_idx_tensor])
                )
        if combined_mask_idx_tensor is not None and combined_mask_idx_tensor.numel() > 0:
            marker_mask = torch.zeros(N, dtype=torch.bool, device=x.device)
            marker_mask[combined_mask_idx_tensor] = True
            key_padding_mask = marker_mask.unsqueeze(0).expand(B * L, -1)

        agg_out, agg_attn_w = self.agg_attn(
            query=query,
            key=kv_input,
            value=kv_input,
            need_weights=need_attn,
            average_attn_weights=average_attn_weights,
            key_padding_mask=key_padding_mask,
        )
        if marker_mask is not None and bool(marker_mask.all()):
            agg_out = torch.zeros_like(agg_out)
            if need_attn and agg_attn_w is not None:
                agg_attn_w = torch.zeros_like(agg_attn_w)
        frame_tokens = agg_out.squeeze(0).view(B, L, E)
        if capture_attn_output:
            self.aggregation_attn_output = frame_tokens.detach().cpu()
        else:
            self.aggregation_attn_output = None

        coarse_pred_low = self.coarse_frequency_decoder(
            frame_tokens,
            need_attn=need_attn,
            average_attn_weights=average_attn_weights,
            capture_attn_output=capture_attn_output,
        )
        coarse_pred = F.interpolate(
            coarse_pred_low.unsqueeze(1),
            size=self.output_dim,
            mode="linear",
            align_corners=False,
        ).squeeze(1)

        coarse_condition = self.detail_query_projection(coarse_pred.unsqueeze(-1))
        detail_base_queries = self.detail_frequency_decoder.frequency_queries.squeeze(1)
        detail_query_tokens = detail_base_queries.unsqueeze(0).expand(B, -1, -1) + coarse_condition
        detail_pred = self.detail_frequency_decoder(
            frame_tokens,
            need_attn=need_attn,
            average_attn_weights=average_attn_weights,
            capture_attn_output=capture_attn_output,
            query_tokens=detail_query_tokens,
        )
        spectrum = coarse_pred + detail_pred

        self.coarse_pred_low = coarse_pred_low
        self.coarse_pred = coarse_pred
        self.detail_pred = detail_pred

        if need_attn:
            self.intra_attn_weights = self.spatial_transformer.intra_attn_weights
            self.inter_attn_weights = self.spatial_transformer.inter_attn_weights
            self.temporal_attn_weights = self.temporal_transformer.attn_weights
            num_heads = self.agg_attn.num_heads
            key_len = kv_input.size(0)
            self.aggregation_attn_weights = (
                agg_attn_w.detach()
                .view(B, L, num_heads, 1, key_len)
                .squeeze(3)
                .cpu()
            )
            if combined_mask_idx_tensor is not None and combined_mask_idx_tensor.numel() > 0:
                idx_cpu = combined_mask_idx_tensor.cpu()
                self.aggregation_attn_weights[:, :, :, idx_cpu] = 0
            self.coarse_frequency_attn_weights = self.coarse_frequency_decoder.attn_weights
            self.detail_frequency_attn_weights = self.detail_frequency_decoder.attn_weights
            self.frequency_attn_weights = self.detail_frequency_attn_weights
        else:
            self.intra_attn_weights = {}
            self.inter_attn_weights = None
            self.temporal_attn_weights = None
            self.aggregation_attn_weights = None
            self.coarse_frequency_attn_weights = None
            self.detail_frequency_attn_weights = None
            self.frequency_attn_weights = None

        if capture_attn_output:
            self.intra_attn_outputs = self.spatial_transformer.intra_attn_outputs
            self.inter_attn_outputs = self.spatial_transformer.inter_attn_outputs
            self.temporal_attn_output = self.temporal_transformer.attn_output
            self.coarse_frequency_attn_output = self.coarse_frequency_decoder.attn_output
            self.detail_frequency_attn_output = self.detail_frequency_decoder.attn_output
            self.frequency_attn_output = self.detail_frequency_attn_output
        else:
            self.intra_attn_outputs = {}
            self.inter_attn_outputs = None
            self.temporal_attn_output = None
            self.coarse_frequency_attn_output = None
            self.detail_frequency_attn_output = None
            self.frequency_attn_output = None

        return spectrum


class PartDopplerRenderer(nn.Module):
    """Render a coarse spectrum from part-level Doppler traces."""

    def __init__(self, part_mapping, frequency_axis, bandwidth_min_hz=3.0):
        super().__init__()
        if isinstance(part_mapping, dict):
            self.part_indices = [list(indices) for indices in part_mapping.values()]
        else:
            self.part_indices = [list(indices) for indices in part_mapping]
        self.num_parts = len(self.part_indices)

        freq_axis = torch.as_tensor(frequency_axis, dtype=torch.float32)
        if freq_axis.ndim != 1:
            raise ValueError(f"frequency_axis must be 1D, got shape {tuple(freq_axis.shape)}")
        self.register_buffer("frequency_axis", freq_axis)
        self.bandwidth_min_hz = float(bandwidth_min_hz)

        hidden_dim = max(16, self.num_parts * 4)
        self.param_head = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2),
        )
        self.visibility_head = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, doppler_hz):
        if doppler_hz.ndim == 4 and doppler_hz.shape[-1] == 1:
            doppler_hz = doppler_hz.squeeze(-1)
        if doppler_hz.ndim != 3:
            raise ValueError(
                f"doppler_hz must have shape [B, L, N] or [B, L, N, 1], got {tuple(doppler_hz.shape)}."
            )

        part_traces = []
        for marker_indices in self.part_indices:
            idx_tensor = torch.as_tensor(marker_indices, dtype=torch.long, device=doppler_hz.device)
            part_traces.append(doppler_hz.index_select(dim=2, index=idx_tensor).mean(dim=2))
        part_doppler_trace = torch.stack(part_traces, dim=-1)  # [B, L, P]

        abs_trace = part_doppler_trace.abs()
        part_summary = torch.stack(
            [
                abs_trace.mean(dim=1),
                part_doppler_trace.std(dim=1, unbiased=False),
                abs_trace.max(dim=1).values,
            ],
            dim=-1,
        )  # [B, P, 3]

        raw_params = self.param_head(part_summary)
        part_amplitudes = F.softplus(raw_params[..., 0])
        part_bandwidths = self.bandwidth_min_hz + F.softplus(raw_params[..., 1])
        normalized_abs_trace = abs_trace / abs_trace.mean(dim=1, keepdim=True).clamp_min(1e-6)
        visibility_features = torch.stack(
            [part_doppler_trace, abs_trace, normalized_abs_trace],
            dim=-1,
        )  # [B, L, P, 3]
        part_visibility = torch.sigmoid(self.visibility_head(visibility_features).squeeze(-1))
        part_visibility = part_visibility.permute(0, 2, 1).contiguous()       # [B, P, L]

        trace = part_doppler_trace.permute(0, 2, 1).unsqueeze(-1)              # [B, P, L, 1]
        sigma = part_bandwidths.unsqueeze(-1).unsqueeze(-1).clamp_min(1e-6)    # [B, P, 1, 1]
        amplitude = part_amplitudes.unsqueeze(-1).unsqueeze(-1)                # [B, P, 1, 1]
        visibility = part_visibility.unsqueeze(-1)                              # [B, P, L, 1]
        freq_axis = self.frequency_axis.view(1, 1, 1, -1)                      # [1, 1, 1, F]

        kernels = torch.exp(-0.5 * ((freq_axis - trace) / sigma) ** 2)
        per_part_contrib_mag = (amplitude * visibility * kernels).mean(dim=2)  # [B, P, F]
        return per_part_contrib_mag, part_amplitudes, part_bandwidths, part_doppler_trace, part_visibility


class HierarchicalPhysicsResidualSpectrumTransformer(nn.Module):
    """Physics-rendered coarse spectrum with neural residual refinement."""

    def __init__(
        self,
        marker_dim,
        spatial_dim,
        temporal_dim,
        spatial_num_heads,
        temporal_num_heads,
        fc_dim,
        output_dim,
        dropout,
        part_mapping,
        radar_frequency_axis,
        sxx_mean,
        sxx_scale,
        agg_num_heads=4,
        num_temporal_layers=1,
        bandwidth_min_hz=3.0,
        renderer_eps=1e-6,
        coarse_alpha_init=0.9,
    ):
        super().__init__()
        self.output_dim = output_dim
        self.renderer_eps = float(renderer_eps)
        init_alpha = min(max(float(coarse_alpha_init), 1e-4), 1.0 - 1e-4)
        self.coarse_alpha_logit = nn.Parameter(
            torch.tensor(math.log(init_alpha / (1.0 - init_alpha)), dtype=torch.float32)
        )

        self.spatial_transformer = TwoStageSpatialAttention(
            marker_dim=marker_dim,
            spatial_dim=spatial_dim,
            num_heads=spatial_num_heads,
            dropout=dropout,
            part_mapping=part_mapping,
        )
        self.temporal_transformer = TemporalTransformer(
            spatial_dim,
            temporal_dim,
            temporal_num_heads,
            dropout,
            num_layers=num_temporal_layers,
        )
        self.agg_query_token = nn.Parameter(torch.randn(1, 1, temporal_dim))
        self.agg_attn = nn.MultiheadAttention(
            embed_dim=temporal_dim,
            num_heads=agg_num_heads,
            dropout=dropout,
            batch_first=False,
        )

        self.physics_renderer = PartDopplerRenderer(
            part_mapping=part_mapping,
            frequency_axis=radar_frequency_axis,
            bandwidth_min_hz=bandwidth_min_hz,
        )
        self.part_context_proj = nn.Linear(output_dim, temporal_dim)
        self.detail_frequency_decoder = FrequencyTokenSpectrumHead(
            embed_dim=temporal_dim,
            num_heads=agg_num_heads,
            fc_dim=fc_dim,
            output_dim=output_dim,
            dropout=dropout,
        )
        self.detail_query_projection = nn.Linear(1, temporal_dim)

        self.register_buffer("sxx_mean", torch.tensor(float(sxx_mean), dtype=torch.float32))
        self.register_buffer("sxx_scale", torch.tensor(float(sxx_scale), dtype=torch.float32))

        self.intra_attn_weights = {}
        self.inter_attn_weights = None
        self.temporal_attn_weights = None
        self.aggregation_attn_weights = None
        self.frequency_attn_weights = None
        self.detail_frequency_attn_weights = None
        self.coarse_frequency_attn_weights = None

        self.intra_attn_outputs = {}
        self.inter_attn_outputs = None
        self.temporal_attn_output = None
        self.aggregation_attn_output = None
        self.frequency_attn_output = None
        self.detail_frequency_attn_output = None
        self.coarse_frequency_attn_output = None

        self.coarse_mag = None
        self.coarse_db = None
        self.coarse_norm = None
        self.detail_norm = None
        self.final_norm = None
        self.per_part_contrib_mag = None
        self.part_amplitudes = None
        self.part_bandwidths = None
        self.part_doppler_trace = None
        self.part_visibility = None
        self.coarse_alpha = None
        self.coarse_pred = None
        self.detail_pred = None
        self.coarse_pred_low = None

    def _normalize_sxx_db(self, sxx_db):
        return (sxx_db - self.sxx_mean) / self.sxx_scale.clamp_min(1e-8)

    def forward(
        self,
        inputs,
        need_attn=False,
        average_attn_weights=False,
        capture_attn_output=False,
        part_mask=None,
        temporal_zero_parts: Optional[Sequence[int]] = None,
    ):
        if not isinstance(inputs, dict):
            raise ValueError("hierarchical_v4 expects inputs as a dict with keys 'xyz_local' and 'doppler_hz'.")
        if "xyz_local" not in inputs or "doppler_hz" not in inputs:
            raise KeyError("hierarchical_v4 inputs must contain 'xyz_local' and 'doppler_hz'.")

        x = inputs["xyz_local"]
        doppler_hz = inputs["doppler_hz"]

        (
            per_part_contrib_mag,
            part_amplitudes,
            part_bandwidths,
            part_doppler_trace,
            part_visibility,
        ) = self.physics_renderer(doppler_hz)
        coarse_mag = per_part_contrib_mag.sum(dim=1)
        coarse_db = 20.0 * torch.log10(coarse_mag + self.renderer_eps)
        coarse_norm = self._normalize_sxx_db(coarse_db)

        part_mask_tensor = None
        masked_marker_idx_tensor = None
        if part_mask is not None:
            part_mask_tensor = torch.as_tensor(part_mask, dtype=torch.bool, device=x.device)
            expected_parts = len(self.spatial_transformer.part_indices)
            if part_mask_tensor.numel() != expected_parts:
                raise ValueError(
                    f"part_mask length {part_mask_tensor.numel()} does not match expected parts {expected_parts}."
                )
            masked_markers = []
            for keep_flag, marker_idxs in zip(part_mask_tensor.tolist(), self.spatial_transformer.part_indices):
                if not keep_flag:
                    masked_markers.extend(int(idx) for idx in marker_idxs)
            if masked_markers:
                masked_marker_idx_tensor = torch.as_tensor(masked_markers, dtype=torch.long, device=x.device)

        temporal_zero_marker_idx_tensor = None
        if temporal_zero_parts is not None:
            temporal_zero_list: List[int] = []
            for part_idx in temporal_zero_parts:
                if part_idx < 0 or part_idx >= len(self.spatial_transformer.part_indices):
                    raise IndexError(
                        f"temporal_zero_parts index {part_idx} out of range (0-{len(self.spatial_transformer.part_indices) - 1})."
                    )
                temporal_zero_list.extend(int(idx) for idx in self.spatial_transformer.part_indices[part_idx])
            if temporal_zero_list:
                temporal_zero_marker_idx_tensor = torch.as_tensor(
                    sorted(set(temporal_zero_list)), dtype=torch.long, device=x.device
                )

        s = self.spatial_transformer(
            x,
            need_attn=need_attn,
            capture_attn_output=capture_attn_output,
            part_mask=part_mask_tensor,
        )
        if masked_marker_idx_tensor is not None and masked_marker_idx_tensor.numel() > 0:
            s = s.clone()
            s.index_fill_(2, masked_marker_idx_tensor, 0.0)
        if temporal_zero_marker_idx_tensor is not None and temporal_zero_marker_idx_tensor.numel() > 0:
            s = s.clone()
            s.index_fill_(2, temporal_zero_marker_idx_tensor, 0.0)

        t = self.temporal_transformer(
            s,
            need_attn=need_attn,
            average_attn_weights=average_attn_weights,
            capture_attn_output=capture_attn_output,
        )
        if masked_marker_idx_tensor is not None and masked_marker_idx_tensor.numel() > 0:
            t = t.clone()
            t.index_fill_(2, masked_marker_idx_tensor, 0.0)
        if temporal_zero_marker_idx_tensor is not None and temporal_zero_marker_idx_tensor.numel() > 0:
            t = t.clone()
            t.index_fill_(2, temporal_zero_marker_idx_tensor, 0.0)

        B, L, N, E = t.shape
        kv_input = t.permute(2, 0, 1, 3).contiguous().view(N, B * L, E)
        query = self.agg_query_token.expand(-1, B * L, -1)
        key_padding_mask = None
        marker_mask = None
        combined_mask_idx_tensor = None
        if masked_marker_idx_tensor is not None and masked_marker_idx_tensor.numel() > 0:
            combined_mask_idx_tensor = masked_marker_idx_tensor
        if temporal_zero_marker_idx_tensor is not None and temporal_zero_marker_idx_tensor.numel() > 0:
            if combined_mask_idx_tensor is None:
                combined_mask_idx_tensor = temporal_zero_marker_idx_tensor
            else:
                combined_mask_idx_tensor = torch.unique(
                    torch.cat([combined_mask_idx_tensor, temporal_zero_marker_idx_tensor])
                )
        if combined_mask_idx_tensor is not None and combined_mask_idx_tensor.numel() > 0:
            marker_mask = torch.zeros(N, dtype=torch.bool, device=x.device)
            marker_mask[combined_mask_idx_tensor] = True
            key_padding_mask = marker_mask.unsqueeze(0).expand(B * L, -1)

        agg_out, agg_attn_w = self.agg_attn(
            query=query,
            key=kv_input,
            value=kv_input,
            need_weights=need_attn,
            average_attn_weights=average_attn_weights,
            key_padding_mask=key_padding_mask,
        )
        if marker_mask is not None and bool(marker_mask.all()):
            agg_out = torch.zeros_like(agg_out)
            if need_attn and agg_attn_w is not None:
                agg_attn_w = torch.zeros_like(agg_attn_w)
        frame_tokens = agg_out.squeeze(0).view(B, L, E)
        if capture_attn_output:
            self.aggregation_attn_output = frame_tokens.detach().cpu()
        else:
            self.aggregation_attn_output = None

        part_tokens = self.part_context_proj(per_part_contrib_mag)
        detail_memory = torch.cat([frame_tokens, part_tokens], dim=1)
        coarse_condition = self.detail_query_projection(coarse_norm.detach().unsqueeze(-1))
        detail_base_queries = self.detail_frequency_decoder.frequency_queries.squeeze(1)
        detail_query_tokens = detail_base_queries.unsqueeze(0).expand(B, -1, -1) + coarse_condition
        detail_norm = self.detail_frequency_decoder(
            detail_memory,
            need_attn=need_attn,
            average_attn_weights=average_attn_weights,
            capture_attn_output=capture_attn_output,
            query_tokens=detail_query_tokens,
        )
        coarse_alpha = torch.sigmoid(self.coarse_alpha_logit).to(dtype=coarse_norm.dtype, device=coarse_norm.device)
        final_norm = coarse_alpha * coarse_norm + detail_norm

        self.coarse_mag = coarse_mag
        self.coarse_db = coarse_db
        self.coarse_norm = coarse_norm
        self.detail_norm = detail_norm
        self.final_norm = final_norm
        self.per_part_contrib_mag = per_part_contrib_mag
        self.part_amplitudes = part_amplitudes
        self.part_bandwidths = part_bandwidths
        self.part_doppler_trace = part_doppler_trace
        self.part_visibility = part_visibility
        self.coarse_alpha = coarse_alpha.view(1, 1).expand(B, 1)
        self.coarse_pred = self.coarse_alpha * coarse_norm
        self.detail_pred = detail_norm
        self.coarse_pred_low = None

        if need_attn:
            self.intra_attn_weights = self.spatial_transformer.intra_attn_weights
            self.inter_attn_weights = self.spatial_transformer.inter_attn_weights
            self.temporal_attn_weights = self.temporal_transformer.attn_weights
            num_heads = self.agg_attn.num_heads
            key_len = kv_input.size(0)
            self.aggregation_attn_weights = (
                agg_attn_w.detach()
                .view(B, L, num_heads, 1, key_len)
                .squeeze(3)
                .cpu()
            )
            if combined_mask_idx_tensor is not None and combined_mask_idx_tensor.numel() > 0:
                idx_cpu = combined_mask_idx_tensor.cpu()
                self.aggregation_attn_weights[:, :, :, idx_cpu] = 0
            self.detail_frequency_attn_weights = self.detail_frequency_decoder.attn_weights
            self.frequency_attn_weights = self.detail_frequency_attn_weights
            self.coarse_frequency_attn_weights = None
        else:
            self.intra_attn_weights = {}
            self.inter_attn_weights = None
            self.temporal_attn_weights = None
            self.aggregation_attn_weights = None
            self.detail_frequency_attn_weights = None
            self.frequency_attn_weights = None
            self.coarse_frequency_attn_weights = None

        if capture_attn_output:
            self.intra_attn_outputs = self.spatial_transformer.intra_attn_outputs
            self.inter_attn_outputs = self.spatial_transformer.inter_attn_outputs
            self.temporal_attn_output = self.temporal_transformer.attn_output
            self.detail_frequency_attn_output = self.detail_frequency_decoder.attn_output
            self.frequency_attn_output = self.detail_frequency_attn_output
            self.coarse_frequency_attn_output = None
        else:
            self.intra_attn_outputs = {}
            self.inter_attn_outputs = None
            self.temporal_attn_output = None
            self.detail_frequency_attn_output = None
            self.frequency_attn_output = None
            self.coarse_frequency_attn_output = None

        return final_norm


class HierarchicalPhysicsGuidedSpectrumTransformer(nn.Module):
    """Teacher-conditioned student decoder without additive coarse shortcut."""

    def __init__(
        self,
        marker_dim,
        spatial_dim,
        temporal_dim,
        spatial_num_heads,
        temporal_num_heads,
        fc_dim,
        output_dim,
        dropout,
        part_mapping,
        radar_frequency_axis,
        sxx_mean,
        sxx_scale,
        agg_num_heads=4,
        num_temporal_layers=1,
        bandwidth_min_hz=3.0,
        renderer_eps=1e-6,
    ):
        super().__init__()
        self.output_dim = output_dim
        self.renderer_eps = float(renderer_eps)
        self.physics_teacher_guided = True

        self.spatial_transformer = TwoStageSpatialAttention(
            marker_dim=marker_dim,
            spatial_dim=spatial_dim,
            num_heads=spatial_num_heads,
            dropout=dropout,
            part_mapping=part_mapping,
        )
        self.temporal_transformer = TemporalTransformer(
            spatial_dim,
            temporal_dim,
            temporal_num_heads,
            dropout,
            num_layers=num_temporal_layers,
        )
        self.agg_query_token = nn.Parameter(torch.randn(1, 1, temporal_dim))
        self.agg_attn = nn.MultiheadAttention(
            embed_dim=temporal_dim,
            num_heads=agg_num_heads,
            dropout=dropout,
            batch_first=False,
        )

        self.physics_renderer = PartDopplerRenderer(
            part_mapping=part_mapping,
            frequency_axis=radar_frequency_axis,
            bandwidth_min_hz=bandwidth_min_hz,
        )
        self.coarse_token_proj = nn.Linear(1, temporal_dim)
        self.part_context_proj = nn.Linear(output_dim, temporal_dim)
        self.student_frequency_decoder = FrequencyTokenSpectrumHead(
            embed_dim=temporal_dim,
            num_heads=agg_num_heads,
            fc_dim=fc_dim,
            output_dim=output_dim,
            dropout=dropout,
        )
        self.teacher_query_projection = nn.Linear(1, temporal_dim)

        self.register_buffer("sxx_mean", torch.tensor(float(sxx_mean), dtype=torch.float32))
        self.register_buffer("sxx_scale", torch.tensor(float(sxx_scale), dtype=torch.float32))

        self.intra_attn_weights = {}
        self.inter_attn_weights = None
        self.temporal_attn_weights = None
        self.aggregation_attn_weights = None
        self.frequency_attn_weights = None
        self.detail_frequency_attn_weights = None
        self.coarse_frequency_attn_weights = None

        self.intra_attn_outputs = {}
        self.inter_attn_outputs = None
        self.temporal_attn_output = None
        self.aggregation_attn_output = None
        self.frequency_attn_output = None
        self.detail_frequency_attn_output = None
        self.coarse_frequency_attn_output = None

        self.coarse_mag = None
        self.coarse_db = None
        self.coarse_norm = None
        self.coarse_norm_teacher = None
        self.detail_norm = None
        self.final_norm = None
        self.final_student_norm = None
        self.per_part_contrib_mag = None
        self.part_amplitudes = None
        self.part_bandwidths = None
        self.part_doppler_trace = None
        self.part_visibility = None
        self.coarse_alpha = None
        self.coarse_pred = None
        self.detail_pred = None
        self.coarse_pred_low = None

    def _normalize_sxx_db(self, sxx_db):
        return (sxx_db - self.sxx_mean) / self.sxx_scale.clamp_min(1e-8)

    def forward(
        self,
        inputs,
        need_attn=False,
        average_attn_weights=False,
        capture_attn_output=False,
        part_mask=None,
        temporal_zero_parts: Optional[Sequence[int]] = None,
    ):
        if not isinstance(inputs, dict):
            raise ValueError("hierarchical_v4_2 expects inputs as a dict with keys 'xyz_local' and 'doppler_hz'.")
        if "xyz_local" not in inputs or "doppler_hz" not in inputs:
            raise KeyError("hierarchical_v4_2 inputs must contain 'xyz_local' and 'doppler_hz'.")

        x = inputs["xyz_local"]
        doppler_hz = inputs["doppler_hz"]

        (
            per_part_contrib_mag,
            part_amplitudes,
            part_bandwidths,
            part_doppler_trace,
            part_visibility,
        ) = self.physics_renderer(doppler_hz)
        coarse_mag = per_part_contrib_mag.sum(dim=1)
        coarse_db = 20.0 * torch.log10(coarse_mag + self.renderer_eps)
        coarse_norm_teacher = self._normalize_sxx_db(coarse_db)

        part_mask_tensor = None
        masked_marker_idx_tensor = None
        if part_mask is not None:
            part_mask_tensor = torch.as_tensor(part_mask, dtype=torch.bool, device=x.device)
            expected_parts = len(self.spatial_transformer.part_indices)
            if part_mask_tensor.numel() != expected_parts:
                raise ValueError(
                    f"part_mask length {part_mask_tensor.numel()} does not match expected parts {expected_parts}."
                )
            masked_markers = []
            for keep_flag, marker_idxs in zip(part_mask_tensor.tolist(), self.spatial_transformer.part_indices):
                if not keep_flag:
                    masked_markers.extend(int(idx) for idx in marker_idxs)
            if masked_markers:
                masked_marker_idx_tensor = torch.as_tensor(masked_markers, dtype=torch.long, device=x.device)

        temporal_zero_marker_idx_tensor = None
        if temporal_zero_parts is not None:
            temporal_zero_list: List[int] = []
            for part_idx in temporal_zero_parts:
                if part_idx < 0 or part_idx >= len(self.spatial_transformer.part_indices):
                    raise IndexError(
                        f"temporal_zero_parts index {part_idx} out of range (0-{len(self.spatial_transformer.part_indices) - 1})."
                    )
                temporal_zero_list.extend(int(idx) for idx in self.spatial_transformer.part_indices[part_idx])
            if temporal_zero_list:
                temporal_zero_marker_idx_tensor = torch.as_tensor(
                    sorted(set(temporal_zero_list)), dtype=torch.long, device=x.device
                )

        s = self.spatial_transformer(
            x,
            need_attn=need_attn,
            capture_attn_output=capture_attn_output,
            part_mask=part_mask_tensor,
        )
        if masked_marker_idx_tensor is not None and masked_marker_idx_tensor.numel() > 0:
            s = s.clone()
            s.index_fill_(2, masked_marker_idx_tensor, 0.0)
        if temporal_zero_marker_idx_tensor is not None and temporal_zero_marker_idx_tensor.numel() > 0:
            s = s.clone()
            s.index_fill_(2, temporal_zero_marker_idx_tensor, 0.0)

        t = self.temporal_transformer(
            s,
            need_attn=need_attn,
            average_attn_weights=average_attn_weights,
            capture_attn_output=capture_attn_output,
        )
        if masked_marker_idx_tensor is not None and masked_marker_idx_tensor.numel() > 0:
            t = t.clone()
            t.index_fill_(2, masked_marker_idx_tensor, 0.0)
        if temporal_zero_marker_idx_tensor is not None and temporal_zero_marker_idx_tensor.numel() > 0:
            t = t.clone()
            t.index_fill_(2, temporal_zero_marker_idx_tensor, 0.0)

        B, L, N, E = t.shape
        kv_input = t.permute(2, 0, 1, 3).contiguous().view(N, B * L, E)
        query = self.agg_query_token.expand(-1, B * L, -1)
        key_padding_mask = None
        marker_mask = None
        combined_mask_idx_tensor = None
        if masked_marker_idx_tensor is not None and masked_marker_idx_tensor.numel() > 0:
            combined_mask_idx_tensor = masked_marker_idx_tensor
        if temporal_zero_marker_idx_tensor is not None and temporal_zero_marker_idx_tensor.numel() > 0:
            if combined_mask_idx_tensor is None:
                combined_mask_idx_tensor = temporal_zero_marker_idx_tensor
            else:
                combined_mask_idx_tensor = torch.unique(
                    torch.cat([combined_mask_idx_tensor, temporal_zero_marker_idx_tensor])
                )
        if combined_mask_idx_tensor is not None and combined_mask_idx_tensor.numel() > 0:
            marker_mask = torch.zeros(N, dtype=torch.bool, device=x.device)
            marker_mask[combined_mask_idx_tensor] = True
            key_padding_mask = marker_mask.unsqueeze(0).expand(B * L, -1)

        agg_out, agg_attn_w = self.agg_attn(
            query=query,
            key=kv_input,
            value=kv_input,
            need_weights=need_attn,
            average_attn_weights=average_attn_weights,
            key_padding_mask=key_padding_mask,
        )
        if marker_mask is not None and bool(marker_mask.all()):
            agg_out = torch.zeros_like(agg_out)
            if need_attn and agg_attn_w is not None:
                agg_attn_w = torch.zeros_like(agg_attn_w)
        frame_tokens = agg_out.squeeze(0).view(B, L, E)
        if capture_attn_output:
            self.aggregation_attn_output = frame_tokens.detach().cpu()
        else:
            self.aggregation_attn_output = None

        coarse_tokens = self.coarse_token_proj(coarse_norm_teacher.unsqueeze(-1))
        part_tokens = self.part_context_proj(per_part_contrib_mag)
        student_memory = torch.cat([frame_tokens, coarse_tokens, part_tokens], dim=1)
        teacher_condition = self.teacher_query_projection(coarse_norm_teacher.detach().unsqueeze(-1))
        student_base_queries = self.student_frequency_decoder.frequency_queries.squeeze(1)
        student_query_tokens = student_base_queries.unsqueeze(0).expand(B, -1, -1) + teacher_condition
        final_norm = self.student_frequency_decoder(
            student_memory,
            need_attn=need_attn,
            average_attn_weights=average_attn_weights,
            capture_attn_output=capture_attn_output,
            query_tokens=student_query_tokens,
        )

        self.coarse_mag = coarse_mag
        self.coarse_db = coarse_db
        self.coarse_norm = coarse_norm_teacher
        self.coarse_norm_teacher = coarse_norm_teacher
        self.detail_norm = None
        self.final_norm = final_norm
        self.final_student_norm = final_norm
        self.per_part_contrib_mag = per_part_contrib_mag
        self.part_amplitudes = part_amplitudes
        self.part_bandwidths = part_bandwidths
        self.part_doppler_trace = part_doppler_trace
        self.part_visibility = part_visibility
        self.coarse_alpha = None
        self.coarse_pred = coarse_norm_teacher
        self.detail_pred = None
        self.coarse_pred_low = None

        if need_attn:
            self.intra_attn_weights = self.spatial_transformer.intra_attn_weights
            self.inter_attn_weights = self.spatial_transformer.inter_attn_weights
            self.temporal_attn_weights = self.temporal_transformer.attn_weights
            num_heads = self.agg_attn.num_heads
            key_len = kv_input.size(0)
            self.aggregation_attn_weights = (
                agg_attn_w.detach()
                .view(B, L, num_heads, 1, key_len)
                .squeeze(3)
                .cpu()
            )
            if combined_mask_idx_tensor is not None and combined_mask_idx_tensor.numel() > 0:
                idx_cpu = combined_mask_idx_tensor.cpu()
                self.aggregation_attn_weights[:, :, :, idx_cpu] = 0
            self.detail_frequency_attn_weights = self.student_frequency_decoder.attn_weights
            self.frequency_attn_weights = self.detail_frequency_attn_weights
            self.coarse_frequency_attn_weights = None
        else:
            self.intra_attn_weights = {}
            self.inter_attn_weights = None
            self.temporal_attn_weights = None
            self.aggregation_attn_weights = None
            self.detail_frequency_attn_weights = None
            self.frequency_attn_weights = None
            self.coarse_frequency_attn_weights = None

        if capture_attn_output:
            self.intra_attn_outputs = self.spatial_transformer.intra_attn_outputs
            self.inter_attn_outputs = self.spatial_transformer.inter_attn_outputs
            self.temporal_attn_output = self.temporal_transformer.attn_output
            self.detail_frequency_attn_output = self.student_frequency_decoder.attn_output
            self.frequency_attn_output = self.detail_frequency_attn_output
            self.coarse_frequency_attn_output = None
        else:
            self.intra_attn_outputs = {}
            self.inter_attn_outputs = None
            self.temporal_attn_output = None
            self.detail_frequency_attn_output = None
            self.frequency_attn_output = None
            self.coarse_frequency_attn_output = None

        return final_norm


class NaiveModel(nn.Module):
    """
    Naive baseline model: Single-layer MLP with no attention mechanisms.

    Architecture:
    - Input: [B, L, N, D] where N=53 markers, D=3 (xyz)
    - Flatten each timestep: [B, L, N*D]
    - MLP: Linear(N*D → 512) → ReLU → Dropout → Linear(512 → output_dim)
    - Output: [B, L, output_dim] or [B, L] if output_dim=1

    This serves as a simple baseline without any spatial or temporal modeling.
    Each timestep is processed independently through the same MLP.
    """
    def __init__(self, marker_dim, output_dim, dropout=0.1, num_markers=None, **kwargs):
        super().__init__()
        self.output_dim = output_dim

        # Calculate input dimension: num_markers * marker_dim
        if num_markers is None:
            raise ValueError("NaiveModel requires num_markers to be specified")

        input_dim = num_markers * marker_dim
        hidden_dim = 512

        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x, **kwargs):
        """
        Forward pass.

        Args:
            x: Input tensor [B, L, N, D]
            **kwargs: Ignored (for compatibility with other models)

        Returns:
            Output tensor [B, L] if output_dim=1, else [B, L, output_dim]
        """
        B, L, N, D = x.shape

        # Flatten spatial dimension: [B, L, N, D] -> [B, L, N*D]
        x_flat = x.view(B, L, N * D)

        # Apply MLP independently to each timestep
        out = self.mlp(x_flat)  # [B, L, output_dim]

        return out.squeeze(-1) if self.output_dim == 1 else out


class NaiveWindowToSpectrumModel(nn.Module):
    """Direct window-to-spectrum baseline without spatial or temporal attention.

    Architecture:
    - Input: [B, L, N, D]
    - Shared frame encoder: flatten each frame to [N*D], then MLP to frame tokens [B, L, E]
    - Explicit time->frequency projection: Linear(L -> F) applied channel-wise on [B, E, L]
    - Shared per-bin head: Linear(E -> fc_dim -> 1) to produce spectrum [B, F]

    This keeps the direct-spectrum task semantics while remaining much simpler
    than the hierarchical_v2 encoder-decoder.
    """

    def __init__(
        self,
        marker_dim,
        output_dim,
        fc_dim,
        dropout=0.1,
        num_markers=None,
        temporal_dim=256,
        window_size=256,
        **kwargs,
    ):
        super().__init__()
        if num_markers is None:
            raise ValueError("NaiveWindowToSpectrumModel requires num_markers to be specified")

        self.output_dim = output_dim
        self.window_size = window_size
        input_dim = num_markers * marker_dim

        self.frame_encoder = nn.Sequential(
            nn.Linear(input_dim, fc_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fc_dim, temporal_dim),
        )
        self.frame_norm = nn.LayerNorm(temporal_dim)
        self.time_to_freq = nn.Linear(window_size, output_dim)
        self.output_head = nn.Sequential(
            nn.Linear(temporal_dim, fc_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fc_dim, 1),
        )

        # Keep the same public attributes used by inference utilities.
        self.intra_attn_weights = {}
        self.inter_attn_weights = None
        self.temporal_attn_weights = None
        self.aggregation_attn_weights = None
        self.frequency_attn_weights = None

        self.intra_attn_outputs = {}
        self.inter_attn_outputs = None
        self.temporal_attn_output = None
        self.aggregation_attn_output = None
        self.frequency_attn_output = None

    def forward(
        self,
        x,
        need_attn=False,
        average_attn_weights=False,
        capture_attn_output=False,
        **kwargs,
    ):
        del need_attn, average_attn_weights, kwargs

        B, L, N, D = x.shape
        if L != self.window_size:
            raise ValueError(
                f"NaiveWindowToSpectrumModel expects window_size={self.window_size}, got sequence length {L}."
            )

        x_flat = x.view(B, L, N * D)
        frame_tokens = self.frame_norm(self.frame_encoder(x_flat))          # [B, L, E]
        freq_tokens = self.time_to_freq(frame_tokens.transpose(1, 2))       # [B, E, F]
        freq_tokens = freq_tokens.transpose(1, 2).contiguous()              # [B, F, E]
        spectrum = self.output_head(freq_tokens).squeeze(-1)                # [B, F]

        # This model has no attention modules; clear compatibility attributes.
        self.intra_attn_weights = {}
        self.inter_attn_weights = None
        self.temporal_attn_weights = None
        self.aggregation_attn_weights = None
        self.frequency_attn_weights = None

        self.intra_attn_outputs = {}
        self.inter_attn_outputs = None
        self.temporal_attn_output = None
        self.aggregation_attn_output = None
        self.frequency_attn_output = None

        return spectrum


# ---------------------------------------------------------------------------
# Spec A: hierarchical_v5_dual_stream
# ---------------------------------------------------------------------------

class PartContextPooling(nn.Module):
    """Attention-based pooling from marker tokens to part tokens.

    For each body part, a learnable query cross-attends to the part's markers
    to produce one part token.  This replaces the hard mean-pooling used in
    TwoStageSpatialAttention.
    """

    def __init__(self, spatial_dim, part_indices, num_heads, dropout):
        super().__init__()
        self.part_indices = part_indices
        self.num_parts = len(part_indices)
        # One learnable query per part
        self.part_queries = nn.Parameter(torch.randn(self.num_parts, 1, spatial_dim))
        nn.init.xavier_uniform_(self.part_queries)
        self.cross_attn = nn.MultiheadAttention(
            spatial_dim, num_heads, dropout=dropout, batch_first=False,
        )
        self.ln_q = nn.LayerNorm(spatial_dim)
        self.ln_kv = nn.LayerNorm(spatial_dim)

    def forward(self, marker_tokens):
        """
        Args:
            marker_tokens: [BL, N, E]
        Returns:
            part_tokens: [BL, P, E]
        """
        BL, N, E = marker_tokens.shape
        parts_out = []
        for i, part_idxs in enumerate(self.part_indices):
            kv = marker_tokens[:, part_idxs, :]          # [BL, Ni, E]
            kv = self.ln_kv(kv).transpose(0, 1)          # [Ni, BL, E]
            q = self.part_queries[i:i+1].expand(-1, BL, -1)  # [1, BL, E]
            q = self.ln_q(q)
            out, _ = self.cross_attn(q, kv, kv, need_weights=False)  # [1, BL, E]
            parts_out.append(out.squeeze(0))              # [BL, E]
        return torch.stack(parts_out, dim=1)              # [BL, P, E]


class MarkerPartFusionBlock(nn.Module):
    """Fuse part context back into marker tokens without overwriting them.

    Supported modes:
      - cross_attention: markers query all part tokens, residual add
      - film: part tokens generate scale/shift applied element-wise
      - gated_add: sigmoid-gated addition of projected part token
    """

    def __init__(self, spatial_dim, part_indices, num_heads, dropout,
                 fusion_mode='cross_attention'):
        super().__init__()
        self.part_indices = part_indices
        self.fusion_mode = fusion_mode

        if fusion_mode == 'cross_attention':
            self.cross_attn = nn.MultiheadAttention(
                spatial_dim, num_heads, dropout=dropout, batch_first=False,
            )
            self.ln_q = nn.LayerNorm(spatial_dim)
            self.ln_kv = nn.LayerNorm(spatial_dim)
        elif fusion_mode == 'film':
            self.film_scale = nn.Linear(spatial_dim, spatial_dim)
            self.film_shift = nn.Linear(spatial_dim, spatial_dim)
            self.ln = nn.LayerNorm(spatial_dim)
        elif fusion_mode == 'gated_add':
            self.proj = nn.Linear(spatial_dim, spatial_dim)
            self.gate = nn.Sequential(
                nn.Linear(spatial_dim * 2, spatial_dim),
                nn.Sigmoid(),
            )
            self.ln = nn.LayerNorm(spatial_dim)
        else:
            raise ValueError(f"Unknown fusion_mode: {fusion_mode}")

    def forward(self, marker_tokens, part_tokens):
        """
        Args:
            marker_tokens: [BL, N, E]
            part_tokens:   [BL, P, E]
        Returns:
            updated_markers: [BL, N, E]  (residual from input)
        """
        if self.fusion_mode == 'cross_attention':
            # All markers query all part tokens
            BL, N, E = marker_tokens.shape
            q = self.ln_q(marker_tokens).transpose(0, 1)    # [N, BL, E]
            kv = self.ln_kv(part_tokens).transpose(0, 1)    # [P, BL, E]
            attn_out, _ = self.cross_attn(q, kv, kv, need_weights=False)  # [N, BL, E]
            return marker_tokens + attn_out.transpose(0, 1)  # [BL, N, E]

        elif self.fusion_mode == 'film':
            # Broadcast each part's scale/shift to its markers
            updated = marker_tokens.clone()
            h = self.ln(marker_tokens)
            for i, part_idxs in enumerate(self.part_indices):
                pt = part_tokens[:, i, :]                     # [BL, E]
                scale = self.film_scale(pt).unsqueeze(1) + 1  # [BL, 1, E]
                shift = self.film_shift(pt).unsqueeze(1)      # [BL, 1, E]
                updated[:, part_idxs, :] = h[:, part_idxs, :] * scale + shift
            return marker_tokens + (updated - marker_tokens)  # residual form

        else:  # gated_add
            updated = marker_tokens.clone()
            for i, part_idxs in enumerate(self.part_indices):
                pt = part_tokens[:, i, :].unsqueeze(1).expand(-1, len(part_idxs), -1)
                markers_i = marker_tokens[:, part_idxs, :]
                gate = self.gate(torch.cat([markers_i, pt], dim=-1))
                updated[:, part_idxs, :] = markers_i + gate * self.proj(pt)
            return updated


class DualStreamSpatialBlock(nn.Module):
    """One block of dual-stream spatial processing.

    1. Marker self-attention (full N-marker interaction)
    2. Part context pooling → inter-part self-attention
    3. Fusion: part context modulates marker tokens
    """

    def __init__(self, spatial_dim, num_heads, dropout, part_indices,
                 fusion_mode='cross_attention'):
        super().__init__()
        # Marker stream: full self-attention over all markers
        self.marker_layer = SpatialTransformerLayer(spatial_dim, num_heads, dropout)
        # Part context stream
        self.part_pool = PartContextPooling(spatial_dim, part_indices, num_heads, dropout)
        self.inter_part = nn.TransformerEncoderLayer(
            d_model=spatial_dim, nhead=num_heads,
            dim_feedforward=spatial_dim * 4, dropout=dropout,
            activation='gelu', batch_first=False, norm_first=True,
        )
        # Fusion
        self.fusion = MarkerPartFusionBlock(
            spatial_dim, part_indices, num_heads, dropout, fusion_mode,
        )

    def forward(self, marker_tokens):
        """
        Args:
            marker_tokens: [N, BL, E]  (seq-first for MHA compatibility)
        Returns:
            updated: [N, BL, E]
        """
        # 1. Marker self-attention
        marker_tokens, _, _ = self.marker_layer(marker_tokens, need_attn=False)
        # [N, BL, E]

        # 2. Part context
        m_batch = marker_tokens.transpose(0, 1)         # [BL, N, E]
        part_tokens = self.part_pool(m_batch)            # [BL, P, E]
        pt_seq = part_tokens.transpose(0, 1)             # [P, BL, E]
        pt_seq = self.inter_part(pt_seq)                 # [P, BL, E]
        part_tokens = pt_seq.transpose(0, 1)             # [BL, P, E]

        # 3. Fusion
        m_batch = self.fusion(m_batch, part_tokens)      # [BL, N, E]
        return m_batch.transpose(0, 1)                   # [N, BL, E]


class HierarchicalDualStreamSpectrumTransformer(nn.Module):
    """Spec A: Marker backbone + part context fusion for direct spectrum.

    - Main stream: full 53-marker self-attention preserves marker detail.
    - Part stream: attention-pooled part tokens provide context via fusion.
    - Part tokens NEVER overwrite markers.
    """

    def __init__(
        self,
        marker_dim,
        spatial_dim,
        temporal_dim,
        spatial_num_heads,
        temporal_num_heads,
        fc_dim,
        output_dim,
        dropout,
        part_mapping,
        agg_num_heads=4,
        num_temporal_layers=1,
        num_dual_stream_layers=2,
        fusion_mode='cross_attention',
    ):
        super().__init__()
        self.output_dim = output_dim

        # Parse part_mapping
        if isinstance(part_mapping, dict):
            part_indices = list(part_mapping.values())
        else:
            part_indices = part_mapping
        self.part_indices = part_indices
        num_markers = max(max(p) for p in part_indices) + 1

        # Input projection + marker embeddings
        self.input_projection = nn.Linear(marker_dim, spatial_dim)
        self.marker_embed = nn.Embedding(num_markers, spatial_dim)
        self.ln_in = nn.LayerNorm(spatial_dim)

        # Dual-stream spatial blocks
        self.dual_stream_layers = nn.ModuleList([
            DualStreamSpatialBlock(
                spatial_dim, spatial_num_heads, dropout,
                part_indices, fusion_mode,
            )
            for _ in range(num_dual_stream_layers)
        ])

        # Temporal transformer (reuse existing)
        self.temporal_transformer = TemporalTransformer(
            spatial_dim, temporal_dim, temporal_num_heads, dropout,
            num_layers=num_temporal_layers,
        )

        # Aggregation: query token attends to all markers
        self.agg_query_token = nn.Parameter(torch.randn(1, 1, temporal_dim))
        self.agg_attn = nn.MultiheadAttention(
            embed_dim=temporal_dim, num_heads=agg_num_heads,
            dropout=dropout, batch_first=False,
        )

        # Frequency decoder (reuse existing)
        self.frequency_decoder = FrequencyTokenSpectrumHead(
            embed_dim=temporal_dim, num_heads=agg_num_heads,
            fc_dim=fc_dim, output_dim=output_dim, dropout=dropout,
        )

        # Compatibility attributes for inference/visualization utils
        self.intra_attn_weights = {}
        self.inter_attn_weights = None
        self.temporal_attn_weights = None
        self.aggregation_attn_weights = None
        self.frequency_attn_weights = None
        self.intra_attn_outputs = {}
        self.inter_attn_outputs = None
        self.temporal_attn_output = None
        self.aggregation_attn_output = None
        self.frequency_attn_output = None

    def forward(
        self,
        x,
        need_attn=False,
        average_attn_weights=False,
        capture_attn_output=False,
        part_mask=None,
        temporal_zero_parts: Optional[Sequence[int]] = None,
    ):
        B, L, N, D = x.shape

        # --- Input projection + marker embeddings ---
        x_proj = self.input_projection(x)                        # [B, L, N, E]
        ids = torch.arange(N, device=x.device)
        x_proj = x_proj + self.marker_embed(ids)                 # broadcast [N, E]
        x_proj = self.ln_in(x_proj)

        # --- Dual-stream spatial blocks ---
        E = x_proj.shape[-1]
        h = x_proj.view(B * L, N, E).transpose(0, 1)            # [N, BL, E]
        for layer in self.dual_stream_layers:
            h = layer(h)
        s = h.transpose(0, 1).view(B, L, N, E)                  # [B, L, N, E]

        # --- Handle part masking ---
        masked_marker_idx_tensor = None
        if part_mask is not None:
            part_mask_t = torch.as_tensor(part_mask, dtype=torch.bool, device=x.device)
            masked_markers = []
            for keep_flag, marker_idxs in zip(part_mask_t.tolist(), self.part_indices):
                if not keep_flag:
                    masked_markers.extend(int(idx) for idx in marker_idxs)
            if masked_markers:
                masked_marker_idx_tensor = torch.as_tensor(masked_markers, dtype=torch.long, device=x.device)
                s = s.clone()
                s.index_fill_(2, masked_marker_idx_tensor, 0.0)

        temporal_zero_marker_idx_tensor = None
        if temporal_zero_parts is not None:
            tz_list: List[int] = []
            for pidx in temporal_zero_parts:
                tz_list.extend(int(idx) for idx in self.part_indices[pidx])
            if tz_list:
                temporal_zero_marker_idx_tensor = torch.as_tensor(
                    sorted(set(tz_list)), dtype=torch.long, device=x.device,
                )
                s = s.clone()
                s.index_fill_(2, temporal_zero_marker_idx_tensor, 0.0)

        # --- Temporal transformer ---
        t = self.temporal_transformer(
            s, need_attn=need_attn, average_attn_weights=average_attn_weights,
            capture_attn_output=capture_attn_output,
        )
        if masked_marker_idx_tensor is not None:
            t = t.clone(); t.index_fill_(2, masked_marker_idx_tensor, 0.0)
        if temporal_zero_marker_idx_tensor is not None:
            t = t.clone(); t.index_fill_(2, temporal_zero_marker_idx_tensor, 0.0)

        # --- Aggregation ---
        B2, L2, N2, E2 = t.shape
        kv = t.permute(2, 0, 1, 3).contiguous().view(N2, B2 * L2, E2)
        query = self.agg_query_token.expand(-1, B2 * L2, -1)

        combined_mask_idx = None
        if masked_marker_idx_tensor is not None:
            combined_mask_idx = masked_marker_idx_tensor
        if temporal_zero_marker_idx_tensor is not None:
            combined_mask_idx = (
                torch.unique(torch.cat([combined_mask_idx, temporal_zero_marker_idx_tensor]))
                if combined_mask_idx is not None else temporal_zero_marker_idx_tensor
            )
        key_padding_mask = None
        if combined_mask_idx is not None and combined_mask_idx.numel() > 0:
            marker_mask = torch.zeros(N2, dtype=torch.bool, device=x.device)
            marker_mask[combined_mask_idx] = True
            key_padding_mask = marker_mask.unsqueeze(0).expand(B2 * L2, -1)

        agg_out, agg_w = self.agg_attn(
            query=query, key=kv, value=kv,
            need_weights=need_attn, average_attn_weights=average_attn_weights,
            key_padding_mask=key_padding_mask,
        )
        if key_padding_mask is not None and bool(key_padding_mask[:, :].all()):
            agg_out = torch.zeros_like(agg_out)
        frame_tokens = agg_out.squeeze(0).view(B, L, E2)

        # --- Frequency decoder ---
        spectrum = self.frequency_decoder(
            frame_tokens, need_attn=need_attn,
            average_attn_weights=average_attn_weights,
            capture_attn_output=capture_attn_output,
        )

        # --- Store attention weights for compatibility ---
        if need_attn:
            self.temporal_attn_weights = self.temporal_transformer.attn_weights
            self.frequency_attn_weights = self.frequency_decoder.attn_weights
            if agg_w is not None:
                nh = self.agg_attn.num_heads
                self.aggregation_attn_weights = (
                    agg_w.detach().view(B, L, nh, 1, N2).squeeze(3).cpu()
                )
            else:
                self.aggregation_attn_weights = None
        else:
            self.intra_attn_weights = {}
            self.inter_attn_weights = None
            self.temporal_attn_weights = None
            self.aggregation_attn_weights = None
            self.frequency_attn_weights = None

        if capture_attn_output:
            self.temporal_attn_output = self.temporal_transformer.attn_output
            self.frequency_attn_output = self.frequency_decoder.attn_output
            self.aggregation_attn_output = frame_tokens.detach().cpu()
        else:
            self.intra_attn_outputs = {}
            self.inter_attn_outputs = None
            self.temporal_attn_output = None
            self.aggregation_attn_output = None
            self.frequency_attn_output = None

        return spectrum


# ---------------------------------------------------------------------------
# Spec C: hierarchical_v7_aux
# ---------------------------------------------------------------------------

class AuxSpectralHead(nn.Module):
    """Small MLP head for predicting a scalar spectral property."""

    def __init__(self, embed_dim, fc_dim, dropout, out_dim=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, fc_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fc_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class HierarchicalAuxSpectrumTransformer(nn.Module):
    """Spec C: Shared backbone + auxiliary spectral heads during training.

    Backbone is identical to HierarchicalWindowToSpectrumTransformer.
    Auxiliary heads predict spectral centroid and bandwidth from the
    aggregated frame representation; they are only active during training.
    """

    def __init__(
        self,
        marker_dim,
        spatial_dim,
        temporal_dim,
        spatial_num_heads,
        temporal_num_heads,
        fc_dim,
        output_dim,
        dropout,
        part_mapping,
        agg_num_heads=4,
        num_temporal_layers=1,
        aux_centroid=True,
        aux_bandwidth=True,
        aux_fc_dim=128,
    ):
        super().__init__()
        self.output_dim = output_dim

        # --- Backbone (same as HierarchicalWindowToSpectrumTransformer) ---
        self.spatial_transformer = TwoStageSpatialAttention(
            marker_dim=marker_dim, spatial_dim=spatial_dim,
            num_heads=spatial_num_heads, dropout=dropout,
            part_mapping=part_mapping,
        )
        self.temporal_transformer = TemporalTransformer(
            spatial_dim, temporal_dim, temporal_num_heads, dropout,
            num_layers=num_temporal_layers,
        )
        self.agg_query_token = nn.Parameter(torch.randn(1, 1, temporal_dim))
        self.agg_attn = nn.MultiheadAttention(
            embed_dim=temporal_dim, num_heads=agg_num_heads,
            dropout=dropout, batch_first=False,
        )
        self.frequency_decoder = FrequencyTokenSpectrumHead(
            embed_dim=temporal_dim, num_heads=agg_num_heads,
            fc_dim=fc_dim, output_dim=output_dim, dropout=dropout,
        )

        # --- Auxiliary heads ---
        self.aux_centroid_head = (
            AuxSpectralHead(temporal_dim, aux_fc_dim, dropout) if aux_centroid else None
        )
        self.aux_bandwidth_head = (
            AuxSpectralHead(temporal_dim, aux_fc_dim, dropout) if aux_bandwidth else None
        )

        # Aux predictions stored here for training loop access
        self.aux_centroid_pred = None
        self.aux_bandwidth_pred = None

        # Compatibility attributes
        self.intra_attn_weights = {}
        self.inter_attn_weights = None
        self.temporal_attn_weights = None
        self.aggregation_attn_weights = None
        self.frequency_attn_weights = None
        self.intra_attn_outputs = {}
        self.inter_attn_outputs = None
        self.temporal_attn_output = None
        self.aggregation_attn_output = None
        self.frequency_attn_output = None

    def forward(
        self,
        x,
        need_attn=False,
        average_attn_weights=False,
        capture_attn_output=False,
        part_mask=None,
        temporal_zero_parts: Optional[Sequence[int]] = None,
    ):
        # --- Backbone (mirrors HierarchicalWindowToSpectrumTransformer.forward) ---
        part_mask_tensor = None
        masked_marker_idx_tensor = None
        if part_mask is not None:
            part_mask_tensor = torch.as_tensor(part_mask, dtype=torch.bool, device=x.device)
            masked_markers = []
            for keep_flag, marker_idxs in zip(part_mask_tensor.tolist(), self.spatial_transformer.part_indices):
                if not keep_flag:
                    masked_markers.extend(int(idx) for idx in marker_idxs)
            if masked_markers:
                masked_marker_idx_tensor = torch.as_tensor(masked_markers, dtype=torch.long, device=x.device)

        temporal_zero_marker_idx_tensor = None
        if temporal_zero_parts is not None:
            tz_list: List[int] = []
            for pidx in temporal_zero_parts:
                tz_list.extend(int(idx) for idx in self.spatial_transformer.part_indices[pidx])
            if tz_list:
                temporal_zero_marker_idx_tensor = torch.as_tensor(
                    sorted(set(tz_list)), dtype=torch.long, device=x.device,
                )

        s = self.spatial_transformer(
            x, need_attn=need_attn, capture_attn_output=capture_attn_output,
            part_mask=part_mask_tensor,
        )
        if masked_marker_idx_tensor is not None:
            s = s.clone(); s.index_fill_(2, masked_marker_idx_tensor, 0.0)
        if temporal_zero_marker_idx_tensor is not None:
            s = s.clone(); s.index_fill_(2, temporal_zero_marker_idx_tensor, 0.0)

        t = self.temporal_transformer(
            s, need_attn=need_attn, average_attn_weights=average_attn_weights,
            capture_attn_output=capture_attn_output,
        )
        if masked_marker_idx_tensor is not None:
            t = t.clone(); t.index_fill_(2, masked_marker_idx_tensor, 0.0)
        if temporal_zero_marker_idx_tensor is not None:
            t = t.clone(); t.index_fill_(2, temporal_zero_marker_idx_tensor, 0.0)

        B, L, N, E = t.shape
        kv = t.permute(2, 0, 1, 3).contiguous().view(N, B * L, E)
        query = self.agg_query_token.expand(-1, B * L, -1)

        combined_mask_idx = None
        if masked_marker_idx_tensor is not None:
            combined_mask_idx = masked_marker_idx_tensor
        if temporal_zero_marker_idx_tensor is not None:
            combined_mask_idx = (
                torch.unique(torch.cat([combined_mask_idx, temporal_zero_marker_idx_tensor]))
                if combined_mask_idx is not None else temporal_zero_marker_idx_tensor
            )
        key_padding_mask = None
        if combined_mask_idx is not None and combined_mask_idx.numel() > 0:
            marker_mask = torch.zeros(N, dtype=torch.bool, device=x.device)
            marker_mask[combined_mask_idx] = True
            key_padding_mask = marker_mask.unsqueeze(0).expand(B * L, -1)

        agg_out, agg_w = self.agg_attn(
            query=query, key=kv, value=kv,
            need_weights=need_attn, average_attn_weights=average_attn_weights,
            key_padding_mask=key_padding_mask,
        )
        if key_padding_mask is not None and bool(key_padding_mask[:, :].all()):
            agg_out = torch.zeros_like(agg_out)
        frame_tokens = agg_out.squeeze(0).view(B, L, E)   # [B, L, E]

        # --- Auxiliary heads (training only) ---
        if self.training:
            frame_summary = frame_tokens.mean(dim=1)       # [B, E]
            self.aux_centroid_pred = (
                self.aux_centroid_head(frame_summary) if self.aux_centroid_head is not None else None
            )
            self.aux_bandwidth_pred = (
                self.aux_bandwidth_head(frame_summary) if self.aux_bandwidth_head is not None else None
            )
        else:
            self.aux_centroid_pred = None
            self.aux_bandwidth_pred = None

        # --- Frequency decoder ---
        spectrum = self.frequency_decoder(
            frame_tokens, need_attn=need_attn,
            average_attn_weights=average_attn_weights,
            capture_attn_output=capture_attn_output,
        )

        # --- Attention weight storage ---
        if need_attn:
            self.intra_attn_weights = self.spatial_transformer.intra_attn_weights
            self.inter_attn_weights = self.spatial_transformer.inter_attn_weights
            self.temporal_attn_weights = self.temporal_transformer.attn_weights
            self.frequency_attn_weights = self.frequency_decoder.attn_weights
            if agg_w is not None:
                nh = self.agg_attn.num_heads
                self.aggregation_attn_weights = (
                    agg_w.detach().view(B, L, nh, 1, N).squeeze(3).cpu()
                )
            else:
                self.aggregation_attn_weights = None
        else:
            self.intra_attn_weights = {}
            self.inter_attn_weights = None
            self.temporal_attn_weights = None
            self.aggregation_attn_weights = None
            self.frequency_attn_weights = None

        if capture_attn_output:
            self.intra_attn_outputs = self.spatial_transformer.intra_attn_outputs
            self.inter_attn_outputs = self.spatial_transformer.inter_attn_outputs
            self.temporal_attn_output = self.temporal_transformer.attn_output
            self.frequency_attn_output = self.frequency_decoder.attn_output
            self.aggregation_attn_output = frame_tokens.detach().cpu()
        else:
            self.intra_attn_outputs = {}
            self.inter_attn_outputs = None
            self.temporal_attn_output = None
            self.aggregation_attn_output = None
            self.frequency_attn_output = None

        return spectrum


# ---------------------------------------------------------------------------
# Spec B: hierarchical_v6_soft_parts
# ---------------------------------------------------------------------------

class TwoStageSpatialAttentionSoft(nn.Module):
    """Soft-part variant of TwoStageSpatialAttention.

    Changes from original:
    1. Part tokens: K learnable latents per part with attention pooling (not mean)
    2. Inter-part: self-attention over P*K tokens
    3. Write-back: markers cross-attend to their part's updated latents + residual
    """

    def __init__(self, marker_dim, spatial_dim, num_heads, dropout,
                 part_mapping: Union[Dict[str, List[int]], List[List[int]]],
                 num_part_latents=2, part_pool_heads=4,
                 part_fusion_mode='cross_attention'):
        super().__init__()
        if isinstance(part_mapping, dict):
            self.part_indices = list(part_mapping.values())
        else:
            self.part_indices = part_mapping
        self.num_parts = len(self.part_indices)
        self.num_part_latents = num_part_latents
        K = num_part_latents
        P = self.num_parts

        # Input projection
        self.input_projection = nn.Linear(marker_dim, spatial_dim)
        self.ln_in = nn.LayerNorm(spatial_dim)

        # Intra-part attention (shared, same as original)
        self.intra_attn = nn.MultiheadAttention(
            spatial_dim, num_heads, dropout=dropout, batch_first=False,
        )
        self.intra_ln1 = nn.LayerNorm(spatial_dim)
        self.intra_ln2 = nn.LayerNorm(spatial_dim)
        self.intra_ffn = nn.Sequential(
            nn.Linear(spatial_dim, spatial_dim * 4), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(spatial_dim * 4, spatial_dim),
        )

        # Part latent tokens: K learnable queries per part
        self.part_latents = nn.Parameter(torch.randn(P, K, spatial_dim))
        nn.init.xavier_uniform_(self.part_latents)

        # Attention pooling: latent queries attend to part markers
        self.pool_attn = nn.MultiheadAttention(
            spatial_dim, part_pool_heads, dropout=dropout, batch_first=False,
        )
        self.pool_ln_q = nn.LayerNorm(spatial_dim)
        self.pool_ln_kv = nn.LayerNorm(spatial_dim)

        # Inter-part self-attention over P*K tokens
        self.inter_ln1 = nn.LayerNorm(spatial_dim)
        self.inter_attn = nn.MultiheadAttention(
            spatial_dim, num_heads, dropout=dropout, batch_first=False,
        )
        self.inter_ln2 = nn.LayerNorm(spatial_dim)
        self.inter_ffn = nn.Sequential(
            nn.Linear(spatial_dim, spatial_dim * 4), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(spatial_dim * 4, spatial_dim),
        )

        # Write-back: markers cross-attend to their part's updated latents
        self.wb_attn = nn.MultiheadAttention(
            spatial_dim, part_pool_heads, dropout=dropout, batch_first=False,
        )
        self.wb_ln_q = nn.LayerNorm(spatial_dim)
        self.wb_ln_kv = nn.LayerNorm(spatial_dim)

        self.ln_out = nn.LayerNorm(spatial_dim)

        # Compatibility
        self.intra_attn_weights = {}
        self.inter_attn_weights = None
        self.intra_attn_outputs = {}
        self.inter_attn_outputs = None

    def forward(self, x, need_attn=False, capture_attn_output=False, part_mask=None):
        B, L, N, D = x.shape
        E = self.input_projection.out_features
        K = self.num_part_latents
        P = self.num_parts

        x_proj = self.ln_in(self.input_projection(x))       # [B, L, N, E]
        x_out = torch.zeros_like(x_proj)

        if part_mask is None:
            part_keep = torch.ones(P, dtype=torch.bool, device=x.device)
        else:
            part_keep = torch.as_tensor(part_mask, dtype=torch.bool, device=x.device)

        idx_tensor = None
        if not part_keep.all():
            masked = []
            for keep, midxs in zip(part_keep.tolist(), self.part_indices):
                if not keep:
                    masked.extend(int(i) for i in midxs)
            if masked:
                idx_tensor = torch.as_tensor(masked, dtype=torch.long, device=x.device)
                x_proj = x_proj.clone()
                x_proj.index_fill_(2, idx_tensor, 0.0)

        # --- Stage 1: Intra-part attention (same as original) ---
        if need_attn:
            self.intra_attn_weights.clear()
        else:
            self.intra_attn_weights = {}
        if capture_attn_output:
            self.intra_attn_outputs.clear()
        else:
            self.intra_attn_outputs = {}

        for part_idx, part_idxs in enumerate(self.part_indices):
            if not part_keep[part_idx]:
                x_out[:, :, part_idxs, :] = 0.0
                continue
            markers_i = x_proj[:, :, part_idxs, :]          # [B, L, Ni, E]
            Ni = len(part_idxs)
            m = markers_i.reshape(B * L, Ni, E).transpose(0, 1)  # [Ni, BL, E]
            h = self.intra_ln1(m)
            attn_out, attn_w = self.intra_attn(
                h, h, h, need_weights=need_attn, average_attn_weights=False,
            )
            m = m + attn_out
            m = m + self.intra_ffn(self.intra_ln2(m))
            x_out[:, :, part_idxs, :] = m.transpose(0, 1).view(B, L, Ni, E)

            if need_attn and attn_w is not None:
                self.intra_attn_weights[part_idx] = (
                    attn_w.detach().view(B, L, self.intra_attn.num_heads, Ni, Ni).cpu()
                )

        # --- Stage 2a: Attention pooling to latent part tokens ---
        all_latents = []
        for part_idx, part_idxs in enumerate(self.part_indices):
            if not part_keep[part_idx]:
                all_latents.append(
                    torch.zeros(K, B * L, E, device=x.device)
                )
                continue
            markers_i = x_out[:, :, part_idxs, :]           # [B, L, Ni, E]
            Ni = len(part_idxs)
            kv = markers_i.reshape(B * L, Ni, E).transpose(0, 1)  # [Ni, BL, E]
            kv = self.pool_ln_kv(kv)
            q = self.part_latents[part_idx]                  # [K, E]
            q = q.unsqueeze(1).expand(-1, B * L, -1)        # [K, BL, E]
            q = self.pool_ln_q(q)
            out, _ = self.pool_attn(q, kv, kv, need_weights=False)  # [K, BL, E]
            all_latents.append(out)

        # Stack: [P*K, BL, E]
        latent_tokens = torch.cat(all_latents, dim=0)        # [P*K, BL, E]

        # --- Stage 2b: Inter-part self-attention over P*K tokens ---
        h = self.inter_ln1(latent_tokens)
        inter_out, inter_w = self.inter_attn(
            h, h, h, need_weights=need_attn, average_attn_weights=False,
        )
        latent_tokens = latent_tokens + inter_out
        latent_tokens = latent_tokens + self.inter_ffn(self.inter_ln2(latent_tokens))

        if need_attn and inter_w is not None:
            self.inter_attn_weights = (
                inter_w.detach()
                .view(B, L, self.inter_attn.num_heads, P * K, P * K)
                .cpu()
            )
        else:
            self.inter_attn_weights = None

        # Reshape to per-part: [P, K, BL, E]
        latent_per_part = latent_tokens.view(P, K, B * L, E)

        # --- Stage 2c: Write-back via cross-attention + residual ---
        wb_info = torch.zeros_like(x_out)
        for part_idx, part_idxs in enumerate(self.part_indices):
            if not part_keep[part_idx]:
                continue
            markers_i = x_out[:, :, part_idxs, :]           # [B, L, Ni, E]
            Ni = len(part_idxs)
            q = markers_i.reshape(B * L, Ni, E).transpose(0, 1)  # [Ni, BL, E]
            q = self.wb_ln_q(q)
            kv = latent_per_part[part_idx]                   # [K, BL, E]
            kv = self.wb_ln_kv(kv)
            out, _ = self.wb_attn(q, kv, kv, need_weights=False)  # [Ni, BL, E]
            wb_info[:, :, part_idxs, :] = out.transpose(0, 1).view(B, L, Ni, E)

        final_output = self.ln_out(x_out + wb_info)

        if idx_tensor is not None:
            final_output = final_output.clone()
            final_output.index_fill_(2, idx_tensor, 0.0)

        return final_output


class HierarchicalSoftPartSpectrumTransformer(nn.Module):
    """Spec B: Soft part pooling + residual marker path for direct spectrum.

    Structurally identical to HierarchicalWindowToSpectrumTransformer,
    but uses TwoStageSpatialAttentionSoft instead of TwoStageSpatialAttention.
    """

    def __init__(
        self,
        marker_dim,
        spatial_dim,
        temporal_dim,
        spatial_num_heads,
        temporal_num_heads,
        fc_dim,
        output_dim,
        dropout,
        part_mapping,
        agg_num_heads=4,
        num_temporal_layers=1,
        num_part_latents=2,
        part_pool_heads=4,
        part_fusion_mode='cross_attention',
    ):
        super().__init__()
        self.output_dim = output_dim

        self.spatial_transformer = TwoStageSpatialAttentionSoft(
            marker_dim=marker_dim, spatial_dim=spatial_dim,
            num_heads=spatial_num_heads, dropout=dropout,
            part_mapping=part_mapping,
            num_part_latents=num_part_latents,
            part_pool_heads=part_pool_heads,
            part_fusion_mode=part_fusion_mode,
        )
        self.temporal_transformer = TemporalTransformer(
            spatial_dim, temporal_dim, temporal_num_heads, dropout,
            num_layers=num_temporal_layers,
        )
        self.agg_query_token = nn.Parameter(torch.randn(1, 1, temporal_dim))
        self.agg_attn = nn.MultiheadAttention(
            embed_dim=temporal_dim, num_heads=agg_num_heads,
            dropout=dropout, batch_first=False,
        )
        self.frequency_decoder = FrequencyTokenSpectrumHead(
            embed_dim=temporal_dim, num_heads=agg_num_heads,
            fc_dim=fc_dim, output_dim=output_dim, dropout=dropout,
        )

        # Compatibility attributes
        self.intra_attn_weights = {}
        self.inter_attn_weights = None
        self.temporal_attn_weights = None
        self.aggregation_attn_weights = None
        self.frequency_attn_weights = None
        self.intra_attn_outputs = {}
        self.inter_attn_outputs = None
        self.temporal_attn_output = None
        self.aggregation_attn_output = None
        self.frequency_attn_output = None

    def forward(
        self,
        x,
        need_attn=False,
        average_attn_weights=False,
        capture_attn_output=False,
        part_mask=None,
        temporal_zero_parts: Optional[Sequence[int]] = None,
    ):
        part_mask_tensor = None
        masked_marker_idx_tensor = None
        if part_mask is not None:
            part_mask_tensor = torch.as_tensor(part_mask, dtype=torch.bool, device=x.device)
            masked_markers = []
            for keep_flag, marker_idxs in zip(part_mask_tensor.tolist(), self.spatial_transformer.part_indices):
                if not keep_flag:
                    masked_markers.extend(int(idx) for idx in marker_idxs)
            if masked_markers:
                masked_marker_idx_tensor = torch.as_tensor(masked_markers, dtype=torch.long, device=x.device)

        temporal_zero_marker_idx_tensor = None
        if temporal_zero_parts is not None:
            tz_list: List[int] = []
            for pidx in temporal_zero_parts:
                tz_list.extend(int(idx) for idx in self.spatial_transformer.part_indices[pidx])
            if tz_list:
                temporal_zero_marker_idx_tensor = torch.as_tensor(
                    sorted(set(tz_list)), dtype=torch.long, device=x.device,
                )

        s = self.spatial_transformer(
            x, need_attn=need_attn, capture_attn_output=capture_attn_output,
            part_mask=part_mask_tensor,
        )
        if masked_marker_idx_tensor is not None:
            s = s.clone(); s.index_fill_(2, masked_marker_idx_tensor, 0.0)
        if temporal_zero_marker_idx_tensor is not None:
            s = s.clone(); s.index_fill_(2, temporal_zero_marker_idx_tensor, 0.0)

        t = self.temporal_transformer(
            s, need_attn=need_attn, average_attn_weights=average_attn_weights,
            capture_attn_output=capture_attn_output,
        )
        if masked_marker_idx_tensor is not None:
            t = t.clone(); t.index_fill_(2, masked_marker_idx_tensor, 0.0)
        if temporal_zero_marker_idx_tensor is not None:
            t = t.clone(); t.index_fill_(2, temporal_zero_marker_idx_tensor, 0.0)

        B, L, N, E = t.shape
        kv = t.permute(2, 0, 1, 3).contiguous().view(N, B * L, E)
        query = self.agg_query_token.expand(-1, B * L, -1)

        combined_mask_idx = None
        if masked_marker_idx_tensor is not None:
            combined_mask_idx = masked_marker_idx_tensor
        if temporal_zero_marker_idx_tensor is not None:
            combined_mask_idx = (
                torch.unique(torch.cat([combined_mask_idx, temporal_zero_marker_idx_tensor]))
                if combined_mask_idx is not None else temporal_zero_marker_idx_tensor
            )
        key_padding_mask = None
        if combined_mask_idx is not None and combined_mask_idx.numel() > 0:
            marker_mask = torch.zeros(N, dtype=torch.bool, device=x.device)
            marker_mask[combined_mask_idx] = True
            key_padding_mask = marker_mask.unsqueeze(0).expand(B * L, -1)

        agg_out, agg_w = self.agg_attn(
            query=query, key=kv, value=kv,
            need_weights=need_attn, average_attn_weights=average_attn_weights,
            key_padding_mask=key_padding_mask,
        )
        if key_padding_mask is not None and bool(key_padding_mask[:, :].all()):
            agg_out = torch.zeros_like(agg_out)
        frame_tokens = agg_out.squeeze(0).view(B, L, E)

        spectrum = self.frequency_decoder(
            frame_tokens, need_attn=need_attn,
            average_attn_weights=average_attn_weights,
            capture_attn_output=capture_attn_output,
        )

        if need_attn:
            self.intra_attn_weights = self.spatial_transformer.intra_attn_weights
            self.inter_attn_weights = self.spatial_transformer.inter_attn_weights
            self.temporal_attn_weights = self.temporal_transformer.attn_weights
            self.frequency_attn_weights = self.frequency_decoder.attn_weights
            if agg_w is not None:
                nh = self.agg_attn.num_heads
                self.aggregation_attn_weights = (
                    agg_w.detach().view(B, L, nh, 1, N).squeeze(3).cpu()
                )
            else:
                self.aggregation_attn_weights = None
        else:
            self.intra_attn_weights = {}
            self.inter_attn_weights = None
            self.temporal_attn_weights = None
            self.aggregation_attn_weights = None
            self.frequency_attn_weights = None

        if capture_attn_output:
            self.intra_attn_outputs = self.spatial_transformer.intra_attn_outputs
            self.inter_attn_outputs = self.spatial_transformer.inter_attn_outputs
            self.temporal_attn_output = self.temporal_transformer.attn_output
            self.frequency_attn_output = self.frequency_decoder.attn_output
            self.aggregation_attn_output = frame_tokens.detach().cpu()
        else:
            self.intra_attn_outputs = {}
            self.inter_attn_outputs = None
            self.temporal_attn_output = None
            self.aggregation_attn_output = None
            self.frequency_attn_output = None

        return spectrum


# NOTE: AR models (ARXHierarchicalModel, SxxAutoencoder, LatentARXModel)
# moved to src/ar/models.py

# NOTE: Ablation models moved to models_ablation.py:
# - HierarchicalSpatialTemporalTransformerNoAttn
# - HierarchicalSpatialOnly
# - TemporalOnly
