"""
Ablation study models for HierarchicalSpatialTemporalTransformer and SpatialTemporalTransformer.

This module contains ablation variants that disable specific attention mechanisms
to isolate their contributions:

Hierarchical Series (based on HierarchicalSpatialTemporalTransformer):
- HierarchicalSpatialTemporalTransformerNoAttn: All attention disabled
- HierarchicalSpatialOnly: Spatial attention only (temporal disabled)
- TemporalOnly: Temporal attention only (spatial disabled)
- HierarchicalMeanPoolAgg: Full attention with mean pooling aggregation

Baseline Series (based on SpatialTemporalTransformer):
- BaselineSpatialOnly: Spatial attention only (temporal disabled)
- BaselineTemporalOnly: Temporal attention only (spatial disabled)
- BaselineNoAttn: All attention disabled
- BaselineMeanPoolAgg: Full attention with mean pooling aggregation
"""
import torch
import torch.nn as nn
from typing import List, Optional, Sequence

from models import HierarchicalSpatialTemporalTransformer, SpatialTemporalTransformer


class HierarchicalSpatialTemporalTransformerNoAttn(HierarchicalSpatialTemporalTransformer):
    """
    Ablation Study: HierarchicalSpatialTemporalTransformer with attention disabled.

    This ablation model disables attention mechanisms while preserving representation flow:

    1. **Spatial Attention (Intra-part & Inter-part)**:
       - Attention outputs set to ZERO
       - FFN and residual connections remain active
       - Residual becomes: x = x + 0 = x

    2. **Temporal Attention**:
       - Attention output set to ZERO
       - FFN and residual connections remain active
       - Residual becomes: x = x + 0 = x

    3. **Aggregation**:
       - Uses UNIFORM pooling (equal weight 1/N for all markers)
       - Cannot zero aggregation output (no residual connection)
       - Preserves representation magnitude to avoid collapsing to FC bias only

    **Key Design Choice**:
    Aggregation uses uniform pooling instead of zeroing because there is NO residual
    connection. Zeroing would make FC input = 0, reducing model to constant bias prediction.
    Uniform pooling removes attention's selectivity while maintaining representational capacity.

    **Parameter Count**: Identical to full model (all parameters preserved)
    """
    def __init__(self, marker_dim, spatial_dim, temporal_dim, spatial_num_heads,
                 temporal_num_heads, fc_dim, output_dim, dropout, part_mapping,
                 agg_num_heads=4):
        # Initialize with EXACT same architecture as full model
        super().__init__(
            marker_dim=marker_dim,
            spatial_dim=spatial_dim,
            temporal_dim=temporal_dim,
            spatial_num_heads=spatial_num_heads,
            temporal_num_heads=temporal_num_heads,
            fc_dim=fc_dim,
            output_dim=output_dim,
            dropout=dropout,
            part_mapping=part_mapping,
            agg_num_heads=agg_num_heads
        )

        # Mark this as ablation mode
        self._ablation_mode = True

    def forward(
        self,
        x,
        need_attn=False,
        average_attn_weights=False,
        capture_attn_output=False,
        part_mask=None,
        temporal_zero_parts=None,
    ):
        # === EXACTLY the same code as parent, but zero out attention outputs ===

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
            temporal_zero_list = []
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

        # 1. Spatial processing with ZEROED attention
        s = self._forward_spatial_zero_attn(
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

        # 2. Temporal processing with ZEROED attention
        t = self._forward_temporal_zero_attn(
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

        # 3. Aggregation with NO attention (uniform pooling)
        # ABLATION: Use uniform-weight pooling instead of selective attention
        # This removes attention's selectivity while preserving representation magnitude
        # Note: Unlike spatial/temporal layers, aggregation has NO residual connection,
        # so we cannot zero the output without collapsing to FC bias only.
        B, L, N, E = t.shape
        kv_input = t.permute(2, 0, 1, 3).contiguous().view(N, B * L, E)

        # Handle masking
        combined_mask_idx_tensor = None
        marker_mask = None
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
            marker_mask = torch.ones(N, dtype=torch.bool, device=x.device)
            marker_mask[combined_mask_idx_tensor] = False
            # Masked uniform pooling
            kv_masked = kv_input.clone()
            kv_masked[~marker_mask] = 0.0
            agg = kv_masked.sum(dim=0) / marker_mask.sum().clamp(min=1)  # [B*L, E]
        else:
            # Simple uniform pooling (equal weight for all markers)
            agg = kv_input.mean(dim=0)  # [B*L, E]

        agg = agg.view(B, L, E)

        if capture_attn_output:
            self.aggregation_attn_output = agg.detach().cpu()
        else:
            self.aggregation_attn_output = None

        # 4. FC Output (unchanged)
        out = self.fc(agg)

        # Store attention weights (spatial/temporal are zero, aggregation is uniform)
        if need_attn:
            self.intra_attn_weights = self.spatial_transformer.intra_attn_weights
            self.inter_attn_weights = self.spatial_transformer.inter_attn_weights
            self.temporal_attn_weights = self.temporal_transformer.attn_weights
            # Aggregation uses uniform weights (1/N for each marker)
            # Create uniform weight tensor to reflect the uniform pooling
            num_heads = self.agg_attn.num_heads
            key_len = N
            uniform_weights = torch.ones(B, L, num_heads, key_len, device=x.device) / key_len
            if combined_mask_idx_tensor is not None and combined_mask_idx_tensor.numel() > 0:
                # Adjust weights for masked markers
                idx_cpu = combined_mask_idx_tensor.cpu()
                uniform_weights[:, :, :, idx_cpu] = 0
                # Renormalize
                uniform_weights = uniform_weights / uniform_weights.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            self.aggregation_attn_weights = uniform_weights.cpu()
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

    def _forward_spatial_zero_attn(self, x, need_attn, capture_attn_output, part_mask):
        """Forward through TwoStageSpatialAttention with ZEROED attention outputs."""
        B, L, N, D = x.shape
        E = self.spatial_transformer.input_projection.out_features

        # 1. Input projection (unchanged)
        x_proj = self.spatial_transformer.ln_in(self.spatial_transformer.input_projection(x))
        x_out = torch.zeros_like(x_proj)

        if part_mask is None:
            part_keep = torch.ones(self.spatial_transformer.num_parts, dtype=torch.bool, device=x.device)
        else:
            part_keep = torch.as_tensor(part_mask, dtype=torch.bool, device=x.device)

        idx_tensor = None
        if not part_keep.all():
            masked_marker_indices = []
            for keep_flag, marker_idxs in zip(part_keep.tolist(), self.spatial_transformer.part_indices):
                if not keep_flag:
                    masked_marker_indices.extend(int(idx) for idx in marker_idxs)
            if masked_marker_indices:
                idx_tensor = torch.as_tensor(masked_marker_indices, dtype=torch.long, device=x.device)
                x_proj = x_proj.clone()
                x_proj.index_fill_(2, idx_tensor, 0.0)

        # === Intra-Part: ZERO attention, keep FFN ===
        if need_attn:
            self.spatial_transformer.intra_attn_weights.clear()
        if capture_attn_output:
            self.spatial_transformer.intra_attn_outputs.clear()

        for i, part_idxs in enumerate(self.spatial_transformer.part_indices):
            part_features = x_proj[:, :, part_idxs, :]
            N_part = part_features.shape[2]

            if not part_keep[i]:
                if need_attn:
                    zero_weights = torch.zeros(
                        B, L, self.spatial_transformer.intra_attn.num_heads, N_part, N_part,
                        device=x.device
                    )
                    self.spatial_transformer.intra_attn_weights[i] = zero_weights.cpu()
                if capture_attn_output:
                    zero_output = torch.zeros(B, L, N_part, E, device=x.device)
                    self.spatial_transformer.intra_attn_outputs[i] = zero_output.cpu()
                continue

            mha_input = part_features.view(B * L, N_part, E).transpose(0, 1)

            # Pre-LN
            h = self.spatial_transformer.intra_ln1(mha_input)

            # === ABLATION: Set attn_out = 0 ===
            # attn_out, attn_w = self.spatial_transformer.intra_attn(h, h, h, ...)
            attn_out = torch.zeros_like(h)  # ZEROED!
            attn_w = None

            # Residual: x = x + 0 = x (attention contributes nothing)
            intra_output = mha_input + attn_out

            # FFN (unchanged, still active)
            intra_output = intra_output + self.spatial_transformer.intra_ffn(
                self.spatial_transformer.intra_ln2(intra_output)
            )

            intra_output_reshaped = intra_output.transpose(0, 1).view(B, L, N_part, E)
            x_out[:, :, part_idxs, :] = intra_output_reshaped

            if need_attn:
                # Store zero weights
                zero_w = torch.zeros(
                    B, L, self.spatial_transformer.intra_attn.num_heads, N_part, N_part,
                    device=x.device
                )
                self.spatial_transformer.intra_attn_weights[i] = zero_w.cpu()

            if capture_attn_output:
                # Store zero attention output
                zero_output = torch.zeros(B, L, N_part, E, device=x.device)
                self.spatial_transformer.intra_attn_outputs[i] = zero_output.cpu()

        # === Inter-Part: ZERO attention, keep FFN ===
        part_tokens_list = []
        for part_idxs in self.spatial_transformer.part_indices:
            pooled_features = x_out[:, :, part_idxs, :].mean(dim=2)
            part_tokens_list.append(pooled_features)
        part_tokens = torch.stack(part_tokens_list, dim=2)

        part_tokens_reshaped = part_tokens.view(B * L, self.spatial_transformer.num_parts, E).transpose(0, 1)

        if part_keep.any():
            h = self.spatial_transformer.inter_ln1(part_tokens_reshaped)

            # === ABLATION: Set attn_out = 0 ===
            updated_part_tokens_attn_out = torch.zeros_like(h)  # ZEROED!
            inter_attn_w = None

            updated_part_tokens = part_tokens_reshaped + updated_part_tokens_attn_out

            # FFN (unchanged, still active)
            h = self.spatial_transformer.inter_ln2(updated_part_tokens)
            ffn_out = self.spatial_transformer.inter_ffn(h)
            updated_part_tokens = updated_part_tokens + ffn_out
        else:
            updated_part_tokens = part_tokens_reshaped

        updated_part_tokens = updated_part_tokens.transpose(0, 1).view(B, L, self.spatial_transformer.num_parts, E)

        if not part_keep.all():
            keep_mask = part_keep.to(updated_part_tokens.dtype).view(1, 1, -1, 1)
            updated_part_tokens = updated_part_tokens * keep_mask

        if need_attn:
            # Store zero inter weights
            inter_weights = torch.zeros(
                B, L, self.spatial_transformer.inter_attn.num_heads,
                self.spatial_transformer.num_parts, self.spatial_transformer.num_parts,
                device=x.device
            )
            self.spatial_transformer.inter_attn_weights = inter_weights.cpu()

        if capture_attn_output:
            # Store zero inter-part attention output
            zero_inter_output = torch.zeros(B, L, self.spatial_transformer.num_parts, E, device=x.device)
            if not part_keep.all():
                keep_mask = part_keep.to(zero_inter_output.dtype).view(1, 1, -1, 1)
                zero_inter_output = zero_inter_output * keep_mask
            self.spatial_transformer.inter_attn_outputs = zero_inter_output.cpu()

        # Information distribution (unchanged)
        distributed_info = torch.zeros_like(x_out)
        for i, part_idxs in enumerate(self.spatial_transformer.part_indices):
            part_update_info = updated_part_tokens[:, :, i, :]
            distributed_info[:, :, part_idxs, :] = part_update_info.unsqueeze(2)
            if not part_keep[i]:
                distributed_info[:, :, part_idxs, :] = 0.0

        final_output = self.spatial_transformer.ln_out(x_out + distributed_info)

        if idx_tensor is not None:
            final_output = final_output.clone()
            final_output.index_fill_(2, idx_tensor, 0.0)

        return final_output

    def _forward_temporal_zero_attn(self, x, need_attn, average_attn_weights, capture_attn_output):
        """Forward through TemporalTransformer with ZEROED attention output."""
        B, L, N, E = x.size()

        # Projection and positional encoding (unchanged)
        x = x.permute(2, 0, 1, 3).contiguous().view(N * B, L, E).transpose(0, 1)
        x = self.temporal_transformer.input_projection(x)
        x = self.temporal_transformer.positional_encoding(x)

        # Process through all layers with zeroed attention
        for layer in self.temporal_transformer.layers:
            h = layer.ln1(x)
            # === ABLATION: Set attn_out = 0 ===
            attn_out = torch.zeros_like(h)
            x = x + layer.dropout(attn_out)
            # FFN (unchanged, still active)
            x = x + layer.ffn(layer.ln2(x))

        x = x.transpose(0, 1).contiguous().view(N, B, L, -1).permute(1, 2, 0, 3)

        if need_attn:
            # Store zero temporal weights
            num_heads = self.temporal_transformer.layers[-1].self_attn.num_heads
            zero_w = torch.zeros(B, N, num_heads, L, L, device=x.device)
            self.temporal_transformer.attn_weights = zero_w.cpu()
        else:
            self.temporal_transformer.attn_weights = None

        if capture_attn_output:
            # Store zero temporal attention output
            zero_temporal_output = torch.zeros(B, L, N, x.shape[-1], device=x.device)
            self.temporal_transformer.attn_output = zero_temporal_output.cpu()
        else:
            self.temporal_transformer.attn_output = None

        return x


class HierarchicalSpatialOnly(HierarchicalSpatialTemporalTransformer):
    """
    Ablation Study: Spatial attention only (temporal attention disabled).

    This ablation model keeps spatial attention active while disabling temporal:

    1. **Spatial Attention (Intra-part & Inter-part)**:
       - ACTIVE (normal attention computation)
       - FFN and residual connections active

    2. **Temporal Attention**:
       - Attention output set to ZERO
       - FFN and residual connections remain active
       - Residual becomes: x = x + 0 = x

    3. **Aggregation**:
       - Uses UNIFORM pooling (equal weight 1/N for all markers)
       - Cannot zero aggregation output (no residual connection)
       - Preserves representation magnitude

    **Purpose**: Isolate the contribution of spatial vs temporal attention
    **Parameter Count**: Identical to full model (all parameters preserved)
    """
    def __init__(self, marker_dim, spatial_dim, temporal_dim, spatial_num_heads,
                 temporal_num_heads, fc_dim, output_dim, dropout, part_mapping,
                 agg_num_heads=4):
        super().__init__(
            marker_dim=marker_dim,
            spatial_dim=spatial_dim,
            temporal_dim=temporal_dim,
            spatial_num_heads=spatial_num_heads,
            temporal_num_heads=temporal_num_heads,
            fc_dim=fc_dim,
            output_dim=output_dim,
            dropout=dropout,
            part_mapping=part_mapping,
            agg_num_heads=agg_num_heads
        )
        self._ablation_mode = "spatial_only"

    def forward(
        self,
        x,
        need_attn=False,
        average_attn_weights=False,
        capture_attn_output=False,
        part_mask=None,
        temporal_zero_parts=None,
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
            temporal_zero_list = []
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

        # 1. Spatial processing (NORMAL - attention active)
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

        # 2. Temporal processing with ZEROED attention
        t = self._forward_temporal_zero_attn(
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

        # 3. Aggregation with uniform pooling
        B, L, N, E = t.shape
        kv_input = t.permute(2, 0, 1, 3).contiguous().view(N, B * L, E)

        combined_mask_idx_tensor = None
        marker_mask = None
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
            marker_mask = torch.ones(N, dtype=torch.bool, device=x.device)
            marker_mask[combined_mask_idx_tensor] = False
            kv_masked = kv_input.clone()
            kv_masked[~marker_mask] = 0.0
            agg = kv_masked.sum(dim=0) / marker_mask.sum().clamp(min=1)
        else:
            agg = kv_input.mean(dim=0)

        agg = agg.view(B, L, E)

        if capture_attn_output:
            self.aggregation_attn_output = agg.detach().cpu()
        else:
            self.aggregation_attn_output = None

        # 4. FC Output
        out = self.fc(agg)

        # Store attention weights
        if need_attn:
            self.intra_attn_weights = self.spatial_transformer.intra_attn_weights
            self.inter_attn_weights = self.spatial_transformer.inter_attn_weights
            self.temporal_attn_weights = self.temporal_transformer.attn_weights
            # Uniform aggregation weights
            num_heads = self.agg_attn.num_heads
            key_len = N
            uniform_weights = torch.ones(B, L, num_heads, key_len, device=x.device) / key_len
            if combined_mask_idx_tensor is not None and combined_mask_idx_tensor.numel() > 0:
                idx_cpu = combined_mask_idx_tensor.cpu()
                uniform_weights[:, :, :, idx_cpu] = 0
                uniform_weights = uniform_weights / uniform_weights.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            self.aggregation_attn_weights = uniform_weights.cpu()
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

    def _forward_temporal_zero_attn(self, x, need_attn, average_attn_weights, capture_attn_output):
        """Forward through TemporalTransformer with ZEROED attention output."""
        B, L, N, E = x.size()

        # Projection and positional encoding (unchanged)
        x = x.permute(2, 0, 1, 3).contiguous().view(N * B, L, E).transpose(0, 1)
        x = self.temporal_transformer.input_projection(x)
        x = self.temporal_transformer.positional_encoding(x)

        # Process through all layers with zeroed attention
        for layer in self.temporal_transformer.layers:
            h = layer.ln1(x)
            # === ABLATION: Set attn_out = 0 ===
            attn_out = torch.zeros_like(h)
            x = x + layer.dropout(attn_out)
            # FFN (unchanged, still active)
            x = x + layer.ffn(layer.ln2(x))

        x = x.transpose(0, 1).contiguous().view(N, B, L, -1).permute(1, 2, 0, 3)

        if need_attn:
            num_heads = self.temporal_transformer.layers[-1].self_attn.num_heads
            zero_w = torch.zeros(B, N, num_heads, L, L, device=x.device)
            self.temporal_transformer.attn_weights = zero_w.cpu()
        else:
            self.temporal_transformer.attn_weights = None

        if capture_attn_output:
            zero_temporal_output = torch.zeros(B, L, N, x.shape[-1], device=x.device)
            self.temporal_transformer.attn_output = zero_temporal_output.cpu()
        else:
            self.temporal_transformer.attn_output = None

        return x


class TemporalOnly(HierarchicalSpatialTemporalTransformer):
    """
    Ablation Study: Temporal attention only (spatial attention disabled).

    This ablation model keeps temporal attention active while disabling spatial:

    1. **Spatial Attention (Intra-part & Inter-part)**:
       - Attention outputs set to ZERO
       - FFN and residual connections remain active
       - Residual becomes: x = x + 0 = x

    2. **Temporal Attention**:
       - ACTIVE (normal attention computation)
       - FFN and residual connections active

    3. **Aggregation**:
       - Uses UNIFORM pooling (equal weight 1/N for all markers)
       - Cannot zero aggregation output (no residual connection)
       - Preserves representation magnitude

    **Purpose**: Isolate the contribution of temporal vs spatial attention
    **Parameter Count**: Identical to full model (all parameters preserved)
    """
    def __init__(self, marker_dim, spatial_dim, temporal_dim, spatial_num_heads,
                 temporal_num_heads, fc_dim, output_dim, dropout, part_mapping,
                 agg_num_heads=4):
        super().__init__(
            marker_dim=marker_dim,
            spatial_dim=spatial_dim,
            temporal_dim=temporal_dim,
            spatial_num_heads=spatial_num_heads,
            temporal_num_heads=temporal_num_heads,
            fc_dim=fc_dim,
            output_dim=output_dim,
            dropout=dropout,
            part_mapping=part_mapping,
            agg_num_heads=agg_num_heads
        )
        self._ablation_mode = "temporal_only"

    def forward(
        self,
        x,
        need_attn=False,
        average_attn_weights=False,
        capture_attn_output=False,
        part_mask=None,
        temporal_zero_parts=None,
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
            temporal_zero_list = []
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

        # 1. Spatial processing with ZEROED attention
        s = self._forward_spatial_zero_attn(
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

        # 2. Temporal processing (NORMAL - attention active)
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

        # 3. Aggregation with uniform pooling
        B, L, N, E = t.shape
        kv_input = t.permute(2, 0, 1, 3).contiguous().view(N, B * L, E)

        combined_mask_idx_tensor = None
        marker_mask = None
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
            marker_mask = torch.ones(N, dtype=torch.bool, device=x.device)
            marker_mask[combined_mask_idx_tensor] = False
            kv_masked = kv_input.clone()
            kv_masked[~marker_mask] = 0.0
            agg = kv_masked.sum(dim=0) / marker_mask.sum().clamp(min=1)
        else:
            agg = kv_input.mean(dim=0)

        agg = agg.view(B, L, E)

        if capture_attn_output:
            self.aggregation_attn_output = agg.detach().cpu()
        else:
            self.aggregation_attn_output = None

        # 4. FC Output
        out = self.fc(agg)

        # Store attention weights
        if need_attn:
            self.intra_attn_weights = self.spatial_transformer.intra_attn_weights
            self.inter_attn_weights = self.spatial_transformer.inter_attn_weights
            self.temporal_attn_weights = self.temporal_transformer.attn_weights
            # Uniform aggregation weights
            num_heads = self.agg_attn.num_heads
            key_len = N
            uniform_weights = torch.ones(B, L, num_heads, key_len, device=x.device) / key_len
            if combined_mask_idx_tensor is not None and combined_mask_idx_tensor.numel() > 0:
                idx_cpu = combined_mask_idx_tensor.cpu()
                uniform_weights[:, :, :, idx_cpu] = 0
                uniform_weights = uniform_weights / uniform_weights.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            self.aggregation_attn_weights = uniform_weights.cpu()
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

    def _forward_spatial_zero_attn(self, x, need_attn, capture_attn_output, part_mask):
        """Forward through TwoStageSpatialAttention with ZEROED attention outputs."""
        B, L, N, D = x.shape
        E = self.spatial_transformer.input_projection.out_features

        # 1. Input projection (unchanged)
        x_proj = self.spatial_transformer.ln_in(self.spatial_transformer.input_projection(x))
        x_out = torch.zeros_like(x_proj)

        if part_mask is None:
            part_keep = torch.ones(self.spatial_transformer.num_parts, dtype=torch.bool, device=x.device)
        else:
            part_keep = torch.as_tensor(part_mask, dtype=torch.bool, device=x.device)

        idx_tensor = None
        if not part_keep.all():
            masked_marker_indices = []
            for keep_flag, marker_idxs in zip(part_keep.tolist(), self.spatial_transformer.part_indices):
                if not keep_flag:
                    masked_marker_indices.extend(int(idx) for idx in marker_idxs)
            if masked_marker_indices:
                idx_tensor = torch.as_tensor(masked_marker_indices, dtype=torch.long, device=x.device)
                x_proj = x_proj.clone()
                x_proj.index_fill_(2, idx_tensor, 0.0)

        # === Intra-Part: ZERO attention, keep FFN ===
        if need_attn:
            self.spatial_transformer.intra_attn_weights.clear()
        if capture_attn_output:
            self.spatial_transformer.intra_attn_outputs.clear()

        for i, part_idxs in enumerate(self.spatial_transformer.part_indices):
            part_features = x_proj[:, :, part_idxs, :]
            N_part = part_features.shape[2]

            if not part_keep[i]:
                if need_attn:
                    zero_weights = torch.zeros(
                        B, L, self.spatial_transformer.intra_attn.num_heads, N_part, N_part,
                        device=x.device
                    )
                    self.spatial_transformer.intra_attn_weights[i] = zero_weights.cpu()
                if capture_attn_output:
                    zero_output = torch.zeros(B, L, N_part, E, device=x.device)
                    self.spatial_transformer.intra_attn_outputs[i] = zero_output.cpu()
                continue

            mha_input = part_features.view(B * L, N_part, E).transpose(0, 1)
            h = self.spatial_transformer.intra_ln1(mha_input)
            attn_out = torch.zeros_like(h)  # ZEROED!
            intra_output = mha_input + attn_out
            intra_output = intra_output + self.spatial_transformer.intra_ffn(
                self.spatial_transformer.intra_ln2(intra_output)
            )

            intra_output_reshaped = intra_output.transpose(0, 1).view(B, L, N_part, E)
            x_out[:, :, part_idxs, :] = intra_output_reshaped

            if need_attn:
                zero_w = torch.zeros(
                    B, L, self.spatial_transformer.intra_attn.num_heads, N_part, N_part,
                    device=x.device
                )
                self.spatial_transformer.intra_attn_weights[i] = zero_w.cpu()

            if capture_attn_output:
                zero_output = torch.zeros(B, L, N_part, E, device=x.device)
                self.spatial_transformer.intra_attn_outputs[i] = zero_output.cpu()

        # === Inter-Part: ZERO attention, keep FFN ===
        part_tokens_list = []
        for part_idxs in self.spatial_transformer.part_indices:
            pooled_features = x_out[:, :, part_idxs, :].mean(dim=2)
            part_tokens_list.append(pooled_features)
        part_tokens = torch.stack(part_tokens_list, dim=2)

        part_tokens_reshaped = part_tokens.view(B * L, self.spatial_transformer.num_parts, E).transpose(0, 1)

        if part_keep.any():
            h = self.spatial_transformer.inter_ln1(part_tokens_reshaped)
            updated_part_tokens_attn_out = torch.zeros_like(h)  # ZEROED!
            updated_part_tokens = part_tokens_reshaped + updated_part_tokens_attn_out
            h = self.spatial_transformer.inter_ln2(updated_part_tokens)
            ffn_out = self.spatial_transformer.inter_ffn(h)
            updated_part_tokens = updated_part_tokens + ffn_out
        else:
            updated_part_tokens = part_tokens_reshaped

        updated_part_tokens = updated_part_tokens.transpose(0, 1).view(B, L, self.spatial_transformer.num_parts, E)

        if not part_keep.all():
            keep_mask = part_keep.to(updated_part_tokens.dtype).view(1, 1, -1, 1)
            updated_part_tokens = updated_part_tokens * keep_mask

        if need_attn:
            inter_weights = torch.zeros(
                B, L, self.spatial_transformer.inter_attn.num_heads,
                self.spatial_transformer.num_parts, self.spatial_transformer.num_parts,
                device=x.device
            )
            self.spatial_transformer.inter_attn_weights = inter_weights.cpu()

        if capture_attn_output:
            zero_inter_output = torch.zeros(B, L, self.spatial_transformer.num_parts, E, device=x.device)
            if not part_keep.all():
                keep_mask = part_keep.to(zero_inter_output.dtype).view(1, 1, -1, 1)
                zero_inter_output = zero_inter_output * keep_mask
            self.spatial_transformer.inter_attn_outputs = zero_inter_output.cpu()

        # Information distribution (unchanged)
        distributed_info = torch.zeros_like(x_out)
        for i, part_idxs in enumerate(self.spatial_transformer.part_indices):
            part_update_info = updated_part_tokens[:, :, i, :]
            distributed_info[:, :, part_idxs, :] = part_update_info.unsqueeze(2)
            if not part_keep[i]:
                distributed_info[:, :, part_idxs, :] = 0.0

        final_output = self.spatial_transformer.ln_out(x_out + distributed_info)

        if idx_tensor is not None:
            final_output = final_output.clone()
            final_output.index_fill_(2, idx_tensor, 0.0)

        return final_output


class HierarchicalMeanPoolAgg(HierarchicalSpatialTemporalTransformer):
    """
    Ablation Study: Full Hierarchical model with Mean Pooling Aggregation.

    This ablation model keeps all attention mechanisms active but replaces
    the learnable attention aggregation with simple mean pooling:

    1. **Spatial Attention (Intra-part & Inter-part)**:
       - ACTIVE (normal attention computation)

    2. **Temporal Attention**:
       - ACTIVE (normal attention computation)

    3. **Aggregation**:
       - Uses MEAN pooling instead of attention aggregation
       - No learnable query token
       - Equal weight 1/N for all markers

    **Purpose**: Isolate the contribution of learnable attention aggregation
    """
    def __init__(self, marker_dim, spatial_dim, temporal_dim, spatial_num_heads,
                 temporal_num_heads, fc_dim, output_dim, dropout, part_mapping,
                 agg_num_heads=4):
        super().__init__(
            marker_dim=marker_dim,
            spatial_dim=spatial_dim,
            temporal_dim=temporal_dim,
            spatial_num_heads=spatial_num_heads,
            temporal_num_heads=temporal_num_heads,
            fc_dim=fc_dim,
            output_dim=output_dim,
            dropout=dropout,
            part_mapping=part_mapping,
            agg_num_heads=agg_num_heads
        )
        self._ablation_mode = "mean_pool_agg"

    def forward(
        self,
        x,
        need_attn=False,
        average_attn_weights=False,
        capture_attn_output=False,
        part_mask=None,
        temporal_zero_parts=None,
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
            temporal_zero_list = []
            for part_idx in temporal_zero_parts:
                if part_idx < 0 or part_idx >= len(self.spatial_transformer.part_indices):
                    raise IndexError(
                        f"temporal_zero_parts index {part_idx} out of range."
                    )
                temporal_zero_list.extend(int(idx) for idx in self.spatial_transformer.part_indices[part_idx])
            if temporal_zero_list:
                temporal_zero_marker_idx_tensor = torch.as_tensor(
                    sorted(set(temporal_zero_list)), dtype=torch.long, device=x.device
                )

        # 1. Spatial processing (NORMAL - attention active)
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

        # 2. Temporal processing (NORMAL - attention active)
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

        # 3. Aggregation with MEAN POOLING (instead of attention)
        B, L, N, E = t.shape
        kv_input = t.permute(2, 0, 1, 3).contiguous().view(N, B * L, E)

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
            marker_mask = torch.ones(N, dtype=torch.bool, device=x.device)
            marker_mask[combined_mask_idx_tensor] = False
            kv_masked = kv_input.clone()
            kv_masked[~marker_mask] = 0.0
            agg = kv_masked.sum(dim=0) / marker_mask.sum().clamp(min=1)
        else:
            agg = kv_input.mean(dim=0)

        agg = agg.view(B, L, E)

        if capture_attn_output:
            self.aggregation_attn_output = agg.detach().cpu()
        else:
            self.aggregation_attn_output = None

        # 4. FC Output
        out = self.fc(agg)

        # Store attention weights
        if need_attn:
            self.intra_attn_weights = self.spatial_transformer.intra_attn_weights
            self.inter_attn_weights = self.spatial_transformer.inter_attn_weights
            self.temporal_attn_weights = self.temporal_transformer.attn_weights
            num_heads = self.agg_attn.num_heads
            key_len = N
            uniform_weights = torch.ones(B, L, num_heads, key_len, device=x.device) / key_len
            if combined_mask_idx_tensor is not None and combined_mask_idx_tensor.numel() > 0:
                idx_cpu = combined_mask_idx_tensor.cpu()
                uniform_weights[:, :, :, idx_cpu] = 0
                uniform_weights = uniform_weights / uniform_weights.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            self.aggregation_attn_weights = uniform_weights.cpu()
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


# =============================================================================
# Baseline (Flat SpatialTemporalTransformer) Ablation Models
# =============================================================================

class BaselineSpatialOnly(SpatialTemporalTransformer):
    """
    Ablation Study: Baseline with Spatial attention only (temporal disabled).
    """
    def __init__(self, marker_dim, spatial_dim, temporal_dim, spatial_num_heads,
                 temporal_num_heads, fc_dim, output_dim, dropout, num_markers=None,
                 agg_num_heads=4, num_spatial_layers=1, num_temporal_layers=1):
        super().__init__(
            marker_dim=marker_dim,
            spatial_dim=spatial_dim,
            temporal_dim=temporal_dim,
            spatial_num_heads=spatial_num_heads,
            temporal_num_heads=temporal_num_heads,
            fc_dim=fc_dim,
            output_dim=output_dim,
            dropout=dropout,
            num_markers=num_markers,
            agg_num_heads=agg_num_heads,
            num_spatial_layers=num_spatial_layers,
            num_temporal_layers=num_temporal_layers
        )
        self._ablation_mode = "baseline_spatial_only"

    def forward(self, x, need_attn=False, average_attn_weights=False, capture_attn_output=False):
        # 1. Spatial processing (NORMAL)
        s = self.spatial_transformer(
            x, need_attn=need_attn, average_attn_weights=average_attn_weights,
            capture_attn_output=capture_attn_output,
        )
        # 2. Temporal processing with ZEROED attention
        t = self._forward_temporal_zero_attn(s, need_attn, capture_attn_output)
        # 3. Mean pooling aggregation
        B, L, N, E = t.shape
        agg = t.mean(dim=2)  # [B, L, E]
        if capture_attn_output:
            self.aggregation_attn_output = agg.detach().cpu()
        # 4. FC Output
        out = self.fc(agg)
        if need_attn:
            self.spatial_attn_weights = self.spatial_transformer.attn_weights
            self.temporal_attn_weights = self.temporal_transformer.attn_weights
            self.aggregation_attn_weights = torch.ones(B, L, self.agg_attn.num_heads, N, device=x.device) / N
        return out.squeeze(-1) if self.output_dim == 1 else out

    def _forward_temporal_zero_attn(self, x, need_attn, capture_attn_output):
        B, L, N, E = x.size()
        x = x.permute(2, 0, 1, 3).contiguous().view(N * B, L, E).transpose(0, 1)
        x = self.temporal_transformer.input_projection(x)
        x = self.temporal_transformer.positional_encoding(x)
        for layer in self.temporal_transformer.layers:
            h = layer.ln1(x)
            attn_out = torch.zeros_like(h)
            x = x + layer.dropout(attn_out)
            x = x + layer.ffn(layer.ln2(x))
        x = x.transpose(0, 1).contiguous().view(N, B, L, -1).permute(1, 2, 0, 3)
        if need_attn:
            num_heads = self.temporal_transformer.layers[-1].self_attn.num_heads
            self.temporal_transformer.attn_weights = torch.zeros(B, N, num_heads, L, L, device=x.device).cpu()
        return x


class BaselineTemporalOnly(SpatialTemporalTransformer):
    """
    Ablation Study: Baseline with Temporal attention only (spatial disabled).
    """
    def __init__(self, marker_dim, spatial_dim, temporal_dim, spatial_num_heads,
                 temporal_num_heads, fc_dim, output_dim, dropout, num_markers=None,
                 agg_num_heads=4, num_spatial_layers=1, num_temporal_layers=1):
        super().__init__(
            marker_dim=marker_dim,
            spatial_dim=spatial_dim,
            temporal_dim=temporal_dim,
            spatial_num_heads=spatial_num_heads,
            temporal_num_heads=temporal_num_heads,
            fc_dim=fc_dim,
            output_dim=output_dim,
            dropout=dropout,
            num_markers=num_markers,
            agg_num_heads=agg_num_heads,
            num_spatial_layers=num_spatial_layers,
            num_temporal_layers=num_temporal_layers
        )
        self._ablation_mode = "baseline_temporal_only"

    def forward(self, x, need_attn=False, average_attn_weights=False, capture_attn_output=False):
        # 1. Spatial processing with ZEROED attention
        s = self._forward_spatial_zero_attn(x, need_attn, capture_attn_output)
        # 2. Temporal processing (NORMAL)
        t = self.temporal_transformer(
            s, need_attn=need_attn, average_attn_weights=average_attn_weights,
            capture_attn_output=capture_attn_output,
        )
        # 3. Mean pooling aggregation
        B, L, N, E = t.shape
        agg = t.mean(dim=2)
        if capture_attn_output:
            self.aggregation_attn_output = agg.detach().cpu()
        # 4. FC Output
        out = self.fc(agg)
        if need_attn:
            self.spatial_attn_weights = self.spatial_transformer.attn_weights
            self.temporal_attn_weights = self.temporal_transformer.attn_weights
            self.aggregation_attn_weights = torch.ones(B, L, self.agg_attn.num_heads, N, device=x.device) / N
        return out.squeeze(-1) if self.output_dim == 1 else out

    def _forward_spatial_zero_attn(self, x, need_attn, capture_attn_output):
        B, L, N, D = x.size()
        x = x.view(B * L, N, D).transpose(0, 1).contiguous()
        x = self.spatial_transformer.input_projection(x)
        if self.spatial_transformer.marker_embed is not None:
            ids = torch.arange(N, device=x.device)
            x = x + self.spatial_transformer.marker_embed(ids).unsqueeze(1)
        for layer in self.spatial_transformer.layers:
            h = layer.ln1(x)
            attn_out = torch.zeros_like(h)
            x = x + layer.dropout(attn_out)
            x = x + layer.ffn(layer.ln2(x))
        x = x.transpose(0, 1).contiguous().view(B, L, N, -1)
        if need_attn:
            num_heads = self.spatial_transformer.layers[-1].self_attn.num_heads
            self.spatial_transformer.attn_weights = torch.zeros(B, L, num_heads, N, N, device=x.device).cpu()
        return x


class BaselineNoAttn(SpatialTemporalTransformer):
    """
    Ablation Study: Baseline with all attention disabled.
    """
    def __init__(self, marker_dim, spatial_dim, temporal_dim, spatial_num_heads,
                 temporal_num_heads, fc_dim, output_dim, dropout, num_markers=None,
                 agg_num_heads=4, num_spatial_layers=1, num_temporal_layers=1):
        super().__init__(
            marker_dim=marker_dim,
            spatial_dim=spatial_dim,
            temporal_dim=temporal_dim,
            spatial_num_heads=spatial_num_heads,
            temporal_num_heads=temporal_num_heads,
            fc_dim=fc_dim,
            output_dim=output_dim,
            dropout=dropout,
            num_markers=num_markers,
            agg_num_heads=agg_num_heads,
            num_spatial_layers=num_spatial_layers,
            num_temporal_layers=num_temporal_layers
        )
        self._ablation_mode = "baseline_no_attn"

    def forward(self, x, need_attn=False, average_attn_weights=False, capture_attn_output=False):
        # 1. Spatial processing with ZEROED attention
        s = self._forward_spatial_zero_attn(x, need_attn, capture_attn_output)
        # 2. Temporal processing with ZEROED attention
        t = self._forward_temporal_zero_attn(s, need_attn, capture_attn_output)
        # 3. Mean pooling aggregation
        B, L, N, E = t.shape
        agg = t.mean(dim=2)
        if capture_attn_output:
            self.aggregation_attn_output = agg.detach().cpu()
        # 4. FC Output
        out = self.fc(agg)
        if need_attn:
            self.spatial_attn_weights = self.spatial_transformer.attn_weights
            self.temporal_attn_weights = self.temporal_transformer.attn_weights
            self.aggregation_attn_weights = torch.ones(B, L, self.agg_attn.num_heads, N, device=x.device) / N
        return out.squeeze(-1) if self.output_dim == 1 else out

    def _forward_spatial_zero_attn(self, x, need_attn, capture_attn_output):
        B, L, N, D = x.size()
        x = x.view(B * L, N, D).transpose(0, 1).contiguous()
        x = self.spatial_transformer.input_projection(x)
        if self.spatial_transformer.marker_embed is not None:
            ids = torch.arange(N, device=x.device)
            x = x + self.spatial_transformer.marker_embed(ids).unsqueeze(1)
        for layer in self.spatial_transformer.layers:
            h = layer.ln1(x)
            attn_out = torch.zeros_like(h)
            x = x + layer.dropout(attn_out)
            x = x + layer.ffn(layer.ln2(x))
        x = x.transpose(0, 1).contiguous().view(B, L, N, -1)
        if need_attn:
            num_heads = self.spatial_transformer.layers[-1].self_attn.num_heads
            self.spatial_transformer.attn_weights = torch.zeros(B, L, num_heads, N, N, device=x.device).cpu()
        return x

    def _forward_temporal_zero_attn(self, x, need_attn, capture_attn_output):
        B, L, N, E = x.size()
        x = x.permute(2, 0, 1, 3).contiguous().view(N * B, L, E).transpose(0, 1)
        x = self.temporal_transformer.input_projection(x)
        x = self.temporal_transformer.positional_encoding(x)
        for layer in self.temporal_transformer.layers:
            h = layer.ln1(x)
            attn_out = torch.zeros_like(h)
            x = x + layer.dropout(attn_out)
            x = x + layer.ffn(layer.ln2(x))
        x = x.transpose(0, 1).contiguous().view(N, B, L, -1).permute(1, 2, 0, 3)
        if need_attn:
            num_heads = self.temporal_transformer.layers[-1].self_attn.num_heads
            self.temporal_transformer.attn_weights = torch.zeros(B, N, num_heads, L, L, device=x.device).cpu()
        return x


class BaselineMeanPoolAgg(SpatialTemporalTransformer):
    """
    Ablation Study: Baseline with Mean Pooling Aggregation.
    """
    def __init__(self, marker_dim, spatial_dim, temporal_dim, spatial_num_heads,
                 temporal_num_heads, fc_dim, output_dim, dropout, num_markers=None,
                 agg_num_heads=4, num_spatial_layers=1, num_temporal_layers=1):
        super().__init__(
            marker_dim=marker_dim,
            spatial_dim=spatial_dim,
            temporal_dim=temporal_dim,
            spatial_num_heads=spatial_num_heads,
            temporal_num_heads=temporal_num_heads,
            fc_dim=fc_dim,
            output_dim=output_dim,
            dropout=dropout,
            num_markers=num_markers,
            agg_num_heads=agg_num_heads,
            num_spatial_layers=num_spatial_layers,
            num_temporal_layers=num_temporal_layers
        )
        self._ablation_mode = "baseline_mean_pool_agg"

    def forward(self, x, need_attn=False, average_attn_weights=False, capture_attn_output=False):
        # 1. Spatial processing (NORMAL)
        s = self.spatial_transformer(
            x, need_attn=need_attn, average_attn_weights=average_attn_weights,
            capture_attn_output=capture_attn_output,
        )
        # 2. Temporal processing (NORMAL)
        t = self.temporal_transformer(
            s, need_attn=need_attn, average_attn_weights=average_attn_weights,
            capture_attn_output=capture_attn_output,
        )
        # 3. Mean pooling aggregation (instead of attention)
        B, L, N, E = t.shape
        agg = t.mean(dim=2)  # [B, L, E]
        if capture_attn_output:
            self.aggregation_attn_output = agg.detach().cpu()
        # 4. FC Output
        out = self.fc(agg)
        if need_attn:
            self.spatial_attn_weights = self.spatial_transformer.attn_weights
            self.temporal_attn_weights = self.temporal_transformer.attn_weights
            self.aggregation_attn_weights = torch.ones(B, L, self.agg_attn.num_heads, N, device=x.device) / N
        return out.squeeze(-1) if self.output_dim == 1 else out
