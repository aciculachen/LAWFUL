"""Activation capture and patching hooks for CPT.

Adapted from src/mask/hooks.py, but replaces activations with source-example
activations instead of constants (zero/mean).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Generator

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Activation cache
# ---------------------------------------------------------------------------


@dataclass
class ActivationCache:
    """Stores all node activations from a single forward pass.

    Shapes (for batch_size=1):
        spatial_output:     [1, L, N, E_s]
        spatial_per_head:   [1*L, H_s, N, hd_s]  (internal format before out_proj)
        temporal_output:    [1, L, N, E_t]     (full temporal transformer output)
        temporal_per_head:  [N*1, H, L, hd]   (internal format before out_proj)
        temporal_mlp_delta: [L, N*1, E_t]      (internal format)
        aggregation_output: [1, L, E_t]         (after attention pooling, before FC)
    """

    spatial_output: torch.Tensor | None = None
    spatial_per_head: torch.Tensor | None = None
    spatial_input_proj: torch.Tensor | None = None     # [N, B*L, E] after input_proj + marker_embed
    spatial_attn_delta: torch.Tensor | None = None     # [N, B*L, E] dropout(attn_out)
    spatial_ffn_delta: torch.Tensor | None = None      # [N, B*L, E] FFN output before residual
    temporal_output: torch.Tensor | None = None
    temporal_per_head: torch.Tensor | None = None
    temporal_attn_delta: torch.Tensor | None = None     # [L, N*B, E_t] dropout(attn_out) (= attn_out in eval)
    temporal_mlp_delta: torch.Tensor | None = None
    aggregation_output: torch.Tensor | None = None


def interpolate_cache(
    base_cache: "ActivationCache",
    source_cache: "ActivationCache",
    alpha: float,
) -> "ActivationCache":
    """Create interpolated cache: (1 - alpha) * base + alpha * source.

    All ActivationCache fields are float32 CPU tensors, so element-wise
    linear interpolation is safe for every field.
    """
    from dataclasses import fields as dc_fields

    kwargs = {}
    for f in dc_fields(ActivationCache):
        base_val = getattr(base_cache, f.name)
        src_val = getattr(source_cache, f.name)
        if base_val is not None and src_val is not None:
            kwargs[f.name] = (1.0 - alpha) * base_val + alpha * src_val
        else:
            kwargs[f.name] = None
    return ActivationCache(**kwargs)


# ---------------------------------------------------------------------------
# Capture
# ---------------------------------------------------------------------------


class _CaptureOutputHook:
    """Forward hook that captures a module's output (detached, on CPU)."""

    def __init__(self):
        self.output: torch.Tensor | None = None

    def __call__(self, module, inp, output):
        out = output[0] if isinstance(output, tuple) else output
        self.output = out.detach().cpu()


def capture_all_activations(
    model: nn.Module,
    input_tensor: torch.Tensor,
    device: torch.device,
) -> ActivationCache:
    """Run a single forward pass and capture activations at all intervention points.

    Args:
        model: SpatialTemporalTransformer (frozen, eval mode).
        input_tensor: [1, L, N, D] single example.
        device: torch device.

    Returns:
        ActivationCache with all node activations.
    """
    cache = ActivationCache()
    handles = []
    spatial = model.spatial_transformer
    temporal = model.temporal_transformer
    spatial_last_layer = spatial.layers[-1]
    temporal_last_layer = temporal.layers[-1]

    # 1) Spatial output hook
    spatial_hook = _CaptureOutputHook()
    handles.append(spatial.register_forward_hook(spatial_hook))

    # 1b) Temporal output hook (full layer output for layer-level patching)
    temporal_hook = _CaptureOutputHook()
    handles.append(temporal.register_forward_hook(temporal_hook))

    # 2) Enable per-head capture (both spatial and temporal)
    spatial.enable_per_head_capture()
    temporal.enable_per_head_capture()

    # 3) Enable MLP probe capture (for mlp_delta)
    temporal.enable_mlp_probe_capture()

    # 4) Enable spatial residual stream capture
    spatial.enable_residual_capture()

    try:
        with torch.inference_mode():
            model(
                input_tensor.to(device),
                capture_attn_output=True,
            )

        # Collect cached activations
        cache.spatial_output = spatial_hook.output  # [1, L, N, E_s]
        cache.temporal_output = temporal_hook.output  # [1, L, N, E_t]

        if spatial_last_layer.per_head_output is not None:
            cache.spatial_per_head = spatial_last_layer.per_head_output.clone()  # [B*L, H_s, N, hd_s]

        # Spatial residual stream components
        if spatial.input_proj_output is not None:
            cache.spatial_input_proj = spatial.input_proj_output.clone()  # [N, B*L, E]
        if spatial_last_layer.attn_delta is not None:
            cache.spatial_attn_delta = spatial_last_layer.attn_delta.clone()  # [N, B*L, E]
        if spatial_last_layer.ffn_delta is not None:
            cache.spatial_ffn_delta = spatial_last_layer.ffn_delta.clone()  # [N, B*L, E]

        if temporal_last_layer.per_head_output is not None:
            cache.temporal_per_head = temporal_last_layer.per_head_output.clone()  # [N*B, H, L, hd]

        # attn_out_raw is captured when _capture_mlp_probes=True; in eval mode dropout=identity
        if temporal_last_layer.attn_out_raw is not None:
            cache.temporal_attn_delta = temporal_last_layer.attn_out_raw.clone()  # [L, N*B, E_t]

        if temporal_last_layer.mlp_delta is not None:
            cache.temporal_mlp_delta = temporal_last_layer.mlp_delta.clone()  # [L, N*B, E_t]

        if model.aggregation_attn_output is not None:
            cache.aggregation_output = model.aggregation_attn_output.clone()  # [B, L, E_t]

    finally:
        for h in handles:
            h.remove()
        spatial.disable_per_head_capture()
        spatial.disable_residual_capture()
        temporal.disable_per_head_capture()
        temporal.disable_mlp_probe_capture()

    return cache


# ---------------------------------------------------------------------------
# Patching hooks (replace activations with source values)
# ---------------------------------------------------------------------------


class _PatchSpatialHook:
    """Forward hook that replaces spatial transformer output with source activation."""

    def __init__(self, source_activation: torch.Tensor):
        self.source_activation = source_activation  # [1, L, N, E_s]

    def __call__(self, module, inp, output):
        rep = self.source_activation.to(output.device)
        if isinstance(output, tuple):
            return (rep,) + output[1:]
        return rep


class _PatchTemporalHook:
    """Forward hook that replaces temporal transformer output with source activation."""

    def __init__(self, source_activation: torch.Tensor):
        self.source_activation = source_activation  # [1, L, N, E_t]

    def __call__(self, module, inp, output):
        rep = self.source_activation.to(output.device)
        if isinstance(output, tuple):
            return (rep,) + output[1:]
        return rep


class _PatchAggregationHook:
    """Forward hook on agg_attn that replaces attn_output with source activation.

    agg_attn output format: (attn_output [1, B*L, E_t], attn_weights).
    Source aggregation_output is stored as [B, L, E_t] and must be reshaped.
    """

    def __init__(self, source_activation: torch.Tensor):
        self.source_activation = source_activation  # [B, L, E_t]

    def __call__(self, module, inp, output):
        attn_output, attn_weights = output
        B_L = attn_output.shape[1]
        # Reshape [B, L, E] -> [1, B*L, E]
        rep = self.source_activation.reshape(1, B_L, -1).to(attn_output.device)
        return (rep, attn_weights)


class _PatchSpatialInputProjPreHook:
    """Forward pre-hook on first SpatialTransformerLayer that replaces input.

    Replaces x (the residual stream after input_proj + marker_embed) with source values.
    """

    def __init__(self, source_activation: torch.Tensor):
        self.source_activation = source_activation  # [N, B*L, E]

    def __call__(self, module, args):
        rep = self.source_activation.to(args[0].device)
        return (rep,) + args[1:]


def _make_spatial_layer_patched_forward(
    layer,
    source_attn_delta: torch.Tensor | None = None,
    source_ffn_delta: torch.Tensor | None = None,
):
    """Create patched forward for SpatialTransformerLayer that replaces attn_delta and/or ffn_delta.

    Args:
        layer: SpatialTransformerLayer.
        source_attn_delta: [N, B*L, E] source's dropout(attn_out). If None, use base.
        source_ffn_delta: [N, B*L, E] source's FFN output. If None, use base.
    """

    def patched_forward(x, need_attn=False, average_attn_weights=False):
        h = layer.ln1(x)
        if layer._capture_per_head:
            attn_out, attn_w = layer._forward_capture_heads(h)
        else:
            attn_out, attn_w = layer.self_attn(
                h, h, h, need_weights=need_attn,
                average_attn_weights=average_attn_weights,
            )

        if source_attn_delta is not None:
            rep = source_attn_delta.to(x.device)
            if layer._capture_residual_stream:
                layer.attn_delta = rep.detach().cpu()
            x = x + rep
        else:
            attn_d = layer.dropout(attn_out)
            if layer._capture_residual_stream:
                layer.attn_delta = attn_d.detach().cpu()
            x = x + attn_d

        if source_ffn_delta is not None:
            rep = source_ffn_delta.to(x.device)
            if layer._capture_residual_stream:
                layer.ffn_delta = rep.detach().cpu()
            x = x + rep
        else:
            ffn_d = layer.ffn(layer.ln2(x))
            if layer._capture_residual_stream:
                layer.ffn_delta = ffn_d.detach().cpu()
            x = x + ffn_d

        return x, attn_out, attn_w

    return patched_forward


def _make_spatial_head_patched_capture(layer, patch_map: dict[int, torch.Tensor]):
    """Create patched _forward_capture_heads for spatial transformer.

    Args:
        layer: SpatialTransformerLayer.
        patch_map: {head_idx: source_activation [B*L, N, hd_s]}.
    """

    def _patched(h):
        N_seq, bsz, E = h.shape
        qkv = F.linear(h, layer.self_attn.in_proj_weight,
                        layer.self_attn.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(N_seq, bsz, layer.num_heads, layer.head_dim).permute(1, 2, 0, 3)
        k = k.view(N_seq, bsz, layer.num_heads, layer.head_dim).permute(1, 2, 0, 3)
        v = v.view(N_seq, bsz, layer.num_heads, layer.head_dim).permute(1, 2, 0, 3)

        drop_p = 0.0 if not layer.training else layer.dropout.p
        attn_out_heads = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p)
        # attn_out_heads: [bsz, num_heads, N_seq, head_dim]

        for h_idx, source_act in patch_map.items():
            rep = source_act.to(attn_out_heads.device)
            attn_out_heads[:, h_idx, :, :] = rep

        layer.per_head_output = attn_out_heads.detach().cpu()

        attn_out = attn_out_heads.permute(2, 0, 1, 3).contiguous().view(N_seq, bsz, E)
        attn_out = F.linear(attn_out, layer.self_attn.out_proj.weight,
                            layer.self_attn.out_proj.bias)
        return attn_out, None

    return _patched


def _make_head_patched_capture(layer, patch_map: dict[int, torch.Tensor]):
    """Create patched _forward_capture_heads that replaces specific heads.

    Adapted from src/mask/hooks.py::_make_head_masked_capture.

    Args:
        layer: TemporalTransformerLayer.
        patch_map: {head_idx: source_activation [N*B, L, hd]}.
    """

    def _patched(h):
        L_seq, bsz, E = h.shape
        qkv = F.linear(h, layer.self_attn.in_proj_weight,
                        layer.self_attn.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(L_seq, bsz, layer.num_heads, layer.head_dim).permute(1, 2, 0, 3)
        k = k.view(L_seq, bsz, layer.num_heads, layer.head_dim).permute(1, 2, 0, 3)
        v = v.view(L_seq, bsz, layer.num_heads, layer.head_dim).permute(1, 2, 0, 3)

        drop_p = 0.0 if not layer.training else layer.dropout.p
        attn_out_heads = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p)
        # attn_out_heads: [bsz, num_heads, L, head_dim]

        for h_idx, source_act in patch_map.items():
            # source_act: [N*B, L, hd] on CPU -> move to device
            rep = source_act.to(attn_out_heads.device)
            attn_out_heads[:, h_idx, :, :] = rep

        layer.per_head_output = attn_out_heads.detach().cpu()

        attn_out = attn_out_heads.permute(2, 0, 1, 3).contiguous().view(L_seq, bsz, E)
        attn_out = F.linear(attn_out, layer.self_attn.out_proj.weight,
                            layer.self_attn.out_proj.bias)
        return attn_out, None

    return _patched


def _make_mlp_patched_forward(layer, source_mlp_delta: torch.Tensor):
    """Create patched forward that replaces mlp_delta with source values.

    Adapted from src/mask/hooks.py::_make_mlp_masked_forward (temporal_mlp_only case).

    Args:
        layer: TemporalTransformerLayer.
        source_mlp_delta: [L, N*B, E_t] source's MLP delta.
    """

    def patched_forward(x, need_attn=False, average_attn_weights=False):
        h = layer.ln1(x)
        if layer._capture_per_head:
            attn_out, attn_w = layer._forward_capture_heads(h)
        else:
            attn_out, attn_w = layer.self_attn(
                h, h, h, need_weights=need_attn,
                average_attn_weights=average_attn_weights,
            )

        if layer._capture_mlp_probes:
            layer.attn_out_raw = attn_out.detach().cpu()

        x = x + layer.dropout(attn_out)

        # MLP with patched delta
        if layer._capture_mlp_probes:
            layer.mlp_before = x.detach().cpu()

        h2 = layer.ln2(x)
        hidden = layer.ffn_linear1(h2)
        hidden = layer.ffn_act(hidden)

        if layer._capture_mlp_probes:
            layer.mlp_hidden = hidden.detach().cpu()

        # Replace delta with source activation
        rep = source_mlp_delta.to(x.device)

        if layer._capture_mlp_probes:
            layer.mlp_delta = rep.detach().cpu()

        x = x + rep

        return x, attn_out, attn_w

    return patched_forward


def _make_temporal_layer_patched_forward(
    layer,
    source_attn_delta: torch.Tensor | None = None,
    source_ffn_delta: torch.Tensor | None = None,
):
    """Create patched forward for TemporalTransformerLayer that replaces attn_delta and/or ffn_delta.

    Mirrors _make_spatial_layer_patched_forward but for temporal layers.

    Args:
        layer: TemporalTransformerLayer.
        source_attn_delta: [L, N*B, E_t] source's dropout(attn_out). If None, use base.
        source_ffn_delta: [L, N*B, E_t] source's FFN output. If None, use base.
    """

    def patched_forward(x, need_attn=False, average_attn_weights=False):
        h = layer.ln1(x)
        if layer._capture_per_head:
            attn_out, attn_w = layer._forward_capture_heads(h)
        else:
            attn_out, attn_w = layer.self_attn(
                h, h, h, need_weights=need_attn,
                average_attn_weights=average_attn_weights,
            )

        if source_attn_delta is not None:
            rep = source_attn_delta.to(x.device)
            if layer._capture_mlp_probes:
                layer.attn_out_raw = rep.detach().cpu()
            x = x + rep
        else:
            if layer._capture_mlp_probes:
                layer.attn_out_raw = attn_out.detach().cpu()
            x = x + layer.dropout(attn_out)

        if source_ffn_delta is not None:
            rep = source_ffn_delta.to(x.device)
            if layer._capture_mlp_probes:
                layer.mlp_delta = rep.detach().cpu()
            x = x + rep
        else:
            if layer._capture_mlp_probes:
                layer.mlp_before = x.detach().cpu()
                h2 = layer.ln2(x)
                hidden = layer.ffn_linear1(h2)
                hidden = layer.ffn_act(hidden)
                layer.mlp_hidden = hidden.detach().cpu()
                hidden = layer.ffn_dropout(hidden)
                delta = layer.ffn_linear2(hidden)
                layer.mlp_delta = delta.detach().cpu()
                x = x + delta
            else:
                x = x + layer.ffn(layer.ln2(x))

        return x, attn_out, attn_w

    return patched_forward


# ---------------------------------------------------------------------------
# Patching context manager
# ---------------------------------------------------------------------------


def _parse_head_index(name: str) -> int | None:
    """Parse 'head_3' -> 3, or return None. For temporal heads only."""
    if name.startswith("head_"):
        try:
            return int(name[5:])
        except ValueError:
            return None
    return None


def _parse_spatial_head_index(name: str) -> int | None:
    """Parse 'spatial_head_3' -> 3, or return None."""
    if name.startswith("spatial_head_"):
        try:
            return int(name[13:])
        except ValueError:
            return None
    return None


@contextmanager
def patching_context(
    model: nn.Module,
    node_names: list[str],
    source_cache: ActivationCache,
    off_path_nodes: list[str] | None = None,
    off_path_cache: ActivationCache | None = None,
) -> Generator[None, None, None]:
    """Context manager that installs patching hooks for specified nodes.

    On-path nodes are patched with source_cache activations.
    Off-path nodes are patched with off_path_cache activations (if provided).

    Adapted from src/mask/hooks.py::masking_context.

    Args:
        model: SpatialTemporalTransformer.
        node_names: On-path nodes to patch with source activations.
        source_cache: ActivationCache from the source example.
        off_path_nodes: Off-path nodes to patch with off-path activations.
        off_path_cache: ActivationCache from the off-path source example.

    Yields:
        None. Model is patched during the context.
    """
    handles: list[torch.utils.hooks.RemovableHook] = []
    patches: list[tuple[object, str, object]] = []  # (obj, attr, original)
    spatial = model.spatial_transformer
    temporal = model.temporal_transformer
    spatial_last_layer = spatial.layers[-1]
    temporal_last_layer = temporal.layers[-1]

    # Merge on-path and off-path into a unified set of (node_name, cache) pairs
    all_patches: dict[str, ActivationCache] = {}
    for name in node_names:
        all_patches[name] = source_cache
    if off_path_nodes and off_path_cache:
        for name in off_path_nodes:
            if name not in all_patches:  # on-path takes precedence
                all_patches[name] = off_path_cache

    try:
        # --- Spatial output (full module) patching ---
        for sname in ("spatial", "spatial_output"):
            if sname in all_patches:
                cache = all_patches[sname]
                hook = _PatchSpatialHook(cache.spatial_output)
                handles.append(spatial.register_forward_hook(hook))
                break  # only one hook needed

        # --- Spatial input_proj patching ---
        if "spatial_input_proj" in all_patches:
            cache = all_patches["spatial_input_proj"]
            if cache.spatial_input_proj is not None:
                hook = _PatchSpatialInputProjPreHook(cache.spatial_input_proj)
                handles.append(spatial.layers[0].register_forward_pre_hook(hook))

        # --- Spatial attn_delta / ffn_delta patching ---
        src_attn_delta = None
        src_ffn_delta = None
        if "spatial_attn_delta" in all_patches:
            cache = all_patches["spatial_attn_delta"]
            src_attn_delta = cache.spatial_attn_delta
        if "spatial_ffn_delta" in all_patches:
            cache = all_patches["spatial_ffn_delta"]
            src_ffn_delta = cache.spatial_ffn_delta
        if src_attn_delta is not None or src_ffn_delta is not None:
            orig_fw = spatial_last_layer.forward
            patches.append((spatial_last_layer, "forward", orig_fw))
            spatial_last_layer.forward = _make_spatial_layer_patched_forward(
                spatial_last_layer, src_attn_delta, src_ffn_delta
            )

        # --- Spatial head patching ---
        spatial_head_patches: dict[int, torch.Tensor] = {}
        for name, cache in all_patches.items():
            sh_idx = _parse_spatial_head_index(name)
            if sh_idx is not None and cache.spatial_per_head is not None:
                # Extract single head: [B*L, H_s, N, hd_s] -> [B*L, N, hd_s]
                spatial_head_patches[sh_idx] = cache.spatial_per_head[:, sh_idx, :, :]

        if spatial_head_patches:
            orig = spatial_last_layer._forward_capture_heads
            patches.append((spatial_last_layer, "_forward_capture_heads", orig))
            spatial_last_layer._forward_capture_heads = _make_spatial_head_patched_capture(
                spatial_last_layer, spatial_head_patches
            )
            patches.append(
                (spatial_last_layer, "_capture_per_head", spatial_last_layer._capture_per_head)
            )
            spatial_last_layer._capture_per_head = True

        # --- Temporal (layer-level) patching ---
        if "temporal" in all_patches:
            cache = all_patches["temporal"]
            if cache.temporal_output is not None:
                hook = _PatchTemporalHook(cache.temporal_output)
                handles.append(temporal.register_forward_hook(hook))

        # --- Temporal head patching ---
        head_patches: dict[int, torch.Tensor] = {}
        for name, cache in all_patches.items():
            h_idx = _parse_head_index(name)
            if h_idx is not None and cache.temporal_per_head is not None:
                # Extract single head: [N*B, H, L, hd] -> [N*B, L, hd]
                head_patches[h_idx] = cache.temporal_per_head[:, h_idx, :, :]

        if head_patches:
            orig = temporal_last_layer._forward_capture_heads
            patches.append((temporal_last_layer, "_forward_capture_heads", orig))
            temporal_last_layer._forward_capture_heads = _make_head_patched_capture(
                temporal_last_layer, head_patches
            )
            patches.append(
                (temporal_last_layer, "_capture_per_head", temporal_last_layer._capture_per_head)
            )
            temporal_last_layer._capture_per_head = True

        # --- Temporal attn_delta / ffn_delta patching ---
        src_temporal_attn = None
        src_temporal_ffn = None
        if "temporal_attn_delta" in all_patches:
            cache = all_patches["temporal_attn_delta"]
            src_temporal_attn = cache.temporal_attn_delta
        if "temporal_ffn_delta" in all_patches:
            cache = all_patches["temporal_ffn_delta"]
            src_temporal_ffn = cache.temporal_mlp_delta
        elif "mlp_delta" in all_patches:  # legacy alias
            cache = all_patches["mlp_delta"]
            src_temporal_ffn = cache.temporal_mlp_delta
        if src_temporal_attn is not None or src_temporal_ffn is not None:
            orig_fw = temporal_last_layer.forward
            patches.append((temporal_last_layer, "forward", orig_fw))
            temporal_last_layer.forward = _make_temporal_layer_patched_forward(
                temporal_last_layer, src_temporal_attn, src_temporal_ffn
            )

        # --- Aggregation patching ---
        if "aggregation" in all_patches:
            cache = all_patches["aggregation"]
            if cache.aggregation_output is not None:
                hook = _PatchAggregationHook(cache.aggregation_output)
                handles.append(model.agg_attn.register_forward_hook(hook))

        yield

    finally:
        for h in handles:
            h.remove()
        for obj, attr, original in reversed(patches):
            setattr(obj, attr, original)
