"""18-component registry for the BaselineMeanPoolAgg circuit graph.

Spec names (used in output JSON) map to hook names (used by patching_context).
Order is the canonical tie-break order for ranking and pruning.
"""
from __future__ import annotations


SPEC_TO_HOOK: dict[str, str] = {
    # 8 spatial-attention heads
    "h_s_0": "spatial_head_0",
    "h_s_1": "spatial_head_1",
    "h_s_2": "spatial_head_2",
    "h_s_3": "spatial_head_3",
    "h_s_4": "spatial_head_4",
    "h_s_5": "spatial_head_5",
    "h_s_6": "spatial_head_6",
    "h_s_7": "spatial_head_7",
    # spatial MLP
    "mlp_s": "spatial_ffn_delta",
    # 8 temporal-attention heads
    "h_t_0": "head_0",
    "h_t_1": "head_1",
    "h_t_2": "head_2",
    "h_t_3": "head_3",
    "h_t_4": "head_4",
    "h_t_5": "head_5",
    "h_t_6": "head_6",
    "h_t_7": "head_7",
    # temporal MLP
    "mlp_t": "temporal_ffn_delta",
}

ALL_COMPONENTS: list[str] = list(SPEC_TO_HOOK.keys())
HOOK_TO_SPEC: dict[str, str] = {v: k for k, v in SPEC_TO_HOOK.items()}

assert len(ALL_COMPONENTS) == 18
assert len(set(SPEC_TO_HOOK.values())) == 18


def to_hook_names(component_set: list[str]) -> list[str]:
    """Translate spec names to hook names. Raises on unknown component."""
    return [SPEC_TO_HOOK[c] for c in component_set]
