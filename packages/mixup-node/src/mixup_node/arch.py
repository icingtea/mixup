"""Architecture adapter: the per-MoE-model differences behind mixup's expert plane.

mixup was written against IBM Granite MoE (``granitemoe``). The runtime logic (placement,
dispatch, failover, tiered residency) is architecture-agnostic; only the handful of
model-specific details here differ between MoE architectures. Adding a model such as
Qwen2MoE therefore needs a new branch here — not changes throughout the runtime.

The differences isolated here:
  - the config field naming the routed-expert count and the MoE FFN width;
  - the decoder-layer attribute that holds the sparse-MoE block;
  - the checkpoint layout of expert weights (fused ``input_linear`` vs per-expert
    ``gate_proj``/``up_proj``/``down_proj``);
  - the router / shared-expert key handling for the leader's dense model.
"""

from __future__ import annotations

import copy

import torch
from torch import Tensor
from transformers.models.granitemoe.modeling_granitemoe import GraniteMoeExperts
from transformers.models.qwen2_moe.modeling_qwen2_moe import Qwen2MoeExperts

# --- config introspection -------------------------------------------------


def num_experts(cfg) -> int:
    """Total routed experts: ``num_local_experts`` on granite, ``num_experts`` elsewhere."""
    return int(getattr(cfg, "num_local_experts", None) or getattr(cfg, "num_experts", 0) or 0)


def expert_intermediate(cfg) -> int:
    """The MoE FFN width. Qwen keeps a separate ``moe_intermediate_size`` (the dense MLP
    width is different); granite uses ``intermediate_size``."""
    return int(getattr(cfg, "moe_intermediate_size", None) or cfg.intermediate_size)


def moe_attr(cfg) -> str:
    """The decoder-layer attribute holding the sparse-MoE block."""
    return "block_sparse_moe" if cfg.model_type == "granitemoe" else "mlp"


def is_granite(cfg) -> bool:
    return cfg.model_type == "granitemoe"


def expert_params_per_layer(cfg) -> int:
    """Parameters of one expert in one layer: gate_up (2*i*h) + down (h*i) = 3*i*h."""
    hidden = cfg.hidden_size
    inter = expert_intermediate(cfg)
    return 2 * inter * hidden + hidden * inter


def expert_bytes(cfg, bytes_per_param: int = 2) -> int:
    """Bytes of one expert *across all layers* (2 bytes/param = bf16/fp16 by default)."""
    return expert_params_per_layer(cfg) * cfg.num_hidden_layers * bytes_per_param


# --- expert weights --------------------------------------------------------


def load_expert(reader, cfg, layer: int, expert: int) -> tuple[Tensor, Tensor]:
    """One expert's weights for one layer as ``(gate_up [2i,h], down [h,i])``."""
    if cfg.model_type == "granitemoe":
        prefix = f"model.layers.{layer}.block_sparse_moe"
        gate_up = reader.get_slice(f"{prefix}.input_linear.weight")[expert : expert + 1]
        down = reader.get_slice(f"{prefix}.output_linear.weight")[expert : expert + 1]
        return (
            gate_up.reshape(gate_up.shape[-2], gate_up.shape[-1]),
            down.reshape(down.shape[-2], down.shape[-1]),
        )
    prefix = f"model.layers.{layer}.mlp.experts.{expert}"
    gate = reader.get_tensor(f"{prefix}.gate_proj.weight")
    up = reader.get_tensor(f"{prefix}.up_proj.weight")
    down = reader.get_tensor(f"{prefix}.down_proj.weight")
    return torch.cat([gate, up], dim=0), down


def load_experts(reader, cfg, layer: int, experts: list[int]) -> tuple[Tensor, Tensor]:
    """Owned experts for one layer as fused ``(gate_up [n,2i,h], down [n,h,i])``."""
    if cfg.model_type == "granitemoe":
        prefix = f"model.layers.{layer}.block_sparse_moe"
        all_gate_up = reader.get_slice(f"{prefix}.input_linear.weight")
        all_down = reader.get_slice(f"{prefix}.output_linear.weight")
        gate_up = torch.cat([all_gate_up[e : e + 1] for e in experts], dim=0)
        down = torch.cat([all_down[e : e + 1] for e in experts], dim=0)
        return gate_up, down
    gate_ups: list[Tensor] = []
    downs: list[Tensor] = []
    for e in experts:
        gate_up, down = load_expert(reader, cfg, layer, e)
        gate_ups.append(gate_up)
        downs.append(down)
    return torch.stack(gate_ups, dim=0), torch.stack(downs, dim=0)


def build_experts(cfg, n: int):
    """Build the (empty) experts module sized for ``n`` local experts, ready for weights.

    ``_is_expert_parallel`` is set so the ``grouped_mm`` forward treats slot ids >= ``n``
    (the mixup ``SKIP`` sentinel) as no-ops rather than indexing out of bounds.
    """
    small = copy.deepcopy(cfg)
    small._experts_implementation = "grouped_mm"
    if cfg.model_type == "granitemoe":
        small.num_local_experts = n
        experts = GraniteMoeExperts(small)
    else:
        small.num_experts = n
        experts = Qwen2MoeExperts(small)
    experts._is_expert_parallel = True
    return experts


def central_state(reader, cfg) -> dict[str, Tensor]:
    """The leader's non-expert weights, with any arch-specific key renames.

    Granite names its router ``router.layer.weight`` (stored key) but ``router.weight``
    (model key); Qwen stores ``mlp.gate.weight`` as-is. Routed experts are excluded
    (they live on expert nodes); Qwen's shared expert stays with the leader.
    """
    if cfg.model_type == "granitemoe":
        return {
            key.replace("router.layer.weight", "router.weight"): reader.get_tensor(key)
            for key in reader.keys()
            if "input_linear" not in key and "output_linear" not in key
        }
    return {
        key: reader.get_tensor(key)
        for key in reader.keys()
        if ".mlp.experts." not in key
    }
