# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Opaque custom ops for torch.compile (SGLang's piecewise CUDA graphs).

The bridges in `dispatch/bridge` end in `call_op`, whose policy lookup, backend
registry and radeon_ops / FlagGems wrappers are plain Python that Dynamo cannot trace.
Under torch.compile the bridges call the ops below instead. Each one runs the normal
`call_op` path inside the op, so the backend selection is the same, and has a fake
implementation that only says what shape and dtype come out. The module objects the
dispatch implementations expect are rebuilt from the tensors and scalars the op is
given (`_norm_shim`).

Outside torch.compile nothing here is used.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Optional, Tuple

import torch
from torch import Tensor

from sglang_fl.dispatch import call_op

_NORM_SHIMS: dict = {}


def _norm_shim(weight: Tensor, eps: float):
    """A stand-in for a GemmaRMSNorm module, kept per weight so per-module caches (the
    fp32 `1 + w` of the radeon implementation) survive between calls. A new `gemma_weight`
    marker is made when the weight has been written to."""
    key = (weight.data_ptr(), float(eps))
    entry = _NORM_SHIMS.get(key)
    if entry is None or entry[0] != weight._version:
        shim = SimpleNamespace(
            weight=weight, variance_epsilon=float(eps), gemma_weight=object()
        )
        entry = (weight._version, shim)
        _NORM_SHIMS[key] = entry
    return entry[1]


@torch.library.custom_op("sglang_fl::gemma_rms_norm", mutates_args=())
def gemma_rms_norm(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    out = call_op("gemma_rms_norm", _norm_shim(weight, eps), x, None)
    return out.contiguous()


@gemma_rms_norm.register_fake
def _(x, weight, eps):
    return torch.empty(x.shape, dtype=x.dtype, device=x.device)


@torch.library.custom_op("sglang_fl::gemma_add_rms_norm", mutates_args=())
def gemma_add_rms_norm(
    x: Tensor, residual: Tensor, weight: Tensor, eps: float
) -> Tuple[Tensor, Tensor]:
    out, new_residual = call_op("gemma_rms_norm", _norm_shim(weight, eps), x, residual)
    if new_residual is residual:  # an op must not return one of its inputs
        new_residual = new_residual.clone()
    return out.contiguous(), new_residual.contiguous()


@gemma_add_rms_norm.register_fake
def _(x, residual, weight, eps):
    return (
        torch.empty(x.shape, dtype=x.dtype, device=x.device),
        torch.empty(residual.shape, dtype=residual.dtype, device=residual.device),
    )


@torch.library.custom_op("sglang_fl::silu_and_mul", mutates_args=())
def silu_and_mul(x: Tensor) -> Tensor:
    return call_op("silu_and_mul", None, x).contiguous()


@silu_and_mul.register_fake
def _(x):
    return torch.empty(
        x.shape[:-1] + (x.shape[-1] // 2,), dtype=x.dtype, device=x.device
    )


@torch.library.custom_op("sglang_fl::topk_softmax", mutates_args=())
def topk_softmax(
    hidden_states: Tensor, router_logits: Tensor, top_k: int, renormalize: bool
) -> Tuple[Tensor, Tensor]:
    from sglang.srt.layers.moe.topk import TopKConfig

    shim = SimpleNamespace(
        topk_config=TopKConfig(top_k=top_k, renormalize=renormalize)
    )
    out = call_op("topk", shim, hidden_states, router_logits)
    return out.topk_weights.contiguous(), out.topk_ids.contiguous()


@topk_softmax.register_fake
def _(hidden_states, router_logits, top_k, renormalize):
    rows = router_logits.shape[0]
    return (
        torch.empty((rows, top_k), dtype=torch.float32, device=router_logits.device),
        torch.empty((rows, top_k), dtype=torch.int32, device=router_logits.device),
    )


# ---- what the bridges call while torch.compile is tracing --------------------------


def compiled_gemma_rms_norm(module, x: Tensor, residual: Optional[Tensor]):
    weight, eps = module.weight, module.variance_epsilon
    if residual is None:
        return torch.ops.sglang_fl.gemma_rms_norm(x, weight, eps)
    return torch.ops.sglang_fl.gemma_add_rms_norm(x, residual, weight, eps)


def compiled_silu_and_mul(x: Tensor) -> Tensor:
    return torch.ops.sglang_fl.silu_and_mul(x)


def compiled_topk(module, hidden_states: Tensor, router_logits: Tensor):
    from sglang.srt.layers.moe.topk import StandardTopKOutput

    cfg = module.topk_config
    weights, ids = torch.ops.sglang_fl.topk_softmax(
        hidden_states, router_logits, cfg.top_k, cfg.renormalize
    )
    return StandardTopKOutput(weights, ids, router_logits)
