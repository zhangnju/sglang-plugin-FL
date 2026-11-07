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

# GemmaRMSNorm on radeon_ops' fused RMSNorm kernels.
#
# Without this, the reference implementation runs ~6 tiny PyTorch kernels per
# norm (cast, pow, mean, rsqrt, mul, cast): about 1500 of the 2176 kernels of one
# Qwen3.6-27B decode step. GemmaRMSNorm is norm(x) * (1 + weight), so it is a
# standard RMSNorm with the weight 1 + w; that fp32 weight is computed once per
# module (and again if the weight is reloaded).

from __future__ import annotations

import os
from typing import Optional, Union

import torch


# From this many rows on (prefill) the residual add is done by torch and only the norm
# by radeon_ops' HIP kernel: radeon_ops.add_rms_norm is a Triton kernel behind its
# dispatcher, 43 us of host time against 14 for the two launches, and 33 us of GPU
# time against 67 at 1024 x 2048 (44 against 51 at 4096 rows). Decode keeps the single
# fused kernel, an extra launch costs a CUDA-graph step more than it saves there.
_ADD_NORM_SPLIT_ROWS = int(os.environ.get("SGLANG_FL_AMD_ADD_NORM_SPLIT_ROWS", "128"))


def _fused_weight(obj) -> torch.Tensor:
    # SGLang's weight loader assigns a new `gemma_weight` tensor (weight + 1, in the
    # weight's own dtype) on every load, so its identity says when to recompute
    # the exact fp32 1 + w. (`param.data.copy_` does not bump the parameter's
    # version counter, so that cannot be used.)
    marker = getattr(obj, "gemma_weight", None)
    cached = getattr(obj, "_radeon_fused_weight", None)
    if cached is None or cached[0] is not marker:
        cached = (marker, 1.0 + obj.weight.data.float())
        obj._radeon_fused_weight = cached
    return cached[1]


def gemma_rms_norm_radeon(
    obj,
    x: torch.Tensor,
    residual: Optional[torch.Tensor] = None,
) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    import radeon_ops
    import radeon_ops.flaggems as fg

    eps = float(obj.variance_epsilon)
    weight = _fused_weight(obj)
    shape = x.shape
    x2 = x.reshape(-1, shape[-1])
    if not x2.is_contiguous():
        x2 = x2.contiguous()

    if residual is None:
        return fg.fused_rmsnorm(x2, weight, eps).reshape(shape)

    r2 = residual.reshape(-1, shape[-1])
    if not r2.is_contiguous():
        r2 = r2.contiguous()
    if x2.shape[0] >= _ADD_NORM_SPLIT_ROWS:
        h = x2 + r2
        return fg.fused_rmsnorm(h, weight, eps).reshape(shape), h.reshape(shape)
    out, h = radeon_ops.add_rms_norm(x2, r2, weight, eps)
    return out.reshape(shape), h.reshape(shape)
