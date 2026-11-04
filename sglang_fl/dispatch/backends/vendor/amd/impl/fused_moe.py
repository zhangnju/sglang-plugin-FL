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

# MoE experts on radeon_ops' fused decode GEMV.
#
# For a decode step (a handful of tokens) SGLang's Triton path runs
# moe_align_block_size, two fused_moe kernels and a top-k reduce per layer, which
# is far from the memory-bound floor on Radeon. radeon_ops has one kernel pair
# (gate_up + SiLU, then down + weighted sum over the selected experts) that
# gathers the experts directly from topk_ids and needs no alignment pass.
# Anything outside that case (larger batches, quantised or biased weights,
# expert parallelism, a non-SiLU activation, ...) uses SGLang's Triton runner.

from __future__ import annotations

import os

import torch

# Largest batch for the GEMV kernels; above it the grouped-GEMM Triton path wins.
# The GEMV reads one expert per (token, slot), so its time grows linearly with the
# token count while the Triton path reads each selected expert once.
# SGLANG_FL_AMD_MOE_DECODE_MAX_TOKENS overrides it (for tuning). 12 is from
# Qwen3.6-35B-A3B at TP=4 (E=256, top-8, 128 intermediate per rank): in a layer
# micro-benchmark the GEMV beats Triton up to 16 tokens, end to end it is 3.5%
# faster at 12 concurrent requests and 3.5% slower at 16.
MAX_DECODE_TOKENS = int(os.environ.get("SGLANG_FL_AMD_MOE_DECODE_MAX_TOKENS", "12"))


def _fast_path(obj, layer, dispatch_output) -> bool:
    from sglang.srt.layers.moe.topk import TopKOutputChecker

    cfg = obj.runner.config
    hidden = dispatch_output.hidden_states
    topk = dispatch_output.topk_output
    if not TopKOutputChecker.format_is_standard(topk):
        return False
    return (
        hidden.dim() == 2
        and hidden.dtype == torch.bfloat16
        and 0 < hidden.shape[0] <= MAX_DECODE_TOKENS
        and layer.w13_weight.dtype == torch.bfloat16
        and layer.w2_weight.dtype == torch.bfloat16
        and getattr(layer, "w13_weight_bias", None) is None
        and getattr(layer, "w2_weight_bias", None) is None
        and cfg.activation == "silu"
        and not cfg.apply_router_weight_on_input
        and getattr(cfg, "gemm1_alpha", None) is None
        and cfg.routed_scaling_factor in (None, 1.0)
        and getattr(layer, "moe_ep_size", 1) == 1
        and topk.topk_ids.dtype == torch.int32
        and topk.topk_weights.dtype == torch.float32
    )


def fused_moe_radeon(obj, layer, dispatch_output):
    if not _fast_path(obj, layer, dispatch_output):
        from sglang_fl.dispatch.backends.vendor.cuda.impl.fused_moe import (
            fused_moe_cuda,
        )

        return fused_moe_cuda(obj, layer, dispatch_output)

    from radeon_ops.backends.hip.native.moe import run_moe_decode_gemv
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput

    topk = dispatch_output.topk_output
    out = run_moe_decode_gemv(
        dispatch_output.hidden_states,
        layer.w13_weight,
        layer.w2_weight,
        topk.topk_ids,
        topk.topk_weights,
    )
    return StandardCombineInput(hidden_states=out)
