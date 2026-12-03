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

# Optional hand-written HIP kernels from radeon_ops (amd_radeon_kernels) for the
# AMD backend. Everything here is import-guarded: without radeon_ops, or with the
# feature switched off, callers fall back to the existing implementations.
#
#   SGLANG_FL_AMD_RADEON_OPS   unset / 1 / all   every feature below
#                              0 / off / ""      none
#                              norm,moe_decode,topk,small_gemm,moe_gate,gdn_views,moe_align,silu,mla_decode,mxfp4_moe   a comma list
#
#   norm        GemmaRMSNorm (Qwen3.5/3.6) as one fused kernel instead of the
#               PyTorch pow/mean/rsqrt/mul chain; for many rows (prefill) the
#               residual add is a torch add and the norm radeon_ops' HIP kernel,
#               as its Triton add + norm costs three times the host time
#   moe_decode  fused MoE decode GEMV (gate_up + SiLU + down + weighted sum) for
#               small batches, replacing moe_align_block_size + two Triton
#               fused_moe kernels + the top-k reduce
#   topk        fused softmax + top-k + renormalize router
#   moe_gate    Qwen2/3.5-MoE block: shared-expert gate + sigmoid + multiply + add as
#               one kernel (its gate is a plain torch.nn.Linear that runs on hipBLASLt:
#               21 us for a 2048 x 1 GEMV, then three more tiny kernels), and the
#               router logits written as fp32 directly
#   gdn_views   Qwen3.5/3.6 Gated DeltaNet decode: skip the "split" kernel (for the
#               contiguous q|k|v|z layout it only copies slices) and pass views of
#               the projections to the conv / recurrent kernels, which take strides
#               (needs no radeon_ops library, only the switch)
#   moe_align   moe_align_block_size of the Triton fused MoE (13 to ~1000 tokens, above
#               the GEMV path) as one single-block kernel: FlagGems' version is four
#               Triton kernels plus two zero fills, about 50 us per MoE layer in a graph
#               against 5 to 8 us
#   silu        SiLU-and-mul of the MLP layers and of the Triton fused-MoE runner on
#               radeon_ops' HIP kernel; FlagGems' Triton launch costs 45 to 73 us of
#               host time against 11 on the same results bit for bit, which matters
#               in a prefill that is bound by how fast the host launches kernels
#   mla_decode  MLA decode attention (DeepSeek-V2/V3 style absorbed latent cache, 512 + 64 wide rows, page
#               size 1) of the Triton attention backend on radeon_ops' WMMA split-KV kernel, reading
#               SGLang's CSR kv_indptr / kv_indices directly (graph safe: lengths come from device memory)
#   mxfp4_moe   MXFP4 MoE experts (GPT-OSS) on radeon_ops' GPT-OSS kernels: registers an "mxfp4" quantization where SGLang
#               has none (gfx1201 / gfx1100), see mxfp4_moe.py
#   gptoss_router  GPT-OSS router linear + bias + top-k + renormalisation (8 launches in a decode step) as radeon_ops' fused
#               router (2 launches), for up to 64 rows
#   small_gemm  bf16 linear layers with 1 to 8 rows (decode) on radeon_ops' thin
#               GEMM kernels instead of hipBLASLt, which needs 6 to 17 us for
#               weights a GEMV reads in 2 to 5 us (router, shared expert, GDN
#               in_proj_ba, ...)

from __future__ import annotations

import functools
import os

FEATURES = (
    "norm",
    "moe_decode",
    "topk",
    "small_gemm",
    "moe_gate",
    "gdn_views",
    "moe_align",
    "silu",
    "mla_decode",
    "mxfp4_moe",
    "gptoss_router",
)


def _enabled_features() -> frozenset:
    raw = os.environ.get("SGLANG_FL_AMD_RADEON_OPS", "1").strip().lower()
    if raw in ("", "0", "off", "false", "no", "none"):
        return frozenset()
    if raw in ("1", "on", "true", "yes", "all"):
        return frozenset(FEATURES)
    return frozenset(f.strip() for f in raw.split(",") if f.strip()) & frozenset(FEATURES)


@functools.lru_cache(maxsize=1)
def _native_ok() -> bool:
    try:
        import radeon_ops  # noqa: F401
        from radeon_ops.backends.hip.native.gdn import gdn_available

        return bool(gdn_available())
    except Exception:
        return False


def switch_enabled(name: str) -> bool:
    """True when `name` is switched on, for features that do not need radeon_ops itself."""
    return name in _enabled_features()


def feature_enabled(name: str) -> bool:
    """True when radeon_ops with its native HIP library is installed and `name` is switched on."""
    return name in _enabled_features() and _native_ok()


def run_moe_align_into(
    topk_ids, num_experts, block_size, sorted_token_ids, expert_ids, num_tokens_post_pad
) -> None:
    """radeon_ops' moe_align_block_size, writing into the caller's buffers.

    Padding slots of `sorted_token_ids` hold `topk_ids.numel()`, as FlagGems leaves them.
    """
    from radeon_ops.backends.hip.native.moe import _MOE_ALIGN_BLOCK_SIZE, _ptr

    _MOE_ALIGN_BLOCK_SIZE(
        _ptr(topk_ids), int(topk_ids.numel()), int(num_experts), int(block_size),
        _ptr(sorted_token_ids), _ptr(expert_ids), _ptr(num_tokens_post_pad),
        int(sorted_token_ids.numel()), int(expert_ids.numel()), stream=topk_ids,
    )
