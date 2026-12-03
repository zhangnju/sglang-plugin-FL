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

# Triton fused MXFP4 MoE for GPT-OSS prefill and mid-size decode batches on Radeon.
#
# A grouped GEMM over the packed weights [E, K/2, N] (e2m1 pairs, one e8m0 scale per 32 values along K) in radeon_ops' GPT-OSS layout
# (N innermost), with the expert bias, the clamp-SwiGLU (gate_up) or the routed weight (down) in the epilogue. The e2m1 weights are
# decoded and scaled by ``tl.dot_scaled``, i.e. by the compiler in the WMMA operand layout. The grouping follows the fused-MoE
# kernels of FreeToken / SGLang (``sorted_token_ids`` / ``expert_ids`` from a block-aligned sort).
#
# Why not decode by hand: a hand-written decode (exp2 arithmetic, then bit tricks, then a ``v_perm_b32`` byte-LUT through inline asm)
# cut the instruction count of the main loop by up to 30% and still came out slower, because the decoded tile then goes through LDS
# to reach the WMMA operand layout (about 14 ``ds_read`` per WMMA against 0.8 for ``matmul_ogs``); ``tl.dot_scaled`` keeps it in
# registers. On the R9700 (E=32, top-4, H=I=2880) this kernel needs 0.70 / 0.77 / 0.79 ms per layer at 16 / 32 / 64 tokens (the
# previous kernel 0.94 / 0.96 / 0.97) and 3.3 ms at 1024 tokens (5.1), 8 to 27% faster than vLLM's ``triton_kernels.matmul_ogs`` on the
# same routing. Below 8 tokens radeon_ops' per-token GEMV (which reads each routed expert once) is faster.

from __future__ import annotations

import torch
import triton
import triton.language as tl

# (BLOCK_M, BLOCK_N, BLOCK_K, num_warps) per number of tokens, from sweeps on gfx1201 (uniform and skewed routing)
_CONFIGS = (
    (96, (16, 128, 64, 4)),
    (192, (32, 128, 128, 4)),
    (1 << 30, (64, 128, 64, 4)),
)


def pick_config(num_tokens: int):
    for limit, cfg in _CONFIGS:
        if num_tokens <= limit:
            return cfg
    return _CONFIGS[-1][1]


@triton.jit
def _mxfp4_moe_kernel(
    a_ptr, w_ptr, s_ptr, bias_ptr, c_ptr, topk_weights_ptr, sorted_ids_ptr, expert_ids_ptr, ntpp_ptr,
    N: tl.constexpr, K: tl.constexpr, EM, num_valid,
    stride_am, stride_we, stride_wk, stride_se, stride_sk, stride_bias_e, stride_cm,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr, top_k: tl.constexpr, SWIGLU: tl.constexpr, ALPHA: tl.constexpr, LIMIT: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    if pid_m * BLOCK_M >= tl.load(ntpp_ptr):
        return

    offs_route = tl.load(sorted_ids_ptr + pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    route_mask = offs_route < num_valid
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N
    expert_id = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    offs_k = tl.arange(0, BLOCK_K)
    offs_kb = tl.arange(0, BLOCK_K // 2)
    offs_ks = tl.arange(0, BLOCK_K // 32)
    a_ptrs = a_ptr + (offs_route // top_k)[:, None] * stride_am + offs_k[None, :]
    w_ptrs = w_ptr + expert_id * stride_we + offs_kb[:, None] * stride_wk + offs_n[None, :]
    s_ptrs = s_ptr + expert_id * stride_se + offs_ks[:, None] * stride_sk + offs_n[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_start in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs, mask=route_mask[:, None] & ((k_start + offs_k) < K)[None, :], other=0.0)
        w = tl.load(w_ptrs, mask=((k_start // 2 + offs_kb) < K // 2)[:, None] & n_mask[None, :], other=0)
        sc = tl.load(s_ptrs, mask=((k_start // 32 + offs_ks) < K // 32)[:, None] & n_mask[None, :], other=127)
        acc = tl.dot_scaled(a, None, "bf16", w, tl.trans(sc), "e2m1", acc)
        a_ptrs += BLOCK_K
        w_ptrs += (BLOCK_K // 2) * stride_wk
        s_ptrs += (BLOCK_K // 32) * stride_sk

    bias = tl.load(bias_ptr + expert_id * stride_bias_e + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    acc += bias[None, :]
    if SWIGLU:
        # clamp-SwiGLU on the interleaved gate_up tile (gate = even column, up = odd column), written as [routes, N / 2]; the round trip
        # through bf16 reproduces an unfused path that stores the gate_up result in bf16
        acc = acc.to(tl.bfloat16).to(tl.float32)
        gate, up = tl.split(tl.reshape(acc, (BLOCK_M, BLOCK_N // 2, 2)))
        gate = tl.minimum(gate, LIMIT)
        up = tl.minimum(tl.maximum(up, -LIMIT), LIMIT)
        act = gate * (1.0 / (1.0 + tl.exp(-(gate * ALPHA)))) * (up + 1.0)
        offs_h = pid_n * (BLOCK_N // 2) + tl.arange(0, BLOCK_N // 2)
        tl.store(c_ptr + stride_cm * offs_route[:, None] + offs_h[None, :], act.to(tl.bfloat16),
                 mask=route_mask[:, None] & (offs_h[None, :] < N // 2))
    else:
        if MUL_ROUTED_WEIGHT:
            acc *= tl.load(topk_weights_ptr + offs_route, mask=route_mask, other=0.0)[:, None]
        tl.store(c_ptr + stride_cm * offs_route[:, None] + offs_n[None, :], acc.to(tl.bfloat16),
                 mask=route_mask[:, None] & (offs_n[None, :] < N))


def _align_torch(topk_ids: torch.Tensor, block_m: int, num_experts: int):
    """Block-aligned sort of the routes by expert in plain torch ops (no host sync, buffers of the worst-case size), for more than 8192
    routed tokens, where radeon_ops' single-block kernel does not apply and SGLang's needs ``sgl_kernel``, which is a stub here."""
    flat = topk_ids.flatten().long()
    n = flat.numel()
    order = torch.argsort(flat, stable=True)
    cnt = torch.bincount(flat, minlength=num_experts)
    padded = ((cnt + block_m - 1) // block_m) * block_m
    starts = torch.cumsum(padded, 0) - padded
    num_blocks = (n + num_experts * (block_m - 1) + block_m - 1) // block_m
    sorted_ids = torch.full((num_blocks * block_m,), n, dtype=torch.int32, device=flat.device)
    sorted_expert = flat[order]
    rank = torch.arange(n, device=flat.device) - (torch.cumsum(cnt, 0) - cnt)[sorted_expert]
    sorted_ids[starts[sorted_expert] + rank] = order.to(torch.int32)
    blocks_end = torch.cumsum(padded // block_m, 0)
    expert_ids = torch.searchsorted(blocks_end, torch.arange(num_blocks, device=flat.device), right=True).clamp_(max=num_experts - 1)
    return sorted_ids, expert_ids.to(torch.int32), padded.sum().to(torch.int32).reshape(1)


def _align(topk_ids: torch.Tensor, block_m: int, num_experts: int):
    """moe_align_block_size on radeon_ops' single-block kernel (<= 8192 routed tokens), else in torch ops."""
    if 0 < topk_ids.numel() <= 8192:
        from radeon_ops.backends.hip.native.moe import run_moe_align_block_size

        return run_moe_align_block_size(topk_ids, block_m, num_experts)
    return _align_torch(topk_ids, block_m, num_experts)


def run_mxfp4_moe_triton(x, w13, s13, b13, w2, s2, b2, ids, wts, alpha=1.702, limit=7.0):
    """``x`` ``[T, H]`` bf16; ``w13`` ``[E, H/2, 2I]`` u8, ``s13`` ``[E, H/32, 2I]`` u8 (e8m0), ``b13`` ``[E, 2I]`` bf16; ``w2``
    ``[E, I/2, H]``, ``s2`` ``[E, I/32, H]``, ``b2`` ``[E, H]``; ``ids`` ``[T, k]`` int32; ``wts`` ``[T, k]`` fp32.
    Returns the routed-weighted sum of the clamp-SwiGLU experts, ``[T, H]`` bf16 (gate = even column of the interleaved gate_up)."""
    T, H = x.shape
    E, _, two_i = w13.shape
    I = two_i // 2
    k = ids.shape[1]
    routes = T * k
    bm, bn, bk, nw = pick_config(T)
    sorted_ids, expert_ids, ntpp = _align(ids, bm, E)
    em = sorted_ids.numel()
    h = torch.empty(routes, I, dtype=torch.bfloat16, device=x.device)
    grid1 = (triton.cdiv(em, bm) * triton.cdiv(two_i, bn),)
    _mxfp4_moe_kernel[grid1](
        x, w13, s13, b13, h, wts, sorted_ids, expert_ids, ntpp, N=two_i, K=H, EM=em, num_valid=routes,
        stride_am=x.stride(0), stride_we=w13.stride(0), stride_wk=w13.stride(1), stride_se=s13.stride(0), stride_sk=s13.stride(1),
        stride_bias_e=b13.stride(0), stride_cm=h.stride(0), BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_M=8,
        MUL_ROUTED_WEIGHT=False, top_k=k, SWIGLU=True, ALPHA=alpha, LIMIT=limit, num_warps=nw, num_stages=2,
    )
    out2 = torch.empty(routes, H, dtype=torch.bfloat16, device=x.device)
    grid2 = (triton.cdiv(em, bm) * triton.cdiv(H, bn),)
    _mxfp4_moe_kernel[grid2](
        h, w2, s2, b2, out2, wts, sorted_ids, expert_ids, ntpp, N=H, K=I, EM=em, num_valid=routes,
        stride_am=h.stride(0), stride_we=w2.stride(0), stride_wk=w2.stride(1), stride_se=s2.stride(0), stride_sk=s2.stride(1),
        stride_bias_e=b2.stride(0), stride_cm=out2.stride(0), BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_M=8,
        MUL_ROUTED_WEIGHT=True, top_k=1, SWIGLU=False, ALPHA=alpha, LIMIT=limit, num_warps=nw, num_stages=2,
    )
    return out2.view(T, k, H).sum(dim=1, dtype=torch.float32).to(torch.bfloat16)
