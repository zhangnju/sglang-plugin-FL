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

"""AMD ROCm patches for sglang's Triton fused-MoE runner.

On ROCm, sglang's fused MoE calls sgl_kernel for moe_align_block_size and the
gated activations. sgl_kernel's ROCm build only targets the archs below, so on
other AMD GPUs (e.g. Radeon gfx1201) these calls are routed to FlagGems' Triton
kernels instead. The arch is checked on first call, when the device is known.
"""

import functools
import importlib
import json
import logging
import os
import threading
from pathlib import Path

import torch

logger = logging.getLogger(__name__)

_SGL_KERNEL_ROCM_ARCHS = ("gfx942", "gfx950")
_use_flaggems_cache = {}


def _use_flaggems(device: torch.device) -> bool:
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _use_flaggems_cache:
        arch = torch.cuda.get_device_properties(index).gcnArchName.split(":")[0]
        _use_flaggems_cache[index] = arch not in _SGL_KERNEL_ROCM_ARCHS
        if _use_flaggems_cache[index]:
            logger.info(
                "fused MoE on %s: using FlagGems kernels instead of sgl_kernel", arch
            )
    return _use_flaggems_cache[index]


# radeon_ops' single-block moe_align_block_size beats FlagGems' four Triton kernels
# (plus two zero fills) up to about 1000 tokens (micro-benchmark on R9700, E=257: 5 to
# 20 us against 50 to 56 us in a graph) and ties at 4096 tokens, which is the cut-off.
_RADEON_ALIGN_MAX_NUMEL = int(
    os.environ.get("SGLANG_FL_AMD_MOE_ALIGN_MAX_NUMEL", str(8 * 1024))
)
_RADEON_ALIGN_MAX_EXPERTS = 512


def _radeon_align(
    topk_ids, num_experts, block_size, sorted_token_ids, experts_ids, num_tokens_post_pad
) -> bool:
    """Run moe_align_block_size on radeon_ops; False when it does not apply."""
    from . import radeon

    if not radeon.feature_enabled("moe_align"):
        return False
    if (
        topk_ids.dtype is not torch.int32
        or not topk_ids.is_contiguous()
        or not 0 < topk_ids.numel() <= _RADEON_ALIGN_MAX_NUMEL
        or num_experts > _RADEON_ALIGN_MAX_EXPERTS
    ):
        return False
    radeon.run_moe_align_into(
        topk_ids, num_experts, block_size, sorted_token_ids, experts_ids,
        num_tokens_post_pad,
    )
    return True


def _wrap_moe_align_block_size(original):
    def moe_align_block_size(
        topk_ids,
        num_experts,
        block_size,
        sorted_token_ids,
        experts_ids,
        num_tokens_post_pad,
        cumsum_buffer=None,
        pad_sorted_token_ids=False,
    ):
        if not _use_flaggems(topk_ids.device):
            return original(
                topk_ids,
                num_experts,
                block_size,
                sorted_token_ids,
                experts_ids,
                num_tokens_post_pad,
                cumsum_buffer,
                pad_sorted_token_ids,
            )
        if _radeon_align(
            topk_ids, num_experts, block_size, sorted_token_ids, experts_ids,
            num_tokens_post_pad,
        ):
            return
        from flag_gems.fused.moe_align_block_size import moe_align_block_size_triton

        # FlagGems always fills unused sorted_token_ids slots with topk_ids.numel().
        moe_align_block_size_triton(
            topk_ids,
            num_experts,
            block_size,
            sorted_token_ids,
            experts_ids,
            num_tokens_post_pad,
        )

    return moe_align_block_size


# SiLU-and-mul of the routed experts: radeon_ops' kernel returns a new tensor, so it
# costs a copy into `out`; that is 14 us of host time against 45 for FlagGems'
# silu_and_mul_out, on the same GPU time, but one more graph node in a decode step, so
# only for batches of this many rows or more (prefill).
_RADEON_SILU_MIN_ROWS = 1024


def _wrap_silu_and_mul(original):
    def silu_and_mul(input, out, **kwargs):
        if kwargs or not _use_flaggems(input.device):
            return original(input, out, **kwargs)
        if (
            input.shape[0] >= _RADEON_SILU_MIN_ROWS
            and input.dtype in (torch.bfloat16, torch.float16)
            and input.is_contiguous()
            and input.shape[-1] % 2 == 0
        ):
            from . import radeon

            if radeon.feature_enabled("silu"):
                import radeon_ops.flaggems as fg

                out.copy_(fg.silu_and_mul(input))
                return out
        from flag_gems.fused.silu_and_mul import silu_and_mul_out

        d = input.shape[-1] // 2
        return silu_and_mul_out(input[..., :d], input[..., d:], out)

    return silu_and_mul


def _wrap_gelu_and_mul(original):
    def gelu_and_mul(input, out, **kwargs):
        if kwargs or not _use_flaggems(input.device):
            return original(input, out, **kwargs)
        from flag_gems.fused.gelu_and_mul import gelu_and_mul as gems_gelu_and_mul

        d = input.shape[-1] // 2
        out.copy_(gems_gelu_and_mul(input[..., :d], input[..., d:], "none"))
        return out

    return gelu_and_mul


# Tuned Triton fused-MoE configs shipped with the plugin. sglang has none for Radeon
# GPUs and falls back on a generic default; this one was tuned on R9700 (gfx1201) for
# Qwen3.6-35B-A3B at TP=4 (E=256, N=128), 10 to 35% faster per MoE layer for 16 to 8192
# tokens. A directory set through SGLANG_MOE_CONFIG_DIR takes precedence.
_MOE_CONFIG_ARCHS = ("gfx1201",)
_MOE_CONFIG_DIR = Path(__file__).resolve().parent / "moe_configs" / "configs"


def _packaged_moe_config(module, args):
    if os.environ.get("SGLANG_MOE_CONFIG_DIR"):
        return None
    arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName
    if arch.split(":")[0] not in _MOE_CONFIG_ARCHS:
        return None
    E, N, dtype, block_n, block_k, per_channel_quant, down_moe = args
    name = module.get_config_file_name(
        E, N, dtype, [block_n, block_k], per_channel_quant, down_moe=down_moe
    )
    version = module.triton.__version__.replace(".", "_")
    path = _MOE_CONFIG_DIR / f"triton_{version}" / name
    if not path.is_file():
        return None
    logger.info("Using the packaged MoE kernel config %s", path)
    with open(path) as f:
        return {int(key): val for key, val in json.load(f).items()}


def _wrap_get_moe_configs(original):
    module = importlib.import_module(original.__module__)

    @functools.lru_cache
    def get_moe_configs(
        E, N, dtype, block_n=0, block_k=0, per_channel_quant=False, down_moe=False
    ):
        args = (E, N, dtype, block_n, block_k, per_channel_quant, down_moe)
        found = _packaged_moe_config(module, args)
        return found if found is not None else original(*args)

    return get_moe_configs


_PATCHES = (
    ("moe_align_block_size", "sgl_moe_align_block_size", _wrap_moe_align_block_size),
    ("fused_moe", "silu_and_mul", _wrap_silu_and_mul),
    ("fused_moe", "gelu_and_mul", _wrap_gelu_and_mul),
    ("fused_moe_triton_config", "get_moe_configs", _wrap_get_moe_configs),
)


# Piecewise CUDA graphs keep each graph's outputs as weak references so the graph pool
# can reuse their memory. sglang takes weak_ref_tensor from sgl_kernel, which is an
# import-only stub on GPUs it does not support (e.g. gfx1201). A tensor over the same
# memory that does not own it is what that kernel returns; PyTorch can build one.
def _weak_ref_tensor(tensor):
    if not isinstance(tensor, torch.Tensor):  # symbolic shapes travel between pieces too
        return tensor
    storage = tensor.untyped_storage()
    nbytes = storage.nbytes() - (tensor.data_ptr() - storage.data_ptr())
    owned_by_nobody = torch._C._construct_storage_from_data_pointer(
        tensor.data_ptr(), tensor.device, nbytes
    )
    return torch.empty(0, dtype=tensor.dtype, device=tensor.device).set_(
        owned_by_nobody, 0, tensor.shape, tensor.stride()
    )


def _wrap_weak_ref_tensor(original):
    native = [True]

    def weak_ref_tensor(tensor):
        if native[0]:
            try:
                return original(tensor)
            except RuntimeError as e:  # the import-only stub raises "... is unavailable"
                if "unavailable" not in str(e):
                    raise
                native[0] = False
        return _weak_ref_tensor(tensor)

    return weak_ref_tensor


def _patch_weak_ref_tensor() -> None:
    try:
        module = importlib.import_module("sglang.srt.compilation.weak_ref_tensor")
        original = module.weak_ref_tensor
    except (ImportError, AttributeError) as e:
        logger.warning("AMD weak_ref_tensor patch: not patched (%s)", e)
        return
    if getattr(original, "_flagos_amd_patched", False) is True:
        return
    wrapped = _wrap_weak_ref_tensor(original)
    wrapped._flagos_amd_patched = True
    module.weak_ref_tensor = wrapped


# Each call of a torch.compiled function first runs its guards. The language model has
# one tensor guard per parameter (about a thousand for Qwen3.6-35B-A3B), which cost 9.7 ms
# of host time at the start of every prefill, on a path that is otherwise 90 ms. The
# weights do not change after they are loaded, so guards on module attributes and
# parameters are dropped; the guards on the inputs (shapes, dtypes) stay.
class _TorchWithGuardFilter:
    """`torch` as seen by sglang.srt.compilation.compile: only torch.compile differs."""

    def __init__(self, real):
        self._real = real

    def __getattr__(self, name):
        return getattr(self._real, name)

    def compile(self, *args, **kwargs):
        options = dict(kwargs.pop("options", None) or {})
        options.setdefault(
            "guard_filter_fn", self._real.compiler.skip_guard_on_all_nn_modules_unsafe
        )
        return self._real.compile(*args, options=options, **kwargs)


def _patch_piecewise_guards() -> None:
    if os.environ.get("SGLANG_FL_AMD_PIECEWISE_CUDA_GRAPH", "").strip().lower() not in (
        "1", "true", "yes", "on",
    ):
        return
    try:
        module = importlib.import_module("sglang.srt.compilation.compile")
        if not hasattr(torch.compiler, "skip_guard_on_all_nn_modules_unsafe"):
            return
    except ImportError as e:
        logger.warning("AMD piecewise guard filter: not installed (%s)", e)
        return
    if not isinstance(module.torch, _TorchWithGuardFilter):
        module.torch = _TorchWithGuardFilter(module.torch)


# Linear layers with a few rows (decode): radeon_ops' thin GEMM kernels. For one or
# two rows they were faster than hipBLASLt for every shape of Qwen3.6-35B-A3B at
# TP=4 (10 shapes, K 128 to 2048, N 1 to 62080; up to 6x for the small N ones);
# for 3 to 8 rows only for N up to 2560 (ties or small gains above that).
_THIN_MAX_ROWS = 8
_THIN_FEW_ROWS = 2
_THIN_MAX_N_MANY_ROWS = 2560


def _use_thin_gemm(x, weight, bias) -> bool:
    if bias is not None or x.dim() != 2 or weight.dim() != 2:
        return False
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return False
    rows, k = x.shape
    n = weight.shape[0]
    if not 1 <= rows <= _THIN_MAX_ROWS or k % 8 != 0 or weight.shape[1] != k:
        return False
    if rows > _THIN_FEW_ROWS and n > _THIN_MAX_N_MANY_ROWS:
        return False
    return x.is_contiguous() and weight.is_contiguous()


def _wrap_linear_apply(original):
    def apply(self, layer, x, bias=None):
        weight = layer.weight
        if not torch.compiler.is_compiling() and _use_thin_gemm(x, weight, bias):
            from . import radeon

            if radeon.feature_enabled("small_gemm"):
                import radeon_ops.flaggems as fg

                thin = fg.tiny_k_gemm if x.shape[1] <= 256 else fg.tiny_n_gemm
                return thin(x, weight, x.dtype)
        return original(self, layer, x, bias)

    return apply


def _patch_linear() -> None:
    try:
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    except ImportError as e:
        logger.warning("AMD thin-GEMM patch: UnquantizedLinearMethod not found (%s)", e)
        return
    original = UnquantizedLinearMethod.apply
    if getattr(original, "_flagos_amd_patched", False) is True:
        return
    wrapped = _wrap_linear_apply(original)
    wrapped._flagos_amd_patched = True
    UnquantizedLinearMethod.apply = wrapped


# Qwen2/Qwen3.5 sparse MoE block. Its shared-expert gate is a plain torch.nn.Linear
# (so it never reaches the thin-GEMM patch above), followed by sigmoid, a multiply
# and, in forward(), an add: four kernels and about 34 us per layer in a decode
# step. radeon_ops fuses all of it, and the router logits can be produced as fp32
# for the fused top-k router without a cast kernel.
_GATE_MAX_ROWS = 16


def _fusable_moe_block(block, hidden_states) -> bool:
    gate = getattr(block, "shared_expert_gate", None)
    return (
        getattr(block, "shared_expert", None) is not None
        and gate is not None
        and not getattr(block, "enable_shared_expert_fusion", False)
        and hidden_states.dim() == 2
        and hidden_states.dtype == torch.bfloat16
        and gate.weight.dtype == torch.bfloat16
        and gate.weight.shape[0] == 1
        and getattr(gate, "bias", None) is None
    )


def _experts_run_out_of_place(block) -> bool:
    """Make the routed experts write a new tensor instead of overwriting their input.

    SGLang's Triton MoE runner defaults to inplace=True, i.e. the routed output lands in
    the hidden_states buffer. The fused gate below reads hidden_states after the routed
    experts have run, so it needs the input intact. Returns False if the runner config
    cannot be reached (the caller then keeps the original forward)."""
    quant_method = getattr(getattr(block, "experts", None), "quant_method", None)
    config = getattr(getattr(quant_method, "runner", None), "config", None)
    if config is None or not hasattr(config, "inplace"):
        return False
    config.inplace = False
    return True


def _wrap_moe_block_forward(original, module):
    def forward(
        self,
        hidden_states,
        forward_batch=None,
        use_reduce_scatter=False,
        should_allreduce_fusion=False,
    ):
        from . import radeon

        if (
            torch.compiler.is_compiling()
            or not radeon.feature_enabled("moe_gate")
            or module.get_moe_a2a_backend().is_deepep()
            or not _fusable_moe_block(self, hidden_states)
            or not _experts_run_out_of_place(self)
        ):
            return original(
                self, hidden_states, forward_batch, use_reduce_scatter, should_allreduce_fusion
            )

        import radeon_ops.flaggems as fg

        num_tokens, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)
        # Same structure as the original forward (including its dual-stream path),
        # but the shared expert is left ungated and the gate is applied by the
        # fused kernel together with the final add.
        if self.alt_stream is not None and num_tokens > 0 and module.get_is_capture_mode():
            current_stream = torch.cuda.current_stream()
            self.alt_stream.wait_stream(current_stream)
            shared_output = self.shared_expert(hidden_states.clone())
            with torch.cuda.stream(self.alt_stream):
                final_hidden_states = self._forward_router_experts(hidden_states)
            current_stream.wait_stream(self.alt_stream)
        else:
            shared_output = self.shared_expert(hidden_states)
            final_hidden_states = self._forward_router_experts(hidden_states)
        # The gate weight must be a 1-D vector (a [1, d] weight makes the HIP kernel
        # read out of bounds); reshape is a view.
        final_hidden_states = fg.fused_gate_sigmoid_mul_add(
            hidden_states,
            self.shared_expert_gate.weight.reshape(-1),
            shared_output,
            final_hidden_states,
        )
        if self.tp_size > 1 and not module.should_skip_post_experts_all_reduce(
            is_tp_path=True,
            use_reduce_scatter=use_reduce_scatter,
            should_allreduce_fusion=should_allreduce_fusion,
        ):
            final_hidden_states = module.tensor_model_parallel_all_reduce(final_hidden_states)
        return final_hidden_states.view(num_tokens, hidden_dim)

    return forward


def _wrap_moe_block_router(original, module):
    def _forward_router_experts(self, hidden_states):
        from . import radeon

        gate = getattr(self, "gate", None)
        if (
            torch.compiler.is_compiling()
            or not radeon.feature_enabled("moe_gate")
            or getattr(self, "enable_shared_expert_fusion", False)
            or gate is None
            or hidden_states.dim() != 2
            or not 1 <= hidden_states.shape[0] <= _GATE_MAX_ROWS
            or hidden_states.dtype != torch.bfloat16
            or gate.weight.dtype != torch.bfloat16
            or getattr(gate, "bias", None) is not None
            or hidden_states.shape[1] % 8 != 0
            or not hidden_states.is_contiguous()
            or not gate.weight.is_contiguous()
        ):
            return original(self, hidden_states)

        import radeon_ops.flaggems as fg

        # fp32 logits straight from the GEMM: the fused router would otherwise cast
        router_logits = fg.tiny_n_gemm(hidden_states, gate.weight, torch.float32)
        topk_output = self.topk(hidden_states, router_logits)
        return self.experts(hidden_states, topk_output)

    return _forward_router_experts


def _patch_moe_block() -> None:
    try:
        module = importlib.import_module("sglang.srt.models.qwen2_moe")
        block = module.Qwen2MoeSparseMoeBlock
    except (ImportError, AttributeError) as e:
        logger.warning("AMD MoE block patch: Qwen2MoeSparseMoeBlock not found (%s)", e)
        return
    for attr, wrap in (
        ("forward", _wrap_moe_block_forward),
        ("_forward_router_experts", _wrap_moe_block_router),
    ):
        original = getattr(block, attr)
        if getattr(original, "_flagos_amd_patched", False) is True:
            continue
        wrapped = wrap(original, module)
        wrapped._flagos_amd_patched = True
        setattr(block, attr, wrapped)


# Qwen3.5/3.6 Gated DeltaNet, decode. in_proj_qkvz is laid out contiguously as
# q | k | v | z (and in_proj_ba as b | a), so SGLang's split kernel only copies
# slices apart (about 6 us per layer with the launch gap, 30 layers per step).
# The conv-update and packed-decode kernels take strides, so for decode batches
# the slices are passed as views instead.
_gdn_decode = threading.local()


def _split_views(original):
    def split(mixed_qkvz, mixed_ba, num_heads_qk, num_heads_v, head_qk, head_v):
        from . import radeon

        rows = mixed_qkvz.shape[0]
        qkv_dim = 2 * num_heads_qk * head_qk + num_heads_v * head_v
        if (
            torch.compiler.is_compiling()
            or not getattr(_gdn_decode, "active", False)
            or not radeon.switch_enabled("gdn_views")
            or not mixed_qkvz.is_contiguous()
            or not mixed_ba.is_contiguous()
            or mixed_qkvz.shape[1] != qkv_dim + num_heads_v * head_v
            or mixed_ba.shape[1] != 2 * num_heads_v
        ):
            return original(mixed_qkvz, mixed_ba, num_heads_qk, num_heads_v, head_qk, head_v)
        return (
            mixed_qkvz[:, :qkv_dim],
            mixed_qkvz[:, qkv_dim:].view(rows, num_heads_v, head_v),
            mixed_ba[:, :num_heads_v],
            mixed_ba[:, num_heads_v:],
        )

    return split


def _wrap_gdn_forward(original):
    def forward(self, hidden_states, forward_batch):
        if torch.compiler.is_compiling():
            return original(self, hidden_states, forward_batch)
        _gdn_decode.active = forward_batch.forward_mode.is_decode()
        try:
            return original(self, hidden_states, forward_batch)
        finally:
            _gdn_decode.active = False

    return forward


def _patch_gdn_views() -> None:
    try:
        module = importlib.import_module("sglang.srt.models.qwen3_5")
        gdn = module.Qwen3_5GatedDeltaNet
        split = module.fused_qkvzba_split_reshape_cat_contiguous
    except (ImportError, AttributeError) as e:
        logger.warning("AMD GDN view patch: qwen3_5 not patched (%s)", e)
        return
    if getattr(split, "_flagos_amd_patched", False) is not True:
        wrapped = _split_views(split)
        wrapped._flagos_amd_patched = True
        module.fused_qkvzba_split_reshape_cat_contiguous = wrapped
    if getattr(gdn.forward, "_flagos_amd_patched", False) is not True:
        wrapped = _wrap_gdn_forward(gdn.forward)
        wrapped._flagos_amd_patched = True
        gdn.forward = wrapped


def patch() -> None:
    if torch.version.hip is None:
        return
    _patch_linear()
    _patch_moe_block()
    _patch_gdn_views()
    _patch_weak_ref_tensor()
    _patch_piecewise_guards()
    # import_module, not "import a.b.c as m": the triton_utils package re-exports
    # functions with the same names as these submodules.
    pkg = "sglang.srt.layers.moe.moe_runner.triton_utils"
    for module_name, attr, wrap in _PATCHES:
        try:
            module = importlib.import_module(f"{pkg}.{module_name}")
            original = getattr(module, attr)
        except (ImportError, AttributeError) as e:
            logger.warning(
                "AMD fused MoE patch: %s.%s not patched (%s)", module_name, attr, e
            )
            continue
        if getattr(original, "_flagos_amd_patched", False) is True:
            continue
        wrapped = wrap(original)
        wrapped._flagos_amd_patched = True
        setattr(module, attr, wrapped)
    logger.info("AMD fused MoE patch applied")


patch()
