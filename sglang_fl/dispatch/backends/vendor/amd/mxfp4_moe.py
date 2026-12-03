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

# MXFP4 MoE (GPT-OSS) on Radeon: SGLang only registers its "mxfp4" quantization for CUDA and for AMD parts with
# native MXFP support (gfx950), and its MoE methods need flashinfer / triton_kernels / aiter. On gfx1201 / gfx1100 the
# checkpoint could not even be loaded. This module registers an "mxfp4" quantization config whose MoE method keeps the
# experts packed (e2m1 pairs + one e8m0 scale per 32 values, half the HBM traffic of fp8) and computes them with
# radeon_ops' GPT-OSS kernels (per-token split-K GEMV for decode, grouped bf16-WMMA for larger batches), clamp-SwiGLU and
# the per-expert biases included. Attention (with sinks and sliding windows), router and lm_head stay bf16 and run on
# the Triton attention backend; the quantized layers are only the MoE experts, as in the checkpoint.
#
# Enabled by the `mxfp4_moe` feature of SGLANG_FL_AMD_RADEON_OPS (see radeon.py); needs radeon_ops with its native
# library. Tensor parallelism above 1 (sharded experts) and expert parallelism are not supported by this method.

from __future__ import annotations

import functools
import logging
import os
from typing import Optional

import torch

logger = logging.getLogger(__name__)

_BLOCK = 32
_DEFAULT_ALPHA = 1.702
_DEFAULT_LIMIT = 7.0
# at and above this many tokens the Triton kernel beats radeon_ops' per-token GEMV (measured on gfx1201: 0.55 against 0.62 ms per layer at 8 tokens, 0.31 against 0.36 at 4); SGLANG_FL_AMD_MXFP4_TRITON_MIN_TOKENS
_TRITON_MIN_TOKENS = int(os.environ.get("SGLANG_FL_AMD_MXFP4_TRITON_MIN_TOKENS", "8"))


def to_radeon_layout(blocks: torch.Tensor) -> torch.Tensor:
    """Checkpoint layout ``[E, N, K / k_group]`` (packed bytes / scales along K) -> radeon_ops' N-innermost
    ``[E, K / k_group, N]``."""
    return blocks.transpose(1, 2).contiguous()


@functools.lru_cache(maxsize=1)
def _classes():
    """Build the quantization config and MoE method lazily: they subclass SGLang classes, which must not be imported
    while the plugin itself is loading."""
    from sglang.srt.layers.linear import LinearBase
    from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
    from sglang.srt.layers.quantization.base_config import FusedMoEMethodBase
    from sglang.srt.layers.quantization.mxfp4 import Mxfp4Config
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    from sglang.srt.layers.quantization.utils import is_layer_skipped
    from sglang.srt.utils import set_weight_attrs

    class RadeonMxfp4MoEMethod(FusedMoEMethodBase):
        def __init__(self, prefix: str):
            super().__init__()
            self.prefix = prefix
            self.with_bias = True

        def create_weights(
            self,
            layer: torch.nn.Module,
            num_experts: int,
            hidden_size: int,
            intermediate_size_per_partition: int,
            params_dtype: torch.dtype,
            with_bias: bool = False,
            **extra_weight_attrs,
        ):
            if hidden_size % _BLOCK or intermediate_size_per_partition % _BLOCK:
                raise ValueError(
                    f"MXFP4 needs hidden ({hidden_size}) and intermediate ({intermediate_size_per_partition}) "
                    f"sizes divisible by {_BLOCK}"
                )
            E, H, I = layer.num_local_experts, hidden_size, intermediate_size_per_partition
            self.hidden_size, self.intermediate_size = H, I
            # shapes of the checkpoint tensors the model's loader copies in (blocks flattened to bytes along K)
            specs = {
                "w13_weight": ((E, 2 * I, H // 2), torch.uint8),
                "w13_weight_scale": ((E, 2 * I, H // _BLOCK), torch.uint8),
                "w13_weight_bias": ((E, 2 * I), torch.bfloat16),
                "w2_weight": ((E, H, I // 2), torch.uint8),
                "w2_weight_scale": ((E, H, I // _BLOCK), torch.uint8),
                "w2_weight_bias": ((E, H), torch.bfloat16),
            }
            for name, (shape, dtype) in specs.items():
                p = torch.nn.Parameter(torch.zeros(shape, dtype=dtype), requires_grad=False)
                layer.register_parameter(name, p)
                set_weight_attrs(p, extra_weight_attrs)

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            for name in ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"):
                p = getattr(layer, name)
                setattr(layer, name, torch.nn.Parameter(to_radeon_layout(p.data), requires_grad=False))
            for name in ("w13_weight_bias", "w2_weight_bias"):
                p = getattr(layer, name)
                setattr(layer, name, torch.nn.Parameter(p.data.contiguous(), requires_grad=False))

        def create_moe_runner(self, layer: torch.nn.Module, moe_runner_config):
            self.moe_runner_config = moe_runner_config

        def apply(self, layer: torch.nn.Module, dispatch_output):
            from radeon_ops.backends.hip.native.moe import run_moe_decode_mxfp4_gptoss_auto
            from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

            cfg = self.moe_runner_config
            if getattr(layer, "moe_tp_size", 1) != 1 or getattr(layer, "moe_ep_size", 1) != 1:
                raise NotImplementedError("the radeon MXFP4 MoE method needs moe_tp_size == moe_ep_size == 1")
            if cfg.apply_router_weight_on_input:
                raise NotImplementedError("router weights on the input are not supported by the radeon MXFP4 MoE method")
            x = dispatch_output.hidden_states
            topk = dispatch_output.topk_output
            ids = topk.topk_ids
            wts = topk.topk_weights
            if ids.dtype is not torch.int32:
                ids = ids.to(torch.int32)
            if wts.dtype is not torch.float32:
                wts = wts.to(torch.float32)
            if cfg.routed_scaling_factor:
                wts = wts * cfg.routed_scaling_factor
            alpha = cfg.gemm1_alpha if cfg.gemm1_alpha is not None else _DEFAULT_ALPHA
            limit = cfg.gemm1_clamp_limit if cfg.gemm1_clamp_limit is not None else _DEFAULT_LIMIT
            if x.shape[0] == 0:
                return StandardCombineInput(hidden_states=x)
            if x.shape[0] >= _TRITON_MIN_TOKENS:
                # prefill and mid-size batches: Triton grouped GEMM with in-kernel dequantisation (see mxfp4_triton.py)
                from .mxfp4_triton import run_mxfp4_moe_triton

                out = run_mxfp4_moe_triton(
                    x.contiguous(), layer.w13_weight, layer.w13_weight_scale, layer.w13_weight_bias,
                    layer.w2_weight, layer.w2_weight_scale, layer.w2_weight_bias, ids.contiguous(), wts.contiguous(),
                    alpha=alpha, limit=limit,
                )
            else:
                out = run_moe_decode_mxfp4_gptoss_auto(
                    x.contiguous(), layer.w13_weight, layer.w13_weight_scale, layer.w13_weight_bias,
                    layer.w2_weight, layer.w2_weight_scale, layer.w2_weight_bias, ids.contiguous(), wts.contiguous(),
                    alpha=alpha, limit=limit,
                )
            return StandardCombineInput(hidden_states=out.to(x.dtype))

    class RadeonMxfp4Config(Mxfp4Config):
        @classmethod
        def from_config(cls, config):
            quant_method = cls.get_from_keys(config, ["quant_method"])
            return cls(is_checkpoint_mxfp4_serialized="mxfp4" in quant_method)

        def get_quant_method(self, layer: torch.nn.Module, prefix: str) -> Optional[object]:
            if isinstance(layer, LinearBase):
                if self.ignored_layers and is_layer_skipped(
                    prefix=prefix, ignored_layers=self.ignored_layers, fused_mapping=self.packed_modules_mapping
                ):
                    return UnquantizedLinearMethod()
                return UnquantizedLinearMethod()
            if isinstance(layer, FusedMoE):
                if not self.is_checkpoint_mxfp4_serialized:
                    raise NotImplementedError("online MXFP4 quantization is not implemented on Radeon")
                return RadeonMxfp4MoEMethod(prefix=prefix)
            return None

    return RadeonMxfp4Config, RadeonMxfp4MoEMethod


def register() -> bool:
    """Register the radeon "mxfp4" quantization where SGLang has none (everything but CUDA and gfx950)."""
    import sglang.srt.layers.quantization as quant

    if "mxfp4" in quant.QUANTIZATION_METHODS and getattr(quant.QUANTIZATION_METHODS["mxfp4"], "_flagos_radeon", False):
        return True
    config_cls, _ = _classes()
    config_cls._flagos_radeon = True
    if "mxfp4" in quant.BASE_QUANTIZATION_METHODS:
        logger.info("AMD MXFP4: SGLang already has an mxfp4 quantization for this platform; leaving it")
        return False
    quant.BASE_QUANTIZATION_METHODS["mxfp4"] = config_cls
    quant.QUANTIZATION_METHODS["mxfp4"] = config_cls
    logger.info("AMD MXFP4: registered the radeon_ops MXFP4 MoE quantization")
    return True
