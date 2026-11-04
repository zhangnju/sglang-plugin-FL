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

# MoE router on radeon_ops' fused softmax + top-k + renormalize kernel.
#
# SGLang's own path (fused_topk without sgl_kernel) is softmax, torch.topk and a
# renormalize in several small kernels; torch.topk is slow on a [few, E] input.
# Only the plain softmax router is handled here (Qwen3.5/3.6 MoE); any other
# routing (grouped, biased, sigmoid, custom, padded tokens, expert-location
# dispatch) goes through SGLang's select_experts unchanged.

from __future__ import annotations

from typing import Optional

import torch

_MAX_EXPERTS = 512  # radeon_moe_router limit
_TOPK_OK = (8, 10)


def _plain_softmax_router(topk_config) -> bool:
    return (
        not topk_config.use_grouped_topk
        and not topk_config.torch_native
        and topk_config.custom_routing_function is None
        and topk_config.correction_bias is None
        and topk_config.scoring_func == "softmax"
        and topk_config.renormalize
        and topk_config.num_fused_shared_experts == 0
        and not topk_config.apply_routed_scaling_factor_on_output
        and topk_config.top_k in _TOPK_OK
    )


def topk_radeon(
    obj,
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    *,
    num_token_non_padded: Optional[torch.Tensor] = None,
    expert_location_dispatch_info=None,
):
    from sglang.srt.layers.moe.topk import StandardTopKOutput

    from sglang_fl.dispatch.backends.vendor.cuda.impl.topk import topk_cuda

    cfg = obj.topk_config
    if (
        num_token_non_padded is not None
        or expert_location_dispatch_info is not None
        or not _plain_softmax_router(cfg)
        or router_logits.dim() != 2
        or router_logits.shape[-1] > _MAX_EXPERTS
    ):
        return topk_cuda(
            obj,
            hidden_states,
            router_logits,
            num_token_non_padded=num_token_non_padded,
            expert_location_dispatch_info=expert_location_dispatch_info,
        )

    from radeon_ops.backends.hip.native.moe import run_moe_router
    from sglang.srt.eplb.expert_distribution import (
        get_global_expert_distribution_recorder,
    )

    topk_ids, topk_weights = run_moe_router(router_logits, cfg.top_k)
    get_global_expert_distribution_recorder().on_select_experts(topk_ids=topk_ids)
    return StandardTopKOutput(topk_weights, topk_ids, router_logits)
