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

# SiLU-and-mul on radeon_ops' HIP kernel. FlagGems' Triton version costs 73 us of host
# time per call (45 us for the variant that writes into a buffer), radeon_ops' 11 us, on
# the same GPU time; a prefill launches it twice per layer.

from __future__ import annotations

import torch


def silu_and_mul_radeon(obj, x: torch.Tensor) -> torch.Tensor:
    if x.shape[-1] % 2 or x.dtype not in (torch.bfloat16, torch.float16):
        from sglang_fl.dispatch.backends.flagos.impl.activation import (
            silu_and_mul_flagos,
        )

        return silu_and_mul_flagos(obj, x)

    import radeon_ops.flaggems as fg

    return fg.silu_and_mul(x if x.is_contiguous() else x.contiguous())
