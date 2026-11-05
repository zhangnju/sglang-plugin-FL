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

# Overlap tensor-parallel all-reduce with compute during prefill (Qwen3.5/3.6).
#
# In a prefill forward the two all-reduces of a layer (after the attention / Gated
# DeltaNet output projection, and after the MLP / MoE) are 30% to 47% of the GPU
# busy time on PCIe-connected Radeon GPUs, and nothing independent runs next to
# them. Everything between them is row-wise (residual add + RMSNorm, router,
# experts, shared expert, dense MLP), so the second half of a layer can be cut into
# row chunks and pipelined: the all-reduce of chunk i+1 runs on a communication
# stream while chunk i is being normalised and sent through the MLP, and the MLP
# all-reduce of chunk i overlaps the compute of chunk i+1.
#
#   attention / GDN (whole batch, partial sums)
#   for each chunk:   all-reduce #1   (comm stream)
#   for each chunk:   wait #1 -> add + RMSNorm -> MLP / MoE -> all-reduce #2 (comm stream)
#   wait for all #2
#
# Only for prefill batches of plain tensor parallelism; anything else (decode, idle,
# data-parallel attention, fused all-reduce paths, too few rows) takes the original
# forward. SGLANG_FL_AMD_TP_OVERLAP = number of chunks (0 / unset = off).
# SGLANG_FL_AMD_TP_OVERLAP_MIN_ROWS = smallest batch that is split (default 1024).

from __future__ import annotations

import logging
import os

import torch

logger = logging.getLogger(__name__)

_comm_streams: dict = {}
_logged: set = set()


def _log_once(key: str, message: str, *args) -> None:
    if key not in _logged:
        _logged.add(key)
        logger.info(message, *args)


def chunks_setting() -> int:
    raw = os.environ.get("SGLANG_FL_AMD_TP_OVERLAP", "0").strip().lower()
    if raw in ("", "0", "off", "false", "no"):
        return 0
    if raw in ("on", "true", "yes"):
        return 2
    try:
        return max(0, int(raw))
    except ValueError:
        return 0


def comm_priority() -> int:
    """SGLANG_FL_AMD_TP_OVERLAP_PRIORITY: stream priority of the communication stream (-1 = high)."""
    try:
        return int(os.environ.get("SGLANG_FL_AMD_TP_OVERLAP_PRIORITY", "-1"))
    except ValueError:
        return -1


def min_rows() -> int:
    try:
        return int(os.environ.get("SGLANG_FL_AMD_TP_OVERLAP_MIN_ROWS", "1024"))
    except ValueError:
        return 1024


def chunk_bounds(rows: int, chunks: int):
    """Row ranges of `chunks` nearly equal chunks (the first ones take the remainder)."""
    base, extra = divmod(rows, chunks)
    lo = 0
    for i in range(chunks):
        hi = lo + base + (1 if i < extra else 0)
        yield lo, hi
        lo = hi


def comm_stream(device) -> torch.cuda.Stream:
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _comm_streams:
        # High priority: the collective's workgroups must get CUs promptly even while
        # large compute kernels are running, otherwise the whole collective stalls.
        _comm_streams[index] = torch.cuda.Stream(device=index, priority=comm_priority())
    return _comm_streams[index]


def eligible(layer, hidden_states, forward_batch) -> int:
    """Number of chunks to use for this call, 0 when the original forward must run."""
    chunks = chunks_setting()
    if chunks < 2 or hidden_states.dim() != 2 or hidden_states.shape[0] < max(min_rows(), chunks):
        return 0
    try:
        mode = forward_batch.forward_mode
        if (
            not mode.is_extend()
            or mode.is_idle()
            or mode.is_target_verify()
            or mode.is_draft_extend()
        ):
            return 0
        import sglang.srt.layers.communicator as communicator
        from sglang.srt.server_args import get_global_server_args

        context = layer.layer_communicator._context
        if (
            context.attn_dp_size != 1
            or context.attn_tp_size != context.tp_size
            or context.tp_size < 2
            or communicator.is_dp_attention_enabled()
            or communicator.apply_flashinfer_allreduce_fusion(hidden_states.shape[0])
            or communicator.apply_aiter_all_reduce_fusion(hidden_states)
            or get_global_server_args().enable_quant_communications
            or communicator.get_attn_tp_context().input_scattered
            or layer.layer_communicator.should_use_reduce_scatter(forward_batch)
            or layer.layer_communicator.should_fuse_mlp_allreduce_with_next_layer(forward_batch)
            or torch.cuda.is_current_stream_capturing()
        ):
            _log_once(
                "ineligible",
                "TP overlap not used for a prefill batch of %d rows (attn_dp=%s attn_tp=%s tp=%s)",
                hidden_states.shape[0], context.attn_dp_size, context.attn_tp_size, context.tp_size,
            )
            return 0
    except Exception as e:  # an unexpected SGLang layout: keep the original forward
        _log_once("error", "TP overlap not used: %s: %s", type(e).__name__, e)
        return 0
    return chunks


def _all_reduce_async(group, tensor, stream, ready_event):
    """In-place all-reduce on `stream` once `ready_event` (recorded on the compute stream) fired."""
    stream.wait_event(ready_event)
    with torch.cuda.stream(stream):
        tensor.record_stream(stream)
        group.all_reduce(tensor)
    done = torch.cuda.Event()
    done.record(stream)
    return done


def overlapped_mlp_half(layer, hidden_states, residual, forward_batch, chunks):
    """Second half of a decoder layer with its two all-reduces pipelined; returns (hidden, residual)."""
    from sglang.srt.distributed import get_tp_group
    from sglang.srt.layers.dp_attention import get_attn_tp_group
    from sglang.srt.models.qwen2_moe import Qwen2MoeSparseMoeBlock

    _log_once("active", "TP overlap active: %d chunks for %d rows", chunks, hidden_states.shape[0])
    main = torch.cuda.current_stream()
    comm = comm_stream(hidden_states.device)
    attn_group, tp_group = get_attn_tp_group(), get_tp_group()
    norm = layer.layer_communicator.post_attention_layernorm
    is_moe = isinstance(layer.mlp, Qwen2MoeSparseMoeBlock)
    bounds = list(chunk_bounds(hidden_states.shape[0], chunks))

    # all-reduce #1 of every chunk, queued back to back on the communication stream
    ready = torch.cuda.Event()
    ready.record(main)
    first = [_all_reduce_async(attn_group, hidden_states[lo:hi], comm, ready) for lo, hi in bounds]

    outs, residuals, second = [], [], []
    for (lo, hi), done in zip(bounds, first):
        main.wait_event(done)
        h, r = norm(hidden_states[lo:hi], residual[lo:hi])
        if is_moe:
            # should_allreduce_fusion=True makes the block skip its own all-reduce
            h = layer.mlp(h, forward_batch, False, True)
        else:
            h = layer.mlp(h, True, False)
        ready = torch.cuda.Event()
        ready.record(main)
        second.append(_all_reduce_async(tp_group, h, comm, ready))
        outs.append(h)
        residuals.append(r)
    for done in second:
        main.wait_event(done)
    return torch.cat(outs), torch.cat(residuals)
