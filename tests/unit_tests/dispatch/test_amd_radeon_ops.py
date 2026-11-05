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

# Tests for the radeon_ops-backed AMD ops (GemmaRMSNorm, MoE decode GEMV, top-k
# router). radeon_ops itself is replaced by a fake module, so these run anywhere;
# the GPU numerics are checked on the target machine.

import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from sglang_fl.dispatch.backends.vendor.amd import radeon


@pytest.fixture(autouse=True)
def _clear_cache():
    clear = getattr(radeon._native_ok, "cache_clear", None)
    if clear:
        clear()
    yield
    clear = getattr(radeon._native_ok, "cache_clear", None)
    if clear:
        clear()


@pytest.fixture
def radeon_installed(monkeypatch):
    monkeypatch.setattr(radeon, "_native_ok", lambda: True)


# ---------------------------------------------------------------- feature switch


@pytest.mark.parametrize(
    "value, expected",
    [
        (None, set(radeon.FEATURES)),
        ("1", set(radeon.FEATURES)),
        ("all", set(radeon.FEATURES)),
        ("0", set()),
        ("off", set()),
        ("", set()),
        ("norm,topk", {"norm", "topk"}),
        (" moe_decode ", {"moe_decode"}),
        ("norm,bogus", {"norm"}),
    ],
)
def test_enabled_features(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("SGLANG_FL_AMD_RADEON_OPS", raising=False)
    else:
        monkeypatch.setenv("SGLANG_FL_AMD_RADEON_OPS", value)
    assert set(radeon._enabled_features()) == expected


def test_feature_needs_the_native_library(monkeypatch):
    monkeypatch.delenv("SGLANG_FL_AMD_RADEON_OPS", raising=False)
    monkeypatch.setitem(sys.modules, "radeon_ops", None)  # import fails
    assert radeon.feature_enabled("norm") is False


def test_feature_enabled_with_library(monkeypatch, radeon_installed):
    monkeypatch.setenv("SGLANG_FL_AMD_RADEON_OPS", "norm")
    assert radeon.feature_enabled("norm") is True
    assert radeon.feature_enabled("topk") is False


# ---------------------------------------------------------------- registration


def test_radeon_ops_follow_the_feature_switch(monkeypatch):
    from sglang_fl.dispatch.backends.vendor.amd.amd import AmdBackend
    from sglang_fl.dispatch.backends.vendor.amd.register_ops import register_builtins

    registry = MagicMock()
    AmdBackend._available = True
    try:
        register_builtins(registry)
        impls = {i.op_name: i for i in registry.register_many.call_args.args[0]}
        assert {"gemma_rms_norm", "topk"} <= set(impls)

        monkeypatch.setattr(radeon, "_native_ok", lambda: True)
        monkeypatch.setenv("SGLANG_FL_AMD_RADEON_OPS", "norm")
        assert impls["gemma_rms_norm"].is_available() is True
        assert impls["topk"].is_available() is False

        monkeypatch.setenv("SGLANG_FL_AMD_RADEON_OPS", "0")
        assert impls["gemma_rms_norm"].is_available() is False
    finally:
        AmdBackend._available = None


def test_amd_yaml_prefers_vendor_topk_and_gemma_norm():
    import yaml

    from sglang_fl.dispatch.config import utils

    cfg = yaml.safe_load(utils.get_config_path("amd").read_text())
    for op in ("topk", "gemma_rms_norm"):
        assert cfg["op_backends"][op][0] == "vendor"
        assert "reference" in cfg["op_backends"][op]


# ---------------------------------------------------------------- GemmaRMSNorm


def _fake_radeon_ops(monkeypatch):
    calls = []
    fg = types.ModuleType("radeon_ops.flaggems")
    fg.fused_rmsnorm = lambda x, w, eps: calls.append(("rms", x.shape, w.dtype, eps)) or x * 2
    ro = types.ModuleType("radeon_ops")
    ro.add_rms_norm = lambda x, r, w, eps: calls.append(("add", x.shape, w.dtype, eps)) or (x + 1, x + r)
    ro.flaggems = fg
    monkeypatch.setitem(sys.modules, "radeon_ops", ro)
    monkeypatch.setitem(sys.modules, "radeon_ops.flaggems", fg)
    return calls


def _norm_obj(hidden=8):
    return SimpleNamespace(weight=torch.nn.Parameter(torch.zeros(hidden)), variance_epsilon=1e-6)


def test_gemma_norm_uses_one_plus_weight_and_flattens(monkeypatch):
    from sglang_fl.dispatch.backends.vendor.amd.impl.gemma_rms_norm import (
        gemma_rms_norm_radeon,
    )

    calls = _fake_radeon_ops(monkeypatch)
    obj = _norm_obj()
    obj.weight.data.fill_(0.5)
    x = torch.ones(2, 3, 8)
    out = gemma_rms_norm_radeon(obj, x)
    assert out.shape == x.shape
    assert calls == [("rms", (6, 8), torch.float32, 1e-6)]
    assert torch.equal(obj._radeon_fused_weight[1], torch.full((8,), 1.5))


def test_gemma_norm_with_residual_returns_both(monkeypatch):
    from sglang_fl.dispatch.backends.vendor.amd.impl.gemma_rms_norm import (
        gemma_rms_norm_radeon,
    )

    calls = _fake_radeon_ops(monkeypatch)
    x, r = torch.ones(4, 8), torch.full((4, 8), 2.0)
    out, new_r = gemma_rms_norm_radeon(_norm_obj(), x, r)
    assert calls[0][0] == "add"
    assert torch.equal(new_r, torch.full((4, 8), 3.0)) and out.shape == (4, 8)


def test_gemma_norm_weight_cache_tracks_reloads():
    from sglang_fl.dispatch.backends.vendor.amd.impl.gemma_rms_norm import (
        _fused_weight,
    )

    obj = _norm_obj()
    obj.gemma_weight = obj.weight.data + 1.0
    first = _fused_weight(obj)
    assert _fused_weight(obj) is first  # cached
    # SGLang's loader copies in the new weight and assigns a fresh gemma_weight
    obj.weight.data.copy_(torch.ones(8))
    obj.gemma_weight = obj.weight.data + 1.0
    assert torch.equal(_fused_weight(obj), torch.full((8,), 2.0))


# ---------------------------------------------------------------- top-k router

def _sglang_topk():
    return pytest.importorskip("sglang.srt.layers.moe.topk")


def _cfg(**kw):
    base = dict(top_k=8)
    base.update(kw)
    return _sglang_topk().TopKConfig(**base)


@pytest.mark.parametrize(
    "kw, expected",
    [
        ({}, True),
        ({"top_k": 10}, True),
        ({"top_k": 6}, False),
        ({"use_grouped_topk": True, "topk_group": 1, "num_expert_group": 1}, False),
        ({"renormalize": False}, False),
        ({"scoring_func": "sigmoid"}, False),
        ({"correction_bias": torch.zeros(4)}, False),
        ({"num_fused_shared_experts": 1}, False),
        ({"torch_native": True}, False),
    ],
)
def test_topk_fast_path_conditions(kw, expected):
    from sglang_fl.dispatch.backends.vendor.amd.impl.topk import _plain_softmax_router

    assert _plain_softmax_router(_cfg(**kw)) is expected


def test_topk_falls_back_for_padded_tokens(monkeypatch):
    from sglang_fl.dispatch.backends.vendor.amd.impl import topk as impl

    sentinel = object()
    monkeypatch.setattr(
        "sglang_fl.dispatch.backends.vendor.cuda.impl.topk.topk_cuda",
        lambda *a, **k: sentinel,
    )
    obj = SimpleNamespace(topk_config=_cfg())
    out = impl.topk_radeon(
        obj,
        torch.zeros(1, 4),
        torch.zeros(1, 256),
        num_token_non_padded=torch.tensor(1),
    )
    assert out is sentinel


# ---------------------------------------------------------------- MoE decode


def _max_tokens():
    from sglang_fl.dispatch.backends.vendor.amd.impl.fused_moe import MAX_DECODE_TOKENS

    return MAX_DECODE_TOKENS


MAX_TOKENS = _max_tokens()


def _moe_inputs(tokens=1, dtype=torch.bfloat16, **cfg_kw):
    cfg = dict(
        activation="silu",
        apply_router_weight_on_input=False,
        gemm1_alpha=None,
        routed_scaling_factor=None,
    )
    cfg.update(cfg_kw)
    obj = SimpleNamespace(runner=SimpleNamespace(config=SimpleNamespace(**cfg)))
    layer = SimpleNamespace(
        w13_weight=torch.zeros(2, 4, 4, dtype=dtype),
        w2_weight=torch.zeros(2, 4, 2, dtype=dtype),
        moe_ep_size=1,
    )
    topk = _sglang_topk().StandardTopKOutput(
        torch.zeros(tokens, 8), torch.zeros(tokens, 8, dtype=torch.int32), None
    )
    out = SimpleNamespace(hidden_states=torch.zeros(tokens, 4, dtype=dtype), topk_output=topk)
    return obj, layer, out


@pytest.mark.parametrize(
    "tokens, dtype, cfg_kw, expected",
    [
        (1, torch.bfloat16, {}, True),
        (MAX_TOKENS, torch.bfloat16, {}, True),
        (MAX_TOKENS + 1, torch.bfloat16, {}, False),
        (1, torch.float16, {}, False),
        (1, torch.bfloat16, {"activation": "gelu"}, False),
        (1, torch.bfloat16, {"apply_router_weight_on_input": True}, False),
        (1, torch.bfloat16, {"routed_scaling_factor": 2.5}, False),
        (1, torch.bfloat16, {"routed_scaling_factor": 1.0}, True),
    ],
)
def test_moe_decode_fast_path_conditions(tokens, dtype, cfg_kw, expected):
    from sglang_fl.dispatch.backends.vendor.amd.impl.fused_moe import _fast_path

    obj, layer, out = _moe_inputs(tokens, dtype, **cfg_kw)
    if dtype != torch.bfloat16:
        layer.w13_weight = layer.w13_weight.to(dtype)
    assert _fast_path(obj, layer, out) is expected


def test_moe_decode_falls_back_with_ep_or_bias():
    from sglang_fl.dispatch.backends.vendor.amd.impl.fused_moe import _fast_path

    obj, layer, out = _moe_inputs()
    layer.moe_ep_size = 2
    assert _fast_path(obj, layer, out) is False
    obj, layer, out = _moe_inputs()
    layer.w13_weight_bias = torch.zeros(1)
    assert _fast_path(obj, layer, out) is False


def test_moe_decode_output_goes_through_the_standard_combine(monkeypatch):
    from sglang_fl.dispatch.backends.vendor.amd.impl.fused_moe import fused_moe_radeon

    moe = types.ModuleType("radeon_ops.backends.hip.native.moe")
    moe.run_moe_decode_gemv = lambda h, w1, w2, ids, wts: h + 1
    for name in ("radeon_ops", "radeon_ops.backends", "radeon_ops.backends.hip",
                 "radeon_ops.backends.hip.native"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "radeon_ops.backends.hip.native.moe", moe)
    obj, layer, out = _moe_inputs()
    result = fused_moe_radeon(obj, layer, out)
    assert torch.equal(result.hidden_states, torch.ones(1, 4, dtype=torch.bfloat16))


# ---------------------------------------------------------------- thin GEMM


@pytest.mark.parametrize(
    "rows, k, n, kw, expected",
    [
        (1, 2048, 256, {}, True),
        (2, 2048, 62080, {}, True),
        (3, 2048, 2560, {}, True),
        (3, 2048, 3072, {}, False),  # more rows and a large N: hipBLASLt ties
        (8, 1024, 2048, {}, True),
        (9, 2048, 256, {}, False),
        (1, 2050, 256, {}, False),  # K must be a multiple of 8
        (1, 2048, 256, {"bias": True}, False),
        (1, 2048, 256, {"dtype": torch.float16}, False),
    ],
)
def test_thin_gemm_conditions(rows, k, n, kw, expected):
    from sglang_fl.dispatch.backends.vendor.amd.patch import _use_thin_gemm

    dtype = kw.get("dtype", torch.bfloat16)
    x = torch.zeros(rows, k, dtype=dtype)
    weight = torch.zeros(n, k if k % 8 == 0 else k, dtype=dtype)
    bias = torch.zeros(n) if kw.get("bias") else None
    assert _use_thin_gemm(x, weight, bias) is expected


def test_thin_gemm_rejects_non_contiguous_input():
    from sglang_fl.dispatch.backends.vendor.amd.patch import _use_thin_gemm

    x = torch.zeros(4, 16, dtype=torch.bfloat16)[:, ::2]
    assert _use_thin_gemm(x, torch.zeros(8, 8, dtype=torch.bfloat16), None) is False


def test_linear_apply_wrapper_routes_by_feature(monkeypatch, radeon_installed):
    from sglang_fl.dispatch.backends.vendor.amd.patch import _wrap_linear_apply

    calls = []
    fg = types.ModuleType("radeon_ops.flaggems")
    fg.tiny_k_gemm = lambda x, w, dt: calls.append("k") or x[:, : w.shape[0]]
    fg.tiny_n_gemm = lambda x, w, dt: calls.append("n") or x[:, : w.shape[0]]
    monkeypatch.setitem(sys.modules, "radeon_ops", types.ModuleType("radeon_ops"))
    monkeypatch.setitem(sys.modules, "radeon_ops.flaggems", fg)
    fallback = []
    apply = _wrap_linear_apply(lambda self, layer, x, bias=None: fallback.append(1) or x)
    layer = SimpleNamespace(weight=torch.zeros(8, 16, dtype=torch.bfloat16))
    x = torch.zeros(1, 16, dtype=torch.bfloat16)

    monkeypatch.setenv("SGLANG_FL_AMD_RADEON_OPS", "small_gemm")
    apply(None, layer, x)
    assert calls == ["k"] and not fallback  # K <= 256 uses the thin-K kernel

    big_k = SimpleNamespace(weight=torch.zeros(8, 2048, dtype=torch.bfloat16))
    apply(None, big_k, torch.zeros(1, 2048, dtype=torch.bfloat16))
    assert calls == ["k", "n"]

    monkeypatch.setenv("SGLANG_FL_AMD_RADEON_OPS", "norm")  # feature off -> original
    apply(None, layer, x)
    assert fallback == [1] and calls == ["k", "n"]


# ---------------------------------------------------------------- MoE block (shared-expert gate)


def _moe_block(**kw):
    gate = SimpleNamespace(weight=torch.zeros(1, 16, dtype=torch.bfloat16), bias=None)
    block = SimpleNamespace(
        shared_expert=object(), shared_expert_gate=gate, enable_shared_expert_fusion=False
    )
    for k, v in kw.items():
        setattr(block, k, v)
    return block


def test_moe_block_fusable_conditions():
    from sglang_fl.dispatch.backends.vendor.amd.patch import _fusable_moe_block

    h = torch.zeros(2, 16, dtype=torch.bfloat16)
    assert _fusable_moe_block(_moe_block(), h) is True
    assert _fusable_moe_block(_moe_block(shared_expert=None), h) is False
    assert _fusable_moe_block(_moe_block(shared_expert_gate=None), h) is False
    assert _fusable_moe_block(_moe_block(enable_shared_expert_fusion=True), h) is False
    assert _fusable_moe_block(_moe_block(), h.float()) is False


def test_moe_block_forward_falls_back_when_the_feature_is_off(monkeypatch, radeon_installed):
    from sglang_fl.dispatch.backends.vendor.amd.patch import _wrap_moe_block_forward

    monkeypatch.setenv("SGLANG_FL_AMD_RADEON_OPS", "norm")
    module = SimpleNamespace(get_moe_a2a_backend=lambda: SimpleNamespace(is_deepep=lambda: False))
    calls = []
    forward = _wrap_moe_block_forward(lambda self, h, *a: calls.append("original") or h, module)
    out = forward(_moe_block(), torch.zeros(2, 16, dtype=torch.bfloat16))
    assert calls == ["original"] and out.shape == (2, 16)


def test_moe_block_forward_fuses_gate_sigmoid_mul_add(monkeypatch, radeon_installed):
    from sglang_fl.dispatch.backends.vendor.amd.patch import _wrap_moe_block_forward

    monkeypatch.setenv("SGLANG_FL_AMD_RADEON_OPS", "moe_gate")
    seen = {}
    fg = types.ModuleType("radeon_ops.flaggems")
    fg.fused_gate_sigmoid_mul_add = lambda h, w, shared, final: seen.update(w=w.shape) or final + shared
    monkeypatch.setitem(sys.modules, "radeon_ops", types.ModuleType("radeon_ops"))
    monkeypatch.setitem(sys.modules, "radeon_ops.flaggems", fg)
    module = SimpleNamespace(
        get_moe_a2a_backend=lambda: SimpleNamespace(is_deepep=lambda: False),
        get_is_capture_mode=lambda: False,
        should_skip_post_experts_all_reduce=lambda **k: False,
        tensor_model_parallel_all_reduce=lambda x: x * 10,
    )
    runner_config = SimpleNamespace(inplace=True)
    block = _moe_block(
        experts=SimpleNamespace(quant_method=SimpleNamespace(runner=SimpleNamespace(config=runner_config))),
        alt_stream=None,
        tp_size=2,
        shared_expert=lambda h: torch.ones_like(h),
        _forward_router_experts=lambda h: torch.full_like(h, 2.0),
    )
    forward = _wrap_moe_block_forward(lambda *a, **k: None, module)
    out = forward(block, torch.zeros(2, 16, dtype=torch.bfloat16))
    assert seen["w"] == (16,)  # 1-D: a [1, d] weight makes the HIP kernel fault
    assert runner_config.inplace is False  # the routed output must not overwrite hidden_states
    assert torch.equal(out, torch.full((2, 16), 30.0, dtype=torch.bfloat16))  # (2 + 1) * 10


def test_router_experts_uses_fp32_logits(monkeypatch, radeon_installed):
    from sglang_fl.dispatch.backends.vendor.amd.patch import _wrap_moe_block_router

    monkeypatch.setenv("SGLANG_FL_AMD_RADEON_OPS", "moe_gate")
    got = {}
    fg = types.ModuleType("radeon_ops.flaggems")
    fg.tiny_n_gemm = lambda x, w, dt: got.update(dt=dt) or torch.zeros(x.shape[0], w.shape[0], dtype=dt)
    monkeypatch.setitem(sys.modules, "radeon_ops", types.ModuleType("radeon_ops"))
    monkeypatch.setitem(sys.modules, "radeon_ops.flaggems", fg)
    block = SimpleNamespace(
        gate=SimpleNamespace(weight=torch.zeros(4, 16, dtype=torch.bfloat16), bias=None),
        enable_shared_expert_fusion=False,
        topk=lambda h, logits: logits,
        experts=lambda h, topk_output: topk_output,
    )
    out = _wrap_moe_block_router(lambda self, h: "original", None)(block, torch.zeros(2, 16, dtype=torch.bfloat16))
    assert got["dt"] == torch.float32 and out.dtype == torch.float32
    big = torch.zeros(32, 16, dtype=torch.bfloat16)  # more rows than the GEMV handles
    assert _wrap_moe_block_router(lambda self, h: "original", None)(block, big) == "original"


def test_moe_block_keeps_the_original_forward_without_a_runner_config(monkeypatch, radeon_installed):
    from sglang_fl.dispatch.backends.vendor.amd.patch import _wrap_moe_block_forward

    monkeypatch.setenv("SGLANG_FL_AMD_RADEON_OPS", "moe_gate")
    module = SimpleNamespace(get_moe_a2a_backend=lambda: SimpleNamespace(is_deepep=lambda: False))
    calls = []
    forward = _wrap_moe_block_forward(lambda self, h, *a: calls.append(1) or h, module)
    forward(_moe_block(experts=SimpleNamespace()), torch.zeros(2, 16, dtype=torch.bfloat16))
    assert calls == [1]


# ---------------------------------------------------------------- GDN decode views


def _gdn_inputs(rows=3, nqk=2, nv=4, hqk=4, hv=4):
    qkv_dim = 2 * nqk * hqk + nv * hv
    qkvz = torch.arange(rows * (qkv_dim + nv * hv), dtype=torch.float32).view(rows, -1)
    ba = torch.arange(rows * 2 * nv, dtype=torch.float32).view(rows, -1)
    return qkvz, ba, (nqk, nv, hqk, hv), qkv_dim


def test_gdn_split_returns_views_only_while_decoding(monkeypatch):
    from sglang_fl.dispatch.backends.vendor.amd import patch as amd_patch

    monkeypatch.setenv("SGLANG_FL_AMD_RADEON_OPS", "gdn_views")
    qkvz, ba, dims, qkv_dim = _gdn_inputs()
    nqk, nv, hqk, hv = dims
    marker = object()
    split = amd_patch._split_views(lambda *a: marker)

    assert split(qkvz, ba, *dims) is marker  # not decoding: the original kernel
    amd_patch._gdn_decode.active = True
    try:
        mixed_qkv, z, b, a = split(qkvz, ba, *dims)
    finally:
        amd_patch._gdn_decode.active = False
    assert torch.equal(mixed_qkv, qkvz[:, :qkv_dim])
    assert z.shape == (3, nv, hv) and torch.equal(z.reshape(3, -1), qkvz[:, qkv_dim:])
    assert torch.equal(b, ba[:, :nv]) and torch.equal(a, ba[:, nv:])
    assert mixed_qkv.data_ptr() == qkvz.data_ptr()  # views, no copy


def test_gdn_split_falls_back_when_the_switch_is_off_or_layout_differs(monkeypatch):
    from sglang_fl.dispatch.backends.vendor.amd import patch as amd_patch

    marker = object()
    split = amd_patch._split_views(lambda *a: marker)
    qkvz, ba, dims, _ = _gdn_inputs()
    amd_patch._gdn_decode.active = True
    try:
        monkeypatch.setenv("SGLANG_FL_AMD_RADEON_OPS", "norm")
        assert split(qkvz, ba, *dims) is marker
        monkeypatch.setenv("SGLANG_FL_AMD_RADEON_OPS", "gdn_views")
        assert split(qkvz[:, :-1], ba, *dims) is marker  # unexpected width
        assert split(qkvz.t().contiguous().t(), ba, *dims) is marker  # not row-contiguous
    finally:
        amd_patch._gdn_decode.active = False


def test_gdn_forward_wrapper_marks_decode_and_resets():
    from sglang_fl.dispatch.backends.vendor.amd import patch as amd_patch

    seen = []

    def original(self, hidden_states, forward_batch):
        seen.append(amd_patch._gdn_decode.active)
        return hidden_states

    forward = amd_patch._wrap_gdn_forward(original)
    for decode in (True, False):
        batch = SimpleNamespace(forward_mode=SimpleNamespace(is_decode=lambda d=decode: d))
        forward(None, torch.zeros(1), batch)
        assert amd_patch._gdn_decode.active is False  # reset after the call
    assert seen == [True, False]


# ---------------------------------------------------------------- prefill all-reduce overlap


def test_overlap_chunk_bounds_cover_the_rows_evenly():
    from sglang_fl.dispatch.backends.vendor.amd.tp_overlap import chunk_bounds

    assert list(chunk_bounds(10, 3)) == [(0, 4), (4, 7), (7, 10)]
    assert list(chunk_bounds(8, 4)) == [(0, 2), (2, 4), (4, 6), (6, 8)]
    for rows, chunks in ((1000, 2), (1025, 4), (4096, 3)):
        bounds = list(chunk_bounds(rows, chunks))
        assert bounds[0][0] == 0 and bounds[-1][1] == rows
        assert all(a[1] == b[0] for a, b in zip(bounds, bounds[1:]))


@pytest.mark.parametrize(
    "value, expected",
    [(None, 0), ("0", 0), ("off", 0), ("", 0), ("on", 2), ("2", 2), ("4", 4), ("junk", 0), ("-3", 0)],
)
def test_overlap_setting(monkeypatch, value, expected):
    from sglang_fl.dispatch.backends.vendor.amd import tp_overlap

    if value is None:
        monkeypatch.delenv("SGLANG_FL_AMD_TP_OVERLAP", raising=False)
    else:
        monkeypatch.setenv("SGLANG_FL_AMD_TP_OVERLAP", value)
    assert tp_overlap.chunks_setting() == expected


def test_overlap_not_used_for_small_or_non_extend_batches(monkeypatch):
    from sglang_fl.dispatch.backends.vendor.amd import tp_overlap

    monkeypatch.setenv("SGLANG_FL_AMD_TP_OVERLAP", "2")
    mode = SimpleNamespace(
        is_extend=lambda: True, is_idle=lambda: False, is_target_verify=lambda: False,
        is_draft_extend=lambda: False,
    )
    batch = SimpleNamespace(forward_mode=mode)
    small = torch.zeros(512, 8)
    assert tp_overlap.eligible(object(), small, batch) == 0  # below the 1024-row minimum
    monkeypatch.setenv("SGLANG_FL_AMD_TP_OVERLAP_MIN_ROWS", "256")
    decode = SimpleNamespace(forward_mode=SimpleNamespace(is_extend=lambda: False))
    assert tp_overlap.eligible(object(), small, decode) == 0
    monkeypatch.setenv("SGLANG_FL_AMD_TP_OVERLAP", "0")
    assert tp_overlap.eligible(object(), torch.zeros(4096, 8), batch) == 0


def _layer_forward_harness(monkeypatch, chunks, attention):
    from sglang_fl.dispatch.backends.vendor.amd import patch as amd_patch
    from sglang_fl.dispatch.backends.vendor.amd import tp_overlap

    monkeypatch.setenv("SGLANG_FL_AMD_TP_OVERLAP", "2")
    calls = []
    monkeypatch.setattr(tp_overlap, "eligible", lambda *a: chunks)
    monkeypatch.setattr(
        tp_overlap,
        "overlapped_mlp_half",
        lambda layer, h, r, fb, n: calls.append(("overlap", n)) or (h + 1, r + 1),
    )
    layer = SimpleNamespace(
        layer_communicator=SimpleNamespace(
            prepare_attn_and_capture_last_layer_outputs=lambda h, r, fb, captured_last_layer_outputs=None: (h, r),
            postprocess_layer=lambda h, r, fb: (h, r),
        ),
        linear_attn=lambda h, fb: calls.append("gdn") or h,
        self_attention=lambda positions, hidden_states, forward_batch: calls.append("attn") or hidden_states,
    )
    forward = amd_patch._wrap_layer_forward(
        lambda self, *a, **k: calls.append("original") or ("orig", None), attention
    )
    return forward, layer, calls


def test_layer_forward_uses_the_pipeline_when_eligible(monkeypatch):
    for attention in (False, True):
        forward, layer, calls = _layer_forward_harness(monkeypatch, 2, attention)
        h, r = torch.zeros(4, 2), torch.zeros(4, 2)
        kwargs = dict(hidden_states=h, residual=r, forward_batch=SimpleNamespace())
        if attention:
            kwargs["positions"] = torch.zeros(4)
        out_h, out_r = forward(layer, **kwargs)
        assert calls == ["attn" if attention else "gdn", ("overlap", 2)]
        assert torch.equal(out_h, h + 1) and torch.equal(out_r, r + 1)


def test_layer_forward_falls_back_when_not_eligible(monkeypatch):
    forward, layer, calls = _layer_forward_harness(monkeypatch, 0, False)
    out = forward(layer, torch.zeros(4, 2), torch.zeros(4, 2), forward_batch=SimpleNamespace())
    assert calls == ["original"] and out == ("orig", None)
    monkeypatch.setenv("SGLANG_FL_AMD_TP_OVERLAP", "0")
    forward(layer, torch.zeros(4, 2), torch.zeros(4, 2), forward_batch=SimpleNamespace())
    assert calls == ["original", "original"]
