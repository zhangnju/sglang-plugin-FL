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

"""Opaque ops and bridge branches used while torch.compile traces (piecewise CUDA graphs)."""

from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from sglang_fl.dispatch import compile_ops


# ------------------------------------------------------------ fake implementations


def test_fake_gemma_rms_norm_keeps_shape_and_dtype():
    with FakeTensorMode():
        x = torch.empty(5, 8, dtype=torch.bfloat16)
        out = torch.ops.sglang_fl.gemma_rms_norm(x, torch.empty(8), 1e-6)
        assert out.shape == x.shape and out.dtype == torch.bfloat16 and out.is_contiguous()

        out2, res = torch.ops.sglang_fl.gemma_add_rms_norm(
            x, torch.empty(5, 8, dtype=torch.bfloat16), torch.empty(8), 1e-6
        )
        assert out2.shape == res.shape == x.shape


def test_fake_silu_and_mul_halves_the_last_dim():
    with FakeTensorMode():
        out = torch.ops.sglang_fl.silu_and_mul(torch.empty(3, 4, 16, dtype=torch.bfloat16))
        assert out.shape == (3, 4, 8) and out.dtype == torch.bfloat16


def test_fake_topk_softmax_shapes_and_dtypes():
    with FakeTensorMode():
        weights, ids = torch.ops.sglang_fl.topk_softmax(
            torch.empty(7, 32, dtype=torch.bfloat16), torch.empty(7, 256), 8, True
        )
        assert weights.shape == ids.shape == (7, 8)
        assert weights.dtype == torch.float32 and ids.dtype == torch.int32


# ---------------------------------------------------------- real implementations


def test_norm_op_runs_the_dispatched_implementation_with_a_module_stand_in(monkeypatch):
    seen = []

    def fake_call_op(name, obj, x, residual):
        seen.append((name, obj.weight, obj.variance_epsilon, residual))
        return x * 2 if residual is None else (x * 2, residual)  # in-place style result

    monkeypatch.setattr(compile_ops, "call_op", fake_call_op)
    compile_ops._NORM_SHIMS.clear()
    w, x, r = torch.zeros(4), torch.ones(2, 4), torch.full((2, 4), 3.0)

    assert torch.equal(torch.ops.sglang_fl.gemma_rms_norm(x, w, 1e-5), x * 2)
    out, res = torch.ops.sglang_fl.gemma_add_rms_norm(x, r, w, 1e-5)
    assert torch.equal(out, x * 2) and torch.equal(res, r)
    assert res.data_ptr() != r.data_ptr()  # an op may not return one of its inputs
    assert seen[0][:3] == ("gemma_rms_norm", w, 1e-5) and seen[0][3] is None
    assert seen[1][3] is r


def test_norm_stand_in_is_kept_per_weight_and_renewed_when_the_weight_changes():
    compile_ops._NORM_SHIMS.clear()
    w = torch.zeros(4)
    first = compile_ops._norm_shim(w, 1e-6)
    assert compile_ops._norm_shim(w, 1e-6) is first
    w.add_(1)  # a weight reload
    renewed = compile_ops._norm_shim(w, 1e-6)
    assert renewed is not first and renewed.gemma_weight is not first.gemma_weight


def test_topk_op_builds_the_config_the_implementation_reads(monkeypatch):
    topk_mod = pytest.importorskip("sglang.srt.layers.moe.topk")
    seen = {}

    def fake_call_op(name, obj, hidden, logits):
        seen["cfg"] = (obj.topk_config.top_k, obj.topk_config.renormalize)
        return SimpleNamespace(topk_weights=torch.ones(2, 3), topk_ids=torch.zeros(2, 3, dtype=torch.int32))

    monkeypatch.setattr(compile_ops, "call_op", fake_call_op)
    w, ids = torch.ops.sglang_fl.topk_softmax(torch.zeros(2, 8), torch.zeros(2, 16), 3, True)
    assert seen["cfg"] == (3, True) and w.shape == ids.shape == (2, 3)
    assert topk_mod is not None


# --------------------------------------------------------------- bridge branches


@pytest.fixture
def compiling(monkeypatch):
    state = {"on": True}
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: state["on"])
    return state


def test_gemma_bridge_uses_the_op_only_while_compiling(compiling, monkeypatch):
    from sglang_fl.dispatch.bridge import gemma_rms_norm as bridge

    routed = []
    monkeypatch.setattr(compile_ops, "compiled_gemma_rms_norm", lambda m, x, r: routed.append("op") or x)
    monkeypatch.setattr(bridge, "call_op", lambda *a, **k: routed.append("call_op") or a[2])
    module, x = SimpleNamespace(), torch.zeros(2, 4)

    bridge.gemma_rms_norm_bridge(module, x)
    compiling["on"] = False
    bridge.gemma_rms_norm_bridge(module, x)
    assert routed == ["op", "call_op"]


def test_silu_and_topk_bridges_use_the_ops_while_compiling(compiling, monkeypatch):
    from sglang_fl.dispatch.bridge import silu_and_mul as silu_bridge
    from sglang_fl.dispatch.bridge import topk as topk_bridge

    monkeypatch.setattr(compile_ops, "compiled_silu_and_mul", lambda x: "silu op")
    monkeypatch.setattr(compile_ops, "compiled_topk", lambda m, h, r: "topk op")
    monkeypatch.setattr(silu_bridge, "call_op", lambda *a, **k: "silu call_op")
    monkeypatch.setattr(topk_bridge, "call_op", lambda *a, **k: "topk call_op")
    x = torch.zeros(2, 4)

    assert silu_bridge.silu_and_mul_bridge(None, x) == "silu op"
    assert topk_bridge.topk_bridge(None, x, x) == "topk op"
    # a padded-token mask or expert-location dispatch is not covered by the op
    assert topk_bridge.topk_bridge(None, x, x, num_token_non_padded=x) == "topk call_op"
    compiling["on"] = False
    assert silu_bridge.silu_and_mul_bridge(None, x) == "silu call_op"


def test_mrotary_bridge_traces_the_native_forward(compiling, monkeypatch):
    from sglang_fl.dispatch.bridge import mrotary_embedding as bridge

    monkeypatch.setattr(bridge, "call_op", lambda *a, **k: "dispatched")
    module = SimpleNamespace(forward_native=lambda p, q, k: "native")
    assert bridge.mrotary_embedding_bridge(module, 1, 2, 3) == "native"
    compiling["on"] = False
    assert bridge.mrotary_embedding_bridge(module, 1, 2, 3) == "dispatched"


# ------------------------------------------------------------------------ policy


def test_policy_does_not_read_the_context_var_without_an_override():
    from sglang_fl.dispatch.policy import PREFER_VENDOR, PolicyManager, SelectionPolicy

    manager = PolicyManager()

    class Boom:
        def get(self):
            raise AssertionError("ContextVar.get cannot be traced by torch.compile")

    real_var = manager._policy_var
    manager._policy_var = Boom()
    manager.get_policy()  # no override active: must not touch the ContextVar
    manager._policy_var = real_var

    override = SelectionPolicy(prefer=PREFER_VENDOR)
    with manager.create_policy_context(override):
        assert manager._active_contexts == 1
        assert manager.get_policy() is override
    assert manager._active_contexts == 0
