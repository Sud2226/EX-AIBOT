from __future__ import annotations

import pytest
import torch

from novarq.architecture import build_model, count_parameters
from novarq.architecture.memory import memory_bound_ok
from novarq.config import AdaptiveComputeConfig, ModelConfig
from novarq.errors import ConfigError
from tests.conftest import tiny_model_config

ARCHS = ["baseline", "memory", "rim"]


@pytest.mark.parametrize("arch", ARCHS)
def test_forward_shapes_and_loss(arch: str) -> None:
    m = build_model(tiny_model_config(arch))
    x = torch.randint(0, 400, (3, 150))  # not a multiple of segment_len
    out = m(x, labels=x)
    assert out.logits.shape == (3, 150, 400)
    assert out.loss is not None and torch.isfinite(out.loss)
    assert (out.memory is None) == (arch == "baseline")


@pytest.mark.parametrize("arch", ARCHS)
def test_causality_future_tokens_do_not_change_past(arch: str) -> None:
    m = build_model(tiny_model_config(arch)).eval()
    x = torch.randint(0, 400, (2, 192))
    y = x.clone()
    cut = 100  # inside segment 1
    y[:, cut:] = torch.randint(0, 400, (2, 192 - cut))
    with torch.no_grad():
        a, b = m(x).logits, m(y).logits
    assert torch.allclose(a[:, :cut], b[:, :cut], atol=1e-6)
    assert not torch.allclose(a[:, cut:], b[:, cut:])


def test_rim_with_act_is_causal() -> None:
    cfg = tiny_model_config("rim", adaptive_compute=AdaptiveComputeConfig(enabled=True, max_iters=3))
    m = build_model(cfg).eval()
    x = torch.randint(0, 400, (2, 128))
    y = x.clone()
    y[:, 70:] = 7
    with torch.no_grad():
        assert torch.allclose(m(x).logits[:, :70], m(y).logits[:, :70], atol=1e-6)


@pytest.mark.parametrize("arch", ["memory", "rim"])
def test_memory_carries_information_across_segments(arch: str) -> None:
    m = build_model(tiny_model_config(arch)).eval()
    x = torch.randint(0, 400, (1, 128))
    y = x.clone()
    y[:, :64] = torch.randint(0, 400, (1, 64))  # change only segment 0
    with torch.no_grad():
        a, b = m(x).logits, m(y).logits
    assert not torch.allclose(a[:, 64:], b[:, 64:]), "segment 1 must depend on segment 0 via memory"


def test_baseline_has_no_cross_segment_information() -> None:
    m = build_model(tiny_model_config("baseline")).eval()
    x = torch.randint(0, 400, (1, 128))
    y = x.clone()
    y[:, :64] = torch.randint(0, 400, (1, 64))
    with torch.no_grad():
        assert torch.allclose(m(x).logits[:, 64:], m(y).logits[:, 64:], atol=1e-6)


@pytest.mark.parametrize("arch", ["memory", "rim"])
def test_no_memory_leak_between_batch_rows(arch: str) -> None:
    m = build_model(tiny_model_config(arch)).eval()
    x = torch.randint(0, 400, (2, 192))
    y = x.clone()
    y[0] = torch.randint(0, 400, (192,))
    with torch.no_grad():
        assert torch.allclose(m(x).logits[1], m(y).logits[1], atol=1e-5)


def test_memory_reset_restores_initial_state_and_isolates_documents() -> None:
    m = build_model(tiny_model_config("rim")).eval()
    x = torch.randint(0, 400, (2, 128))
    with torch.no_grad():
        st = m(x).memory
        assert st is not None and int(st.segments_seen[0]) == 2
        reset = m.reset_memory(st, torch.tensor([True, False]))
        init = m.initial_memory(2)
        assert init is not None
        assert torch.equal(reset.slots[0], init.slots[0])
        assert torch.equal(reset.slots[1], st.slots[1])
        assert int(reset.segments_seen[0]) == 0
        # a new document after reset behaves exactly like a fresh document
        doc = torch.randint(0, 400, (2, 64))
        a = m(doc, memory=reset).logits[0]
        b = m(doc[:1]).logits[0]
        assert torch.allclose(a, b, atol=1e-5)


def test_streaming_equals_full_forward() -> None:
    m = build_model(tiny_model_config("memory")).eval()
    x = torch.randint(0, 400, (2, 192))
    with torch.no_grad():
        full = m(x).logits
        st = m.initial_memory(2)
        parts = []
        for s in range(0, 192, 64):
            o = m(x[:, s : s + 64], memory=st)
            st = o.memory
            parts.append(o.logits)
    assert torch.allclose(torch.cat(parts, 1), full, atol=1e-5)


def test_memory_is_bounded_over_many_segments() -> None:
    m = build_model(tiny_model_config("rim")).eval()
    x = torch.randint(0, 400, (2, 64 * 30))
    with torch.no_grad():
        st = m(x).memory
    assert st is not None and memory_bound_ok(st)
    assert st.slots.shape == (2, 4, 32)  # capacity fixed, no growth


def test_padding_does_not_write_memory() -> None:
    m = build_model(tiny_model_config("rim")).eval()
    x = torch.randint(0, 400, (1, 128))
    valid = torch.ones(1, 128, dtype=torch.bool)
    valid[:, 64:] = False
    with torch.no_grad():
        st_full = m(x[:, :64]).memory
        st_pad = m(x, valid_mask=valid).memory
    assert st_full is not None and st_pad is not None
    assert torch.allclose(st_full.slots, st_pad.slots, atol=1e-6)
    assert int(st_pad.segments_seen[0]) == 1


@pytest.mark.parametrize("arch", ARCHS)
def test_gradients_finite_and_reach_memory(arch: str) -> None:
    m = build_model(tiny_model_config(arch))
    x = torch.randint(0, 400, (2, 192))
    m(x, labels=x).loss.backward()  # type: ignore[union-attr]
    for name, p in m.named_parameters():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name
    if arch != "baseline":
        assert m.memory is not None
        assert m.memory.write_gate.weight.grad.abs().sum() > 0  # type: ignore[union-attr]
        assert m.memory.init_slots.grad.abs().sum() > 0  # type: ignore[union-attr]


def test_act_iterations_respect_bounds() -> None:
    cfg = tiny_model_config("rim", adaptive_compute=AdaptiveComputeConfig(enabled=True, min_iters=2, max_iters=3))
    m = build_model(cfg).eval()
    with torch.no_grad():
        out = m(torch.randint(0, 400, (2, 64)), labels=torch.randint(0, 400, (2, 64)))
    assert 2.0 <= out.stats["act_mean_iters"] <= 3.0
    assert out.stats["act_max_iters"] <= 3.0
    m.act_max_iters_override = 2  # inference-time limit
    with torch.no_grad():
        out2 = m(torch.randint(0, 400, (2, 64)))
    assert out2.stats["act_max_iters"] <= 2.0


def test_invalid_inputs_raise() -> None:
    m = build_model(tiny_model_config("rim"))
    with pytest.raises(ValueError):
        m(torch.randint(0, 400, (10,)))
    with pytest.raises(ValueError):
        m(torch.full((1, 5), 400))
    with pytest.raises(ValueError):
        m(torch.zeros(1, 0, dtype=torch.long))
    with pytest.raises(ValueError):
        m(torch.zeros(2, 5, dtype=torch.long), memory=m.initial_memory(3))


def test_config_validation() -> None:
    with pytest.raises(ConfigError):
        ModelConfig(d_model=100, n_heads=3).validate()
    with pytest.raises(ConfigError):
        ModelConfig(architecture="baseline", adaptive_compute=AdaptiveComputeConfig(enabled=True)).validate()
    with pytest.raises(ConfigError):
        AdaptiveComputeConfig(min_iters=3, max_iters=2).validate()


def test_parameter_matching_of_principal_comparison() -> None:
    """Model A (5 layers) vs Model B/C (4 layers + memory) must be within 5% parameters."""
    a = count_parameters(ModelConfig(architecture="baseline", n_layers=5))
    b = count_parameters(ModelConfig(architecture="memory", n_layers=4))
    c = count_parameters(ModelConfig(architecture="rim", n_layers=4))
    for n in (b, c):
        assert abs(n - a) / a < 0.05
