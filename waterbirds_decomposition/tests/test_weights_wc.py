"""Unit tests for the exploratory WC condition.

Run from the repository root (the official modules are imported by name):

    python -m pytest tests/test_weights_wc.py -v

AFR and Class Balance weights are produced with the official functions
(losses.get_exp_weights, utils.supervised_utils.rebalance_weights and
normalize_weights), exactly as train_embeddings.py does.
"""

import inspect

import pytest
import torch

from losses import get_exp_weights
from utils.supervised_utils import normalize_weights, rebalance_weights

from afr_decomp.weights import wg_weights
from afr_decomp.weights_wc import (
    UNIT_MASS_ATOL_FROM_F32,
    check_groups_nested_in_classes,
    class_mass,
    tv_distance,
    to_training_dtype,
    wc_weights,
)

REL_ATOL = 1e-12          # float64 relational invariants
GAMMAS = [0.0, 2.0, 5.0, 6.0, 6.5, 7.0, 9.0, 20.0]

# Waterbirds D_RW group sizes from the fixed seed-21 split.
GROUP_COUNTS = (724, 31, 10, 194)


def _synthetic(seed=0, device="cpu"):
    gen = torch.Generator().manual_seed(seed)
    groups = torch.cat([
        torch.full((n,), g, dtype=torch.long)
        for g, n in enumerate(GROUP_COUNTS)
    ])
    order = torch.randperm(len(groups), generator=gen)
    groups = groups[order]
    targets = groups // 2
    logits = (3.0 * torch.randn(len(groups), 2, generator=gen)).float()
    return logits.to(device), targets.to(device), groups.to(device)


def _official_afr(logits, targets, gamma):
    """Inline copy of train_embeddings.py lines 50-54."""
    w = get_exp_weights(logits.detach(), targets, gamma=gamma)
    w = rebalance_weights(w, targets)
    return normalize_weights(w)


@pytest.fixture(params=[0, 1, 2])
def data(request):
    return _synthetic(seed=request.param)


@pytest.mark.parametrize("gamma", GAMMAS)
def test_class_mass_preserved(data, gamma):
    logits, y, _ = data
    afr32 = _official_afr(logits, y, gamma)
    src = afr32.double().cpu()

    wc = wc_weights(src, y)
    m_src = class_mass(src, y)
    m_wc = class_mass(wc, y)

    assert m_src.keys() == m_wc.keys()
    for c in m_src:
        assert abs(m_wc[c] - m_src[c]) <= REL_ATOL


@pytest.mark.parametrize("gamma", GAMMAS)
def test_uniform_within_class(data, gamma):
    logits, y, _ = data
    wc = wc_weights(_official_afr(logits, y, gamma).double().cpu(), y)

    for c in torch.unique(y.cpu()):
        values = wc[y.cpu() == c]
        assert torch.equal(values, values[:1].expand_as(values))


@pytest.mark.parametrize("gamma", GAMMAS)
def test_nonnegative_finite_and_total_mass(data, gamma):
    logits, y, _ = data
    src = _official_afr(logits, y, gamma).double().cpu()
    wc = wc_weights(src, y)

    assert wc.dtype == torch.float64 and wc.device.type == "cpu"
    assert torch.isfinite(wc).all()
    assert (wc >= 0).all()
    assert abs(wc.sum().item() - src.sum().item()) <= REL_ATOL
    assert abs(wc.sum().item() - 1.0) <= UNIT_MASS_ATOL_FROM_F32


@pytest.mark.parametrize("gamma", [0.0, 6.0, 9.0])
def test_sample_alignment_equivariance(data, gamma):
    """Reordering samples reorders WC identically."""
    logits, y, _ = data
    src = _official_afr(logits, y, gamma).double().cpu()
    y_cpu = y.cpu()

    perm = torch.randperm(len(y_cpu), generator=torch.Generator().manual_seed(7))
    wc = wc_weights(src, y_cpu)
    wc_perm = wc_weights(src[perm], y_cpu[perm])

    assert torch.allclose(wc_perm, wc[perm], rtol=0, atol=REL_ATOL)


def test_alignment_errors():
    w = torch.full((4,), 0.25, dtype=torch.float64)

    with pytest.raises(ValueError):
        wc_weights(w, torch.tensor([0, 1, 1]))

    with pytest.raises(TypeError):
        wc_weights(w, torch.tensor([0.0, 1.0, 1.0, 0.0]))

    with pytest.raises(ValueError):
        wc_weights(torch.tensor([0.5, 0.5, float("nan"), 0.0]),
                   torch.tensor([0, 1, 1, 0]))

    with pytest.raises(ValueError):
        wc_weights(torch.tensor([0.6, 0.6, -0.2, 0.0], dtype=torch.float64),
                   torch.tensor([0, 1, 1, 0]))


def test_gamma_zero_equals_class_balance_bitwise(data):
    """At gamma=0, WC cast to float32 is bitwise identical to official CB."""
    logits, y, _ = data
    cb32 = _official_afr(logits, y, 0.0)
    afr0 = _official_afr(logits, y, 0.0)

    wc32 = to_training_dtype(wc_weights(afr0.double().cpu(), y), like=cb32)

    assert wc32.dtype == cb32.dtype and wc32.device == cb32.device
    assert torch.equal(wc32, cb32)


@pytest.mark.parametrize("gamma", GAMMAS)
def test_wc_and_wg_preserve_same_class_masses(data, gamma):
    logits, y, g = data
    src = _official_afr(logits, y, gamma).double().cpu()

    wc = wc_weights(src, y)
    wg = torch.as_tensor(wg_weights(src, g.cpu())).double().cpu()

    m_wc, m_wg = class_mass(wc, y), class_mass(wg, y)
    for c in m_wc:
        assert abs(m_wc[c] - m_wg[c]) <= REL_ATOL


@pytest.mark.parametrize("gamma", [2.0, 6.0, 9.0])
def test_wc_is_class_coarsening_of_wg(data, gamma):
    """Collapsing WG to class level gives WC, so the three steps nest."""
    logits, y, g = data
    src = _official_afr(logits, y, gamma).double().cpu()
    wg = torch.as_tensor(wg_weights(src, g.cpu())).double().cpu()

    assert torch.allclose(wc_weights(wg, y), wc_weights(src, y),
                          rtol=0, atol=REL_ATOL)


@pytest.mark.parametrize("gamma", [0.0, 6.0, 20.0])
def test_to_training_dtype_no_renormalization(data, gamma):
    logits, y, _ = data
    afr32 = _official_afr(logits, y, gamma)
    wc64 = wc_weights(afr32.double().cpu(), y)

    wc32 = to_training_dtype(wc64, like=afr32)

    assert wc32.dtype == afr32.dtype
    assert wc32.device == afr32.device
    assert torch.equal(wc32.cpu(), wc64.to(torch.float32))
    assert abs(wc32.double().sum().item() - 1.0) <= UNIT_MASS_ATOL_FROM_F32


def test_inputs_not_mutated(data):
    logits, y, g = data
    afr32 = _official_afr(logits, y, 6.0)
    afr_before, y_before = afr32.clone(), y.clone()

    src = afr32.double().cpu()
    src_before = src.clone()

    wc = wc_weights(src, y)
    wc[:] = 0.0   # writing to the result must not reach the inputs

    assert torch.equal(afr32, afr_before)
    assert torch.equal(src, src_before)
    assert torch.equal(y, y_before)


def test_official_afr_weights_unchanged_by_wc(data):
    """Computing WC leaves the official AFR training tensor bit-identical."""
    logits, y, _ = data
    afr32 = _official_afr(logits, y, 6.0)
    reference = _official_afr(logits, y, 6.0)

    _ = wc_weights(afr32, y)

    assert torch.equal(afr32, reference)


def test_wc_does_not_use_groups():
    params = list(inspect.signature(wc_weights).parameters)
    assert params == ["afr", "targets"]


def test_groups_nested_in_classes(data):
    _, y, g = data
    check_groups_nested_in_classes(g, y)

    bad_groups = g.clone().cpu()
    bad_groups[(y.cpu() == 1).nonzero()[0]] = 0   # one class-1 sample in group 0
    with pytest.raises(ValueError):
        check_groups_nested_in_classes(bad_groups, y)


def test_tv_distance_basic():
    a = torch.tensor([0.5, 0.5, 0.0, 0.0], dtype=torch.float64)
    b = torch.tensor([0.0, 0.0, 0.5, 0.5], dtype=torch.float64)
    a_before = a.clone()

    assert tv_distance(a, a) == 0.0
    assert abs(tv_distance(a, b) - 1.0) <= REL_ATOL
    assert torch.equal(a, a_before)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_gamma_zero_bitwise_and_device():
    logits, y, _ = _synthetic(seed=3, device="cuda")
    cb32 = _official_afr(logits, y, 0.0)

    wc32 = to_training_dtype(wc_weights(cb32, y), like=cb32)

    assert wc32.device == cb32.device
    assert torch.equal(wc32, cb32)
