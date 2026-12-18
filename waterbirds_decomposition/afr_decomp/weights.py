"""Weight decomposition for controlled AFR experiments."""

import hashlib
import json
import math
from pathlib import Path

import torch

MASS_ATOL = 1e-6
RELATIONAL_ATOL = 1e-12
INTEGER_DTYPES = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)


def _float64(x):
    return torch.as_tensor(x).detach().to(
        device="cpu", dtype=torch.float64
    ).clone()


def _ids(x):
    x = torch.as_tensor(x).detach().cpu()

    if x.ndim != 1 or x.numel() == 0:
        raise ValueError("Expected nonempty 1-D labels")

    if x.dtype not in INTEGER_DTYPES:
        raise ValueError("Expected integer labels or indices")

    return x


def _validate_weights(weights):
    w = _float64(weights)

    if w.ndim != 1 or w.numel() == 0:
        raise ValueError("Expected nonempty 1-D weights")

    if not torch.isfinite(w).all():
        raise ValueError("Nonfinite weights")

    if (w < 0).any():
        raise ValueError("Negative weights")

    if abs(w.sum().item() - 1.0) > MASS_ATOL:
        raise ValueError("Weights must sum to one")

    return w


def _aligned(weights, groups):
    w = _validate_weights(weights)
    g = _ids(groups)

    if w.shape != g.shape:
        raise ValueError("Weights and groups must align")

    return w, g


@torch.no_grad()
def afr_weights(logits, targets, gamma, rebalance=True):
    """Preserve the official AFR implementation and dtype."""
    from losses import get_exp_weights
    from utils.supervised_utils import (
        rebalance_weights,
        normalize_weights,
    )

    if not math.isfinite(float(gamma)) or not 0 <= float(gamma) <= 20:
        raise ValueError("Gamma must be in the protocol range [0, 20]")

    w = get_exp_weights(logits.detach(), targets, gamma)

    if rebalance:
        w = rebalance_weights(w, targets)

    return normalize_weights(w)


def class_balance_weights(targets):
    """Independent float64 reference ONLY; not the training CB condition."""
    y = _ids(targets)
    classes = torch.unique(y)

    w = torch.zeros(len(y), dtype=torch.float64)

    for c in classes:
        mask = y == c
        w[mask] = 1.0 / (
            len(classes) * mask.sum().item()
        )

    return w


def official_class_balance_weights(logits, targets):
    """Training CB: use the exact official gamma-zero route."""
    return afr_weights(logits, targets, gamma=0.0, rebalance=True)


def to_training_weights(weights, like):
    """Convert custom weights without renormalizing the official mass."""
    w = _validate_weights(weights)
    if not isinstance(like, torch.Tensor) or like.dtype != torch.float32:
        raise ValueError("Expected official float32 reference tensor")
    if w.shape != like.shape:
        raise ValueError("Weights and reference must align")
    result = w.to(dtype=like.dtype, device=like.device)
    _validate_weights(result)
    return result


def validate_waterbirds_layout(targets, groups):
    """Require four nonempty groups, two classes, two nested groups each."""
    y, g = _ids(targets), _ids(groups)
    if y.shape != g.shape or torch.unique(g).tolist() != [0, 1, 2, 3]:
        raise ValueError("Expected aligned targets and all four groups")
    if torch.unique(y).tolist() != [0, 1]:
        raise ValueError("Expected both Waterbirds classes")
    owners = []
    for group in torch.unique(g):
        classes = torch.unique(y[g == group])
        if classes.numel() != 1:
            raise ValueError("Group spans multiple classes")
        owners.append(int(classes.item()))
    if sorted(owners) != [0, 0, 1, 1]:
        raise ValueError("Expected two groups per class")


def validate_class_balance(weights, targets):
    """Verify official CB against the independent mathematical reference."""
    w = _validate_weights(weights)
    expected = class_balance_weights(targets)
    if w.shape != expected.shape or not torch.allclose(
        w, expected, atol=0.0, rtol=MASS_ATOL
    ):
        raise ValueError("Expected class-balanced weights")


def wg_weights(afr, groups):
    """Preserve AFR group mass; uniform within groups."""
    w, g = _aligned(afr, groups)
    result = torch.zeros_like(w)

    for group in torch.unique(g):
        mask = g == group
        result[mask] = w[mask].sum() / mask.sum()

    return result


def wh_weights(afr, cb, groups):
    """Preserve CB group mass and AFR within-group ratios."""
    w, g = _aligned(afr, groups)
    cb, _ = _aligned(cb, groups)

    result = torch.zeros_like(w)

    for group in torch.unique(g):
        mask = g == group

        afr_mass = w[mask].sum()
        cb_mass = cb[mask].sum()

        if afr_mass <= 0:
            raise ValueError("Zero AFR group mass")

        result[mask] = (
            w[mask] / afr_mass
        ) * cb_mass

    return result


def make_permutation(groups, perm_seed):
    """Generate within-group source indices."""
    g = _ids(groups)

    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(perm_seed))

    indices = torch.arange(len(g))

    for group in torch.unique(g):
        idx = torch.where(g == group)[0]

        order = torch.randperm(
            len(idx), generator=generator
        )

        indices[idx] = idx[order]

    return indices


def wgs_weights(afr, groups, permutation):
    """Shuffle weights without changing group mass."""
    w, g = _aligned(afr, groups)

    perm = _ids(permutation).to(dtype=torch.long)

    if perm.shape != g.shape:
        raise ValueError("Invalid permutation shape")

    expected = torch.arange(len(g))

    if not torch.equal(torch.sort(perm).values, expected):
        raise ValueError("Invalid permutation indices")

    if not torch.equal(g[perm], g):
        raise ValueError("Permutation crosses groups")

    return w[perm].clone()


def oracle_weights(groups):
    """Assign mass 0.25 to each Waterbirds group."""
    g = _ids(groups)
    unique_groups = torch.unique(g)

    if unique_groups.tolist() != [0, 1, 2, 3]:
        raise ValueError("Expected all four Waterbirds groups")

    w = torch.zeros(len(g), dtype=torch.float64)

    for group in unique_groups:
        mask = g == group
        w[mask] = 0.25 / mask.sum().item()

    return w


def ess(weights):
    """Effective sample size, including unnormalized subsets."""
    w = _float64(weights)

    if w.ndim != 1 or w.numel() == 0:
        raise ValueError("Expected nonempty 1-D weights")

    if not torch.isfinite(w).all() or (w < 0).any():
        raise ValueError("Invalid weights")

    denominator = w.square().sum()

    if denominator <= 0:
        raise ValueError("ESS undefined for zero mass")

    return (
        w.sum().square() / denominator
    ).item()


def group_mass(weights, groups):
    """Total weight assigned to each group."""
    w, g = _aligned(weights, groups)

    return {
        int(group.item()): w[g == group].sum().item()
        for group in torch.unique(g)
    }


def class_mass(weights, targets):
    """Total weight assigned to each class."""
    return group_mass(weights, targets)


def sample_order_fingerprint(targets, groups, cache_sha256):
    """Bind positional indices to ordered labels, groups and cache bytes."""
    y, g = _ids(targets), _ids(groups)
    if y.shape != g.shape:
        raise ValueError("Targets and groups must align")
    if not isinstance(cache_sha256, str) or len(cache_sha256) != 64:
        raise ValueError("Expected SHA256 hex digest of cache file")
    try:
        cache_bytes = bytes.fromhex(cache_sha256)
    except ValueError as exc:
        raise ValueError("Invalid cache SHA256") from exc
    h = hashlib.sha256(cache_bytes)
    for name, tensor in (("targets", y), ("groups", g)):
        header = json.dumps([name, str(tensor.dtype), list(tensor.shape)])
        h.update(header.encode("utf-8"))
        h.update(tensor.contiguous().numpy().tobytes())
    return h.hexdigest()


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_or_create_permutation(path, targets, groups, cache_sha256, perm_seed):
    """Reuse exact saved indices; reject mismatches rather than overwrite."""
    path = Path(path)
    fingerprint = sample_order_fingerprint(targets, groups, cache_sha256)
    g = _ids(groups)
    seed = int(perm_seed)
    if path.exists():
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("fingerprint") != fingerprint or record.get("perm_seed") != seed:
            raise ValueError("Saved permutation fingerprint or seed mismatch")
        indices = _ids(record["indices"]).to(dtype=torch.long)
    else:
        indices = make_permutation(g, seed)
        record = {"fingerprint": fingerprint, "perm_seed": seed,
                  "torch_version": str(torch.__version__), "indices": indices.tolist()}
        path.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive creation prevents accidental overwrites.
        with path.open("x", encoding="utf-8") as handle:
            json.dump(record, handle)
    if (indices.shape != g.shape or
        not torch.equal(torch.sort(indices).values, torch.arange(len(g))) or
        not torch.equal(g[indices], g)):
        raise ValueError("Invalid saved permutation")
    return indices


def total_variation(weights_a, weights_b):
    """True TV distance; normalize diagnostic copies only, never training weights."""
    a, b = _validate_weights(weights_a), _validate_weights(weights_b)
    if a.shape != b.shape:
        raise ValueError("Weight vectors must align")
    return (0.5 * (a / a.sum() - b / b.sum()).abs().sum()).item()


def group_ess_ratio(weights, groups):
    """Per-group ESS divided by group size; 1 means uniform."""
    w, g = _aligned(weights, groups)
    return {int(group.item()): ess(w[g == group]) / int((g == group).sum())
            for group in torch.unique(g)}
