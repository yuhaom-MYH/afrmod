"""Class-level redistribution (WC) for the AFR decomposition study.

EXPLORATORY CONDITION. WC was introduced after the primary results were
observed. It is not part of the preregistered protocol (commit f9e1282) or its
addendum, and must be reported as exploratory.

Definition, for every sample i of class c:

    w_WC(i) = (sum of original AFR weights over class c) / |{j : y_j = c}|

WC preserves AFR's class-level mass and is uniform within each class.

Intended (exploratory) decomposition:

    WC  - CB : class-level redistribution
    WG  - WC : within-class, between-group redistribution
    AFR - WG : within-group, sample-specific weighting

Numerical conventions (same as the protocol addendum):

* The official AFR weights are never modified or renormalized.
* WC is computed in float64 from a float64 copy of the official weights,
  without renormalizing that copy.
* The result is cast back to the training dtype and device without
  renormalization.
"""

import torch

# Absolute unit-mass tolerance for weights derived from float32 AFR weights.
UNIT_MASS_ATOL_FROM_F32 = 1e-6


def _labels(x, name="labels"):
    """Detached 1-D integer label tensor on the CPU."""
    t = torch.as_tensor(x).detach().cpu()

    if t.ndim != 1 or t.numel() == 0:
        raise ValueError(f"Expected nonempty 1-D {name}")

    if t.is_floating_point() or t.is_complex() or t.dtype == torch.bool:
        raise TypeError(f"Expected integer {name}, got {t.dtype}")

    return t


def _source_float64(weights):
    """Float64 CPU copy of nonnegative, finite source weights summing to ~1.

    The copy is never renormalized. A new tensor is always returned, so the
    caller's tensor cannot be modified through it.
    """
    w = torch.as_tensor(weights).detach().to(
        device="cpu", dtype=torch.float64, copy=True
    )

    if w.ndim != 1 or w.numel() == 0:
        raise ValueError("Expected nonempty 1-D weights")

    if not torch.isfinite(w).all():
        raise ValueError("Nonfinite weights")

    if (w < 0).any():
        raise ValueError("Negative weights")

    if abs(w.sum().item() - 1.0) > UNIT_MASS_ATOL_FROM_F32:
        raise ValueError("Source weights must sum to one")

    return w


def wc_weights(afr, targets):
    """Preserve AFR class mass; uniform weights within each class.

    Args:
        afr: official AFR training weights (any dtype or device), aligned
            with ``targets``.
        targets: integer class labels, same length and order as ``afr``.

    Returns:
        float64 CPU tensor. Group labels are deliberately not used.
    """
    w = _source_float64(afr)
    y = _labels(targets, "targets")

    if w.shape != y.shape:
        raise ValueError("Weights and targets must align")

    result = torch.zeros_like(w)

    for c in torch.unique(y):
        mask = y == c
        result[mask] = w[mask].sum() / mask.sum()

    return result


def class_mass(weights, targets):
    """Float64 total weight per class (no normalization)."""
    w = torch.as_tensor(weights).detach().to(
        device="cpu", dtype=torch.float64
    )
    y = _labels(targets, "targets")

    if w.shape != y.shape:
        raise ValueError("Weights and targets must align")

    return {
        int(c.item()): w[y == c].sum().item()
        for c in torch.unique(y)
    }


def check_groups_nested_in_classes(groups, targets):
    """Raise if any group contains samples from more than one class.

    The class-level decomposition (and gamma-zero equivalence) assumes
    that each group lies inside a single class.
    """
    g = _labels(groups, "groups")
    y = _labels(targets, "targets")

    if g.shape != y.shape:
        raise ValueError("Groups and targets must align")

    for group in torch.unique(g):
        classes = torch.unique(y[g == group])

        if classes.numel() != 1:
            raise ValueError(
                f"Group {int(group.item())} spans classes "
                f"{classes.tolist()}"
            )


def to_training_dtype(weights64, like):
    """Cast float64 weights to the dtype and device of ``like``.

    No renormalization is applied after the cast.
    """
    w = weights64.to(dtype=like.dtype, device=like.device)

    total = w.detach().double().sum().item()

    if abs(total - 1.0) > UNIT_MASS_ATOL_FROM_F32:
        raise ValueError(f"Training weights sum to {total!r}")

    return w


def tv_distance(a, b):
    """Total variation distance between normalized float64 copies.

    Copies are normalized only for this diagnostic; inputs are unchanged.
    """
    p = torch.as_tensor(a).detach().to(device="cpu", dtype=torch.float64)
    q = torch.as_tensor(b).detach().to(device="cpu", dtype=torch.float64)

    if p.shape != q.shape:
        raise ValueError("Weight vectors must align")

    p = p / p.sum()
    q = q / q.sum()

    return 0.5 * (p - q).abs().sum().item()
