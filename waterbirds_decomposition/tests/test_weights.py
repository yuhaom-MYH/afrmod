"""CPU unit tests for decomposition, independent of official training helpers."""
import tempfile
import unittest
from pathlib import Path

import torch

from afr_decomp import weights as W


def fixture():
    groups = torch.repeat_interleave(torch.arange(4), torch.tensor([700, 50, 198, 11]))
    targets = groups // 2
    # Rounded float32 weights, as in the official normalization path.
    afr = torch.linspace(0.1, 2.0, len(groups), dtype=torch.float32)
    afr /= afr.sum()
    cb = W.class_balance_weights(targets).float()
    return afr, cb, targets, groups


class DecompositionTests(unittest.TestCase):
    def test_relational_invariants(self):
        afr, cb, targets, groups = fixture()
        a, b = afr.double(), cb.double()
        original_a, original_b = a.clone(), b.clone()
        W.validate_waterbirds_layout(targets, groups)
        W.validate_class_balance(b, targets)
        wg = W.wg_weights(a, groups)
        wh = W.wh_weights(a, b, groups)
        p = W.make_permutation(groups, 42)
        wgs = W.wgs_weights(a, groups, p)
        oracle = W.oracle_weights(groups)
        for result in (wg, wh, wgs, oracle):
            self.assertEqual(result.dtype, torch.float64)
            self.assertTrue((result >= 0).all())
            self.assertLessEqual(abs(result.sum().item() - 1), W.MASS_ATOL)
        for result, source in ((wg, a), (wh, b), (wgs, a)):
            torch.testing.assert_close(result.sum(), source.sum(), atol=1e-12, rtol=0)
        for group in range(4):
            m = groups == group
            for result, source in ((wg, a), (wh, b), (wgs, a)):
                torch.testing.assert_close(result[m].sum(), source[m].sum(), atol=1e-12, rtol=0)
            self.assertTrue(torch.equal(wg[m], wg[m][0].expand_as(wg[m])))
            torch.testing.assert_close(wh[m] / wh[m].sum(), a[m] / a[m].sum(), atol=1e-12, rtol=0)
            self.assertTrue(torch.equal(wgs[m].sort().values, a[m].sort().values))
            self.assertAlmostEqual(oracle[m].sum().item(), 0.25, places=12)
            self.assertAlmostEqual(W.group_ess_ratio(wgs, groups)[group], W.group_ess_ratio(a, groups)[group], places=12)
        self.assertAlmostEqual(W.ess(wgs) / len(a), W.ess(a) / len(a), places=12)
        self.assertTrue(torch.equal(a, original_a))
        self.assertTrue(torch.equal(b, original_b))
        self.assertGreater(W.total_variation(a, wgs), 0)
        self.assertGreater(W.total_variation(a, wg), 0)
        self.assertGreater(W.total_variation(wg, b), 0)
        self.assertEqual(W.total_variation(a, a), 0)

    def test_gamma_zero_structure(self):
        _, cb, targets, groups = fixture()
        p = W.make_permutation(groups, 1)
        for result in (W.wg_weights(cb, groups), W.wgs_weights(cb, groups, p), W.wh_weights(cb, cb, groups)):
            torch.testing.assert_close(result, cb.double(), atol=1e-12, rtol=0)
            self.assertTrue(torch.equal(W.to_training_weights(result, cb), cb))

    def test_permutation_identity_and_rng(self):
        afr, _, _, groups = fixture()
        old = torch.random.get_rng_state().clone()
        p = W.make_permutation(groups, 8)
        self.assertTrue(torch.equal(old, torch.random.get_rng_state()))
        self.assertTrue(torch.equal(p, W.make_permutation(groups, 8)))
        self.assertTrue(torch.equal(groups[p], groups))
        self.assertTrue(torch.equal(W.wgs_weights(afr, groups, torch.arange(len(groups))), afr.double()))
        with self.assertRaises(ValueError):
            W.wgs_weights(afr, groups, torch.arange(len(groups)).roll(1))
        with self.assertRaises(ValueError):
            W.wgs_weights(afr, groups, torch.arange(len(groups)).float())

    def test_saved_permutation_fingerprint(self):
        _, _, targets, groups = fixture()
        with tempfile.TemporaryDirectory() as d:
            cache = Path(d) / 'cache.pkl'
            cache.write_bytes(b'cache A')
            digest = W.file_sha256(cache)
            path = Path(d) / 'perm.json'
            p = W.load_or_create_permutation(path, targets, groups, digest, 7)
            self.assertTrue(torch.equal(p, W.load_or_create_permutation(path, targets, groups, digest, 7)))
            with self.assertRaises(ValueError):
                W.load_or_create_permutation(path, targets.roll(1), groups, digest, 7)
            with self.assertRaises(ValueError):
                W.load_or_create_permutation(path, targets, groups, digest, 8)
            cache.write_bytes(b'cache B')
            with self.assertRaises(ValueError):
                W.load_or_create_permutation(path, targets, groups, W.file_sha256(cache), 7)

    def test_defensive_checks(self):
        afr, cb, targets, groups = fixture()
        wrong = targets.clone()
        wrong[0] = 1
        with self.assertRaises(ValueError):
            W.validate_waterbirds_layout(wrong, groups)
        with self.assertRaises(ValueError):
            W.oracle_weights(groups[groups != 3])
        with self.assertRaises(ValueError):
            W.validate_class_balance(afr, targets)
        with self.assertRaises(ValueError):
            W.wg_weights(afr, groups.float())
        with self.assertRaises(ValueError):
            W.to_training_weights(afr, cb.double())
        result = W.to_training_weights(W.wg_weights(afr, groups), afr)
        self.assertEqual(result.dtype, afr.dtype)
        self.assertEqual(result.device, afr.device)


if __name__ == '__main__':
    unittest.main()
