"""Compatibility tests: run in the actual AFR repository and environment."""
import unittest
import torch
from afr_decomp import weights as W


class OfficialCompatibilityTests(unittest.TestCase):
    def test_official_path(self):
        from losses import get_exp_weights
        from utils.supervised_utils import rebalance_weights, normalize_weights

        devices = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])
        for device in devices:
            with self.subTest(device=device):
                groups = torch.repeat_interleave(torch.arange(4), torch.tensor([700, 50, 198, 11])).to(device)
                targets = groups // 2
                logits = torch.stack([torch.linspace(-10, 10, len(groups)), torch.linspace(7, -7, len(groups))], dim=1).to(device)
                original_logits, original_targets = logits.clone(), targets.clone()
                for gamma in (0.0, 6.0, 20.0):
                    raw = get_exp_weights(logits.detach(), targets, gamma)
                    expected = normalize_weights(rebalance_weights(raw, targets))
                    actual = W.afr_weights(logits, targets, gamma)
                    self.assertTrue(torch.equal(actual, expected))
                    self.assertEqual(actual.dtype, torch.float32)
                    self.assertEqual(actual.device, logits.device)
                    self.assertTrue(torch.isfinite(actual).all())
                    self.assertLessEqual(abs(actual.double().sum().item() - 1), W.MASS_ATOL)
                cb = W.official_class_balance_weights(logits, targets)
                self.assertTrue(torch.equal(cb, W.afr_weights(logits, targets, 0.0)))
                W.validate_class_balance(cb, targets)
                p = W.make_permutation(groups, 10)
                for result in (W.wg_weights(cb, groups), W.wgs_weights(cb, groups, p), W.wh_weights(cb, cb, groups)):
                    torch.testing.assert_close(result, cb.double().cpu(), atol=1e-12, rtol=0)
                    converted = W.to_training_weights(result, cb)
                    self.assertTrue(torch.equal(converted, cb))
                    self.assertEqual(converted.device, logits.device)
                self.assertTrue(torch.equal(original_logits, logits))
                self.assertTrue(torch.equal(original_targets, targets))
                with self.assertRaises(ValueError):
                    W.afr_weights(logits, targets, 200.0)


if __name__ == '__main__':
    unittest.main()
