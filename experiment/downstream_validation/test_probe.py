import importlib.util
from types import SimpleNamespace
import unittest

from .probe import distribution_difference


@unittest.skipUnless(importlib.util.find_spec("torch"), "Torch is not installed locally")
class PositionTests(unittest.TestCase):
    def compare(self, left, right):
        import torch

        tokenizer = SimpleNamespace(convert_ids_to_tokens=str)
        return distribution_difference(torch.tensor([left]), torch.tensor([right]), tokenizer)["positions"][0]

    def test_tied_scores_use_argmax_and_record_tie(self):
        row = self.compare([3., 3., 1.], [3., 3., 1.])
        self.assertEqual((row["full_top1"], row["cached_top1"]), (0, 0))
        self.assertEqual((row["full_tied_maxima"], row["cached_tied_maxima"]), (2, 2))
        self.assertEqual(row["full_top2_gap"], 0)

    def test_untied_scores_keep_actual_disagreement(self):
        row = self.compare([3., 2., 1.], [2., 3., 1.])
        self.assertEqual((row["full_top1"], row["cached_top1"]), (0, 1))
        self.assertEqual(row["cached_tied_maxima"], 1)


if __name__ == "__main__":
    unittest.main()
