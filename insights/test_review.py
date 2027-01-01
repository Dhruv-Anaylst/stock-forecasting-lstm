"""Independent checks of the comparison and its boundary cases."""

import unittest

from . import review


class ReviewTests(unittest.TestCase):
    def test_delete_one(self):
        full, other = review.differences(review.read(review.SOURCE))
        self.assertAlmostEqual(full, -0.00839834, places=6)
        self.assertEqual(sum(v > 0 for v in other.values()), 2)
        self.assertAlmostEqual(sum(other.values()) / len(other), full)

    def test_reject_unpaired_rows(self):
        rows = review.read(review.SOURCE)
        with self.assertRaises(ValueError):
            review.differences(rows[1:])
        with self.assertRaises(ValueError):
            review.differences(rows + rows[:1])
