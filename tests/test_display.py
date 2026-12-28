import unittest

from display_filter import confirmed


class DisplayTests(unittest.TestCase):
    def test_boundaries_and_short_runs(self):
        for n in range(1, 8):
            groups = [[(i * 4, 20, 1)] for i in range(n)]
            self.assertEqual(
                [confirmed(groups, j) for j in range(n)], groups if n >= 4 else [[]] * n
            )

    def test_split_after_jump_or_switch(self):
        groups = [[(50, 10, 1)]] * 4 + [[(200, 10, 1)]] * 3 + [[(200, 10, 2)]] * 4
        self.assertEqual(
            [len(confirmed(groups, i)) for i in range(11)], [1] * 4 + [0] * 3 + [1] * 4
        )
