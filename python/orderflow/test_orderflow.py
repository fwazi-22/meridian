"""Unit tests. Run with:  python test_orderflow.py"""
import unittest

import numpy as np

from orderflow_live import OrderFlow, Trade, count_gaps, find_nodes, value_area


def background(of: OrderFlow, start_ms: int, seconds: int, price: float, start_id: int = 0):
    """Feed many small two-sided trades so the absorption baseline warms up."""
    rng = np.random.default_rng(1)
    trades, i = [], start_id
    for s in range(seconds):
        for k in range(10):
            p = price + rng.integers(-3, 4) * of.bin
            trades.append(Trade(i, start_ms + s * 1000 + k * 50, float(p), 0.01, bool(rng.integers(0, 2))))
            i += 1
    of.add(trades)
    return i, start_ms + seconds * 1000


class ProfileTests(unittest.TestCase):
    def test_value_area_symmetric(self):
        vol = np.array([1, 2, 5, 10, 5, 2, 1], float)
        poc, lo, hi = value_area(vol, 0.70)
        self.assertEqual(poc, 3)
        enclosed = vol[lo:hi + 1].sum() / vol.sum()
        self.assertGreaterEqual(enclosed, 0.70)
        self.assertEqual((lo, hi), (2, 4))

    def test_hvn_bimodal(self):
        x = np.arange(100)
        vol = 100 * np.exp(-((x - 25) / 4) ** 2) + 80 * np.exp(-((x - 70) / 4) ** 2) + 1
        hvns, lvns = find_nodes(vol)
        peaks = [p for _, _, p in hvns]
        self.assertEqual(len(peaks), 2)
        self.assertTrue(abs(peaks[0] - 25) <= 1 and abs(peaks[1] - 70) <= 1)
        self.assertEqual(len(lvns), 1)
        self.assertTrue(30 < lvns[0] < 65)


class AbsorptionTests(unittest.TestCase):
    def make(self):
        return OrderFlow(bin_size=10, lookback_min=60, win_s=10, confirm_s=30, hold_bins=1, min_cells=50)

    def test_bid_absorption_detected_when_price_holds(self):
        of = self.make()
        i, t = background(of, 0, 120, 50_000)
        # heavy aggressive selling at 49,980 for one window; price does not break lower
        of.add([Trade(i + k, t + k * 10, 49_985.0, 0.5, True) for k in range(20)])
        i += 20
        i, t = background(of, t + 10_000, 60, 50_000, i)
        bids = [e for e in of.events if e["side"] == "bid" and e["bin"] == 4998]
        self.assertEqual(len(bids), 1)

    def test_no_absorption_when_price_breaks_through(self):
        of = self.make()
        i, t = background(of, 0, 120, 50_000)
        of.add([Trade(i + k, t + k * 10, 49_985.0, 0.5, True) for k in range(20)])
        i += 20
        # price then falls far below the level
        of.add([Trade(i + k, t + 10_000 + k * 500, 49_985.0 - 10 * k, 0.01, True) for k in range(40)])
        self.assertFalse([e for e in of.events if e["side"] == "bid" and e["bin"] == 4998])

    def test_no_look_ahead(self):
        of = self.make()
        i, t = background(of, 0, 120, 50_000)
        of.add([Trade(i + k, t + k * 10, 49_985.0, 0.5, True) for k in range(20)])
        i += 20
        # only 20 s of later trades: the 30 s confirmation period has not finished
        background(of, t + 10_000, 20, 50_000, i)
        self.assertFalse([e for e in of.events if e["bin"] == 4998])
        self.assertTrue(all(e["confirmed_at"] <= of.now for e in of.events))

    def test_gap_detection(self):
        trades = [Trade(i, i, 1.0, 1.0, False) for i in (5, 6, 9, 10)]
        self.assertEqual(count_gaps(trades, 4), (1, 2))


if __name__ == "__main__":
    unittest.main(verbosity=2)
