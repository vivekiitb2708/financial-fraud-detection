import random
import unittest

from cost_sensitivity import select_cost_threshold


class CostSweepTests(unittest.TestCase):
    def test_tied_scores(self):
        row = select_cost_threshold([0,1,1,0],[.9,.9,.4,.1], 5)
        self.assertEqual(row["threshold"], .4)
        self.assertEqual(row["fp"], 1)
        self.assertEqual(row["fn"], 0)

    def test_no_alert_tie(self):
        self.assertEqual(select_cost_threshold([0,1],[.5,.5],1)["threshold"],1.01)

    def test_random_oracle(self):
        rng = random.Random(2708)
        for _ in range(50):
            labels = [rng.randrange(2) for _ in range(20)]
            scores = [rng.randrange(5)/4 for _ in labels]
            cost = rng.choice([1,5,25])
            expected = []
            for t in set(scores) | {1.01}:
                fp = sum(s >= t and y == 0 for s,y in zip(scores,labels))
                fn = sum(s < t and y == 1 for s,y in zip(scores,labels))
                expected.append((fp + cost*fn, sum(s >= t for s in scores), -t))
            result = select_cost_threshold(labels,scores,cost)
            self.assertEqual((result["cost"],result["alerts"],-result["threshold"]),min(expected))

    def test_invalid(self):
        for labels,scores,cost in [([],[],1),([2],[.5],1),([1],[float("nan")],1),([1],[.1],0)]:
            with self.assertRaises(ValueError):
                select_cost_threshold(labels,scores,cost)
