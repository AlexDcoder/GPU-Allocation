import math
import unittest

import pandas as pd

from llmproj.evaluation import replay_one_step
from llmproj.metrics import policy_metrics, predictive_metrics, training_thresholds
from llmproj.pareto import pareto_flags
from llmproj.policies import (
    DemandHeuristicPolicy,
    FixedPolicy,
    Observation,
    PersistencePolicy,
)


class MetricsParetoTests(unittest.TestCase):
    def test_zero_denominators(self):
        result = predictive_metrics([0, 0], [0, 0], [0, 0])
        self.assertIsNone(result["wape"])
        self.assertIsNone(result["r2"])
        self.assertIsNone(result["gain_vs_persistence"])

    def test_pareto_dominance_and_tie(self):
        rows = [
            {"gpu_hours": 10, "ttft_p95_ms": 20, "tpot_p95_ms": 5},
            {"gpu_hours": 11, "ttft_p95_ms": 20, "tpot_p95_ms": 5},
            {"gpu_hours": 9, "ttft_p95_ms": 21, "tpot_p95_ms": 5},
            {"gpu_hours": 10, "ttft_p95_ms": 20, "tpot_p95_ms": 5},
        ]
        self.assertEqual(pareto_flags(rows), [True, False, True, True])

    def test_policy_metrics_violations_and_resources(self):
        rows = [
            {"gpu_count": 2, "ttft": 10, "tpot": 2, "delta_gpu": 0, "supported": True},
            {"gpu_count": 3, "ttft": 30, "tpot": 4, "delta_gpu": 1, "supported": False},
        ]
        r = policy_metrics(rows, {"ttft": 20, "tpot": 3}, baseline_gpu_hours=10)
        self.assertEqual(r["gpu_hours"], 5)
        self.assertEqual(r["gpu_hours_reduction"], 0.5)
        self.assertEqual(r["joint_violation_rate"], 0.5)
        self.assertEqual(r["unsupported_action_rate"], 0.5)

    def test_tail_warning_and_causal_policy_input(self):
        q = training_thresholds(pd.DataFrame({"ttft": range(20), "tpot": range(20)}))
        self.assertFalse(q["ttft"]["0.99"]["tail_sufficient"])
        obs = Observation("g", 2, 1, 1)
        self.assertEqual(PersistencePolicy().choose(obs), 2)
        self.assertEqual(FixedPolicy({"g": 3}).choose(obs), 3)
        self.assertEqual(DemandHeuristicPolicy({"g": 1}, 1.2, 0.8).choose(obs), 2)

    def test_same_outcome_provider_for_replay(self):
        frame = pd.DataFrame(
            {
                "group": ["g"],
                "time_s": [3600],
                "gpu_count": [3],
                "gpu_count_lag1": [2],
                "qps_norm_lag1": [1],
            }
        )
        calls = []

        def outcome(row, gpu):
            calls.append(gpu)
            return 20 / gpu, 4 / gpu

        records, result = replay_one_step(
            frame, PersistencePolicy(), outcome, {"g": {2, 3}}, {"ttft": 20, "tpot": 4}
        )
        self.assertEqual(calls, [2])
        self.assertEqual(records[0]["gpu_count"], 2)
        self.assertTrue(math.isfinite(result["ttft_p95_ms"]))


if __name__ == "__main__":
    unittest.main()
