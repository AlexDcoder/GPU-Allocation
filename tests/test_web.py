"""Artifact-backed API checks without external services."""

import json
import unittest

import numpy as np
import pandas as pd
from fastapi import HTTPException

from llmproj.catalog import load_manifest, policy_catalog, validation_scenarios
from llmproj.web import ARTIFACTS, SimulationRequest, catalog, health, results, simulate


class WebTests(unittest.TestCase):
    def test_catalog_uses_validation_day_and_manifest_policies(self):
        data = catalog()
        manifest = load_manifest(ARTIFACTS)
        self.assertEqual(
            len(data["policies"]),
            len(load_manifest(ARTIFACTS)["policies"])
            + len(manifest["action_strategy_comparison"]["policy_files"]),
        )
        self.assertEqual(
            {item["strategy"] for item in data["policies"]},
            {"fixo_1", "adjacente", "transicao_observada"},
        )
        self.assertTrue(data["scenarios"])
        for item, scenario in zip(data["scenarios"], validation_scenarios(ARTIFACTS)):
            self.assertEqual(
                set(scenario.day), {load_manifest(ARTIFACTS)["split"]["validation_day"]}
            )
            self.assertEqual(item["effective_hours"], len(scenario) - 3)
            self.assertEqual(item["initial_gpu"], scenario.gpu_count.iloc[2])
            self.assertEqual(
                set(item["action_availability"]),
                {"fixo_1", "adjacente", "transicao_observada"},
            )
        self.assertTrue(health()["artifacts_available"])

    def test_serialized_policies_load(self):
        from llmproj.q_learning import QLearningAgent

        for item in policy_catalog(ARTIFACTS):
            agent = QLearningAgent.from_dict(
                json.loads((ARTIFACTS / item["filename"]).read_text(encoding="utf-8"))
            )
            self.assertTrue(agent.q)

    def test_invalid_inputs(self):
        with self.assertRaises(HTTPException):
            simulate(SimulationRequest(policy_id="missing", scenario_id=0))
        with self.assertRaises(HTTPException):
            simulate(SimulationRequest(policy_id="0.5:42", scenario_id=999))
        with self.assertRaises(HTTPException):
            results("../../secret")

    def test_simulated_episode_and_evaluation_quantile(self):
        policy_id = policy_catalog(ARTIFACTS)[0]["id"]
        p90 = simulate(
            SimulationRequest(policy_id=policy_id, scenario_id=0, quantile=0.90)
        )
        p99 = simulate(
            SimulationRequest(policy_id=policy_id, scenario_id=0, quantile=0.99)
        )
        self.assertEqual(p90["trajectory"], p99["trajectory"])
        self.assertEqual(p90["reward_quantile"], 0.95)
        self.assertEqual(p90["metrics"]["n"], len(p90["trajectory"]))
        self.assertTrue(
            all(row["action_mask"][row["action"]] for row in p90["trajectory"])
        )
        self.assertGreaterEqual(
            p90["metrics"]["joint_violation_rate"],
            p99["metrics"]["joint_violation_rate"],
        )

    def test_pareto_has_backend_classification(self):
        self.assertTrue(
            all(
                isinstance(row["non_dominated_3d"], bool)
                and row["non_dominated_3d"] == row["non_dominated"]
                for name in ("hybrid_pareto", "action_strategy_pareto")
                for row in results(name)
            )
        )

    def test_adjacent_strategy_matches_exported_scenario_four(self):
        result = simulate(
            SimulationRequest(policy_id="adjacente:0.5:42", scenario_id=3)
        )
        expected = pd.read_parquet(ARTIFACTS / "action_strategy_trajectories.parquet")
        expected = expected.loc[
            expected.strategy.eq("adjacente")
            & expected.alpha.eq(0.5)
            & expected.seed.eq(42)
            & expected.scenario.eq(3)
            & expected.policy.eq("rl")
        ].sort_values("time_s")
        self.assertEqual(len(result["trajectory"]), len(expected))
        for field in (
            "time_s",
            "gpu_count",
            "qps_norm",
            "ttft",
            "tpot",
            "delta_gpu",
            "reward",
        ):
            np.testing.assert_allclose(
                [row[field] for row in result["trajectory"]],
                expected[field].to_numpy(),
                rtol=0,
                atol=1e-9,
            )
        self.assertEqual(result["metrics"]["gpu_hours"], 6800.0)
        self.assertEqual(result["metrics"]["reallocations"], 13)
        self.assertTrue(any(not row["q_state_seen"] for row in result["trajectory"]))
        for row in result["trajectory"]:
            self.assertEqual(len(row["action_candidates"]), 3)
            self.assertEqual(len(row["q_values"]), 3)
            self.assertEqual(row["previous_gpu"] + row["delta_gpu"], row["gpu_count"])
            self.assertTrue(row["action_mask"][row["action"]])
            if not row["q_state_seen"]:
                self.assertEqual(row["q_values"], [None, None, None])

    def test_observed_transition_strategy_loads(self):
        result = simulate(
            SimulationRequest(policy_id="transicao_observada:0.5:42", scenario_id=3)
        )
        self.assertEqual(len(result["trajectory"]), 21)
        self.assertTrue(
            all(row["action_mask"][row["action"]] for row in result["trajectory"])
        )


if __name__ == "__main__":
    unittest.main()
