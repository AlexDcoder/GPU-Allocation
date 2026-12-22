import unittest

import numpy as np
import pandas as pd

from llmproj.environment import (
    EnvironmentConfig,
    SequentialGPUEnv,
    continuous_scenarios,
    training_references,
)
from llmproj.environment_validation import action_diagnostics
from llmproj.hybrid import HybridOutcomeModel
from llmproj.q_learning import QLearningAgent, QLearningConfig, StateDiscretizer
from llmproj.support import action_targets, observed_transitions, support_masks


class RecordingModel:
    def __init__(self):
        self.inputs = []

    def predict(self, frame):
        self.inputs.append(frame.iloc[0].to_dict())
        row = frame.iloc[0]
        return np.asarray(
            [[row.ttft_lag1 + 10 / row.gpu_count, row.tpot_lag1 + 1 / row.gpu_count]]
        )


class CapacityModel:
    def predict(self, frame):
        return np.column_stack(
            (20 / frame.gpu_count.to_numpy(), 2 / frame.gpu_count.to_numpy())
        )


class ConstantModel:
    def predict(self, frame):
        return np.tile([20.0, 2.0], (len(frame), 1))


class EnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame(
            {
                "group": ["g"] * 6,
                "time_s": [3600 * i for i in range(6)],
                "gpu_count": [2, 2, 2, 2, 2, 2],
                "qps_norm": [1, 2, 3, 999, 5, 6],
                "ttft": [10, 11, 12, 13, 14, 15],
                "tpot": [1, 1, 1, 1, 1, 1],
            }
        )
        self.levels = {"g": [1, 2, 3]}
        self.refs = training_references(self.frame.iloc[:3])

    def env(self, **config):
        model = RecordingModel()
        return SequentialGPUEnv(
            self.frame, model, self.levels, self.refs, EnvironmentConfig(**config)
        ), model

    def test_no_future_information_and_recursive_latency(self):
        env, model = self.env()
        first = env.observe()
        self.assertEqual(first["time_s"], 7200)
        self.assertNotIn("999", str(first))
        obs, reward, done, record = env.step(0)
        self.assertEqual(record["gpu_count"], 1)
        self.assertEqual(model.inputs[0]["qps_norm"], 999)
        self.assertEqual(obs["history"][-1][2], 22)
        self.assertEqual(obs["time_s"], 10800)
        self.assertFalse(done)
        self.assertTrue(np.isfinite(reward))
        env.step(1)
        self.assertEqual(model.inputs[1]["ttft_lag1"], 22)
        self.assertNotEqual(model.inputs[1]["ttft_lag1"], self.frame.ttft.iloc[3])

    def test_mask_actions_and_bounds(self):
        env, _ = self.env()
        self.assertEqual(env.action_mask().tolist(), [True, True, True])
        with self.assertRaises(ValueError):
            env.step(3)
        env.step(0)
        self.assertEqual(env.action_mask().tolist(), [False, True, True])
        with self.assertRaises(ValueError):
            env.step(0)

    def test_continuity_and_episode_end(self):
        gap = self.frame.copy()
        gap.loc[4:, "time_s"] += 3600
        with self.assertRaises(ValueError):
            SequentialGPUEnv(gap, RecordingModel(), self.levels, self.refs)
        self.assertEqual(len(continuous_scenarios(gap, 3)), 1)
        env, _ = self.env()
        for _ in range(3):
            _, _, done, _ = env.step(1)
        self.assertTrue(done)
        with self.assertRaises(RuntimeError):
            env.step(1)

    def test_adjacent_levels_and_reproducibility(self):
        proxy = pd.DataFrame({"group": ["g"], "gpu_count_lag1": [2]})
        levels = {"g": [1, 2, 10]}
        candidates = action_targets(proxy, "proximo_nivel", levels)
        self.assertEqual(candidates.tolist(), [[1, 2, 10]])
        exact, _, _ = support_masks(proxy, candidates, levels)
        self.assertTrue(exact.all())
        a, _ = self.env(seed=7)
        b, _ = self.env(seed=7)
        for _ in range(3):
            self.assertEqual(a.step(1)[3], b.step(1)[3])

    def test_reward_threshold_and_weights(self):
        low, _ = self.env(threshold_quantile=0.90, weights=(0, 1, 0, 0))
        high, _ = self.env(threshold_quantile=0.99, weights=(0, 1, 0, 0))
        self.assertLessEqual(low.step(1)[1], high.step(1)[1])
        with self.assertRaises(ValueError):
            EnvironmentConfig(weights=(0, 0, 0, 0))

    def test_action_diagnostic_uses_previous_gpu_as_baseline(self):
        train = pd.DataFrame(
            {
                "group": ["g"] * 3,
                "gpu_count": [1.0, 2.0, 3.0],
                "qps_norm": [1.0, 1.0, 1.0],
            }
        )
        target = pd.DataFrame(
            {
                "group": ["g"],
                "gpu_count_lag1": [2.0],
                "gpu_count": [3.0],
                "qps_norm": [1.0],
            }
        )
        result = action_diagnostics(target, {"capacity": CapacityModel()}, train)
        increase = result[
            (result.strategy == "1")
            & (result["mask"] == "exact")
            & (result.action == "increase")
        ].iloc[0]
        self.assertEqual(increase.delta_gpu_median, 1.0)
        self.assertEqual(increase.ttft_coherent_rate, 1.0)

    def test_hybrid_monotonicity_and_anchor(self):
        model = HybridOutcomeModel(ConstantModel(), 0.5)
        frame = pd.DataFrame(
            {"gpu_count_lag1": [2.0, 2.0, 2.0], "gpu_count": [1.0, 2.0, 3.0]}
        )
        predicted = model.predict(frame)
        self.assertGreater(predicted[0, 0], predicted[1, 0])
        self.assertGreater(predicted[1, 0], predicted[2, 0])
        self.assertEqual(predicted[1].tolist(), [20.0, 2.0])

    def test_observed_transition_mask_and_hold_fallback(self):
        train = pd.DataFrame(
            {
                "group": ["g"] * 4,
                "time_s": [3600, 7200, 10800, 20000],
                "time_lag1": [0, 3600, 7200, 10800],
                "gpu_count_lag1": [320.0, 312.0, 320.0, 320.0],
                "gpu_count": [312.0, 320.0, 320.0, 240.0],
            }
        )
        transitions = observed_transitions(train)
        self.assertNotIn((320.0, 240.0), transitions["g"])
        scenario = self.frame.copy()
        scenario["gpu_count"] = 320.0
        levels = {"g": [312.0, 320.0]}
        env = SequentialGPUEnv(
            scenario,
            ConstantModel(),
            levels,
            self.refs,
            EnvironmentConfig(action_step="observed_transition", support="transitions"),
            transitions=transitions,
        )
        self.assertEqual(env.candidates().tolist()[:2], [312.0, 320.0])
        self.assertEqual(env.action_mask().tolist(), [True, True, False])
        env.step(0)
        self.assertEqual(env.action_mask().tolist(), [False, True, True])
        self.assertTrue(env.records[0]["supported"])
        self.assertEqual(env.records[0]["valid_action_count"], 2)

    def test_q_learning_respects_mask_and_is_reproducible(self):
        train = self.frame.iloc[:3]
        discretizer = StateDiscretizer(train, self.refs)
        config = QLearningConfig(episodes=3, seed=17)
        curves = []
        for _ in range(2):
            agent = QLearningAgent(discretizer, config)
            curve = agent.train(
                [self.frame],
                HybridOutcomeModel(ConstantModel(), 0.5),
                self.levels,
                self.refs,
                EnvironmentConfig(),
            )
            curves.append(curve)
            state = self.env()[0].observe()
            self.assertTrue(state["action_mask"][agent.choose(state)])
            restored = QLearningAgent.from_dict(agent.as_dict())
            self.assertEqual(agent.choose(state), restored.choose(state))
        self.assertEqual(curves[0], curves[1])


if __name__ == "__main__":
    unittest.main()
