"""Contratos públicos de serialização e predição do ambiente."""

import json
import unittest

import numpy as np
import pandas as pd

from llmproj.environment import EnvironmentConfig
from llmproj.hybrid import HybridOutcomeModel
from llmproj.q_learning import QLearningAgent, QLearningConfig, StateDiscretizer


class ConstantPredictor:
    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return np.tile([10.0, 2.0], (len(frame), 1))


class ContractTests(unittest.TestCase):
    def test_policy_json_roundtrip_preserves_q_and_choice(self):
        discretizer = StateDiscretizer.__new__(StateDiscretizer)
        discretizer.references = {"app|gpu": {"gpu": 2.0, "ttft": 10.0, "tpot": 2.0}}
        discretizer.gpu_edges = (0.5, 1.5)
        discretizer.pressure_edges = (0.5, 1.5)
        agent = QLearningAgent(discretizer, QLearningConfig(seed=7))
        observation = {
            "group": "app|gpu",
            "history": ((2.0, 2.0, 10.0, 2.0),) * 3,
            "time_s": 0,
            "action_mask": (True, True, False),
        }
        state = discretizer.encode(observation)
        agent.q[state] = np.array([0.4, 0.2, 0.9])
        restored = QLearningAgent.from_dict(json.loads(json.dumps(agent.as_dict())))
        np.testing.assert_array_equal(restored.q[state], agent.q[state])
        self.assertEqual(restored.choose(observation), 0)
        self.assertEqual(EnvironmentConfig().support, "exact")

    def test_hybrid_predictor_shape_and_anchor(self):
        model = HybridOutcomeModel(ConstantPredictor(), 0.5)
        frame = pd.DataFrame(
            {"gpu_count_lag1": [2.0, 2.0, 2.0], "gpu_count": [1.0, 2.0, 4.0]}
        )
        predicted = model.predict(frame)
        self.assertEqual(predicted.shape, (3, 2))
        np.testing.assert_allclose(predicted[1], [10.0, 2.0])
        self.assertGreater(predicted[0, 0], predicted[1, 0])
        self.assertLess(predicted[2, 0], predicted[1, 0])


if __name__ == "__main__":
    unittest.main()
