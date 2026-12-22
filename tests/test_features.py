import unittest

import pandas as pd

from llmproj.features import add_engineered_features


class FeatureTests(unittest.TestCase):
    def test_engineered_features_recompute_after_gpu_action(self):
        row = {"qps_norm": 12.0, "gpu_count": 4.0}
        for i, (qps, gpu, ttft, tpot) in enumerate(
            [(9.0, 3.0, 10.0, 2.0), (6.0, 2.0, 8.0, 1.5), (3.0, 1.0, 6.0, 1.0)], 1
        ):
            row.update(
                {
                    f"qps_norm_lag{i}": qps,
                    f"gpu_count_lag{i}": gpu,
                    f"ttft_lag{i}": ttft,
                    f"tpot_lag{i}": tpot,
                }
            )
        before = add_engineered_features(pd.DataFrame([row]))
        after = add_engineered_features(pd.DataFrame([{**row, "gpu_count": 3.0}]))
        self.assertEqual(before.qps_per_gpu.iloc[0], 3.0)
        self.assertEqual(after.qps_per_gpu.iloc[0], 4.0)
        self.assertEqual(before.qps_mean3.iloc[0], after.qps_mean3.iloc[0])
        self.assertEqual(after.gpu_change.iloc[0], 0.0)
