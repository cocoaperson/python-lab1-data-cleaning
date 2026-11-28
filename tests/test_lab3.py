import unittest

import numpy as np
import pandas as pd

from src.features import FeatureBuilder, FeatureSelector
from src.series import forecasts


class Lab3Checks(unittest.TestCase):
    def test_holdout_cannot_change_forecasts(self):
        s = pd.Series(np.arange(40, dtype=float))
        train, _tail, p = forecasts(s)
        s.iloc[-6:] = 1e9
        train2, _, q = forecasts(s)
        pd.testing.assert_series_equal(train, train2)
        for name in p:
            np.testing.assert_array_equal(p[name], q[name])
        np.testing.assert_array_equal(p["Сезонный"], np.arange(22, 28))

    def test_selector_drops_constants_and_duplicates(self):
        X = pd.DataFrame(
            {
                "constant": np.ones(100),
                "a": np.arange(100),
                "duplicate": np.arange(100) * 2,
                "category": ["a", "b"] * 50,
            }
        )
        selector = FeatureSelector().fit(X)
        self.assertEqual(selector.columns_, ["a", "category"])
        self.assertEqual(selector.transform(X.assign(a=-1)).columns.tolist(), ["a", "category"])

    def test_unseen_bird_does_not_refit_frequencies(self):
        def frame(device):
            return pd.DataFrame(
                {
                    "dynamic_properties": [
                        '{"device_info_serial":'
                        + str(device)
                        + ',"catch_location":"A","tracking_started_at":"2013-05-17"}'
                    ]
                    * 2,
                    "sampling_effort": ['{"seconds_since_last_occurrence":30}'] * 2,
                    "event_date": pd.to_datetime(["2014-01-01", "2014-02-01"], utc=True),
                    "sex": ["male", "female"],
                    "decimal_latitude": [51.0, 51.1],
                    "decimal_longitude": [3.0, 3.1],
                    "coordinate_uncertainty_in_meters": [10.0, 20.0],
                    "seconds_since_previous": [30.0, 40.0],
                }
            )

        b = FeatureBuilder().fit(frame(1))
        before = b.device_freq_.copy()
        out = b.transform(frame(2))
        self.assertTrue((out.device_frequency == 0).all())
        self.assertEqual(b.device_freq_, before)
        self.assertTrue((out.location_count == 2).all())


if __name__ == "__main__":
    unittest.main()
