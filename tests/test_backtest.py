import unittest

import numpy as np
import pandas as pd
import torch

from portfolio import backtest_returns, minimum_variance, monthly_returns, performance, split_targets
from transformer import ReturnWindows, fit_transformer, predict_weights


class BacktestTests(unittest.TestCase):
    def setUp(self):
        self.dates = pd.bdate_range("2023-01-02", periods=80, name="date")
        rng = np.random.default_rng(9)
        self.assets = pd.DataFrame(rng.normal(0, .01, (80, 3)), index=self.dates, columns=list("ABC"))
        self.rf = pd.Series(.0001, index=self.dates)

    def test_dynamic_weights_drive_daily_and_monthly_returns(self):
        dates = self.dates[:3]
        returns = pd.DataFrame({"A": [.1, 0, .02], "B": [0, .1, .02]}, index=dates)
        weights = pd.DataFrame({"B": [0, 1, 1], "A": [1, 0, 0]}, index=dates)
        daily = backtest_returns(returns, weights)
        np.testing.assert_allclose(daily, [.1, .1, .02])
        self.assertAlmostEqual(monthly_returns(daily).iloc[0], .2342)
        with self.assertRaises(ValueError):
            backtest_returns(returns, weights.iloc[::-1])

    def test_sharpe_uses_daily_excess_and_sample_volatility(self):
        dates = self.dates[:3]
        daily = pd.Series([.02, -.01, .03], index=dates)
        rf = pd.Series([.001, .002, .001], index=dates)
        result = performance(daily, rf)
        excess = np.array([.019, -.012, .029])
        self.assertAlmostEqual(result["Annualized Sharpe"], np.sqrt(252) * excess.mean() / excess.std(ddof=1))
        self.assertAlmostEqual(result["Ending wealth"], 1.02 * .99 * 1.03)
        self.assertTrue(np.isnan(performance(rf, rf)["Annualized Sharpe"]))

    def test_min_variance_handles_collinearity_and_long_only_constraint(self):
        t = self.assets["A"]
        same = pd.DataFrame({"A": t, "B": t, "C": 2*t})
        w = minimum_variance(same)
        self.assertAlmostEqual(w.sum(), 1)
        self.assertGreaterEqual(w.min(), 0)
        self.assertLess(w["C"], 1e-5)

    def test_training_and_target_day_use_only_prior_information(self):
        torch.set_num_threads(1)
        split = split_targets(self.dates, 8, self.dates[40], self.dates[55])
        train, valid, test = split
        self.assertEqual((train[-1], valid[0], valid[-1], test[0]), (38, 40, 53, 55))
        model, history = fit_transformer(self.assets, self.rf, train, valid, window=8, epochs=2, batch=8)
        a = predict_weights(model, self.assets, test[:1], window=8)
        changed = self.assets.copy()
        changed.iloc[test[0] - 1:, 0] += .3
        model2, history2 = fit_transformer(changed, self.rf, train, valid, window=8, epochs=2, batch=8)
        b = predict_weights(model2, changed, test[:1], window=8)
        pd.testing.assert_frame_equal(history, history2)
        np.testing.assert_allclose(a, b, atol=1e-7, rtol=0)
        self.assertTrue((a >= 0).all().all())
        self.assertAlmostEqual(a.sum(axis=1).iloc[0], 1, places=6)
        windows = ReturnWindows(self.assets, self.rf, test, 8)
        past, target, rate = windows[0]
        np.testing.assert_allclose(past.T, self.assets.iloc[46:54], rtol=1e-6)
        np.testing.assert_allclose(target, self.assets.iloc[55], rtol=1e-6)
        self.assertAlmostEqual(float(rate), self.rf.iloc[55])


if __name__ == "__main__":
    unittest.main()
