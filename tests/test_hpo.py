"""Tests for HyperparameterOptimizer."""
import pytest
from geo_auto_train.config import HPOConfig
from geo_auto_train.hpo import HyperparameterOptimizer


def fake_objective(params, train_data, val_data):
    lr = params.get("lr", 1e-3)
    iou = min(0.9, lr * 100 + 0.5)
    return iou, iou * 0.95


class TestHPO:
    def test_random_search_returns_result(self):
        cfg = HPOConfig(n_trials=5)
        opt = HyperparameterOptimizer(cfg)
        result = opt._run_random_search(fake_objective, None, None)
        assert result.best_val_iou >= 0
        assert result.n_trials == 5

    def test_best_params_present(self):
        cfg = HPOConfig(n_trials=3)
        opt = HyperparameterOptimizer(cfg)
        result = opt._run_random_search(fake_objective, None, None)
        assert "lr" in result.best_params

    def test_summary_string(self):
        cfg = HPOConfig(n_trials=3)
        opt = HyperparameterOptimizer(cfg)
        result = opt._run_random_search(fake_objective, None, None)
        assert "HPO complete" in result.summary()

    def test_trials_recorded(self):
        cfg = HPOConfig(n_trials=5)
        opt = HyperparameterOptimizer(cfg)
        result = opt._run_random_search(fake_objective, None, None)
        assert len(result.trials) == 5
