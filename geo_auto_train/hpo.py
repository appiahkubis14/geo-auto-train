"""Hyperparameter optimization for geo-auto-train."""
from __future__ import annotations
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
from geo_ai_common.logging import get_logger
from geo_auto_train.config import HPOConfig

logger = get_logger(__name__)


@dataclass
class HPOTrial:
    """Single HPO trial result."""
    trial_id: int
    params: Dict[str, Any]
    val_iou: float
    val_f1: float
    elapsed_s: float
    pruned: bool = False


@dataclass
class HPOResult:
    """Results from a complete HPO study."""
    best_params: Dict[str, Any]
    best_val_iou: float
    n_trials: int
    trials: List[HPOTrial] = field(default_factory=list)
    elapsed_s: float = 0.0

    def summary(self) -> str:
        return (
            f"HPO complete | {self.n_trials} trials | "
            f"Best IoU={self.best_val_iou:.4f} | "
            f"Params={self.best_params} | "
            f"Time={self.elapsed_s:.1f}s"
        )


class HyperparameterOptimizer:
    """Optuna-based hyperparameter optimization.

    Searches over learning rate, weight decay, batch size, and
    optional scheduler/augmentation parameters.

    Example:
        >>> optimizer = HyperparameterOptimizer(hpo_config)
        >>> result = optimizer.optimize(train_eval_fn, train_data, val_data)
        >>> print(result.summary())
    """

    def __init__(self, config: HPOConfig) -> None:
        self.config = config

    def optimize(
        self,
        objective_fn: Callable[[Dict[str, Any], Any, Any], Tuple[float, float]],
        train_data: Any,
        val_data: Any,
    ) -> HPOResult:
        """Run the HPO study.

        Args:
            objective_fn: Function(params_dict, train_data, val_data) →
                         (val_iou, val_f1).
            train_data: Training data passed to objective.
            val_data: Validation data passed to objective.

        Returns:
            HPOResult with best parameters and trial history.
        """
        # Try to use optuna; fall back to random search
        try:
            import optuna
            optuna.logging.set_verbosity(optuna.logging.WARNING)
            return self._run_optuna(objective_fn, train_data, val_data)
        except ImportError:
            logger.warning("Optuna not available, using random search")
            return self._run_random_search(objective_fn, train_data, val_data)

    def _run_optuna(self, objective_fn, train_data, val_data) -> HPOResult:
        import optuna
        cfg = self.config
        trials_data: List[HPOTrial] = []
        t_start = time.perf_counter()

        def _objective(trial: optuna.Trial) -> float:
            params = self._sample_params(trial)
            t = time.perf_counter()
            try:
                val_iou, val_f1 = objective_fn(params, train_data, val_data)
            except optuna.exceptions.TrialPruned:
                trials_data.append(HPOTrial(
                    trial_id=trial.number, params=params,
                    val_iou=0.0, val_f1=0.0, elapsed_s=0.0, pruned=True,
                ))
                raise
            elapsed = time.perf_counter() - t
            trials_data.append(HPOTrial(
                trial_id=trial.number, params=params,
                val_iou=val_iou, val_f1=val_f1, elapsed_s=elapsed,
            ))
            return val_iou

        sampler = self._get_sampler()
        pruner = self._get_pruner()
        study = optuna.create_study(
            direction=cfg.direction,
            sampler=sampler,
            pruner=pruner,
        )
        study.optimize(
            _objective,
            n_trials=cfg.n_trials,
            timeout=cfg.timeout_minutes * 60 if cfg.timeout_minutes else None,
        )

        best = study.best_trial
        return HPOResult(
            best_params=best.params,
            best_val_iou=best.value,
            n_trials=len(trials_data),
            trials=trials_data,
            elapsed_s=time.perf_counter() - t_start,
        )

    def _run_random_search(self, objective_fn, train_data, val_data) -> HPOResult:
        """Fallback random search when optuna is unavailable."""
        cfg = self.config
        trials: List[HPOTrial] = []
        best_iou = -1.0
        best_params: Dict[str, Any] = {}
        t_start = time.perf_counter()
        rng = np.random.default_rng(42)

        for i in range(cfg.n_trials):
            lr = float(rng.uniform(np.log(cfg.lr_range[0]), np.log(cfg.lr_range[1])))
            lr = float(np.exp(lr))
            wd = float(rng.uniform(np.log(cfg.wd_range[0]), np.log(cfg.wd_range[1])))
            wd = float(np.exp(wd))
            bs = int(rng.choice(cfg.batch_size_choices))
            params = {"lr": lr, "weight_decay": wd, "batch_size": bs}
            t = time.perf_counter()
            try:
                val_iou, val_f1 = objective_fn(params, train_data, val_data)
            except Exception as exc:
                logger.warning("Trial %d failed: %s", i, exc)
                val_iou, val_f1 = 0.0, 0.0
            trials.append(HPOTrial(
                trial_id=i, params=params, val_iou=val_iou, val_f1=val_f1,
                elapsed_s=time.perf_counter() - t,
            ))
            if val_iou > best_iou:
                best_iou = val_iou
                best_params = params

        return HPOResult(
            best_params=best_params, best_val_iou=best_iou,
            n_trials=len(trials), trials=trials,
            elapsed_s=time.perf_counter() - t_start,
        )

    def _sample_params(self, trial) -> Dict[str, Any]:
        cfg = self.config
        return {
            "lr": trial.suggest_float("lr", *cfg.lr_range, log=True),
            "weight_decay": trial.suggest_float("weight_decay", *cfg.wd_range, log=True),
            "batch_size": trial.suggest_categorical("batch_size", cfg.batch_size_choices),
        }

    def _get_sampler(self):
        try:
            import optuna
            return {
                "tpe": optuna.samplers.TPESampler(),
                "random": optuna.samplers.RandomSampler(),
                "cmaes": optuna.samplers.CmaEsSampler(),
            }.get(self.config.sampler, optuna.samplers.TPESampler())
        except ImportError:
            return None

    def _get_pruner(self):
        try:
            import optuna
            return {
                "median": optuna.pruners.MedianPruner(),
                "hyperband": optuna.pruners.HyperbandPruner(),
                "none": optuna.pruners.NopPruner(),
            }.get(self.config.pruner, optuna.pruners.MedianPruner())
        except ImportError:
            return None
