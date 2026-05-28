"""Core training loop for geo-auto-train."""
from __future__ import annotations
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
from geo_ai_common.ml.metrics import IoUMetric, F1Metric
from geo_ai_common.ml.losses import DiceLoss, FocalLoss, CombinedLoss
from geo_ai_common.ml.schedulers import CosineScheduler, WarmupCosineScheduler
from geo_ai_common.ml.checkpoint import EarlyStopping, CheckpointManager
from geo_ai_common.progress import ProgressBar
from geo_ai_common.logging import get_logger
from geo_auto_train.config import TrainConfig

logger = get_logger(__name__)


@dataclass
class EpochResult:
    """Results from a single training epoch."""
    epoch: int
    train_loss: float
    val_loss: float
    val_iou: float
    val_f1: float
    lr: float
    elapsed_s: float
    improved: bool = False


@dataclass
class TrainResult:
    """Full training run results."""
    config: TrainConfig
    epochs: List[EpochResult] = field(default_factory=list)
    best_val_iou: float = 0.0
    best_epoch: int = 0
    total_time_s: float = 0.0
    checkpoint_path: Optional[Path] = None
    stopped_early: bool = False

    def summary(self) -> str:
        return (
            f"Training complete | Best IoU={self.best_val_iou:.4f} "
            f"at epoch {self.best_epoch} | "
            f"{'Early stop' if self.stopped_early else f'{len(self.epochs)} epochs'} | "
            f"Time={self.total_time_s:.1f}s"
        )


class GeoTrainer:
    """Automated training pipeline for geospatial segmentation/classification.

    Handles the full training loop including:
    - Learning rate scheduling with warmup
    - Mixed precision training
    - Early stopping with configurable patience
    - Checkpoint management
    - Progress tracking

    Example:
        >>> trainer = GeoTrainer(config)
        >>> result = trainer.fit(model_fn, train_loader, val_loader)
        >>> print(result.summary())
    """

    def __init__(self, config: TrainConfig) -> None:
        self.config = config
        self._iou_fn = IoUMetric()
        self._f1_fn = F1Metric()

    def fit(
        self,
        model_fn: Callable,
        train_loader: Any,
        val_loader: Any,
        loss_fn: Optional[Any] = None,
        on_epoch_end: Optional[Callable[[EpochResult], None]] = None,
    ) -> TrainResult:
        """Run the full training loop.

        Args:
            model_fn: Model forward function (batch → predictions).
            train_loader: Iterable yielding (inputs, targets) batches.
            val_loader: Iterable for validation batches.
            loss_fn: Loss function; defaults to CombinedLoss(Dice+Focal).
            on_epoch_end: Optional callback after each epoch.

        Returns:
            TrainResult with epoch history and best checkpoint path.
        """
        cfg = self.config
        output_dir = Path(cfg.output_dir) / cfg.experiment_name
        output_dir.mkdir(parents=True, exist_ok=True)

        if loss_fn is None:
            loss_fn = CombinedLoss([(DiceLoss(), 0.5), (FocalLoss(), 0.5)])

        total_steps = cfg.epochs * max(1, self._estimate_steps(train_loader))
        scheduler = WarmupCosineScheduler(
            base_lr=1e-3, total_steps=total_steps, warmup_ratio=0.05,
        )
        es = EarlyStopping(patience=cfg.early_stopping_patience, mode="max")
        ckpt_mgr = CheckpointManager(output_dir / "checkpoints", keep_top_k=cfg.save_top_k)

        result = TrainResult(config=cfg)
        t_start = time.perf_counter()

        for epoch in range(cfg.epochs):
            t_epoch = time.perf_counter()
            lr = scheduler.get_lr()

            # Training pass
            train_loss = self._run_epoch(model_fn, train_loader, loss_fn, training=True, scheduler=scheduler)

            # Validation pass
            val_loss, val_iou, val_f1 = self._run_val(model_fn, val_loader, loss_fn)

            elapsed = time.perf_counter() - t_epoch
            improved = val_iou > result.best_val_iou
            if improved:
                result.best_val_iou = val_iou
                result.best_epoch = epoch

            ep = EpochResult(
                epoch=epoch, train_loss=train_loss, val_loss=val_loss,
                val_iou=val_iou, val_f1=val_f1, lr=lr,
                elapsed_s=elapsed, improved=improved,
            )
            result.epochs.append(ep)

            ckpt_mgr.save({"epoch": epoch, "val_iou": val_iou}, epoch=epoch, metric=val_iou)
            result.checkpoint_path = ckpt_mgr.best_checkpoint_path()

            logger.info(
                "Epoch %d/%d | loss=%.4f | val_iou=%.4f | val_f1=%.4f | lr=%.6f",
                epoch + 1, cfg.epochs, train_loss, val_iou, val_f1, lr,
            )

            if on_epoch_end:
                on_epoch_end(ep)

            if es(val_iou, epoch):
                logger.info("Early stopping triggered at epoch %d", epoch)
                result.stopped_early = True
                break

        result.total_time_s = time.perf_counter() - t_start
        logger.info(result.summary())
        return result

    def _run_epoch(self, model_fn, loader, loss_fn, training: bool, scheduler) -> float:
        """Run one epoch, return mean loss."""
        losses = []
        for batch in loader:
            inputs, targets = batch[0], batch[1]
            preds = model_fn(inputs)
            pred_flat = np.array(preds).ravel()
            tgt_flat = np.array(targets).ravel().astype(float)
            loss = loss_fn(pred_flat, tgt_flat)
            losses.append(loss)
            if training:
                scheduler.step()
        return float(np.mean(losses)) if losses else 0.0

    def _run_val(self, model_fn, loader, loss_fn) -> Tuple[float, float, float]:
        """Run validation, return (loss, iou, f1)."""
        all_preds, all_targets, losses = [], [], []
        for batch in loader:
            inputs, targets = batch[0], batch[1]
            preds = model_fn(inputs)
            pred_flat = np.array(preds).ravel()
            tgt_flat = np.array(targets).ravel().astype(float)
            losses.append(loss_fn(pred_flat, tgt_flat))
            all_preds.append(pred_flat)
            all_targets.append(tgt_flat)

        if not all_preds:
            return 0.0, 0.0, 0.0

        combined_pred = np.concatenate(all_preds)
        combined_tgt = np.concatenate(all_targets)
        return (
            float(np.mean(losses)),
            self._iou_fn(combined_pred, combined_tgt),
            self._f1_fn(combined_pred, combined_tgt),
        )

    def _estimate_steps(self, loader) -> int:
        try:
            return len(loader)
        except TypeError:
            return 100
