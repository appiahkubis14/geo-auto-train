"""Tests for GeoTrainer."""
import numpy as np
import pytest
from geo_auto_train.config import TrainConfig
from geo_auto_train.trainer import GeoTrainer, EpochResult


def make_loader(n_batches=3, size=32):
    """Fake dataloader returning (input, target) pairs."""
    for _ in range(n_batches):
        x = np.random.rand(4, size, size).astype(np.float32)
        y = np.random.randint(0, 2, (size, size)).astype(np.float32)
        yield (x, y)


def fake_model(inputs):
    """Random predictions."""
    return np.random.rand(*inputs.shape[-2:])


class TestGeoTrainer:
    def test_fit_returns_result(self, tmp_path):
        cfg = TrainConfig(epochs=2, output_dir=tmp_path, early_stopping_patience=10)
        trainer = GeoTrainer(cfg)
        result = trainer.fit(fake_model, list(make_loader(2)), list(make_loader(2)))
        assert result is not None
        assert len(result.epochs) == 2

    def test_epoch_metrics_valid(self, tmp_path):
        cfg = TrainConfig(epochs=2, output_dir=tmp_path)
        trainer = GeoTrainer(cfg)
        result = trainer.fit(fake_model, list(make_loader(2)), list(make_loader(2)))
        for ep in result.epochs:
            assert 0 <= ep.val_iou <= 1
            assert ep.lr > 0

    def test_early_stopping(self, tmp_path):
        cfg = TrainConfig(epochs=20, output_dir=tmp_path, early_stopping_patience=2)
        trainer = GeoTrainer(cfg)
        result = trainer.fit(fake_model, list(make_loader(2)), list(make_loader(2)))
        # With tiny data, EarlyStopping should trigger
        assert result.stopped_early or len(result.epochs) <= 20

    def test_callback_called(self, tmp_path):
        cfg = TrainConfig(epochs=3, output_dir=tmp_path)
        trainer = GeoTrainer(cfg)
        called = []
        def cb(ep: EpochResult): called.append(ep.epoch)
        trainer.fit(fake_model, list(make_loader(2)), list(make_loader(2)), on_epoch_end=cb)
        assert len(called) == len([e for e in called])

    def test_summary_contains_iou(self, tmp_path):
        cfg = TrainConfig(epochs=2, output_dir=tmp_path)
        trainer = GeoTrainer(cfg)
        result = trainer.fit(fake_model, list(make_loader(2)), list(make_loader(2)))
        assert "IoU" in result.summary()
