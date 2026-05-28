"""Tests for ArchitectureSearcher."""
import pytest
from geo_auto_train.config import ArchitectureConfig
from geo_auto_train.architecture_search import ArchitectureSearcher


def fake_eval(backbone, decoder, train_data, val_data):
    iou = {"resnet50": 0.82, "resnet34": 0.79}.get(backbone, 0.75)
    return iou, iou * 0.9, 100.0


class TestArchitectureSearcher:
    def test_random_search(self):
        cfg = ArchitectureConfig(
            backbones=["resnet34", "resnet50"],
            decoders=["unet", "fpn"],
        )
        searcher = ArchitectureSearcher(cfg)
        results = searcher.search(fake_eval, None, None, mode="random", n_samples=3)
        assert len(results) <= 4
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_grid_search(self):
        cfg = ArchitectureConfig(
            backbones=["resnet34", "resnet50"],
            decoders=["unet"],
        )
        searcher = ArchitectureSearcher(cfg)
        results = searcher.search(fake_eval, None, None, mode="grid")
        assert len(results) == 2

    def test_best_returns_top(self):
        cfg = ArchitectureConfig(backbones=["resnet50"], decoders=["unet"])
        searcher = ArchitectureSearcher(cfg)
        results = searcher.search(fake_eval, None, None, mode="grid")
        best = searcher.best(results)
        assert best is not None
        assert best.backbone == "resnet50"
