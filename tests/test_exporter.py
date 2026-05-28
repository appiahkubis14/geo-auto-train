"""Tests for ModelExporter."""
import pytest
from pathlib import Path
from geo_auto_train.exporter import ModelExporter, ExportResult


class FakeModel:
    def __call__(self, x): return x


class TestModelExporter:
    def test_unsupported_format(self, tmp_path):
        exporter = ModelExporter(tmp_path)
        results = exporter.export(FakeModel(), (1,4,64,64), formats=["invalid"])
        assert not results[0].success

    def test_manifest_saved(self, tmp_path):
        exporter = ModelExporter(tmp_path)
        results = exporter.export(FakeModel(), (1,4,64,64), formats=["onnx"])
        manifest = exporter.manifest(results)
        assert manifest.exists()

    def test_export_returns_list(self, tmp_path):
        exporter = ModelExporter(tmp_path)
        results = exporter.export(FakeModel(), (1,4,64,64), formats=["onnx", "invalid"])
        assert len(results) == 2
