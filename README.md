# geo-auto-train

AutoML training pipeline for geospatial deep learning.

## Features
- Architecture search (grid/random) over backbone × decoder space
- Optuna-based HPO (learning rate, weight decay, batch size)
- Training loop with warmup cosine LR, early stopping, checkpointing
- Model export: ONNX, TorchScript, OpenVINO, INT8 quantization

## Quick Start

```python
from geo_auto_train import GeoTrainer, TrainConfig
config = TrainConfig(task="binary-segmentation", epochs=50)
trainer = GeoTrainer(config)
result = trainer.fit(model_fn, train_loader, val_loader)
print(result.summary())
```

## CLI

```bash
geo-auto-train train --config config.yaml
geo-auto-train hpo --config config.yaml --trials 30
geo-auto-train search-arch --task building-detection --mode random --samples 10
geo-auto-train export model.pth --format onnx --input-shape 1,4,512,512
```
