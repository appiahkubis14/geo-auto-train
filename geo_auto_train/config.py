"""Training configuration models for geo-auto-train."""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Any


@dataclass
class ArchitectureConfig:
    """Architecture search space configuration."""
    backbones: List[str] = field(default_factory=lambda: [
        "resnet34", "resnet50", "efficientnet_b2", "efficientnet_b4",
        "mit_b2", "mit_b3", "convnext_small",
    ])
    decoders: List[str] = field(default_factory=lambda: [
        "unet", "fpn", "deeplabv3plus", "linknet", "manet",
    ])
    input_channels: int = 4
    num_classes: int = 2


@dataclass
class HPOConfig:
    """Hyperparameter optimization configuration."""
    n_trials: int = 20
    timeout_minutes: Optional[int] = 120
    sampler: str = "tpe"         # tpe | random | cmaes | grid
    pruner: str = "median"       # median | hyperband | none
    metric: str = "val_iou"
    direction: str = "maximize"
    lr_range: tuple = (1e-5, 1e-2)
    batch_size_choices: List[int] = field(default_factory=lambda: [8, 16, 32])
    wd_range: tuple = (1e-6, 1e-2)


@dataclass
class TrainConfig:
    """Full training pipeline configuration."""
    task: str = "binary-segmentation"
    experiment_name: str = "geo-experiment"
    output_dir: Path = Path("outputs/")
    epochs: int = 50
    early_stopping_patience: int = 10
    mixed_precision: bool = True
    gradient_clip: float = 1.0
    accumulation_steps: int = 1
    num_workers: int = 4
    pin_memory: bool = True
    log_every_n_steps: int = 10
    save_top_k: int = 3
    architecture: ArchitectureConfig = field(default_factory=ArchitectureConfig)
    hpo: HPOConfig = field(default_factory=HPOConfig)
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "task": self.task,
            "experiment_name": self.experiment_name,
            "output_dir": str(self.output_dir),
            "epochs": self.epochs,
            "early_stopping_patience": self.early_stopping_patience,
            "mixed_precision": self.mixed_precision,
        }
