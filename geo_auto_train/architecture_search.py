"""Neural architecture search for geospatial models."""
from __future__ import annotations
import itertools
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
from geo_ai_common.logging import get_logger
from geo_auto_train.config import ArchitectureConfig

logger = get_logger(__name__)


@dataclass
class ArchitectureResult:
    """Outcome for one architecture candidate."""
    backbone: str
    decoder: str
    val_iou: float
    val_f1: float
    params_m: float       # millions of parameters
    inference_ms: float
    score: float = 0.0    # composite score

    def __post_init__(self):
        # Composite: 70% accuracy, 20% speed, 10% compactness
        speed_score = max(0, 1 - self.inference_ms / 500)
        size_score = max(0, 1 - self.params_m / 200)
        self.score = round(0.70 * self.val_iou + 0.20 * speed_score + 0.10 * size_score, 4)


class ArchitectureSearcher:
    """Evaluate encoder-decoder combinations to find the best architecture.

    Supports grid search and random search over backbone × decoder space.

    Example:
        >>> searcher = ArchitectureSearcher(config)
        >>> results = searcher.search(eval_fn, train_data, val_data, mode="random", n_samples=5)
        >>> print(results[0])
    """

    # Approximate model sizes (encoder backbone → millions of params for UNet)
    _BACKBONE_PARAMS: Dict[str, float] = {
        "resnet34": 24.4, "resnet50": 32.5, "resnet101": 51.5,
        "efficientnet_b2": 9.2, "efficientnet_b4": 19.3, "efficientnet_b7": 66.3,
        "mit_b2": 25.0, "mit_b3": 45.0, "mit_b4": 62.0, "mit_b5": 82.0,
        "convnext_small": 50.2, "convnext_base": 89.0,
        "swin_small": 50.0, "swin_base": 87.8,
        "vit_base": 86.6,
    }

    # Approximate overhead per decoder (added params)
    _DECODER_PARAMS: Dict[str, float] = {
        "unet": 2.0, "fpn": 1.0, "deeplabv3plus": 3.5,
        "linknet": 1.5, "manet": 2.5, "pspnet": 4.0,
    }

    def __init__(self, config: ArchitectureConfig) -> None:
        self.config = config

    def search(
        self,
        eval_fn: Callable[[str, str, Any, Any], Tuple[float, float, float]],
        train_data: Any,
        val_data: Any,
        mode: str = "grid",
        n_samples: int = 10,
    ) -> List[ArchitectureResult]:
        """Search over architecture candidates.

        Args:
            eval_fn: Function(backbone, decoder, train_data, val_data) →
                     (val_iou, val_f1, inference_ms).
            train_data: Training data passed to eval_fn.
            val_data: Validation data passed to eval_fn.
            mode: "grid" for exhaustive, "random" for sampled search.
            n_samples: Number of samples when mode="random".

        Returns:
            List of ArchitectureResult sorted by composite score.
        """
        candidates = list(itertools.product(self.config.backbones, self.config.decoders))

        if mode == "random":
            rng = np.random.default_rng()
            idx = rng.choice(len(candidates), size=min(n_samples, len(candidates)), replace=False)
            candidates = [candidates[i] for i in idx]

        results = []
        for backbone, decoder in candidates:
            logger.info("Evaluating %s + %s", backbone, decoder)
            try:
                val_iou, val_f1, inf_ms = eval_fn(backbone, decoder, train_data, val_data)
            except Exception as exc:
                logger.warning("Failed %s+%s: %s", backbone, decoder, exc)
                continue

            params = (
                self._BACKBONE_PARAMS.get(backbone, 30.0)
                + self._DECODER_PARAMS.get(decoder, 2.0)
            )
            results.append(ArchitectureResult(
                backbone=backbone, decoder=decoder,
                val_iou=val_iou, val_f1=val_f1,
                params_m=params, inference_ms=inf_ms,
            ))

        results.sort(key=lambda r: r.score, reverse=True)
        logger.info("Architecture search complete: %d candidates evaluated", len(results))
        return results

    def best(self, results: List[ArchitectureResult]) -> Optional[ArchitectureResult]:
        return results[0] if results else None
