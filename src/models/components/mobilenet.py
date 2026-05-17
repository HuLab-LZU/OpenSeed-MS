from typing import Any, Callable, Dict, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from timm.models.mobilenetv3 import (
    mobilenetv4_conv_large,
    mobilenetv4_conv_medium,
    mobilenetv4_conv_small,
    mobilenetv4_hybrid_large,
    mobilenetv4_hybrid_medium,
)

from src.models.components.common import SeedMultiTaskModelBase

ARCHS = {
    "mobilenet_conv_small": mobilenetv4_conv_small,
    "mobilenet_conv_medium": mobilenetv4_conv_medium,
    "mobilenet_hybrid_medium": mobilenetv4_hybrid_medium,
    "mobilenet_conv_large": mobilenetv4_conv_large,
    "mobilenet_hybrid_large": mobilenetv4_hybrid_large,
}


class SeedMobileNetMultiTask(SeedMultiTaskModelBase):
    def __init__(
        self,
        arch: str,
        optimizer: Callable[..., optim.Optimizer],
        scheduler: Callable[..., optim.lr_scheduler.LRScheduler] | None = None,
        in_channels: int = 3,
        num_classes_family: int = 0,
        num_classes_genus: int = 0,
        num_classes_species: int = 0,
        img_size: Tuple[int, int] = (224, 224),
        scheduler_args: Dict[str, Any] | None = None,
        pretrained: bool = False,
        compile: bool = True,
        loss_weights: Tuple[float, float, float] = (0.2, 0.3, 0.5),
    ):
        super().__init__(
            optimizer=optimizer,
            scheduler=scheduler,
            in_channels=in_channels,
            num_classes_family=num_classes_family,
            num_classes_genus=num_classes_genus,
            num_classes_species=num_classes_species,
            img_size=img_size,
            scheduler_args=scheduler_args,
            compile=compile,
            loss_weights=loss_weights,
        )
        func: Callable[..., nn.Module] = ARCHS[arch]
        self.backbone = func(
            pretrained=pretrained,
            num_classes=0,
            in_chans=in_channels,
        )

        # dynamically determine feature size
        with torch.no_grad():
            # Use batch_size=2 to avoid BatchNorm crashing
            dummy_x = torch.randn(2, in_channels, img_size[0], img_size[1])
            num_features = self.backbone(dummy_x).shape[-1]

        self.head_family = nn.Linear(num_features, num_classes_family)
        self.head_genus = nn.Linear(num_features, num_classes_genus)
        self.head_species = nn.Linear(num_features, num_classes_species)

    def forward(self, x: torch.Tensor, **kwargs) -> Dict[str, torch.Tensor]:
        features = self.backbone(x)
        return {
            "family": self.head_family(features),
            "genus": self.head_genus(features),
            "species": self.head_species(features),
        }
