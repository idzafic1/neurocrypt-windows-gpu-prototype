from dataclasses import dataclass

import torch
import torch.nn as nn
from torchvision.models import (
    EfficientNet_B0_Weights,
    ResNet18_Weights,
    ResNet50_Weights,
    efficientnet_b0,
    resnet18,
    resnet50,
)


@dataclass
class ModelConfig:
    image_size: int = 128
    in_channels: int = 1
    embedding_dim: int = 384
    key_bits: int = 256
    dropout: float = 0.25
    backbone: str = "custom_cnn"
    pretrained_backbone: bool = False


def ste_binarize(prob_bits: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    """Straight-through estimator for hard thresholding during training."""
    hard_bits = (prob_bits >= threshold).float()
    return hard_bits + prob_bits - prob_bits.detach()


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class NeuroCryptNet(nn.Module):
    """
    CNN encoder + latent projection + differentiable binarization head.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        self.encoder, enc_dim = self._build_encoder(config)
        self.pool = nn.AdaptiveAvgPool2d((1, 1)) if config.backbone == "custom_cnn" else nn.Identity()
        self.embedding_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(enc_dim, 512),
            nn.LayerNorm(512),
            nn.ReLU(inplace=True),
            nn.Dropout(config.dropout),
            nn.Linear(512, config.embedding_dim),
            nn.LayerNorm(config.embedding_dim),
        )

        self.key_head = nn.Sequential(
            nn.Dropout(config.dropout),
            nn.Linear(config.embedding_dim, config.key_bits),
        )

    @staticmethod
    def _to_rgb_if_needed(x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] == 1:
            return x.repeat(1, 3, 1, 1)
        return x

    def _build_encoder(self, config: ModelConfig):
        backbone = config.backbone.lower()

        if backbone == "custom_cnn":
            encoder = nn.Sequential(
                ConvBlock(config.in_channels, 32),
                ConvBlock(32, 64),
                ConvBlock(64, 128),
                ConvBlock(128, 256),
            )
            return encoder, 256

        if backbone == "resnet18":
            weights = ResNet18_Weights.DEFAULT if config.pretrained_backbone else None
            model = resnet18(weights=weights)
            encoder = nn.Sequential(*list(model.children())[:-1])
            return encoder, model.fc.in_features

        if backbone == "resnet50":
            weights = ResNet50_Weights.DEFAULT if config.pretrained_backbone else None
            model = resnet50(weights=weights)
            encoder = nn.Sequential(*list(model.children())[:-1])
            return encoder, model.fc.in_features

        if backbone == "efficientnet_b0":
            weights = EfficientNet_B0_Weights.DEFAULT if config.pretrained_backbone else None
            model = efficientnet_b0(weights=weights)
            encoder = nn.Sequential(model.features, model.avgpool)
            return encoder, model.classifier[1].in_features

        raise ValueError(f"Unsupported backbone: {config.backbone}")

    def forward(self, x: torch.Tensor, temperature: float = 1.0) -> dict:
        if self.config.backbone != "custom_cnn":
            x = self._to_rgb_if_needed(x)

        feat = self.encoder(x)
        pooled = self.pool(feat)
        embedding = self.embedding_head(pooled)

        logits = self.key_head(embedding)
        prob_bits = torch.sigmoid(logits / max(temperature, 1e-6))
        ste_bits = ste_binarize(prob_bits)

        return {
            "embedding": embedding,
            "logits": logits,
            "prob_bits": prob_bits,
            "ste_bits": ste_bits,
        }
