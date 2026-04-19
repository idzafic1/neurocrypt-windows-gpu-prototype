"""
NeuroCrypt model architecture — paper-aligned implementation.

Implements the full NeuroCrypt pipeline from Sharma et al. (IEEE Access, 2025):
  CNN encoder → 256-dim embedding z → linear projection Dφ(z) → differentiable
  quantization → binary key K ∈ {0,1}^k

Supports two quantization modes:
  - "ste"        : Straight-through estimator (original prototype)
  - "tanh_paper" : Paper-exact tanh(α·(v−μ)) with α annealing 1→10 (Section III-B)

References:
  DOI 10.1109/ACCESS.2025.3628173, Equations (2)-(5)
"""

from dataclasses import dataclass, field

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
    embedding_dim: int = 256          # Paper: "256-dimensional biometric representation z"
    key_bits: int = 256               # Paper: "k = 256" (AES-256 compatible)
    dropout: float = 0.25
    backbone: str = "custom_cnn"
    pretrained_backbone: bool = False

    # --- Paper-specific quantization config (Section III-B) ---
    quantization_mode: str = "tanh_paper"   # "ste" or "tanh_paper"
    alpha_start: float = 1.0                # Paper: α starts at 1.0
    alpha_end: float = 10.0                 # Paper: α annealed to 10.0
    alpha_anneal_epochs: int = 50           # Paper: "over the first 50 epochs"

    # --- Classification head (Section III-C, Eq. 7) ---
    num_classes: int = 0                    # 0 = disabled; set to dataset identity count
    cls_head_enabled: bool = False          # Convenience flag

    # --- Orthogonality regularizer (Section III-B-1) ---
    ortho_reg_enabled: bool = True


# ---------------------------------------------------------------------------
# Quantization functions
# ---------------------------------------------------------------------------

def ste_binarize(prob_bits: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    """Straight-through estimator for hard thresholding during training."""
    hard_bits = (prob_bits >= threshold).float()
    return hard_bits + prob_bits - prob_bits.detach()


def tanh_quantize(
    v: torch.Tensor,
    mu: torch.Tensor,
    alpha: float,
) -> torch.Tensor:
    """
    Paper-exact differentiable quantization (Eq. 4):
      K_hat = tanh(α · (v − μ))

    During inference, replaced by hard sign (Eq. 3):
      K = sign(v − μ)

    Returns values in (-1, +1) during training, mapped to {0,1} at inference.
    """
    return torch.tanh(alpha * (v - mu))


def hard_sign_quantize(v: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
    """Hard sign quantization for inference (Eq. 3): K = sign(v − μ), mapped to {0,1}."""
    return ((v - mu) >= 0).float()


# ---------------------------------------------------------------------------
# CNN building blocks
# ---------------------------------------------------------------------------

class ConvBlock(nn.Module):
    """Double-conv block with BN, ReLU, and 2× downsampling."""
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


# ---------------------------------------------------------------------------
# Main model
# ---------------------------------------------------------------------------

class NeuroCryptNet(nn.Module):
    """
    Full NeuroCrypt pipeline (Figure 1 & 2 of the paper):

    1) CNN encoder            → spatial features
    2) Global average pooling → compact vector
    3) Embedding head         → 256-dim biometric representation z
    4) Key projection Dφ      → k-dim projection v = Wd·z + bd  (Eq. 2)
    5) Quantization           → binary key K  (Eq. 3-4)
    6) (Optional) Classifier  → identity logits for L_cls (Eq. 7)
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        # --- Stage 1: CNN encoder ---
        self.encoder, enc_dim = self._build_encoder(config)
        self.pool = nn.AdaptiveAvgPool2d((1, 1)) if config.backbone == "custom_cnn" else nn.Identity()

        # --- Stage 2: Embedding head → z ∈ R^d ---
        self.embedding_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(enc_dim, 512),
            nn.LayerNorm(512),
            nn.ReLU(inplace=True),
            nn.Dropout(config.dropout),
            nn.Linear(512, config.embedding_dim),
            nn.LayerNorm(config.embedding_dim),
        )

        # --- Stage 3: Key projection Dφ(z) = Wd·z + bd  (Eq. 2) ---
        # Xavier init as specified in paper Section III-B-1
        self.key_head = nn.Sequential(
            nn.Dropout(config.dropout),
            nn.Linear(config.embedding_dim, config.key_bits),
        )
        # Apply Xavier uniform initialization to projection weights
        nn.init.xavier_uniform_(self.key_head[1].weight)
        nn.init.zeros_(self.key_head[1].bias)

        # --- Stage 4: Learnable threshold μ (paper: initialized to empirical median) ---
        if config.quantization_mode == "tanh_paper":
            # μ is learnable, initialized to 0; updated to empirical median after first batch
            self.register_buffer("mu", torch.zeros(config.key_bits))
            self.register_buffer("mu_initialized", torch.tensor(False))

        # --- Stage 5: Optional classification head (Eq. 7) ---
        self.classifier = None
        if config.cls_head_enabled and config.num_classes > 0:
            self.classifier = nn.Linear(config.embedding_dim, config.num_classes)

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

    def compute_alpha(self, epoch: int) -> float:
        """Compute current temperature α from annealing schedule (Section III-B-3)."""
        cfg = self.config
        if cfg.alpha_anneal_epochs <= 0:
            return cfg.alpha_end
        progress = min(1.0, max(0.0, (epoch - 1) / float(cfg.alpha_anneal_epochs)))
        return cfg.alpha_start + (cfg.alpha_end - cfg.alpha_start) * progress

    def orthogonality_loss(self) -> torch.Tensor:
        """
        Orthogonality regularizer on projection weights (Section III-B-1):
          R_ortho = ||Wd · Wd^T − I_k||²_F

        Encourages decorrelated outputs and higher per-bit entropy.
        """
        Wd = self.key_head[1].weight  # shape: [key_bits, embedding_dim]
        WWT = torch.mm(Wd, Wd.t())
        I_k = torch.eye(Wd.shape[0], device=Wd.device)
        return torch.norm(WWT - I_k, p="fro") ** 2

    def forward(
        self,
        x: torch.Tensor,
        epoch: int = 1,
        temperature: float = 1.0,
    ) -> dict:
        """
        Forward pass through the full NeuroCrypt pipeline.

        Args:
            x: Input biometric images [B, C, H, W]
            epoch: Current training epoch (for α annealing in tanh_paper mode)
            temperature: Temperature for STE mode (ignored in tanh_paper mode)

        Returns:
            dict with keys:
                - "embedding":   z ∈ R^d biometric representation
                - "logits":      v = Dφ(z) pre-quantization projection
                - "prob_bits":   soft key bits (for loss computation)
                - "ste_bits":    hard key bits with gradient pass-through
                - "cls_logits":  identity classification logits (if classifier enabled)
        """
        # Handle grayscale → RGB for pretrained backbones
        if self.config.backbone != "custom_cnn":
            x = self._to_rgb_if_needed(x)

        # Stage 1-2: CNN encoder → embedding z
        feat = self.encoder(x)
        pooled = self.pool(feat)
        embedding = self.embedding_head(pooled)

        # Stage 3: Key projection v = Dφ(z)
        logits = self.key_head(embedding)

        # Stage 4: Quantization
        if self.config.quantization_mode == "tanh_paper":
            # Initialize μ to empirical median on first forward pass
            if not self.mu_initialized and self.training:
                with torch.no_grad():
                    self.mu.copy_(logits.detach().median(dim=0).values)
                    self.mu_initialized.fill_(True)

            alpha = self.compute_alpha(epoch)

            if self.training:
                # Training: soft tanh approximation (Eq. 4)
                soft_bits = tanh_quantize(logits, self.mu, alpha)
                # Map from (-1, +1) to (0, 1) for loss computation
                prob_bits = (soft_bits + 1.0) / 2.0
                # STE for hard bits
                hard_bits = hard_sign_quantize(logits, self.mu)
                ste_bits = hard_bits + prob_bits - prob_bits.detach()
            else:
                # Inference: hard sign (Eq. 3)
                hard_bits = hard_sign_quantize(logits, self.mu)
                prob_bits = hard_bits
                ste_bits = hard_bits
        else:
            # Original STE mode (backward compatible)
            prob_bits = torch.sigmoid(logits / max(temperature, 1e-6))
            ste_bits = ste_binarize(prob_bits)

        result = {
            "embedding": embedding,
            "logits": logits,
            "prob_bits": prob_bits,
            "ste_bits": ste_bits,
        }

        # Stage 5: Classification head (if enabled)
        if self.classifier is not None:
            result["cls_logits"] = self.classifier(embedding)

        return result
