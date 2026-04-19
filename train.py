"""
NeuroCrypt training pipeline — paper-aligned implementation.

Implements the full training procedure from Sharma et al. (IEEE Access, 2025):
  L_total = λ1·L_entropy + λ2·L_rep + λ3·L_cls  (Eq. 8)

Where:
  L_entropy : Shannon entropy regularization (Eq. 5)
  L_rep     : Supervised contrastive + triplet loss (Eq. 6)
  L_cls     : Cross-entropy classification loss (Eq. 7)

Plus stability loss and orthogonality regularizer from Section III-B-1.

Training schedule (Section V-B):
  - Adam optimizer, LR = 1e-4
  - Cosine annealing with warm restarts, min_lr = 1e-6
  - Batch size = 128 (64 for 4GB VRAM GPUs)
  - 200 epochs
  - Temperature α annealing: 1.0 → 10.0 over first 50 epochs
"""

import argparse
import copy
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset, Subset

from keygen import hamming_distance, key_entropy_bits, key_min_entropy_bits
from model import ModelConfig, NeuroCryptNet

try:
    from PIL import Image
except Exception as exc:
    raise ImportError("Pillow is required. Install with: pip install pillow") from exc

try:
    from torchvision import transforms
except Exception as exc:
    raise ImportError("torchvision is required. Install with: pip install torchvision") from exc

try:
    import matplotlib.pyplot as plt

    MATPLOTLIB_AVAILABLE = True
except Exception:
    plt = None
    MATPLOTLIB_AVAILABLE = False


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Paper-aligned data augmentation (Section V-A)
# ---------------------------------------------------------------------------

def paper_augmentation_tensor(img: torch.Tensor, noise_std: float = 0.08) -> torch.Tensor:
    """
    Paper augmentation pipeline applied to a [C,H,W] tensor:
      - Gaussian noise injection
      - Random shift (translation)
      - Random blur
      - Random brightness/contrast jitter
      - Random small occlusion patch
    """
    # Gaussian noise
    noisy = img + noise_std * torch.randn_like(img)

    # Random translation (shift)
    if random.random() < 0.6:
        noisy = torch.roll(noisy, shifts=random.randint(-3, 3), dims=1)
        noisy = torch.roll(noisy, shifts=random.randint(-3, 3), dims=2)

    # Random blur
    if random.random() < 0.3:
        noisy = F.avg_pool2d(noisy.unsqueeze(0), kernel_size=3, stride=1, padding=1).squeeze(0)

    # Brightness jitter (paper: "brightness jittering")
    if random.random() < 0.4:
        brightness_factor = 1.0 + random.uniform(-0.15, 0.15)
        noisy = noisy * brightness_factor

    # Contrast jitter
    if random.random() < 0.3:
        mean_val = noisy.mean()
        contrast_factor = 1.0 + random.uniform(-0.2, 0.2)
        noisy = (noisy - mean_val) * contrast_factor + mean_val

    # Random occlusion (paper: "random occlusions")
    if random.random() < 0.2:
        c, h, w = noisy.shape
        oh = random.randint(4, max(5, h // 8))
        ow = random.randint(4, max(5, w // 8))
        y0 = random.randint(0, h - oh)
        x0 = random.randint(0, w - ow)
        noisy[:, y0:y0 + oh, x0:x0 + ow] = 0.0

    # Random horizontal flip
    if random.random() < 0.5:
        noisy = torch.flip(noisy, dims=[2])

    return torch.clamp(noisy, 0.0, 1.0)


class SyntheticFingerprintDataset(Dataset):
    """
    Placeholder biometric dataset with per-user fingerprint-like textures.
    Returns two augmented views for contrastive/stability training.
    """

    def __init__(
        self,
        num_users: int = 40,
        samples_per_user: int = 12,
        image_size: int = 128,
        noise_std: float = 0.08,
        augmentation: str = "paper",
    ):
        self.num_users = num_users
        self.samples_per_user = samples_per_user
        self.image_size = image_size
        self.noise_std = noise_std
        self.augmentation = augmentation

        rng = np.random.default_rng(123)
        self.user_params = []
        for _ in range(num_users):
            self.user_params.append(
                {
                    "f1": rng.uniform(14.0, 30.0),
                    "f2": rng.uniform(18.0, 40.0),
                    "theta": rng.uniform(0.0, np.pi),
                    "phase": rng.uniform(0.0, 2.0 * np.pi),
                }
            )

    def __len__(self) -> int:
        return self.num_users * self.samples_per_user

    def _render(self, user_id: int, jitter: float) -> torch.Tensor:
        p = self.user_params[user_id]
        h = w = self.image_size
        ys = torch.linspace(-1.0, 1.0, h).unsqueeze(1).repeat(1, w)
        xs = torch.linspace(-1.0, 1.0, w).unsqueeze(0).repeat(h, 1)

        theta = p["theta"] + 0.07 * jitter
        xr = xs * np.cos(theta) - ys * np.sin(theta)
        yr = xs * np.sin(theta) + ys * np.cos(theta)

        ridge = 0.5 + 0.28 * torch.sin(p["f1"] * xr + p["phase"] + 0.9 * jitter)
        ridge += 0.18 * torch.sin(p["f2"] * (xr * yr + 0.15))
        radial = torch.sqrt(xs**2 + ys**2)
        arch = 0.1 * torch.cos((8.0 + 2.0 * jitter) * radial)
        img = torch.clamp(ridge + arch, 0.0, 1.0)
        return img.unsqueeze(0)

    def _augment(self, clean: torch.Tensor) -> torch.Tensor:
        if self.augmentation == "paper":
            return paper_augmentation_tensor(clean, self.noise_std)
        # Basic augmentation (legacy)
        noisy = clean + self.noise_std * torch.randn_like(clean)
        if random.random() < 0.6:
            noisy = torch.roll(noisy, shifts=random.randint(-2, 2), dims=1)
            noisy = torch.roll(noisy, shifts=random.randint(-2, 2), dims=2)
        if random.random() < 0.35:
            noisy = F.avg_pool2d(noisy.unsqueeze(0), kernel_size=3, stride=1, padding=1).squeeze(0)
        return torch.clamp(noisy, 0.0, 1.0)

    @staticmethod
    def normalize(x: torch.Tensor) -> torch.Tensor:
        return (x - 0.5) / 0.5

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        user_id = idx // self.samples_per_user
        jitter = (idx % self.samples_per_user) / max(1, self.samples_per_user - 1)
        base = self._render(user_id, jitter)
        view_a = self._augment(base)
        view_b = self._augment(base)
        return self.normalize(view_a), self.normalize(view_b), user_id


class FolderBiometricDataset(Dataset):
    """
    Expects: root/identity_name/image_files...
    Works with LFW, FaceScrub, or any per-identity folder structure.
    """

    def __init__(
        self,
        root: str,
        image_size: int = 128,
        grayscale: bool = True,
        noise_std: float = 0.05,
        augmentation: str = "paper",
    ):
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(f"Dataset root not found: {self.root}")

        self.image_size = image_size
        self.grayscale = grayscale
        self.noise_std = noise_std
        self.augmentation = augmentation

        self.items: List[Tuple[Path, int]] = []
        class_dirs = [p for p in self.root.iterdir() if p.is_dir()]
        class_dirs.sort(key=lambda p: p.name)

        valid_ext = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
        for label, cls_dir in enumerate(class_dirs):
            for file in cls_dir.rglob("*"):
                if file.is_file() and file.suffix.lower() in valid_ext:
                    self.items.append((file, label))

        if not self.items:
            raise ValueError(f"No images found in: {self.root}")

        self.num_users = len(class_dirs)

        if grayscale:
            self.base_transform = transforms.Compose(
                [
                    transforms.Grayscale(num_output_channels=1),
                    transforms.Resize((image_size, image_size)),
                    transforms.ToTensor(),
                ]
            )
        else:
            self.base_transform = transforms.Compose(
                [
                    transforms.Resize((image_size, image_size)),
                    transforms.ToTensor(),
                ]
            )

    @staticmethod
    def normalize(x: torch.Tensor) -> torch.Tensor:
        return (x - 0.5) / 0.5

    def _augment(self, x: torch.Tensor) -> torch.Tensor:
        if self.augmentation == "paper":
            return paper_augmentation_tensor(x, self.noise_std)
        y = x + self.noise_std * torch.randn_like(x)
        if random.random() < 0.5:
            y = torch.roll(y, shifts=random.randint(-2, 2), dims=1)
            y = torch.roll(y, shifts=random.randint(-2, 2), dims=2)
        if random.random() < 0.35:
            y = F.avg_pool2d(y.unsqueeze(0), kernel_size=3, stride=1, padding=1).squeeze(0)
        return torch.clamp(y, 0.0, 1.0)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        path, label = self.items[idx]
        img = Image.open(path).convert("RGB")
        base = self.base_transform(img)
        view_a = self._augment(base)
        view_b = self._augment(base)
        return self.normalize(view_a), self.normalize(view_b), label


def split_train_eval(dataset: Dataset, eval_ratio: float, seed: int) -> Tuple[Subset, Subset]:
    n = len(dataset)
    indices = list(range(n))
    rng = random.Random(seed)
    rng.shuffle(indices)
    n_eval = max(1, int(n * eval_ratio))
    eval_idx = indices[:n_eval]
    train_idx = indices[n_eval:]
    if len(train_idx) == 0:
        train_idx = eval_idx
    return Subset(dataset, train_idx), Subset(dataset, eval_idx)


# ---------------------------------------------------------------------------
# Loss functions — matching paper Eq. 5, 6, 7, 8
# ---------------------------------------------------------------------------

def supervised_contrastive_loss(embeddings: torch.Tensor, labels: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    """Paper Eq. 6 (contrastive component): SupCon loss."""
    z = F.normalize(embeddings, p=2, dim=1)
    logits = torch.matmul(z, z.T) / temperature
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()

    labels = labels.view(-1, 1)
    mask_pos = torch.eq(labels, labels.T).float().to(embeddings.device)
    mask_self = torch.eye(mask_pos.size(0), device=embeddings.device)
    mask_pos = mask_pos - mask_self

    exp_logits = torch.exp(logits) * (1.0 - mask_self)
    log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-12)

    pos_count = mask_pos.sum(dim=1)
    mean_log_prob_pos = (mask_pos * log_prob).sum(dim=1) / (pos_count + 1e-12)
    valid = pos_count > 0
    if valid.sum() == 0:
        return torch.tensor(0.0, device=embeddings.device)
    return -mean_log_prob_pos[valid].mean()


def batch_hard_triplet_loss(embeddings: torch.Tensor, labels: torch.Tensor, margin: float = 0.7) -> torch.Tensor:
    """Paper Eq. 6 (triplet component): batch-hard mining."""
    distances = torch.cdist(embeddings, embeddings, p=2)
    losses = []
    for i in range(embeddings.size(0)):
        same = labels == labels[i]
        diff = labels != labels[i]
        same[i] = False
        if same.sum() == 0 or diff.sum() == 0:
            continue
        hardest_pos = distances[i][same].max()
        hardest_neg = distances[i][diff].min()
        losses.append(F.relu(hardest_pos - hardest_neg + margin))
    if not losses:
        return torch.tensor(0.0, device=embeddings.device)
    return torch.stack(losses).mean()


def entropy_regularization(prob_bits: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Paper Eq. 5: L_entropy = -1/N Σ H(Ki)

    Encourages per-bit distributions to approximate uniformity.
    Returns penalty value (lower is better entropy → higher loss when entropy is low).
    """
    p = prob_bits.mean(dim=0).clamp(eps, 1.0 - eps)
    entropy = -(p * torch.log2(p) + (1.0 - p) * torch.log2(1.0 - p))
    return 1.0 - entropy.mean()


def stability_loss(view_a_probs: torch.Tensor, view_b_probs: torch.Tensor) -> torch.Tensor:
    """Intra-user key consistency: BCE between two augmented views."""
    return F.binary_cross_entropy(view_b_probs, view_a_probs.detach())


def classification_loss(cls_logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Paper Eq. 7: L_cls = -Σ yi·log(ŷi), cross-entropy on identity classification."""
    return F.cross_entropy(cls_logits, labels)


def compute_eer(genuine_dist: np.ndarray, impostor_dist: np.ndarray, sweep_points: int = 400) -> Tuple[float, float]:
    thresholds = np.linspace(0.0, 1.0, sweep_points)
    best_gap = 1.0
    best_eer = 1.0
    best_thr = 0.5

    for thr in thresholds:
        far = float(np.mean(impostor_dist <= thr)) if len(impostor_dist) else 1.0
        frr = float(np.mean(genuine_dist > thr)) if len(genuine_dist) else 1.0
        gap = abs(far - frr)
        if gap < best_gap:
            best_gap = gap
            best_eer = 0.5 * (far + frr)
            best_thr = float(thr)

    return best_eer, best_thr


def evaluate_metrics(
    model: nn.Module,
    eval_loader: DataLoader,
    device: torch.device,
    fixed_threshold: float,
    max_impostor_pairs: int = 3000,
) -> Dict[str, float]:
    model.eval()

    keys_a = []
    keys_b = []
    labels_all = []

    with torch.no_grad():
        for view_a, view_b, labels in eval_loader:
            view_a = view_a.to(device)
            view_b = view_b.to(device)

            out_a = model(view_a)
            out_b = model(view_b)

            bits_a = (out_a["prob_bits"].cpu().numpy() >= 0.5).astype(np.uint8)
            bits_b = (out_b["prob_bits"].cpu().numpy() >= 0.5).astype(np.uint8)

            keys_a.append(bits_a)
            keys_b.append(bits_b)
            labels_all.append(labels.numpy())

    keys_a = np.concatenate(keys_a, axis=0)
    keys_b = np.concatenate(keys_b, axis=0)
    labels = np.concatenate(labels_all, axis=0)

    genuine_dist = np.array(
        [hamming_distance(keys_a[i], keys_b[i]) / keys_a.shape[1] for i in range(keys_a.shape[0])],
        dtype=np.float32,
    )

    impostor_dist_list: List[float] = []
    rng = np.random.default_rng(123)
    n = keys_a.shape[0]
    attempts = 0
    while len(impostor_dist_list) < max_impostor_pairs and attempts < max_impostor_pairs * 20:
        i, j = rng.choice(n, size=2, replace=False)
        attempts += 1
        if labels[i] == labels[j]:
            continue
        impostor_dist_list.append(hamming_distance(keys_a[i], keys_b[j]) / keys_a.shape[1])

    impostor_dist = np.array(impostor_dist_list, dtype=np.float32)

    ber = float(genuine_dist.mean()) if len(genuine_dist) else 1.0
    stability = float((1.0 - genuine_dist).mean()) if len(genuine_dist) else 0.0
    entropy = key_entropy_bits(keys_a)
    min_entropy = key_min_entropy_bits(keys_a)

    far = float(np.mean(impostor_dist <= fixed_threshold)) if len(impostor_dist) else 1.0
    frr = float(np.mean(genuine_dist > fixed_threshold)) if len(genuine_dist) else 1.0
    gar = 1.0 - frr

    eer, eer_threshold = compute_eer(genuine_dist, impostor_dist)

    return {
        "key_stability": stability,
        "bit_entropy": float(entropy),
        "min_entropy": float(min_entropy),
        "ber": ber,
        "far": far,
        "frr": frr,
        "gar": gar,
        "eer": float(eer),
        "eer_threshold": float(eer_threshold),
    }


def build_dataset(args: argparse.Namespace) -> Dataset:
    augmentation = getattr(args, "augmentation", "paper")
    if args.dataset == "folder":
        if not args.dataset_root:
            raise ValueError("--dataset-root is required when --dataset folder")
        dataset = FolderBiometricDataset(
            root=args.dataset_root,
            image_size=args.image_size,
            grayscale=args.grayscale,
            noise_std=args.noise_std,
            augmentation=augmentation,
        )
    else:
        dataset = SyntheticFingerprintDataset(
            num_users=args.num_users,
            samples_per_user=args.samples_per_user,
            image_size=args.image_size,
            noise_std=args.noise_std,
            augmentation=augmentation,
        )
    return dataset


def objective_from_metrics(metrics: Dict[str, float], target_entropy: float, entropy_weight: float) -> float:
    entropy_gap = max(0.0, target_entropy - metrics["bit_entropy"])
    return metrics["eer"] + 0.25 * metrics["far"] + 0.15 * metrics["frr"] + entropy_weight * entropy_gap


def save_history_files(history: List[Dict[str, float]], output_dir: Path, run_name: str) -> Tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{run_name}_history.csv"
    json_path = output_dir / f"{run_name}_history.json"

    fieldnames = sorted(history[0].keys()) if history else []
    if history:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(history)

        with json_path.open("w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

    return csv_path, json_path


def save_training_plot(history: List[Dict[str, float]], output_dir: Path, run_name: str) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_path = output_dir / f"{run_name}_curves.png"
    if not history or not MATPLOTLIB_AVAILABLE:
        return plot_path

    epochs = [int(h["epoch"]) for h in history]
    train_loss = [h["train_loss"] for h in history]
    eer = [h["eer"] for h in history]
    far = [h["far"] for h in history]
    frr = [h["frr"] for h in history]
    entropy = [h["bit_entropy"] for h in history]
    min_entropy = [h["min_entropy"] for h in history]
    objective = [h["objective"] for h in history]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    axes[0, 0].plot(epochs, train_loss, label="train_loss", color="#005f73")
    axes[0, 0].set_title("Training Loss")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].legend()

    axes[0, 1].plot(epochs, eer, label="EER", color="#bb3e03")
    axes[0, 1].plot(epochs, far, label="FAR", color="#ca6702")
    axes[0, 1].plot(epochs, frr, label="FRR", color="#ee9b00")
    axes[0, 1].set_title("Validation Error Curves")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].legend()

    axes[1, 0].plot(epochs, entropy, label="Shannon Entropy", color="#0a9396")
    axes[1, 0].plot(epochs, min_entropy, label="Min-Entropy", color="#94d2bd")
    axes[1, 0].axhline(1.0, linestyle="--", linewidth=1.0, color="#001219")
    axes[1, 0].set_title("Bit Entropy (Paper Figure 3)")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].legend()

    axes[1, 1].plot(epochs, objective, label="selection_objective", color="#9b2226")
    axes[1, 1].set_title("Model Selection Objective")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].legend()

    fig.tight_layout()
    fig.savefig(plot_path, dpi=160)
    plt.close(fig)
    return plot_path


def train_once(args: argparse.Namespace, run_name: str, epochs: int) -> Dict:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = build_dataset(args)
    train_set, eval_set = split_train_eval(dataset, eval_ratio=args.eval_ratio, seed=args.seed)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=False)
    eval_loader = DataLoader(eval_set, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # Auto-detect num_classes from dataset
    num_classes = getattr(args, "num_classes", 0)
    cls_enabled = getattr(args, "lambda_cls", 0.0) > 0
    if cls_enabled and num_classes <= 0:
        if hasattr(dataset, "num_users"):
            num_classes = dataset.num_users
        else:
            num_classes = 0
            cls_enabled = False

    quantization_mode = getattr(args, "quantization_mode", "tanh_paper")

    config = ModelConfig(
        image_size=args.image_size,
        in_channels=1 if args.grayscale else 3,
        embedding_dim=args.embedding_dim,
        key_bits=args.key_bits,
        dropout=args.dropout,
        backbone=args.backbone,
        pretrained_backbone=args.pretrained_backbone,
        quantization_mode=quantization_mode,
        alpha_start=getattr(args, "alpha_start", 1.0),
        alpha_end=getattr(args, "alpha_end", 10.0),
        alpha_anneal_epochs=getattr(args, "alpha_anneal_epochs", 50),
        num_classes=num_classes,
        cls_head_enabled=cls_enabled,
        ortho_reg_enabled=getattr(args, "lambda_ortho", 0.0) > 0,
    )
    model = NeuroCryptNet(config).to(device)

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if args.scheduler == "cosine_restart":
        scheduler = CosineAnnealingWarmRestarts(
            optimizer,
            T_0=args.cosine_t0,
            T_mult=args.cosine_tmult,
            eta_min=args.min_lr,
        )
    else:
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=args.lr_decay,
            patience=args.lr_patience,
            min_lr=args.min_lr,
        )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    best_state = None
    best_metrics = None
    best_epoch = 0
    best_objective = float("inf")
    no_improve = 0

    history: List[Dict[str, float]] = []

    lambda_cls = getattr(args, "lambda_cls", 0.0)
    lambda_ortho = getattr(args, "lambda_ortho", 0.0)

    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("=" * 80)
    print("NeuroCrypt Training — Paper-Aligned Pipeline")
    print("=" * 80)
    print(f"Run: {run_name}")
    print(f"Device: {device}")
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_mem / (1024**3)
        print(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM)")
    print(f"Dataset mode: {args.dataset}")
    print(f"Backbone: {args.backbone}, pretrained={args.pretrained_backbone}")
    print(f"Quantization: {quantization_mode}")
    print(f"Train samples: {len(train_set)}, Eval samples: {len(eval_set)}")
    print(f"Trainable parameters: {param_count:,}")
    print(f"Loss weights: L_supcon={args.lambda_supcon}, L_triplet={args.lambda_triplet}, "
          f"L_entropy={args.lambda_entropy}, L_stability={args.lambda_stability}, "
          f"L_cls={lambda_cls}, L_ortho={lambda_ortho}")
    print()

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        epoch_components = defaultdict(float)

        for view_a, view_b, labels in train_loader:
            view_a = view_a.to(device)
            view_b = view_b.to(device)
            labels = labels.to(device)

            out_a = model(view_a, epoch=epoch)
            out_b = model(view_b, epoch=epoch)

            emb_join = torch.cat([out_a["embedding"], out_b["embedding"]], dim=0)
            labels_join = torch.cat([labels, labels], dim=0)

            # L_rep (Eq. 6): contrastive + triplet
            loss_supcon = supervised_contrastive_loss(emb_join, labels_join, temperature=args.supcon_temp)
            loss_triplet = 0.5 * (
                batch_hard_triplet_loss(out_a["embedding"], labels, margin=args.triplet_margin)
                + batch_hard_triplet_loss(out_b["embedding"], labels, margin=args.triplet_margin)
            )

            # L_entropy (Eq. 5)
            loss_entropy = 0.5 * (
                entropy_regularization(out_a["prob_bits"]) + entropy_regularization(out_b["prob_bits"])
            )

            # Stability loss
            loss_stab = stability_loss(out_a["prob_bits"], out_b["prob_bits"])

            # Total loss: λ1·L_entropy + λ2·L_rep + stability  (Eq. 8 extended)
            loss = (
                args.lambda_supcon * loss_supcon
                + args.lambda_triplet * loss_triplet
                + args.lambda_entropy * loss_entropy
                + args.lambda_stability * loss_stab
            )

            # L_cls (Eq. 7) — classification head
            if cls_enabled and "cls_logits" in out_a:
                cls_logits_join = torch.cat([out_a["cls_logits"], out_b["cls_logits"]], dim=0)
                loss_cls = classification_loss(cls_logits_join, labels_join)
                loss = loss + lambda_cls * loss_cls
                epoch_components["cls"] += loss_cls.item()

            # R_ortho (Section III-B-1)
            if lambda_ortho > 0 and config.ortho_reg_enabled:
                loss_ortho = model.orthogonality_loss()
                loss = loss + lambda_ortho * loss_ortho
                epoch_components["ortho"] += loss_ortho.item()

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            epoch_loss += loss.item()
            epoch_components["supcon"] += loss_supcon.item()
            epoch_components["triplet"] += loss_triplet.item()
            epoch_components["entropy"] += loss_entropy.item()
            epoch_components["stability"] += loss_stab.item()

        metrics = evaluate_metrics(
            model=model,
            eval_loader=eval_loader,
            device=device,
            fixed_threshold=args.accept_threshold,
            max_impostor_pairs=args.eval_impostor_pairs,
        )

        objective = objective_from_metrics(
            metrics=metrics,
            target_entropy=args.target_entropy,
            entropy_weight=args.objective_entropy_weight,
        )
        if args.scheduler == "cosine_restart":
            scheduler.step(epoch - 1)
        else:
            scheduler.step(objective)

        lr_now = float(optimizer.param_groups[0]["lr"])
        denom = max(1, len(train_loader))

        # Track alpha if using paper mode
        alpha_now = model.compute_alpha(epoch) if quantization_mode == "tanh_paper" else 0.0

        row = {
            "epoch": epoch,
            "train_loss": epoch_loss / denom,
            "alpha": alpha_now,
            "loss_supcon": epoch_components["supcon"] / denom,
            "loss_triplet": epoch_components["triplet"] / denom,
            "loss_entropy": epoch_components["entropy"] / denom,
            "loss_stability": epoch_components["stability"] / denom,
            "loss_cls": epoch_components.get("cls", 0.0) / denom,
            "loss_ortho": epoch_components.get("ortho", 0.0) / denom,
            "objective": objective,
            "lr": lr_now,
        }
        row.update(metrics)
        history.append(row)

        print(
            f"Epoch {epoch:03d} | loss={row['train_loss']:.4f} "
            f"| Lsup={row['loss_supcon']:.4f} | Ltri={row['loss_triplet']:.4f} "
            f"| Lent={row['loss_entropy']:.4f} | Lstab={row['loss_stability']:.4f} "
            f"| Lcls={row['loss_cls']:.4f} | alpha={alpha_now:.2f} | lr={lr_now:.2e}"
        )
        print(
            f"            metrics: stability={metrics['key_stability']:.4f} entropy={metrics['bit_entropy']:.4f} "
            f"minH={metrics['min_entropy']:.4f} BER={metrics['ber']:.4f} GAR={metrics['gar']:.4f} "
            f"FAR={metrics['far']:.4f} FRR={metrics['frr']:.4f} EER={metrics['eer']:.4f}@thr={metrics['eer_threshold']:.3f} "
            f"objective={objective:.4f}"
        )

        if objective + args.early_min_delta < best_objective:
            best_objective = objective
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            best_metrics = dict(metrics)
            no_improve = 0
        else:
            no_improve += 1

        if args.early_stopping and no_improve >= args.early_patience:
            print(
                f"Early stopping at epoch {epoch}; no objective improvement for {args.early_patience} epochs."
            )
            break

    if best_state is None:
        best_state = copy.deepcopy(model.state_dict())
        best_metrics = history[-1] if history else {}
        best_epoch = len(history)

    model.load_state_dict(best_state)

    best_ckpt_path = out_dir / f"{run_name}_best.pt"
    final_ckpt_path = out_dir / f"{run_name}_final.pt"
    default_ckpt_path = out_dir / "neurocrypt_checkpoint.pt"

    payload = {
        "model_state": model.state_dict(),
        "config": config.__dict__,
        "args": vars(args),
        "best_epoch": best_epoch,
        "best_metrics": best_metrics,
        "history_len": len(history),
    }
    torch.save(payload, best_ckpt_path)
    if not args.skip_default_checkpoint:
        torch.save(payload, default_ckpt_path)

    final_payload = {
        "model_state": copy.deepcopy(model.state_dict()),
        "config": config.__dict__,
        "args": vars(args),
        "best_epoch": best_epoch,
        "best_metrics": best_metrics,
        "history_len": len(history),
    }
    torch.save(final_payload, final_ckpt_path)

    csv_path, json_path = save_history_files(history, out_dir, run_name)
    plot_path = save_training_plot(history, out_dir, run_name)

    if not MATPLOTLIB_AVAILABLE:
        print("[Plot] matplotlib not available; skipping curve plot image.")

    print(f"Saved best checkpoint: {best_ckpt_path}")
    if not args.skip_default_checkpoint:
        print(f"Saved default checkpoint: {default_ckpt_path}")
    print(f"Saved final checkpoint: {final_ckpt_path}")
    print(f"Saved history CSV: {csv_path}")
    print(f"Saved history JSON: {json_path}")
    if MATPLOTLIB_AVAILABLE:
        print(f"Saved training curves: {plot_path}")

    return {
        "run_name": run_name,
        "best_epoch": best_epoch,
        "best_metrics": best_metrics,
        "best_objective": best_objective,
        "history": history,
        "best_checkpoint": str(best_ckpt_path),
        "plot_path": str(plot_path),
    }


def sampled_tuning_configs(base_args: argparse.Namespace, trials: int) -> List[Dict]:
    rng = random.Random(base_args.seed)

    lr_space = [3e-4, 6e-4, 1e-3, 1.5e-3, 2e-3]
    dropout_space = [0.15, 0.2, 0.25, 0.3]
    supcon_temp_space = [0.05, 0.07, 0.1]
    margin_space = [0.5, 0.7, 0.9]
    lambda_sup_space = [0.8, 1.0, 1.2]
    lambda_tri_space = [0.4, 0.6, 0.8]
    lambda_ent_space = [0.6, 0.8, 1.0]
    lambda_stab_space = [0.9, 1.1, 1.3]

    configs = []
    for _ in range(trials):
        cfg = {
            "lr": rng.choice(lr_space),
            "dropout": rng.choice(dropout_space),
            "supcon_temp": rng.choice(supcon_temp_space),
            "triplet_margin": rng.choice(margin_space),
            "lambda_supcon": rng.choice(lambda_sup_space),
            "lambda_triplet": rng.choice(lambda_tri_space),
            "lambda_entropy": rng.choice(lambda_ent_space),
            "lambda_stability": rng.choice(lambda_stab_space),
        }
        configs.append(cfg)
    return configs


def run_auto_tune_and_train(args: argparse.Namespace) -> Dict:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tuning_results = []
    best_trial = None
    best_obj = float("inf")

    configs = sampled_tuning_configs(args, args.auto_tune_trials)
    print(f"Auto-tuning enabled with {len(configs)} trials")

    for idx, cfg in enumerate(configs, start=1):
        trial_args = copy.deepcopy(args)
        for k, v in cfg.items():
            setattr(trial_args, k, v)

        trial_name = f"tune_trial_{idx:02d}"
        print("=" * 80)
        print(f"Starting {trial_name} with config: {cfg}")
        result = train_once(trial_args, run_name=trial_name, epochs=args.auto_tune_epochs)

        obj = result["best_objective"]
        tuning_results.append(
            {
                "trial": trial_name,
                "objective": obj,
                "best_epoch": result["best_epoch"],
                "best_metrics": result["best_metrics"],
                "config": cfg,
            }
        )

        if obj < best_obj:
            best_obj = obj
            best_trial = tuning_results[-1]

    tuning_path = out_dir / "tuning_results.json"
    with tuning_path.open("w", encoding="utf-8") as f:
        json.dump(tuning_results, f, indent=2)

    if best_trial is None:
        raise RuntimeError("Auto-tuning did not produce any trial result")

    print("=" * 80)
    print(f"Best trial: {best_trial['trial']} with objective={best_trial['objective']:.4f}")
    print(f"Best trial metrics: {best_trial['best_metrics']}")

    final_args = copy.deepcopy(args)
    for k, v in best_trial["config"].items():
        setattr(final_args, k, v)

    final_name = "neurocrypt_best_tuned"
    final_result = train_once(final_args, run_name=final_name, epochs=args.final_epochs)

    summary = {
        "best_trial": best_trial,
        "final_run": {
            "run_name": final_result["run_name"],
            "best_epoch": final_result["best_epoch"],
            "best_metrics": final_result["best_metrics"],
            "best_objective": final_result["best_objective"],
            "best_checkpoint": final_result["best_checkpoint"],
            "plot_path": final_result["plot_path"],
        },
        "tuning_results_path": str(tuning_path),
    }

    summary_path = out_dir / "training_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved tuning summary: {summary_path}")

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="NeuroCrypt training with paper-aligned losses and quantization"
    )

    # Dataset
    parser.add_argument("--dataset", type=str, default="synthetic", choices=["synthetic", "folder"])
    parser.add_argument("--dataset-root", type=str, default="")
    parser.add_argument("--grayscale", action="store_true", help="Use grayscale preprocessing")
    parser.add_argument("--augmentation", type=str, default="paper", choices=["basic", "paper"],
                        help="Augmentation level: 'basic' (legacy) or 'paper' (full augmentation)")

    # Training
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--seed", type=int, default=13)

    # Architecture
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--embedding-dim", type=int, default=256)
    parser.add_argument("--key-bits", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument(
        "--backbone",
        type=str,
        default="custom_cnn",
        choices=["custom_cnn", "resnet18", "resnet50", "efficientnet_b0"],
    )
    parser.add_argument("--pretrained-backbone", action="store_true")

    # Quantization (paper Section III-B)
    parser.add_argument("--quantization-mode", type=str, default="tanh_paper",
                        choices=["ste", "tanh_paper"],
                        help="Quantization: 'ste' (original) or 'tanh_paper' (paper-exact)")
    parser.add_argument("--alpha-start", type=float, default=1.0)
    parser.add_argument("--alpha-end", type=float, default=10.0)
    parser.add_argument("--alpha-anneal-epochs", type=int, default=50)

    # Temperature (for STE mode backward compat)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--temperature-end", type=float, default=0.85)
    parser.add_argument("--temp-anneal-epochs", type=int, default=0)

    # Loss coefficients (paper Eq. 8: λ1=1.0, λ2=1.0, λ3=0.5)
    parser.add_argument("--supcon-temp", type=float, default=0.1)
    parser.add_argument("--triplet-margin", type=float, default=0.5)
    parser.add_argument("--noise-std", type=float, default=0.08)
    parser.add_argument("--lambda-supcon", type=float, default=1.0)
    parser.add_argument("--lambda-triplet", type=float, default=0.5)
    parser.add_argument("--lambda-entropy", type=float, default=1.0)
    parser.add_argument("--lambda-stability", type=float, default=0.5)
    parser.add_argument("--lambda-cls", type=float, default=0.5,
                        help="Paper λ3: classification loss weight (0 to disable)")
    parser.add_argument("--lambda-ortho", type=float, default=0.01,
                        help="Orthogonality regularizer weight (Section III-B-1)")
    parser.add_argument("--num-classes", type=int, default=0,
                        help="Number of identity classes (0 = auto-detect from dataset)")

    # Synthetic dataset
    parser.add_argument("--num-users", type=int, default=40)
    parser.add_argument("--samples-per-user", type=int, default=12)
    parser.add_argument("--eval-ratio", type=float, default=0.2)

    # Evaluation
    parser.add_argument("--accept-threshold", type=float, default=0.18)
    parser.add_argument("--eval-impostor-pairs", type=int, default=2500)
    parser.add_argument("--target-entropy", type=float, default=0.9)
    parser.add_argument("--objective-entropy-weight", type=float, default=0.25)

    # LR scheduler
    parser.add_argument("--scheduler", type=str, default="cosine_restart",
                        choices=["plateau", "cosine_restart"])
    parser.add_argument("--lr-decay", type=float, default=0.5)
    parser.add_argument("--lr-patience", type=int, default=3)
    parser.add_argument("--min-lr", type=float, default=1.0e-6)
    parser.add_argument("--cosine-t0", type=int, default=10)
    parser.add_argument("--cosine-tmult", type=int, default=2)

    # Early stopping
    parser.add_argument("--early-stopping", action="store_true")
    parser.add_argument("--early-patience", type=int, default=6)
    parser.add_argument("--early-min-delta", type=float, default=1.0e-4)

    # Auto-tuning
    parser.add_argument("--auto-tune-trials", type=int, default=0)
    parser.add_argument("--auto-tune-epochs", type=int, default=8)
    parser.add_argument("--final-epochs", type=int, default=24)

    # Output
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--run-name", type=str, default="neurocrypt_single_run")
    parser.add_argument("--skip-default-checkpoint", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.auto_tune_trials > 0:
        run_auto_tune_and_train(args)
    else:
        train_once(args, run_name=args.run_name, epochs=args.epochs)


if __name__ == "__main__":
    main()
