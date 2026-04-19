# NeuroCrypt: Model Reuse Guide

## How Checkpoints Work

When you train NeuroCrypt, it saves **checkpoint files** (`.pt` files) in the `outputs/` directory.
These contain everything needed to use the model without retraining:

| File | Purpose |
|------|---------|
| `neurocrypt_checkpoint.pt` | **Default best model** — use this one |
| `neurocrypt_paper_aligned_best.pt` | Best model from paper-aligned training |
| `neurocrypt_paper_aligned_final.pt` | Final epoch model (may not be the best) |

Each checkpoint file contains:
- `model_state` — all trained neural network weights
- `config` — architecture configuration (key_bits, backbone, etc.)
- `args` — training arguments used
- `best_metrics` — evaluation metrics at the best epoch
- `best_epoch` — which epoch was the best

## Loading a Trained Model (No Retraining!)

### Python — Load and use directly

```python
import torch
from model import ModelConfig, NeuroCryptNet

# Load checkpoint
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ckpt = torch.load("outputs/neurocrypt_checkpoint.pt", map_location=device)

# Reconstruct model from saved config
config = ModelConfig(**ckpt["config"])
model = NeuroCryptNet(config).to(device)
model.load_state_dict(ckpt["model_state"])
model.eval()

print(f"Loaded model trained for {ckpt['best_epoch']} epochs")
print(f"Best metrics: {ckpt['best_metrics']}")
```

### Generate a key from an image

```python
from PIL import Image
from torchvision import transforms

# Load and preprocess your biometric image
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),
])

img = Image.open("my_fingerprint.png")
x = transform(img).unsqueeze(0).to(device)  # [1, 1, 128, 128]

# Generate binary key
with torch.no_grad():
    out = model(x)
    key_bits = (out["prob_bits"].cpu().numpy() >= 0.5).astype("uint8").squeeze(0)

print(f"Generated {len(key_bits)}-bit key: {''.join(str(b) for b in key_bits[:64])}...")
```

### Run evaluation on a saved checkpoint

```powershell
# No retraining needed — just loads the checkpoint and evaluates
& .venv\Scripts\python.exe evaluate.py --checkpoint outputs/neurocrypt_checkpoint.pt
```

### Run crypto demo with a saved checkpoint

```powershell
& .venv\Scripts\python.exe crypto_demo.py --checkpoint outputs/neurocrypt_checkpoint.pt
```

## Moving Checkpoints Between Machines

### Step 1: Train on your laptop (RTX 3050)

```powershell
# On your laptop:
.\train_full_paper.ps1 -Dataset synthetic -Epochs 200
```

### Step 2: Copy the checkpoint file

Copy **just the checkpoint file** to your other machine:
```
outputs/neurocrypt_checkpoint.pt        (~6 MB)
```

You can use USB, cloud storage, email, or any file transfer method. The file is about 6 MB.

### Step 3: Use on any machine (no GPU needed for inference!)

```powershell
# On your other machine — inference works on CPU too:
& .venv\Scripts\python.exe evaluate.py --checkpoint outputs/neurocrypt_checkpoint.pt
& .venv\Scripts\python.exe crypto_demo.py --checkpoint outputs/neurocrypt_checkpoint.pt
```

> **Important**: You need the same Python code files (`model.py`, `keygen.py`, etc.) on both machines.
> The easiest way is to clone the entire repository, then just copy the `.pt` checkpoint file.

## Training Once, Using Many Times

The trained model is **deterministic at inference time**. This means:
- Same input image → Same binary key (every time)
- No retraining needed between uses
- Works on CPU or GPU (GPU just makes it faster)
- The `.pt` file is self-contained

### Typical workflow:

```
┌─────────────────────────────────────────────────┐
│  TRAIN (once, on GPU laptop)                    │
│                                                  │
│  .\train_full_paper.ps1                          │
│     → outputs/neurocrypt_checkpoint.pt (6 MB)    │
└──────────────────────┬──────────────────────────┘
                       │
            Copy .pt file to other machines
                       │
     ┌─────────────────┼─────────────────┐
     ▼                 ▼                 ▼
┌──────────┐    ┌──────────┐    ┌──────────┐
│ Machine A│    │ Machine B│    │ Machine C│
│ (CPU)    │    │ (GPU)    │    │ (CPU)    │
│          │    │          │    │          │
│ evaluate │    │ evaluate │    │ evaluate │
│ demo     │    │ demo     │    │ demo     │
│ keygen   │    │ keygen   │    │ keygen   │
└──────────┘    └──────────┘    └──────────┘
```

## What Goes Inside the Checkpoint

```python
checkpoint = {
    "model_state": { ... },      # Neural network weights (the "brain")
    "config": {                   # Architecture blueprint
        "image_size": 128,
        "in_channels": 1,
        "embedding_dim": 256,
        "key_bits": 256,
        "backbone": "custom_cnn",
        "quantization_mode": "tanh_paper",
        ...
    },
    "args": { ... },             # Training arguments (for reference)
    "best_epoch": 17,            # Which epoch was best
    "best_metrics": {            # Performance at best epoch
        "eer": 0.0,
        "bit_entropy": 0.98,
        "key_stability": 0.988,
        ...
    },
}
```

## Resume Training from Checkpoint

If you want to **continue training** from where you left off (e.g., train 100 more epochs):

```python
import torch
from model import ModelConfig, NeuroCryptNet

ckpt = torch.load("outputs/neurocrypt_checkpoint.pt", map_location="cuda")
config = ModelConfig(**ckpt["config"])
model = NeuroCryptNet(config).cuda()
model.load_state_dict(ckpt["model_state"])

# Now you can create an optimizer and continue training
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
model.train()
# ... continue training loop ...
```

## When to Retrain

You only need to retrain when:
- Switching to a **different biometric modality** (e.g., fingerprints → faces)
- Changing **key length** (e.g., 256 → 512 bits)
- Changing **backbone architecture** (e.g., custom_cnn → resnet18)
- Using a **significantly different dataset** quality

You do NOT need to retrain for:
- Running on a different computer
- Evaluating on new images of the same modality
- Running the crypto demo
- Generating keys from new biometric samples
