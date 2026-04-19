"""
NeuroCrypt BKDF Server — REST API for biometric key derivation and file encryption.

Deploys a trained NeuroCrypt model as a Docker-ready microservice that provides:
  - Enrollment: biometric image → AES-256 key + helper data
  - Authentication: biometric image + helper data → regenerated AES-256 key
  - Encrypt: biometric image + plaintext → ciphertext (using biometric-derived key)
  - Decrypt: biometric image + helper data + ciphertext → plaintext

The model checkpoint is loaded ONCE at startup — no retraining needed.

Usage (local):
    pip install fastapi uvicorn python-multipart
    python server.py --checkpoint outputs/neurocrypt_checkpoint.pt --port 8000

Usage (Docker):
    docker build -t neurocrypt-bkdf .
    docker run -p 8000:8000 -v ./outputs:/app/outputs neurocrypt-bkdf

API docs auto-generated at: http://localhost:8000/docs
"""

import argparse
import base64
import hashlib
import io
import json
import os
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from keygen import (
    FuzzyExtractorConfig,
    bits_to_bytes,
    build_best_fuzzy_extractor,
    hamming_distance,
    hkdf_sha256,
)
from model import ModelConfig, NeuroCryptNet

try:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
except ImportError:
    AESGCM = None

try:
    from fastapi import FastAPI, File, Form, HTTPException, UploadFile
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse
    import uvicorn
except ImportError:
    raise ImportError(
        "FastAPI is required for the server. Install with:\n"
        "  pip install fastapi uvicorn python-multipart"
    )

# ---------------------------------------------------------------------------
# Global model state (loaded once at startup)
# ---------------------------------------------------------------------------
_model: Optional[NeuroCryptNet] = None
_device: Optional[torch.device] = None
_transform = None
_extractor = None
_config: Optional[ModelConfig] = None


def load_checkpoint(ckpt_path: str, force_cpu: bool = False) -> None:
    """Load model checkpoint into global state."""
    global _model, _device, _transform, _extractor, _config

    _device = torch.device("cpu" if force_cpu else ("cuda" if torch.cuda.is_available() else "cpu"))

    ckpt = torch.load(ckpt_path, map_location=_device, weights_only=False)
    _config = ModelConfig(**ckpt["config"])
    _model = NeuroCryptNet(_config).to(_device)
    _model.load_state_dict(ckpt["model_state"])
    _model.eval()

    # Build image transform matching training preprocessing
    if _config.in_channels == 1:
        _transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((_config.image_size, _config.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ])
    else:
        _transform = transforms.Compose([
            transforms.Resize((_config.image_size, _config.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])

    _extractor = build_best_fuzzy_extractor(
        FuzzyExtractorConfig(key_bits=_config.key_bits),
        prefer_bch=True,
    )

    print(f"[Server] Model loaded from {ckpt_path}")
    print(f"[Server] Device: {_device}")
    print(f"[Server] Key bits: {_config.key_bits}")
    print(f"[Server] Backbone: {_config.backbone}")
    print(f"[Server] Quantization: {_config.quantization_mode}")
    print(f"[Server] ECC backend: {_extractor.__class__.__name__}")
    print(f"[Server] Best metrics: {ckpt.get('best_metrics', {})}")


def image_to_key_bits(image_bytes: bytes) -> np.ndarray:
    """Convert raw image bytes to binary key bits using the loaded model."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    x = _transform(img).unsqueeze(0).to(_device)

    with torch.no_grad():
        out = _model(x)

    bits = (out["prob_bits"].cpu().numpy() >= 0.5).astype(np.uint8).squeeze(0)
    return bits


def serialize_helper_data(helper_data: dict) -> dict:
    """Convert helper data to JSON-serializable format."""
    serialized = {}
    for k, v in helper_data.items():
        if isinstance(v, np.ndarray):
            serialized[k] = base64.b64encode(v.tobytes()).decode("ascii")
            serialized[f"_dtype_{k}"] = str(v.dtype)
            serialized[f"_shape_{k}"] = list(v.shape)
        elif isinstance(v, bytes):
            serialized[k] = base64.b64encode(v).decode("ascii")
        elif isinstance(v, (int, float, str, bool)):
            serialized[k] = v
        else:
            serialized[k] = str(v)
    return serialized


def deserialize_helper_data(serialized: dict) -> dict:
    """Convert JSON helper data back to original format."""
    helper = {}
    skip_keys = {k for k in serialized if k.startswith("_dtype_") or k.startswith("_shape_")}

    for k, v in serialized.items():
        if k in skip_keys:
            continue
        dtype_key = f"_dtype_{k}"
        shape_key = f"_shape_{k}"

        if dtype_key in serialized:
            # numpy array
            raw = base64.b64decode(v)
            dtype = np.dtype(serialized[dtype_key])
            shape = tuple(serialized[shape_key])
            helper[k] = np.frombuffer(raw, dtype=dtype).reshape(shape)
        elif isinstance(v, str) and k in ("commitment", "delta", "ecc", "salt"):
            helper[k] = base64.b64decode(v)
        elif isinstance(v, str) and k == "info":
            helper[k] = v.encode("utf-8") if not v.startswith("b'") else eval(v)
        else:
            helper[k] = v

    return helper


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="NeuroCrypt BKDF Server",
    description=(
        "Biometric Key Derivation Function server using trained NeuroCrypt model. "
        "Converts biometric images to AES-256 cryptographic keys via neural embeddings "
        "and fuzzy extraction."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    """Health check — verify model is loaded and ready."""
    return {
        "status": "ok",
        "model_loaded": _model is not None,
        "device": str(_device),
        "key_bits": _config.key_bits if _config else 0,
        "ecc_backend": _extractor.__class__.__name__ if _extractor else "none",
    }


@app.post("/enroll")
async def enroll(biometric: UploadFile = File(...)):
    """
    Enrollment: Generate a cryptographic key and helper data from a biometric image.

    The helper data is public and can be stored alongside the encrypted files.
    The biometric image is NOT stored — only the derived key is used.

    Returns:
        - key_hex: AES-256 key in hex (use this to encrypt)
        - helper_data: public helper data (store this for future key regeneration)
        - key_bits_hash: SHA-256 of the raw key bits (for verification)
    """
    image_bytes = await biometric.read()
    bits = image_to_key_bits(image_bytes)

    key, helper_data = _extractor.gen(bits)

    return JSONResponse({
        "key_hex": key.hex(),
        "key_bits_hash": hashlib.sha256(bits_to_bytes(bits)).hexdigest(),
        "helper_data": serialize_helper_data(helper_data),
        "key_bits": int(_config.key_bits),
    })


@app.post("/authenticate")
async def authenticate(
    biometric: UploadFile = File(...),
    helper_data_json: str = Form(...),
):
    """
    Authentication: Regenerate the cryptographic key from a new biometric capture.

    Uses the fuzzy extractor with BCH error correction to tolerate natural
    biometric variations (noise, positioning, lighting).

    Args:
        biometric: New biometric image (same person, different capture)
        helper_data_json: JSON string of helper data from enrollment

    Returns:
        - success: whether key regeneration succeeded
        - key_hex: regenerated AES-256 key (if successful, matches enrollment key)
        - corrections: number of bit errors corrected by ECC
    """
    image_bytes = await biometric.read()
    bits = image_to_key_bits(image_bytes)

    helper_data = deserialize_helper_data(json.loads(helper_data_json))
    ok, regen_key, corrected = _extractor.rep(bits, helper_data)

    if not ok:
        return JSONResponse({
            "success": False,
            "message": "Key regeneration failed — biometric mismatch or too much noise",
            "corrections": int(corrected),
        }, status_code=401)

    return JSONResponse({
        "success": True,
        "key_hex": regen_key.hex(),
        "corrections": int(corrected),
    })


@app.post("/encrypt")
async def encrypt_file(
    biometric: UploadFile = File(...),
    file: UploadFile = File(...),
):
    """
    Encrypt a file using a biometric-derived AES-256-GCM key.

    The biometric image is used to derive the encryption key (not stored).
    Returns the ciphertext along with helper data needed for decryption.

    Args:
        biometric: Biometric image for key derivation
        file: File to encrypt

    Returns:
        - ciphertext_b64: encrypted file content
        - nonce_b64: AES-GCM nonce (needed for decryption)
        - helper_data: public helper data (needed for key regeneration)
        - original_filename: original file name
    """
    if AESGCM is None:
        raise HTTPException(500, "cryptography package not installed")

    image_bytes = await biometric.read()
    file_bytes = await file.read()

    bits = image_to_key_bits(image_bytes)
    key, helper_data = _extractor.gen(bits)

    nonce = os.urandom(12)
    aad = b"neurocrypt-bkdf-server"

    aes = AESGCM(key)
    ciphertext = aes.encrypt(nonce, file_bytes, aad)

    return JSONResponse({
        "ciphertext_b64": base64.b64encode(ciphertext).decode("ascii"),
        "nonce_b64": base64.b64encode(nonce).decode("ascii"),
        "helper_data": serialize_helper_data(helper_data),
        "original_filename": file.filename,
        "original_size_bytes": len(file_bytes),
        "encrypted_size_bytes": len(ciphertext),
    })


@app.post("/decrypt")
async def decrypt_file(
    biometric: UploadFile = File(...),
    ciphertext_b64: str = Form(...),
    nonce_b64: str = Form(...),
    helper_data_json: str = Form(...),
):
    """
    Decrypt a file using biometric-derived key regeneration.

    Requires the same person's biometric image plus the helper data
    and nonce from the encryption step.

    Args:
        biometric: Biometric image (same person who encrypted)
        ciphertext_b64: Base64-encoded encrypted content
        nonce_b64: Base64-encoded AES-GCM nonce from encryption
        helper_data_json: JSON helper data from encryption

    Returns:
        - plaintext_b64: decrypted file content
        - corrections: ECC bit corrections applied
    """
    if AESGCM is None:
        raise HTTPException(500, "cryptography package not installed")

    image_bytes = await biometric.read()
    bits = image_to_key_bits(image_bytes)

    helper_data = deserialize_helper_data(json.loads(helper_data_json))
    ok, regen_key, corrected = _extractor.rep(bits, helper_data)

    if not ok:
        raise HTTPException(401, "Biometric authentication failed — cannot regenerate decryption key")

    nonce = base64.b64decode(nonce_b64)
    ciphertext = base64.b64decode(ciphertext_b64)
    aad = b"neurocrypt-bkdf-server"

    try:
        aes = AESGCM(regen_key)
        plaintext = aes.decrypt(nonce, ciphertext, aad)
    except Exception:
        raise HTTPException(401, "Decryption failed — key mismatch despite successful regeneration")

    return JSONResponse({
        "success": True,
        "plaintext_b64": base64.b64encode(plaintext).decode("ascii"),
        "corrections": int(corrected),
        "decrypted_size_bytes": len(plaintext),
    })


@app.get("/model-info")
async def model_info():
    """Get information about the loaded model and its training metrics."""
    return {
        "config": _config.__dict__ if _config else {},
        "device": str(_device),
        "ecc_backend": _extractor.__class__.__name__ if _extractor else "none",
        "key_bits": _config.key_bits if _config else 0,
        "embedding_dim": _config.embedding_dim if _config else 0,
        "backbone": _config.backbone if _config else "unknown",
        "quantization_mode": _config.quantization_mode if _config else "unknown",
    }


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="NeuroCrypt BKDF Server")
    parser.add_argument("--checkpoint", type=str, default="outputs/neurocrypt_checkpoint.pt",
                        help="Path to trained model checkpoint")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--force-cpu", action="store_true",
                        help="Force CPU inference even if GPU is available")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    print("=" * 60)
    print("NeuroCrypt BKDF Server")
    print("=" * 60)

    load_checkpoint(args.checkpoint, force_cpu=args.force_cpu)

    print(f"\nStarting server on http://{args.host}:{args.port}")
    print(f"API docs: http://localhost:{args.port}/docs")
    print()

    uvicorn.run(app, host=args.host, port=args.port)
