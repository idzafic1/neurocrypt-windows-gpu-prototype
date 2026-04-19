import argparse
from pathlib import Path

import torch

from keygen import FuzzyExtractorConfig, build_best_fuzzy_extractor, hamming_distance
from model import ModelConfig, NeuroCryptNet
from train import FolderBiometricDataset, SyntheticFingerprintDataset

try:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
except Exception as exc:
    raise ImportError(
        "The 'cryptography' package is required. Install with: pip install cryptography"
    ) from exc


def load_model(ckpt_path: Path, device: torch.device) -> NeuroCryptNet:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    config = ModelConfig(**ckpt["config"])
    model = NeuroCryptNet(config).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def to_bits(model: NeuroCryptNet, x: torch.Tensor, device: torch.device):
    with torch.no_grad():
        out = model(x.unsqueeze(0).to(device))
    return (out["prob_bits"].cpu().numpy() >= 0.5).astype("uint8").squeeze(0)


def pick_anchor_genuine_impostor(dataset):
    clean_anchor, _, label_anchor = dataset[0]

    genuine_idx = None
    impostor_idx = None
    for i in range(1, len(dataset)):
        c, _, lbl = dataset[i]
        if genuine_idx is None and lbl == label_anchor:
            genuine_idx = i
        if impostor_idx is None and lbl != label_anchor:
            impostor_idx = i
        if genuine_idx is not None and impostor_idx is not None:
            break

    if genuine_idx is None:
        genuine_idx = 0
    if impostor_idx is None:
        raise RuntimeError("Could not find impostor sample with different identity label.")

    _, noisy_genuine, _ = dataset[genuine_idx]
    imp_clean, _, _ = dataset[impostor_idx]
    return clean_anchor, noisy_genuine, imp_clean


def run_demo(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    model = load_model(ckpt_path, device)
    if args.dataset == "folder":
        if not args.dataset_root:
            raise ValueError("--dataset-root is required when --dataset folder")
        dataset = FolderBiometricDataset(
            root=args.dataset_root,
            image_size=model.config.image_size,
            grayscale=args.grayscale,
            noise_std=args.noise_std,
        )
    else:
        dataset = SyntheticFingerprintDataset(
            num_users=args.num_users,
            samples_per_user=args.samples_per_user,
            image_size=model.config.image_size,
            noise_std=args.noise_std,
        )

    clean, noisy, imp_clean = pick_anchor_genuine_impostor(dataset)

    enroll_bits = to_bits(model, clean, device)
    genuine_bits = to_bits(model, noisy, device)
    impostor_bits = to_bits(model, imp_clean, device)

    d_genuine = hamming_distance(enroll_bits, genuine_bits)
    d_impostor = hamming_distance(enroll_bits, impostor_bits)
    print(f"Hamming(enroll, genuine): {d_genuine} / {len(enroll_bits)}")
    print(f"Hamming(enroll, impostor): {d_impostor} / {len(enroll_bits)}")

    extractor = build_best_fuzzy_extractor(
        FuzzyExtractorConfig(key_bits=model.config.key_bits),
        prefer_bch=(args.ecc in ["auto", "bch"]),
    )
    if args.ecc == "bch" and extractor.__class__.__name__ != "FuzzyExtractorBCH":
        raise RuntimeError("Requested --ecc bch, but bchlib backend is unavailable")
    enrollment_key, helper_data = extractor.gen(enroll_bits)

    ok_genuine, regen_key, corrected_genuine = extractor.rep(genuine_bits, helper_data)
    ok_impostor, _, corrected_impostor = extractor.rep(impostor_bits, helper_data)

    print(f"Genuine reproduce: {ok_genuine}, corrected blocks: {corrected_genuine}")
    print(f"Impostor reproduce: {ok_impostor}, corrected blocks: {corrected_impostor}")
    print(f"ECC backend: {extractor.__class__.__name__}")

    if not ok_genuine:
        raise RuntimeError("Genuine reconstruction failed. Increase training quality or reduce noise.")

    plaintext = args.message.encode("utf-8")
    nonce = torch.randint(0, 256, (12,), dtype=torch.uint8).numpy().tobytes()
    aad = b"neurocrypt-demo"

    aes_enc = AESGCM(enrollment_key)
    ciphertext = aes_enc.encrypt(nonce, plaintext, aad)

    aes_dec = AESGCM(regen_key)
    recovered = aes_dec.decrypt(nonce, ciphertext, aad)

    print(f"Plaintext:  {args.message}")
    print(f"Ciphertext: {ciphertext.hex()[:80]}...")
    print(f"Recovered:  {recovered.decode('utf-8')}")
    print(f"Key match:  {enrollment_key == regen_key}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NeuroCrypt AES-256 integration demo")
    parser.add_argument("--checkpoint", type=str, default="outputs/neurocrypt_checkpoint.pt")
    parser.add_argument("--dataset", type=str, default="synthetic", choices=["synthetic", "folder"])
    parser.add_argument("--dataset-root", type=str, default="")
    parser.add_argument("--grayscale", action="store_true")
    parser.add_argument("--num-users", type=int, default=40)
    parser.add_argument("--samples-per-user", type=int, default=12)
    parser.add_argument("--noise-std", type=float, default=0.08)
    parser.add_argument("--ecc", type=str, default="auto", choices=["auto", "bch", "hamming"])
    parser.add_argument("--message", type=str, default="NeuroCrypt prototype secure payload")
    return parser.parse_args()


if __name__ == "__main__":
    run_demo(parse_args())
