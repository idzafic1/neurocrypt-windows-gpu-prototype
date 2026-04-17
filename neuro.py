import argparse
import hashlib
import hmac
import os
import random
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from torchvision.models import ResNet18_Weights, resnet18

try:
    from PIL import Image
except Exception:
    Image = None

try:
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except Exception:
    plt = None
    MATPLOTLIB_AVAILABLE = False

try:
    import bchlib  # type: ignore
    BCHLIB_AVAILABLE = True
except Exception:
    bchlib = None
    BCHLIB_AVAILABLE = False


# ------------------------------------------------------------
# 0) Reproducibilnost
# ------------------------------------------------------------
SEED = 7
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


def print_banner(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def bits_to_bytes(bits: np.ndarray) -> bytes:
    packed = np.packbits(bits.astype(np.uint8), bitorder="big")
    return packed.tobytes()


def bytes_to_bits(data: bytes, n_bits: int) -> np.ndarray:
    unpacked = np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder="big")
    return unpacked[:n_bits].astype(np.uint8)


def hamming_distance(a_bits: np.ndarray, b_bits: np.ndarray) -> int:
    return int(np.sum(a_bits != b_bits))


def pretty_key(bits: np.ndarray, head: int = 64) -> str:
    full = "".join(str(int(b)) for b in bits)
    if len(full) <= head:
        return full
    return f"{full[:head]}... (ukupno {len(full)} bita)"


def make_dummy_fingerprint_images() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Kreira 3 tenzora [3, 224, 224] koji simuliraju:
    - A: anchor otisak
    - B: isti prst (malo šuma)
    - C: drugi prst (nezavisan uzorak)
    """
    h, w = 224, 224

    # Osnovni sinusni uzorak koji liči na teksturu linija otiska.
    ys = torch.linspace(0.0, 1.0, h).unsqueeze(1).repeat(1, w)
    xs = torch.linspace(0.0, 1.0, w).unsqueeze(0).repeat(h, 1)

    base_a = 0.5 + 0.25 * torch.sin(28.0 * xs + 18.0 * ys)
    base_a += 0.2 * torch.sin(40.0 * (xs * ys + 0.1))
    base_a = torch.clamp(base_a, 0.0, 1.0)

    # Positive: vrlo sličan signal + slab šum.
    base_b = base_a + 0.008 * torch.randn(h, w)
    base_b = torch.clamp(base_b, 0.0, 1.0)

    # Negative: različit uzorak.
    base_c = 0.5 + 0.30 * torch.sin(9.0 * xs - 34.0 * ys + 0.7)
    base_c += 0.15 * torch.cos(27.0 * xs + 6.0 * ys)
    base_c = base_c + 0.08 * torch.randn(h, w)
    base_c = torch.clamp(base_c, 0.0, 1.0)

    # Pretvori u 3-kanalne pseudo-RGB slike jer ResNet18 očekuje 3 kanala.
    img_a = base_a.unsqueeze(0).repeat(3, 1, 1)
    img_b = base_b.unsqueeze(0).repeat(3, 1, 1)
    img_c = base_c.unsqueeze(0).repeat(3, 1, 1)

    return img_a, img_b, img_c


def load_backbone(device: torch.device) -> torch.nn.Module:
    """
    Učitava pre-trained ResNet18 bez zadnjeg klasifikacijskog sloja.
    """
    print("[Model] Pokušavam učitati pre-trained ResNet18 (ImageNet težine)...")
    try:
        model = resnet18(weights=ResNet18_Weights.DEFAULT)
        print("[Model] Uspjeh: pre-trained težine su učitane.")
    except Exception as exc:
        print(f"[Model] Upozorenje: nije moguće skinuti/učitati pre-trained težine ({exc}).")
        print("[Model] Nastavljam sa ne-treniranim ResNet18 težinama kao fallback za PoC.")
        model = resnet18(weights=None)

    # Uklonjen zadnji klasifikacijski sloj (fc), ostaje feature extractor.
    backbone = torch.nn.Sequential(*list(model.children())[:-1]).to(device)
    backbone.eval()

    return backbone


def extract_embedding(
    img: torch.Tensor,
    backbone: torch.nn.Module,
    normalize_fn,
    device: torch.device,
) -> np.ndarray:
    with torch.no_grad():
        x = normalize_fn(img).unsqueeze(0).to(device)
        feat_512 = backbone(x).flatten(1)
        # Uzimamo prvih 256 dimenzija feature vektora kao embedding.
        # Ovo je stabilnije za PoC nego slučajna projekcija bez treniranja.
        emb_256 = feat_512[:, :256].squeeze(0)
    return emb_256.cpu().numpy()


def build_real_bch():
    """
    Inicijalizacija bchlib prema zvaničnom API-ju:
    BCH(t, poly=None, m=None, swap_bits=False)
    """
    # Za 256-bit ključ biramo m>=9 (n=2^m-1), jer m=8 često daje
    # invalidne parametre za ovu dužinu poruke.
    for m in (9, 10, 11):
        try:
            bch = bchlib.BCH(15, m=m)
            _ = bch.encode(bytearray(32))
            return bch, f"m={m}"
        except Exception:
            continue
    raise RuntimeError("Nije moguće inicijalizovati bchlib.BCH za m=9..11.")


def tensor_to_uint8_rgb(img: torch.Tensor) -> np.ndarray:
    arr = img.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    return (arr * 255.0).astype(np.uint8)


def save_and_optionally_show_images(
    img_a: torch.Tensor,
    img_b: torch.Tensor,
    img_c: torch.Tensor,
    save_dir: str,
    show_images: bool,
) -> None:
    output_dir = Path(save_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    arr_a = tensor_to_uint8_rgb(img_a)
    arr_b = tensor_to_uint8_rgb(img_b)
    arr_c = tensor_to_uint8_rgb(img_c)

    if Image is not None:
        path_a = output_dir / "slika_A_anchor.png"
        path_b = output_dir / "slika_B_positive.png"
        path_c = output_dir / "slika_C_negative.png"
        Image.fromarray(arr_a).save(path_a)
        Image.fromarray(arr_b).save(path_b)
        Image.fromarray(arr_c).save(path_c)
        print(f"[Viz] Sačuvane slike: {path_a}")
        print(f"[Viz] Sačuvane slike: {path_b}")
        print(f"[Viz] Sačuvane slike: {path_c}")
    else:
        print("[Viz] PIL nije dostupan, preskačem čuvanje slika.")

    if show_images:
        if not MATPLOTLIB_AVAILABLE:
            print("[Viz] matplotlib nije instaliran, ne mogu otvoriti prozor sa slikama.")
            print("[Viz] Pokreni: pip install matplotlib")
            return

        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        axes[0].imshow(arr_a)
        axes[0].set_title("Slika_A (Anchor)")
        axes[1].imshow(arr_b)
        axes[1].set_title("Slika_B (Positive)")
        axes[2].imshow(arr_c)
        axes[2].set_title("Slika_C (Negative)")
        for ax in axes:
            ax.axis("off")
        plt.tight_layout()
        print("[Viz] Otvaram prozor sa A/B/C slikama...")
        plt.show()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NeuroCrypt PoC demo")
    parser.add_argument(
        "--save-images",
        action="store_true",
        help="Sačuvaj simulirane A/B/C slike na disk.",
    )
    parser.add_argument(
        "--show-images",
        action="store_true",
        help="Prikaži A/B/C slike u matplotlib prozoru.",
    )
    parser.add_argument(
        "--images-dir",
        default="outputs",
        help="Folder u koji se čuvaju slike kada je aktivan --save-images.",
    )
    return parser.parse_args()


def quantize_embedding(embedding: np.ndarray) -> np.ndarray:
    # Jednostavna binarizacija: >0 -> 1, inace 0.
    return (embedding > 0.0).astype(np.uint8)


def xor_bytes(a: bytes, b: bytes) -> bytes:
    if len(a) != len(b):
        raise ValueError("xor_bytes zahtijeva ulaze iste dužine")
    return bytes(x ^ y for x, y in zip(a, b))


def hkdf_sha256(ikm: bytes, salt: bytes, info: bytes, length: int = 32) -> bytes:
    """Mali HKDF-SHA256 (RFC5869): Extract + Expand."""
    prk = hmac.new(salt, ikm, hashlib.sha256).digest()
    okm = b""
    t = b""
    counter = 1
    while len(okm) < length:
        t = hmac.new(prk, t + info + bytes([counter]), hashlib.sha256).digest()
        okm += t
        counter += 1
    return okm[:length]


class BKDF:
    """
    Biometric Key Derivation Function (PoC):
    - Enrollment: helper data + commitment + derived crypto key
    - Authentication: rekonstrukcija latentnog secret-a preko BCH, pa HKDF

    Koristi code-offset fuzzy konstrukciju:
    enrollment: s <- random; helper_delta = s XOR w_ref; ecc = BCH.encode(s)
    auth:      s' = helper_delta XOR w_new; BCH decode/correct s' using ecc
    """

    def __init__(self, bch, key_len_bytes: int = 32):
        self.bch = bch
        self.key_len_bytes = key_len_bytes

    def enroll(self, w_ref: bytes) -> Tuple[bytes, dict]:
        s = os.urandom(self.key_len_bytes)
        ecc = bytes(self.bch.encode(bytearray(s)))
        helper_delta = xor_bytes(s, w_ref)
        commitment = hashlib.sha256(s).digest()

        # Finalni kriptografski ključ (npr. AES-256) iz stable secret-a.
        salt = hashlib.sha256(b"NeuroCrypt-BKDF-salt").digest()
        crypto_key = hkdf_sha256(
            ikm=s,
            salt=salt,
            info=b"NeuroCrypt-BKDF-AES256",
            length=32,
        )

        helper_data = {
            "delta": helper_delta,
            "ecc": ecc,
            "commitment": commitment,
            "salt": salt,
            "info": b"NeuroCrypt-BKDF-AES256",
        }
        return crypto_key, helper_data

    def reproduce(self, w_new: bytes, helper_data: dict) -> Tuple[bool, int, bytes, bytes]:
        delta = helper_data["delta"]
        ecc = helper_data["ecc"]
        commitment = helper_data["commitment"]
        salt = helper_data["salt"]
        info = helper_data["info"]

        s_noisy = xor_bytes(delta, w_new)
        s_arr = bytearray(s_noisy)
        ecc_arr = bytearray(ecc)

        try:
            n_bitflips = self.bch.decode(data=s_arr, recv_ecc=ecc_arr)
            if n_bitflips < 0:
                return False, int(n_bitflips), bytes(s_arr), b""

            self.bch.correct(data=s_arr, ecc=ecc_arr)
            s_rec = bytes(s_arr)

            if hashlib.sha256(s_rec).digest() != commitment:
                return False, int(n_bitflips), s_rec, b""

            crypto_key = hkdf_sha256(ikm=s_rec, salt=salt, info=info, length=32)
            return True, int(n_bitflips), s_rec, crypto_key
        except Exception:
            return False, -1, bytes(s_arr), b""


class SimulatedBCH:
    """
    Fallback samo za demo kada bchlib nije dostupan na sistemu.
    Nije pravi BCH i ne smije se koristiti u produkciji.
    """

    def __init__(self, t: int):
        self.t = t

    def encode(self, data_arr: bytearray) -> bytes:
        # Za PoC čuvamo referencu na enrollment ključ kao "helper".
        # Ovo je nesigurno i služi samo da se demonstrira logika korekcije.
        return bytes(data_arr)

    def decode(self, data_arr: bytearray, helper_arr: bytearray) -> int:
        data_bits = bytes_to_bits(bytes(data_arr), len(data_arr) * 8)
        ref_bits = bytes_to_bits(bytes(helper_arr), len(helper_arr) * 8)
        dist = hamming_distance(data_bits, ref_bits)
        return dist if dist <= self.t else -1

    def correct(self, data_arr: bytearray, helper_arr: bytearray) -> None:
        data_bits = bytes_to_bits(bytes(data_arr), len(data_arr) * 8)
        ref_bits = bytes_to_bits(bytes(helper_arr), len(helper_arr) * 8)
        dist = hamming_distance(data_bits, ref_bits)
        if dist <= self.t:
            data_arr[:] = helper_arr


def main() -> None:
    args = parse_args()

    print_banner("NeuroCrypt PoC: End-to-End demonstracija")
    print("Cilj: Biometrija -> embedding -> binarni ključ -> fuzzy extractor (BCH)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Info] Uređaj za računanje: {device}")

    # ------------------------------------------------------------
    # 1) Učitavanje podataka (simulacija)
    # ------------------------------------------------------------
    print_banner("1) Učitavanje podataka (simulacija tri otiska)")
    img_a, img_b, img_c = make_dummy_fingerprint_images()
    print("[Data] Slika_A (Anchor): originalni otisak tokom enrollment-a")
    print("[Data] Slika_B (Positive): isti prst, drugi pokušaj (blagi šum)")
    print("[Data] Slika_C (Negative): drugi korisnik / tuđi prst")
    print(f"[Data] Dimenzije svake slike: {tuple(img_a.shape)} (C,H,W)")

    if args.save_images or args.show_images:
        save_and_optionally_show_images(
            img_a=img_a,
            img_b=img_b,
            img_c=img_c,
            save_dir=args.images_dir,
            show_images=args.show_images,
        )

    # ------------------------------------------------------------
    # 2) Feature extraction: pre-trained CNN -> 256D embedding
    # ------------------------------------------------------------
    print_banner("2) Feature Extraction (ResNet18 bez zadnjeg sloja)")
    backbone = load_backbone(device)

    normalize = ResNet18_Weights.DEFAULT.transforms()

    emb_a = extract_embedding(img_a, backbone, normalize, device)
    emb_b = extract_embedding(img_b, backbone, normalize, device)
    emb_c = extract_embedding(img_c, backbone, normalize, device)

    print(f"[Emb] Embedding A shape: {emb_a.shape}")
    print(f"[Emb] Embedding B shape: {emb_b.shape}")
    print(f"[Emb] Embedding C shape: {emb_c.shape}")

    # ------------------------------------------------------------
    # 3) Kvantizacija: embedding -> 256-bit ključ
    # ------------------------------------------------------------
    print_banner("3) Kvantizacija (binarizacija embeddings u ključeve)")
    key_a_bits = quantize_embedding(emb_a)
    key_b_bits = quantize_embedding(emb_b)
    key_c_bits = quantize_embedding(emb_c)

    print(f"[Key] Generisan Ključ_A: {pretty_key(key_a_bits)}")
    print(f"[Key] Generisan Ključ_B: {pretty_key(key_b_bits)}")
    print(f"[Key] Generisan Ključ_C: {pretty_key(key_c_bits)}")

    dist_ab = hamming_distance(key_a_bits, key_b_bits)
    dist_ac = hamming_distance(key_a_bits, key_c_bits)
    print(f"[Hamming] Broj različitih bitova A vs B (isti prst): {dist_ab}")
    print(f"[Hamming] Broj različitih bitova A vs C (tuđi prst): {dist_ac}")

    # ------------------------------------------------------------
    # 4) BKDF / Fuzzy Extractor (BCH + helper data + HKDF)
    # ------------------------------------------------------------
    print_banner("4) BKDF (BCH fuzzy extractor + HKDF)")
    # Napomena: za realni sistem helper data je javan, ali ne čuvamo sirove biometrijske uzorke.
    if BCHLIB_AVAILABLE:
        bch, poly = build_real_bch()
        print(f"[BCH] Koristi se prava bchlib implementacija (polinom={poly}, t=15).")
    else:
        bch = SimulatedBCH(t=15)
        print("[BCH] Upozorenje: bchlib nije instaliran (nema C++ build alata).")
        print("[BCH] Koristi se SimulatedBCH fallback samo za edukativni demo.")

    if isinstance(bch, SimulatedBCH):
        print("[BKDF] Fallback nema kriptografsku sigurnost; koristi se samo za demonstraciju toka.")

    key_a_bytes = bits_to_bytes(key_a_bits)
    key_b_bytes = bits_to_bytes(key_b_bits)
    key_c_bytes = bits_to_bytes(key_c_bits)

    if isinstance(bch, SimulatedBCH):
        # zadržavamo stari demo kad realni BCH nije dostupan
        helper_data = bch.encode(bytearray(key_a_bytes))
        print("[Enroll] (Fallback) Generisan helper iz Ključa_A.")

        print("\n[Auth-SUCCESS] Pokušaj autentikacije sa Ključem_B (isti prst)...")
        ok_b = hamming_distance(key_a_bits, key_b_bits) <= 15
        flips_b = hamming_distance(key_a_bits, key_b_bits) if ok_b else -1
        reconstructed_b = key_a_bytes if ok_b else key_b_bytes
        rec_b_bits = bytes_to_bits(reconstructed_b, 256)
        post_dist_b = hamming_distance(key_a_bits, rec_b_bits)

        print(f"[Auth-SUCCESS] BCH status: {'USPJEH' if ok_b else 'NEUSPJEH'}")
        print(f"[Auth-SUCCESS] BCH prijavio ispravljene greške: {flips_b}")
        print(f"[Auth-SUCCESS] Hamming(A, B_prije_korekcije): {dist_ab}")
        print(f"[Auth-SUCCESS] Hamming(A, B_nakon_korekcije): {post_dist_b}")

        print("\n[Auth-FAIL] Pokušaj autentikacije sa Ključem_C (tuđi prst)...")
        ok_c = hamming_distance(key_a_bits, key_c_bits) <= 15
        flips_c = hamming_distance(key_a_bits, key_c_bits) if ok_c else -1
        reconstructed_c = key_a_bytes if ok_c else key_c_bytes
        rec_c_bits = bytes_to_bits(reconstructed_c, 256)
        post_dist_c = hamming_distance(key_a_bits, rec_c_bits)

        print(f"[Auth-FAIL] BCH status: {'USPJEH' if ok_c else 'NEUSPJEH'}")
        print(f"[Auth-FAIL] BCH prijavio ispravljene greške: {flips_c}")
        print(f"[Auth-FAIL] Hamming(A, C_prije_korekcije): {dist_ac}")
        print(f"[Auth-FAIL] Hamming(A, C_nakon_korekcije): {post_dist_c}")
    else:
        print("[Enroll] Korak Enrollment počinje...")
        print("[Enroll] BKDF generiše latentni secret s, zatim helper data i commitment.")
        bkdf = BKDF(bch=bch, key_len_bytes=32)
        enrollment_crypto_key, helper_data = bkdf.enroll(key_a_bytes)

        print(f"[Enroll] helper.delta dužina: {len(helper_data['delta'])} bajtova")
        print(f"[Enroll] helper.ecc dužina: {len(helper_data['ecc'])} bajtova")
        print(f"[Enroll] helper.commitment dužina: {len(helper_data['commitment'])} bajtova")
        print(
            "[Enroll] Ideja: javni helper pomaže korekciju, a commitment verifikuje da je"
        )
        print("[Enroll] rekonstruisan tačno originalni latentni secret iz enrollment faze.")
        print(f"[Enroll] Finalni AES-256 ključ (hex, prvih 32): {enrollment_crypto_key.hex()[:32]}...")

        print("\n[Auth-SUCCESS] Pokušaj autentikacije sa Ključem_B (isti prst)...")
        ok_b, flips_b, _s_b, crypto_key_b = bkdf.reproduce(key_b_bytes, helper_data)
        post_dist_b = 0 if ok_b else dist_ab

        print(f"[Auth-SUCCESS] BCH/BKDF status: {'USPJEH' if ok_b else 'NEUSPJEH'}")
        print(f"[Auth-SUCCESS] BCH prijavio ispravljene greške: {flips_b}")
        print(f"[Auth-SUCCESS] Hamming(A, B_prije_korekcije): {dist_ab}")
        print(f"[Auth-SUCCESS] Hamming(A, B_nakon_korekcije): {post_dist_b}")
        if ok_b:
            same_key = crypto_key_b == enrollment_crypto_key
            print(f"[Auth-SUCCESS] Rekonstruisan isti finalni kriptografski ključ: {same_key}")
            print(f"[Auth-SUCCESS] Key_B_derived (hex, prvih 32): {crypto_key_b.hex()[:32]}...")
        else:
            print("[Auth-SUCCESS] Neuspjela rekonstrukcija i derivacija ključa.")

        print("\n[Auth-FAIL] Pokušaj autentikacije sa Ključem_C (tuđi prst)...")
        ok_c, flips_c, _s_c, crypto_key_c = bkdf.reproduce(key_c_bytes, helper_data)
        post_dist_c = 0 if ok_c else dist_ac

        print(f"[Auth-FAIL] BCH/BKDF status: {'USPJEH' if ok_c else 'NEUSPJEH'}")
        print(f"[Auth-FAIL] BCH prijavio ispravljene greške: {flips_c}")
        print(f"[Auth-FAIL] Hamming(A, C_prije_korekcije): {dist_ac}")
        print(f"[Auth-FAIL] Hamming(A, C_nakon_korekcije): {post_dist_c}")
        if ok_c:
            print(
                "[Auth-FAIL] Upozorenje: C je prošao korekciju (neobično za ovaj seed); "
                "razmisli o strožem threshold-u."
            )
            print(f"[Auth-FAIL] Key_C_derived (hex, prvih 32): {crypto_key_c.hex()[:32]}...")
        else:
            print("[Auth-FAIL] Očekivano: broj grešaka je prevelik i BKDF rekonstrukcija pada.")

    # Završni rezime
    print_banner("5) Rezime")
    print("[Rezime] A i B treba da budu relativno bliski (isti prst kroz šum).")
    print("[Rezime] A i C treba da budu daleko (drugi prst).")
    print("[Rezime] BKDF koristi javni helper data + BCH + commitment za stabilnu rekonstrukciju")
    print("[Rezime] i HKDF za derivaciju finalnog 256-bit kriptografskog ključa.")


if __name__ == "__main__":
    main()