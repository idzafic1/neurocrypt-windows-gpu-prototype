import hashlib
import hmac
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch

try:
    import bchlib  # type: ignore
except Exception:
    bchlib = None


def bits_to_bytes(bits: np.ndarray) -> bytes:
    packed = np.packbits(bits.astype(np.uint8), bitorder="big")
    return packed.tobytes()


def bytes_to_bits(data: bytes, n_bits: int) -> np.ndarray:
    unpacked = np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder="big")
    return unpacked[:n_bits].astype(np.uint8)


def hkdf_sha256(ikm: bytes, salt: bytes, info: bytes, length: int = 32) -> bytes:
    prk = hmac.new(salt, ikm, hashlib.sha256).digest()
    okm = b""
    t = b""
    counter = 1
    while len(okm) < length:
        t = hmac.new(prk, t + info + bytes([counter]), hashlib.sha256).digest()
        okm += t
        counter += 1
    return okm[:length]


def hamming_distance(a_bits: np.ndarray, b_bits: np.ndarray) -> int:
    return int(np.sum(a_bits != b_bits))


def key_entropy_bits(keys: np.ndarray, eps: float = 1e-8) -> float:
    """Mean binary entropy across bit positions, returned in bits/position."""
    p = np.clip(keys.mean(axis=0), eps, 1.0 - eps)
    entropy = -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))
    return float(entropy.mean())


def key_min_entropy_bits(keys: np.ndarray, eps: float = 1e-8) -> float:
    """Average per-bit min-entropy estimate: -log2(max(p, 1-p))."""
    p = np.clip(keys.mean(axis=0), eps, 1.0 - eps)
    p_max = np.maximum(p, 1.0 - p)
    min_entropy = -np.log2(p_max)
    return float(min_entropy.mean())


def logits_to_key_bits(logits: torch.Tensor, threshold: float = 0.5) -> np.ndarray:
    probs = torch.sigmoid(logits).detach().cpu().numpy()
    return (probs >= threshold).astype(np.uint8)


def xor_bytes(a: bytes, b: bytes) -> bytes:
    if len(a) != len(b):
        raise ValueError("xor_bytes requires inputs with equal lengths")
    return bytes(x ^ y for x, y in zip(a, b))


def biometric_bits_to_fixed_bytes(bits: np.ndarray, target_bytes: int) -> bytes:
    n_bits = target_bytes * 8
    if len(bits) >= n_bits:
        clipped = bits[:n_bits]
    else:
        repeats = int(np.ceil(n_bits / len(bits)))
        clipped = np.tile(bits.astype(np.uint8), repeats)[:n_bits]
    return bits_to_bytes(clipped.astype(np.uint8))


class Hamming74:
    """
    Hamming(7,4) block code.
    Corrects one bit error per 7-bit block.
    """

    syndrome_to_index = {
        0b001: 0,
        0b010: 1,
        0b011: 2,
        0b100: 3,
        0b101: 4,
        0b110: 5,
        0b111: 6,
    }

    @staticmethod
    def encode_nibble(d: np.ndarray) -> np.ndarray:
        d1, d2, d3, d4 = [int(x) & 1 for x in d]
        p1 = d1 ^ d2 ^ d4
        p2 = d1 ^ d3 ^ d4
        p3 = d2 ^ d3 ^ d4
        return np.array([p1, p2, d1, p3, d2, d3, d4], dtype=np.uint8)

    @staticmethod
    def decode_block(block: np.ndarray) -> Tuple[np.ndarray, int]:
        b = block.copy().astype(np.uint8)
        s1 = int(b[0] ^ b[2] ^ b[4] ^ b[6])
        s2 = int(b[1] ^ b[2] ^ b[5] ^ b[6])
        s3 = int(b[3] ^ b[4] ^ b[5] ^ b[6])
        syndrome = (s3 << 2) | (s2 << 1) | s1
        corrected = 0
        if syndrome != 0 and syndrome in Hamming74.syndrome_to_index:
            b[Hamming74.syndrome_to_index[syndrome]] ^= 1
            corrected = 1
        data = np.array([b[2], b[4], b[5], b[6]], dtype=np.uint8)
        return data, corrected

    def encode_bits(self, bits: np.ndarray) -> np.ndarray:
        pad = (4 - (len(bits) % 4)) % 4
        padded = np.concatenate([bits.astype(np.uint8), np.zeros(pad, dtype=np.uint8)])
        chunks = padded.reshape(-1, 4)
        encoded = [self.encode_nibble(ch) for ch in chunks]
        return np.concatenate(encoded)

    def decode_bits(self, bits: np.ndarray, original_len: int) -> Tuple[np.ndarray, int]:
        assert len(bits) % 7 == 0
        chunks = bits.reshape(-1, 7)
        decoded = []
        corrected = 0
        for ch in chunks:
            d, c = self.decode_block(ch)
            decoded.append(d)
            corrected += c
        out = np.concatenate(decoded)
        return out[:original_len], corrected


def expand_bits_repeat(bits: np.ndarray, length: int) -> np.ndarray:
    repeats = int(np.ceil(length / len(bits)))
    expanded = np.tile(bits.astype(np.uint8), repeats)
    return expanded[:length]


@dataclass
class FuzzyExtractorConfig:
    key_bits: int = 256
    hkdf_info: bytes = b"NeuroCrypt-Prototype-AES256"
    hkdf_salt: bytes = b"NeuroCrypt-Prototype-Salt"
    bch_t: int = 15
    bch_m: int = 9


class FuzzyExtractorHamming:
    """
    Simplified code-offset fuzzy extractor using Hamming(7,4).

    Approximation warning:
    - This is educational and interoperable for this prototype.
    - Real deployments should use stronger BCH/LDPC constructions
      and formal leakage analysis for helper-data exposure.
    """

    def __init__(self, config: FuzzyExtractorConfig):
        self.config = config
        self.ecc = Hamming74()

    def gen(self, biometric_bits: np.ndarray) -> Tuple[bytes, Dict]:
        secret_bits = np.random.randint(0, 2, size=self.config.key_bits, dtype=np.uint8)
        codeword = self.ecc.encode_bits(secret_bits)
        witness = expand_bits_repeat(biometric_bits, len(codeword))
        helper = np.bitwise_xor(codeword, witness)
        commitment = hashlib.sha256(bits_to_bytes(secret_bits)).digest()
        key = hkdf_sha256(
            ikm=bits_to_bytes(secret_bits),
            salt=self.config.hkdf_salt,
            info=self.config.hkdf_info,
            length=32,
        )

        helper_data = {
            "helper": helper.astype(np.uint8),
            "commitment": commitment,
            "codeword_len": int(len(codeword)),
            "secret_len": int(len(secret_bits)),
        }
        return key, helper_data

    def rep(self, biometric_bits: np.ndarray, helper_data: Dict) -> Tuple[bool, bytes, int]:
        helper = helper_data["helper"]
        witness = expand_bits_repeat(biometric_bits, len(helper))
        noisy_codeword = np.bitwise_xor(helper, witness)

        secret_hat, corrected = self.ecc.decode_bits(
            noisy_codeword,
            original_len=helper_data["secret_len"],
        )

        commitment_hat = hashlib.sha256(bits_to_bytes(secret_hat)).digest()
        ok = commitment_hat == helper_data["commitment"]
        if not ok:
            return False, b"", corrected

        key = hkdf_sha256(
            ikm=bits_to_bytes(secret_hat),
            salt=self.config.hkdf_salt,
            info=self.config.hkdf_info,
            length=32,
        )
        return True, key, corrected


class FuzzyExtractorBCH:
    """
    Code-offset fuzzy extractor with BCH decoding (preferred when bchlib is available).

    This is significantly closer to practical biometric cryptosystem designs than the
    Hamming fallback, but still requires formal security review before production use.
    """

    def __init__(self, config: FuzzyExtractorConfig):
        if bchlib is None:
            raise RuntimeError("bchlib is not available")
        self.config = config
        self.bch = bchlib.BCH(config.bch_t, m=config.bch_m)
        self.key_bytes = config.key_bits // 8
        if config.key_bits % 8 != 0:
            raise ValueError("BCH extractor currently requires key_bits multiple of 8")

    def gen(self, biometric_bits: np.ndarray) -> Tuple[bytes, Dict]:
        secret = np.random.randint(0, 256, size=self.key_bytes, dtype=np.uint8).tobytes()
        witness = biometric_bits_to_fixed_bytes(biometric_bits, self.key_bytes)
        delta = xor_bytes(secret, witness)
        ecc = bytes(self.bch.encode(bytearray(secret)))
        commitment = hashlib.sha256(secret).digest()

        key = hkdf_sha256(
            ikm=secret,
            salt=self.config.hkdf_salt,
            info=self.config.hkdf_info,
            length=32,
        )
        helper_data = {
            "delta": delta,
            "ecc": ecc,
            "commitment": commitment,
        }
        return key, helper_data

    def rep(self, biometric_bits: np.ndarray, helper_data: Dict) -> Tuple[bool, bytes, int]:
        witness = biometric_bits_to_fixed_bytes(biometric_bits, self.key_bytes)
        s_noisy = xor_bytes(helper_data["delta"], witness)
        s_arr = bytearray(s_noisy)
        ecc_arr = bytearray(helper_data["ecc"])

        try:
            n_bitflips = self.bch.decode(data=s_arr, recv_ecc=ecc_arr)
            if n_bitflips < 0:
                return False, b"", int(n_bitflips)
            self.bch.correct(data=s_arr, ecc=ecc_arr)
            s_rec = bytes(s_arr)
        except Exception:
            return False, b"", -1

        if hashlib.sha256(s_rec).digest() != helper_data["commitment"]:
            return False, b"", int(n_bitflips)

        key = hkdf_sha256(
            ikm=s_rec,
            salt=self.config.hkdf_salt,
            info=self.config.hkdf_info,
            length=32,
        )
        return True, key, int(n_bitflips)


def build_best_fuzzy_extractor(config: FuzzyExtractorConfig, prefer_bch: bool = True):
    if prefer_bch and bchlib is not None:
        for m in (config.bch_m, 10, 11):
            try:
                cfg = FuzzyExtractorConfig(
                    key_bits=config.key_bits,
                    hkdf_info=config.hkdf_info,
                    hkdf_salt=config.hkdf_salt,
                    bch_t=config.bch_t,
                    bch_m=m,
                )
                extractor = FuzzyExtractorBCH(cfg)
                _ = extractor.bch.encode(bytearray(config.key_bits // 8))
                return extractor
            except Exception:
                continue
    return FuzzyExtractorHamming(config)


def tensor_to_key_bits(model: torch.nn.Module, x: torch.Tensor, device: torch.device) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        out = model(x.to(device))
    bits = (out["prob_bits"].cpu().numpy() >= 0.5).astype(np.uint8)
    return bits.squeeze(0)
