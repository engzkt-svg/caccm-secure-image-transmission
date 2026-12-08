# ============================================================
# INSTALL (Colab/Jupyter only)
# ============================================================
# !pip install gradio pillow numpy scikit-image cryptography matplotlib scipy nistrng==1.2.3

# ============================================================
# IMPORTS
# ============================================================
import gradio as gr
import numpy as np
import random
import hashlib
import heapq
import secrets
import itertools
import csv
import os
import hmac
import functools
import zlib
import matplotlib.pyplot as plt
from collections import Counter
from scipy.special import erfc
from scipy.stats import beta as _beta_dist
from PIL import Image
from skimage.metrics import structural_similarity as ssim
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms

# Optional third-party implementation of the NIST SP 800-22 Rev. 1a battery.
# In Colab/Jupyter, run the pip-install line at the top of this file first.
try:
    from nistrng import (
        SP800_22R1A_BATTERY,
        check_eligibility_all_battery,
        run_all_battery,
    )
    NISTRNG_AVAILABLE = True
    NISTRNG_IMPORT_ERROR = ""
except Exception as _nistrng_exc:
    NISTRNG_AVAILABLE = False
    NISTRNG_IMPORT_ERROR = str(_nistrng_exc)

# ============================================================
# CODE VERSION (printed in every report and in the app title, so results
# from an old app or an old browser tab can be recognized immediately)
# ============================================================
CODE_VERSION = "v4.1 (single affine GF(2^8) S-box, no PSO; Exp. 7 ablation; Exp. 8 controller evaluation; Exp. 9 reproducibility; Exp. 10 matched baseline comparison; Exp. 11 generalization over a diverse gray/colour image set; reproducibility artifact export; IEEE 802.11n QC-LDPC n=648, soft min-sum; paired BER tables; channel BER tables 4A/4B; exact Table 3 accounting)"

# ============================================================
# REPRODUCIBILITY
# ============================================================
# MASTER_SEED fixes every pseudo-random quantity of the simulation (channel
# noise and fading of the main transmission, experiment keys, test nonces).
# With REPRODUCIBLE_MODE = True the per-packet message nonce is derived from
# SHA-256(MASTER_SEED | key fingerprint | counter): it is still unique for
# every packet under a key (the counter never repeats within a run), but the
# whole run is bit-exactly repeatable.  For deployment set
# REPRODUCIBLE_MODE = False, which draws nonces from secrets.token_bytes.
MASTER_SEED = 20261130
REPRODUCIBLE_MODE = True
_REPRO_NONCE_COUNTER = {}

# ============================================================
# KEY -> SEED
# ============================================================
def key_to_seed(key: str) -> int:
    return int(hashlib.sha256(key.encode()).hexdigest()[:16], 16)

# ============================================================
# HUFFMAN COMPRESSION / DECOMPRESSION
# Pipeline block: Original Data -> Compression (Huffman)
# ============================================================
class HuffmanNode:
    def __init__(self, freq, symbol=None, left=None, right=None):
        self.freq = freq
        self.symbol = symbol
        self.left = left
        self.right = right

    def __lt__(self, other):
        return self.freq < other.freq


def build_huffman_tree(freq_dict):
    """
    Deterministic Huffman tree.

    Symbols are processed in sorted order and ties are broken by an insertion
    counter, so the encoder and decoder always rebuild the identical tree from
    the transmitted frequency table (no dependence on dict order or on
    HuffmanNode comparison ties).
    """
    items = sorted((int(s), int(f)) for s, f in freq_dict.items() if int(f) > 0)
    if not items:
        return None

    heap = []
    counter = 0
    for sym, f in items:
        heap.append((f, counter, HuffmanNode(f, symbol=sym)))
        counter += 1
    heapq.heapify(heap)

    if len(heap) == 1:
        only = heap[0][2]
        return HuffmanNode(only.freq, left=only, right=None)

    while len(heap) > 1:
        f1, _, left = heapq.heappop(heap)
        f2, _, right = heapq.heappop(heap)
        heapq.heappush(heap, (f1 + f2, counter, HuffmanNode(f1 + f2, left=left, right=right)))
        counter += 1

    return heap[0][2]


def build_huffman_codes(node, prefix="", codes=None):
    if codes is None:
        codes = {}

    if node is None:
        return codes

    if node.symbol is not None:
        codes[node.symbol] = prefix if prefix else "0"
        return codes

    build_huffman_codes(node.left, prefix + "0", codes)
    build_huffman_codes(node.right, prefix + "1", codes)
    return codes


# Fixed binary package format (replaces pickle, which must never be used on
# data received from a channel):
#   MAGIC (4 B) | bit_len (8 B, big-endian) | n_symbols (2 B)
#   | n_symbols x [symbol (1 B) | frequency (4 B)] | packed code bits
HUFFMAN_MAGIC = b"HUF1"
_HUFFMAN_HEADER_BYTES = 4 + 8 + 2
_HUFFMAN_ENTRY_BYTES = 1 + 4


def huffman_compress(data: bytes) -> bytes:
    if len(data) == 0:
        return HUFFMAN_MAGIC + (0).to_bytes(8, "big") + (0).to_bytes(2, "big")

    freq = Counter(data)
    tree = build_huffman_tree(freq)
    codes = build_huffman_codes(tree)

    bit_string = "".join(codes[b] for b in data)
    bit_len = len(bit_string)
    bits = np.frombuffer(bit_string.encode("ascii"), dtype=np.uint8) - ord("0")
    packed = np.packbits(bits).tobytes()

    header = bytearray(HUFFMAN_MAGIC)
    header += bit_len.to_bytes(8, "big")
    header += len(freq).to_bytes(2, "big")
    for sym in sorted(freq):
        header += bytes([sym]) + int(freq[sym]).to_bytes(4, "big")
    return bytes(header) + packed


def huffman_decompress(package_bytes: bytes) -> bytes:
    """Decode the binary Huffman package; raises ValueError if it is malformed."""
    pkg = bytes(package_bytes)
    if len(pkg) < _HUFFMAN_HEADER_BYTES or pkg[:4] != HUFFMAN_MAGIC:
        raise ValueError("Invalid Huffman package header.")

    bit_len = int.from_bytes(pkg[4:12], "big")
    n_symbols = int.from_bytes(pkg[12:14], "big")
    if n_symbols > 256:
        raise ValueError("Invalid Huffman symbol count.")

    table_end = _HUFFMAN_HEADER_BYTES + n_symbols * _HUFFMAN_ENTRY_BYTES
    if len(pkg) < table_end:
        raise ValueError("Truncated Huffman frequency table.")

    freq = {}
    pos = _HUFFMAN_HEADER_BYTES
    for _ in range(n_symbols):
        sym = pkg[pos]
        f = int.from_bytes(pkg[pos + 1:pos + 5], "big")
        if sym in freq or f == 0:
            raise ValueError("Corrupted Huffman frequency table.")
        freq[sym] = f
        pos += _HUFFMAN_ENTRY_BYTES

    packed = pkg[table_end:]
    if bit_len == 0:
        if n_symbols != 0 or packed:
            raise ValueError("Inconsistent empty Huffman package.")
        return b""
    if len(packed) != (bit_len + 7) // 8:
        raise ValueError("Huffman payload length does not match bit length.")

    tree = build_huffman_tree(freq)
    bits = np.unpackbits(np.frombuffer(packed, dtype=np.uint8))[:bit_len]

    output = bytearray()
    node = tree
    for bit in bits.tolist():
        node = node.left if bit == 0 else node.right
        if node is None:
            raise ValueError("Invalid Huffman code word.")
        if node.symbol is not None:
            output.append(node.symbol)
            node = tree

    if node is not tree or len(output) != sum(freq.values()):
        raise ValueError("Huffman stream ended inconsistently (corrupted data).")
    return bytes(output)


HUFFMAN_MIN_GAIN_RATIO = 0.98

# ============================================================
# DIGITAL JSCC SOURCE ADAPTATION
# Joint source stage: the source representation is selected using
# both source compression efficiency and channel reliability demand.
# ============================================================
def jscc_source_encode(original_data: bytes, snr_db: float, target_ber: float):
    """
    Adaptive digital source encoder for the proposed digital JSCC design.

    The encoder first tests Huffman compression, then selects:
        - Huffman when its complete package is at least 2% smaller than RAW.
        - RAW otherwise (e.g. small packets or high-entropy data), because an
          expanded payload needs more channel bits and is more error-sensitive.
    snr_db and target_ber are kept in the signature for interface
    compatibility; the payload size is passed on to the channel controller.

    A 1-byte mode tag is added:
        b'H' -> Huffman-compressed payload
        b'R' -> raw payload
    """
    huff = huffman_compress(original_data)
    original_len = len(original_data)
    huffman_ratio = len(huff) / original_len if original_len > 0 else 1.0

    # Huffman is used only when the COMPLETE package (header + table + code
    # bits) is meaningfully smaller than the raw bytes.  A package that is
    # equal or larger is never selected: it costs more channel bits and is
    # also more fragile than RAW, so it is worse on every link.
    if huffman_ratio < HUFFMAN_MIN_GAIN_RATIO:
        mode = "HUFFMAN"
        encoded = b"H" + huff
        reason = (
            f"Huffman selected because its complete package is {100*(1-huffman_ratio):.2f}% "
            "smaller than the raw source."
        )
    else:
        mode = "RAW"
        encoded = b"R" + original_data
        reason = (
            "RAW selected because the complete Huffman package does not reduce the "
            f"payload by at least {100*(1-HUFFMAN_MIN_GAIN_RATIO):.0f}%."
        )

    selected_ratio = len(encoded) / original_len if original_len > 0 else 1.0
    return encoded, {
        "Source Mode": mode,
        "Source Reason": reason,
        "Huffman Bytes": len(huff),
        "JSCC Source Bytes": len(encoded),
        "Huffman Ratio": huffman_ratio,
        "Selected Source Ratio": selected_ratio,
        "Source Saving": 1.0 - selected_ratio,
    }


def jscc_source_decode(encoded_source: bytes) -> bytes:
    """Decode the adaptive JSCC source payload."""
    if len(encoded_source) == 0:
        return b""
    mode = encoded_source[:1]
    payload = encoded_source[1:]
    if mode == b"H":
        return huffman_decompress(payload)
    if mode == b"R":
        return payload
    raise ValueError("Invalid JSCC source mode tag after channel decoding/decryption.")

# ============================================================
# SBOX METRICS
# ============================================================
# Standard definitions (validated on the AES S-box: DU=4, NL=112,
# LAP=0.0625, SAC≈4.04 flipped bits).  Theoretical limits for any 8-bit
# S-box: NL <= 120 (best known bijective: 112), DU >= 2 (best known
# bijective: 4), LAP >= 0.0625 for the best known bijective S-boxes.
_X256 = np.arange(256, dtype=np.int64)


def _as_sbox_array(sbox):
    s = np.asarray(sbox, dtype=np.int64).ravel()
    if s.size != 256:
        raise ValueError("An 8-bit S-box must contain exactly 256 entries.")
    return s


def _parity_bits(values):
    v = np.asarray(values, dtype=np.uint8)
    return np.unpackbits(v[:, None], axis=1).sum(axis=1) & 1


def _walsh_spectrum(boolean_function):
    """Fast Walsh-Hadamard transform of a 256-entry 0/1 truth table."""
    w = 1 - 2 * np.asarray(boolean_function, dtype=np.int64)
    h = 1
    while h < 256:
        w = w.reshape(-1, 2, h)
        w = np.stack([w[:, 0] + w[:, 1], w[:, 0] - w[:, 1]], axis=1).reshape(-1)
        h *= 2
    return w


def _max_abs_walsh(sbox):
    """max over b != 0 and all a of |W_{b.S}(a)|."""
    s = _as_sbox_array(sbox)
    return int(max(np.abs(_walsh_spectrum(_parity_bits(s & b))).max() for b in range(1, 256)))


def diff_uniformity(sbox):
    """Max over dx != 0, dy of #{x : S(x) XOR S(x XOR dx) = dy}."""
    s = _as_sbox_array(sbox)
    return int(max(np.bincount(s ^ s[_X256 ^ dx], minlength=256).max() for dx in range(1, 256)))


def avalanche(sbox):
    """Strict avalanche: mean number of output bits that flip when one input bit flips (ideal 4)."""
    s = _as_sbox_array(sbox)
    total = 0
    for i in range(8):
        diff = (s ^ s[_X256 ^ (1 << i)]).astype(np.uint8)
        total += int(np.unpackbits(diff).sum())
    return total / (256 * 8)


def nonlinearity(sbox):
    """Walsh-spectrum nonlinearity of the S-box (min over all component functions)."""
    return 128 - _max_abs_walsh(sbox) / 2


def bit_independence(sbox):
    """
    Bit Independence Criterion (BIC-SAC style): for every single input-bit
    flip, correlate the change vectors of every pair of output bits.
    Returns 1 - max |correlation|; ideal close to 1.
    """
    s = _as_sbox_array(sbox)
    worst = 0.0
    for i in range(8):
        d = s ^ s[_X256 ^ (1 << i)]
        bits = (d[:, None] >> np.arange(8)) & 1
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.corrcoef(bits, rowvar=False)
        upper = np.abs(corr[np.triu_indices(8, 1)])
        upper = np.nan_to_num(upper, nan=1.0)  # constant change vector = fully dependent
        worst = max(worst, float(upper.max()))
    return 1.0 - worst


def lap(sbox):
    """Linear approximation probability (max bias) over all non-zero masks a, b."""
    return _max_abs_walsh(sbox) / 512.0


def nonlinearity_components(sbox):
    """Nonlinearity of the 8 coordinate Boolean functions f_i(x) = bit i of S(x)."""
    s = _as_sbox_array(sbox)
    return [float(128 - np.abs(_walsh_spectrum((s >> i) & 1)).max() / 2) for i in range(8)]


def bic_nonlinearity(sbox):
    """BIC-NL: nonlinearity of f_i XOR f_j for all 28 output-bit pairs (min, mean)."""
    s = _as_sbox_array(sbox)
    vals = [128 - np.abs(_walsh_spectrum(((s >> i) ^ (s >> j)) & 1)).max() / 2
            for i in range(8) for j in range(i + 1, 8)]
    return float(min(vals)), float(np.mean(vals))


def compute_sbox_metrics(sbox):
    """
    Definitions (n = 8):
      Walsh transform  W_f(a) = sum_x (-1)^(f(x) XOR a.x)
      Component NL     NL(f)  = 128 - max_a |W_f(a)| / 2
      Coordinate NL    NL of f_i(x) = bit i of S(x), i = 0..7  (min / avg / max)
      Vectorial NL     min over all 255 components b.S(x), b != 0
      DU / DP          max_{dx!=0,dy} #{x : S(x) XOR S(x XOR dx) = dy};  DP = DU / 256
      LAP (= LP)       max_{a, b!=0} |#{x : a.x = b.S(x)} / 256 - 1/2|
      SAC              P(output bit j flips | input bit i flips), 8x8 matrix
      BIC-SAC          1 - max |corr| between pairs of output-bit change vectors
      BIC-NL           NL of f_i XOR f_j over the 28 pairs
    """
    coord = nonlinearity_components(sbox)
    sac = sac_matrix(sbox)
    bic_nl_min, bic_nl_avg = bic_nonlinearity(sbox)
    du = diff_uniformity(sbox)
    fp, ofp = fixed_point_counts(sbox)
    return {
        "Differential Uniformity": du,
        "Differential Probability (DP)": du / 256.0,
        "Avalanche": avalanche(sbox),
        "SAC Mean": float(sac.mean()),
        "SAC Max Deviation": float(np.abs(sac - 0.5).max()),
        "Nonlinearity": nonlinearity(sbox),
        "Nonlinearity Coordinate Min": min(coord),
        "Nonlinearity Coordinate Avg": float(np.mean(coord)),
        "Nonlinearity Coordinate Max": max(coord),
        "Bit Independence": bit_independence(sbox),
        "BIC-NL Min": bic_nl_min,
        "BIC-NL Avg": bic_nl_avg,
        "LAP": lap(sbox),
        "Bijective": len(set(int(v) for v in sbox)) == 256,
        "Fixed Points": fp,
        "Opposite Fixed Points": ofp,
    }

# ============================================================
# CHAOTIC MAP HELPERS
# Pipeline block: S-box Encryption
# ============================================================
def _logistic_map_sequence(x0, r, size=256, transient=768):
    """Generate a chaotic sequence using the logistic map."""
    x = float(x0)
    r = float(r)
    out = []
    total = transient + size
    for t in range(total):
        x = r * x * (1.0 - x)
        # prevent numerical collapse to 0 or 1
        if x <= 1e-12 or x >= 1.0 - 1e-12:
            x = (x + 0.3141592653589793) % 1.0
        if t >= transient:
            out.append(x)
    return np.asarray(out, dtype=np.float64)


def chaotic_parameters_from_seed(seed):
    """
    Key-derived parameters [x0, r1, y0, r2, mix] of the two coupled logistic
    maps.  They are taken directly from the SHA-256-derived seed (no search /
    optimization step).
    """
    rnd = random.Random(seed)
    return np.array([
        0.05 + 0.90 * rnd.random(),    # x0
        3.90 + 0.0999 * rnd.random(),  # r1 (chaotic regime)
        0.05 + 0.90 * rnd.random(),    # y0
        3.90 + 0.0999 * rnd.random(),  # r2 (chaotic regime)
        0.50,                          # mix
    ], dtype=np.float64)


def _coupled_chaotic_sequence(params, seed, size=256):
    """
    Real sequence from two logistic maps mixed with coefficient `mix`:
        X = mix * L1(x0, r1) + (1 - mix) * L2(y0, r2) + tiny key jitter  (mod 1)
    """
    x0, r1, y0, r2, mix = params
    seq1 = _logistic_map_sequence(x0, r1, size=size, transient=768)
    seq2 = _logistic_map_sequence(y0, r2, size=size, transient=768)

    # Tiny deterministic SHA-256/key-controlled perturbation to avoid ties.
    rnd = random.Random(seed)
    jitter = np.asarray([rnd.random() for _ in range(size)], dtype=np.float64) * 1e-12
    return (mix * seq1 + (1.0 - mix) * seq2 + jitter) % 1.0


# ============================================================
# SINGLE KEY-DEPENDENT AFFINE-EQUIVALENT S-BOX (SHA-256 + CHAOTIC MAP)
# ============================================================
# Construction:  S_K(x) = A2 * INV(A1 * x XOR c1) XOR c2
#   INV  : multiplicative inverse in GF(2^8) modulo x^8+x^4+x^3+x+1 (INV(0)=0)
#   A1,A2: key-dependent invertible 8x8 binary matrices
#   c1,c2: key-dependent bytes
# A1, A2, c1, c2 are drawn from a byte stream produced by two coupled
# logistic maps (parameters [x0, r1, y0, r2, mix] derived from the key seed)
# XOR-ed with a SHA-256 counter-mode stream of the same key-derived seed.
#
# Because affine equivalence preserves the Walsh and difference spectra,
# EVERY S-box of this family has the cryptographic profile of the GF(2^8)
# inversion: nonlinearity 112 (all 255 component functions), differential
# uniformity 4 (DP = 4/256), linear approximation probability 2^-4.
# These invariants are verified for the generated S-box.
#
# ONE S-box is generated per image (no cascade, no PSO optimization).
_GF256_POLY = 0x11B


def _gf256_mul(a, b):
    r = 0
    while b:
        if b & 1:
            r ^= a
        a = ((a << 1) ^ _GF256_POLY) if a & 0x80 else (a << 1)
        b >>= 1
    return r


def _build_gf256_inverse():
    exp = [0] * 255
    log = [0] * 256
    x = 1
    for i in range(255):
        exp[i] = x
        log[x] = i
        x = _gf256_mul(x, 3)          # 3 generates GF(2^8)*
    inv = np.zeros(256, dtype=np.int64)
    for a in range(1, 256):
        inv[a] = exp[(255 - log[a]) % 255]
    return inv


GF256_INVERSE = _build_gf256_inverse()


def _gf2_rank(M):
    A = (np.asarray(M, dtype=np.uint8) & 1).copy()
    rank = 0
    rows, cols = A.shape
    for c in range(cols):
        piv = [r for r in range(rank, rows) if A[r, c]]
        if not piv:
            continue
        A[[rank, piv[0]]] = A[[piv[0], rank]]
        for r in range(rows):
            if r != rank and A[r, c]:
                A[r] ^= A[rank]
        rank += 1
    return rank


def _apply_gf2_matrix(M, x):
    """y = M x over GF(2) for byte vector x (bit i of x = coordinate i)."""
    bits = (np.asarray(x, dtype=np.int64)[:, None] >> np.arange(8)) & 1
    out = (bits @ np.asarray(M, dtype=np.int64).T) % 2
    return (out << np.arange(8)).sum(axis=1)


def _key_byte_stream(seed, n_bytes):
    out = bytearray()
    counter = 0
    while len(out) < n_bytes:
        out += hashlib.sha256(b"AFFINE-SBOX|" + int(seed).to_bytes(8, "big") + counter.to_bytes(4, "big")).digest()
        counter += 1
    return np.frombuffer(bytes(out[:n_bytes]), dtype=np.uint8).astype(np.int64)


def _affine_sbox_from_stream(stream):
    """Build S = A2*INV(A1*x+c1)+c2 from a byte stream; returns (sbox, params)."""
    pos = 0
    mats = []
    while len(mats) < 2:
        if pos + 8 > len(stream):
            raise ValueError("Byte stream too short to find two invertible matrices.")
        rows = stream[pos:pos + 8]
        M = ((rows[:, None] >> np.arange(8)) & 1).astype(np.uint8)
        pos += 8
        if _gf2_rank(M) == 8:
            mats.append(M)
    c1, c2 = int(stream[pos]), int(stream[pos + 1])
    x = np.arange(256, dtype=np.int64)
    s = _apply_gf2_matrix(mats[1], GF256_INVERSE[_apply_gf2_matrix(mats[0], x) ^ c1]) ^ c2
    return s.astype(np.uint8), {"A1": mats[0], "A2": mats[1], "c1": c1, "c2": c2}


def _affine_sbox_from_seed(seed):
    # 512 bytes = 64 candidate matrices; a random 8x8 GF(2) matrix is
    # invertible with probability ~0.29, so two are found with overwhelming
    # probability.  If not, the SHA-256 stream is extended deterministically.
    params = chaotic_parameters_from_seed(seed)
    chaos = _coupled_chaotic_sequence(params, seed, size=512)
    chaos_bytes = (np.floor(chaos * (1 << 24)).astype(np.int64)) & 0xFF
    stream = chaos_bytes ^ _key_byte_stream(seed, chaos_bytes.size)
    try:
        sbox, affine = _affine_sbox_from_stream(stream)
    except ValueError:
        extra = _key_byte_stream(seed ^ 0x5A5A5A5A5A5A5A5A, 4096)
        sbox, affine = _affine_sbox_from_stream(np.concatenate([stream, extra]))
    return sbox, {"chaotic_params": params.tolist(), "affine_params": affine}


def sac_matrix(sbox):
    """8x8 matrix: probability that output bit j flips when input bit i flips."""
    s = _as_sbox_array(sbox)
    return np.array([[np.mean(((s ^ s[_X256 ^ (1 << i)]) >> j) & 1) for j in range(8)] for i in range(8)])


def fixed_point_counts(sbox):
    s = _as_sbox_array(sbox)
    return int(np.sum(s == _X256)), int(np.sum(s == (_X256 ^ 0xFF)))


def verify_affine_invariants(sbox):
    """Checks that the generated S-box has the inversion profile (NL 112, DU 4, LAP 2^-4)."""
    return (
        len(set(int(v) for v in sbox)) == 256
        and nonlinearity(sbox) == 112
        and diff_uniformity(sbox) == 4
        and abs(lap(sbox) - 0.0625) < 1e-12
    )


@functools.lru_cache(maxsize=512)
def _generate_sbox_cached(seed):
    sbox, info = _affine_sbox_from_seed(seed)
    if not verify_affine_invariants(sbox):
        raise RuntimeError("Generated S-box failed the affine-equivalence invariant check.")
    sbox = sbox.astype(np.uint8)
    sbox.setflags(write=False)
    return sbox, info


def generate_sbox(seed):
    """Key-dependent affine-equivalent S-box (memoized per seed)."""
    return _generate_sbox_cached(int(seed))[0].copy()


def sbox_generation_info(seed):
    """Chaotic-map and affine parameters of the S-box generated for this seed."""
    return _generate_sbox_cached(int(seed))[1]


def derive_image_sbox_seed(key_bytes: bytes, image_index: int) -> int:
    """64-bit seed of the per-image S-box (SHA-256 of key and image index)."""
    return key_bytes_to_seed(key_bytes, suffix=f"SBOX|image={int(image_index)}".encode())


def derive_image_sbox(key_bytes: bytes, image_index: int):
    """
    The single key-derived S-box used by BOTH the transmission path and
    every security experiment, so the reported security metrics describe the
    exact cipher instance that is transmitted.
    """
    return generate_sbox(derive_image_sbox_seed(key_bytes, image_index))


def inverse_sbox_table(sbox):
    inv = np.zeros(256, dtype=np.uint8)
    for i in range(256):
        inv[int(sbox[i])] = i
    return inv


def sbox_substitute(data, sbox):
    """Byte-wise substitution with the single S-box."""
    arr = np.frombuffer(data, dtype=np.uint8)
    return np.asarray(sbox, dtype=np.uint8)[arr].tobytes()


def sbox_inverse_substitute(data, sbox):
    """Inverse byte-wise substitution."""
    arr = np.frombuffer(data, dtype=np.uint8)
    return inverse_sbox_table(sbox)[arr].tobytes()



# ============================================================
# CHACHA20 KEY-DERIVED KEYSTREAM + BIDIRECTIONAL DIFFUSION
# ============================================================
# Security path:
#   Single key-dependent S-box
#       -> forward plaintext-dependent diffusion
#       -> backward plaintext-dependent diffusion
#       -> final ChaCha20 XOR
#
# IMPORTANT:
# The differential NPCR/UACI test is NOT altered.  The diffusion layer is
# part of the actual encryption/decryption algorithm so a one-pixel change
# can propagate through the ciphertext before the standard C1-vs-C2 test.
#
# EXACT CHACHA20 VARIANT (as described in the manuscript, Section 3.1.3)
#   Variant : IETF ChaCha20, 20 rounds (RFC 8439), via `cryptography`.
#   Key     : K = SHA-256("CHACHA20_KEY|" || secret)            -> 256 bits
#   Nonce   : N_s = SHA-256("CHACHA20_NONCE|" || secret || "|" || ctx_s)[0:12]
#                                                               -> 96 bits
#   Counter : 32-bit block counter, initialised to 0 for every stream.
#   Library input: 16 bytes = counter (4 B, little-endian, = 0) || N_s.
#   ctx_s   = image index | source length | 128-bit random message nonce
#             (fresh per packet, secrets.token_bytes) | stage label, where the
#             stage label is DIFFUSION-FORWARD, DIFFUSION-BACKWARD or
#             FINAL-CHACHA20-XOR.  Hence every (image, packet, stage) uses a
#             different 96-bit nonce under the same 256-bit key.
#   Limits  : one stream <= 2^32 blocks x 64 B = 256 GiB (counter never wraps
#             for any image); 96-bit nonce collision probability for q
#             streams <= q^2 / 2^97 (birthday bound).
#   Check   : chacha20_rfc8439_self_test() reproduces the RFC 8439 test vector.
# ============================================================
CHACHA20_KEY_BITS = 256
CHACHA20_NONCE_BITS = 96
CHACHA20_COUNTER_BITS = 32
CHACHA20_INITIAL_COUNTER = 0
CHACHA20_STAGE_LABELS = (b"|DIFFUSION-FORWARD", b"|DIFFUSION-BACKWARD", b"|FINAL-CHACHA20-XOR")


def chacha20_rfc8439_self_test() -> bool:
    """RFC 8439 Section 2.4.2 test vector: confirms the IETF ChaCha20 variant."""
    key = bytes(range(32))
    nonce = bytes.fromhex("000000000000004a00000000")
    counter = (1).to_bytes(4, "little")
    pt = (b"Ladies and Gentlemen of the class of '99: If I could offer you only one "
          b"tip for the future, sunscreen would be it.")
    ct = Cipher(algorithms.ChaCha20(key, counter + nonce), mode=None).encryptor().update(pt)
    return ct[:16].hex() == "6e2e359a2568f98041ba0728dd0d6981"


def chacha20_stage_parameters(key_bytes: bytes, context: bytes) -> dict:
    """Exact key/nonce/counter values used for one packet (for the report)."""
    key, _ = chacha20_key_and_nonce(key_bytes, b"")
    stages = {}
    for label in CHACHA20_STAGE_LABELS:
        _, n16 = chacha20_key_and_nonce(key_bytes, context + label)
        stages[label.decode().strip("|")] = {
            "counter": int.from_bytes(n16[:4], "little"),
            "nonce96": n16[4:].hex(),
        }
    return {
        "key_bits": len(key) * 8,
        "key_fingerprint": hashlib.sha256(b"KEY-FINGERPRINT|" + key).hexdigest()[:16],
        "stages": stages,
    }


def chacha20_key_and_nonce(key_bytes: bytes, context: bytes = b""):
    """
    Domain-separated ChaCha20 key derivation.

    key_bytes -> SHA-256("CHACHA20_KEY" || key_bytes) -> 256-bit key
    nonce     -> 32-bit block counter = 0 || SHA-256("CHACHA20_NONCE" || key_bytes || context)[:12]

    The `cryptography` ChaCha20 primitive takes a 16-byte value made of a
    32-bit little-endian block counter followed by a 96-bit nonce (RFC 7539).
    The counter now always starts at 0, so it can never wrap within a message.

    Different context strings are used for the forward diffusion stream,
    backward diffusion stream, and final XOR stream.
    """
    chacha_key = hashlib.sha256(b"CHACHA20_KEY|" + key_bytes).digest()
    nonce96 = hashlib.sha256(
        b"CHACHA20_NONCE|" + key_bytes + b"|" + context
    ).digest()[:12]
    return chacha_key, b"\x00\x00\x00\x00" + nonce96


def chacha20_keystream(length: int, key_bytes: bytes, context: bytes = b"") -> bytes:
    """Generate a ChaCha20 keystream of the requested length."""
    if length <= 0:
        return b""

    chacha_key, nonce = chacha20_key_and_nonce(key_bytes, context)
    cipher = Cipher(algorithms.ChaCha20(chacha_key, nonce), mode=None)
    encryptor = cipher.encryptor()
    return encryptor.update(b"\x00" * length) + encryptor.finalize()


def xor_stream(data: bytes, key_bytes: bytes, context: bytes = b"") -> bytes:
    """XOR data with a domain-separated ChaCha20 keystream."""
    if len(data) == 0:
        return b""

    stream = chacha20_keystream(len(data), key_bytes, context)
    arr = np.frombuffer(data, dtype=np.uint8)
    ks = np.frombuffer(stream, dtype=np.uint8)
    return np.bitwise_xor(arr, ks).tobytes()


# 64-bit mask used by the reversible diffusion state update.
_MASK64 = (1 << 64) - 1


def _mix64(x: int) -> int:
    """
    Deterministic nonlinear 64-bit mixing function used only to evolve
    the diffusion feedback state.

    This is not a replacement for ChaCha20.  ChaCha20 remains the
    cryptographic key-stream generator; _mix64 makes the feedback state
    highly sensitive to earlier ciphertext bytes.
    """
    x &= _MASK64
    x ^= x >> 30
    x = (x * 0xBF58476D1CE4E5B9) & _MASK64
    x ^= x >> 27
    x = (x * 0x94D049BB133111EB) & _MASK64
    x ^= x >> 31
    return x & _MASK64


def _diffusion_iv(key_bytes: bytes, context: bytes, label: bytes) -> int:
    """Derive a deterministic 64-bit IV for one diffusion direction."""
    digest = hashlib.sha256(
        b"DIFFUSION_IV|" + label + b"|" + key_bytes + b"|" + context
    ).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def bidirectional_diffuse(
    data: bytes,
    diffusion_sbox,
    key_bytes: bytes,
    context: bytes = b""
) -> bytes:
    """
    Reversible two-pass plaintext-dependent byte diffusion.

    Forward pass:
      every output byte depends on the current substituted byte, a
      ChaCha20-derived diffusion byte, and a feedback state that contains
      previous forward ciphertext information.

    Backward pass:
      repeats the same principle from the end of the payload toward the
      beginning.  Therefore a local plaintext change can propagate in both
      directions across the complete ciphertext.

    The function is length preserving.
    """
    arr = np.frombuffer(data, dtype=np.uint8).copy()
    n = arr.size

    if n == 0:
        return b""

    diffusion_sbox = np.asarray(diffusion_sbox, dtype=np.uint8)
    if diffusion_sbox.size != 256:
        raise ValueError("Diffusion S-box must contain exactly 256 entries.")

    # Independent ChaCha20 streams for the two diffusion directions.
    forward_ks = np.frombuffer(
        chacha20_keystream(
            n,
            key_bytes,
            context + b"|DIFFUSION-FORWARD"
        ),
        dtype=np.uint8
    )
    backward_ks = np.frombuffer(
        chacha20_keystream(
            n,
            key_bytes,
            context + b"|DIFFUSION-BACKWARD"
        ),
        dtype=np.uint8
    )

    # ------------------------------------------------------------
    # FORWARD DIFFUSION: left -> right
    # ------------------------------------------------------------
    forward = np.empty_like(arr)
    state = _diffusion_iv(
        key_bytes,
        context,
        b"FORWARD"
    )

    for i in range(n):
        state_mix = _mix64(
            state + 0x9E3779B97F4A7C15 + i
        )

        sbox_index = (
            state_mix ^ int(forward_ks[i])
        ) & 0xFF

        mask = (
            int(diffusion_sbox[sbox_index])
            ^ ((state_mix >> 8) & 0xFF)
        )

        forward[i] = np.uint8(
            int(arr[i]) ^ mask
        )

        # The next state depends on this forward ciphertext byte.
        # Thus a local plaintext difference affects later states.
        state = _mix64(
            state_mix
            ^ int(forward[i])
            ^ ((i + 1) * 0x100000001B3)
        )

    # ------------------------------------------------------------
    # BACKWARD DIFFUSION: right -> left
    # ------------------------------------------------------------
    backward = np.empty_like(forward)
    state = _diffusion_iv(
        key_bytes,
        context,
        b"BACKWARD"
    )

    for step, i in enumerate(range(n - 1, -1, -1)):
        state_mix = _mix64(
            state + 0xD1B54A32D192ED03 + step
        )

        sbox_index = (
            state_mix ^ int(backward_ks[i])
        ) & 0xFF

        mask = (
            int(diffusion_sbox[sbox_index])
            ^ ((state_mix >> 16) & 0xFF)
        )

        backward[i] = np.uint8(
            int(forward[i]) ^ mask
        )

        # The next reverse-direction state depends on the backward
        # ciphertext byte, propagating a difference toward lower indices.
        state = _mix64(
            state_mix
            ^ int(backward[i])
            ^ ((step + 1) * 0x9E3779B1)
        )

    return backward.tobytes()


def bidirectional_undiffuse(
    data: bytes,
    diffusion_sbox,
    key_bytes: bytes,
    context: bytes = b""
) -> bytes:
    """
    Exact inverse of bidirectional_diffuse().

    Decryption first inverts the backward pass, then the forward pass.
    The feedback states are reproducible because encryption-state updates
    depend on ciphertext bytes that are available to the receiver.
    """
    backward = np.frombuffer(data, dtype=np.uint8).copy()
    n = backward.size

    if n == 0:
        return b""

    diffusion_sbox = np.asarray(diffusion_sbox, dtype=np.uint8)
    if diffusion_sbox.size != 256:
        raise ValueError("Diffusion S-box must contain exactly 256 entries.")

    forward_ks = np.frombuffer(
        chacha20_keystream(
            n,
            key_bytes,
            context + b"|DIFFUSION-FORWARD"
        ),
        dtype=np.uint8
    )
    backward_ks = np.frombuffer(
        chacha20_keystream(
            n,
            key_bytes,
            context + b"|DIFFUSION-BACKWARD"
        ),
        dtype=np.uint8
    )

    # ------------------------------------------------------------
    # INVERT BACKWARD DIFFUSION: right -> left
    # ------------------------------------------------------------
    forward = np.empty_like(backward)
    state = _diffusion_iv(
        key_bytes,
        context,
        b"BACKWARD"
    )

    for step, i in enumerate(range(n - 1, -1, -1)):
        state_mix = _mix64(
            state + 0xD1B54A32D192ED03 + step
        )

        sbox_index = (
            state_mix ^ int(backward_ks[i])
        ) & 0xFF

        mask = (
            int(diffusion_sbox[sbox_index])
            ^ ((state_mix >> 16) & 0xFF)
        )

        forward[i] = np.uint8(
            int(backward[i]) ^ mask
        )

        # IMPORTANT: update with the encrypted backward byte, exactly as
        # the encoder did.
        state = _mix64(
            state_mix
            ^ int(backward[i])
            ^ ((step + 1) * 0x9E3779B1)
        )

    # ------------------------------------------------------------
    # INVERT FORWARD DIFFUSION: left -> right
    # ------------------------------------------------------------
    substituted = np.empty_like(forward)
    state = _diffusion_iv(
        key_bytes,
        context,
        b"FORWARD"
    )

    for i in range(n):
        state_mix = _mix64(
            state + 0x9E3779B97F4A7C15 + i
        )

        sbox_index = (
            state_mix ^ int(forward_ks[i])
        ) & 0xFF

        mask = (
            int(diffusion_sbox[sbox_index])
            ^ ((state_mix >> 8) & 0xFF)
        )

        substituted[i] = np.uint8(
            int(forward[i]) ^ mask
        )

        # IMPORTANT: update with the forward ciphertext byte, exactly as
        # the encoder did.
        state = _mix64(
            state_mix
            ^ int(forward[i])
            ^ ((i + 1) * 0x100000001B3)
        )

    return substituted.tobytes()


def sbox_encrypt(data, sbox, key_bytes, context: bytes = b""):
    """
    Full security layer:
      1) single key-dependent S-box substitution,
      2) bidirectional plaintext-dependent diffusion,
      3) final domain-separated ChaCha20 XOR.
    """
    substituted = sbox_substitute(data, sbox)

    # Reuse the same S-box as the nonlinear lookup table for the feedback
    # diffusion layer.  This adds no ciphertext length.
    diffused = bidirectional_diffuse(
        substituted,
        diffusion_sbox=sbox,
        key_bytes=key_bytes,
        context=context
    )

    encrypted = xor_stream(
        diffused,
        key_bytes,
        context + b"|FINAL-CHACHA20-XOR"
    )
    return encrypted


def sbox_decrypt(data, sbox, key_bytes, context: bytes = b""):
    """
    Exact inverse of sbox_encrypt():
      final ChaCha20 XOR -> inverse diffusion -> inverse S-box substitution.
    """
    diffused = xor_stream(
        data,
        key_bytes,
        context + b"|FINAL-CHACHA20-XOR"
    )

    substituted = bidirectional_undiffuse(
        diffused,
        diffusion_sbox=sbox,
        key_bytes=key_bytes,
        context=context
    )

    recovered = sbox_inverse_substitute(substituted, sbox)
    return recovered


# ============================================================
# FRESH PER-MESSAGE NONCE PACKETIZATION
# ============================================================
# The cryptography ChaCha20 primitive used here accepts a 16-byte nonce.
# Production transmissions generate a fresh random nonce for every encrypted
# message.  The nonce is sent in clear as the first 16 bytes of the protected
# packet; it is not secret, but it MUST be unique for a given key.
MESSAGE_NONCE_BYTES = 16
MAC_TAG_BYTES = 16
MAX_TRANSMISSION_ATTEMPTS = 8      # per link frame (selective-repeat ARQ)
LINK_SEGMENT_BYTES = 1024          # encrypted bytes per link frame
LINK_CRC_BYTES = 4                 # CRC-32 for link-layer error detection
LINK_FRAME_BITS = (LINK_SEGMENT_BYTES + LINK_CRC_BYTES) * 8
PACKET_OVERHEAD_BYTES = MESSAGE_NONCE_BYTES + MAC_TAG_BYTES


_ISSUED_MESSAGE_NONCES = {}   # key fingerprint -> set of issued 128-bit message nonces


class PacketAuthenticationError(ValueError):
    """Raised when the packet MAC does not verify (channel error or tampering)."""


def _context_with_message_nonce(base_context: bytes, nonce: bytes) -> bytes:
    if len(nonce) != MESSAGE_NONCE_BYTES:
        raise ValueError(f"Message nonce must contain exactly {MESSAGE_NONCE_BYTES} bytes.")
    return base_context + b"|MESSAGE-NONCE=" + nonce.hex().encode()


def _packet_mac_key(key_bytes: bytes) -> bytes:
    """MAC key, domain-separated from the ChaCha20 key."""
    return hashlib.sha256(b"PACKET_HMAC_KEY|" + key_bytes).digest()


def _packet_tag(key_bytes: bytes, base_context: bytes, nonce: bytes, ciphertext: bytes) -> bytes:
    msg = (
        b"PACKET-MAC|" + len(base_context).to_bytes(4, "big") + base_context
        + nonce + ciphertext
    )
    return hmac.new(_packet_mac_key(key_bytes), msg, hashlib.sha256).digest()[:MAC_TAG_BYTES]


def secure_encrypt_packet(data, sbox, key_bytes, base_context: bytes = b"", nonce=None):
    """Encrypt-then-MAC packet: nonce (16 B) || ciphertext || HMAC-SHA256 tag (16 B).

    A caller may provide ``nonce`` only for a controlled security experiment.
    Normal communication should leave it as None so a fresh random nonce is
    generated with ``secrets.token_bytes``.

    The tag authenticates the context, nonce and ciphertext.  It gives the
    receiver integrity/tamper detection and also tells it reliably whether
    residual channel errors survived LDPC decoding (used for ARQ).
    """
    if nonce is None:
        # Production path: fresh 128-bit random message nonce, checked against
        # every nonce already issued under this key in this session; a repeat
        # (probability ~q^2/2^129) is rejected and redrawn.
        key_id = hashlib.sha256(b"NONCE-REGISTRY|" + key_bytes).digest()
        used = _ISSUED_MESSAGE_NONCES.setdefault(key_id, set())

        def _draw():
            if REPRODUCIBLE_MODE:
                ctr = _REPRO_NONCE_COUNTER.get(key_id, 0)
                _REPRO_NONCE_COUNTER[key_id] = ctr + 1
                return hashlib.sha256(
                    b"REPRO-NONCE|" + int(MASTER_SEED).to_bytes(8, "big") + key_id + ctr.to_bytes(8, "big")
                ).digest()[:MESSAGE_NONCE_BYTES]
            return secrets.token_bytes(MESSAGE_NONCE_BYTES)

        nonce = _draw()
        while nonce in used:
            nonce = _draw()
        used.add(nonce)
    nonce = bytes(nonce)
    context = _context_with_message_nonce(base_context, nonce)
    ciphertext = sbox_encrypt(data, sbox, key_bytes, context=context)
    tag = _packet_tag(key_bytes, base_context, nonce, ciphertext)
    return nonce + ciphertext + tag, nonce


def secure_decrypt_packet(packet, sbox, key_bytes, base_context: bytes = b""):
    """Verify the MAC first; decrypt only authenticated packets."""
    packet = bytes(packet)
    if len(packet) < PACKET_OVERHEAD_BYTES:
        raise PacketAuthenticationError("Packet is too short to contain nonce and MAC tag.")
    nonce = packet[:MESSAGE_NONCE_BYTES]
    ciphertext = packet[MESSAGE_NONCE_BYTES:-MAC_TAG_BYTES]
    tag = packet[-MAC_TAG_BYTES:]
    expected = _packet_tag(key_bytes, base_context, nonce, ciphertext)
    if not hmac.compare_digest(tag, expected):
        raise PacketAuthenticationError(
            "Packet authentication failed (residual channel errors or tampering)."
        )
    context = _context_with_message_nonce(base_context, nonce)
    plaintext = sbox_decrypt(ciphertext, sbox, key_bytes, context=context)
    return plaintext, nonce


# ============================================================
# IEEE 802.11n QC-LDPC CHANNEL CODING (n = 648, Z = 27)
# Pipeline block: Channel Coding (LDPC)
# ============================================================
# Prototype (exponent) matrices of the IEEE 802.11n/ac/ax LDPC codes for
# codeword length n = 648 bits and lifting size Z = 27 (IEEE Std 802.11-2020,
# Annex F).  Entry -1 = 27x27 all-zero block; entry s >= 0 = 27x27 identity
# matrix cyclically shifted to the right by s columns.
#   Rate 1/2 : 12 x 24 prototype, k = 324, m = 324
#   Rate 2/3 :  8 x 24 prototype, k = 432, m = 216
#   Rate 3/4 :  6 x 24 prototype, k = 486, m = 162
#   Rate 5/6 :  4 x 24 prototype, k = 540, m = 108
# The rate-3/4 and rate-5/6 matrices are identical to the IEEE 802.11
# matrices used in the MathWorks ldpcQuasiCyclicMatrix / ldpcEncoderConfig
# documentation.  All four are checked at import time for the structural
# properties of the standard (dual-diagonal parity part, full rank,
# non-zero count, no length-4 cycles) by validate_ldpc_80211n().
LDPC_Z = 27
LDPC_N = 648

_LDPC_PROTOTYPES = {
    (324, 324): [  # R = 1/2
        [ 0, -1, -1, -1,  0,  0, -1, -1,  0, -1, -1,  0,  1,  0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [22,  0, -1, -1, 17, -1,  0,  0, 12, -1, -1, -1, -1,  0,  0, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [ 6, -1,  0, -1, 10, -1, -1, -1, 24, -1,  0, -1, -1, -1,  0,  0, -1, -1, -1, -1, -1, -1, -1, -1],
        [ 2, -1, -1,  0, 20, -1, -1, -1, 25,  0, -1, -1, -1, -1, -1,  0,  0, -1, -1, -1, -1, -1, -1, -1],
        [23, -1, -1, -1,  3, -1, -1, -1,  0, -1,  9, 11, -1, -1, -1, -1,  0,  0, -1, -1, -1, -1, -1, -1],
        [24, -1, 23,  1, 17, -1,  3, -1, 10, -1, -1, -1, -1, -1, -1, -1, -1,  0,  0, -1, -1, -1, -1, -1],
        [25, -1, -1, -1,  8, -1, -1, -1,  7, 18, -1, -1,  0, -1, -1, -1, -1, -1,  0,  0, -1, -1, -1, -1],
        [13, 24, -1, -1,  0, -1,  8, -1,  6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,  0,  0, -1, -1, -1],
        [ 7, 20, -1, 16, 22, 10, -1, -1, 23, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,  0,  0, -1, -1],
        [11, -1, -1, -1, 19, -1, -1, -1, 13, -1,  3, 17, -1, -1, -1, -1, -1, -1, -1, -1, -1,  0,  0, -1],
        [25, -1,  8, -1, 23, 18, -1, 14,  9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,  0,  0],
        [ 3, -1, -1, -1, 16, -1, -1,  2, 25,  5, -1, -1,  1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,  0],
    ],
    (432, 216): [  # R = 2/3
        [25, 26, 14, -1, 20, -1,  2, -1,  4, -1, -1,  8, -1, 16, -1, 18,  1,  0, -1, -1, -1, -1, -1, -1],
        [10,  9, 15, 11, -1,  0, -1,  1, -1, -1, 18, -1,  8, -1, 10, -1, -1,  0,  0, -1, -1, -1, -1, -1],
        [16,  2, 20, 26, 21, -1,  6, -1,  1, 26, -1,  7, -1, -1, -1, -1, -1, -1,  0,  0, -1, -1, -1, -1],
        [10, 13,  5,  0, -1,  3, -1,  7, -1, -1, 26, -1, -1, 13, -1, 16, -1, -1, -1,  0,  0, -1, -1, -1],
        [23, 14, 24, -1, 12, -1, 19, -1, 17, -1, -1, -1, 20, -1, 21, -1,  0, -1, -1, -1,  0,  0, -1, -1],
        [ 6, 22,  9, 20, -1, 25, -1, 17, -1,  8, -1, 14, -1, 18, -1, -1, -1, -1, -1, -1, -1,  0,  0, -1],
        [14, 23, 21, 11, 20, -1, 24, -1, 18, -1, 19, -1, -1, -1, -1, 22, -1, -1, -1, -1, -1, -1,  0,  0],
        [17, 11, 11, 20, -1, 21, -1, 26, -1,  3, -1, -1, 18, -1, 26, -1,  1, -1, -1, -1, -1, -1, -1,  0],
    ],
    (486, 162): [  # R = 3/4
        [16, 17, 22, 24,  9,  3, 14, -1,  4,  2,  7, -1, 26, -1,  2, -1, 21, -1,  1,  0, -1, -1, -1, -1],
        [25, 12, 12,  3,  3, 26,  6, 21, -1, 15, 22, -1, 15, -1,  4, -1, -1, 16, -1,  0,  0, -1, -1, -1],
        [25, 18, 26, 16, 22, 23,  9, -1,  0, -1,  4, -1,  4, -1,  8, 23, 11, -1, -1, -1,  0,  0, -1, -1],
        [ 9,  7,  0,  1, 17, -1, -1,  7,  3, -1,  3, 23, -1, 16, -1, -1, 21, -1,  0, -1, -1,  0,  0, -1],
        [24,  5, 26,  7,  1, -1, -1, 15, 24, 15, -1,  8, -1, 13, -1, 13, -1, 11, -1, -1, -1, -1,  0,  0],
        [ 2,  2, 19, 14, 24,  1, 15, 19, -1, 21, -1,  2, -1, 24, -1,  3, -1,  2,  1, -1, -1, -1, -1,  0],
    ],
    (540, 108): [  # R = 5/6
        [17, 13,  8, 21,  9,  3, 18, 12, 10,  0,  4, 15, 19,  2,  5, 10, 26, 19, 13, 13,  1,  0, -1, -1],
        [ 3, 12, 11, 14, 11, 25,  5, 18,  0,  9,  2, 26, 26, 10, 24,  7, 14, 20,  4,  2, -1,  0,  0, -1],
        [22, 16,  4,  3, 10, 21, 12,  5, 21, 14, 19,  5, -1,  8,  5, 18, 11,  5,  5, 15,  0, -1,  0,  0],
        [ 7,  7, 14, 14,  4, 16, 16, 24, 24, 10,  1,  7, 15,  6, 10, 26,  8, 18, 21, 14,  1, -1, -1,  0],
    ],
}

LDPC_RATE_LABELS = {(324, 324): "1/2", (432, 216): "2/3", (486, 162): "3/4", (540, 108): "5/6"}
LDPC_MIN_SUM_SCALE = 0.75     # normalized min-sum scaling factor
LDPC_MAX_ITER = 50            # maximum decoder iterations (early stop on zero syndrome)
LDPC_LLR_CLIP = 30.0


def _expand_prototype(proto, z=LDPC_Z):
    proto = np.asarray(proto, dtype=np.int64)
    mb, nb = proto.shape
    H = np.zeros((mb * z, nb * z), dtype=np.uint8)
    eye = np.eye(z, dtype=np.uint8)
    for i in range(mb):
        for j in range(nb):
            s = proto[i, j]
            if s >= 0:
                H[i * z:(i + 1) * z, j * z:(j + 1) * z] = np.roll(eye, s, axis=1)
    return H


def _gf2_inverse(A):
    A = A.copy().astype(np.uint8) & 1
    n = A.shape[0]
    aug = np.concatenate([A, np.eye(n, dtype=np.uint8)], axis=1)
    row = 0
    for col in range(n):
        pivots = np.nonzero(aug[row:, col])[0]
        if pivots.size == 0:
            raise ValueError("Parity part of H is singular over GF(2).")
        p = row + pivots[0]
        if p != row:
            aug[[row, p]] = aug[[p, row]]
        others = np.nonzero(aug[:, col])[0]
        others = others[others != row]
        aug[others] ^= aug[row]
        row += 1
    return aug[:, n:]


@functools.lru_cache(maxsize=8)
def get_ldpc_code(k, m):
    """
    Build one IEEE 802.11n code (n = 648): H, systematic encoder A = Hp^-1 Hs
    (codeword = [info | parity], parity = A info mod 2) and the edge lists
    used by the vectorized normalized min-sum decoder.
    """
    key = (int(k), int(m))
    if key not in _LDPC_PROTOTYPES:
        raise ValueError(f"Unsupported 802.11n code (k={k}, m={m}); use one of {list(_LDPC_PROTOTYPES)}.")
    H = _expand_prototype(_LDPC_PROTOTYPES[key])
    n = H.shape[1]
    Hs, Hp = H[:, :key[0]], H[:, key[0]:]
    A = (_gf2_inverse(Hp).astype(np.int64) @ Hs.astype(np.int64)) % 2

    check_idx, var_idx = np.nonzero(H)            # edges sorted by check node
    order = np.lexsort((var_idx, check_idx))
    check_idx, var_idx = check_idx[order], var_idx[order]
    starts = np.flatnonzero(np.r_[True, check_idx[1:] != check_idx[:-1]])
    n_edges = check_idx.size
    from scipy import sparse
    var_edge = sparse.csr_matrix(
        (np.ones(n_edges, dtype=np.float64), (var_idx, np.arange(n_edges))), shape=(n, n_edges)
    )
    H_sparse = sparse.csr_matrix(H.astype(np.int64))
    return {
        "H": H, "A": A.astype(np.uint8), "k": key[0], "m": key[1], "n": n,
        "check_idx": check_idx, "var_idx": var_idx, "starts": starts,
        "var_edge": var_edge, "H_sparse": H_sparse,
        "rate_label": LDPC_RATE_LABELS[key],
        "prototype": np.asarray(_LDPC_PROTOTYPES[key], dtype=np.int64),
    }


def validate_ldpc_80211n():
    """Structural checks of every prototype; returns a list of report lines."""
    lines = []
    for key in _LDPC_PROTOTYPES:
        code = get_ldpc_code(*key)
        P = code["prototype"]
        mb = P.shape[0]
        nonzero = int(np.sum(P >= 0))
        H = code["H"]
        # dual-diagonal parity part (columns kb..23 of the prototype)
        kb = 24 - mb
        dual = all(P[i, kb + 1 + i] == 0 and P[i + 1, kb + 1 + i] == 0 for i in range(mb - 1))
        first_parity_col = P[:, kb]
        # zero-syndrome check of random codewords
        info = np.random.default_rng(0).integers(0, 2, (4, code["k"])).astype(np.uint8)
        cw = ldpc_encode_blocks(info, *key)
        syndrome_ok = not np.any((cw.astype(np.int64) @ H.T.astype(np.int64)) % 2)
        # length-4 cycles: two block rows sharing two block columns with
        # (s_ia - s_ib + s_jb - s_ja) mod Z == 0
        four_cycles = 0
        for i in range(mb):
            for j in range(i + 1, mb):
                cols = np.nonzero((P[i] >= 0) & (P[j] >= 0))[0]
                for a_idx in range(len(cols)):
                    for b_idx in range(a_idx + 1, len(cols)):
                        a, b = cols[a_idx], cols[b_idx]
                        if (P[i, a] - P[i, b] + P[j, b] - P[j, a]) % LDPC_Z == 0:
                            four_cycles += 1
        lines.append(
            f"R={code['rate_label']}: H {H.shape[0]}x{H.shape[1]}, k={code['k']}, "
            f"prototype non-zeros={nonzero}, dual-diagonal parity={dual}, "
            f"first parity column shifts={[int(v) for v in first_parity_col if v >= 0]}, "
            f"encoder syndrome check={syndrome_ok}, length-4 cycles={four_cycles}"
        )
    return lines


def ldpc_encode_blocks(info_blocks, k, m):
    """Systematic encoding of a (B x k) array of information blocks -> (B x n)."""
    code = get_ldpc_code(k, m)
    info = np.asarray(info_blocks, dtype=np.uint8).reshape(-1, code["k"])
    parity = (info.astype(np.int64) @ code["A"].T.astype(np.int64)) % 2
    return np.concatenate([info, parity.astype(np.uint8)], axis=1)


def ldpc_encode_bits(message_bits, seed=None, k=324, m=324):
    """
    Encode a bit stream with the IEEE 802.11n (648, k) QC-LDPC code.
    The stream is zero-padded to a multiple of k.  `seed` is kept only for
    backward compatibility: the 802.11n matrices are fixed by the standard.
    Returns (coded_bits, original_len, pad_len, k, m).
    """
    message_bits = np.asarray(message_bits, dtype=np.uint8).ravel()
    original_len = len(message_bits)
    pad_len = (k - (original_len % k)) % k
    if pad_len:
        message_bits = np.concatenate([message_bits, np.zeros(pad_len, dtype=np.uint8)])
    if message_bits.size == 0:
        return np.array([], dtype=np.uint8), original_len, pad_len, k, m
    coded = ldpc_encode_blocks(message_bits.reshape(-1, k), k, m)
    return coded.ravel().astype(np.uint8), original_len, pad_len, k, m


def ldpc_min_sum_decode(llr_blocks, k, m, max_iter=LDPC_MAX_ITER, scale=LDPC_MIN_SUM_SCALE):
    """
    Vectorized normalized min-sum (flooding schedule) decoder.
    llr_blocks: (B x n) channel LLRs, LLR = ln P(b=0)/P(b=1).
    Returns (hard_codewords B x n, iterations_used B, converged B).
    """
    code = get_ldpc_code(k, m)
    L = np.clip(np.asarray(llr_blocks, dtype=np.float64), -LDPC_LLR_CLIP, LDPC_LLR_CLIP)
    B, n = L.shape
    ci, vi, starts = code["check_idx"], code["var_idx"], code["starts"]
    var_edge = code["var_edge"]
    Hs = code["H_sparse"]
    seg_len = np.diff(np.r_[starts, ci.size])

    c2v = np.zeros((B, ci.size))
    total = L.copy()
    iterations = np.zeros(B, dtype=np.int64)
    active = np.ones(B, dtype=bool)
    hard = (total < 0).astype(np.uint8)

    for it in range(1, max_iter + 1):
        idx = np.nonzero(active)[0]
        if idx.size == 0:
            break
        v2c = total[idx][:, vi] - c2v[idx]
        mag = np.abs(v2c)
        neg = (v2c < 0)
        min1 = np.minimum.reduceat(mag, starts, axis=1)
        min1_e = np.repeat(min1, seg_len, axis=1)
        is_min = mag == min1_e
        n_min = np.add.reduceat(is_min.astype(np.int64), starts, axis=1)
        masked = np.where(is_min, np.inf, mag)
        min2 = np.minimum.reduceat(masked, starts, axis=1)
        min2 = np.where(n_min >= 2, min1, min2)
        min2_e = np.repeat(min2, seg_len, axis=1)
        sign_par = np.add.reduceat(neg.astype(np.int64), starts, axis=1) % 2
        sign_e = np.repeat(sign_par, seg_len, axis=1) ^ neg.astype(np.int64)
        new_mag = np.where(is_min, min2_e, min1_e) * scale
        new_c2v = np.where(sign_e == 1, -new_mag, new_mag)
        c2v[idx] = new_c2v
        total[idx] = L[idx] + (var_edge @ new_c2v.T).T
        hard[idx] = (total[idx] < 0).astype(np.uint8)
        synd = (Hs @ hard[idx].T.astype(np.int64)) % 2
        done = ~np.any(synd, axis=0)
        iterations[idx] = it
        active[idx[done]] = False

    return hard, iterations, ~active


def ldpc_decode_llrs(llrs, original_len, k=324, m=324, max_iter=LDPC_MAX_ITER):
    """
    Decode a stream of channel LLRs (multiple of n = 648) and return
    (decoded_info_bits[:original_len], stats) where stats holds the number of
    codewords, the number that did not converge and the mean iterations.
    """
    code = get_ldpc_code(k, m)
    n = code["n"]
    llrs = np.asarray(llrs, dtype=np.float64).ravel()
    usable = (llrs.size // n) * n
    if usable == 0:
        return np.array([], dtype=np.uint8), {"codewords": 0, "failed_codewords": 0, "mean_iterations": 0.0}
    blocks = llrs[:usable].reshape(-1, n)
    hard, iters, converged = ldpc_min_sum_decode(blocks, k, m, max_iter=max_iter)
    info = hard[:, :k].ravel()[:original_len]
    stats = {
        "codewords": int(blocks.shape[0]),
        "failed_codewords": int(np.sum(~converged)),
        "mean_iterations": float(np.mean(iters)),
    }
    return info.astype(np.uint8), stats


def ldpc_bitflip_decode_bits(received_bits, seed=None, original_len=None, k=324, m=324, max_iter=LDPC_MAX_ITER):
    """
    Backward-compatible hard-input wrapper: hard bits are converted to
    LLRs of fixed magnitude and decoded with the same min-sum decoder.
    Returns (decoded_bits, total_iterations).
    """
    bits = np.asarray(received_bits, dtype=np.uint8).ravel()
    if original_len is None:
        original_len = (bits.size // LDPC_N) * k
    llrs = np.where(bits == 0, 1.0, -1.0)
    decoded, stats = ldpc_decode_llrs(llrs, original_len, k, m, max_iter)
    return decoded, int(round(stats["mean_iterations"] * stats["codewords"]))


# ------------------------------------------------------------
# LINK ABSTRACTION FOR THE CONTROLLER (MIESM)
# ------------------------------------------------------------
# The decoder's post-decoding BER and codeword error rate (CWER) are
# tabulated against the mean bitwise mutual information (MI) of its input
# LLRs, measured by Monte-Carlo simulation of THIS decoder with BPSK on AWGN.
# For any modulation / channel / SNR the controller measures the MI of the
# corresponding LLRs and reads BER and CWER from the table (mutual-
# information effective SNR mapping, MIESM).  Regenerate the table with
# calibrate_ldpc_abstraction(); the stored values below were produced by it
# with codewords_per_point=400 and seed=2026.
def llr_mutual_information(llrs, bits):
    """Mean bitwise MI (bits) of LLRs, LLR = ln P(0)/P(1)."""
    llrs = np.asarray(llrs, dtype=np.float64)
    s = 1.0 - 2.0 * np.asarray(bits, dtype=np.float64)
    return float(1.0 - np.mean(np.logaddexp(0.0, -s * llrs)) / np.log(2.0))


def calibrate_ldpc_abstraction(codewords_per_point=3000, seed=2026):
    """
    Two-stage Monte-Carlo calibration of the decoder (BPSK, AWGN):
    a coarse pass (200 codewords, 0.25 dB steps) locates the waterfall, then
    a fine pass (codewords_per_point, 0.125 dB steps) measures BER and CWER
    from 0.5 dB before the waterfall until three consecutive error-free points.
    Returns {(k, m): [(MI, bit_errors, info_bits, codeword_errors, codewords), ...]}.
    A codeword error is a codeword with at least one information-bit error.
    """
    rng = np.random.default_rng(seed)

    def run_point(k, m, esn0_db, n_cw):
        esn0 = 10 ** (esn0_db / 10.0)
        info = rng.integers(0, 2, (n_cw, k)).astype(np.uint8)
        cw = ldpc_encode_blocks(info, k, m)
        sigma2 = 1.0 / (2.0 * esn0)
        y = (1.0 - 2.0 * cw) + np.sqrt(sigma2) * rng.standard_normal(cw.shape)
        llr = 2.0 * y / sigma2
        mi = llr_mutual_information(llr, cw)
        hard, _, _ = ldpc_min_sum_decode(llr, k, m)
        err = hard[:, :k] != info
        return (round(mi, 6), int(err.sum()), n_cw * k, int(np.any(err, axis=1).sum()), n_cw)

    table = {}
    for key in _LDPC_PROTOTYPES:
        k, m = key
        start = 6.0
        for esn0_db in np.arange(-6.0, 8.01, 0.25):
            r = run_point(k, m, esn0_db, 200)
            if r[3] / r[4] < 0.5:
                start = esn0_db - 0.5
                break
        rows, zeros = [], 0
        esn0_db = start
        while zeros < 3 and esn0_db < 10.0:
            r = run_point(k, m, esn0_db, codewords_per_point)
            rows.append(r)
            zeros = zeros + 1 if r[1] == 0 else 0
            esn0_db += 0.125
        table[key] = rows
    return table

_LDPC_CALIBRATION = {  # (k, m): [(MI, bit_errors, info_bits, codeword_errors, codewords), ...]
    (324, 324): [
        (0.525607, 98694, 972000, 2533, 3000),
        (0.534035, 87200, 972000, 2349, 3000),
        (0.544172, 71438, 972000, 2088, 3000),
        (0.552892, 56799, 972000, 1807, 3000),
        (0.56342, 42427, 972000, 1456, 3000),
        (0.573647, 30271, 972000, 1133, 3000),
        (0.582734, 19313, 972000, 849, 3000),
        (0.592655, 14032, 972000, 614, 3000),
        (0.603316, 7862, 972000, 375, 3000),
        (0.612638, 4945, 972000, 259, 3000),
        (0.62226, 2438, 972000, 146, 3000),
        (0.63294, 945, 972000, 79, 3000),
        (0.64356, 409, 972000, 35, 3000),
        (0.653356, 175, 972000, 21, 3000),
        (0.662883, 150, 972000, 14, 3000),
        (0.672306, 12, 972000, 3, 3000),
        (0.681801, 49, 972000, 5, 3000),
        (0.691828, 4, 972000, 1, 3000),
        (0.702016, 5, 972000, 2, 3000),
        (0.712031, 0, 972000, 0, 3000),
        (0.722499, 0, 972000, 0, 3000),
        (0.730903, 0, 972000, 0, 3000),
    ],
    (432, 216): [
        (0.702887, 68270, 1296000, 2160, 3000),
        (0.712225, 54561, 1296000, 1800, 3000),
        (0.721671, 41455, 1296000, 1439, 3000),
        (0.731004, 30792, 1296000, 1110, 3000),
        (0.740243, 19881, 1296000, 757, 3000),
        (0.749113, 13301, 1296000, 536, 3000),
        (0.758663, 7514, 1296000, 306, 3000),
        (0.768214, 3827, 1296000, 173, 3000),
        (0.77704, 2033, 1296000, 86, 3000),
        (0.786069, 1135, 1296000, 51, 3000),
        (0.794563, 304, 1296000, 16, 3000),
        (0.803401, 143, 1296000, 6, 3000),
        (0.811754, 43, 1296000, 2, 3000),
        (0.820827, 40, 1296000, 3, 3000),
        (0.828447, 23, 1296000, 1, 3000),
        (0.836458, 0, 1296000, 0, 3000),
        (0.844685, 0, 1296000, 0, 3000),
        (0.852996, 0, 1296000, 0, 3000),
    ],
    (486, 162): [
        (0.759473, 81672, 1458000, 2687, 3000),
        (0.767522, 71324, 1458000, 2461, 3000),
        (0.777365, 59093, 1458000, 2165, 3000),
        (0.785846, 49019, 1458000, 1919, 3000),
        (0.795315, 36990, 1458000, 1534, 3000),
        (0.803478, 27006, 1458000, 1165, 3000),
        (0.811538, 18830, 1458000, 861, 3000),
        (0.82085, 11580, 1458000, 550, 3000),
        (0.827936, 6411, 1458000, 323, 3000),
        (0.837305, 3600, 1458000, 177, 3000),
        (0.845417, 1727, 1458000, 90, 3000),
        (0.852822, 871, 1458000, 52, 3000),
        (0.859385, 437, 1458000, 24, 3000),
        (0.867768, 65, 1458000, 5, 3000),
        (0.87435, 61, 1458000, 3, 3000),
        (0.881556, 10, 1458000, 1, 3000),
        (0.887799, 0, 1458000, 0, 3000),
        (0.895409, 0, 1458000, 0, 3000),
        (0.900204, 0, 1458000, 0, 3000),
    ],
    (540, 108): [
        (0.844367, 53536, 1620000, 2482, 3000),
        (0.853084, 43911, 1620000, 2197, 3000),
        (0.859772, 36156, 1620000, 1918, 3000),
        (0.86722, 27873, 1620000, 1537, 3000),
        (0.874045, 20618, 1620000, 1198, 3000),
        (0.880767, 14740, 1620000, 906, 3000),
        (0.887543, 9535, 1620000, 617, 3000),
        (0.893926, 5613, 1620000, 375, 3000),
        (0.90036, 3355, 1620000, 238, 3000),
        (0.906979, 1614, 1620000, 120, 3000),
        (0.912578, 810, 1620000, 60, 3000),
        (0.917951, 305, 1620000, 24, 3000),
        (0.923174, 132, 1620000, 12, 3000),
        (0.928484, 81, 1620000, 7, 3000),
        (0.933273, 46, 1620000, 3, 3000),
        (0.937322, 20, 1620000, 2, 3000),
        (0.943154, 5, 1620000, 1, 3000),
        (0.946978, 0, 1620000, 0, 3000),
        (0.950615, 0, 1620000, 0, 3000),
        (0.954814, 0, 1620000, 0, 3000),
    ],
}


def _abstraction_curve(k, m, column):
    rows = _LDPC_CALIBRATION[(k, m)]
    mi = np.array([r[0] for r in rows])
    if column == "ber":
        err = np.array([r[1] for r in rows], dtype=np.float64)
        tot = np.array([r[2] for r in rows], dtype=np.float64)
    else:
        err = np.array([r[3] for r in rows], dtype=np.float64)
        tot = np.array([r[4] for r in rows], dtype=np.float64)
    # zero-error points are replaced by their 95% upper bound (3/N): conservative
    val = np.where(err > 0, err / tot, 3.0 / tot)
    val = np.minimum.accumulate(val)        # enforce monotone decrease with MI
    logv = np.log10(np.clip(val, 1e-15, 0.5))
    wf = (err > 0) & (err / tot < 0.05)
    if np.sum(wf) >= 2:
        slope = np.polyfit(mi[wf], logv[wf], 1)[0]
    else:
        slope = -200.0
    return mi, logv, min(slope, -20.0)


def ldpc_predicted_performance(k, m, mi):
    """
    Predicted (post-decoding BER, codeword error rate) of the 802.11n
    min-sum decoder for input LLRs with mean bitwise mutual information mi.
    Inside the calibrated range: interpolation of the measured curve
    (zero-error points replaced by their 95% upper bound).  Beyond the range:
    log-linear extrapolation with the fitted waterfall slope.
    """
    out = []
    for column in ("ber", "cwer"):
        x, logv, slope = _abstraction_curve(k, m, column)
        if mi <= x[0]:
            # below the calibrated range: log-linear towards the no-information
            # limit (BER 0.5, CWER 1 at MI = 0), so lower MI is always worse
            limit = np.log10(0.5) if column == "ber" else 0.0
            frac = max(mi, 0.0) / x[0]
            lv = max(limit + frac * (logv[0] - limit), logv[0])
        elif mi >= x[-1]:
            lv = logv[-1] + slope * (mi - x[-1])
        else:
            lv = np.interp(mi, x, logv)
        out.append(float(max(10 ** lv, 1e-15)))
    return out[0], out[1]


# ============================================================
# DIGITAL MODULATION: BPSK / QPSK / 16QAM
# Pipeline block: Modulation -> AWGN -> Demodulation
# ============================================================
def awgn_channel(symbols, snr_db, rng=None):
    """
    Add AWGN using the same SNR convention as the original communication model.

    The original implementation treats noise_power = signal_power/SNR and uses
    N0/2 per real dimension.  This behavior is preserved so the new BER
    experiments evaluate the same channel model as the main pipeline.
    An optional NumPy Generator makes the BER sweeps reproducible.
    """
    symbols = np.asarray(symbols)
    if symbols.size == 0:
        return symbols.copy(), 0.0, 0.0, 10 ** (snr_db / 10)

    if rng is None:
        rng = np.random.default_rng()

    snr_linear = 10 ** (float(snr_db) / 10.0)
    signal_power = float(np.mean(np.abs(symbols) ** 2))
    noise_power = signal_power / snr_linear

    if np.iscomplexobj(symbols):
        noise = np.sqrt(noise_power / 2.0) * (
            rng.standard_normal(len(symbols))
            + 1j * rng.standard_normal(len(symbols))
        )
    else:
        # Preserve the original model: N0/2 variance for the real dimension.
        noise = np.sqrt(noise_power / 2.0) * rng.standard_normal(len(symbols))

    received = symbols + noise
    return received, signal_power, noise_power, snr_linear


def bpsk_modulate(bits):
    return 2 * bits.astype(np.float64) - 1


def bpsk_demodulate(received):
    """Hard-decision BPSK demodulator; supports real or complex samples."""
    received = np.asarray(received)
    return (np.real(received) >= 0).astype(np.uint8)


def qpsk_modulate(bits):
    pad_len = (2 - (len(bits) % 2)) % 2
    if pad_len:
        bits = np.concatenate([bits, np.zeros(pad_len, dtype=np.uint8)])

    pairs = bits.reshape(-1, 2).astype(np.float64)
    # Gray mapping: (0,0)->1+1j, (0,1)->-1+1j, (1,1)->-1-1j, (1,0)->1-1j
    # first bit -> sign of Q, second bit -> sign of I
    symbols = ((1.0 - 2.0 * pairs[:, 1]) + 1j * (1.0 - 2.0 * pairs[:, 0])) / np.sqrt(2)
    return symbols.astype(np.complex128), pad_len


def qpsk_demodulate(received, pad_len):
    bits = []
    for z in received:
        if z.real >= 0 and z.imag >= 0:
            bits.extend([0, 0])
        elif z.real < 0 and z.imag >= 0:
            bits.extend([0, 1])
        elif z.real < 0 and z.imag < 0:
            bits.extend([1, 1])
        else:
            bits.extend([1, 0])
    bits = np.array(bits, dtype=np.uint8)
    if pad_len:
        bits = bits[:-pad_len]
    return bits


def qam16_modulate(bits):
    pad_len = (4 - (len(bits) % 4)) % 4
    if pad_len:
        bits = np.concatenate([bits, np.zeros(pad_len, dtype=np.uint8)])

    groups = bits.reshape(-1, 4)

    # Gray-coded 2-bit to level mapping
    level = {
        (0, 0): -3,
        (0, 1): -1,
        (1, 1): 1,
        (1, 0): 3,
    }

    lut = np.array([level[(0, 0)], level[(0, 1)], level[(1, 0)], level[(1, 1)]], dtype=np.float64)
    g = groups.astype(np.int64)
    i_level = lut[2 * g[:, 0] + g[:, 1]]
    q_level = lut[2 * g[:, 2] + g[:, 3]]
    symbols = (i_level + 1j * q_level) / np.sqrt(10)
    return symbols.astype(np.complex128), pad_len


def qam16_demodulate(received, pad_len):
    received = received * np.sqrt(10)
    bits = []

    def nearest_level_to_bits(x):
        levels = np.array([-3, -1, 1, 3])
        idx = int(np.argmin(np.abs(levels - x)))
        mapping = [ [0, 0], [0, 1], [1, 1], [1, 0] ]
        return mapping[idx]

    for z in received:
        bits.extend(nearest_level_to_bits(z.real))
        bits.extend(nearest_level_to_bits(z.imag))

    bits = np.array(bits, dtype=np.uint8)
    if pad_len:
        bits = bits[:-pad_len]
    return bits



def bits_per_symbol(modulation):
    modulation = modulation.upper()
    if modulation == "BPSK":
        return 1
    if modulation == "QPSK":
        return 2
    if modulation == "16QAM":
        return 4
    raise ValueError("Unsupported modulation. Use BPSK, QPSK, or 16QAM.")


def get_modulation_padding_bits(bit_count, modulation):
    bps = bits_per_symbol(modulation)
    return (bps - (bit_count % bps)) % bps


def estimate_encoded_length(message_bit_count, k, m):
    """Estimate LDPC encoded length before actual channel encoding."""
    if message_bit_count <= 0:
        return 0
    blocks = int(np.ceil(message_bit_count / k))
    return blocks * (k + m)


# ------------------------------------------------------------
# CHANNEL-AWARE DIGITAL JSCC CONTROLLER
# ------------------------------------------------------------
# Candidates: 3 modulations x 4 IEEE 802.11n codes (n = 648; R = 1/2, 2/3,
# 3/4, 5/6).  For the CURRENT channel model (AWGN / Rayleigh / Rician with
# perfect-CSI equalization) and SNR, the controller
#   1) predicts the uncoded (raw) BER from closed-form Gray-mapped BER
#      expressions averaged over the fading distribution;
#   2) measures the mean bitwise mutual information (MI) of the soft-
#      demodulator LLRs by a seeded Monte-Carlo run;
#   3) maps MI to the post-decoding BER and codeword error rate (CWER) of the
#      802.11n min-sum decoder with the calibrated MIESM table;
#   4) selects, among candidates whose predicted post-decoding BER meets the
#      target BER, the one with the highest expected ARQ goodput
#      G = (bits/symbol x R) x (1 - CWER)^(codewords per link frame).
JSCC_RATE_OPTIONS = ((324, 324), (432, 216), (486, 162), (540, 108))   # R = 1/2, 2/3, 3/4, 5/6
JSCC_MODULATION_OPTIONS = ("BPSK", "QPSK", "16QAM")
_FADING_SAMPLES = 50_000
_FADING_SEED = 20261110
_MI_ESTIMATION_SYMBOLS = 20_000
_MI_ESTIMATION_SEED = 20261111
JSCC_MIN_USEFUL_GOODPUT = 0.01   # info bits/symbol


def _qfunc(x):
    return 0.5 * erfc(np.asarray(x, dtype=np.float64) / np.sqrt(2.0))


def awgn_bit_error_probability(modulation, es_n0_linear):
    """Gray-coded hard-decision BER versus Es/N0 (the SNR used by this program)."""
    g = np.maximum(np.asarray(es_n0_linear, dtype=np.float64), 0.0)
    modulation = modulation.upper()
    if modulation == "BPSK":
        return _qfunc(np.sqrt(2.0 * g))
    if modulation == "QPSK":
        return _qfunc(np.sqrt(g))
    if modulation == "16QAM":
        a = np.sqrt(g / 5.0)
        return 0.25 * (3.0 * _qfunc(a) + 2.0 * _qfunc(3.0 * a) - _qfunc(5.0 * a))
    raise ValueError("Unsupported modulation. Use BPSK, QPSK, or 16QAM.")


@functools.lru_cache(maxsize=64)
def _fading_power_samples(channel_type, rician_k_db):
    """Deterministic samples of |h|^2 for averaging the BER over the fading."""
    channel = str(channel_type).upper()
    if channel == "AWGN":
        return np.ones(1)
    rng = np.random.default_rng(_FADING_SEED)
    g = (rng.standard_normal(_FADING_SAMPLES) + 1j * rng.standard_normal(_FADING_SAMPLES)) / np.sqrt(2.0)
    if channel == "RAYLEIGH":
        h = g
    elif channel == "RICIAN":
        k = 10 ** (float(rician_k_db) / 10.0)
        h = np.sqrt(k / (k + 1.0)) + np.sqrt(1.0 / (k + 1.0)) * g
    else:
        raise ValueError("Unsupported channel. Use AWGN, Rayleigh, or Rician.")
    return np.abs(h) ** 2


@functools.lru_cache(maxsize=1024)
def _predicted_mi_cached(modulation, snr_db, channel_type, rician_k_db):
    bps = bits_per_symbol(modulation)
    rng = np.random.default_rng(_MI_ESTIMATION_SEED)
    bits = rng.integers(0, 2, _MI_ESTIMATION_SYMBOLS * bps).astype(np.uint8)
    _, llrs, _, _, _, _ = transmit_through_channel_soft(
        bits, modulation, snr_db, channel_type=channel_type, rician_k_db=rician_k_db, rng=rng
    )
    return llr_mutual_information(llrs, bits)


def predicted_llr_mutual_information(modulation, snr_db, channel_type="AWGN", rician_k_db=6.0):
    """Mean bitwise MI of the soft-demodulator LLRs (seeded Monte-Carlo, cached)."""
    return _predicted_mi_cached(
        modulation.upper(), round(float(snr_db), 4), str(channel_type).upper(), round(float(rician_k_db), 4)
    )


def predicted_raw_ber(modulation, snr_db, channel_type="AWGN", rician_k_db=6.0):
    gamma = 10 ** (float(snr_db) / 10.0)
    gains = _fading_power_samples(str(channel_type).upper(), float(rician_k_db))
    return float(np.mean(awgn_bit_error_probability(modulation, gamma * gains)))


def predicted_post_ldpc(modulation, snr_db, channel_type, rician_k_db, k, m):
    """Predicted (post-decoding BER, CWER, input MI) for one candidate."""
    mi = predicted_llr_mutual_information(modulation, snr_db, channel_type, rician_k_db)
    ber, cwer = ldpc_predicted_performance(k, m, mi)
    return ber, cwer, mi


def select_digital_jscc_parameters(
    source_ratio,
    source_bits,
    encrypted_bits_count,
    snr_db,
    target_ber,
    channel_type="AWGN",
    rician_k_db=6.0,
    link_frame_bits=None,
):
    """
    Channel-aware digital JSCC controller.

    Jointly selects the channel-code rate (k, m) and the modulation order for
    the actual channel model, SNR and target BER.  For every candidate the
    predicted codeword error rate gives the probability that a link frame of
    L bits (ceil(L/k) codewords) is received error-free,
    Ps = (1 - CWER)^ceil(L/k), and the expected ARQ goodput
    G = (bits/symbol x R) x Ps  [information bits per channel symbol].
    Among candidates whose predicted post-decoding BER meets the target, the
    one with the highest G is chosen; if none meets it, the highest-G
    candidate overall is used.  The source stage enters through L and the
    number of frames, which is why this is a joint source-channel decision.
    """
    target_ber = max(float(target_ber), 1e-12)
    channel_type = str(channel_type).strip().upper()

    if target_ber <= 1e-6:
        reliability_class = "ultra_strict"
    elif target_ber <= 1e-5:
        reliability_class = "strict"
    elif target_ber <= 1e-4:
        reliability_class = "moderate"
    elif target_ber <= 1e-3:
        reliability_class = "relaxed"
    else:
        reliability_class = "loose"

    frame_bits = int(link_frame_bits) if link_frame_bits else int(encrypted_bits_count)

    candidates = []
    cwer_of = {}
    for modulation in JSCC_MODULATION_OPTIONS:
        p_raw = predicted_raw_ber(modulation, snr_db, channel_type, rician_k_db)
        for k, m in JSCC_RATE_OPTIONS:
            p_post, cwer, mi = predicted_post_ldpc(modulation, snr_db, channel_type, rician_k_db, k, m)
            efficiency = bits_per_symbol(modulation) * k / (k + m)
            candidates.append((modulation, k, m, p_raw, p_post, efficiency))
            cwer_of[(modulation, k, m)] = (cwer, mi)

    def _goodput(c):
        cwer = cwer_of[(c[0], c[1], c[2])][0]
        n_cw = int(np.ceil(max(frame_bits, 1) / c[1]))
        success = (1.0 - cwer) ** n_cw
        return c[5] * success, success

    feasible = [c for c in candidates if c[4] <= target_ber]
    if feasible:
        best = max(feasible, key=lambda c: (_goodput(c)[0], c[5]))
        decision = "Maximum expected ARQ goodput among candidates whose predicted post-LDPC BER meets the target."
    else:
        best = max(candidates, key=lambda c: (_goodput(c)[0], -c[4]))
        decision = "No candidate meets the target BER at this SNR; the maximum expected goodput candidate is used."
        if _goodput(best)[0] < JSCC_MIN_USEFUL_GOODPUT:
            # every candidate is predicted to fail almost surely: use the most
            # robust one (lowest predicted post-decoding BER)
            best = min(candidates, key=lambda c: (c[4], -c[5]))
            decision = ("No candidate meets the target BER and all predicted goodputs are negligible; "
                        "the most robust candidate (lowest predicted post-decoding BER) is used.")

    modulation, k, m, p_raw, p_post, efficiency = best
    coding_rate = k / (k + m)
    goodput, packet_success = _goodput(best)

    estimated_ldpc_packet_bits = estimate_encoded_length(encrypted_bits_count, k, m)

    excellent_source = source_ratio < 0.70
    moderate_source = 0.70 <= source_ratio < 0.90
    small_source_packet = encrypted_bits_count < 50_000
    medium_source_packet = 50_000 <= encrypted_bits_count < 500_000
    small_packet = estimated_ldpc_packet_bits < 50_000
    medium_packet = 50_000 <= estimated_ldpc_packet_bits < 500_000

    coding_reason = (
        f"R={coding_rate:.4f} selected jointly with {modulation}: {decision}"
    )
    modulation_reason = (
        f"{modulation} on {channel_type} at {float(snr_db):.2f} dB: predicted raw BER "
        f"{p_raw:.3e}, predicted post-LDPC BER {p_post:.3e}, spectral efficiency "
        f"{efficiency:.3f} info bits/symbol."
    )

    return k, m, modulation, {
        "Reliability Class": reliability_class,
        "Channel Model Used By Controller": channel_type,
        "Predicted Raw BER": p_raw,
        "Predicted Post-LDPC BER": p_post,
        "Predicted Codeword Error Rate": cwer_of[(modulation, k, m)][0],
        "Predicted LLR Mutual Information": cwer_of[(modulation, k, m)][1],
        "LDPC Code": f"IEEE 802.11n QC-LDPC (n={k+m}, k={k}, R={LDPC_RATE_LABELS[(k, m)]}, Z={LDPC_Z})",
        "Candidate Table": [
            (c[0], LDPC_RATE_LABELS[(c[1], c[2])], c[3], c[4], cwer_of[(c[0], c[1], c[2])][0],
             c[5], _goodput(c)[0], c[4] <= target_ber)
            for c in candidates
        ],
        "Link Frame Bits": frame_bits,
        "Predicted Packet Success Probability": float(packet_success),
        "Predicted Goodput (info bits/symbol)": float(goodput),
        "Spectral Efficiency (info bits/symbol)": efficiency,
        "Feasible Candidates": len(feasible),
        "Source Class": "excellent" if excellent_source else "moderate" if moderate_source else "poor",
        "Source Packet Class": "small" if small_source_packet else "medium" if medium_source_packet else "large",
        "LDPC Packet Class": "small" if small_packet else "medium" if medium_packet else "large",
        "Estimated LDPC Packet Bits": estimated_ldpc_packet_bits,
        "Selected Coding Rate": coding_rate,
        "Coding Reason": coding_reason,
        "Modulation Reason": modulation_reason,
        "Digital JSCC Rule": (
            "Channel model + SNR + target BER + link frame size select (modulation, 802.11n LDPC rate) "
            "by MIESM-predicted post-decoding BER and expected ARQ goodput."
        ),
    }


def apply_flat_channel(
    symbols,
    snr_db,
    channel_type="AWGN",
    rician_k_db=6.0,
    rng=None,
):
    """
    Apply one of three flat channels and return PERFECT-CSI equalized symbols.

    Supported channel models
    ------------------------
    AWGN:
        y = x + n

    Rayleigh flat fading:
        y = h*x + n,  h ~ CN(0,1)

    Rician flat fading:
        y = h*x + n,
        h = sqrt(K/(K+1)) + sqrt(1/(K+1))*g,
        g ~ CN(0,1), K = 10^(K_dB/10)

    Notes
    -----
    * E[|h|^2] is approximately 1 for Rayleigh/Rician, so the three models
      use the same average transmit-power SNR definition.
    * Rayleigh/Rician use independent per-symbol flat fading (fast flat
      fading). This intentionally avoids adding multipath delay/Doppler as
      extra confounding variables.
    * Perfect channel-state information (CSI) is assumed at the receiver and
      one-tap equalization y/h is applied before demodulation. This isolates
      the effect of the fading amplitude/phase plus noise.
    """
    if rng is None:
        rng = np.random.default_rng()

    x = np.asarray(symbols, dtype=np.complex128)
    n_symbols = x.size
    snr_linear = 10 ** (float(snr_db) / 10.0)

    if n_symbols == 0:
        metrics = {
            "Channel": str(channel_type).upper(),
            "Signal Power": 0.0,
            "Received Signal Power": 0.0,
            "Noise Power": 0.0,
            "SNR Linear": snr_linear,
            "Average Channel Power Gain": 1.0,
            "Minimum Channel Magnitude": 1.0,
            "EVM Percent": 0.0,
            "Rician K dB": float(rician_k_db),
            "CSI Equalization": "Perfect one-tap",
        }
        return x.copy(), metrics

    channel = str(channel_type).strip().upper()
    signal_power = float(np.mean(np.abs(x) ** 2))
    noise_power = signal_power / max(snr_linear, 1e-15)

    if channel == "AWGN":
        h = np.ones(n_symbols, dtype=np.complex128)

    elif channel == "RAYLEIGH":
        # Unit-average-power circularly symmetric complex Gaussian fading.
        h = (
            rng.standard_normal(n_symbols)
            + 1j * rng.standard_normal(n_symbols)
        ) / np.sqrt(2.0)

    elif channel == "RICIAN":
        k_linear = 10 ** (float(rician_k_db) / 10.0)
        diffuse = (
            rng.standard_normal(n_symbols)
            + 1j * rng.standard_normal(n_symbols)
        ) / np.sqrt(2.0)
        h = (
            np.sqrt(k_linear / (k_linear + 1.0))
            + np.sqrt(1.0 / (k_linear + 1.0)) * diffuse
        )

    else:
        raise ValueError("Unsupported channel. Use AWGN, Rayleigh, or Rician.")

    faded = h * x
    noise = np.sqrt(noise_power / 2.0) * (
        rng.standard_normal(n_symbols)
        + 1j * rng.standard_normal(n_symbols)
    )
    received = faded + noise

    # Perfect-CSI one-tap equalization. A tiny floor avoids numerical overflow
    # during extremely deep fades without hiding the deep-fade noise penalty.
    eps = 1e-12
    h_safe = h.copy()
    deep = np.abs(h_safe) < eps
    if np.any(deep):
        phase = np.exp(1j * np.angle(h_safe[deep] + eps))
        h_safe[deep] = eps * phase
    equalized = received / h_safe

    received_signal_power = float(np.mean(np.abs(faded) ** 2))
    avg_channel_power_gain = float(np.mean(np.abs(h) ** 2))
    min_channel_magnitude = float(np.min(np.abs(h)))

    # EVM after equalization.  Under Rayleigh fading the equalized error
    # |n/h|^2 has an INFINITE mean (E[1/|h|^2] diverges), so an RMS/mean EVM
    # does not converge and grows with the number of symbols.  The median
    # squared error is used instead, which is stable for all three channels.
    evm = np.sqrt(
        np.median(np.abs(equalized - x) ** 2)
        / max(np.mean(np.abs(x) ** 2), 1e-15)
    ) * 100.0

    metrics = {
        "Channel": channel,
        "Signal Power": signal_power,
        "Received Signal Power": received_signal_power,
        "Noise Power": float(noise_power),
        "SNR Linear": float(snr_linear),
        "Average Channel Power Gain": avg_channel_power_gain,
        "Minimum Channel Magnitude": min_channel_magnitude,
        "EVM Percent": float(evm),
        "Rician K dB": float(rician_k_db),
        "CSI Equalization": "Perfect one-tap",
        "_channel_power": np.abs(h) ** 2,   # per-symbol |h|^2 (perfect CSI, used for LLRs)
    }
    return equalized, metrics


# Per-real-dimension constellations used for exact (log-sum-exp) LLRs.
# levels[i] carries the bit labels labels[i]; amplitudes include the
# normalization used by the modulators above.
_PAM_DIMENSIONS = {
    # BPSK: real dimension only; bit 0 -> -1, bit 1 -> +1
    "BPSK": [("real", np.array([-1.0, 1.0]), np.array([[0], [1]]))],
    # QPSK: bit 0 on Q (0 -> +a), bit 1 on I (0 -> +a)
    "QPSK": [
        ("imag", np.array([1.0, -1.0]) / np.sqrt(2), np.array([[0], [1]])),
        ("real", np.array([1.0, -1.0]) / np.sqrt(2), np.array([[0], [1]])),
    ],
    # 16QAM: bits 0,1 on I and bits 2,3 on Q; Gray 00->-3, 01->-1, 11->+1, 10->+3
    "16QAM": [
        ("real", np.array([-3.0, -1.0, 1.0, 3.0]) / np.sqrt(10), np.array([[0, 0], [0, 1], [1, 1], [1, 0]])),
        ("imag", np.array([-3.0, -1.0, 1.0, 3.0]) / np.sqrt(10), np.array([[0, 0], [0, 1], [1, 1], [1, 0]])),
    ],
}


def soft_demodulate(equalized, modulation, noise_power, channel_power):
    """
    Exact bitwise LLRs, LLR = ln P(b=0|y)/P(b=1|y), after perfect-CSI one-tap
    equalization.  The equalized noise variance per real dimension of symbol t
    is N0 / (2 |h_t|^2).  Bits are returned in transmission order.
    """
    modulation = modulation.upper()
    y = np.asarray(equalized, dtype=np.complex128)
    s2 = noise_power / (2.0 * np.maximum(np.asarray(channel_power, dtype=np.float64), 1e-24))
    per_dim = []
    for part, levels, labels in _PAM_DIMENSIONS[modulation]:
        comp = y.real if part == "real" else y.imag
        metric = -(comp[:, None] - levels[None, :]) ** 2 / (2.0 * s2[:, None])
        for j in range(labels.shape[1]):
            l0 = np.logaddexp.reduce(np.where(labels[:, j] == 0, metric, -np.inf), axis=1)
            l1 = np.logaddexp.reduce(np.where(labels[:, j] == 1, metric, -np.inf), axis=1)
            per_dim.append(l0 - l1)
    return np.stack(per_dim, axis=1).ravel()


def transmit_through_channel_soft(
    bits,
    modulation,
    snr_db,
    channel_type="AWGN",
    rician_k_db=6.0,
    rng=None,
):
    """
    Modulate -> AWGN/Rayleigh/Rician -> perfect-CSI equalization -> soft demodulation.

    Returns (hard_bits, llrs, raw_ber, bit_errors, total_bits, channel_metrics).
    Hard decisions are the signs of the LLRs (bitwise MAP decisions).
    """
    bits = np.asarray(bits, dtype=np.uint8).ravel()
    modulation = modulation.upper()
    if rng is None:
        rng = np.random.default_rng()

    if modulation == "BPSK":
        symbols = bpsk_modulate(bits).astype(np.complex128)
    elif modulation == "QPSK":
        symbols, _ = qpsk_modulate(bits)
    elif modulation == "16QAM":
        symbols, _ = qam16_modulate(bits)
    else:
        raise ValueError("Unsupported modulation. Use BPSK, QPSK, or 16QAM.")

    equalized_symbols, channel_metrics = apply_flat_channel(
        symbols,
        snr_db=snr_db,
        channel_type=channel_type,
        rician_k_db=rician_k_db,
        rng=rng,
    )
    if symbols.size:
        llrs = soft_demodulate(
            equalized_symbols, modulation, channel_metrics["Noise Power"], channel_metrics["_channel_power"]
        )[:len(bits)]
    else:
        llrs = np.zeros(0)
    rx_bits = (llrs < 0).astype(np.uint8)
    bit_errors = int(np.sum(bits != rx_bits))
    total_bits = int(len(bits))
    ber = bit_errors / total_bits if total_bits else 0.0
    return rx_bits, llrs, float(ber), bit_errors, total_bits, channel_metrics


def transmit_through_channel(
    bits,
    modulation,
    snr_db,
    channel_type="AWGN",
    rician_k_db=6.0,
    rng=None,
):
    """Hard-decision interface: returns (hard_bits, raw_ber, bit_errors, total_bits, metrics)."""
    rx_bits, _, ber, bit_errors, total_bits, metrics = transmit_through_channel_soft(
        bits, modulation, snr_db, channel_type=channel_type, rician_k_db=rician_k_db, rng=rng
    )
    return rx_bits, ber, bit_errors, total_bits, metrics


def transmit_through_awgn(bits, modulation, snr_db, rng=None):
    """Backward-compatible wrapper used by the original AWGN BER experiments."""
    rx_bits, ber, bit_errors, total_bits, metrics = transmit_through_channel(
        bits,
        modulation,
        snr_db,
        channel_type="AWGN",
        rician_k_db=6.0,
        rng=rng,
    )
    return (
        rx_bits,
        ber,
        bit_errors,
        total_bits,
        metrics["Signal Power"],
        metrics["Noise Power"],
        metrics["SNR Linear"],
    )

# ============================================================
# BYTE/BIT CONVERSION
# ============================================================
def bytes_to_bits(data: bytes):
    return np.unpackbits(np.frombuffer(data, dtype=np.uint8)).astype(np.uint8)


def bits_to_bytes(bits):
    pad_len = (8 - (len(bits) % 8)) % 8
    if pad_len:
        bits = np.concatenate([bits, np.zeros(pad_len, dtype=np.uint8)])
    return np.packbits(bits).tobytes()


def ber_upper_bound_95(errors, total_bits):
    """One-sided 95% Clopper-Pearson upper bound on the true BER."""
    errors = int(errors)
    total_bits = int(total_bits)
    if total_bits <= 0:
        return 1.0
    if errors >= total_bits:
        return 1.0
    return float(_beta_dist.ppf(0.95, errors + 1, total_bits - errors))


def ber_target_status(errors, total_bits, target_ber):
    """
    Statistically honest target-BER check.  Observing 0 errors in N bits only
    shows BER < ~3/N (95%), so the target is reported as demonstrated only
    when the 95% upper bound is below it.
    """
    upper = ber_upper_bound_95(errors, total_bits)
    point = errors / total_bits if total_bits else 0.0
    if upper <= target_ber:
        return f"Satisfied (95% upper bound {upper:.2e} <= target)"
    if point > target_ber:
        return f"Not satisfied (measured {point:.2e} > target)"
    return (
        f"Not demonstrated ({errors} errors in {total_bits} bits; "
        f"95% upper bound {upper:.2e} > target; more bits needed)"
    )


def calculate_ber_bits(tx_bits, rx_bits):
    n = min(len(tx_bits), len(rx_bits))
    if n == 0:
        return 0, 0, 0
    errors = int(np.sum(tx_bits[:n] != rx_bits[:n]))
    return errors / n, errors, n


# ============================================================
# BER-vs-SNR COMMUNICATION EXPERIMENTS
# ============================================================
# These experiments are automatic.  The GUI SNR slider is still used for the
# normal adaptive transmission, but the two experiments below sweep SNR from
# 0 to 30 dB and FORCE BPSK, QPSK, and 16QAM separately at each SNR point.
# Therefore the user does not need to change SNR manually.
BER_EXPERIMENT_SNR_DB = np.arange(0.0, 30.0 + 1e-12, 2.0)
BER_EXPERIMENT_MAX_BITS = 50_000
BER_EXPERIMENT_TRIALS = 3
BER_EXPERIMENT_MODULATIONS = ("BPSK", "QPSK", "16QAM")

# A fixed LDPC rate is deliberately used in Experiment 2 so that BPSK, QPSK,
# and 16QAM are compared under the same channel code.  Otherwise changing both
# modulation and coding rate would confound the comparison.
BER_EXPERIMENT_LDPC_K = 432          # IEEE 802.11n (648, 432), R = 2/3
BER_EXPERIMENT_LDPC_M = 216
BER_EXPERIMENT_LDPC_MAX_ITER = LDPC_MAX_ITER


def _experiment_rng_seed(key: str, experiment_name: str, modulation: str, snr_db: float, trial: int) -> int:
    """Create a reproducible 64-bit RNG seed for one BER simulation point."""
    material = f"{key}|{experiment_name}|{modulation}|{snr_db:.6f}|{trial}".encode()
    digest = hashlib.sha256(material).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def _prepare_ber_experiment_bits(bits, max_bits=BER_EXPERIMENT_MAX_BITS):
    """
    Use actual encrypted payload bits from the first uploaded image, capped to
    keep the automatic experiment fast enough for an interactive Gradio run.
    """
    bits = np.asarray(bits, dtype=np.uint8).ravel()
    if bits.size == 0:
        raise ValueError("BER experiment requires at least one transmitted bit.")
    return bits[:min(int(max_bits), bits.size)].copy()


def raw_ber_vs_snr_experiment(test_bits, key, snr_values=BER_EXPERIMENT_SNR_DB, trials=BER_EXPERIMENT_TRIALS):
    """
    Experiment 1: uncoded/raw BER vs SNR.

    The same bit sequence is forced through BPSK, QPSK, and 16QAM separately.
    No LDPC encoding/decoding is used in this experiment.  BER is measured
    immediately after AWGN demodulation.
    """
    test_bits = np.asarray(test_bits, dtype=np.uint8)
    snr_values = np.asarray(snr_values, dtype=np.float64)
    trials = max(1, int(trials))

    results = {m: [] for m in BER_EXPERIMENT_MODULATIONS}

    for modulation in BER_EXPERIMENT_MODULATIONS:
        for snr_db in snr_values:
            ber_trials = []
            for trial in range(trials):
                seed = _experiment_rng_seed(
                    key, "RAW_BER", modulation, float(snr_db), trial
                )
                rng = np.random.default_rng(seed)
                _, ber, _, _, _, _, _ = transmit_through_awgn(
                    test_bits,
                    modulation,
                    float(snr_db),
                    rng=rng,
                )
                ber_trials.append(float(ber))
            results[modulation].append(float(np.mean(ber_trials)))

    return snr_values, results


def post_ldpc_ber_vs_snr_experiment(
    test_bits,
    key,
    ldpc_seed,
    snr_values=BER_EXPERIMENT_SNR_DB,
    trials=BER_EXPERIMENT_TRIALS,
    k=BER_EXPERIMENT_LDPC_K,
    m=BER_EXPERIMENT_LDPC_M,
):
    """
    Experiment 2: post-LDPC BER vs SNR.

    A fixed IEEE 802.11n QC-LDPC code (n=648, k=432, R=2/3) with soft-decision
    normalized min-sum decoding is used for all three modulation schemes.
    This isolates the modulation effect.  BER is measured after LDPC decoding
    against the original uncoded test bits.
    """
    test_bits = np.asarray(test_bits, dtype=np.uint8)
    snr_values = np.asarray(snr_values, dtype=np.float64)
    trials = max(1, int(trials))

    encoded_bits, original_len, _, _, _ = ldpc_encode_bits(
        test_bits,
        seed=ldpc_seed,
        k=k,
        m=m,
    )

    results = {mod: [] for mod in BER_EXPERIMENT_MODULATIONS}

    for modulation in BER_EXPERIMENT_MODULATIONS:
        for snr_db in snr_values:
            ber_trials = []
            for trial in range(trials):
                seed = _experiment_rng_seed(
                    key, "POST_LDPC_BER", modulation, float(snr_db), trial
                )
                rng = np.random.default_rng(seed)

                _, rx_llrs, _, _, _, _ = transmit_through_channel_soft(
                    encoded_bits,
                    modulation,
                    float(snr_db),
                    channel_type="AWGN",
                    rng=rng,
                )

                decoded_bits, _ = ldpc_decode_llrs(
                    rx_llrs,
                    original_len,
                    k=k,
                    m=m,
                    max_iter=BER_EXPERIMENT_LDPC_MAX_ITER,
                )

                post_ber, _, _ = calculate_ber_bits(test_bits, decoded_bits)
                ber_trials.append(float(post_ber))

            results[modulation].append(float(np.mean(ber_trials)))

    return snr_values, results


def _annotate_ber_axes(ax, title, bit_count, trials, plot_floor):
    """
    Common axis formatting for all BER figures: explicit SNR definition and
    unit, logarithmic BER axis, and a labelled line marking the points at
    which NO bit errors were observed (so that the plotting floor is never
    read as a measured BER value).
    """
    n_bits = max(1, int(bit_count) * int(trials))
    upper = ber_upper_bound_95(0, n_bits)
    ax.axhline(plot_floor, color="gray", linestyle="--", linewidth=0.9, zorder=0)
    ax.text(
        0.99, plot_floor * 1.35,
        f"no errors observed in {n_bits:,} bits (BER < {upper:.1e}, 95% bound)",
        transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=8, color="dimgray",
    )
    ax.set_xlabel(r"SNR, $E_s/N_0$ (dB)")
    ax.set_ylabel("Bit error rate (BER), logarithmic scale")
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()


def format_paired_ber_improvement(snr_values, uncoded, coded, coded_bits, labels):
    """
    Paired uncoded/coded BER at every SNR with the relative improvement
        eta = (BER_uncoded - BER_coded) / BER_uncoded x 100 %.
    When no coded errors are observed, BER_coded is replaced by its one-sided
    95% upper bound and eta is reported as a lower bound (">=").
    """
    upper = ber_upper_bound_95(0, int(coded_bits))
    lines = [
        f"Formula: eta = (BER_uncoded - BER_coded) / BER_uncoded x 100 %   "
        f"(coded bits per point: {int(coded_bits):,}; zero coded errors -> BER < {upper:.2e})",
        f"{'SNR(dB)':>7} | {'Case':<12} | {'BER uncoded':>14} | {'BER coded':>24} | {'Improvement eta':>18}",
        "-" * 88,
    ]
    for idx, snr in enumerate(snr_values):
        for lab in labels:
            u = float(uncoded[lab][idx])
            c = float(coded[lab][idx])
            if c == 0.0:
                coded_txt = f"0 (< {upper:.2e})"
            else:
                coded_txt = f"{c:.6e}"
            if u == 0.0:
                eta_txt = "n/a (no uncoded errors)"
            elif c == 0.0:
                eta_txt = f">= {100.0 * (u - upper) / u:.2f} %"
            else:
                eta_txt = f"{100.0 * (u - c) / u:.2f} %"
            lines.append(f"{float(snr):7.1f} | {lab:<12} | {u:14.6e} | {coded_txt:>24} | {eta_txt:>18}")
    return "\n".join(lines)


def make_ber_figure(snr_values, results, title, bit_count, trials):
    """Create a semilog BER-vs-SNR figure for Gradio and publication/export."""
    fig, ax = plt.subplots(figsize=(8.0, 5.2))

    # If no errors are observed, BER is exactly zero.  Zero cannot be displayed
    # on a logarithmic axis, so only the plotted point is placed at the standard
    # half-error visualization floor.  The reported numerical BER remains 0.
    plot_floor = 0.5 / max(1, int(bit_count) * int(trials))

    for modulation in BER_EXPERIMENT_MODULATIONS:
        measured = np.asarray(results[modulation], dtype=np.float64)
        plotted = np.maximum(measured, plot_floor)
        ax.semilogy(
            snr_values,
            plotted,
            marker="o",
            linewidth=1.8,
            markersize=4,
            label=modulation,
        )

    _annotate_ber_axes(ax, title, bit_count, trials, plot_floor)
    fig.tight_layout()
    return fig


def format_ber_experiment_table(snr_values, results):
    """Return a compact text table for inclusion in the full metrics report."""
    rows = ["SNR(dB)       BPSK          QPSK          16QAM"]
    rows.append("--------------------------------------------------")
    for i, snr_db in enumerate(snr_values):
        rows.append(
            f"{snr_db:6.1f}   "
            f"{results['BPSK'][i]:.8e}   "
            f"{results['QPSK'][i]:.8e}   "
            f"{results['16QAM'][i]:.8e}"
        )
    return "\n".join(rows)


# ============================================================
# EXPERIMENT 4: AWGN / RAYLEIGH / RICIAN CHANNEL CONDITIONS
# ============================================================
CHANNEL_EXPERIMENT_CHANNELS = ("AWGN", "RAYLEIGH", "RICIAN")
CHANNEL_EXPERIMENT_MODULATION = "QPSK"
CHANNEL_EXPERIMENT_TRIALS = 5
CHANNEL_EXPERIMENT_HEADERS = [
    "Channel",
    "SNR (dB)",
    "Modulation",
    "Rician K (dB)",
    "Raw BER",
    "Post-LDPC BER",
    "Raw Reliability (%)",
    "Post-LDPC Reliability (%)",
    "Mean Raw Errors",
    "Mean Post Errors",
    "Mean LDPC Iterations",
    "Median EVM (%)",
    "Mean |h|^2",
    "Packet Success (%)",
    "Target BER Status",
]


def _channel_experiment_seed(key, channel, snr_db, trial, stage="CHANNEL_COMPARE"):
    material = (
        f"{key}|{stage}|{channel}|{float(snr_db):.6f}|{int(trial)}"
    ).encode()
    digest = hashlib.sha256(material).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)



def channel_condition_ber_experiment(
    test_bits,
    key,
    ldpc_seed,
    target_ber,
    rician_k_db=6.0,
    snr_values=BER_EXPERIMENT_SNR_DB,
    trials=CHANNEL_EXPERIMENT_TRIALS,
    modulation=CHANNEL_EXPERIMENT_MODULATION,
    k=BER_EXPERIMENT_LDPC_K,
    m=BER_EXPERIMENT_LDPC_M,
):
    """
    Fair AWGN/Rayleigh/Rician comparison using identical source bits,
    modulation, LDPC code, and SNR points.

    For every channel and SNR point, this experiment measures and averages:
      * raw BER before LDPC decoding,
      * post-LDPC BER,
      * raw/post-LDPC reliability,
      * raw/post-LDPC bit errors,
      * LDPC decoder bit flips,
      * RMS EVM after equalization,
      * mean channel power gain |h|^2,
      * packet success rate,
      * target-BER status.

    Packet success means a trial contains zero post-LDPC bit errors.
    Target-BER status is evaluated from the mean post-LDPC BER.
    """
    test_bits = np.asarray(test_bits, dtype=np.uint8).ravel()
    snr_values = np.asarray(snr_values, dtype=np.float64)
    trials = max(1, int(trials))
    target_ber = max(float(target_ber), 0.0)

    encoded_bits, original_len, _, _, _ = ldpc_encode_bits(
        test_bits,
        seed=ldpc_seed,
        k=k,
        m=m,
    )

    raw_results = {ch: [] for ch in CHANNEL_EXPERIMENT_CHANNELS}
    post_results = {ch: [] for ch in CHANNEL_EXPERIMENT_CHANNELS}
    detailed_rows = []

    for channel in CHANNEL_EXPERIMENT_CHANNELS:
        for snr_db in snr_values:
            raw_bers = []
            post_bers = []
            raw_errors_list = []
            post_errors_list = []
            flips_list = []
            evm_list = []
            gain_list = []
            packet_success_count = 0

            for trial in range(trials):
                seed = _channel_experiment_seed(
                    key, channel, snr_db, trial, stage="CHANNEL_BER_SWEEP"
                )
                rng = np.random.default_rng(seed)

                _, rx_llrs, raw_ber, raw_errors, _, metrics = transmit_through_channel_soft(
                    encoded_bits,
                    modulation=modulation,
                    snr_db=float(snr_db),
                    channel_type=channel,
                    rician_k_db=rician_k_db,
                    rng=rng,
                )

                decoded, dec_stats = ldpc_decode_llrs(
                    rx_llrs,
                    original_len,
                    k=k,
                    m=m,
                    max_iter=BER_EXPERIMENT_LDPC_MAX_ITER,
                )
                flips = dec_stats["mean_iterations"]

                post_ber, post_errors, _ = calculate_ber_bits(test_bits, decoded)

                raw_bers.append(float(raw_ber))
                post_bers.append(float(post_ber))
                raw_errors_list.append(int(raw_errors))
                post_errors_list.append(int(post_errors))
                flips_list.append(float(flips))
                evm_list.append(float(metrics["EVM Percent"]))
                gain_list.append(float(metrics["Average Channel Power Gain"]))

                if post_errors == 0:
                    packet_success_count += 1

            mean_raw_ber = float(np.mean(raw_bers))
            mean_post_ber = float(np.mean(post_bers))
            mean_raw_errors = float(np.mean(raw_errors_list))
            mean_post_errors = float(np.mean(post_errors_list))
            mean_flips = float(np.mean(flips_list))
            mean_evm = float(np.mean(evm_list))
            mean_gain = float(np.mean(gain_list))

            raw_reliability = (1.0 - mean_raw_ber) * 100.0
            post_reliability = (1.0 - mean_post_ber) * 100.0
            packet_success = 100.0 * packet_success_count / trials
            target_status = ber_target_status(
                int(np.sum(post_errors_list)),
                int(len(test_bits)) * trials,
                target_ber,
            )

            raw_results[channel].append(mean_raw_ber)
            post_results[channel].append(mean_post_ber)

            detailed_rows.append([
                channel,
                round(float(snr_db), 3),
                modulation,
                round(float(rician_k_db), 3) if channel == "RICIAN" else "-",
                mean_raw_ber,
                mean_post_ber,
                round(raw_reliability, 6),
                round(post_reliability, 6),
                round(mean_raw_errors, 3),
                round(mean_post_errors, 3),
                round(mean_flips, 3),
                round(mean_evm, 6),
                round(mean_gain, 6),
                round(packet_success, 3),
                target_status,
            ])

    return snr_values, raw_results, post_results, detailed_rows


def make_channel_ber_figure(snr_values, results, title, bit_count, trials):
    """Semilog BER-vs-SNR plot for AWGN, Rayleigh, and Rician."""
    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    plot_floor = 0.5 / max(1, int(bit_count) * int(trials))

    for channel in CHANNEL_EXPERIMENT_CHANNELS:
        measured = np.asarray(results[channel], dtype=np.float64)
        plotted = np.maximum(measured, plot_floor)
        ax.semilogy(
            snr_values,
            plotted,
            marker="o",
            linewidth=1.8,
            markersize=4,
            label=channel,
        )

    _annotate_ber_axes(ax, title, bit_count, trials, plot_floor)
    fig.tight_layout()
    return fig


CHANNEL_TABLE_ORDER = ("AWGN", "RICIAN", "RAYLEIGH")
CHANNEL_TABLE_NAMES = {"AWGN": "AWGN", "RICIAN": "Rician", "RAYLEIGH": "Rayleigh"}
CHANNEL_BER_BEFORE_HEADERS = ["SNR (dB)"] + [f"{CHANNEL_TABLE_NAMES[c]} BER (before LDPC)" for c in CHANNEL_TABLE_ORDER]
CHANNEL_BER_AFTER_HEADERS = ["SNR (dB)"] + [f"{CHANNEL_TABLE_NAMES[c]} BER (after LDPC)" for c in CHANNEL_TABLE_ORDER]


def build_channel_ber_tables(snr_values, raw_results, post_results, info_bits_per_point):
    """
    Two separate tables (columns AWGN, Rician, Rayleigh):
      before LDPC : raw BER measured on the coded bits after demodulation
      after LDPC  : BER of the decoded information bits
    BER values are written in full scientific notation.  A post-LDPC BER of
    zero is written as "0 (< bound)", the one-sided 95% upper bound for the
    number of tested information bits.
    """
    upper = ber_upper_bound_95(0, int(info_bits_per_point))
    before, after = [], []
    for idx, snr in enumerate(snr_values):
        b_row, a_row = [f"{float(snr):.1f}"], [f"{float(snr):.1f}"]
        for ch in CHANNEL_TABLE_ORDER:
            rb = float(raw_results[ch][idx])
            pa = float(post_results[ch][idx])
            b_row.append(f"{rb:.4e}" if rb > 0 else "0 (no errors observed)")
            a_row.append(f"{pa:.4e}" if pa > 0 else f"0 (< {upper:.2e})")
        before.append(b_row)
        after.append(a_row)
    return before, after


def format_text_table(headers, rows):
    widths = [max(len(str(h)), *(len(str(r[i])) for r in rows)) for i, h in enumerate(headers)]
    line = " | ".join(str(h).rjust(w) for h, w in zip(headers, widths))
    out = [line, "-" * len(line)]
    for r in rows:
        out.append(" | ".join(str(v).rjust(w) for v, w in zip(r, widths)))
    return "\n".join(out)


def format_channel_ber_table(snr_values, raw_results, post_results):
    rows = [
        "SNR(dB) | AWGN raw | Rayleigh raw | Rician raw | "
        "AWGN post-LDPC | Rayleigh post-LDPC | Rician post-LDPC"
    ]
    rows.append("-" * 126)
    for i, snr_db in enumerate(snr_values):
        rows.append(
            f"{float(snr_db):6.1f} | "
            f"{raw_results['AWGN'][i]:.8e} | "
            f"{raw_results['RAYLEIGH'][i]:.8e} | "
            f"{raw_results['RICIAN'][i]:.8e} | "
            f"{post_results['AWGN'][i]:.8e} | "
            f"{post_results['RAYLEIGH'][i]:.8e} | "
            f"{post_results['RICIAN'][i]:.8e}"
        )
    return "\n".join(rows)



def format_channel_full_metrics_table(rows):
    """
    Text version of Experiment 4 full metrics table.
    The Gradio Dataframe shows the same values in a scrollable table.
    """
    header = (
        "Channel | SNR | Raw BER | Post BER | Raw Rel(%) | Post Rel(%) | "
        "Raw Err | Post Err | LDPC Iter | Median EVM(%) | Mean |h|^2 | "
        "Packet Success(%) | Target BER"
    )
    lines = [header, "-" * 184]

    for row in rows:
        (
            channel,
            snr_db,
            modulation,
            rician_k,
            raw_ber,
            post_ber,
            raw_rel,
            post_rel,
            raw_err,
            post_err,
            flips,
            evm,
            gain,
            packet_success,
            target_status,
        ) = row

        lines.append(
            f"{channel:8s} | "
            f"{float(snr_db):4.1f} | "
            f"{float(raw_ber):.8e} | "
            f"{float(post_ber):.8e} | "
            f"{float(raw_rel):10.6f} | "
            f"{float(post_rel):11.6f} | "
            f"{float(raw_err):8.3f} | "
            f"{float(post_err):8.3f} | "
            f"{float(flips):10.3f} | "
            f"{float(evm):9.4f} | "
            f"{float(gain):10.6f} | "
            f"{float(packet_success):16.3f} | "
            f"{target_status}"
        )

    return "\n".join(lines)

# ============================================================
# IMAGE / SECURITY METRICS
# ============================================================
def _validate_same_shape(a, b, metric_name="Metric"):
    """Convert inputs to arrays and ensure that they have identical dimensions."""
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        raise ValueError(f"{metric_name} requires arrays with the same shape: {a.shape} != {b.shape}.")
    return a, b


def mse(a, b):
    """Mean Squared Error between two same-size images."""
    a, b = _validate_same_shape(a, b, "MSE")
    diff = a.astype(np.float64) - b.astype(np.float64)
    return float(np.mean(diff ** 2))


def psnr(a, b, data_range=255.0):
    """Peak Signal-to-Noise Ratio in dB for 8-bit grayscale images."""
    m = mse(a, b)
    if m == 0.0:
        return float("inf")
    return float(10.0 * np.log10((float(data_range) ** 2) / m))


def ssim_score(a, b, data_range=255.0):
    """Structural Similarity Index for same-size grayscale images."""
    a, b = _validate_same_shape(a, b, "SSIM")
    if a.ndim != 2:
        raise ValueError("SSIM in this program expects 2-D grayscale images.")

    # skimage's default SSIM window is 7x7. For unusually small images,
    # choose the largest valid odd window instead of failing.
    min_dim = min(a.shape)
    kwargs = {"data_range": float(data_range)}
    if min_dim < 7:
        win_size = min_dim if min_dim % 2 == 1 else min_dim - 1
        if win_size < 3:
            # SSIM is not well-defined for images smaller than 3x3.
            return 1.0 if np.array_equal(a, b) else float("nan")
        kwargs["win_size"] = win_size

    return float(ssim(a, b, **kwargs))


def image_quality_metrics(a, b):
    """Return SSIM, MSE, and PSNR for a pair of 8-bit grayscale images."""
    return {
        "SSIM": ssim_score(a, b, data_range=255.0),
        "MSE": mse(a, b),
        "PSNR": psnr(a, b, data_range=255.0),
    }


def npcr(a, b):
    """
    Number of Pixels Change Rate (%).
    For differential cryptanalysis, a and b should normally be two
    ciphertext images generated from plaintext images differing by one pixel.
    """
    a, b = _validate_same_shape(a, b, "NPCR")
    # NPCR = changed pixel positions / total pixel positions * 100.
    return float(np.count_nonzero(a != b) / a.size * 100.0) if a.size else 0.0


def uaci(a, b):
    """
    Unified Average Changing Intensity (%).
    For differential cryptanalysis, a and b should normally be two
    ciphertext images generated from plaintext images differing by one pixel.
    """
    a, b = _validate_same_shape(a, b, "UACI")
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    # UACI = mean absolute intensity difference / 255 * 100 for 8-bit images.
    return float(np.mean(np.abs(a - b)) / 255.0 * 100.0) if a.size else 0.0


def entropy(img):
    """Shannon entropy in bits/pixel for an 8-bit grayscale image."""
    arr = np.asarray(img, dtype=np.uint8).ravel()
    counts = np.bincount(arr, minlength=256).astype(np.float64)
    total = counts.sum()
    if total == 0:
        return 0.0
    p = counts[counts > 0] / total
    return float(-np.sum(p * np.log2(p)))


def adjacent_pixel_correlation(img, direction="horizontal"):
    """
    Pearson correlation of adjacent pixels.
    Ideal encrypted-image correlation is close to 0.

    direction:
        horizontal : (i,j) with (i,j+1)
        vertical   : (i,j) with (i+1,j)
        diagonal   : (i,j) with (i+1,j+1)
    """
    arr = np.asarray(img, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("Adjacent-pixel correlation expects a 2-D grayscale image.")

    direction = direction.lower()
    if direction == "horizontal":
        x, y = arr[:, :-1].ravel(), arr[:, 1:].ravel()
    elif direction == "vertical":
        x, y = arr[:-1, :].ravel(), arr[1:, :].ravel()
    elif direction == "diagonal":
        x, y = arr[:-1, :-1].ravel(), arr[1:, 1:].ravel()
    else:
        raise ValueError("direction must be 'horizontal', 'vertical', or 'diagonal'.")

    if x.size < 2 or np.std(x) == 0 or np.std(y) == 0:
        return 0.0

    return float(np.corrcoef(x, y)[0, 1])


def adjacent_pixel_correlations(img):
    """Return horizontal, vertical, and diagonal adjacent-pixel correlations."""
    return {
        "Horizontal": adjacent_pixel_correlation(img, "horizontal"),
        "Vertical": adjacent_pixel_correlation(img, "vertical"),
        "Diagonal": adjacent_pixel_correlation(img, "diagonal"),
    }


def histogram_uniformity_metrics(img):
    """
    Measure encrypted-image histogram uniformity.

    Returns:
      - Chi-Square: lower is better; 0 is perfectly uniform.
      - Normalized Chi-Square: chi-square divided by number of pixels.
      - Uniformity Score: bounded approximately in [0,1], where 1 is ideal.
        It is based on normalized L1 distance from the ideal uniform distribution.
    """
    arr = np.asarray(img, dtype=np.uint8).ravel()
    counts = np.bincount(arr, minlength=256).astype(np.float64)
    n = counts.sum()

    if n == 0:
        return {
            "Chi-Square": 0.0,
            "Normalized Chi-Square": 0.0,
            "Uniformity Score": 0.0,
        }

    expected = n / 256.0
    chi_square = float(np.sum((counts - expected) ** 2 / expected))
    normalized_chi_square = chi_square / n

    p = counts / n
    uniform = np.full(256, 1.0 / 256.0)
    max_l1 = 2.0 * (1.0 - 1.0 / 256.0)
    l1_distance = float(np.sum(np.abs(p - uniform)))
    uniformity_score = 1.0 - (l1_distance / max_l1)
    uniformity_score = float(np.clip(uniformity_score, 0.0, 1.0))

    return {
        "Chi-Square": chi_square,
        "Normalized Chi-Square": normalized_chi_square,
        "Uniformity Score": uniformity_score,
    }


def key_bytes_to_seed(key_bytes: bytes, suffix: bytes = b"") -> int:
    """Deterministically derive a 64-bit seed from arbitrary key bytes."""
    digest = hashlib.sha256(key_bytes + b"|" + suffix).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def one_bit_changed_key(key_bytes: bytes) -> bytes:
    """
    Produce a key that differs by exactly one bit.
    If the original key is empty, start from one zero byte and flip one bit.
    """
    if len(key_bytes) == 0:
        changed = bytearray(b"\x00")
    else:
        changed = bytearray(key_bytes)
    changed[0] ^= 0x01
    return bytes(changed)


def _security_test_nonce(image_index=0, label="IMAGE-METRICS"):
    """Deterministic nonce used only to make paired security tests reproducible."""
    material = f"SECURITY-TEST-NONCE|{label}|image={image_index}".encode()
    return hashlib.sha256(material).digest()[:MESSAGE_NONCE_BYTES]


def encrypt_raw_image_for_security_metrics(
    orig, key_bytes, image_index=0, test_nonce=None, label="IMAGE-METRICS", sbox=None
):
    """
    Dedicated length-preserving security-evaluation branch.

    The communication pipeline may compress the image before encryption, so its
    encrypted payload does not necessarily have the same dimensions as the
    original image. For image-cipher metrics, this helper encrypts RAW pixel
    bytes with the same S-box + bidirectional diffusion + ChaCha20 construction.

    A controlled 16-byte test nonce is included in the cryptographic context.
    Paired tests (for example P1/P2 differential analysis) deliberately reuse the
    SAME controlled test nonce so that only the variable under test changes.
    Production communication does NOT reuse this nonce; it uses a fresh random
    nonce through secure_encrypt_packet().
    """
    arr = np.asarray(orig, dtype=np.uint8)
    raw = arr.tobytes()

    # Same key-derived S-box as the transmission path.
    metric_sbox = sbox if sbox is not None else derive_image_sbox(key_bytes, image_index)
    if test_nonce is None:
        test_nonce = _security_test_nonce(image_index, label=label)
    base_context = f"security-metrics|image={image_index}|len={len(raw)}|label={label}".encode()
    context = _context_with_message_nonce(base_context, bytes(test_nonce))

    encrypted_raw = sbox_encrypt(raw, metric_sbox, key_bytes, context=context)
    return np.frombuffer(encrypted_raw, dtype=np.uint8).reshape(arr.shape)


def differential_plaintext_sensitivity(orig, key_bytes, image_index=0, sbox=None):
    """
    Standard plaintext differential test:
    change one pixel by one intensity level, encrypt both images with the same key,
    then calculate ciphertext NPCR and UACI.
    """
    arr1 = np.asarray(orig, dtype=np.uint8)
    arr2 = arr1.copy()

    # Deterministic test pixel: center pixel.
    r = arr2.shape[0] // 2
    c = arr2.shape[1] // 2
    arr2[r, c] = np.uint8((int(arr2[r, c]) + 1) % 256)

    test_nonce = _security_test_nonce(image_index, label="DIFFERENTIAL")
    c1 = encrypt_raw_image_for_security_metrics(
        arr1, key_bytes, image_index, test_nonce=test_nonce, label="DIFFERENTIAL", sbox=sbox
    )
    c2 = encrypt_raw_image_for_security_metrics(
        arr2, key_bytes, image_index, test_nonce=test_nonce, label="DIFFERENTIAL", sbox=sbox
    )

    return {
        "NPCR": npcr(c1, c2),
        "UACI": uaci(c1, c2),
        "Changed Pixel": (r, c),
        "Cipher 1": c1,
        "Cipher 2": c2,
    }


def key_sensitivity_metrics(orig, key_bytes, image_index=0, sbox=None):
    """
    Key-sensitivity test:
    encrypt the same image with K and K' where K' differs by exactly one bit.

    Strong key sensitivity should make the two ciphertexts substantially different.
    """
    key2 = one_bit_changed_key(key_bytes)

    test_nonce = _security_test_nonce(image_index, label="KEY-SENSITIVITY")
    # K uses the transmitted S-box; K' derives its OWN S-box, exactly as
    # the real system would, so the whole key-dependent cipher changes.
    c1 = encrypt_raw_image_for_security_metrics(
        orig, key_bytes, image_index, test_nonce=test_nonce, label="KEY-SENSITIVITY", sbox=sbox
    )
    c2 = encrypt_raw_image_for_security_metrics(
        orig, key2, image_index, test_nonce=test_nonce, label="KEY-SENSITIVITY"
    )

    return {
        "NPCR": npcr(c1, c2),
        "UACI": uaci(c1, c2),
        "Key Bit Difference": 1,
        "Cipher 1": c1,
        "Cipher 2": c2,
    }

# ============================================================
# EXPERIMENT 5: NIST SP 800-22 REV. 1A STATISTICAL RANDOMNESS
# ============================================================
# NIST SP 800-22 is a statistical randomness battery.  Passing its tests is
# useful evidence that obvious statistical patterns are absent, but it is NOT
# a proof of cryptographic security.  The third-party ``nistrng`` package is
# used to execute its SP800_22R1A_BATTERY implementation.
NIST_SEQUENCE_BITS = 1_000_000
NIST_ALPHA = 0.01
NIST_HEADERS = [
    "Test",
    "Score / p-value",
    "Status",
    "Sequence Bits",
    "Notes",
]


def _fresh_nonce_ciphertext_bytes(raw_bytes, key_bytes, sbox, base_context, nonce=None):
    """Length-preserving ciphertext with a fresh nonce embedded in the context."""
    if nonce is None:
        if REPRODUCIBLE_MODE:
            nonce = hashlib.sha256(b"NIST-NONCE|" + int(MASTER_SEED).to_bytes(8, "big")
                                   + base_context).digest()[:MESSAGE_NONCE_BYTES]
        else:
            nonce = secrets.token_bytes(MESSAGE_NONCE_BYTES)
    nonce = bytes(nonce)
    context = _context_with_message_nonce(base_context, nonce)
    ciphertext = sbox_encrypt(raw_bytes, sbox, key_bytes, context=context)
    return ciphertext, nonce


def build_nist_ciphertext_sequence(
    orig, key_bytes, image_index=0, target_bits=NIST_SEQUENCE_BITS, sbox=None
):
    """Build a long ciphertext sequence by re-encrypting the same source with fresh nonces."""
    arr = np.asarray(orig, dtype=np.uint8)
    raw = arr.tobytes()
    if len(raw) == 0:
        raise ValueError("NIST evaluation requires a non-empty image.")

    if sbox is None:
        sbox = derive_image_sbox(key_bytes, image_index)
    target_bits = max(1024, int(target_bits))
    pieces = []
    generated = 0
    round_index = 0
    seen_nonces = set()

    while generated < target_bits:
        base_context = (
            f"NIST-SP800-22|image={image_index}|round={round_index}|len={len(raw)}"
        ).encode()
        ciphertext, nonce = _fresh_nonce_ciphertext_bytes(
            raw, key_bytes, sbox, base_context
        )
        seen_nonces.add(nonce)
        bits = np.unpackbits(np.frombuffer(ciphertext, dtype=np.uint8)).astype(np.int8)
        pieces.append(bits)
        generated += int(bits.size)
        round_index += 1

    sequence = np.concatenate(pieces)[:target_bits].astype(np.int8)
    return sequence, round_index, len(seen_nonces)


def _format_nist_score(score):
    arr = np.asarray(score, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return "N/A"
    if arr.size == 1:
        return f"{float(arr[0]):.8g}"
    return f"min={float(np.min(arr)):.4g}; mean={float(np.mean(arr)):.4g}; max={float(np.max(arr)):.4g}"


def nist_sp800_22_evaluation(
    orig, key_bytes, image_index=0, target_bits=NIST_SEQUENCE_BITS, sbox=None
):
    """Run the nistrng SP800-22 Rev.1a battery on final ciphertext bits."""
    if not NISTRNG_AVAILABLE:
        rows = [[
            "NIST SP 800-22 Rev.1a battery",
            "N/A",
            "NOT RUN",
            0,
            "Install nistrng==1.2.3 first. Import error: " + NISTRNG_IMPORT_ERROR,
        ]]
        report = (
            "NIST SP 800-22 was not executed because the optional nistrng package "
            "is unavailable. Run the pip-install line at the top of this file."
        )
        return rows, report

    sequence, rounds, unique_nonces = build_nist_ciphertext_sequence(
        orig, key_bytes, image_index=image_index, target_bits=target_bits, sbox=sbox
    )

    eligible = check_eligibility_all_battery(sequence, SP800_22R1A_BATTERY)
    results = run_all_battery(sequence, eligible, False)
    rows = []
    passed = 0
    for result, elapsed_time in results:
        status = "PASS" if bool(result.passed) else "FAIL"
        if status == "PASS":
            passed += 1
        rows.append([
            str(result.name),
            _format_nist_score(result.score),
            status,
            int(sequence.size),
            f"alpha={NIST_ALPHA}; elapsed={float(elapsed_time):.4f}s",
        ])

    total_battery = len(SP800_22R1A_BATTERY)
    report = (
        f"Sequence length: {sequence.size} bits\n"
        f"Ciphertext generations: {rounds}\n"
        f"Unique fresh nonces used: {unique_nonces}/{rounds}\n"
        f"Eligible/executed tests: {len(rows)}/{total_battery}\n"
        f"Passed executed tests: {passed}/{len(rows)}\n"
        "Interpretation: SP800-22 checks statistical randomness only; passing does not prove cryptographic security."
    )
    return rows, report


# ============================================================
# EXPERIMENT 6: MANY-TRIAL CRYPTANALYTIC / ATTACK EVALUATION
# ============================================================
# Purpose:
#   Evaluate the proposed S-box + bidirectional diffusion + ChaCha20
#   construction repeatedly rather than relying on one illustrative pair.
#
# IMPORTANT INTERPRETATION RULES:
#   1) These are empirical resistance indicators, not formal security proofs.
#   2) Paired tests hold nonce/context fixed so that ONLY the attacked variable
#      changes (plaintext perturbation, key perturbation, or ciphertext bit).
#   3) Repeated-message tests hold plaintext/key/context fixed and vary ONLY the
#      fresh message nonce.
#   4) Transmitted packets are authenticated with an HMAC-SHA256 tag
#      (encrypt-then-MAC), so tampering is rejected.  Replay protection still
#      requires receiver-side state and is reported as a limitation.
#
# Runtime control:
#   The attack battery uses a center crop (up to ATTACK_SAMPLE_SIDE x
#   ATTACK_SAMPLE_SIDE) so that hundreds/thousands of trials remain practical.
#   The complete cipher construction is still executed on every sampled trial.
ATTACK_TRIALS = 10_000
ATTACK_SAMPLE_SIDE = 32
ATTACK_RANDOM_SEED = 20260913
ATTACK_CONFIDENCE = 0.95

ATTACK_HEADERS = [
    "Attack / Analysis",
    "Metric",
    "Trials",
    "Mean / Rate",
    "Std Dev",
    "95% CI",
    "Min / P2.5 / Median / P97.5 / Max",
    "Interpretation",
]


def _attack_mean_ci95(values):
    """Return n, mean, sample SD, and an approximate 95% normal CI."""
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = int(x.size)
    if n == 0:
        return 0, float("nan"), float("nan"), float("nan"), float("nan")
    mean = float(np.mean(x))
    if n == 1:
        return n, mean, float("nan"), float("nan"), float("nan")
    sd = float(np.std(x, ddof=1))
    z = 1.959963984540054
    margin = z * sd / np.sqrt(n)
    return n, mean, sd, mean - margin, mean + margin


def _attack_wilson_ci(successes, total):
    """95% Wilson interval for a binomial success/rejection rate."""
    total = int(total)
    successes = int(successes)
    if total <= 0:
        return float("nan"), float("nan")
    z = 1.959963984540054
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    margin = (
        z
        * np.sqrt(p * (1.0 - p) / total + (z * z) / (4.0 * total * total))
        / denom
    )
    return float(center - margin), float(center + margin)


def _attack_summary_continuous(attack, metric, values, unit, interpretation):
    n, mean, sd, lo, hi = _attack_mean_ci95(values)
    if n == 0:
        return [attack, metric, 0, "N/A", "N/A", "N/A", "N/A", interpretation]
    mean_text = f"{mean:.6f}{unit}"
    sd_text = "N/A" if not np.isfinite(sd) else f"{sd:.6f}{unit}"
    ci_text = "N/A" if not (np.isfinite(lo) and np.isfinite(hi)) else f"[{lo:.6f}, {hi:.6f}]{unit}"
    xv = np.asarray(values, dtype=np.float64)
    xv = xv[np.isfinite(xv)]
    q = np.percentile(xv, [0, 2.5, 50, 97.5, 100])
    range_text = " / ".join(f"{v:.4f}" for v in q) + unit
    return [attack, metric, n, mean_text, sd_text, ci_text, range_text, interpretation]


def _attack_summary_rate(attack, metric, successes, total, success_label, interpretation):
    total = int(total)
    successes = int(successes)
    rate = successes / total if total else float("nan")
    lo, hi = _attack_wilson_ci(successes, total)
    rate_text = "N/A" if not np.isfinite(rate) else f"{100.0 * rate:.4f}% ({successes}/{total})"
    ci_text = "N/A" if not (np.isfinite(lo) and np.isfinite(hi)) else f"[{100.0 * lo:.4f}, {100.0 * hi:.4f}]%"
    return [
        attack,
        metric,
        total,
        rate_text,
        "N/A",
        ci_text,
        "N/A",
        f"{success_label}. {interpretation}",
    ]


def save_attack_results_csv(rows, filename="experiment6_attack_summary.csv"):
    """Save Experiment 6 summary statistics to a downloadable CSV."""
    csv_path = os.path.abspath(filename)
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(ATTACK_HEADERS)
        for row in rows:
            writer.writerow([str(v) for v in row])
    return csv_path


def save_attack_trial_results_csv(trial_rows, filename="experiment6_attack_trial_results.csv"):
    """Save one row per independent attack trial for reviewer/statistical analysis."""
    csv_path = os.path.abspath(filename)
    if not trial_rows:
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            f.write("")
        return csv_path

    fieldnames = list(trial_rows[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(trial_rows)
    return csv_path


def _prepare_attack_sample(orig, max_side=ATTACK_SAMPLE_SIDE):
    """Use a deterministic center crop to keep a large trial count computationally practical."""
    arr = np.asarray(orig, dtype=np.uint8)
    if arr.ndim != 2:
        raise ValueError("Attack evaluation expects a 2-D grayscale image.")
    h, w = arr.shape
    crop_h = min(int(max_side), h)
    crop_w = min(int(max_side), w)
    r0 = max(0, (h - crop_h) // 2)
    c0 = max(0, (w - crop_w) // 2)
    return arr[r0:r0 + crop_h, c0:c0 + crop_w].copy()


def _rng_nonce(generator):
    """Reproducible 16-byte nonce for statistical experiments only."""
    return generator.integers(0, 256, size=MESSAGE_NONCE_BYTES, dtype=np.uint8).tobytes()


def _random_one_pixel_perturbation(image, generator):
    """Change exactly one pixel intensity by +1 or -1 without clipping."""
    changed = np.asarray(image, dtype=np.uint8).copy()
    flat = changed.ravel()
    index = int(generator.integers(0, flat.size))
    old = int(flat[index])
    if old == 0:
        delta = 1
    elif old == 255:
        delta = -1
    else:
        delta = 1 if generator.random() < 0.5 else -1
    flat[index] = np.uint8(old + delta)
    return changed, index, delta


def _random_one_bit_changed_key(key_bytes, generator):
    """Flip exactly one randomly selected bit in the supplied secret byte string."""
    if len(key_bytes) == 0:
        source = bytearray(b"\x00")
    else:
        source = bytearray(key_bytes)
    bit_index = int(generator.integers(0, len(source) * 8))
    byte_index = bit_index // 8
    bit_position = bit_index % 8
    source[byte_index] ^= (1 << bit_position)
    return bytes(source), bit_index


def _attack_context(image_index, byte_length, nonce, label):
    """Build one controlled context for paired attack experiments."""
    base_context = (
        f"attack-evaluation|image={image_index}|len={byte_length}|label={label}"
    ).encode()
    return _context_with_message_nonce(base_context, bytes(nonce))


def _cipher_as_image(plain_img, key_bytes, sbox, image_index, nonce, label):
    """Encrypt a same-size RAW image using precomputed S-boxes for attack sweeps."""
    arr = np.asarray(plain_img, dtype=np.uint8)
    context = _attack_context(image_index, arr.size, nonce, label)
    ciphertext = sbox_encrypt(arr.tobytes(), sbox, key_bytes, context=context)
    return np.frombuffer(ciphertext, dtype=np.uint8).reshape(arr.shape)


def _decrypt_cipher_image(cipher_img, key_bytes, sbox, image_index, nonce, label):
    """Decrypt a same-size attack-evaluation ciphertext image."""
    arr = np.asarray(cipher_img, dtype=np.uint8)
    context = _attack_context(image_index, arr.size, nonce, label)
    plaintext = sbox_decrypt(arr.tobytes(), sbox, key_bytes, context=context)
    return np.frombuffer(plaintext, dtype=np.uint8).reshape(arr.shape)


def _safe_corr_bytes(a, b):
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    if x.size < 2 or y.size != x.size or np.std(x) == 0 or np.std(y) == 0:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def _structured_plaintext_patterns(shape):
    """Four deterministic low-structure/high-structure chosen plaintexts."""
    h, w = shape
    checker = ((np.indices((h, w)).sum(axis=0) % 2) * 255).astype(np.uint8)
    ramp = np.tile(np.arange(w, dtype=np.uint16) % 256, (h, 1)).astype(np.uint8)
    return {
        "All-zero": np.zeros((h, w), dtype=np.uint8),
        "All-255": np.full((h, w), 255, dtype=np.uint8),
        "Checkerboard": checker,
        "Ramp": ramp,
    }


def cryptanalytic_attack_evaluation(
    orig,
    key_bytes,
    image_index=0,
    number_of_trials=ATTACK_TRIALS,
    sbox=None,
):
    """
    Run repeated empirical attack-oriented experiments.

    Per trial:
      A) random one-pixel differential chosen-plaintext test,
      B) random one-bit secret-key perturbation test,
      C) repeated-message / known-plaintext nonce-separation test,
      D) wrong-key decryption test,
      E) ciphertext bit-tampering diffusion test,
      F) ciphertext-only entropy/correlation statistics,
      G) structured chosen-plaintext statistics (patterns are cycled).

    The detailed CSV contains every trial. The summary table reports means,
    standard deviations, 95% CIs, and Wilson intervals for binary rates.
    """
    number_of_trials = max(10, int(number_of_trials))
    generator = np.random.default_rng(ATTACK_RANDOM_SEED)
    sample = _prepare_attack_sample(orig, ATTACK_SAMPLE_SIDE)

    # Reuse the already-generated S-box from the main system when available.
    attack_sbox = sbox if sbox is not None else derive_image_sbox(key_bytes, image_index)

    patterns = _structured_plaintext_patterns(sample.shape)
    pattern_names = list(patterns.keys())

    detailed_rows = []
    differential_npcr = []
    differential_uaci = []
    key_npcr = []
    key_uaci = []
    repeated_npcr = []
    repeated_uaci = []
    wrong_key_match_percent = []
    wrong_key_corr = []
    tamper_changed_plain_percent = []
    ciphertext_entropy = []
    ciphertext_plain_corr = []
    structured_entropy = {name: [] for name in pattern_names}
    structured_max_corr = {name: [] for name in pattern_names}

    unique_nonces = set()
    unique_cipher_hashes = set()
    wrong_key_exact_recoveries = 0
    tampered_exact_recoveries = 0
    tamper_detected_rejections = 0  # Counted on the authenticated packet path.

    for trial in range(number_of_trials):
        # --------------------------------------------------------
        # A) Differential chosen-plaintext: ONLY one pixel changes.
        # Same key, same S-boxes, same context, same nonce.
        # --------------------------------------------------------
        paired_nonce = _rng_nonce(generator)
        base_cipher = _cipher_as_image(
            sample, key_bytes, attack_sbox, image_index,
            paired_nonce, label="PAIRED-DIFFERENTIAL-KEY"
        )

        changed_plain, changed_pixel_index, pixel_delta = _random_one_pixel_perturbation(
            sample, generator
        )
        changed_cipher = _cipher_as_image(
            changed_plain, key_bytes, attack_sbox, image_index,
            paired_nonce, label="PAIRED-DIFFERENTIAL-KEY"
        )
        d_npcr = float(npcr(base_cipher, changed_cipher))
        d_uaci = float(uaci(base_cipher, changed_cipher))
        differential_npcr.append(d_npcr)
        differential_uaci.append(d_uaci)

        # --------------------------------------------------------
        # B) One-bit secret perturbation: ONLY one key bit changes.
        # The S-box is held fixed deliberately so this isolates
        # key dependence in the diffusion/ChaCha20 path.
        # --------------------------------------------------------
        wrong_key, changed_key_bit = _random_one_bit_changed_key(key_bytes, generator)
        wrong_key_cipher = _cipher_as_image(
            sample, wrong_key, attack_sbox, image_index,
            paired_nonce, label="PAIRED-DIFFERENTIAL-KEY"
        )
        k_npcr = float(npcr(base_cipher, wrong_key_cipher))
        k_uaci = float(uaci(base_cipher, wrong_key_cipher))
        key_npcr.append(k_npcr)
        key_uaci.append(k_uaci)

        # --------------------------------------------------------
        # C) Known/repeated plaintext: ONLY nonce changes.
        # Same plaintext, key, S-boxes, and context label.
        # --------------------------------------------------------
        nonce_a = _rng_nonce(generator)
        nonce_b = _rng_nonce(generator)
        repeat_a = _cipher_as_image(
            sample, key_bytes, attack_sbox, image_index,
            nonce_a, label="REPEATED-MESSAGE"
        )
        repeat_b = _cipher_as_image(
            sample, key_bytes, attack_sbox, image_index,
            nonce_b, label="REPEATED-MESSAGE"
        )
        unique_nonces.add(nonce_a)
        unique_nonces.add(nonce_b)
        unique_cipher_hashes.add(hashlib.sha256(repeat_a.tobytes()).digest())
        unique_cipher_hashes.add(hashlib.sha256(repeat_b.tobytes()).digest())
        r_npcr = float(npcr(repeat_a, repeat_b))
        r_uaci = float(uaci(repeat_a, repeat_b))
        repeated_npcr.append(r_npcr)
        repeated_uaci.append(r_uaci)

        # --------------------------------------------------------
        # D) Wrong-key decryption.
        # Current construction has no authentication tag; therefore a wrong
        # key normally produces garbage bytes rather than an explicit reject.
        # --------------------------------------------------------
        wrong_plain = _decrypt_cipher_image(
            base_cipher, wrong_key, attack_sbox, image_index,
            paired_nonce, label="PAIRED-DIFFERENTIAL-KEY"
        )
        exact_wrong = int(np.array_equal(wrong_plain, sample))
        wrong_key_exact_recoveries += exact_wrong
        match_pct = float(np.mean(wrong_plain == sample) * 100.0)
        wrong_corr = _safe_corr_bytes(sample, wrong_plain)
        wrong_key_match_percent.append(match_pct)
        wrong_key_corr.append(wrong_corr)

        # --------------------------------------------------------
        # E) Ciphertext tampering: flip exactly one random ciphertext bit.
        # E1) Authenticated packet path (what is actually transmitted):
        #     the HMAC tag must reject the modified packet.
        # E2) Unauthenticated inner cipher: measures how far the change
        #     would propagate if decryption were attempted anyway.
        # --------------------------------------------------------
        tampered_cipher = base_cipher.copy()
        tampered_flat = tampered_cipher.ravel()
        tampered_byte_index = int(generator.integers(0, tampered_flat.size))
        tampered_bit_position = int(generator.integers(0, 8))
        tampered_flat[tampered_byte_index] ^= np.uint8(1 << tampered_bit_position)

        packet_context = f"attack-packet|image={image_index}|len={sample.size}".encode()
        packet, _ = secure_encrypt_packet(
            sample.tobytes(), attack_sbox, key_bytes,
            base_context=packet_context, nonce=paired_nonce,
        )
        bad_packet = bytearray(packet)
        bad_packet[MESSAGE_NONCE_BYTES + tampered_byte_index] ^= (1 << tampered_bit_position)
        try:
            secure_decrypt_packet(bytes(bad_packet), attack_sbox, key_bytes, base_context=packet_context)
            tamper_rejected = 0
        except PacketAuthenticationError:
            tamper_rejected = 1
            tamper_detected_rejections += 1

        tampered_plain = _decrypt_cipher_image(
            tampered_cipher, key_bytes, attack_sbox, image_index,
            paired_nonce, label="PAIRED-DIFFERENTIAL-KEY"
        )
        exact_tamper = int((not tamper_rejected) and np.array_equal(tampered_plain, sample))
        tampered_exact_recoveries += exact_tamper
        changed_plain_pct = float(np.mean(tampered_plain != sample) * 100.0)
        tamper_changed_plain_percent.append(changed_plain_pct)

        # --------------------------------------------------------
        # F) Ciphertext-only statistical indicators on natural plaintext.
        # --------------------------------------------------------
        c_entropy = float(entropy(base_cipher))
        c_plain_corr = _safe_corr_bytes(sample, base_cipher)
        ciphertext_entropy.append(c_entropy)
        ciphertext_plain_corr.append(c_plain_corr)

        # --------------------------------------------------------
        # G) Structured chosen plaintext.
        # Cycle the four patterns so each receives ~N/4 trials.
        # --------------------------------------------------------
        pattern_name = pattern_names[trial % len(pattern_names)]
        structured_plain = patterns[pattern_name]
        structured_nonce = _rng_nonce(generator)
        structured_cipher = _cipher_as_image(
            structured_plain, key_bytes, attack_sbox, image_index,
            structured_nonce, label="STRUCTURED-CHOSEN-PLAINTEXT"
        )
        s_entropy = float(entropy(structured_cipher))
        s_corr = adjacent_pixel_correlations(structured_cipher)
        s_max_corr = max(abs(float(v)) for v in s_corr.values())
        structured_entropy[pattern_name].append(s_entropy)
        structured_max_corr[pattern_name].append(s_max_corr)

        detailed_rows.append({
            "Trial": trial + 1,
            "Sample_Height": int(sample.shape[0]),
            "Sample_Width": int(sample.shape[1]),
            "Changed_Pixel_Flat_Index": changed_pixel_index,
            "Pixel_Delta": pixel_delta,
            "Differential_NPCR_percent": d_npcr,
            "Differential_UACI_percent": d_uaci,
            "Changed_Key_Bit_Index": changed_key_bit,
            "Key_Sensitivity_NPCR_percent": k_npcr,
            "Key_Sensitivity_UACI_percent": k_uaci,
            "Repeated_Message_NPCR_percent": r_npcr,
            "Repeated_Message_UACI_percent": r_uaci,
            "Wrong_Key_Exact_Recovery": exact_wrong,
            "Wrong_Key_Plaintext_Match_percent": match_pct,
            "Wrong_Key_Plaintext_Correlation": wrong_corr,
            "Tampered_Ciphertext_Byte_Index": tampered_byte_index,
            "Tampered_Ciphertext_Bit_Position": tampered_bit_position,
            "Tampered_Exact_Recovery": exact_tamper,
            "Tamper_Explicitly_Rejected": tamper_rejected,
            "Tamper_Changed_Plaintext_percent": changed_plain_pct,
            "Ciphertext_Entropy_bits_per_pixel": c_entropy,
            "Plaintext_Ciphertext_Correlation": c_plain_corr,
            "Structured_Plaintext": pattern_name,
            "Structured_Cipher_Entropy_bits_per_pixel": s_entropy,
            "Structured_Cipher_MaxAbsAdjacentCorrelation": s_max_corr,
        })

        if (trial + 1) % 100 == 0 or trial == 0:
            print(
                f"Attack trial {trial + 1}/{number_of_trials}: "
                f"diff NPCR={d_npcr:.3f}%, key NPCR={k_npcr:.3f}%, "
                f"tamper changed plaintext={changed_plain_pct:.3f}%"
            )

    detailed_csv_path = save_attack_trial_results_csv(detailed_rows)

    # ============================================================
    # SUMMARY TABLE
    # ============================================================
    rows = []
    rows.append(_attack_summary_continuous(
        "Differential attack",
        "NPCR after random one-pixel ±1 change",
        differential_npcr,
        "%",
        "Paired test: plaintext is the only changed variable; same key/context/nonce is used within each trial.",
    ))
    rows.append(_attack_summary_continuous(
        "Differential attack",
        "UACI after random one-pixel ±1 change",
        differential_uaci,
        "%",
        "Report mean, SD and 95% CI across all independent perturbation trials.",
    ))

    rows.append(_attack_summary_continuous(
        "Key-sensitivity attack",
        "NPCR after random one-bit secret change",
        key_npcr,
        "%",
        "Paired test with identical plaintext/context/nonce. S-box is fixed to isolate diffusion/ChaCha20 key sensitivity.",
    ))
    rows.append(_attack_summary_continuous(
        "Key-sensitivity attack",
        "UACI after random one-bit secret change",
        key_uaci,
        "%",
        "A broad ciphertext change under one-bit secret perturbation is desirable.",
    ))

    rows.append(_attack_summary_continuous(
        "Known-plaintext / repeated-message",
        "NPCR between same plaintext encrypted with two fresh nonces",
        repeated_npcr,
        "%",
        "Only the nonce changes; plaintext, secret, S-boxes and context label remain fixed.",
    ))
    rows.append(_attack_summary_continuous(
        "Known-plaintext / repeated-message",
        "UACI between same plaintext encrypted with two fresh nonces",
        repeated_uaci,
        "%",
        "Measures ciphertext separation caused by per-message nonce diversification.",
    ))
    rows.append(_attack_summary_rate(
        "Known-plaintext / repeated-message",
        "Fresh nonce uniqueness",
        len(unique_nonces),
        2 * number_of_trials,
        "Unique generated nonces",
        "A nonce collision is undesirable for stream-cipher use.",
    ))
    rows.append(_attack_summary_rate(
        "Known-plaintext / repeated-message",
        "Unique ciphertexts",
        len(unique_cipher_hashes),
        2 * number_of_trials,
        "Unique ciphertext hashes",
        "Repeated encryption of the same plaintext should not reproduce the same ciphertext when nonces differ.",
    ))

    rows.append(_attack_summary_rate(
        "Wrong-key attack",
        "Exact plaintext recovery with a one-bit wrong key",
        wrong_key_exact_recoveries,
        number_of_trials,
        "Successful wrong-key recoveries",
        "Inner-cipher test without the MAC; on the transmitted packet path a wrong key is also rejected by the MAC check.",
    ))
    rows.append(_attack_summary_continuous(
        "Wrong-key attack",
        "Accidental plaintext byte-match under wrong key",
        wrong_key_match_percent,
        "%",
        "Lower values indicate that wrong-key output does not resemble the true plaintext byte-for-byte.",
    ))
    rows.append(_attack_summary_continuous(
        "Wrong-key attack",
        "Plaintext correlation under wrong key",
        wrong_key_corr,
        "",
        "Correlation close to zero is desirable, but it is not a substitute for authentication.",
    ))

    rows.append(_attack_summary_rate(
        "Ciphertext-tampering attack",
        "Explicit tamper rejection/detection",
        tamper_detected_rejections,
        number_of_trials,
        "Explicitly rejected tampered ciphertexts",
        "Encrypt-then-MAC (HMAC-SHA256, 128-bit tag) on the transmitted packet; the expected rate is 100%.",
    ))
    rows.append(_attack_summary_rate(
        "Ciphertext-tampering attack",
        "Exact plaintext recovery after one-bit ciphertext tamper",
        tampered_exact_recoveries,
        number_of_trials,
        "Exact recoveries after tampering",
        "Counts tampered packets that were both accepted and exactly recovered; expected 0%.",
    ))
    rows.append(_attack_summary_continuous(
        "Ciphertext-tampering attack",
        "Changed plaintext bytes after one-bit ciphertext tamper",
        tamper_changed_plain_percent,
        "%",
        "Unauthenticated inner-cipher decryption: error propagation of the bidirectional diffusion (also why residual channel errors must be caught by the MAC and retransmitted).",
    ))

    rows.append(_attack_summary_continuous(
        "Ciphertext-only / statistical",
        "Ciphertext entropy",
        ciphertext_entropy,
        " bits/pixel",
        "High entropy is desirable; statistical randomness is supporting evidence only.",
    ))
    rows.append(_attack_summary_continuous(
        "Ciphertext-only / statistical",
        "Plaintext-ciphertext correlation",
        ciphertext_plain_corr,
        "",
        "Correlation close to zero is desirable; it does not prove cryptographic security.",
    ))

    for pattern_name in pattern_names:
        rows.append(_attack_summary_continuous(
            "Chosen-plaintext attack",
            f"Cipher entropy for {pattern_name}",
            structured_entropy[pattern_name],
            " bits/pixel",
            "Tests whether a highly structured chosen plaintext leaves obvious first-order statistical structure in ciphertext.",
        ))
        rows.append(_attack_summary_continuous(
            "Chosen-plaintext attack",
            f"Max |adjacent-pixel correlation| for {pattern_name}",
            structured_max_corr[pattern_name],
            "",
            "Values near zero are desirable for encrypted structured patterns.",
        ))

    # Analytical key-space statement. Do not equate SHA-256 output length with
    # the actual entropy of a human-entered passphrase.
    nominal_space_log2 = 256
    rows.append([
        "Brute-force attack",
        "Derived ChaCha20 key length / nominal upper bound",
        "Analytical",
        f"256 bits; upper bound 2^{nominal_space_log2}",
        "N/A",
        "N/A",
        "N/A",
        "Effective brute-force resistance is limited by the entropy of the user-supplied secret, not merely SHA-256 output length.",
    ])

    # Replay is a protocol/state property, not something that repeated ciphertext
    # diffusion can solve. The current receiver accepts a valid packet again.
    rows.append([
        "Replay attack",
        "Replay rejection mechanism",
        "Structural check",
        "NOT IMPLEMENTED",
        "N/A",
        "N/A",
        "N/A",
        "A fresh nonce prevents keystream reuse but does not by itself reject replay of an already-valid packet; receiver-side state/counter checking is required.",
    ])

    summary_csv_path = os.path.abspath("experiment6_attack_summary.csv")
    report = (
        "Many-trial attack-oriented evaluation completed.\n"
        f"Independent trials: {number_of_trials}\n"
        f"Attack sample: {sample.shape[0]} x {sample.shape[1]} grayscale pixels "
        f"(center crop; maximum side={ATTACK_SAMPLE_SIDE})\n"
        f"Fresh nonce draws in repeated-message test: {2 * number_of_trials}; "
        f"unique={len(unique_nonces)}\n"
        f"Unique repeated-message ciphertext hashes: {len(unique_cipher_hashes)}/{2 * number_of_trials}\n"
        f"Detailed trial CSV: {detailed_csv_path}\n"
        f"Summary CSV: {summary_csv_path}\n"
        "Tests included: repeated differential attack, one-bit key sensitivity, "
        "known/repeated-plaintext nonce separation, wrong-key decryption, one-bit "
        "ciphertext tampering, ciphertext-only statistics, and repeated structured "
        "chosen-plaintext analysis.\n"
        "Integrity: transmitted packets use encrypt-then-MAC (HMAC-SHA256, 128-bit tag), "
        "so tampered packets are rejected. Remaining limitation: no replay-state check, "
        "so replay resistance must not be claimed.\n"
        "These experiments are empirical evidence and are not formal proofs against all attacks."
    )
    return rows, report, detailed_csv_path


# ============================================================
# SOURCE-ADAPTATION EXPERIMENT: RAW vs ADAPTIVE HUFFMAN/RAW
# ============================================================
# The experiment keeps image dimensions fixed and creates controlled source
# cases with different entropy/compressibility from the first uploaded image.
# It then compares a forced RAW baseline with the existing adaptive source stage.
#
# IMPORTANT:
#   - "Huffman Bytes" is the complete serialized Huffman package size produced
#     by huffman_compress(), including the frequency table needed for decoding.
#   - "Selected Source Ratio" includes the existing 1-byte H/R mode tag, exactly
#     as jscc_source_encode() does in the main pipeline.
#   - The security layer adds a fixed 32-byte nonce + MAC overhead, so
#     (source bytes + 32) * 8 is the encrypted bit count used for LDPC sizing.
#   - Transmission Bits are the LDPC-coded on-air bits (plus modulation padding,
#     if any). Transmission Time uses the same bit-rate definition as the main
#     pipeline: transmission_bits / bit_rate.
#   - Lossless reconstruction here tests the SOURCE round trip only. End-to-end
#     channel reconstruction remains reported by the main receiver metrics.
# ============================================================
SOURCE_ADAPTATION_HEADERS = [
    "Case",
    "Entropy (bits/pixel)",
    "Original Bytes",
    "Huffman Package Bytes",
    "Selected Mode",
    "Selected Source Bytes (incl. 1-B tag)",
    "Selected Source Ratio",
    "Selected Packet Bytes (+16-B nonce +16-B MAC)",
    "Link Frames (+4-B CRC each)",
    "LDPC Codewords",
    "Modulation / LDPC Rate",
    "RAW Tx Bits",
    "Selected Tx Bits",
    "RAW Tx Time (s)",
    "Selected Tx Time (s)",
    "Tx Saving (%)",
    "Huffman Lossless",
    "Selected Lossless",
]


def _make_source_adaptation_cases(base_image, key):
    """
    Build controlled grayscale images with the SAME dimensions but different
    entropy/compressibility. This isolates the source-adaptation effect from
    image-size differences.

    Cases:
      1) Uploaded Original: practical reference.
      2) Low Entropy: binary quantization of the uploaded image (<= 1 bit/pixel
         in the ideal symbol-entropy sense, depending on symbol balance).
      3) Medium Entropy: 16-level quantization (<= 4 bits/pixel ideally).
      4) High Entropy: deterministic pseudo-random 8-bit image (~8 bits/pixel).
    """
    base = np.asarray(base_image, dtype=np.uint8)
    if base.ndim != 2:
        raise ValueError("Source-adaptation experiment expects a 2-D grayscale image.")

    # Low entropy while retaining a coarse version of the source structure.
    threshold = float(np.median(base))
    low = np.where(base > threshold, 255, 0).astype(np.uint8)

    # Medium entropy: keep only 16 grayscale levels.
    medium = ((base // 16) * 16).astype(np.uint8)

    # High entropy: deterministic random image for reproducibility.
    rng_seed = key_to_seed(key + "|SOURCE_ADAPTATION_HIGH_ENTROPY") & 0xFFFFFFFFFFFFFFFF
    rng = np.random.default_rng(rng_seed)
    high = rng.integers(0, 256, size=base.shape, dtype=np.uint8)

    return [
        ("Uploaded Original", base.copy()),
        ("Low Entropy (2 levels)", low),
        ("Medium Entropy (16 levels)", medium),
        ("High Entropy (random 8-bit)", high),
    ]


def _estimate_source_path_transmission(
    source_bytes,
    original_byte_count,
    snr_db,
    target_ber,
    bit_rate,
    channel_type="AWGN",
    rician_k_db=6.0,
):
    """
    Estimate the exact packet length that the existing adaptive channel
    controller + LDPC encoder would produce for a source representation.

    Reproduces the transmitter exactly (without repeating the security stage):
      source bytes   = 1-byte mode tag + payload
      packet bytes   = source bytes + 16-byte nonce + 16-byte MAC
      link frames    = ceil(packet bytes / 1024), each + 4-byte CRC-32
      codewords      = sum over frames of ceil(frame bits / k)
      Tx bits        = codewords x 648 + modulation padding
    """
    original_byte_count = int(original_byte_count)
    source_bytes_len = len(source_bytes)
    # Selected Source Ratio = (1-byte mode tag + payload) / original bytes.
    # For HUFFMAN the payload is the complete package (14-byte header +
    # 5 bytes per symbol in the frequency table + packed code bits).
    source_ratio = (
        source_bytes_len / original_byte_count
        if original_byte_count > 0
        else 1.0
    )
    # Security layer: 16-byte nonce + ciphertext (same length) + 16-byte MAC.
    packet_bytes = source_bytes_len + PACKET_OVERHEAD_BYTES
    encrypted_bits_count = packet_bytes * 8

    k, m, modulation, details = select_digital_jscc_parameters(
        source_ratio=source_ratio,
        source_bits=original_byte_count * 8,
        encrypted_bits_count=encrypted_bits_count,
        snr_db=snr_db,
        target_ber=target_ber,
        channel_type=channel_type,
        rician_k_db=rician_k_db,
        link_frame_bits=LINK_FRAME_BITS,
    )

    # Link layer, identical to the transmitter: the packet is split into
    # frames of LINK_SEGMENT_BYTES, each frame gets a 4-byte CRC-32, is
    # zero-padded to a whole number of LDPC codewords of k information bits
    # and encoded to n = k + m bits; each frame is padded to a whole number of
    # modulation symbols.
    n_frames = int(np.ceil(packet_bytes / LINK_SEGMENT_BYTES)) if packet_bytes > 0 else 0
    codewords = 0
    ldpc_bits = 0
    modulation_padding_bits = 0
    for fidx in range(n_frames):
        seg = min(LINK_SEGMENT_BYTES, packet_bytes - fidx * LINK_SEGMENT_BYTES)
        frame_bits = (seg + LINK_CRC_BYTES) * 8
        cw = int(np.ceil(frame_bits / k))
        codewords += cw
        ldpc_bits += cw * (k + m)
        modulation_padding_bits += get_modulation_padding_bits(cw * (k + m), modulation)
    crc_bits = n_frames * LINK_CRC_BYTES * 8
    transmission_bits = ldpc_bits + modulation_padding_bits
    transmission_time = transmission_bits / bit_rate if bit_rate > 0 else 0.0

    return {
        "Source Ratio": source_ratio,
        "Source Bytes": source_bytes_len,
        "Packet Bytes": packet_bytes,
        "Encrypted Bits": encrypted_bits_count,
        "Link Frames": n_frames,
        "CRC Bits": crc_bits,
        "LDPC Codewords": codewords,
        "LDPC Bits": ldpc_bits,
        "Modulation Padding Bits": modulation_padding_bits,
        "Transmission Bits": transmission_bits,
        "Transmission Time": transmission_time,
        "k": k,
        "m": m,
        "Modulation": modulation,
        "Details": details,
    }


def run_source_adaptation_experiment(base_image, key, snr_db, target_ber, bit_rate,
                                     channel_type="AWGN", rician_k_db=6.0):
    """
    Experiment 3: source adaptation across different entropy/compressibility.

    For each controlled image case:
      A) FORCE RAW baseline: b'R' + original bytes.
      B) Existing adaptive path: jscc_source_encode(), which may select HUFFMAN
         or RAW according to compression efficiency and link conditions.

    The experiment reports:
      - original bytes,
      - Huffman bytes,
      - selected source ratio,
      - RAW vs selected transmission bits,
      - RAW vs selected transmission time,
      - lossless source reconstruction status.
    """
    rows = []
    report_lines = []

    cases = _make_source_adaptation_cases(base_image, key)

    report_lines.extend([
        "",
        "==================================================",
        "SOURCE-ADAPTATION EXPERIMENT: RAW VS ADAPTIVE HUFFMAN/RAW",
        "==================================================",
        "Purpose: test whether the existing source stage adapts to source entropy/compressibility.",
        "Controlled cases use the same image dimensions so packet-size differences come from source statistics, not resolution.",
        f"Link conditions: {channel_type}, SNR={float(snr_db):.2f} dB, Target BER={float(target_ber):.2e}, Bit Rate={float(bit_rate):.2f} bps",
        "RAW baseline: forced b'R' + original bytes.",
        "Adaptive path: the existing jscc_source_encode() rule selects HUFFMAN or RAW.",
        "Lossless = exact source encode/decode reconstruction before channel errors.",
        "",
        "DEFINITIONS (all values are computed exactly as the transmitter does):",
        "  Entropy               = Shannon entropy of the 8-bit pixel histogram, H = -sum p_i log2 p_i (bits/pixel).",
        "  Huffman Package Bytes = 14-byte header + 5 bytes per distinct symbol (frequency table) + ceil(code bits / 8).",
        "  Selected Source Bytes = 1-byte mode tag ('H' or 'R') + Huffman package (HUFFMAN) or original bytes (RAW).",
        "  Selected Source Ratio = Selected Source Bytes / Original Bytes (includes the tag and the Huffman header/table).",
        "  Selected Packet Bytes = Selected Source Bytes + 16-byte nonce + 16-byte HMAC tag (ciphertext length = source length).",
        "  Link Frames           = ceil(Packet Bytes / 1024); each frame carries a 4-byte CRC-32.",
        "  LDPC Codewords        = sum over frames of ceil(8 x (frame bytes + 4) / k), last codeword of a frame zero-padded.",
        "  Tx Bits               = LDPC Codewords x 648 + modulation padding bits (to a whole number of symbols per frame).",
        "  Tx Saving (%)         = (1 - Selected Tx Bits / RAW Tx Bits) x 100.",
        "",
        "Case | Entropy | OriginalB | HuffmanB | Selected | SelSourceB | SelRatio | PacketB | Frames | Codewords | Mod/Rate | RAW_TxBits | SEL_TxBits | RAW_Time | SEL_Time | Saving% | HuffLossless | SelLossless",
        "-" * 170,
    ])

    for case_name, case_img in cases:
        data = np.asarray(case_img, dtype=np.uint8).tobytes()
        original_bytes = len(data)
        source_entropy = float(entropy(case_img))

        # Compute Huffman package explicitly for the comparison and verify that
        # Huffman coding itself is lossless.
        huffman_package = huffman_compress(data)
        huffman_bytes = len(huffman_package)
        try:
            huffman_recovered = huffman_decompress(huffman_package)
            huffman_lossless = (huffman_recovered == data)
        except Exception:
            huffman_lossless = False

        # Forced RAW baseline, with the same one-byte mode tag used by the
        # adaptive source format.
        raw_source = b"R" + data
        raw_lossless = (jscc_source_decode(raw_source) == data)
        raw_profile = _estimate_source_path_transmission(
            raw_source,
            original_bytes,
            snr_db,
            target_ber,
            bit_rate,
            channel_type,
            rician_k_db,
        )

        # Existing adaptive source selection: do NOT duplicate or override its
        # decision logic. This is the algorithm under test.
        selected_source, selected_details = jscc_source_encode(
            data,
            snr_db=snr_db,
            target_ber=target_ber,
        )
        try:
            selected_recovered = jscc_source_decode(selected_source)
            selected_lossless = (selected_recovered == data)
        except Exception:
            selected_lossless = False

        selected_profile = _estimate_source_path_transmission(
            selected_source,
            original_bytes,
            snr_db,
            target_ber,
            bit_rate,
            channel_type,
            rician_k_db,
        )

        raw_tx_bits = int(raw_profile["Transmission Bits"])
        selected_tx_bits = int(selected_profile["Transmission Bits"])
        raw_tx_time = float(raw_profile["Transmission Time"])
        selected_tx_time = float(selected_profile["Transmission Time"])

        tx_saving = (
            (1.0 - selected_tx_bits / raw_tx_bits) * 100.0
            if raw_tx_bits > 0
            else 0.0
        )

        # raw_lossless is intentionally checked even though RAW is trivially
        # reversible, so the experiment validates both branches programmatically.
        selected_lossless_flag = bool(selected_lossless and raw_lossless)

        rows.append([
            case_name,
            round(source_entropy, 6),
            original_bytes,
            huffman_bytes,
            selected_details["Source Mode"],
            int(selected_profile["Source Bytes"]),
            round(float(selected_details["Selected Source Ratio"]), 6),
            int(selected_profile["Packet Bytes"]),
            int(selected_profile["Link Frames"]),
            int(selected_profile["LDPC Codewords"]),
            f"{selected_profile['Modulation']} / R={LDPC_RATE_LABELS[(selected_profile['k'], selected_profile['m'])]}",
            raw_tx_bits,
            selected_tx_bits,
            round(raw_tx_time, 9),
            round(selected_tx_time, 9),
            round(tx_saving, 3),
            "YES" if huffman_lossless else "NO",
            "YES" if selected_lossless_flag else "NO",
        ])

        report_lines.append(
            f"{case_name} | "
            f"{source_entropy:.6f} | "
            f"{original_bytes} | "
            f"{huffman_bytes} | "
            f"{selected_details['Source Mode']} | "
            f"{selected_profile['Source Bytes']} | "
            f"{selected_details['Selected Source Ratio']:.6f} | "
            f"{selected_profile['Packet Bytes']} | "
            f"{selected_profile['Link Frames']} | "
            f"{selected_profile['LDPC Codewords']} | "
            f"{selected_profile['Modulation']}/R={LDPC_RATE_LABELS[(selected_profile['k'], selected_profile['m'])]} | "
            f"{raw_tx_bits} | "
            f"{selected_tx_bits} | "
            f"{raw_tx_time:.9f} | "
            f"{selected_tx_time:.9f} | "
            f"{tx_saving:.3f} | "
            f"{'YES' if huffman_lossless else 'NO'} | "
            f"{'YES' if selected_lossless_flag else 'NO'}"
        )

        report_lines.extend([
            f"    Huffman Ratio (package/original): {selected_details['Huffman Ratio']:.6f}",
            f"    Selected Source Bytes: {selected_details['JSCC Source Bytes']}",
            f"    RAW channel choice: LDPC R={raw_profile['k']/(raw_profile['k']+raw_profile['m']):.6f}, {raw_profile['Modulation']}",
            f"    Selected channel choice: LDPC R={selected_profile['k']/(selected_profile['k']+selected_profile['m']):.6f}, {selected_profile['Modulation']}",
            f"    Selection reason: {selected_details['Source Reason']}",
        ])

    # One compact interpretation derived only from measured experiment values.
    huffman_count = sum(1 for r in rows if r[4] == "HUFFMAN")
    raw_count = sum(1 for r in rows if r[4] == "RAW")
    all_lossless = all(r[-1] == "YES" for r in rows)
    report_lines.extend([
        "",
        "--- SOURCE-ADAPTATION SUMMARY ---",
        f"HUFFMAN selected in {huffman_count}/{len(rows)} cases; RAW selected in {raw_count}/{len(rows)} cases.",
        f"All adaptive source reconstructions lossless: {all_lossless}",
        "Interpretation: lower-entropy/redundant sources should normally favor Huffman when its complete package is smaller, while high-entropy sources should tend toward RAW when compression overhead is not beneficial.",
        "",
    ])

    return rows, "\n".join(report_lines)


# ============================================================
# EXPERIMENT 7: SYSTEMATIC ABLATION STUDY
# ============================================================
# Each proposed component is removed (or replaced by its baseline) while
# every other block, the key, the S-box and all random seeds are kept
# identical, so any change in a metric is attributable to that component.
#
#   7A Security ablation (same S-box, same key, same nonces):
#      V0 Full        : S-box -> bidirectional diffusion -> ChaCha20 XOR
#      V1 -BiDiff     : S-box -> ChaCha20 XOR              (no diffusion)
#      V2 -ChaCha20   : S-box -> bidirectional diffusion   (no final masking)
#      V3 Base S-box  : S-box substitution only            (base construction)
#      V4 ChaCha20    : ChaCha20 XOR only                  (standard stream cipher)
#   7B Source ablation: forced RAW / forced Huffman / adaptive Huffman-RAW.
#   7C Link ablation : fixed (modulation, LDPC rate) vs the adaptive
#      controller, simulated end-to-end with CRC + selective-repeat ARQ +
#      end-to-end HMAC, under AWGN and Rayleigh fading.
# ============================================================
ABLATION_SAMPLE_SIDE = 128           # center crop used by the ablation runs
ABLATION_SECURITY_TRIALS = 20
ABLATION_TIMING_REPEATS = 3
ABLATION_LINK_SNR_DB = np.arange(0.0, 24.0 + 1e-12, 2.0)
ABLATION_LINK_CHANNELS = ("AWGN", "RAYLEIGH")
ABLATION_LINK_TRIALS = 2
ABLATION_SEED = 20261128

ABLATION_SECURITY_VARIANTS = [
    ("V0 Full (S-box + BiDiff + ChaCha20)", dict(sbox=True, diffusion=True, chacha=True)),
    ("V1 w/o bidirectional diffusion", dict(sbox=True, diffusion=False, chacha=True)),
    ("V2 w/o ChaCha20 masking", dict(sbox=True, diffusion=True, chacha=False)),
    ("V3 Base: S-box only", dict(sbox=True, diffusion=False, chacha=False)),
    ("V4 ChaCha20 only", dict(sbox=False, diffusion=False, chacha=True)),
]

ABLATION_FIXED_LINK_SCHEMES = [
    ("Fixed BPSK, R=1/2", "BPSK", 324, 324),
    ("Fixed QPSK, R=1/2", "QPSK", 324, 324),
    ("Fixed QPSK, R=2/3", "QPSK", 432, 216),
    ("Fixed 16QAM, R=3/4", "16QAM", 486, 162),
]

ABLATION_SECURITY_HEADERS = [
    "Variant", "Diff. NPCR (%)", "Diff. UACI (%)", "Key NPCR (%)",
    "Nonce-sep. NPCR (%)", "Entropy natural", "Entropy all-zero",
    "Max |corr|", "Chi-square", "Error propagation (%)", "Enc. time (ms)",
]
ABLATION_SOURCE_HEADERS = [
    "Case", "Entropy (bits/px)", "RAW Tx bits", "Forced Huffman Tx bits",
    "Adaptive mode", "Adaptive Tx bits", "Saving vs RAW (%)", "Saving vs forced Huffman (%)",
]
ABLATION_LINK_HEADERS = [
    "Channel", "Scheme", "Mean goodput (bits/sym)", "Delivery rate (%)",
    "Symbols per delivered packet", "Mean retransmissions", "Min SNR delivered (dB)",
]


def ablation_encrypt(data, sbox, key_bytes, context, cfg):
    x = sbox_substitute(data, sbox) if cfg["sbox"] else bytes(data)
    if cfg["diffusion"]:
        x = bidirectional_diffuse(x, diffusion_sbox=sbox, key_bytes=key_bytes, context=context)
    if cfg["chacha"]:
        x = xor_stream(x, key_bytes, context + b"|FINAL-CHACHA20-XOR")
    return x


def ablation_decrypt(data, sbox, key_bytes, context, cfg):
    x = bytes(data)
    if cfg["chacha"]:
        x = xor_stream(x, key_bytes, context + b"|FINAL-CHACHA20-XOR")
    if cfg["diffusion"]:
        x = bidirectional_undiffuse(x, diffusion_sbox=sbox, key_bytes=key_bytes, context=context)
    if cfg["sbox"]:
        x = sbox_inverse_substitute(x, sbox)
    return x


def security_ablation_experiment(orig, key_bytes, image_index=0, sbox=None,
                                 trials=ABLATION_SECURITY_TRIALS):
    """Experiment 7A: contribution of S-box, bidirectional diffusion and ChaCha20 masking."""
    import time
    sample = _prepare_attack_sample(orig, ABLATION_SAMPLE_SIDE)
    shape = sample.shape
    sbox = sbox if sbox is not None else derive_image_sbox(key_bytes, image_index)
    key2 = one_bit_changed_key(key_bytes)
    sbox2 = derive_image_sbox(key2, image_index)   # wrong key derives its own S-box
    zero_plain = np.zeros(shape, dtype=np.uint8)

    def ctx_of(nonce):
        return _context_with_message_nonce(
            f"ablation|image={image_index}|len={sample.size}".encode(), nonce)

    rows, raw = [], {}
    for name, cfg in ABLATION_SECURITY_VARIANTS:
        gen = np.random.default_rng(ABLATION_SEED)   # identical draws for every variant
        enc = lambda p, ctx, kb=key_bytes, sb=sbox: np.frombuffer(
            ablation_encrypt(np.asarray(p, dtype=np.uint8).tobytes(), sb, kb, ctx, cfg),
            dtype=np.uint8).reshape(shape)
        d_npcr, d_uaci, k_npcr, n_npcr, prop = [], [], [], [], []
        ent_nat, ent_zero, corr, chi = [], [], [], []
        for _ in range(int(trials)):
            nonce = _rng_nonce(gen)
            ctx = ctx_of(nonce)
            c1 = enc(sample, ctx)
            p2, _, _ = _random_one_pixel_perturbation(sample, gen)
            c2 = enc(p2, ctx)
            d_npcr.append(npcr(c1, c2)); d_uaci.append(uaci(c1, c2))
            ck = enc(sample, ctx, key2, sbox2)
            k_npcr.append(npcr(c1, ck))
            cn = enc(sample, ctx_of(_rng_nonce(gen)))
            n_npcr.append(npcr(c1, cn))
            ent_nat.append(entropy(c1))
            ent_zero.append(entropy(enc(zero_plain, ctx)))
            corr.append(max(abs(v) for v in adjacent_pixel_correlations(c1).values()))
            chi.append(histogram_uniformity_metrics(c1)["Chi-Square"])
            bad = bytearray(c1.tobytes())
            pos = int(gen.integers(0, len(bad)))
            bad[pos] ^= 1 << int(gen.integers(0, 8))
            rec = np.frombuffer(ablation_decrypt(bytes(bad), sbox, key_bytes, ctx, cfg), dtype=np.uint8)
            prop.append(float(np.mean(rec != sample.ravel()) * 100.0))
        ctx = ctx_of(bytes(MESSAGE_NONCE_BYTES))
        t0 = time.perf_counter()
        for _ in range(ABLATION_TIMING_REPEATS):
            enc(sample, ctx)
        t_ms = (time.perf_counter() - t0) / ABLATION_TIMING_REPEATS * 1000.0
        vals = dict(d_npcr=np.mean(d_npcr), d_uaci=np.mean(d_uaci), k_npcr=np.mean(k_npcr),
                    n_npcr=np.mean(n_npcr), ent_nat=np.mean(ent_nat), ent_zero=np.mean(ent_zero),
                    corr=np.mean(corr), chi=np.mean(chi), prop=np.mean(prop), t_ms=t_ms)
        raw[name] = vals
        rows.append([
            name, round(vals["d_npcr"], 4), round(vals["d_uaci"], 4), round(vals["k_npcr"], 4),
            round(vals["n_npcr"], 4), round(vals["ent_nat"], 4), round(vals["ent_zero"], 4),
            round(vals["corr"], 4), round(vals["chi"], 1), round(vals["prop"], 3), round(t_ms, 2),
        ])
    return rows, raw, shape


def source_ablation_experiment(base_image, key, snr_db, target_ber, bit_rate,
                               channel_type="AWGN", rician_k_db=6.0):
    """Experiment 7B: forced RAW vs forced Huffman vs adaptive source selection."""
    rows = []
    for case_name, img in _make_source_adaptation_cases(base_image, key):
        data = np.asarray(img, dtype=np.uint8).tobytes()
        prof = lambda src: _estimate_source_path_transmission(
            src, len(data), snr_db, target_ber, bit_rate, channel_type, rician_k_db)["Transmission Bits"]
        raw_bits = prof(b"R" + data)
        huf_bits = prof(b"H" + huffman_compress(data))
        sel, det = jscc_source_encode(data, snr_db=snr_db, target_ber=target_ber)
        sel_bits = prof(sel)
        rows.append([
            case_name, round(float(entropy(img)), 4), int(raw_bits), int(huf_bits), det["Source Mode"],
            int(sel_bits), round(100.0 * (1 - sel_bits / raw_bits), 2),
            round(100.0 * (1 - sel_bits / huf_bits), 2),
        ])
    return rows


def transmit_packet_with_arq(packet, k, m, modulation, snr_db, channel_type, rician_k_db, rng,
                             max_attempts=MAX_TRANSMISSION_ATTEMPTS):
    """
    Same link layer as the main transmitter: 1024-B frames + CRC-32, IEEE 802.11n
    LDPC, soft demodulation, min-sum decoding, selective-repeat ARQ.  Stops at
    the first frame that still fails after max_attempts (packet lost).
    Returns (received_packet or None, symbols_used, retransmissions).
    """
    bps = bits_per_symbol(modulation)
    symbols = 0
    retx = 0
    out = []
    for i in range(0, len(packet), LINK_SEGMENT_BYTES):
        seg = packet[i:i + LINK_SEGMENT_BYTES]
        frame = seg + zlib.crc32(seg).to_bytes(LINK_CRC_BYTES, "big")
        fbits = bytes_to_bits(frame)
        coded, flen, _, _, _ = ldpc_encode_bits(fbits, k=k, m=m)
        ok = False
        for attempt in range(max_attempts):
            symbols += int(np.ceil(len(coded) / bps))
            _, llrs, _, _, _, _ = transmit_through_channel_soft(
                coded, modulation, snr_db, channel_type=channel_type, rician_k_db=rician_k_db, rng=rng)
            dec, _ = ldpc_decode_llrs(llrs, flen, k=k, m=m)
            rx = bits_to_bytes(dec)[:len(frame)]
            if zlib.crc32(rx[:-LINK_CRC_BYTES]).to_bytes(LINK_CRC_BYTES, "big") == rx[-LINK_CRC_BYTES:]:
                ok = True
                break
            retx += 1
        if not ok:
            return None, symbols, retx
        out.append(rx[:-LINK_CRC_BYTES])
    return b"".join(out), symbols, retx


def link_ablation_experiment(orig, key_bytes, target_ber, image_index=0, sbox=None,
                             snr_values=ABLATION_LINK_SNR_DB, channels=ABLATION_LINK_CHANNELS,
                             trials=ABLATION_LINK_TRIALS, rician_k_db=6.0):
    """
    Experiment 7C: fixed coding/modulation vs adaptive controller.
    Goodput = delivered source-payload bits / channel symbols used (all ARQ
    attempts); a packet whose end-to-end HMAC fails delivers 0 bits.
    """
    sample = _prepare_attack_sample(orig, ABLATION_SAMPLE_SIDE)
    data = sample.tobytes()
    sbox = sbox if sbox is not None else derive_image_sbox(key_bytes, image_index)
    src, det = jscc_source_encode(data, snr_db=0.0, target_ber=target_ber)
    base_ctx = f"ablation-link|image={image_index}|source_len={len(src)}".encode()
    packet, _ = secure_encrypt_packet(src, sbox, key_bytes, base_context=base_ctx,
                                      nonce=_security_test_nonce(image_index, "ABLATION-LINK"))
    payload_bits = len(data) * 8

    curves = {}      # (channel, scheme) -> list of mean goodput per SNR
    details = {}
    for channel in channels:
        for snr in snr_values:
            ka, ma, moda, _ = select_digital_jscc_parameters(
                source_ratio=det["Selected Source Ratio"], source_bits=payload_bits,
                encrypted_bits_count=len(packet) * 8, snr_db=float(snr), target_ber=target_ber,
                channel_type=channel, rician_k_db=rician_k_db, link_frame_bits=LINK_FRAME_BITS)
            schemes = ABLATION_FIXED_LINK_SCHEMES + [
                (f"Adaptive (proposed)", moda, ka, ma)]
            for sname, mod, k, m in schemes:
                gps, dl, syms, rts = [], [], [], []
                for t in range(int(trials)):
                    rng = np.random.default_rng(
                        _channel_experiment_seed(key_bytes.hex(), channel, snr, t, stage="ABLATION-LINK"))
                    rx, nsym, retx = transmit_packet_with_arq(
                        packet, k, m, mod, float(snr), channel, rician_k_db, rng)
                    delivered = False
                    if rx is not None:
                        try:
                            pt, _ = secure_decrypt_packet(rx, sbox, key_bytes, base_context=base_ctx)
                            delivered = jscc_source_decode(pt) == data
                        except Exception:
                            delivered = False
                    gps.append(payload_bits / nsym if delivered else 0.0)
                    dl.append(1.0 if delivered else 0.0)
                    syms.append(nsym)
                    rts.append(retx)
                key_ = (channel, sname)
                curves.setdefault(key_, []).append(float(np.mean(gps)))
                details.setdefault(key_, []).append(
                    dict(snr=float(snr), delivered=float(np.mean(dl)), symbols=float(np.mean(syms)),
                         retx=float(np.mean(rts)), scheme=f"{mod}/R={LDPC_RATE_LABELS[(k, m)]}"))

    rows = []
    for (channel, sname), gp in curves.items():
        d = details[(channel, sname)]
        delivered_snrs = [x["snr"] for x in d if x["delivered"] > 0]
        rows.append([
            channel, sname, round(float(np.mean(gp)), 4),
            round(100.0 * float(np.mean([x["delivered"] for x in d])), 1),
            (int(round(np.mean([x["symbols"] for x in d if x["delivered"] > 0])))
             if delivered_snrs else "n/a"),
            round(float(np.mean([x["retx"] for x in d])), 2),
            min(delivered_snrs) if delivered_snrs else "none",
        ])
    return np.asarray(snr_values, dtype=np.float64), curves, details, rows, det["Source Mode"], len(packet)


# Categorical palette (validated for colour-vision deficiency); the proposed
# scheme is drawn in neutral ink with a thicker line so it is never colour-only.
ABLATION_PALETTE = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac")
ABLATION_INK = "#1a1a1a"
_ABLATION_MARKERS = ("s", "^", "D", "v", "P")


def _style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#9c9c9c")
    ax.spines["bottom"].set_color("#9c9c9c")
    ax.tick_params(colors="#4d4d4d", labelsize=9)
    ax.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def make_link_ablation_figure(snr_values, curves, channels=ABLATION_LINK_CHANNELS):
    fig, axes = plt.subplots(1, len(channels), figsize=(11.0, 4.4), sharey=True)
    axes = np.atleast_1d(axes)
    fixed_names = [s[0] for s in ABLATION_FIXED_LINK_SCHEMES]
    for ax, ch in zip(axes, channels):
        for i, sname in enumerate(fixed_names):
            ax.plot(snr_values, curves[(ch, sname)], color=ABLATION_PALETTE[i], linewidth=2,
                    marker=_ABLATION_MARKERS[i], markersize=6, label=sname)
        ax.plot(snr_values, curves[(ch, "Adaptive (proposed)")], color=ABLATION_INK, linewidth=2.8,
                marker="o", markersize=7, markerfacecolor="white", markeredgewidth=2,
                label="Adaptive (proposed)", zorder=5)
        ax.set_title(f"({'ab'[list(channels).index(ch)]}) {CHANNEL_TABLE_NAMES.get(ch, ch)}", fontsize=11)
        ax.set_xlabel(r"SNR, $E_s/N_0$ (dB)")
        _style_axes(ax)
    axes[0].set_ylabel("Goodput (payload bits per channel symbol)")
    axes[0].legend(fontsize=8, loc="upper left", frameon=False)
    fig.tight_layout()
    return fig


def make_security_ablation_figure(raw):
    names = [n.split(" ", 1)[0] for n, _ in ABLATION_SECURITY_VARIANTS]
    full = [n for n, _ in ABLATION_SECURITY_VARIANTS]
    metrics = [("d_npcr", "Differential NPCR"), ("n_npcr", "Nonce-separation NPCR"),
               ("prop", "1-bit error propagation")]
    labels = ["V0\nFull", "V1\nw/o BiDiff", "V2\nw/o ChaCha20", "V3\nS-box only", "V4\nChaCha20 only"]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    width = 0.26
    x = np.arange(len(names))
    for i, (key_, label) in enumerate(metrics):
        vals = [raw[n][key_] for n in full]
        ax.bar(x + (i - 1) * width, vals, width * 0.92, label=label, color=ABLATION_PALETTE[i])
        for xi, v in zip(x + (i - 1) * width, vals):
            if v < 5:
                ax.text(xi, v + 1.5, f"{v:.3g}", ha="center", va="bottom", fontsize=7, color="#4d4d4d")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Affected bytes (%)")
    ax.set_ylim(0, 110)
    _style_axes(ax)
    ax.grid(False, axis="x")
    ax.legend(fontsize=8, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout()
    return fig


def format_ablation_report(sec_rows, src_rows, link_rows, link_source_mode, link_packet_bytes, sample_shape):
    return f"""

==================================================
EXPERIMENT 7: SYSTEMATIC ABLATION STUDY
==================================================
One component is removed at a time; key, S-box, nonces, source bits and
channel seeds are identical for all variants.  Sample: {sample_shape[0]} x {sample_shape[1]} center crop.

--- 7A SECURITY ABLATION ({ABLATION_SECURITY_TRIALS} paired trials per variant; nonce fixed within a pair) ---
Diff. NPCR/UACI : one-pixel plaintext change, same key and nonce
Key NPCR        : one-bit key change (wrong key derives its own S-box)
Nonce-sep. NPCR : same plaintext and key, two different message nonces
Entropy all-zero: entropy of the ciphertext of an all-zero (structured) plaintext
Error propag.   : % plaintext bytes corrupted after one flipped ciphertext bit (no MAC)
{format_text_table(ABLATION_SECURITY_HEADERS, sec_rows)}

--- 7B SOURCE ABLATION (complete Tx bits incl. tag, nonce, MAC, CRC, LDPC, padding) ---
{format_text_table(ABLATION_SOURCE_HEADERS, src_rows)}

--- 7C LINK ABLATION (packet {link_packet_bytes} B, source mode {link_source_mode}; SNR {ABLATION_LINK_SNR_DB[0]:.0f}-{ABLATION_LINK_SNR_DB[-1]:.0f} dB, {ABLATION_LINK_TRIALS} trials/point) ---
Goodput = delivered payload bits / channel symbols over all ARQ attempts (0 if HMAC fails).
{format_text_table(ABLATION_LINK_HEADERS, link_rows)}
"""


# ============================================================
# EXPERIMENT 8: ADAPTIVE-CONTROLLER EVALUATION
# ============================================================
# 8A Trajectory test.  A packet stream is sent over a time-varying SNR
#    trajectory.  The proposed controller and ALL 12 fixed (modulation,
#    802.11n LDPC rate) policies transmit the SAME packet over IDENTICAL
#    channel realizations: for every (packet, frame, ARQ attempt) one fading
#    vector h and one unit noise vector w are drawn once and shared by every
#    policy (common random numbers), so differences between policies are
#    caused by the policy only.  A per-packet oracle (best fixed policy in
#    hindsight) is reported as an upper reference.
# 8B Switching-boundary test.  The controller's switching thresholds are
#    located by a fine SNR sweep; at offsets around every threshold the two
#    neighbouring modes are simulated on identical realizations with enough
#    codewords to resolve the target BER, to check that each switch happens
#    where the higher-rate mode becomes reliable AND more efficient.
# ============================================================
CONTROLLER_EVAL_PACKETS = 60
CONTROLLER_EVAL_SIDE = 128
CONTROLLER_EVAL_CHANNELS = ("AWGN", "RAYLEIGH")
CONTROLLER_EVAL_SEED = 20261130
CONTROLLER_FIXED_POLICIES = [(mod, k, m) for mod in JSCC_MODULATION_OPTIONS for (k, m) in JSCC_RATE_OPTIONS]
BOUNDARY_SWEEP_STEP_DB = 0.25
BOUNDARY_OFFSETS_DB = (-1.0, -0.5, 0.0, 0.5, 1.0)
BOUNDARY_CODEWORDS = 1000
_MAX_FRAME_SYMBOLS = int(np.ceil(LINK_FRAME_BITS / 324)) * 648     # BPSK, R = 1/2

CONTROLLER_TRAJECTORY_HEADERS = [
    "Channel", "Policy", "Spectral efficiency (bit/s/Hz)", "Delivery (%)",
    "Post-LDPC BER (1st tx)", "Packets meeting target (%)", "LDPC overhead (%)",
    "ARQ overhead (%)", "Channel bits / payload bit",
]
CONTROLLER_BOUNDARY_HEADERS = [
    "Channel", "Switch (lower -> upper mode)", "Threshold (dB)", "Offset (dB)",
    "BER lower", "BER upper", "Goodput lower", "Goodput upper",
    "Measured best", "Controller choice", "Outcome",
]


def _mode_label(mod, k, m):
    return f"{mod} R={LDPC_RATE_LABELS[(k, m)]}"


def controller_snr_trajectory(n_packets=CONTROLLER_EVAL_PACKETS, seed=CONTROLLER_EVAL_SEED):
    """Slowly varying SNR (dB): 1.5 sinusoidal cycles + AR(1) shadowing, clipped to 0-24 dB."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(n_packets))
    ar = np.zeros(t.size)
    for i in range(1, t.size):
        ar[i] = 0.8 * ar[i - 1] + rng.normal(0.0, 1.0)
    return np.clip(12.0 + 10.0 * np.sin(2.0 * np.pi * 1.5 * t / t.size - np.pi / 2.0) + ar, 0.0, 24.0)


def _crn_seed(*parts):
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(digest[:8], "big")


def channel_realization(seed, channel_type, rician_k_db=6.0, length=_MAX_FRAME_SYMBOLS):
    """One shared realization: fading h and unit-power complex noise w."""
    rng = np.random.default_rng(seed)
    g = (rng.standard_normal(length) + 1j * rng.standard_normal(length)) / np.sqrt(2.0)
    w = (rng.standard_normal(length) + 1j * rng.standard_normal(length)) / np.sqrt(2.0)
    ch = str(channel_type).upper()
    if ch == "AWGN":
        h = np.ones(length, dtype=np.complex128)
    elif ch == "RAYLEIGH":
        h = g
    elif ch == "RICIAN":
        kl = 10 ** (float(rician_k_db) / 10.0)
        h = np.sqrt(kl / (kl + 1.0)) + np.sqrt(1.0 / (kl + 1.0)) * g
    else:
        raise ValueError("Unsupported channel. Use AWGN, Rayleigh, or Rician.")
    return h, w


def transmit_bits_on_realization(bits, modulation, snr_db, h, w):
    """Modulate, apply the given realization (y = h x + n), equalize, soft-demodulate."""
    bits = np.asarray(bits, dtype=np.uint8).ravel()
    modulation = modulation.upper()
    if modulation == "BPSK":
        x = bpsk_modulate(bits).astype(np.complex128)
    elif modulation == "QPSK":
        x, _ = qpsk_modulate(bits)
    else:
        x, _ = qam16_modulate(bits)
    n = x.size
    if n > h.size:
        raise ValueError("Channel realization shorter than the transmitted symbol block.")
    noise_power = float(np.mean(np.abs(x) ** 2)) / (10 ** (float(snr_db) / 10.0))
    hh = h[:n]
    y = hh * x + np.sqrt(noise_power) * w[:n]
    h_safe = np.where(np.abs(hh) < 1e-12, 1e-12, hh)
    eq = y / h_safe
    return soft_demodulate(eq, modulation, noise_power, np.abs(hh) ** 2)[:bits.size], n


def transmit_packet_crn(packet, k, m, modulation, snr_db, channel_type, rician_k_db, seed_base,
                        max_attempts=MAX_TRANSMISSION_ATTEMPTS):
    """Link layer of the transmitter on shared realizations (per frame and attempt)."""
    stats = dict(symbols=0, retx_symbols=0, retx=0, first_bits=0, first_errors=0,
                 coded_bits=0, info_bits=0, delivered=None)
    out = []
    for f, i in enumerate(range(0, len(packet), LINK_SEGMENT_BYTES)):
        seg = packet[i:i + LINK_SEGMENT_BYTES]
        frame = seg + zlib.crc32(seg).to_bytes(LINK_CRC_BYTES, "big")
        fbits = bytes_to_bits(frame)
        coded, flen, _, _, _ = ldpc_encode_bits(fbits, k=k, m=m)
        ok = False
        for attempt in range(max_attempts):
            h, w = channel_realization(_crn_seed(seed_base, f, attempt), channel_type, rician_k_db)
            llrs, nsym = transmit_bits_on_realization(coded, modulation, snr_db, h, w)
            stats["symbols"] += nsym
            stats["coded_bits"] += coded.size
            stats["info_bits"] += fbits.size
            if attempt > 0:
                stats["retx_symbols"] += nsym
                stats["retx"] += 1
            dec, _ = ldpc_decode_llrs(llrs, flen, k=k, m=m)
            if attempt == 0:
                stats["first_bits"] += fbits.size
                stats["first_errors"] += int(np.sum(dec != fbits))
            rx = bits_to_bytes(dec)[:len(frame)]
            if zlib.crc32(rx[:-LINK_CRC_BYTES]).to_bytes(LINK_CRC_BYTES, "big") == rx[-LINK_CRC_BYTES:]:
                ok = True
                break
        if not ok:
            return stats
        out.append(rx[:-LINK_CRC_BYTES])
    stats["delivered"] = b"".join(out)
    return stats


def controller_trajectory_experiment(orig, key_bytes, target_ber, image_index=0, sbox=None,
                                     snr_trajectory=None, channels=CONTROLLER_EVAL_CHANNELS,
                                     rician_k_db=6.0):
    """Experiment 8A: proposed controller vs 12 fixed policies (+ oracle) on identical realizations."""
    sample = _prepare_attack_sample(orig, CONTROLLER_EVAL_SIDE)
    data = sample.tobytes()
    payload_bits = len(data) * 8
    sbox = sbox if sbox is not None else derive_image_sbox(key_bytes, image_index)
    src, sdet = jscc_source_encode(data, snr_db=0.0, target_ber=target_ber)
    base_ctx = f"controller-eval|image={image_index}|source_len={len(src)}".encode()
    packet, _ = secure_encrypt_packet(src, sbox, key_bytes, base_context=base_ctx,
                                      nonce=_security_test_nonce(image_index, "CONTROLLER-EVAL"))
    snr_traj = controller_snr_trajectory() if snr_trajectory is None else np.asarray(snr_trajectory, float)

    huff_overhead = (_HUFFMAN_HEADER_BYTES + _HUFFMAN_ENTRY_BYTES * len(set(data))) if sdet["Source Mode"] == "HUFFMAN" else 0
    source_info = {
        "Payload bytes": len(data), "Source mode": sdet["Source Mode"],
        "Source bytes (incl. tag)": len(src), "Source ratio": sdet["Selected Source Ratio"],
        "Huffman header+table bytes": huff_overhead,
        "Source-compression overhead (% of source bytes)": 100.0 * (huff_overhead + 1) / len(src),
        "Packet bytes (+nonce +MAC)": len(packet),
        "Security overhead (% of packet)": 100.0 * PACKET_OVERHEAD_BYTES / len(packet),
    }

    def _verify(rx):
        if rx is None:
            return False
        try:
            pt, _ = secure_decrypt_packet(rx, sbox, key_bytes, base_context=base_ctx)
            return jscc_source_decode(pt) == data
        except Exception:
            return False

    policies = [_mode_label(*p) for p in CONTROLLER_FIXED_POLICIES] + ["Adaptive (proposed)"]
    per_packet = {}        # (channel, policy) -> list of dicts
    adaptive_modes = {}
    for channel in channels:
        adaptive_modes[channel] = []
        for t, snr in enumerate(snr_traj):
            ka, ma, moda, _ = select_digital_jscc_parameters(
                source_ratio=sdet["Selected Source Ratio"], source_bits=payload_bits,
                encrypted_bits_count=len(packet) * 8, snr_db=float(snr), target_ber=target_ber,
                channel_type=channel, rician_k_db=rician_k_db, link_frame_bits=LINK_FRAME_BITS)
            adaptive_modes[channel].append((moda, ka, ma))
            for name, (mod, k, m) in zip(policies, CONTROLLER_FIXED_POLICIES + [(moda, ka, ma)]):
                st = transmit_packet_crn(packet, k, m, mod, float(snr), channel, rician_k_db,
                                         seed_base=(CONTROLLER_EVAL_SEED, channel, t))
                st["ok"] = _verify(st["delivered"])
                st["k"], st["m"], st["mod"] = k, m, mod
                st.pop("delivered")
                per_packet.setdefault((channel, name), []).append(st)
            print(f"[Exp 8A] {channel} packet {t + 1}/{len(snr_traj)} SNR={snr:.1f} dB -> {_mode_label(moda, ka, ma)}")

    def _summarize(stats_list):
        sym = sum(s["symbols"] for s in stats_list)
        delivered = sum(1 for s in stats_list if s["ok"])
        fb = sum(s["first_bits"] for s in stats_list)
        fe = sum(s["first_errors"] for s in stats_list)
        meets = sum(1 for s in stats_list if s["first_bits"] and s["first_errors"] / s["first_bits"] <= target_ber and s["ok"])
        coded = sum(s["coded_bits"] for s in stats_list)
        info = sum(s["info_bits"] for s in stats_list)
        return dict(
            se=delivered * payload_bits / sym if sym else 0.0,
            delivery=100.0 * delivered / len(stats_list),
            ber=fe / fb if fb else float("nan"),
            meets=100.0 * meets / len(stats_list),
            ldpc_oh=100.0 * (coded - info) / info if info else 0.0,
            arq_oh=100.0 * sum(s["retx_symbols"] for s in stats_list) / sym if sym else 0.0,
            bits_per_payload=(sum(s["symbols"] * bits_per_symbol(s["mod"]) for s in stats_list)
                              / (delivered * payload_bits)) if delivered else float("inf"),
        )

    rows, summary = [], {}
    for channel in channels:
        # per-packet oracle: the fixed policy that delivered with the fewest symbols
        oracle = []
        for t in range(len(snr_traj)):
            cands = [per_packet[(channel, _mode_label(*p))][t] for p in CONTROLLER_FIXED_POLICIES]
            good = [c for c in cands if c["ok"]]
            oracle.append(min(good, key=lambda c: c["symbols"]) if good else min(cands, key=lambda c: c["symbols"]))
        per_packet[(channel, "Oracle (best fixed per packet)")] = oracle
        for name in policies + ["Oracle (best fixed per packet)"]:
            s = _summarize(per_packet[(channel, name)])
            summary[(channel, name)] = s
            rows.append([
                channel, name, round(s["se"], 4), round(s["delivery"], 1),
                f"{s['ber']:.3e}", round(s["meets"], 1), round(s["ldpc_oh"], 1), round(s["arq_oh"], 2),
                (round(s["bits_per_payload"], 3) if np.isfinite(s["bits_per_payload"]) else "inf"),
            ])
    return dict(rows=rows, summary=summary, per_packet=per_packet, snr=snr_traj,
                adaptive_modes=adaptive_modes, source_info=source_info, policies=policies)


def controller_switching_thresholds(channel, target_ber, packet_bits, source_ratio, payload_bits,
                                    rician_k_db=6.0, step=BOUNDARY_SWEEP_STEP_DB):
    snrs = np.round(np.arange(0.0, 24.0 + 1e-9, step), 4)
    choice = []
    for s in snrs:
        k, m, mod, _ = select_digital_jscc_parameters(
            source_ratio=source_ratio, source_bits=payload_bits, encrypted_bits_count=packet_bits,
            snr_db=float(s), target_ber=target_ber, channel_type=channel, rician_k_db=rician_k_db,
            link_frame_bits=LINK_FRAME_BITS)
        choice.append((mod, k, m))
    switches = [(float(snrs[i]), choice[i - 1], choice[i]) for i in range(1, len(snrs)) if choice[i] != choice[i - 1]]
    return snrs, choice, switches


def evaluate_mode_codewords(mod, k, m, snr_db, channel, rician_k_db, n_cw, seed):
    """Measured BER/CWER of one mode on a shared realization, and its ARQ goodput."""
    rng = np.random.default_rng(seed)
    n = k + m
    info = rng.integers(0, 2, (int(n_cw), k)).astype(np.uint8)
    coded = ldpc_encode_blocks(info, k, m).ravel()
    n_sym = int(np.ceil(coded.size / bits_per_symbol(mod)))
    h, w = channel_realization(_crn_seed("BOUNDARY", seed), channel, rician_k_db,
                               length=int(np.ceil(n_cw * 648 / 1)))
    llrs, _ = transmit_bits_on_realization(coded, mod, snr_db, h, w)
    hard, _, _ = ldpc_min_sum_decode(llrs.reshape(-1, n), k, m)
    err = hard[:, :k] != info
    bit_err, cw_err = int(err.sum()), int(np.any(err, axis=1).sum())
    cwer = cw_err / n_cw
    n_cw_frame = int(np.ceil(LINK_FRAME_BITS / k))
    goodput = bits_per_symbol(mod) * k / n * (1.0 - cwer) ** n_cw_frame
    return dict(ber=bit_err / (n_cw * k), errors=bit_err, bits=n_cw * k, cwer=cwer, goodput=goodput,
                ber_upper=ber_upper_bound_95(bit_err, n_cw * k), symbols=n_sym)


def controller_boundary_experiment(orig, key_bytes, target_ber, image_index=0, sbox=None,
                                   channels=CONTROLLER_EVAL_CHANNELS, rician_k_db=6.0,
                                   offsets=BOUNDARY_OFFSETS_DB, n_cw=BOUNDARY_CODEWORDS):
    """Experiment 8B: measured reliability/efficiency of the two modes around every switch."""
    sample = _prepare_attack_sample(orig, CONTROLLER_EVAL_SIDE)
    data = sample.tobytes()
    src, sdet = jscc_source_encode(data, snr_db=0.0, target_ber=target_ber)
    packet_bits = (len(src) + PACKET_OVERHEAD_BYTES) * 8
    rows, records = [], []
    for channel in channels:
        _, _, switches = controller_switching_thresholds(
            channel, target_ber, packet_bits, sdet["Selected Source Ratio"], len(data) * 8, rician_k_db)
        for thr, lo, hi in switches:
            for d in offsets:
                snr = float(thr + d)
                if snr < 0.0 or snr > 24.0:
                    continue
                seed = _crn_seed(CONTROLLER_EVAL_SEED, channel, round(snr, 4))
                a = evaluate_mode_codewords(*lo, snr, channel, rician_k_db, n_cw, seed)
                b = evaluate_mode_codewords(*hi, snr, channel, rician_k_db, n_cw, seed)
                kc, mc, modc, _ = select_digital_jscc_parameters(
                    source_ratio=sdet["Selected Source Ratio"], source_bits=len(data) * 8,
                    encrypted_bits_count=packet_bits, snr_db=snr, target_ber=target_ber,
                    channel_type=channel, rician_k_db=rician_k_db, link_frame_bits=LINK_FRAME_BITS)
                cmode = (modc, kc, mc)
                cand = {lo: a, hi: b}
                if cmode not in cand:   # controller already moved to a third mode: measure it too
                    cand[cmode] = evaluate_mode_codewords(*cmode, snr, channel, rician_k_db, n_cw, seed)
                # measured best: highest ARQ goodput among modes whose measured BER meets the target;
                # if none does, the most robust candidate (lowest measured BER)
                feas = [mo for mo, r in cand.items() if r["ber"] <= target_ber]
                best = (max(feas, key=lambda mo: cand[mo]["goodput"]) if feas
                        else min(cand, key=lambda mo: cand[mo]["ber"]))
                c = cand[cmode]
                if cmode == best or (c["ber"] <= target_ber and c["goodput"] >= cand[best]["goodput"] - 1e-12):
                    outcome = "agree"
                elif c["ber"] > target_ber:
                    outcome = "aggressive"
                else:
                    outcome = "conservative"
                rec = dict(channel=channel, thr=thr, offset=d, lo=lo, hi=hi, a=a, b=b, best=best,
                           ctrl=cmode, outcome=outcome, agree=outcome == "agree",
                           ctrl_goodput=c["goodput"], best_goodput=cand[best]["goodput"], ctrl_ber=c["ber"])
                records.append(rec)
                rows.append([
                    channel, f"{_mode_label(*lo)} -> {_mode_label(*hi)}", thr, d,
                    f"{a['ber']:.2e}", f"{b['ber']:.2e}", round(a["goodput"], 3), round(b["goodput"], 3),
                    _mode_label(*best), _mode_label(*cmode), outcome,
                ])
            print(f"[Exp 8B] {channel} switch at {thr:.2f} dB: {_mode_label(*lo)} -> {_mode_label(*hi)}")
    return rows, records


def make_controller_trajectory_figure(res, channels=CONTROLLER_EVAL_CHANNELS):
    snr = res["snr"]
    t = np.arange(snr.size)
    fig, axes = plt.subplots(3, 1, figsize=(9.0, 8.0), sharex=True,
                             gridspec_kw=dict(height_ratios=[1.0, 1.0, 1.3]))
    axes[0].plot(t, snr, color=ABLATION_INK, linewidth=2, marker="o", markersize=3)
    axes[0].set_ylabel("SNR (dB)")
    axes[0].set_title("(a) SNR trajectory", fontsize=10, loc="left")
    for i, ch in enumerate(channels):
        eff = [bits_per_symbol(mod) * k / (k + m) for mod, k, m in res["adaptive_modes"][ch]]
        axes[1].step(t, eff, where="mid", color=ABLATION_PALETTE[i], linewidth=2,
                     label=CHANNEL_TABLE_NAMES.get(ch, ch))
    axes[1].set_ylabel("Selected rate\n(info bit/symbol)")
    axes[1].set_title("(b) Mode selected by the proposed controller", fontsize=10, loc="left")
    axes[1].legend(fontsize=8, frameon=False, loc="upper left")
    ch = channels[0]
    payload = res["source_info"]["Payload bytes"] * 8
    show = ["Adaptive (proposed)", "Oracle (best fixed per packet)"]
    fixed_rank = ["BPSK R=1/2", "QPSK R=2/3", "16QAM R=5/6"]
    styles = {"Adaptive (proposed)": dict(color=ABLATION_INK, linewidth=2.6),
              "Oracle (best fixed per packet)": dict(color="#9c9c9c", linewidth=1.8, linestyle="--")}
    for j, p in enumerate(fixed_rank):
        styles[p] = dict(color=ABLATION_PALETTE[j + 1], linewidth=1.6)
    for p in fixed_rank + show:
        st = res["per_packet"][(ch, p)]
        bits = np.cumsum([payload if s["ok"] else 0 for s in st])
        sym = np.cumsum([s["symbols"] for s in st])
        axes[2].plot(t, bits / sym, label=p, **styles[p])
    axes[2].set_ylabel("Cumulative spectral\nefficiency (bit/s/Hz)")
    axes[2].set_xlabel("Packet index")
    axes[2].set_title(f"(c) Cumulative spectral efficiency, {CHANNEL_TABLE_NAMES.get(ch, ch)} ",
                      fontsize=10, loc="left")
    axes[2].legend(fontsize=8, frameon=False, loc="upper left")
    for ax in axes:
        _style_axes(ax)
    fig.tight_layout()
    return fig


def make_controller_policy_bar_figure(res, channels=CONTROLLER_EVAL_CHANNELS):
    """Reliability-efficiency trade-off: delivery rate vs spectral efficiency of every policy."""
    fig, axes = plt.subplots(1, len(channels), figsize=(11.0, 4.6), sharey=True)
    axes = np.atleast_1d(axes)
    rate_markers = {"1/2": "o", "2/3": "s", "3/4": "^", "5/6": "D"}
    for ax, ch in zip(axes, channels):
        for p in res["policies"]:
            s_ = res["summary"][(ch, p)]
            if p.startswith("Adaptive"):
                ax.scatter(s_["delivery"], s_["se"], marker="*", s=260, color=ABLATION_INK, zorder=5,
                           label="Adaptive (proposed)")
                ax.annotate("Adaptive", (s_["delivery"], s_["se"]), xytext=(-58, -16),
                            textcoords="offset points", fontsize=8.5, color=ABLATION_INK)
                continue
            mod, rate = p.split()[0], p.split("R=")[1]
            ax.scatter(s_["delivery"], s_["se"], marker=rate_markers[rate], s=55,
                       color=ABLATION_PALETTE[JSCC_MODULATION_OPTIONS.index(mod)],
                       edgecolor="white", linewidth=1.0, zorder=3)
        o = res["summary"][(ch, "Oracle (best fixed per packet)")]
        ax.scatter(o["delivery"], o["se"], marker="P", s=90, color="#9c9c9c", zorder=4)
        ax.annotate("Oracle", (o["delivery"], o["se"]), xytext=(-46, 6),
                    textcoords="offset points", fontsize=8, color="#6b6b6b")
        ax.set_xlabel("Packet delivery rate (%)")
        ax.set_title(f"({'ab'[list(channels).index(ch)]}) {CHANNEL_TABLE_NAMES.get(ch, ch)}", fontsize=10)
        _style_axes(ax)
    axes[0].set_ylabel("Spectral efficiency (bit/s/Hz)")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="s", linestyle="", color=ABLATION_PALETTE[i], label=mod)
               for i, mod in enumerate(JSCC_MODULATION_OPTIONS)]
    handles += [Line2D([], [], marker=mk, linestyle="", color="#6b6b6b", label=f"R = {r}")
                for r, mk in rate_markers.items()]
    axes[0].legend(handles=handles, fontsize=7.5, frameon=False, loc="lower left", ncol=2)
    fig.tight_layout()
    return fig


def _unused_policy_bar_figure(res, channels=CONTROLLER_EVAL_CHANNELS):
    names = res["policies"] + ["Oracle (best fixed per packet)"]
    fig, axes = plt.subplots(1, len(channels), figsize=(11.0, 4.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, ch in zip(axes, channels):
        vals = [res["summary"][(ch, n)]["se"] for n in names]
        colors = [ABLATION_INK if n.startswith("Adaptive") else "#9c9c9c" if n.startswith("Oracle")
                  else ABLATION_PALETTE[JSCC_MODULATION_OPTIONS.index(n.split()[0])] for n in names]
        y = np.arange(len(names))
        ax.barh(y, vals, color=colors, height=0.75)
        for yi, v in zip(y, vals):
            ax.text(v + 0.03, yi, f"{v:.2f}", va="center", fontsize=7.5, color="#4d4d4d")
        ax.set_yticks(y)
        ax.set_yticklabels([n.replace(" (best fixed per packet)", "") for n in names], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("Spectral efficiency over trajectory (bit/s/Hz)")
        ax.set_title(f"({'ab'[list(channels).index(ch)]}) {CHANNEL_TABLE_NAMES.get(ch, ch)}", fontsize=10)
        _style_axes(ax)
        ax.grid(False, axis="y")
    fig.tight_layout()
    return fig


def make_controller_boundary_figure(records, target_ber, channels=CONTROLLER_EVAL_CHANNELS):
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3))
    for ci, ch in enumerate(channels):
        recs = [r for r in records if r["channel"] == ch]
        thrs = sorted(set(r["thr"] for r in recs))
        for thr in thrs:
            rr = sorted([r for r in recs if r["thr"] == thr], key=lambda r: r["offset"])
            off = [r["offset"] for r in rr]
            ber_ratio = [max(r["b"]["ber"], 0.5 / r["b"]["bits"]) / target_ber for r in rr]
            g_ratio = [r["b"]["goodput"] / max(r["a"]["goodput"], 1e-9) for r in rr]
            kw = dict(color=ABLATION_PALETTE[ci], alpha=0.75, linewidth=1.5, marker=_ABLATION_MARKERS[ci], markersize=5)
            axes[0].semilogy(off, ber_ratio, **kw)
            axes[1].plot(off, g_ratio, **kw)
        axes[0].plot([], [], color=ABLATION_PALETTE[ci], marker=_ABLATION_MARKERS[ci], label=CHANNEL_TABLE_NAMES.get(ch, ch))
    axes[0].axhline(1.0, color=ABLATION_INK, linestyle="--", linewidth=1)
    axes[0].text(1.02, 1.0, "target", transform=axes[0].get_yaxis_transform(), va="center", fontsize=8)
    axes[0].set_ylabel("BER of upper mode / target BER")
    axes[0].set_title("(a) Reliability of the upper mode around each switch", fontsize=10, loc="left")
    axes[1].axhline(1.0, color=ABLATION_INK, linestyle="--", linewidth=1)
    axes[1].set_ylabel("Goodput upper / goodput lower")
    axes[1].set_title("(b) Efficiency gain of the upper mode", fontsize=10, loc="left")
    for ax in axes:
        ax.axvline(0.0, color="#9c9c9c", linewidth=1)
        ax.set_xlabel("SNR offset from controller threshold (dB)")
        _style_axes(ax)
    axes[0].legend(fontsize=8, frameon=False, loc="upper right")
    fig.tight_layout()
    return fig


def format_controller_report(traj, boundary_rows, boundary_records):
    si = traj["source_info"]
    agree = sum(1 for r in boundary_records if r["agree"])
    cons = [r for r in boundary_records if r["outcome"] == "conservative"]
    aggr = [r for r in boundary_records if r["outcome"] == "aggressive"]
    src_lines = "\n".join(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}" for k, v in si.items())
    return f"""

==================================================
EXPERIMENT 8: ADAPTIVE-CONTROLLER EVALUATION
==================================================
8A: {len(traj['snr'])} packets over an SNR trajectory ({traj['snr'].min():.1f}-{traj['snr'].max():.1f} dB);
every policy sees IDENTICAL channel realizations (shared h and noise per packet/frame/attempt).
Spectral efficiency = delivered payload bits / channel symbols (all ARQ attempts), i.e. bit/s/Hz at Nyquist signalling.
Source / security overhead (common to all policies):
{src_lines}

{format_text_table(CONTROLLER_TRAJECTORY_HEADERS, traj['rows'])}

8B: switching-boundary test ({BOUNDARY_CODEWORDS} codewords per mode and point, identical realizations).
Measured best = highest ARQ goodput among the two modes whose measured BER meets the target.
Controller decisions agreeing with the measured best: {agree}/{len(boundary_records)}
Conservative decisions (target met, goodput left unused): {len(cons)}; aggressive decisions (measured BER above target): {len(aggr)}

{format_text_table(CONTROLLER_BOUNDARY_HEADERS, boundary_rows)}
"""


# ============================================================
# EXPERIMENT 9: REPRODUCIBILITY AND STATISTICAL DISPERSION
# ============================================================
# 9A Reproducibility manifest: software/library versions, platform, every
#    random seed and, for each experiment, the image source, the image
#    dimensions actually processed, the number of trials / repetitions and
#    the confidence-interval method.  Exported as JSON.
# 9B S-box statistics over independent keys.  The S-box is generated
#    deterministically from the key (no stochastic optimization), so its
#    variability is characterised over SBOX_STAT_KEYS independent random keys.
# 9C Security-metric dispersion over several public test images (scikit-image
#    data module) x independent keys: mean, SD, 95% CI, min, max.
# 9D 95% Clopper-Pearson intervals for every BER point of Experiments 1, 2, 4.
# ============================================================
SBOX_STAT_KEYS = 1000
SECURITY_DISPERSION_KEYS = 10
SECURITY_DISPERSION_SIDE = 256
SECURITY_DISPERSION_IMAGES = ("camera", "moon", "coins", "coffee", "chelsea")

REPRO_MANIFEST_HEADERS = ["Item", "Value"]
REPRO_EXPERIMENT_HEADERS = [
    "Experiment", "Image source", "Processed dimensions / data", "Trials / repetitions",
    "Random seed(s)", "Uncertainty reported",
]
SBOX_STAT_HEADERS = ["Metric", "N keys", "Mean", "SD", "95% CI of mean", "Min", "Median", "Max", "Reference"]
SECURITY_DISPERSION_HEADERS = ["Metric", "N runs", "Mean", "SD", "95% CI of mean", "Min", "Max", "Ideal"]
BER_CI_HEADERS = ["Experiment", "Case", "SNR (dB)", "Bit errors", "Bits", "BER", "95% CI (Clopper-Pearson)"]


def ber_ci_95(errors, total_bits):
    """Two-sided 95% Clopper-Pearson interval for a binomial error rate."""
    e, n = int(errors), int(total_bits)
    if n <= 0:
        return float("nan"), float("nan")
    lo = 0.0 if e == 0 else float(_beta_dist.ppf(0.025, e, n - e + 1))
    hi = 1.0 if e == n else float(_beta_dist.ppf(0.975, e + 1, n - e))
    return lo, hi


def _stats_row(name, values, reference="", ideal=None, fmt="{:.6f}"):
    x = np.asarray(values, dtype=np.float64)
    n, mean, sd, lo, hi = _attack_mean_ci95(x)
    f = lambda v: "N/A" if not np.isfinite(v) else fmt.format(v)
    row = [name, n, f(mean), f(sd), f"[{f(lo)}, {f(hi)}]", f(np.min(x)), ]
    if ideal is None:
        row += [f(np.median(x)), f(np.max(x)), reference]
    else:
        row += [f(np.max(x)), ideal]
    return row


def software_environment():
    """Exact versions of the interpreter and of every library used."""
    import platform
    import sys as _sys
    try:
        from importlib.metadata import version as _ver
    except Exception:          # pragma: no cover
        _ver = None
    rows = [["Code version", CODE_VERSION],
            ["Python", platform.python_version()],
            ["Platform", platform.platform()],
            ["Machine / processor", f"{platform.machine()} / {platform.processor() or 'n/a'}"],
            ["CPU cores", str(os.cpu_count())]]
    for pkg in ("numpy", "scipy", "scikit-image", "cryptography", "matplotlib", "pillow", "gradio", "nistrng"):
        try:
            v = _ver(pkg) if _ver else "unknown"
        except Exception:
            v = "not installed"
        rows.append([pkg, v])
    rows.append(["Reproducible mode", str(REPRODUCIBLE_MODE)])
    rows.append(["Master seed", str(MASTER_SEED)])
    return rows


def experiment_configuration(first_shape=None):
    """Per-experiment description of data, dimensions, repetitions, seeds and uncertainty."""
    shp = f"{first_shape[0]} x {first_shape[1]}" if first_shape is not None else "uploaded size"
    return [
        ["Main transmission", "Uploaded image(s), converted to 8-bit grayscale", shp,
         f"1 packet per image; <= {MAX_TRANSMISSION_ATTEMPTS} ARQ attempts per frame",
         f"Channel: SHA-256(master seed {MASTER_SEED} | image | frame | attempt)", "95% Clopper-Pearson bound on BER"],
        ["Exp. 1/2 (BER vs SNR, AWGN)", "Encrypted payload of first image", f"first {BER_EXPERIMENT_MAX_BITS:,} bits",
         f"{BER_EXPERIMENT_TRIALS} trials x {len(BER_EXPERIMENT_SNR_DB)} SNR points", "SHA-256(key | experiment | modulation | SNR | trial)",
         "95% Clopper-Pearson CI per point (Exp. 9D)"],
        ["Exp. 3 (source adaptation)", "First image + 3 derived images (2-level, 16-level, random)", shp,
         "Deterministic (exact bit accounting)", "Random image: SHA-256(key | SOURCE_ADAPTATION_HIGH_ENTROPY)", "Not stochastic"],
        ["Exp. 4 (AWGN/Rayleigh/Rician)", "Encrypted payload of first image", f"first {BER_EXPERIMENT_MAX_BITS:,} bits",
         f"{CHANNEL_EXPERIMENT_TRIALS} trials x {len(BER_EXPERIMENT_SNR_DB)} SNR points x 3 channels",
         "SHA-256(key | CHANNEL_BER_SWEEP | channel | SNR | trial)", "95% Clopper-Pearson CI per point (Exp. 9D)"],
        ["Exp. 5 (NIST SP 800-22)", "First image, re-encrypted with distinct nonces", f"{NIST_SEQUENCE_BITS:,}-bit sequence",
         "1 sequence, 15 tests", f"Nonces: SHA-256(master seed | NIST | round)", "p-values, alpha = 0.01"],
        ["Exp. 6 (attack battery)", "First image, centre crop", f"{ATTACK_SAMPLE_SIDE} x {ATTACK_SAMPLE_SIDE}",
         f"{ATTACK_TRIALS:,} independent trials", f"numpy default_rng({ATTACK_RANDOM_SEED})",
         "Mean, SD, 95% CI, percentiles; Wilson CI for rates"],
        ["Exp. 7 (ablation)", "First image, centre crop", f"{ABLATION_SAMPLE_SIDE} x {ABLATION_SAMPLE_SIDE}",
         f"{ABLATION_SECURITY_TRIALS} paired trials; link: {ABLATION_LINK_TRIALS} trials x {len(ABLATION_LINK_SNR_DB)} SNR points",
         f"default_rng({ABLATION_SEED}); channel: SHA-256(key | channel | SNR | trial)", "Means over trials"],
        ["Exp. 8 (controller)", "First image, centre crop", f"{CONTROLLER_EVAL_SIDE} x {CONTROLLER_EVAL_SIDE}",
         f"{CONTROLLER_EVAL_PACKETS} packets x 14 policies x 2 channels; boundary: {BOUNDARY_CODEWORDS} codewords/point",
         f"Trajectory and realizations: SHA-256({CONTROLLER_EVAL_SEED} | channel | packet | frame | attempt)",
         "Common random numbers; 95% bound on BER"],
        ["Exp. 9B (S-box statistics)", "No image", "256-entry S-boxes",
         f"{SBOX_STAT_KEYS:,} independent 128-bit keys", f"Keys: default_rng({MASTER_SEED})", "Mean, SD, 95% CI, min/median/max"],
        ["Exp. 9C (security dispersion)", "scikit-image data: " + ", ".join(SECURITY_DISPERSION_IMAGES),
         f"grayscale, resized to {SECURITY_DISPERSION_SIDE} x {SECURITY_DISPERSION_SIDE} (bicubic)",
         f"{len(SECURITY_DISPERSION_IMAGES)} images x {SECURITY_DISPERSION_KEYS} keys", f"Keys: default_rng({MASTER_SEED} + 1)",
         "Mean, SD, 95% CI, min/max"],
        ["Exp. 10A (baseline security comparison)", "scikit-image data: " + ", ".join(COMPARISON_IMAGES),
         f"grayscale, resized to {COMPARISON_SIDE} x {COMPARISON_SIDE} (bicubic)",
         f"{len(COMPARISON_METHODS)} methods x {len(COMPARISON_IMAGES)} images x {COMPARISON_TRIALS_PER_IMAGE} trials",
         f"Per image: SHA-256({COMPARISON_SEED} | SEC | image), identical for every method", "Means over 20 trials"],
        ["Exp. 10B (framework transmission comparison)", "Same five images, centre crop",
         f"{COMPARISON_LINK_SIDE} x {COMPARISON_LINK_SIDE}",
         f"{len(COMPARISON_LINK_SCHEMES)} frameworks x {len(COMPARISON_LINK_SNR_DB)} SNR points x 2 channels x 5 images",
         f"Realizations: SHA-256({COMPARISON_SEED} | LINK | channel | SNR | image | frame | attempt)",
         "Common random numbers; bit-exact delivery"],
        ["LDPC abstraction table", "Random codewords (BPSK, AWGN)", "n = 648, 4 rates", "3,000 codewords per point",
         "default_rng(2026)", "Zero-error points replaced by 95% upper bound"],
        ["Controller MI estimate / fading average", "Random bits", f"{_MI_ESTIMATION_SYMBOLS:,} symbols / {_FADING_SAMPLES:,} samples",
         "1 per (modulation, SNR, channel)", f"default_rng({_MI_ESTIMATION_SEED}) / default_rng({_FADING_SEED})", "Deterministic given seed"],
    ]


def save_reproducibility_manifest(env_rows, exp_rows, filename="reproducibility_manifest.json"):
    import json
    path = os.path.abspath(filename)
    manifest = {
        "environment": {k: v for k, v in env_rows},
        "experiments": [dict(zip(REPRO_EXPERIMENT_HEADERS, r)) for r in exp_rows],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return path


def sbox_statistics_over_keys(n_keys=SBOX_STAT_KEYS, seed=MASTER_SEED):
    """Experiment 9B: distribution of every S-box metric over independent random keys."""
    import time
    rng = np.random.default_rng(seed)
    keys = [rng.bytes(16) for _ in range(int(n_keys))]
    vals = {k: [] for k in ("nl", "nl_coord_min", "du", "lap", "sac_mean", "sac_dev", "bic", "bicnl_min",
                            "fp", "ofp", "bij", "t_ms")}
    vals["key_hex"] = [kb.hex() for kb in keys]
    for kb in keys:
        t0 = time.perf_counter()
        sb, _ = _affine_sbox_from_seed(derive_image_sbox_seed(kb, 0))
        vals["t_ms"].append((time.perf_counter() - t0) * 1000.0)
        sm = compute_sbox_metrics(sb)
        vals["nl"].append(sm["Nonlinearity"]); vals["nl_coord_min"].append(sm["Nonlinearity Coordinate Min"])
        vals["du"].append(sm["Differential Uniformity"]); vals["lap"].append(sm["LAP"])
        vals["sac_mean"].append(sm["SAC Mean"]); vals["sac_dev"].append(sm["SAC Max Deviation"])
        vals["bic"].append(sm["Bit Independence"]); vals["bicnl_min"].append(sm["BIC-NL Min"])
        vals["fp"].append(sm["Fixed Points"]); vals["ofp"].append(sm["Opposite Fixed Points"])
        vals["bij"].append(1.0 if sm["Bijective"] else 0.0)
    rows = [
        _stats_row("Nonlinearity (vectorial, min of 255 components)", vals["nl"], "AES: 112", fmt="{:.2f}"),
        _stats_row("Nonlinearity (coordinate functions, min)", vals["nl_coord_min"], "AES: 112", fmt="{:.2f}"),
        _stats_row("Differential uniformity", vals["du"], "AES: 4", fmt="{:.2f}"),
        _stats_row("Linear approximation probability", vals["lap"], "AES: 0.0625", fmt="{:.4f}"),
        _stats_row("SAC mean", vals["sac_mean"], "AES: 0.5049", fmt="{:.4f}"),
        _stats_row("SAC max |deviation from 0.5|", vals["sac_dev"], "AES: 0.0625", fmt="{:.4f}"),
        _stats_row("BIC-SAC (1 - max |corr|)", vals["bic"], "AES: 0.8659", fmt="{:.4f}"),
        _stats_row("BIC-NL (min)", vals["bicnl_min"], "AES: 112", fmt="{:.2f}"),
        _stats_row("Fixed points", vals["fp"], "AES: 0", fmt="{:.3f}"),
        _stats_row("Opposite fixed points", vals["ofp"], "AES: 0", fmt="{:.3f}"),
        _stats_row("Bijective (fraction)", vals["bij"], "Required: 1", fmt="{:.3f}"),
        _stats_row("Generation time (ms)", vals["t_ms"], "Python reference", fmt="{:.2f}"),
    ]
    return rows, vals


def load_standard_test_image(name, side=SECURITY_DISPERSION_SIDE):
    from skimage import data as _skdata
    im = getattr(_skdata, name)()
    pil = Image.fromarray(im).convert("L").resize((int(side), int(side)), Image.BICUBIC)
    return np.asarray(pil, dtype=np.uint8)


def security_dispersion_experiment(n_keys=SECURITY_DISPERSION_KEYS, images=SECURITY_DISPERSION_IMAGES,
                                   side=SECURITY_DISPERSION_SIDE, seed=MASTER_SEED + 1):
    """Experiment 9C: dispersion of image-security metrics over test images x independent keys."""
    rng = np.random.default_rng(seed)
    keys = [rng.bytes(16) for _ in range(int(n_keys))]
    acc = {k: [] for k in ("ent", "ch", "cv", "cd", "chi", "npcr", "uaci", "knpcr", "kuaci")}
    acc["runs"] = []
    per_image = []
    for name in images:
        img = load_standard_test_image(name, side)
        loc = {k: [] for k in acc}
        for kb in keys:
            sb = derive_image_sbox(kb, 0)
            enc = encrypt_raw_image_for_security_metrics(img, kb, 0, sbox=sb)
            corr = adjacent_pixel_correlations(enc)
            d = differential_plaintext_sensitivity(img, kb, 0, sbox=sb)
            ks = key_sensitivity_metrics(img, kb, 0, sbox=sb)
            run = {"image": name, "key_hex": kb.hex()}
            for k, v in (("ent", entropy(enc)), ("ch", corr["Horizontal"]), ("cv", corr["Vertical"]),
                         ("cd", corr["Diagonal"]), ("chi", histogram_uniformity_metrics(enc)["Chi-Square"]),
                         ("npcr", d["NPCR"]), ("uaci", d["UACI"]), ("knpcr", ks["NPCR"]), ("kuaci", ks["UACI"])):
                acc[k].append(float(v)); loc[k].append(float(v)); run[k] = float(v)
            acc["runs"].append(run)
        per_image.append([name, f"{entropy(img):.4f}",
                          f"{np.mean(loc['ent']):.4f} ± {np.std(loc['ent'], ddof=1):.4f}",
                          f"{np.mean(loc['npcr']):.4f} ± {np.std(loc['npcr'], ddof=1):.4f}",
                          f"{np.mean(loc['uaci']):.4f} ± {np.std(loc['uaci'], ddof=1):.4f}",
                          f"{np.mean(loc['chi']):.1f} ± {np.std(loc['chi'], ddof=1):.1f}"])
        print(f"[Exp 9C] {name} done")
    rows = [
        _stats_row("Cipher entropy (bit/pixel)", acc["ent"], ideal="8", fmt="{:.4f}"),
        _stats_row("Correlation, horizontal", acc["ch"], ideal="0", fmt="{:.5f}"),
        _stats_row("Correlation, vertical", acc["cv"], ideal="0", fmt="{:.5f}"),
        _stats_row("Correlation, diagonal", acc["cd"], ideal="0", fmt="{:.5f}"),
        _stats_row("Histogram chi-square", acc["chi"], ideal="< 293.25 (alpha = 0.05)", fmt="{:.2f}"),
        _stats_row("Differential NPCR (%)", acc["npcr"], ideal="99.6094", fmt="{:.4f}"),
        _stats_row("Differential UACI (%)", acc["uaci"], ideal="33.4635", fmt="{:.4f}"),
        _stats_row("Key-sensitivity NPCR (%)", acc["knpcr"], ideal="99.6094", fmt="{:.4f}"),
        _stats_row("Key-sensitivity UACI (%)", acc["kuaci"], ideal="33.4635", fmt="{:.4f}"),
    ]
    return rows, per_image, acc


def ber_ci_rows(experiment, snr_values, results, bits_per_point, cases):
    """95% Clopper-Pearson intervals; errors recovered exactly from mean BER x bits."""
    rows = []
    for case in cases:
        for i, snr in enumerate(snr_values):
            ber = float(results[case][i])
            errs = int(round(ber * bits_per_point))
            lo, hi = ber_ci_95(errs, bits_per_point)
            rows.append([experiment, CHANNEL_TABLE_NAMES.get(case, case), f"{float(snr):.1f}", errs,
                         int(bits_per_point), f"{ber:.3e}", f"[{lo:.2e}, {hi:.2e}]"])
    return rows


def make_sbox_statistics_figure(vals):
    fig, axes = plt.subplots(1, 4, figsize=(12.0, 3.2))
    items = [("sac_dev", "SAC max |deviation|"), ("bic", "BIC-SAC"),
             ("fp", "Fixed points"), ("ofp", "Opposite fixed points")]
    for ax, (k, label) in zip(axes, items):
        x = np.asarray(vals[k], dtype=float)
        if k in ("fp", "ofp"):
            bins = np.arange(-0.5, max(x.max(), 3) + 1.5, 1.0)
        else:
            bins = 20
        ax.hist(x, bins=bins, color=ABLATION_PALETTE[0], edgecolor="white", linewidth=1.0)
        ax.axvline(np.mean(x), color=ABLATION_INK, linestyle="--", linewidth=1.2)
        ax.set_title(label, fontsize=10)
        ax.set_xlabel(f"mean = {np.mean(x):.3f}, SD = {np.std(x, ddof=1):.3f}", fontsize=8)
        _style_axes(ax)
    axes[0].set_ylabel(f"Number of keys (of {len(vals['bic'])})")
    fig.tight_layout()
    return fig


def format_reproducibility_report(env_rows, exp_rows, sbox_rows, disp_rows, per_image, ci_rows, manifest_path):
    return f"""

==================================================
EXPERIMENT 9: REPRODUCIBILITY AND STATISTICAL DISPERSION
==================================================
--- 9A SOFTWARE ENVIRONMENT ---
{format_text_table(REPRO_MANIFEST_HEADERS, env_rows)}

--- 9A EXPERIMENT CONFIGURATION ---
{format_text_table(REPRO_EXPERIMENT_HEADERS, exp_rows)}
Manifest (JSON): {manifest_path}

--- 9B S-BOX METRICS OVER {SBOX_STAT_KEYS:,} INDEPENDENT KEYS ---
{format_text_table(SBOX_STAT_HEADERS, sbox_rows)}

--- 9C SECURITY METRICS OVER {len(SECURITY_DISPERSION_IMAGES)} IMAGES x {SECURITY_DISPERSION_KEYS} KEYS ({SECURITY_DISPERSION_SIDE} x {SECURITY_DISPERSION_SIDE}) ---
{format_text_table(SECURITY_DISPERSION_HEADERS, disp_rows)}

Per image (mean ± SD over keys):
{format_text_table(["Image", "Plain entropy", "Cipher entropy", "NPCR (%)", "UACI (%)", "Chi-square"], per_image)}

--- 9D 95% CLOPPER-PEARSON INTERVALS FOR BER POINTS ---
{format_text_table(BER_CI_HEADERS, ci_rows)}
"""


# ============================================================
# REPRODUCIBILITY ARTIFACT (machine-readable release package)
# ============================================================
# export_reproducibility_artifact() writes, into one folder and one ZIP file:
#   README.md, config.json (every parameter and seed), environment.json,
#   requirements.txt, source code, derived S-boxes with their construction
#   parameters, LDPC base/parity-check matrices and decoder settings,
#   controller decision tables and switching thresholds, image identifiers
#   and preprocessing, raw BER arrays (errors, bits, BER, 95% CI), per-image
#   and per-run security metrics, and a SHA-256 checksum list.
# IMPORTANT: generate the artifact only with a PUBLIC TEST KEY.  The S-boxes
# and key-dependent results it contains are derived from the key used.
# ============================================================
import json as _json
import zipfile as _zipfile
import shutil as _shutil


# ============================================================
# EXPERIMENT 10: MATCHED HEAD-TO-HEAD COMPARISON WITH BASELINES
# ============================================================
# All methods are run in THIS code on the same images, the same preprocessing
# (grayscale, bicubic resize), the same attack model, the same channel
# realizations (common random numbers), the same IEEE 802.11n LDPC decoder and
# the same metric functions.  The baselines re-implement the three dominant
# constructions of recent chaos-based dynamic-S-box image ciphers:
#   B1  chaotic-sorting S-box + forward chained diffusion       (logistic map)
#   B2  2D-LSCM S-box + chaotic permutation + forward/backward   (2D-LSCM)
#       chained diffusion
#   B3  static AES S-box + chaotic XOR keystream (no feedback)  (logistic map)
# Each baseline derives its chaotic initial conditions from SHA-256(key), as is
# common practice, and is deterministic (no per-message nonce, no authentication).
COMPARISON_IMAGES = ("camera", "moon", "coins", "coffee", "chelsea")
COMPARISON_SIDE = 256                # security comparison image size
COMPARISON_TRIALS_PER_IMAGE = 4      # random one-pixel / one-bit trials per image
COMPARISON_LINK_SIDE = 64            # transmission comparison image size (centre crop)
COMPARISON_LINK_SNR_DB = np.arange(0.0, 24.0 + 1e-12, 2.0)
COMPARISON_LINK_CHANNELS = ("AWGN", "RAYLEIGH")
COMPARISON_SEED = MASTER_SEED + 10

COMPARISON_METHODS = (
    "Proposed CACCM",
    "B1 Chaotic-sorting S-box + forward diffusion",
    "B2 2D-LSCM S-box + permutation + bidirectional diffusion",
    "B3 Static AES S-box + chaotic XOR",
)
COMPARISON_SECURITY_HEADERS = [
    "Method", "S-box NL", "S-box DU", "S-box LAP", "Diff. NPCR (%)", "Diff. UACI (%)",
    "Key NPCR (%)", "Key UACI (%)", "Re-encryption NPCR (%)", "Entropy", "Max |corr|",
    "Chi-square", "Error propagation (%)", "Tamper detection (%)", "Enc. time (ms)",
]
COMPARISON_LINK_SCHEMES = (
    ("F1 B2 cipher, fixed QPSK R=1/2, no ARQ", "B2", "QPSK", 324, 324, False),
    ("F2 B2 cipher, fixed 16QAM R=3/4, no ARQ", "B2", "16QAM", 486, 162, False),
    ("F3 B2 cipher, fixed QPSK R=1/2, CRC+ARQ", "B2", "QPSK", 324, 324, True),
    ("Proposed CACCM (adaptive + ARQ + HMAC)", "P", None, None, None, True),
)
COMPARISON_LINK_HEADERS = [
    "Channel", "Framework", "Exact recovery (%)", "Mean SSIM", "Mean PSNR (dB, capped 100)",
    "Delivered SE (bits/sym)", "Min SNR exact (dB)", "Undetected corrupted images (%)",
]

_AES_SBOX = None


def _aes_sbox():
    """Standard AES S-box: S(x) = A * x^-1 + 0x63 over GF(2^8)."""
    global _AES_SBOX
    if _AES_SBOX is None:
        inv = _build_gf256_inverse()
        out = np.zeros(256, dtype=np.uint8)
        for x in range(256):
            b = int(inv[x])
            s = b
            for i in range(1, 5):
                s ^= ((b << i) | (b >> (8 - i))) & 0xFF
            out[x] = s ^ 0x63
        _AES_SBOX = out
    return _AES_SBOX


def _baseline_key_floats(key_bytes, label, n):
    """n key-derived floats in (0.05, 0.95) from SHA-256(label|key)."""
    d = hashlib.sha256(b"BASELINE|" + label.encode() + b"|" + key_bytes).digest()
    return [0.05 + 0.90 * int.from_bytes(d[4 * i:4 * i + 4], "big") / 2 ** 32 for i in range(n)]


def _logistic_bytes(x0, r, n, transient=1000):
    seq = _logistic_map_sequence(x0, r, size=n, transient=transient)
    return seq, (np.floor(seq * 1e14) % 256).astype(np.uint8)


def _lscm_sequence(x0, y0, theta, n, transient=1000):
    """2D logistic-sine coupling map (2D-LSCM)."""
    x, y = float(x0), float(y0)
    xs = np.empty(n)
    ys = np.empty(n)
    for t in range(transient + n):
        x = np.sin(np.pi * (4 * theta * x * (1 - x) + (1 - theta) * np.sin(np.pi * y)))
        y = np.sin(np.pi * (4 * theta * y * (1 - y) + (1 - theta) * np.sin(np.pi * x)))
        if t >= transient:
            xs[t - transient] = x
            ys[t - transient] = y
    return xs, ys


_BASELINE_CACHE = {}


def baseline_parameters(method, key_bytes, n):
    """S-box, keystream, permutation and IV of a baseline for an n-pixel image."""
    ck = (method, key_bytes, n)
    if ck in _BASELINE_CACHE:
        return _BASELINE_CACHE[ck]
    if method == "B1":
        x0, rr, x1, _ = _baseline_key_floats(key_bytes, "B1", 4)
        s_seq, _ = _logistic_bytes(x0, 3.99 + 0.0099 * rr, 256)
        sbox = np.argsort(s_seq, kind="stable").astype(np.uint8)
        _, ks = _logistic_bytes(x1, 3.99 + 0.0099 * rr, n)
        p = dict(sbox=sbox, ks=ks, perm=None, iv=int(ks[0] ^ 0xA5))
    elif method == "B2":
        x0, y0, th, x1 = _baseline_key_floats(key_bytes, "B2", 4)
        sx, _ = _lscm_sequence(x0, y0, 0.5 + 0.49 * th, 256)
        sbox = np.argsort(sx, kind="stable").astype(np.uint8)
        px, py = _lscm_sequence(x1, y0, 0.5 + 0.49 * th, n)
        perm = np.argsort(px, kind="stable")
        ks = (np.floor(np.abs(py) * 1e14) % 256).astype(np.uint8)
        p = dict(sbox=sbox, ks=ks, perm=perm, iv=int(ks[-1]))
    elif method == "B3":
        x0, rr, _, _ = _baseline_key_floats(key_bytes, "B3", 4)
        _, ks = _logistic_bytes(x0, 3.99 + 0.0099 * rr, n)
        p = dict(sbox=_aes_sbox(), ks=ks, perm=None, iv=0)
    else:
        raise ValueError(method)
    p["inv"] = np.argsort(p["sbox"]).astype(np.uint8)
    _BASELINE_CACHE[ck] = p
    return p


def baseline_encrypt(data, key_bytes, method):
    p = baseline_parameters(method, key_bytes, len(data))
    x = np.frombuffer(bytes(data), dtype=np.uint8).copy()
    S, ks = p["sbox"], p["ks"].tolist()
    if method == "B3":
        return (S[x] ^ p["ks"]).tobytes()
    if p["perm"] is not None:
        x = x[p["perm"]]
    x = x.tolist()
    Sl = S.tolist()
    prev = p["iv"]
    out = [0] * len(x)
    if method == "B1":                    # c_i = S[p_i XOR k_i] XOR c_{i-1}
        for i, v in enumerate(x):
            prev = Sl[v ^ ks[i]] ^ prev
            out[i] = prev
        return bytes(out)
    for i, v in enumerate(x):             # B2 forward: c_i = S[p_i] XOR k_i XOR c_{i-1}
        prev = Sl[v] ^ ks[i] ^ prev
        out[i] = prev
    n = len(out)
    prev = p["iv"] ^ 0x5A
    for j in range(n - 1, -1, -1):        # B2 backward: d_i = S[c_i XOR d_{i+1}]
        prev = Sl[out[j] ^ prev]
        out[j] = prev
    return bytes(out)


def baseline_decrypt(data, key_bytes, method):
    p = baseline_parameters(method, key_bytes, len(data))
    c = np.frombuffer(bytes(data), dtype=np.uint8)
    inv = p["inv"]
    if method == "B3":
        return inv[c ^ p["ks"]].tobytes()
    ks, Il, c = p["ks"].tolist(), inv.tolist(), c.tolist()
    n = len(c)
    if method == "B1":
        out = [0] * n
        prev = p["iv"]
        for i in range(n):
            out[i] = Il[c[i] ^ prev] ^ ks[i]
            prev = c[i]
        return bytes(out)
    mid = [0] * n
    nxt = p["iv"] ^ 0x5A
    for j in range(n - 1, -1, -1):
        mid[j] = Il[c[j]] ^ nxt
        nxt = c[j]
    x = [0] * n
    prev = p["iv"]
    for i in range(n):
        x[i] = Il[mid[i] ^ ks[i] ^ prev]
        prev = mid[i]
    x = np.asarray(x, dtype=np.uint8)
    out = np.empty(n, dtype=np.uint8)
    out[p["perm"]] = x
    return out.tobytes()


def _method_code(name):
    return "P" if name.startswith("Proposed") else name[:2]


def _comparison_cipher(method, key_bytes, image_index, n):
    """Returns (encrypt(raw, nonce), decrypt(cipher, nonce), sbox) for one method."""
    if method == "P":
        sbox = derive_image_sbox(key_bytes, image_index)
        base = f"comparison|image={image_index}|len={n}".encode()

        def enc(raw, nonce):
            return sbox_encrypt(raw, sbox, key_bytes, context=_context_with_message_nonce(base, nonce))

        def dec(c, nonce):
            return sbox_decrypt(c, sbox, key_bytes, context=_context_with_message_nonce(base, nonce))
        return enc, dec, sbox
    sbox = baseline_parameters(method, key_bytes, n)["sbox"]
    return (lambda raw, nonce: baseline_encrypt(raw, key_bytes, method),
            lambda c, nonce: baseline_decrypt(c, key_bytes, method), sbox)


def comparison_security_experiment(key_bytes, images=COMPARISON_IMAGES, side=COMPARISON_SIDE,
                                   trials=COMPARISON_TRIALS_PER_IMAGE, seed=COMPARISON_SEED):
    """
    Experiment 10A: proposed cipher vs B1-B3 under one attack model:
    chosen-plaintext differential (random one-pixel change), one-bit key change,
    re-encryption of the same image (replay / known-plaintext distinguishability),
    ciphertext-only statistics, one-bit ciphertext error, one-bit tampering.
    Every method sees the same images, perturbations and key flips.
    """
    import time
    imgs = [load_standard_test_image(nm, side) for nm in images]
    per_trial = []
    rows, raw = [], {}
    for name in COMPARISON_METHODS:
        mc = _method_code(name)
        acc = {k: [] for k in ("d_npcr", "d_uaci", "k_npcr", "k_uaci", "r_npcr", "ent", "corr",
                               "chi", "prop", "tamper", "t_ms", "nl", "du", "lap")}
        for ii, img in enumerate(imgs):
            gen = np.random.default_rng(_crn_seed(seed, "SEC", ii))   # identical draws per method
            raw_b = img.tobytes()
            n = len(raw_b)
            enc, dec, sbox = _comparison_cipher(mc, key_bytes, ii, n)
            m = compute_sbox_metrics(sbox)
            acc["nl"].append(m["Nonlinearity"]); acc["du"].append(m["Differential Uniformity"])
            acc["lap"].append(m["LAP"])
            for t in range(int(trials)):
                nonce1, nonce2 = _rng_nonce(gen), _rng_nonce(gen)
                t0 = time.perf_counter()
                c1 = enc(raw_b, nonce1)
                acc["t_ms"].append((time.perf_counter() - t0) * 1000.0)
                C1 = np.frombuffer(c1, dtype=np.uint8).reshape(img.shape)
                p2, _, _ = _random_one_pixel_perturbation(img, gen)
                C2 = np.frombuffer(enc(p2.tobytes(), nonce1), dtype=np.uint8).reshape(img.shape)
                k2, _ = _random_one_bit_changed_key(key_bytes, gen)
                enc_k, _, _ = _comparison_cipher(mc, k2, ii, n)
                CK = np.frombuffer(enc_k(raw_b, nonce1), dtype=np.uint8).reshape(img.shape)
                CR = np.frombuffer(enc(raw_b, nonce2), dtype=np.uint8).reshape(img.shape)
                vals = dict(d_npcr=npcr(C1, C2), d_uaci=uaci(C1, C2), k_npcr=npcr(C1, CK),
                            k_uaci=uaci(C1, CK), r_npcr=npcr(C1, CR), ent=entropy(C1),
                            corr=max(abs(v) for v in adjacent_pixel_correlations(C1).values()),
                            chi=histogram_uniformity_metrics(C1)["Chi-Square"])
                bad = bytearray(c1)
                pos = int(gen.integers(0, n))
                bad[pos] ^= 1 << int(gen.integers(0, 8))
                rec = np.frombuffer(dec(bytes(bad), nonce1), dtype=np.uint8)
                vals["prop"] = float(np.mean(rec != img.ravel()) * 100.0)
                if mc == "P":     # encrypt-then-MAC packet; flip one ciphertext bit
                    base = f"comparison|image={ii}|len={n}".encode()
                    pkt, _ = secure_encrypt_packet(raw_b, derive_image_sbox(key_bytes, ii), key_bytes,
                                                   base_context=base, nonce=nonce1)
                    pk = bytearray(pkt)
                    pk[MESSAGE_NONCE_BYTES + pos] ^= 1
                    try:
                        secure_decrypt_packet(bytes(pk), derive_image_sbox(key_bytes, ii), key_bytes,
                                              base_context=base)
                        detected = 0.0
                    except PacketAuthenticationError:
                        detected = 100.0
                else:             # no authentication: a modified image is always accepted
                    detected = 0.0
                vals["tamper"] = detected
                for k_, v_ in vals.items():
                    acc[k_].append(float(v_))
                per_trial.append([name, images[ii], t] + [round(float(vals[k_]), 6) for k_ in
                                 ("d_npcr", "d_uaci", "k_npcr", "k_uaci", "r_npcr", "ent", "corr",
                                  "chi", "prop", "tamper")])
        v = {k: float(np.mean(x)) for k, x in acc.items()}
        v["sd"] = {k: float(np.std(x, ddof=1)) if len(x) > 1 else 0.0 for k, x in acc.items()}
        raw[name] = v
        rows.append([name, round(v["nl"], 1), round(v["du"], 1), round(v["lap"], 4),
                     round(v["d_npcr"], 4), round(v["d_uaci"], 4), round(v["k_npcr"], 4),
                     round(v["k_uaci"], 4), round(v["r_npcr"], 4), round(v["ent"], 4),
                     round(v["corr"], 4), round(v["chi"], 1), round(v["prop"], 3),
                     round(v["tamper"], 1), round(v["t_ms"], 1)])
    return rows, raw, per_trial


def _transmit_frames_once(packet, k, m, modulation, snr_db, channel_type, rician_k_db, seed_base):
    """No-ARQ link: 1024-B frames + CRC-32 coded and sent once; errors are kept."""
    out, symbols = [], 0
    for f, i in enumerate(range(0, len(packet), LINK_SEGMENT_BYTES)):
        seg = packet[i:i + LINK_SEGMENT_BYTES]
        frame = seg + zlib.crc32(seg).to_bytes(LINK_CRC_BYTES, "big")
        fbits = bytes_to_bits(frame)
        coded, flen, _, _, _ = ldpc_encode_bits(fbits, k=k, m=m)
        h, w = channel_realization(_crn_seed(seed_base, f, 0), channel_type, rician_k_db)
        llrs, nsym = transmit_bits_on_realization(coded, modulation, snr_db, h, w)
        symbols += nsym
        dec, _ = ldpc_decode_llrs(llrs, flen, k=k, m=m)
        out.append(bits_to_bytes(dec)[:len(seg)])
    return b"".join(out), symbols


def comparison_link_experiment(key_bytes, target_ber, images=COMPARISON_IMAGES, side=COMPARISON_LINK_SIDE,
                               snr_values=COMPARISON_LINK_SNR_DB, channels=COMPARISON_LINK_CHANNELS,
                               rician_k_db=6.0, seed=COMPARISON_SEED):
    """
    Experiment 10B: secure-transmission frameworks on identical channel
    realizations.  F1/F2 = encrypt-then-transmit with fixed coding/modulation and
    no ARQ (the usual secure image-transmission setting); F3 = same cipher with the
    proposed CRC + selective-repeat ARQ link but no adaptation; Proposed = full
    CACCM.  A received image counts as delivered only if it is bit-exact.
    """
    imgs = [_prepare_attack_sample(load_standard_test_image(nm, 256), side) for nm in images]
    curves, details = {}, {}
    for channel in channels:
        for snr in snr_values:
            for sname, cipher, mod, k, m, arq in COMPARISON_LINK_SCHEMES:
                ex, ss, ps, se, und = [], [], [], [], []
                for ii, img in enumerate(imgs):
                    data = img.tobytes()
                    seed_base = _crn_seed(seed, "LINK", channel, float(snr), ii)
                    if cipher == "P":
                        sbox = derive_image_sbox(key_bytes, ii)
                        src, det = jscc_source_encode(data, snr_db=float(snr), target_ber=target_ber)
                        base = f"comparison-link|image={ii}|source_len={len(src)}".encode()
                        pkt, _ = secure_encrypt_packet(src, sbox, key_bytes, base_context=base,
                                                       nonce=_security_test_nonce(ii, "COMPARISON-LINK"))
                        k, m, mod, _ = select_digital_jscc_parameters(
                            source_ratio=det["Selected Source Ratio"], source_bits=len(data) * 8,
                            encrypted_bits_count=len(pkt) * 8, snr_db=float(snr), target_ber=target_ber,
                            channel_type=channel, rician_k_db=rician_k_db, link_frame_bits=LINK_FRAME_BITS)
                        st = transmit_packet_crn(pkt, k, m, mod, float(snr), channel, rician_k_db, seed_base)
                        rec = None
                        if st["delivered"] is not None:
                            try:
                                pt, _ = secure_decrypt_packet(st["delivered"], sbox, key_bytes, base_context=base)
                                rec = jscc_source_decode(pt)
                            except Exception:
                                rec = None
                        nsym, accepted_wrong = st["symbols"], False
                    else:
                        c = baseline_encrypt(data, key_bytes, cipher)
                        if arq:
                            st = transmit_packet_crn(c, k, m, mod, float(snr), channel, rician_k_db, seed_base)
                            rx, nsym = st["delivered"], st["symbols"]
                        else:
                            rx, nsym = _transmit_frames_once(c, k, m, mod, float(snr), channel,
                                                             rician_k_db, seed_base)
                        rec = baseline_decrypt(rx, key_bytes, cipher) if rx is not None else None
                        accepted_wrong = rec is not None and rec != data   # no MAC: corruption goes unnoticed
                    if rec is not None and len(rec) == len(data):
                        r_img = np.frombuffer(rec, dtype=np.uint8).reshape(img.shape)
                    else:      # lost packet: receiver has nothing (mid-grey frame)
                        r_img = np.full(img.shape, 128, dtype=np.uint8)
                    exact = rec == data
                    ex.append(1.0 if exact else 0.0)
                    ss.append(1.0 if exact else float(ssim_score(img, r_img)))
                    ps.append(100.0 if exact else min(100.0, float(psnr(img, r_img))))
                    se.append(len(data) * 8 / nsym if exact else 0.0)
                    und.append(1.0 if accepted_wrong else 0.0)
                key_ = (channel, sname)
                curves.setdefault(key_, []).append(dict(
                    snr=float(snr), exact=float(np.mean(ex)), ssim=float(np.mean(ss)),
                    psnr=float(np.mean(ps)), se=float(np.mean(se)), undetected=float(np.mean(und))))
    rows = []
    for (channel, sname), pts in curves.items():
        exact_snrs = [p["snr"] for p in pts if p["exact"] >= 1.0]
        rows.append([
            channel, sname, round(100.0 * float(np.mean([p["exact"] for p in pts])), 1),
            round(float(np.mean([p["ssim"] for p in pts])), 4),
            round(float(np.mean([p["psnr"] for p in pts])), 2),
            round(float(np.mean([p["se"] for p in pts])), 4),
            min(exact_snrs) if exact_snrs else "none",
            round(100.0 * float(np.mean([p["undetected"] for p in pts])), 1),
        ])
    return np.asarray(snr_values, dtype=np.float64), curves, rows


def make_comparison_link_figure(snr_values, curves, channels=COMPARISON_LINK_CHANNELS):
    """Delivered spectral efficiency vs SNR, one panel per channel (stacked, full width)."""
    names = [s[0] for s in COMPARISON_LINK_SCHEMES]
    fig, axes = plt.subplots(len(channels), 1, figsize=(7.0, 3.0 * len(channels)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, ch, tag in zip(axes, channels, "abcdef"):
        for j, nm in enumerate(names):
            pts = curves[(ch, nm)]
            prop = nm.startswith("Proposed")
            ax.plot([p["snr"] for p in pts], [p["se"] for p in pts],
                    color=ABLATION_INK if prop else ABLATION_PALETTE[j],
                    lw=2.6 if prop else 1.8, marker=_ABLATION_MARKERS[j], ms=7,
                    markeredgecolor="white", markeredgewidth=0.8, label=nm, zorder=3 if prop else 2)
        _style_axes(ax)
        ax.set_ylabel("Delivered SE (bits/symbol)", fontsize=10)
        ax.set_title(f"({tag}) {CHANNEL_TABLE_NAMES.get(ch, ch)} channel", fontsize=10, loc="left")
        ax.tick_params(labelsize=10)
    axes[-1].set_xlabel("SNR (dB)", fontsize=10)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=10, frameon=False, loc="lower center", ncol=2)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    return fig


def format_comparison_report(sec_rows, link_rows):
    out = ["", "=" * 70, "EXPERIMENT 10: MATCHED COMPARISON WITH RECENT-METHOD BASELINES", "=" * 70,
           f"Images: {', '.join(COMPARISON_IMAGES)} (skimage), grayscale, bicubic {COMPARISON_SIDE}x{COMPARISON_SIDE}; "
           f"{COMPARISON_TRIALS_PER_IMAGE} trials/image; identical perturbations, key flips and nonces for all methods.",
           "", "10A Security comparison", format_text_table(COMPARISON_SECURITY_HEADERS, sec_rows),
           "", f"10B Transmission comparison ({COMPARISON_LINK_SIDE}x{COMPARISON_LINK_SIDE} centre crops, "
           f"SNR {COMPARISON_LINK_SNR_DB[0]:.0f}-{COMPARISON_LINK_SNR_DB[-1]:.0f} dB, common random numbers)",
           format_text_table(COMPARISON_LINK_HEADERS, link_rows)]
    return "\n".join(out)



# ============================================================
# EXPERIMENT 11: GENERALIZATION OVER A DIVERSE IMAGE SET
# ============================================================
# Evaluates, image by image, whether the SAME cryptographic parameters and the
# SAME controller rule remain effective across sizes, colour/grayscale, textures
# and content types.  Colour images are processed natively: the RGB planes are
# interleaved into one byte stream, encrypted as one packet, and every metric is
# reported per channel (the worst channel is kept in the summary).
#
# Dataset: if GENERALIZATION_DATASET_DIR (or the app's "Dataset folder" field)
# points to a folder, every image in it (and its subfolders) is used at its
# native size, e.g. the Kodak set (24 colour, 768 x 512) and the USC-SIPI
# "Miscellaneous" volume (gray/colour, 256/512/1024).  Without a folder, a
# built-in set of 16 scikit-image test images is used at three sizes.
GENERALIZATION_DATASET_DIR = os.environ.get("JSCC_DATASET_DIR", "")
GENERALIZATION_BUILTIN = (
    # (scikit-image name, content type)
    ("camera", "natural scene"), ("moon", "smooth natural"), ("coins", "objects"),
    ("text", "document/text"), ("clock", "natural scene"), ("grass", "texture"),
    ("gravel", "texture"), ("brick", "texture"), ("checkerboard", "synthetic"),
    ("astronaut", "portrait (colour)"), ("coffee", "objects (colour)"), ("chelsea", "animal (colour)"),
    ("rocket", "outdoor (colour)"), ("immunohistochemistry", "microscopy (colour)"),
    ("hubble_deep_field", "astronomy (colour)"), ("retina", "medical (colour)"),
)
GENERALIZATION_SIZES = (256, 512, 1024)        # built-in set only; folders keep native sizes
GENERALIZATION_MAX_SIDE = 1024                 # dataset images larger than this are downscaled
GENERALIZATION_LINK_CROP = 128                 # centre crop used for the link-effectiveness test
GENERALIZATION_LINK_SNR = {"AWGN": (4.0, 10.0, 16.0), "RAYLEIGH": (8.0, 14.0, 20.0)}
GENERALIZATION_SEED = MASTER_SEED + 11
GENERALIZATION_IMAGE_EXT = (".png", ".tif", ".tiff", ".bmp", ".jpg", ".jpeg", ".ppm", ".pgm")
CHI2_CRITICAL_255 = 293.2478                   # chi-square, 255 d.o.f., alpha = 0.05

GENERALIZATION_SECURITY_HEADERS = [
    "Image", "Content", "Colour", "Size", "Plain entropy", "Cipher entropy (min ch.)",
    "Max |corr| (all ch.)", "Corr. limit (5%, Bonferroni)", "Chi-square (max ch.)", "Diff. NPCR (%)", "Diff. UACI (%)",
    "Key NPCR (%)", "Key UACI (%)", "S-box NL/DU/LAP", "All tests passed",
]
GENERALIZATION_SOURCE_HEADERS = [
    "Image", "Colour", "Size", "Plain entropy", "Source mode", "Compression ratio",
    "AWGN thresholds", "AWGN max shift (dB)", "Rayleigh thresholds", "Rayleigh max shift (dB)",
]
GENERALIZATION_LINK_HEADERS = [
    "Image", "Colour", "Channel", "SNR (dB)", "Selected mode", "First-tx BER", "Consistent with target (95% CI)",
    "Exact delivery", "Delivered SE (bits/symbol)",
]
GENERALIZATION_SUMMARY_HEADERS = ["Group", "N", "Cipher entropy", "Diff. NPCR (%)", "Diff. UACI (%)",
                                  "Key NPCR (%)", "Max |corr|", "Chi-square pass, all channels (%)",
                                  "All tests passed (%)"]


def _content_class(gray):
    """Objective texture class from the mean gradient magnitude of the plain image."""
    g = gray.astype(np.float64)
    gm = float(np.mean(np.abs(np.diff(g, axis=0))) + np.mean(np.abs(np.diff(g, axis=1)))) / 2.0
    return "smooth" if gm < 4.0 else ("medium" if gm < 12.0 else "textured")


def _to_uint8_image(im):
    im = np.asarray(im)
    if im.dtype == bool:
        im = im.astype(np.uint8) * 255
    elif im.dtype != np.uint8:
        im = np.clip(255.0 * (im - im.min()) / max(float(im.max() - im.min()), 1e-12), 0, 255).astype(np.uint8)
    if im.ndim == 3 and im.shape[2] == 4:
        im = im[:, :, :3]
    return im


def _resize_image(im, side):
    pil = Image.fromarray(im)
    return np.asarray(pil.resize((int(side), int(side)), Image.BICUBIC), dtype=np.uint8)


def load_generalization_images(dataset_dir="", sizes=GENERALIZATION_SIZES):
    """List of dicts: name, content, colour, array (H x W or H x W x 3), source."""
    out = []
    dataset_dir = str(dataset_dir or "").strip()
    if dataset_dir and os.path.isdir(dataset_dir):
        files = []
        for root, _, names in os.walk(dataset_dir):
            files += [os.path.join(root, n) for n in names if n.lower().endswith(GENERALIZATION_IMAGE_EXT)]
        for path in sorted(files):
            try:
                pil = Image.open(path)
                pil = pil.convert("RGB") if pil.mode not in ("L", "1", "I;16", "I") else pil.convert("L")
            except Exception:
                continue
            im = np.asarray(pil, dtype=np.uint8)
            if im.ndim == 3 and np.array_equal(im[:, :, 0], im[:, :, 1]) and np.array_equal(im[:, :, 1], im[:, :, 2]):
                im = im[:, :, 0]                                       # gray stored as RGB
            if max(im.shape[:2]) > GENERALIZATION_MAX_SIDE:
                s = GENERALIZATION_MAX_SIDE / max(im.shape[:2])
                im = np.asarray(Image.fromarray(im).resize(
                    (int(round(im.shape[1] * s)), int(round(im.shape[0] * s))), Image.BICUBIC), dtype=np.uint8)
            gray = im if im.ndim == 2 else np.asarray(Image.fromarray(im).convert("L"))
            out.append(dict(name=os.path.relpath(path, dataset_dir), content=_content_class(gray),
                            colour="RGB" if im.ndim == 3 else "Gray", array=im, source=path))
        return out
    from skimage import data as _skdata
    for nm, content in GENERALIZATION_BUILTIN:
        base = _to_uint8_image(getattr(_skdata, nm)())
        for side in sizes:
            im = _resize_image(base, side)
            gray = im if im.ndim == 2 else np.asarray(Image.fromarray(im).convert("L"))
            out.append(dict(name=f"{nm}@{side}", content=f"{content}; {_content_class(gray)}",
                            colour="RGB" if im.ndim == 3 else "Gray", array=im,
                            source=f"skimage.data.{nm}(), bicubic {side}x{side}"))
    return out


def _channel_planes(arr):
    return [arr] if arr.ndim == 2 else [arr[:, :, c] for c in range(arr.shape[2])]


def _encrypt_image_array(arr, key_bytes, image_index, nonce):
    raw = arr.tobytes()
    enc, _, sbox = _comparison_cipher("P", key_bytes, image_index, len(raw))
    return np.frombuffer(enc(raw, nonce), dtype=np.uint8).reshape(arr.shape), sbox


def generalization_security_experiment(images, key_bytes, seed=GENERALIZATION_SEED):
    """
    Experiment 11A: the same key-derivation rule, S-box construction, diffusion and
    ChaCha20 parameters applied to every image (colour images natively).
    """
    rows, records = [], []
    for ii, item in enumerate(images):
        arr = item["array"]
        gen = np.random.default_rng(_crn_seed(seed, "GEN-SEC", ii))
        nonce = _rng_nonce(gen)
        c1, sbox = _encrypt_image_array(arr, key_bytes, ii, nonce)
        # one random pixel (one random channel) changed by one grey level
        p2 = arr.copy()
        pos = tuple(int(gen.integers(0, s)) for s in arr.shape)
        p2[pos] = (int(p2[pos]) + 1) % 256
        c2, _ = _encrypt_image_array(p2, key_bytes, ii, nonce)
        k2, _ = _random_one_bit_changed_key(key_bytes, gen)
        ck, _ = _encrypt_image_array(arr, k2, ii, nonce)
        m = compute_sbox_metrics(sbox)
        ent = [entropy(p) for p in _channel_planes(c1)]
        corr = [abs(v) for p in _channel_planes(c1) for v in adjacent_pixel_correlations(p).values()]
        chi = [histogram_uniformity_metrics(p)["Chi-Square"] for p in _channel_planes(c1)]
        r = dict(ent=min(ent), corr=max(corr), chi=max(chi), d_npcr=npcr(c1, c2), d_uaci=uaci(c1, c2),
                 k_npcr=npcr(c1, ck), k_uaci=uaci(c1, ck), nl=m["Nonlinearity"],
                 du=m["Differential Uniformity"], lap=m["LAP"])
        gray = arr if arr.ndim == 2 else np.asarray(Image.fromarray(arr).convert("L"))
        r["plain_ent"] = entropy(arr) if arr.ndim == 2 else float(np.mean([entropy(p) for p in _channel_planes(arr)]))
        n_px = int(np.prod(arr.shape[:2]))
        npcr_ok = r["d_npcr"] >= 99.5 and r["k_npcr"] >= 99.5
        uaci_ok = 33.0 <= r["d_uaci"] <= 34.0 and 33.0 <= r["k_uaci"] <= 34.0
        ent_min = 7.99 if n_px >= 65536 else 7.9
        # correlation test: |r| below the Bonferroni-corrected two-sided 5% limit for
        # the 3 x n_channels coefficients of the image (n_px pairs each)
        from statistics import NormalDist as _ND
        n_coef = 3 * len(_channel_planes(c1))
        r["corr_limit"] = _ND().inv_cdf(1 - 0.05 / (2 * n_coef)) / np.sqrt(n_px)
        r["pass"] = bool(r["ent"] >= ent_min and r["corr"] < r["corr_limit"] and npcr_ok and uaci_ok
                         and r["nl"] == 112 and r["du"] == 4)
        r["chi_pass_all"] = all(c < CHI2_CRITICAL_255 for c in chi)
        records.append(dict(item=item, **r))
        h, w = arr.shape[:2]
        rows.append([item["name"], item["content"], item["colour"], f"{w}x{h}", round(r["plain_ent"], 4),
                     round(r["ent"], 4), round(r["corr"], 5), round(float(r["corr_limit"]), 5), round(r["chi"], 1), round(r["d_npcr"], 4),
                     round(r["d_uaci"], 4), round(r["k_npcr"], 4), round(r["k_uaci"], 4),
                     f"{int(r['nl'])}/{int(r['du'])}/{r['lap']:.4f}", "yes" if r["pass"] else "NO"])
        print(f"[Exp 11A] {ii + 1}/{len(images)} {item['name']} done", flush=True)
    return rows, records


def _reference_thresholds(target_ber, rician_k_db):
    """Thresholds of the Exp. 8 reference packet (cameraman crop), per channel."""
    ref = _prepare_attack_sample(load_standard_test_image("camera", 256), CONTROLLER_EVAL_SIDE).tobytes()
    src, det = jscc_source_encode(ref, snr_db=0.0, target_ber=target_ber)
    pb = (len(src) + PACKET_OVERHEAD_BYTES) * 8
    out = {}
    for ch in GENERALIZATION_LINK_SNR:
        _, _, sw = controller_switching_thresholds(ch, target_ber, pb, det["Selected Source Ratio"],
                                                   len(ref) * 8, rician_k_db)
        out[ch] = [(t, hi) for t, lo, hi in sw]
    return out


def _threshold_shift(ref, cur):
    """Max |shift| (dB) between matching switches (same target mode); inf if the set differs."""
    rd = {hi: t for t, hi in ref}
    cd = {hi: t for t, hi in cur}
    if set(rd) != set(cd):
        return float("inf")
    return max((abs(rd[k] - cd[k]) for k in rd), default=0.0)


def generalization_source_controller_experiment(images, target_ber, rician_k_db=6.0):
    """
    Experiment 11B: source-coding decision and controller switching thresholds
    for every image (full image packet), compared with the reference thresholds.
    """
    ref = _reference_thresholds(target_ber, rician_k_db)
    rows, records = [], []
    for ii, item in enumerate(images):
        data = item["array"].tobytes()
        src, det = jscc_source_encode(data, snr_db=0.0, target_ber=target_ber)
        pb = (len(src) + PACKET_OVERHEAD_BYTES) * 8
        rec = dict(name=item["name"], mode=det["Source Mode"], ratio=float(det["Selected Source Ratio"]))
        cells = []
        for ch in GENERALIZATION_LINK_SNR:
            _, _, sw = controller_switching_thresholds(ch, target_ber, pb, det["Selected Source Ratio"],
                                                       len(data) * 8, rician_k_db)
            cur = [(t, hi) for t, lo, hi in sw]
            shift = _threshold_shift(ref[ch], cur)
            rec[ch] = dict(thresholds=[t for t, _ in cur], shift=shift)
            cells += [", ".join(f"{t:g}" for t, _ in cur), "set differs" if not np.isfinite(shift) else round(shift, 2)]
        records.append(rec)
        h, w = item["array"].shape[:2]
        plain_ent = entropy(item["array"]) if item["array"].ndim == 2 else float(
            np.mean([entropy(p) for p in _channel_planes(item["array"])]))
        rows.append([item["name"], item["colour"], f"{w}x{h}", round(plain_ent, 4), det["Source Mode"],
                     round(float(det["Selected Source Ratio"]), 4)] + cells)
    ref_rows = {ch: ", ".join(f"{t:g}" for t, _ in v) for ch, v in ref.items()}
    return rows, records, ref_rows


def generalization_link_experiment(images, key_bytes, target_ber, rician_k_db=6.0,
                                   crop=GENERALIZATION_LINK_CROP, seed=GENERALIZATION_SEED):
    """
    Experiment 11C: is the controller effective on every image?  A centre crop of
    each distinct image (one size per image) is sent with the controller-selected
    mode at a low, medium and high SNR per channel; the first-transmission BER is
    compared with the target and bit-exact delivery is checked.
    """
    seen, rows, records = set(), [], []
    for ii, item in enumerate(images):
        base = item["name"].split("@")[0]
        if base in seen:
            continue
        seen.add(base)
        arr = item["array"]
        h, w = arr.shape[:2]
        c = min(crop, h, w)
        y0, x0 = (h - c) // 2, (w - c) // 2
        sample = np.ascontiguousarray(arr[y0:y0 + c, x0:x0 + c])
        data = sample.tobytes()
        sbox = derive_image_sbox(key_bytes, ii)
        src, det = jscc_source_encode(data, snr_db=0.0, target_ber=target_ber)
        ctx = f"generalization-link|image={ii}|source_len={len(src)}".encode()
        pkt, _ = secure_encrypt_packet(src, sbox, key_bytes, base_context=ctx,
                                       nonce=_security_test_nonce(ii, "GENERALIZATION-LINK"))
        for ch, snrs in GENERALIZATION_LINK_SNR.items():
            for snr in snrs:
                k, m, mod, _ = select_digital_jscc_parameters(
                    source_ratio=det["Selected Source Ratio"], source_bits=len(data) * 8,
                    encrypted_bits_count=len(pkt) * 8, snr_db=float(snr), target_ber=target_ber,
                    channel_type=ch, rician_k_db=rician_k_db, link_frame_bits=LINK_FRAME_BITS)
                st = transmit_packet_crn(pkt, k, m, mod, float(snr), ch, rician_k_db,
                                         _crn_seed(seed, "GEN-LINK", base, ch, float(snr)))
                exact = False
                if st["delivered"] is not None:
                    try:
                        pt, _ = secure_decrypt_packet(st["delivered"], sbox, key_bytes, base_context=ctx)
                        exact = jscc_source_decode(pt) == data
                    except Exception:
                        exact = False
                ber = st["first_errors"] / max(st["first_bits"], 1)
                se = len(data) * 8 / st["symbols"] if exact else 0.0
                lo, _ = ber_ci_95(st["first_errors"], max(st["first_bits"], 1))
                from fractions import Fraction as _Fr
                rec = dict(name=base, colour=item["colour"], channel=ch, snr=float(snr),
                           mode=f"{mod}, R={_Fr(k, k + m)}", ber=ber, ber_ok=bool(lo <= target_ber),
                           exact=bool(exact), se=se, errors=st["first_errors"], bits=st["first_bits"])
                records.append(rec)
                rows.append([base, item["colour"], CHANNEL_TABLE_NAMES.get(ch, ch), f"{snr:g}", rec["mode"],
                             f"{ber:.2e}", "yes" if rec["ber_ok"] else "NO", "yes" if exact else "NO",
                             round(se, 4)])
        print(f"[Exp 11C] {base} done", flush=True)
    return rows, records


def generalization_summary(sec_records, link_records):
    """Aggregate by colour, size and content class (mean over images)."""
    groups = {}
    for r in sec_records:
        it = r["item"]
        h, w = it["array"].shape[:2]
        cls = it["content"].split("; ")[-1]
        for g in (f"Colour: {it['colour']}", f"Size: {max(h, w)} px", f"Texture: {cls}", "All images"):
            groups.setdefault(g, []).append(r)
    rows = []
    for g in sorted(groups, key=lambda s: (s != "All images", s)):
        rs = groups[g]
        f = lambda k: float(np.mean([x[k] for x in rs]))
        rows.append([g, len(rs), round(f("ent"), 4), round(f("d_npcr"), 4), round(f("d_uaci"), 4),
                     round(f("k_npcr"), 4), round(max(x["corr"] for x in rs), 5),
                     round(float(100.0 * np.mean([x["chi_pass_all"] for x in rs])), 1),
                     round(float(100.0 * np.mean([x["pass"] for x in rs])), 1)])
    if link_records:
        n = len(link_records)
        rows.append(["Link tests (BER <= target / exact delivery)", n,
                     f"{100.0 * np.mean([x['ber_ok'] for x in link_records]):.1f}% / "
                     f"{100.0 * np.mean([x['exact'] for x in link_records]):.1f}%", "", "", "", "", "", ""])
    return rows


def make_generalization_figure(sec_records):
    """Differential NPCR and UACI of every image against the ideal values, by image size."""
    sizes = sorted({max(r["item"]["array"].shape[:2]) for r in sec_records})
    fig, axes = plt.subplots(1, 2, figsize=(6.77, 2.7))
    for ax, key, ideal, lab in ((axes[0], "d_npcr", 99.6094, "Differential NPCR (%)"),
                                (axes[1], "d_uaci", 33.4635, "Differential UACI (%)")):
        for j, s in enumerate(sizes):
            for col, mk, cname in (("Gray", "o", "Gray"), ("RGB", "s", "RGB")):
                ys = [r[key] for r in sec_records if max(r["item"]["array"].shape[:2]) == s
                      and r["item"]["colour"] == col]
                if ys:
                    xs = np.full(len(ys), j) + (-0.12 if col == "Gray" else 0.12)
                    ax.scatter(xs, ys, s=22, marker=mk, color=ABLATION_PALETTE[0 if col == "Gray" else 1],
                               edgecolor="white", linewidth=0.5, label=cname if j == 0 else None, zorder=3)
        ax.axhline(ideal, color=ABLATION_INK, lw=1, ls="--", zorder=2)
        ax.set_xticks(range(len(sizes)))
        ax.set_xticklabels([f"{s} px" for s in sizes], fontsize=10)
        ax.set_ylabel(lab, fontsize=10)
        ax.tick_params(labelsize=10)
        _style_axes(ax)
    axes[0].set_title("(a)", fontsize=10, loc="left")
    axes[1].set_title("(b)", fontsize=10, loc="left")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    return fig


def generalization_experiment(key_bytes, target_ber, dataset_dir="", rician_k_db=6.0):
    images = load_generalization_images(dataset_dir or GENERALIZATION_DATASET_DIR)
    sec_rows, sec_rec = generalization_security_experiment(images, key_bytes)
    src_rows, src_rec, ref_thr = generalization_source_controller_experiment(images, target_ber, rician_k_db)
    link_rows, link_rec = generalization_link_experiment(images, key_bytes, target_ber, rician_k_db)
    summary = generalization_summary(sec_rec, link_rec)
    fig = make_generalization_figure(sec_rec)
    return dict(images=images, sec_rows=sec_rows, sec_rec=sec_rec, src_rows=src_rows, src_rec=src_rec,
                ref_thr=ref_thr, link_rows=link_rows, link_rec=link_rec, summary=summary, figure=fig)


def format_generalization_report(g):
    n = len(g["images"])
    n_rgb = sum(1 for x in g["images"] if x["colour"] == "RGB")
    shifts = [r[ch]["shift"] for r in g["src_rec"] for ch in GENERALIZATION_LINK_SNR]
    same = sum(1 for s in shifts if np.isfinite(s) and s == 0.0)
    out = ["", "=" * 70, "EXPERIMENT 11: GENERALIZATION OVER A DIVERSE IMAGE SET", "=" * 70,
           f"{n} image configurations ({n_rgb} colour, {n - n_rgb} gray); colour processed natively (RGB).",
           "Reference controller thresholds (Exp. 8 packet): " +
           "; ".join(f"{CHANNEL_TABLE_NAMES.get(ch, ch)}: {v}" for ch, v in g["ref_thr"].items()),
           f"Threshold sets identical to the reference: {same} of {len(shifts)} (image x channel).",
           "", "11 Summary", format_text_table(GENERALIZATION_SUMMARY_HEADERS, g["summary"]),
           "", "11A Security per image", format_text_table(GENERALIZATION_SECURITY_HEADERS, g["sec_rows"]),
           "", "11B Source coding and controller thresholds per image",
           format_text_table(GENERALIZATION_SOURCE_HEADERS, g["src_rows"]),
           "", f"11C Link effectiveness ({GENERALIZATION_LINK_CROP}x{GENERALIZATION_LINK_CROP} centre crops)",
           format_text_table(GENERALIZATION_LINK_HEADERS, g["link_rows"])]
    return "\n".join(out)


ARTIFACT_DIR = "reproducibility_artifact"


def _wcsv(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow(r)


def _wjson(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        _json.dump(obj, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


def artifact_configuration():
    """Every numerical parameter and seed used by the program."""
    return {
        "code_version": CODE_VERSION,
        "reproducibility": {"MASTER_SEED": MASTER_SEED, "REPRODUCIBLE_MODE": REPRODUCIBLE_MODE,
                            "seed_rules": {
                                "main_channel": "SHA-256('MAIN|master_seed|image|frame|attempt')[0:8]",
                                "exp1_exp2": "SHA-256('key|RAW_BER or POST_LDPC_BER|modulation|snr|trial')[0:8]",
                                "exp4": "SHA-256('key|CHANNEL_BER_SWEEP|channel|snr|trial')[0:8]",
                                "exp7_link": "SHA-256('key_hex|ABLATION-LINK|channel|snr|trial')[0:8]",
                                "exp8": "SHA-256('20261130|channel|packet|frame|attempt')[0:8] (shared by all policies)",
                                "message_nonce_reproducible": "SHA-256('REPRO-NONCE|master_seed|key_id|counter')[0:16]",
                                "nist_nonce_reproducible": "SHA-256('NIST-NONCE|master_seed|base_context')[0:16]",
                            }},
        "sbox": {"construction": "S(x) = A2 * INV(A1 * x XOR c1) XOR c2 over GF(2^8)",
                 "field_polynomial": "x^8 + x^4 + x^3 + x + 1 (0x11B)",
                 "seed": "SHA-256(key | 'SBOX|image=<index>')[0:8] as 64-bit integer",
                 "chaotic_parameters": "random.Random(seed): x0,y0 in [0.05,0.95], r1,r2 in [3.90,3.9999], mix=0.5",
                 "logistic_transient": 768, "chaotic_bytes": 512, "byte_mapping": "floor(X*2^24) mod 256",
                 "mixing_stream": "XOR with SHA-256('AFFINE-SBOX|seed|counter') counter-mode stream",
                 "matrix_selection": "first two 8x8 GF(2) matrices of rank 8; c1, c2 = next two bytes",
                 "optimization": "none (no PSO, no cascade)",
                 "verified_invariants": {"NL": 112, "DU": 4, "LAP": 0.0625}},
        "chacha20": {"variant": "IETF ChaCha20, RFC 8439, 20 rounds", "key_bits": CHACHA20_KEY_BITS,
                     "nonce_bits": CHACHA20_NONCE_BITS, "counter_bits": CHACHA20_COUNTER_BITS,
                     "initial_counter": CHACHA20_INITIAL_COUNTER,
                     "key_derivation": "SHA-256('CHACHA20_KEY|' || K)",
                     "nonce_derivation": "SHA-256('CHACHA20_NONCE|' || K || '|' || context || stage)[0:12]",
                     "stage_labels": [l.decode() for l in CHACHA20_STAGE_LABELS],
                     "mac": "HMAC-SHA256, key SHA-256('PACKET_HMAC_KEY|' || K), tag 16 bytes",
                     "message_nonce_bytes": MESSAGE_NONCE_BYTES},
        "diffusion": {"mix64": "x^=x>>30; x*=0xBF58476D1CE4E5B9; x^=x>>27; x*=0x94D049BB133111EB; x^=x>>31 (mod 2^64)",
                      "forward": {"phi": "0x9E3779B97F4A7C15", "c": "0x100000001B3", "state_byte_shift": 8},
                      "backward": {"phi": "0xD1B54A32D192ED03", "c": "0x9E3779B1", "state_byte_shift": 16},
                      "iv": "SHA-256('DIFFUSION_IV|' || FORWARD/BACKWARD || '|' || K || '|' || context)[0:8]"},
        "source_coding": {"huffman_min_gain_ratio": HUFFMAN_MIN_GAIN_RATIO,
                          "package_format": "MAGIC 'HUF1' | bit_len 8B | n_symbols 2B | n x (symbol 1B, freq 4B) | code bits",
                          "mode_tag": {"H": "Huffman", "R": "raw"}},
        "link_layer": {"segment_bytes": LINK_SEGMENT_BYTES, "crc": "CRC-32 (zlib), 4 bytes per frame",
                       "max_attempts_per_frame": MAX_TRANSMISSION_ATTEMPTS, "arq": "selective repeat, ideal ACK/NACK"},
        "ldpc": {"standard": "IEEE 802.11n QC-LDPC (IEEE Std 802.11-2020, Annex F)", "n": LDPC_N, "Z": LDPC_Z,
                 "codes": [{"rate": LDPC_RATE_LABELS[k], "k": k[0], "m": k[1]} for k in _LDPC_PROTOTYPES],
                 "encoder": "systematic, parity = (Hp^-1 Hs) u mod 2, zero-padding to multiples of k",
                 "decoder": {"algorithm": "normalized min-sum, flooding schedule", "scale": LDPC_MIN_SUM_SCALE,
                             "max_iterations": LDPC_MAX_ITER, "early_stop": "zero syndrome", "llr_clip": LDPC_LLR_CLIP}},
        "modulation": {"options": list(JSCC_MODULATION_OPTIONS), "mapping": "Gray", "demodulation": "exact log-sum-exp LLRs",
                       "snr_definition": "Es/N0 per symbol", "equalization": "perfect-CSI one-tap"},
        "channels": {"fading": "independent flat fading per symbol", "rician_k_db_default": 6.0},
        "controller": {"rate_options": [LDPC_RATE_LABELS[k] for k in JSCC_RATE_OPTIONS],
                       "rule": "max expected ARQ goodput among candidates whose MIESM-predicted post-LDPC BER <= target",
                       "mi_estimation_symbols": _MI_ESTIMATION_SYMBOLS, "mi_estimation_seed": _MI_ESTIMATION_SEED,
                       "fading_samples": _FADING_SAMPLES, "fading_seed": _FADING_SEED,
                       "min_useful_goodput": JSCC_MIN_USEFUL_GOODPUT, "link_frame_bits": LINK_FRAME_BITS},
        "experiments": {
            "exp1_exp2": {"snr_db": BER_EXPERIMENT_SNR_DB.tolist(), "max_bits": BER_EXPERIMENT_MAX_BITS,
                          "trials": BER_EXPERIMENT_TRIALS, "exp2_code": [BER_EXPERIMENT_LDPC_K, BER_EXPERIMENT_LDPC_M]},
            "exp4": {"channels": list(CHANNEL_EXPERIMENT_CHANNELS), "modulation": CHANNEL_EXPERIMENT_MODULATION,
                     "trials": CHANNEL_EXPERIMENT_TRIALS},
            "exp5_nist": {"sequence_bits": NIST_SEQUENCE_BITS, "alpha": NIST_ALPHA},
            "exp6_attacks": {"trials": ATTACK_TRIALS, "sample_side": ATTACK_SAMPLE_SIDE, "seed": ATTACK_RANDOM_SEED},
            "exp7_ablation": {"sample_side": ABLATION_SAMPLE_SIDE, "security_trials": ABLATION_SECURITY_TRIALS,
                              "link_snr_db": ABLATION_LINK_SNR_DB.tolist(), "link_trials": ABLATION_LINK_TRIALS,
                              "seed": ABLATION_SEED},
            "exp8_controller": {"packets": CONTROLLER_EVAL_PACKETS, "sample_side": CONTROLLER_EVAL_SIDE,
                                "seed": CONTROLLER_EVAL_SEED, "boundary_step_db": BOUNDARY_SWEEP_STEP_DB,
                                "boundary_offsets_db": list(BOUNDARY_OFFSETS_DB), "boundary_codewords": BOUNDARY_CODEWORDS},
            "exp9": {"sbox_keys": SBOX_STAT_KEYS, "dispersion_keys": SECURITY_DISPERSION_KEYS,
                     "dispersion_images": list(SECURITY_DISPERSION_IMAGES), "dispersion_side": SECURITY_DISPERSION_SIDE},
            "exp11_generalization": {"dataset_dir": "user folder if given, else built-in",
                                     "builtin_images": [n for n, _ in GENERALIZATION_BUILTIN],
                                     "builtin_sizes": list(GENERALIZATION_SIZES), "max_side": GENERALIZATION_MAX_SIDE,
                                     "link_crop": GENERALIZATION_LINK_CROP,
                                     "link_snr_db": {k: list(v) for k, v in GENERALIZATION_LINK_SNR.items()},
                                     "colour_processing": "RGB planes interleaved, encrypted as one packet, metrics per channel",
                                     "seed": GENERALIZATION_SEED},
            "exp10_comparison": {"methods": list(COMPARISON_METHODS), "images": list(COMPARISON_IMAGES),
                                 "side": COMPARISON_SIDE, "trials_per_image": COMPARISON_TRIALS_PER_IMAGE,
                                 "link_side": COMPARISON_LINK_SIDE, "link_snr_db": COMPARISON_LINK_SNR_DB.tolist(),
                                 "link_channels": list(COMPARISON_LINK_CHANNELS),
                                 "link_frameworks": [x[0] for x in COMPARISON_LINK_SCHEMES], "seed": COMPARISON_SEED,
                                 "baseline_maps": {"B1": "logistic, r in [3.99, 3.9999], transient 1000",
                                                   "B2": "2D-LSCM, theta in [0.5, 0.99], transient 1000",
                                                   "B3": "AES S-box + logistic keystream"}},
        },
    }


def export_sbox_files(out_dir, key_bytes, image_indices):
    rows = []
    for idx in image_indices:
        seed = derive_image_sbox_seed(key_bytes, idx)
        sb = generate_sbox(seed)
        info = sbox_generation_info(seed)
        a = info["affine_params"]
        _wcsv(os.path.join(out_dir, "sbox", f"sbox_image{idx}.csv"), [f"x{c:X}" for c in range(16)],
              [[int(v) for v in sb[r * 16:(r + 1) * 16]] for r in range(16)])
        sm = compute_sbox_metrics(sb)
        params = {"image_index": idx, "seed_64bit": str(seed), "chaotic_params_x0_r1_y0_r2_mix": info["chaotic_params"],
                  "A1_rows_lsb_first": [int(sum(int(b) << j for j, b in enumerate(r))) for r in a["A1"]],
                  "A2_rows_lsb_first": [int(sum(int(b) << j for j, b in enumerate(r))) for r in a["A2"]],
                  "c1": a["c1"], "c2": a["c2"], "sbox": [int(v) for v in sb],
                  "metrics": {k: (float(v) if not isinstance(v, bool) else v) for k, v in sm.items()}}
        _wjson(os.path.join(out_dir, "sbox", f"sbox_image{idx}_parameters.json"), params)
        rows.append([idx, str(seed), a["c1"], a["c2"], sm["Nonlinearity"], sm["Differential Uniformity"], sm["LAP"],
                     round(sm["SAC Mean"], 6), round(sm["Bit Independence"], 6), sm["Fixed Points"], sm["Opposite Fixed Points"]])
    _wcsv(os.path.join(out_dir, "sbox", "sbox_summary.csv"),
          ["image_index", "seed", "c1", "c2", "NL", "DU", "LAP", "SAC_mean", "BIC_SAC", "fixed_points", "opposite_fixed_points"], rows)


def export_ldpc_files(out_dir):
    d = os.path.join(out_dir, "ldpc")
    for key, proto in _LDPC_PROTOTYPES.items():
        lab = LDPC_RATE_LABELS[key].replace("/", "_")
        _wcsv(os.path.join(d, f"base_matrix_R{lab}.csv"), [f"col{j}" for j in range(24)], proto)
        H = get_ldpc_code(*key)["H"]
        r, c = np.nonzero(H)
        _wcsv(os.path.join(d, f"H_R{lab}_nonzeros.csv"), ["row", "col"], zip(r.tolist(), c.tolist()))
    _wjson(os.path.join(d, "decoder_settings.json"), artifact_configuration()["ldpc"])
    _wcsv(os.path.join(d, "validation.csv"), ["check"], [[l] for l in validate_ldpc_80211n()])
    calib = []
    for key, rows in _LDPC_CALIBRATION.items():
        for (mi, be, ib, ce, cw) in rows:
            calib.append([LDPC_RATE_LABELS[key], mi, be, ib, ce, cw])
    _wcsv(os.path.join(d, "miesm_calibration_table.csv"),
          ["rate", "mutual_information", "bit_errors", "info_bits", "codeword_errors", "codewords"], calib)


def export_controller_files(out_dir, packet_bits, source_ratio, payload_bits, target_ber,
                            channels=("AWGN", "RAYLEIGH", "RICIAN"), rician_k_db=6.0):
    d = os.path.join(out_dir, "controller")
    for ch in channels:
        snrs, choice, switches = controller_switching_thresholds(
            ch, target_ber, packet_bits, source_ratio, payload_bits, rician_k_db)
        rows = []
        for s, (mod, k, m) in zip(snrs, choice):
            _, _, _, det = select_digital_jscc_parameters(
                source_ratio=source_ratio, source_bits=payload_bits, encrypted_bits_count=packet_bits,
                snr_db=float(s), target_ber=target_ber, channel_type=ch, rician_k_db=rician_k_db,
                link_frame_bits=LINK_FRAME_BITS)
            rows.append([float(s), mod, LDPC_RATE_LABELS[(k, m)], f"{det['Predicted LLR Mutual Information']:.6f}",
                         f"{det['Predicted Raw BER']:.4e}", f"{det['Predicted Post-LDPC BER']:.4e}",
                         f"{det['Predicted Codeword Error Rate']:.4e}", f"{det['Predicted Goodput (info bits/symbol)']:.4f}"])
        _wcsv(os.path.join(d, f"decision_table_{ch}.csv"),
              ["snr_db", "modulation", "rate", "predicted_mi", "predicted_raw_ber", "predicted_post_ldpc_ber",
               "predicted_cwer", "predicted_goodput"], rows)
        _wcsv(os.path.join(d, f"switching_thresholds_{ch}.csv"), ["threshold_snr_db", "from_mode", "to_mode"],
              [[t, _mode_label(*a), _mode_label(*b)] for t, a, b in switches])


def export_image_manifest(out_dir, images):
    """images: list of (identifier, source, original_shape, processed_array, preprocessing)."""
    rows = [[ident, src, "x".join(map(str, shp)), "x".join(map(str, arr.shape)), prep,
             hashlib.sha256(np.ascontiguousarray(arr, dtype=np.uint8).tobytes()).hexdigest(), round(float(entropy(arr)), 6)]
            for ident, src, shp, arr, prep in images]
    _wcsv(os.path.join(out_dir, "images", "image_manifest.csv"),
          ["identifier", "source", "original_shape", "processed_shape", "preprocessing", "sha256_of_pixels", "entropy_bits"], rows)


def export_ber_arrays(out_dir, name, snr_values, results, bits_per_point, cases):
    rows = []
    for case in cases:
        for i, snr in enumerate(snr_values):
            ber = float(results[case][i])
            e = int(round(ber * bits_per_point))
            lo, hi = ber_ci_95(e, bits_per_point)
            rows.append([case, float(snr), e, int(bits_per_point), f"{ber:.6e}", f"{lo:.4e}", f"{hi:.4e}"])
    _wcsv(os.path.join(out_dir, "results", f"{name}.csv"),
          ["case", "snr_db", "bit_errors", "bits", "ber", "ci95_low", "ci95_high"], rows)


def write_artifact_readme(out_dir, key_label):
    text = f"""# Reproducibility artifact — secure digital JSCC image transmission

Code version: {CODE_VERSION}
Generated with the public test key: "{key_label}"  (never publish an artifact generated with a real secret key)

## Contents
| Folder / file | Content |
|---|---|
| code/ | Complete source code of the simulator (single Python file) |
| config.json | Every numerical parameter, seed and seed-derivation rule |
| environment.json, requirements.txt | Interpreter, platform and exact library versions |
| sbox/ | Derived test S-boxes (16 x 16 tables), construction parameters (seed, chaotic parameters, A1, A2, c1, c2) and metrics |
| ldpc/ | IEEE 802.11n base matrices, non-zero positions of every parity-check matrix H, decoder settings, structural validation, MIESM calibration table |
| controller/ | Controller decision table (selected mode and predictions every 0.25 dB) and switching thresholds per channel |
| images/ | Image identifiers, source, original and processed dimensions, preprocessing and SHA-256 of the processed pixels |
| results/ | Raw arrays behind every table and figure: BER points with errors, bits and 95% CI; ablation; controller; S-box and security statistics; attack trials |
| SHA256SUMS.txt | Checksums of every file in the artifact |

## Reproduce
1. pip install -r requirements.txt
2. python code/secure_jscc.py   (opens the Gradio interface)
3. Upload the images listed in images/image_manifest.csv, enter the test key "{key_label}" and keep the default settings.
With REPRODUCIBLE_MODE = True and MASTER_SEED = {MASTER_SEED}, all numerical results are bit-identical; only wall-clock timings differ.
"""
    with open(os.path.join(out_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(text)


def finalize_artifact(out_dir, zip_path=None):
    """Write SHA256SUMS.txt and pack the folder into a ZIP file."""
    sums = []
    for root, _, files in os.walk(out_dir):
        for fn in sorted(files):
            p = os.path.join(root, fn)
            rel = os.path.relpath(p, out_dir)
            if rel == "SHA256SUMS.txt":
                continue
            with open(p, "rb") as f:
                sums.append(f"{hashlib.sha256(f.read()).hexdigest()}  {rel}")
    with open(os.path.join(out_dir, "SHA256SUMS.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(sorted(sums, key=lambda s: s.split('  ')[1])) + "\n")
    zip_path = zip_path or os.path.abspath(out_dir.rstrip("/\\") + ".zip")
    with _zipfile.ZipFile(zip_path, "w", _zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(out_dir):
            for fn in files:
                p = os.path.join(root, fn)
                z.write(p, os.path.join(os.path.basename(out_dir.rstrip("/\\")), os.path.relpath(p, out_dir)))
    return zip_path


def export_static_artifact(out_dir, key_bytes, image_records, packet_bits, source_ratio, payload_bits, target_ber,
                           rician_k_db=6.0):
    """Configuration, environment, code, S-boxes, LDPC, controller and image manifest."""
    if os.path.isdir(out_dir):
        _shutil.rmtree(out_dir)
    os.makedirs(out_dir)
    _wjson(os.path.join(out_dir, "config.json"), artifact_configuration())
    env = software_environment()
    _wjson(os.path.join(out_dir, "environment.json"), {k: v for k, v in env})
    pins = {"numpy", "scipy", "scikit-image", "cryptography", "matplotlib", "pillow", "gradio", "nistrng"}
    with open(os.path.join(out_dir, "requirements.txt"), "w") as f:
        f.write("\n".join(f"{k}=={v}" if v not in ("not installed", "unknown") else f"{k}" for k, v in env if k in pins) + "\n")
    os.makedirs(os.path.join(out_dir, "code"), exist_ok=True)
    try:
        _shutil.copy(os.path.abspath(__file__), os.path.join(out_dir, "code", "secure_jscc.py"))
    except NameError:   # running inside a notebook: no __file__
        pass
    export_sbox_files(out_dir, key_bytes, sorted({r[5] for r in image_records if r[5] is not None}) or [0])
    export_ldpc_files(out_dir)
    export_controller_files(out_dir, packet_bits, source_ratio, payload_bits, target_ber, rician_k_db=rician_k_db)
    export_image_manifest(out_dir, [r[:5] for r in image_records])


# ============================================================
# MAIN DIGITAL JSCC SECURE COMMUNICATION SYSTEM
# Digital JSCC pipeline:
# Image/Data -> Adaptive Source Representation -> S-box + Bidirectional Diffusion + ChaCha20 Encryption
# -> Joint LDPC Rate + Modulation Selection -> AWGN/Rayleigh/Rician -> Equalization/Demodulation
# -> LDPC Decoding -> ChaCha20 Reversal + Inverse Diffusion + S-box Decryption
# -> Source Decoding -> Recovered Data
# ============================================================
def secure_system(images, key, snr_db, bit_rate, target_ber, channel_type, rician_k_db, dataset_dir=""):
    original_gallery = []
    encrypted_gallery = []
    decrypted_gallery = []
    report = f"CODE VERSION: {CODE_VERSION}\n"
    ber_experiment_source_bits = None
    source_adaptation_table = []
    channel_condition_table = []
    channel_ber_before_table = []
    channel_ber_after_table = []
    channel_raw_ber_figure = None
    channel_post_ldpc_ber_figure = None
    nist_table = []
    attack_table = []
    attack_csv_path = None
    attack_trials_csv_path = None
    first_security_test_image = None
    first_security_sbox = None
    first_diff_test = None
    first_key_test = None
    per_image_security_rows = []
    artifact_image_records = []
    first_packet_info = None

    if not images:
        raise gr.Error("Please upload at least one image before pressing Submit.")
    if not key:
        raise gr.Error("Please enter a secret key.")

    channel_type = str(channel_type).strip().upper()
    if channel_type not in CHANNEL_EXPERIMENT_CHANNELS:
        raise ValueError("Channel must be AWGN, Rayleigh, or Rician.")
    rician_k_db = float(rician_k_db)
    target_ber = max(float(target_ber), 1e-12)

    key_bytes = key.encode()
    ldpc_seed = key_to_seed(key + "|LDPC")

    for idx, path in enumerate(images):
        img = Image.open(path).convert("L")
        orig = np.array(img)
        shape = orig.shape
        original_data = orig.tobytes()
        original_gallery.append(img)
        if first_security_test_image is None:
            first_security_test_image = orig.copy()

        # One key-derived S-box per image, shared by transmission and all
        # security experiments (separator prevents key/index seed collisions).
        sbox = derive_image_sbox(key_bytes, idx)
        if idx == 0:
            first_security_sbox = sbox

        # ============================
        # DIGITAL JSCC SOURCE ENCODER
        # ============================
        jscc_source_bytes, source_details = jscc_source_encode(
            original_data,
            snr_db=snr_db,
            target_ber=target_ber
        )

        # ============================
        # SECURITY LAYER (encrypt-then-MAC packet)
        # ============================
        security_base_context = f"image={idx}|source_len={len(jscc_source_bytes)}".encode()
        encrypted, message_nonce = secure_encrypt_packet(
            jscc_source_bytes,
            sbox,
            key_bytes,
            base_context=security_base_context,
        )
        encrypted_bits = bytes_to_bits(encrypted)
        chacha_params = chacha20_stage_parameters(
            key_bytes, _context_with_message_nonce(security_base_context, message_nonce)
        )
        chacha_self_test = chacha20_rfc8439_self_test()
        chacha_stage_text = "\n".join(
            f"Stage {name}: counter={v['counter']}, 96-bit nonce={v['nonce96']}"
            for name, v in chacha_params["stages"].items()
        )

        if ber_experiment_source_bits is None:
            ber_experiment_source_bits = encrypted_bits.copy()

        # ============================
        # CHANNEL-AWARE DIGITAL JSCC CONTROLLER
        # ============================
        source_ratio = source_details["Selected Source Ratio"]
        k, m, modulation, jscc_details = select_digital_jscc_parameters(
            source_ratio=source_ratio,
            source_bits=len(original_data) * 8,
            encrypted_bits_count=len(encrypted_bits),
            snr_db=snr_db,
            target_ber=target_ber,
            channel_type=channel_type,
            rician_k_db=rician_k_db,
            link_frame_bits=LINK_FRAME_BITS,
        )

        # ============================
        # LINK LAYER: SEGMENTATION + CRC-32 + LDPC + SELECTIVE-REPEAT ARQ
        # The authenticated packet is split into frames of LINK_SEGMENT_BYTES.
        # Each frame carries a CRC-32 (error detection only, not security), is
        # encoded with the jointly selected IEEE 802.11n QC-LDPC code (n = 648),
        # modulated, soft-demodulated and min-sum decoded.  Frames
        # whose CRC fails are retransmitted (ideal ACK/NACK feedback) up to
        # MAX_TRANSMISSION_ATTEMPTS times.  After reassembly the end-to-end
        # HMAC is verified before decryption.  The selected (k, m, modulation)
        # and lengths are assumed to be signalled in a robust control header
        # (signalling overhead not simulated), as is standard for link adaptation.
        # ============================
        segments = [encrypted[i:i + LINK_SEGMENT_BYTES] for i in range(0, len(encrypted), LINK_SEGMENT_BYTES)]
        received_segments = []
        first_raw_errors = first_raw_bits = 0
        first_post_errors = first_post_bits = 0
        ldpc_iterations_total = 0.0
        ldpc_codewords_total = 0
        ldpc_failed_codewords = 0
        transmission_attempts = 0
        retransmissions = 0
        failed_frames = 0
        encoded_bits_one_pass = 0
        total_transmitted_bits = 0
        channel_metrics = None
        for frame_index, seg in enumerate(segments):
            frame = seg + zlib.crc32(seg).to_bytes(LINK_CRC_BYTES, "big")
            frame_bits = bytes_to_bits(frame)
            frame_coded, frame_len, _, _, _ = ldpc_encode_bits(frame_bits, k=k, m=m)
            coded_with_padding = len(frame_coded) + get_modulation_padding_bits(len(frame_coded), modulation)
            encoded_bits_one_pass += len(frame_coded)
            frame_ok = False
            for attempt in range(1, MAX_TRANSMISSION_ATTEMPTS + 1):
                transmission_attempts += 1
                total_transmitted_bits += coded_with_padding
                main_rng = np.random.default_rng(int.from_bytes(hashlib.sha256(
                    f"MAIN|{MASTER_SEED}|{idx}|{frame_index}|{attempt}".encode()).digest()[:8], "big"))
                _, rx_llrs, _, r_err, r_tot, channel_metrics = transmit_through_channel_soft(
                    frame_coded, modulation, snr_db,
                    channel_type=channel_type, rician_k_db=rician_k_db, rng=main_rng,
                )
                dec_bits, dec_stats = ldpc_decode_llrs(rx_llrs, frame_len, k=k, m=m)
                ldpc_iterations_total += dec_stats["mean_iterations"] * dec_stats["codewords"]
                ldpc_codewords_total += dec_stats["codewords"]
                ldpc_failed_codewords += dec_stats["failed_codewords"]
                _, p_err, p_tot = calculate_ber_bits(frame_bits, dec_bits)
                if attempt == 1:
                    first_raw_errors += r_err
                    first_raw_bits += r_tot
                    first_post_errors += p_err
                    first_post_bits += p_tot
                rx_frame = bits_to_bytes(dec_bits)[:len(frame)]
                if zlib.crc32(rx_frame[:-LINK_CRC_BYTES]).to_bytes(LINK_CRC_BYTES, "big") == rx_frame[-LINK_CRC_BYTES:]:
                    frame_ok = True
                    break
                retransmissions += 1
            if not frame_ok:
                failed_frames += 1
            received_segments.append(rx_frame[:-LINK_CRC_BYTES])

        decoded_encrypted = b"".join(received_segments)
        n_frames = len(segments)

        # First-transmission statistics characterise channel + LDPC (pre-ARQ).
        raw_errors, raw_total_bits = first_raw_errors, first_raw_bits
        raw_ber = raw_errors / raw_total_bits if raw_total_bits else 0.0
        post_errors, post_bits = first_post_errors, first_post_bits
        post_ber = post_errors / post_bits if post_bits else 0.0
        ldpc_mean_iterations = ldpc_iterations_total / ldpc_codewords_total if ldpc_codewords_total else 0.0

        # ============================
        # RECEIVER: END-TO-END MAC VERIFICATION -> DECRYPTION -> SOURCE DECODING
        # ============================
        delivered = False
        recovered_data = b""
        try:
            decrypted_jscc_source, received_message_nonce = secure_decrypt_packet(
                decoded_encrypted, sbox, key_bytes, base_context=security_base_context,
            )
            packet_auth_status = "PASSED"
            try:
                recovered_data = jscc_source_decode(decrypted_jscc_source)
                decompression_status = "Successful"
                delivered = True
            except Exception as e:
                decompression_status = f"Failed: {str(e)}"
        except PacketAuthenticationError:
            packet_auth_status = "FAILED"
            decompression_status = (
                f"Not decoded: end-to-end MAC failed ({failed_frames}/{n_frames} frames still "
                f"corrupted after {MAX_TRANSMISSION_ATTEMPTS} attempts each)"
            )

        signal_power = channel_metrics["Signal Power"]
        received_signal_power = channel_metrics["Received Signal Power"]
        noise_power = channel_metrics["Noise Power"]
        snr_linear = channel_metrics["SNR Linear"]
        avg_channel_power_gain = channel_metrics["Average Channel Power Gain"]
        min_channel_magnitude = channel_metrics["Minimum Channel Magnitude"]
        evm_percent = channel_metrics["EVM Percent"]
        arq_log_text = (
            f"Link Frames: {n_frames} x {LINK_SEGMENT_BYTES} B (+{LINK_CRC_BYTES} B CRC-32)\n"
            f"Retransmissions: {retransmissions}\n"
            f"Frames Failed After Max Attempts: {failed_frames}"
        )

        arr = np.frombuffer(recovered_data, dtype=np.uint8)
        expected = shape[0] * shape[1]
        if arr.size < expected:
            padded = np.zeros(expected, dtype=np.uint8)
            padded[:arr.size] = arr
            arr = padded
        arr = arr[:expected]
        rec = arr.reshape(shape)

        # ============================
        # ENCRYPTED IMAGE VIEW + SECURITY EVALUATION IMAGE
        # ============================
        # The communication ciphertext may correspond to compressed source bytes
        # and therefore may not have the same size as the original image.
        # For image-security metrics we use a dedicated RAW, length-preserving
        # encryption branch with the SAME S-box + ChaCha20 construction.
        enc_img = encrypt_raw_image_for_security_metrics(
            orig, key_bytes, image_index=idx, sbox=sbox
        )

        encrypted_gallery.append(Image.fromarray(enc_img.astype(np.uint8)))
        decrypted_gallery.append(Image.fromarray(rec.astype(np.uint8)))

        # ============================================================
        # CORRECT IMAGE QUALITY + SECURITY METRICS
        # ============================================================
        # 1) Original vs encrypted: describes how different the displayed
        #    same-size ciphertext image is from the plaintext image.
        encrypted_quality = image_quality_metrics(orig, enc_img)
        encrypted_ssim = encrypted_quality["SSIM"]
        encrypted_mse = encrypted_quality["MSE"]
        encrypted_psnr = encrypted_quality["PSNR"]

        # Plaintext-vs-ciphertext NPCR/UACI are reported only as descriptive
        # image-difference measures. They are NOT the standard differential
        # cryptanalysis test; the standard C1-vs-C2 test is calculated below.
        plaintext_cipher_npcr = float(npcr(orig, enc_img))
        plaintext_cipher_uaci = float(uaci(orig, enc_img))

        # 2) Original vs recovered: measures reconstruction/decryption quality.
        recovery_quality = image_quality_metrics(orig, rec)
        recovery_ssim = recovery_quality["SSIM"]
        recovery_mse = recovery_quality["MSE"]
        recovery_psnr = recovery_quality["PSNR"]

        # Entropy/correlation/histogram are evaluated on the encrypted image.
        encrypted_entropy = float(entropy(enc_img))
        enc_corr = adjacent_pixel_correlations(enc_img)
        hist_uniform = histogram_uniformity_metrics(enc_img)

        # Standard differential plaintext sensitivity:
        # P1 and P2 differ by exactly one pixel; both are encrypted with
        # the SAME key. NPCR and UACI are then calculated between C1 and C2.
        diff_test = differential_plaintext_sensitivity(
            orig, key_bytes, image_index=idx, sbox=sbox
        )
        differential_npcr = float(diff_test["NPCR"])
        differential_uaci = float(diff_test["UACI"])

        # Key sensitivity: same plaintext, keys differ by exactly one bit.
        key_test = key_sensitivity_metrics(
            orig, key_bytes, image_index=idx, sbox=sbox
        )
        if idx == 0:
            first_diff_test = diff_test
            first_key_test = key_test
            first_packet_info = (len(encrypted) * 8, source_details["Selected Source Ratio"], len(original_data) * 8)
        per_image_security_rows.append([
            idx, os.path.basename(str(path)), f"{shape[0]}x{shape[1]}", round(float(entropy(orig)), 6),
            round(encrypted_entropy, 6), round(enc_corr["Horizontal"], 8), round(enc_corr["Vertical"], 8),
            round(enc_corr["Diagonal"], 8), round(hist_uniform["Chi-Square"], 4), round(differential_npcr, 6),
            round(differential_uaci, 6), round(float(key_test["NPCR"]), 6), round(float(key_test["UACI"]), 6),
            round(recovery_psnr, 6) if np.isfinite(recovery_psnr) else "inf", round(recovery_ssim, 6),
            bool(np.array_equal(orig, rec)), source_details["Source Mode"], modulation, LDPC_RATE_LABELS[(k, m)],
            raw_errors, raw_total_bits, post_errors, post_bits, retransmissions, delivered,
        ])
        artifact_image_records.append((f"upload_{idx}:{os.path.basename(str(path))}", "user-supplied image",
                                       shape, orig, "converted to 8-bit grayscale (PIL mode 'L')", idx))

        # ============================
        # SBOX REPORT
        # ============================
        sbox_seed = derive_image_sbox_seed(key_bytes, idx)
        sm = compute_sbox_metrics(sbox)
        gen = sbox_generation_info(sbox_seed)
        cp = gen['chaotic_params']
        sbox_report = f"""
SINGLE S-BOX
Generation Method: SHA-256 key seed + coupled logistic maps -> affine transformation of GF(2^8) inversion (no PSO, no cascade)
Construction: S(x) = A2 * INV(A1 * x XOR c1) XOR c2,  c1={gen['affine_params']['c1']}, c2={gen['affine_params']['c2']}
Seed (64-bit): {sbox_seed}
Chaotic parameters: x0={cp[0]:.6f}, r1={cp[1]:.6f}, y0={cp[2]:.6f}, r2={cp[3]:.6f}, mix={cp[4]:.2f}
Nonlinearity (vectorial, min over 255 components): {sm['Nonlinearity']:.0f}
Nonlinearity (8 coordinate functions) min/avg/max: {sm['Nonlinearity Coordinate Min']:.0f} / {sm['Nonlinearity Coordinate Avg']:.2f} / {sm['Nonlinearity Coordinate Max']:.0f}
Differential Uniformity: {sm['Differential Uniformity']}  (DP = {sm['Differential Probability (DP)']:.6f})
LAP (LP): {sm['LAP']:.6f}
Avalanche (mean flipped output bits): {sm['Avalanche']:.6f}  (SAC mean {sm['SAC Mean']:.6f}, max |SAC-0.5| {sm['SAC Max Deviation']:.6f})
Bit Independence (BIC-SAC): {sm['Bit Independence']:.6f}
BIC-NL min/avg: {sm['BIC-NL Min']:.0f} / {sm['BIC-NL Avg']:.2f}
Bijective: {sm['Bijective']}
Fixed Points: {sm['Fixed Points']}   Opposite Fixed Points: {sm['Opposite Fixed Points']}
"""

        # ============================
        # COMMUNICATION METRICS
        # ============================
        payload_bits = len(original_data) * 8
        huffman_bits = source_details["Huffman Bytes"] * 8
        jscc_source_bits = len(jscc_source_bytes) * 8
        encrypted_bits_count = len(encrypted) * 8
        encoded_bits = encoded_bits_one_pass
        selected_bits_per_symbol = bits_per_symbol(modulation)
        modulation_padding_bits = get_modulation_padding_bits(encoded_bits, modulation)
        # Bit Rate = on-air coded bit rate; time covers every ARQ attempt.
        transmission_time = total_transmitted_bits / bit_rate if bit_rate > 0 else 0
        delivered_payload_bits = payload_bits if delivered else 0
        useful_throughput = delivered_payload_bits / transmission_time if transmission_time > 0 else 0
        source_throughput = (jscc_source_bits if delivered else 0) / transmission_time if transmission_time > 0 else 0
        encoded_throughput = total_transmitted_bits / transmission_time if transmission_time > 0 else 0
        ldpc_overhead = ((encoded_bits - encrypted_bits_count) / encrypted_bits_count) * 100 if encrypted_bits_count > 0 else 0
        error_correction_text = (
            f"{((raw_errors - post_errors) / raw_errors) * 100:.2f} %"
            if raw_errors > 0 else "N/A (no raw errors in first transmissions)"
        )
        symbol_count = int(np.ceil(encoded_bits / selected_bits_per_symbol)) if selected_bits_per_symbol > 0 else 0
        symbol_rate = bit_rate / selected_bits_per_symbol if selected_bits_per_symbol > 0 else 0
        estimated_bandwidth = symbol_rate
        net_throughput = (encrypted_bits_count if delivered else 0) / transmission_time if transmission_time > 0 else 0
        gross_spectral_efficiency = selected_bits_per_symbol
        net_spectral_efficiency = net_throughput / estimated_bandwidth if estimated_bandwidth > 0 else 0
        useful_spectral_efficiency = useful_throughput / estimated_bandwidth if estimated_bandwidth > 0 else 0
        channel_reliability_before_ldpc = (1 - raw_ber) * 100
        post_ldpc_reliability = (1 - post_ber) * 100
        target_ber_status = ber_target_status(post_errors, post_bits, target_ber)
        coding_rate = k / (k + m)

        report += f"""

==================================================
IMAGE {idx+1}
==================================================

--- PROPOSED DIGITAL JSCC PIPELINE ---
Image/Data
↓
Adaptive Source Representation: {source_details['Source Mode']}
↓
Security Layer: SHA256 Key + Chaotic Map + Single Affine S-box (GF(2^8) inversion) + Bidirectional Diffusion + ChaCha20 Keystream XOR + HMAC-SHA256 tag
↓
Digital JSCC Controller: Source Ratio + Packet Size + SNR + Target BER
↓
Adaptive Channel Coding: IEEE 802.11n QC-LDPC, n={k+m}, k={k}, parity={m}, Z={LDPC_Z}, R={LDPC_RATE_LABELS[(k, m)]} (soft-decision normalized min-sum)
↓
Adaptive Modulation: {modulation}
↓
Channel: {channel_type}
↓
Perfect-CSI Equalization (for fading channels) + Demodulation
↓
LDPC Channel Decoding using same k={k}, m={m}
↓
ChaCha20 XOR Reversal + Inverse Bidirectional Diffusion + S-box Decryption
↓
Adaptive Source Decoding
↓
Recovered Data

--- IMAGE AND SOURCE REPRESENTATION ---
Shape: {shape}
Original Bytes: {len(original_data)}
Huffman Bytes: {source_details['Huffman Bytes']}
JSCC Source Bytes: {source_details['JSCC Source Bytes']}
Encrypted Packet Bytes (includes {MESSAGE_NONCE_BYTES}-byte nonce + {MAC_TAG_BYTES}-byte MAC tag): {len(encrypted)}
Message Nonce Bytes: {MESSAGE_NONCE_BYTES}
Message Nonce (hex): {message_nonce.hex()}

--- CHACHA20 PARAMETERS (exact values used for this packet) ---
Variant: IETF ChaCha20, 20 rounds (RFC 8439); RFC 8439 test vector reproduced: {chacha_self_test}
Key: SHA-256("CHACHA20_KEY|" || secret) = {chacha_params['key_bits']} bits (fingerprint {chacha_params['key_fingerprint']})
Nonce: first 96 bits of SHA-256("CHACHA20_NONCE|" || secret || "|" || context || stage)
Block Counter: {CHACHA20_COUNTER_BITS} bits, initial value {CHACHA20_INITIAL_COUNTER}
{chacha_stage_text}
Huffman Ratio: {source_details['Huffman Ratio']:.6f}
Selected Source Ratio: {source_details['Selected Source Ratio']:.6f}
Source Saving: {source_details['Source Saving']*100:.2f} %
Source Selection Reason: {source_details['Source Reason']}

--- ORIGINAL VS ENCRYPTED IMAGE METRICS ---
Encrypted-Image Evaluation Branch: RAW pixels encrypted with the same S-box + bidirectional diffusion + ChaCha20 construction
SSIM Original vs Encrypted: {encrypted_ssim:.6f}
MSE Original vs Encrypted: {encrypted_mse:.6f}
PSNR Original vs Encrypted: {encrypted_psnr:.6f} dB
NPCR Original vs Encrypted: {plaintext_cipher_npcr:.6f} %  [descriptive only; not differential NPCR]
UACI Original vs Encrypted: {plaintext_cipher_uaci:.6f} %  [descriptive only; not differential UACI]

--- RECOVERY QUALITY METRICS: ORIGINAL VS RECOVERED ---
SSIM Original vs Recovered: {recovery_ssim:.6f}
MSE Original vs Recovered: {recovery_mse:.6f}
PSNR Original vs Recovered: {recovery_psnr:.6f} dB
Recovered Correctly: {np.array_equal(orig, rec)}

--- ENCRYPTED IMAGE SECURITY METRICS ---
Entropy Original: {entropy(orig):.6f} bits/pixel
Entropy Encrypted: {encrypted_entropy:.6f} bits/pixel

Adjacent-Pixel Correlation Encrypted (Horizontal): {enc_corr['Horizontal']:.8f}
Adjacent-Pixel Correlation Encrypted (Vertical): {enc_corr['Vertical']:.8f}
Adjacent-Pixel Correlation Encrypted (Diagonal): {enc_corr['Diagonal']:.8f}

Histogram Chi-Square Encrypted (lower is better): {hist_uniform['Chi-Square']:.6f}
Histogram Normalized Chi-Square Encrypted (lower is better): {hist_uniform['Normalized Chi-Square']:.8f}
Histogram Uniformity Score Encrypted (1.0 is ideal): {hist_uniform['Uniformity Score']:.8f}

--- STANDARD DIFFERENTIAL ENCRYPTION METRICS: C1 VS C2 ---
Test: P2 differs from P1 by exactly one pixel (+1 intensity).
Both plaintext images are encrypted with the SAME key.
NPCR and UACI are calculated between the resulting ciphertext images C1 and C2.
Changed Pixel (row, col): {diff_test['Changed Pixel']}
NPCR C1 vs C2: {differential_npcr:.6f} %
UACI C1 vs C2: {differential_uaci:.6f} %

--- KEY SENSITIVITY ---
Test: encrypt the same plaintext with two keys differing by exactly one bit
Key Bit Difference: {key_test['Key Bit Difference']}
Ciphertext NPCR under 1-bit key change: {key_test['NPCR']:.6f} %
Ciphertext UACI under 1-bit key change: {key_test['UACI']:.6f} %

--- DIGITAL JSCC MODEL ---
Digital JSCC Mode: YES
Adaptive Source Representation: YES
Adaptive LDPC Coding Rate: YES
Adaptive Modulation Mode: YES
Selected LDPC: IEEE 802.11n QC-LDPC, n={k+m}, k={k}, parity={m}, Z={LDPC_Z}, R={LDPC_RATE_LABELS[(k, m)]} = {coding_rate:.6f}
LDPC Decoder: normalized min-sum, scaling {LDPC_MIN_SUM_SCALE}, max {LDPC_MAX_ITER} iterations, early stop on zero syndrome
Predicted LLR Mutual Information: {jscc_details['Predicted LLR Mutual Information']:.4f}
Predicted Codeword Error Rate: {jscc_details['Predicted Codeword Error Rate']:.3e}
Security: Single key-dependent S-box + bidirectional plaintext-dependent diffusion + ChaCha20 from SHA-256-derived 256-bit key
Integrity: Encrypt-then-MAC, HMAC-SHA256 ({MAC_TAG_BYTES}-byte tag)
Fresh Message Nonce: YES ({MESSAGE_NONCE_BYTES} bytes, transmitted with ciphertext)
Selected Modulation: {modulation}
Selection Factors: Source Ratio + Source Packet Size + LDPC Rate + SNR + Target BER
Source Class: {jscc_details['Source Class']}
Source Packet Class: {jscc_details['Source Packet Class']}
LDPC Packet Class: {jscc_details['LDPC Packet Class']}
Estimated LDPC Packet Bits: {jscc_details['Estimated LDPC Packet Bits']}
Coding Reason: {jscc_details['Coding Reason']}
Modulation Reason: {jscc_details['Modulation Reason']}
Digital JSCC Rule: {jscc_details['Digital JSCC Rule']}
Target BER: {target_ber:.2e}
Target BER Status After LDPC: {target_ber_status}
Reliability Class: {jscc_details['Reliability Class']}
Controller Channel Model: {jscc_details['Channel Model Used By Controller']}
Predicted Raw BER (selected): {jscc_details['Predicted Raw BER']:.3e}
Predicted Post-LDPC BER (selected): {jscc_details['Predicted Post-LDPC BER']:.3e}
Link Frame Bits: {jscc_details['Link Frame Bits']}
Predicted Frame Success Probability: {jscc_details['Predicted Packet Success Probability']:.6f}
Predicted ARQ Goodput: {jscc_details['Predicted Goodput (info bits/symbol)']:.4f} info bits/symbol
Spectral Efficiency: {jscc_details['Spectral Efficiency (info bits/symbol)']:.4f} info bits/symbol
Bits per Symbol: {selected_bits_per_symbol}
Channel: {channel_type}
Rician K Factor: {rician_k_db:.2f} dB (used only for Rician)
Receiver CSI: Perfect one-tap equalization for Rayleigh/Rician
Input SNR: {snr_db:.2f} dB
SNR Linear: {snr_linear:.6f}
Signal Power: {signal_power:.6f}
Received Signal Power Before Equalization: {received_signal_power:.6f}
Noise Power: {noise_power:.6f}
Average Channel Power Gain |h|^2: {avg_channel_power_gain:.6f}
Minimum Channel Magnitude |h|: {min_channel_magnitude:.8f}
Median EVM after Equalization: {evm_percent:.6f} %

--- ARQ / PACKET DELIVERY ---
End-to-End Packet Authentication (HMAC): {packet_auth_status}
Packet Delivered: {delivered}
Frame Transmissions: {transmission_attempts} (max {MAX_TRANSMISSION_ATTEMPTS} per frame; selective-repeat ARQ, ideal ACK/NACK feedback)
{arq_log_text}

--- BER AND RELIABILITY METRICS (first transmission of every frame, i.e. before ARQ) ---
Raw Channel BER Before LDPC Decoding: {raw_ber:.8f}
Raw Bit Errors: {raw_errors}
Raw Compared Bits: {raw_total_bits}
Channel Reliability Before LDPC: {channel_reliability_before_ldpc:.6f} %

Post-LDPC BER After Decoding: {post_ber:.8f}
Post-LDPC Bit Errors: {post_errors}
Post-LDPC Compared Bits: {post_bits}
Post-LDPC Reliability: {post_ldpc_reliability:.6f} %
LDPC Codewords Decoded (all attempts): {ldpc_codewords_total}
LDPC Mean Iterations per Codeword: {ldpc_mean_iterations:.2f}
LDPC Codewords Not Converged: {ldpc_failed_codewords}
Delivered BER After ARQ + CRC + MAC: {'0 (every frame CRC-verified and end-to-end HMAC passed)' if delivered else 'N/A (packet not delivered)'}
Error Correction Rate: {error_correction_text}

--- TRANSMISSION, THROUGHPUT, AND SPECTRAL EFFICIENCY METRICS ---
Payload Bits: {payload_bits}
Huffman Bits: {huffman_bits}
JSCC Source Bits: {jscc_source_bits}
Encrypted Bits: {encrypted_bits_count}
LDPC Encoded Bits: {encoded_bits}
Modulation Padding Bits: {modulation_padding_bits}
Symbol Count: {symbol_count}
Bit Rate: {bit_rate:.2f} bps
LDPC Encoded Bits, one pass over all frames: {encoded_bits}
Total Transmitted Bits (all ARQ attempts): {total_transmitted_bits}
Transmission Time (all attempts): {transmission_time:.6f} sec
Useful Throughput: {useful_throughput:.2f} bps
JSCC Source Throughput: {source_throughput:.2f} bps
Net Throughput: {net_throughput:.2f} bps
Encoded Throughput: {encoded_throughput:.2f} bps
Symbol Rate: {symbol_rate:.2f} symbols/sec
Estimated Bandwidth: {estimated_bandwidth:.2f} Hz
Gross Spectral Efficiency: {gross_spectral_efficiency:.6f} bits/s/Hz
Net Spectral Efficiency: {net_spectral_efficiency:.6f} bits/s/Hz
Useful Spectral Efficiency: {useful_spectral_efficiency:.6f} bits/s/Hz
LDPC Overhead: {ldpc_overhead:.2f} %

--- RECEIVER STATUS ---
Source Decoding: {decompression_status}
MSE Original vs Recovered: {recovery_mse:.6f}
PSNR Original vs Recovered: {recovery_psnr:.6f} dB
SSIM Original vs Recovered: {recovery_ssim:.6f}
Recovered Correctly: {np.array_equal(orig, rec)}

--- S-BOX METRICS ---
{sbox_report}
"""

    # ============================================================
    # SOURCE-ADAPTATION EXPERIMENT (run once per Submit)
    # ============================================================
    # Use the first uploaded image as the dimensional/template reference and
    # create controlled low/medium/high-entropy cases. The experiment reuses the
    # exact existing source selector and channel-parameter controller.
    if len(original_gallery) > 0:
        source_adaptation_table, source_adaptation_report = run_source_adaptation_experiment(
            np.asarray(original_gallery[0], dtype=np.uint8),
            key=key,
            snr_db=snr_db,
            target_ber=target_ber,
            bit_rate=bit_rate,
            channel_type=channel_type,
            rician_k_db=rician_k_db,
        )
        report += source_adaptation_report

    # ============================================================
    # AUTOMATIC BER-vs-SNR EXPERIMENTS (run once per Submit)
    # ============================================================
    raw_ber_figure = None
    post_ldpc_ber_figure = None

    if ber_experiment_source_bits is not None and len(ber_experiment_source_bits) > 0:
        experiment_bits = _prepare_ber_experiment_bits(ber_experiment_source_bits)

        # Experiment 1: no LDPC; direct modulation/AWGN/demodulation BER.
        raw_snr_values, raw_ber_results = raw_ber_vs_snr_experiment(
            experiment_bits,
            key=key,
        )
        raw_ber_figure = make_ber_figure(
            raw_snr_values,
            raw_ber_results,
            title="Experiment 1: Raw BER vs SNR (No LDPC)",
            bit_count=len(experiment_bits),
            trials=BER_EXPERIMENT_TRIALS,
        )

        # Experiment 2: same modulation comparison after a FIXED LDPC R=2/3.
        post_snr_values, post_ldpc_results = post_ldpc_ber_vs_snr_experiment(
            experiment_bits,
            key=key,
            ldpc_seed=ldpc_seed,
        )
        post_ldpc_ber_figure = make_ber_figure(
            post_snr_values,
            post_ldpc_results,
            title="Experiment 2: Post-LDPC BER vs SNR (IEEE 802.11n LDPC, n=648, R=2/3)",
            bit_count=len(experiment_bits),
            trials=BER_EXPERIMENT_TRIALS,
        )

        report += f"""

==================================================
AUTOMATIC COMMUNICATION EXPERIMENTS
==================================================
The SNR slider above is used only for the normal adaptive image transmission.
The following two experiments automatically sweep SNR from
{BER_EXPERIMENT_SNR_DB[0]:.1f} to {BER_EXPERIMENT_SNR_DB[-1]:.1f} dB in 2-dB steps.
The Target BER input is NOT used to calculate these forced-modulation curves.
Each BER point is the average of {BER_EXPERIMENT_TRIALS} reproducible AWGN trials.
Experiment source: first uploaded image's actual encrypted payload bits.
Bits used per trial: {len(experiment_bits)}
Measurement floor: with 0 observed errors in {len(experiment_bits) * BER_EXPERIMENT_TRIALS} bits per point,
the 95% upper bound on BER is {ber_upper_bound_95(0, len(experiment_bits) * BER_EXPERIMENT_TRIALS):.2e};
BER values below this floor cannot be claimed from these curves.

--- EXPERIMENT 1: RAW BER VS SNR ---
Purpose: compare BPSK, QPSK, and 16QAM without LDPC coding.
Measurement point: immediately after AWGN demodulation.

{format_ber_experiment_table(raw_snr_values, raw_ber_results)}

--- EXPERIMENT 2: POST-LDPC BER VS SNR ---
Purpose: compare BPSK, QPSK, and 16QAM after the SAME LDPC code.
Fixed LDPC: IEEE 802.11n QC-LDPC, n={BER_EXPERIMENT_LDPC_K + BER_EXPERIMENT_LDPC_M}, k={BER_EXPERIMENT_LDPC_K}, parity={BER_EXPERIMENT_LDPC_M}, R={BER_EXPERIMENT_LDPC_K/(BER_EXPERIMENT_LDPC_K + BER_EXPERIMENT_LDPC_M):.6f}, soft-decision min-sum
Measurement point: after LDPC decoding against the original experiment bits.

{format_ber_experiment_table(post_snr_values, post_ldpc_results)}

NOTE: Exact measured BER=0 is retained in the report.  For logarithmic plotting
only, zero-BER points are displayed at a half-error visualization floor.

--- PAIRED UNCODED vs CODED BER AND IMPROVEMENT (Experiment 1 vs Experiment 2) ---
{format_paired_ber_improvement(raw_snr_values, raw_ber_results, post_ldpc_results, len(experiment_bits) * BER_EXPERIMENT_TRIALS, BER_EXPERIMENT_MODULATIONS)}
"""

        # ============================================================
        # EXPERIMENT 4: AWGN / RAYLEIGH / RICIAN COMPARISON
        # ============================================================
        # Same bits, same QPSK, same LDPC R=2/3 for all three channels.
        (
            channel_snr_values,
            channel_raw_results,
            channel_post_results,
            channel_condition_table,
        ) = channel_condition_ber_experiment(
            experiment_bits,
            key=key,
            ldpc_seed=ldpc_seed,
            target_ber=target_ber,
            rician_k_db=rician_k_db,
        )

        channel_raw_ber_figure = make_channel_ber_figure(
            channel_snr_values,
            channel_raw_results,
            title=(
                "Experiment 4A: Pre-LDPC BER vs SNR — "
                "AWGN / Rayleigh / Rician (QPSK)"
            ),
            bit_count=len(experiment_bits),
            trials=CHANNEL_EXPERIMENT_TRIALS,
        )

        channel_post_ldpc_ber_figure = make_channel_ber_figure(
            channel_snr_values,
            channel_post_results,
            title=(
                "Experiment 4B: Post-LDPC BER vs SNR (QPSK, 802.11n LDPC R=2/3)"
            ),
            bit_count=len(experiment_bits),
            trials=CHANNEL_EXPERIMENT_TRIALS,
        )

        channel_ber_before_table, channel_ber_after_table = build_channel_ber_tables(
            channel_snr_values,
            channel_raw_results,
            channel_post_results,
            info_bits_per_point=len(experiment_bits) * CHANNEL_EXPERIMENT_TRIALS,
        )

        report += f"""

==================================================
EXPERIMENT 4: CHANNEL-CONDITION EVALUATION
==================================================
Purpose: compare AWGN, Rayleigh, and Rician conditions without changing source bits,
modulation, or channel code. This isolates the channel-model effect.

Fixed modulation: {CHANNEL_EXPERIMENT_MODULATION}
Fixed LDPC: IEEE 802.11n QC-LDPC, n={BER_EXPERIMENT_LDPC_K + BER_EXPERIMENT_LDPC_M}, k={BER_EXPERIMENT_LDPC_K}, parity={BER_EXPERIMENT_LDPC_M}, R={BER_EXPERIMENT_LDPC_K/(BER_EXPERIMENT_LDPC_K + BER_EXPERIMENT_LDPC_M):.6f}, soft-decision min-sum
Rician K factor: {rician_k_db:.2f} dB
Fading model: independent flat fading per symbol
Receiver assumption: perfect CSI with one-tap equalization
Trials per SNR/channel: {CHANNEL_EXPERIMENT_TRIALS}

Measured factors:
1) Raw BER before LDPC decoding
2) Post-LDPC BER
3) Raw and post-LDPC reliability
4) Bit errors before/after LDPC
5) Mean LDPC min-sum decoder iterations
6) Median EVM after equalization (mean EVM diverges under Rayleigh)
7) Mean channel power gain |h|^2
8) Packet success rate and target-BER status (95% Clopper-Pearson bound)

--- TABLE 4A: BER BEFORE LDPC DECODING (QPSK) ---
{format_text_table(CHANNEL_BER_BEFORE_HEADERS, channel_ber_before_table)}

--- TABLE 4B: BER AFTER LDPC DECODING (QPSK, IEEE 802.11n LDPC R=2/3, {len(experiment_bits) * CHANNEL_EXPERIMENT_TRIALS:,} information bits per point) ---
{format_text_table(CHANNEL_BER_AFTER_HEADERS, channel_ber_after_table)}

--- BER SUMMARY ACROSS CHANNELS ---
{format_channel_ber_table(channel_snr_values, channel_raw_results, channel_post_results)}

--- PAIRED BER BEFORE vs AFTER LDPC AND IMPROVEMENT (per channel) ---
{format_paired_ber_improvement(channel_snr_values, channel_raw_results, channel_post_results, len(experiment_bits) * CHANNEL_EXPERIMENT_TRIALS, CHANNEL_EXPERIMENT_CHANNELS)}

--- FULL CHANNEL METRICS TABLE ---
{format_channel_full_metrics_table(channel_condition_table)}
"""

    # ============================================================
    # EXPERIMENT 5: NIST SP 800-22 RANDOMNESS
    # EXPERIMENT 6: ATTACK-ORIENTED SECURITY EVALUATION
    # Run once on the first uploaded image to keep runtime manageable.
    # ============================================================
    if first_security_test_image is not None:
        nist_table, nist_report = nist_sp800_22_evaluation(
            first_security_test_image,
            key_bytes,
            image_index=0,
            target_bits=NIST_SEQUENCE_BITS,
            sbox=first_security_sbox,
        )
        attack_table, attack_report, attack_trials_csv_path = cryptanalytic_attack_evaluation(
            first_security_test_image,
            key_bytes,
            image_index=0,
            number_of_trials=ATTACK_TRIALS,
            sbox=first_security_sbox,
        )
        attack_csv_path = save_attack_results_csv(attack_table)
        report += f"""

==================================================
EXPERIMENT 5: NIST SP 800-22 REV. 1A RANDOMNESS EVALUATION
==================================================
{nist_report}

==================================================
EXPERIMENT 6: SECURITY ANALYSIS AGAINST COMMON ATTACK CLASSES
==================================================
{attack_report}
Attack summary CSV saved to: {attack_csv_path}\nDetailed attack-trial CSV saved to: {attack_trials_csv_path}

Important: statistical/randomness and image-security metrics provide empirical evidence only.
They do not constitute a formal proof of resistance against every possible attack.
"""

    # ============================================================
    # EXPERIMENT 7: SYSTEMATIC ABLATION STUDY (first uploaded image)
    # ============================================================
    ablation_security_table = []
    ablation_source_table = []
    ablation_link_table = []
    ablation_security_figure = None
    ablation_link_figure = None
    if first_security_test_image is not None:
        ablation_security_table, abl_raw, abl_shape = security_ablation_experiment(
            first_security_test_image, key_bytes, image_index=0, sbox=first_security_sbox,
        )
        ablation_security_figure = make_security_ablation_figure(abl_raw)
        ablation_source_table = source_ablation_experiment(
            np.asarray(original_gallery[0], dtype=np.uint8), key, snr_db, target_ber, bit_rate,
            channel_type=channel_type, rician_k_db=rician_k_db,
        )
        (abl_snr, abl_curves, _, ablation_link_table,
         abl_mode, abl_packet_bytes) = link_ablation_experiment(
            first_security_test_image, key_bytes, target_ber, image_index=0,
            sbox=first_security_sbox, rician_k_db=rician_k_db,
        )
        ablation_link_figure = make_link_ablation_figure(abl_snr, abl_curves)
        report += format_ablation_report(
            ablation_security_table, ablation_source_table, ablation_link_table,
            abl_mode, abl_packet_bytes, abl_shape,
        )

    # ============================================================
    # EXPERIMENT 8: ADAPTIVE-CONTROLLER EVALUATION (first uploaded image)
    # ============================================================
    controller_trajectory_table = []
    controller_boundary_table = []
    controller_trajectory_figure = None
    controller_policy_figure = None
    controller_boundary_figure = None
    if first_security_test_image is not None:
        ctrl_res = controller_trajectory_experiment(
            first_security_test_image, key_bytes, target_ber, image_index=0,
            sbox=first_security_sbox, rician_k_db=rician_k_db,
        )
        controller_trajectory_table = ctrl_res["rows"]
        controller_trajectory_figure = make_controller_trajectory_figure(ctrl_res)
        controller_policy_figure = make_controller_policy_bar_figure(ctrl_res)
        controller_boundary_table, ctrl_records = controller_boundary_experiment(
            first_security_test_image, key_bytes, target_ber, image_index=0,
            sbox=first_security_sbox, rician_k_db=rician_k_db,
        )
        controller_boundary_figure = make_controller_boundary_figure(ctrl_records, target_ber)
        report += format_controller_report(ctrl_res, controller_boundary_table, ctrl_records)

    # ============================================================
    # EXPERIMENT 9: REPRODUCIBILITY AND STATISTICAL DISPERSION
    # ============================================================
    repro_env_rows = software_environment()
    repro_exp_rows = experiment_configuration(
        first_security_test_image.shape if first_security_test_image is not None else None)
    repro_manifest_path = save_reproducibility_manifest(repro_env_rows, repro_exp_rows)
    sbox_stat_rows, sbox_stat_vals = sbox_statistics_over_keys()
    sbox_stat_figure = make_sbox_statistics_figure(sbox_stat_vals)
    dispersion_rows, dispersion_per_image, dispersion_acc = security_dispersion_experiment()
    dispersion_runs = dispersion_acc["runs"]
    ber_ci_table = []
    if ber_experiment_source_bits is not None and len(ber_experiment_source_bits) > 0:
        nb = len(experiment_bits)
        ber_ci_table += ber_ci_rows("Exp. 1 raw (AWGN)", raw_snr_values, raw_ber_results,
                                    nb * BER_EXPERIMENT_TRIALS, BER_EXPERIMENT_MODULATIONS)
        ber_ci_table += ber_ci_rows("Exp. 2 post-LDPC (AWGN)", post_snr_values, post_ldpc_results,
                                    nb * BER_EXPERIMENT_TRIALS, BER_EXPERIMENT_MODULATIONS)
        ber_ci_table += ber_ci_rows("Exp. 4 raw (QPSK)", channel_snr_values, channel_raw_results,
                                    len(ldpc_encode_bits(experiment_bits, k=BER_EXPERIMENT_LDPC_K,
                                                         m=BER_EXPERIMENT_LDPC_M)[0]) * CHANNEL_EXPERIMENT_TRIALS,
                                    CHANNEL_TABLE_ORDER)
        ber_ci_table += ber_ci_rows("Exp. 4 post-LDPC (QPSK)", channel_snr_values, channel_post_results,
                                    nb * CHANNEL_EXPERIMENT_TRIALS, CHANNEL_TABLE_ORDER)
    report += format_reproducibility_report(
        repro_env_rows, repro_exp_rows, sbox_stat_rows, dispersion_rows, dispersion_per_image,
        ber_ci_table, repro_manifest_path,
    )

    # ============================================================
    # EXPERIMENT 10: MATCHED COMPARISON WITH BASELINES
    # ============================================================
    comparison_security_table, _cmp_raw, comparison_trials = comparison_security_experiment(key_bytes)
    cmp_snr, cmp_curves, comparison_link_table = comparison_link_experiment(
        key_bytes, target_ber, rician_k_db=rician_k_db)
    comparison_link_figure = make_comparison_link_figure(cmp_snr, cmp_curves)
    report += format_comparison_report(comparison_security_table, comparison_link_table)

    # ============================================================
    # EXPERIMENT 11: GENERALIZATION OVER A DIVERSE IMAGE SET
    # ============================================================
    gen = generalization_experiment(key_bytes, target_ber, dataset_dir=dataset_dir, rician_k_db=rician_k_db)
    report += format_generalization_report(gen)

    # ============================================================
    # REPRODUCIBILITY ARTIFACT (folder + ZIP with every input and raw result)
    # ============================================================
    art = os.path.abspath(ARTIFACT_DIR)
    for name in SECURITY_DISPERSION_IMAGES:
        try:
            from skimage import data as _skd
            _orig = getattr(_skd, name)()
            artifact_image_records.append((name, "scikit-image data module", _orig.shape[:2],
                                           load_standard_test_image(name), f"grayscale + bicubic resize to "
                                           f"{SECURITY_DISPERSION_SIDE}x{SECURITY_DISPERSION_SIDE}", None))
        except Exception:
            pass
    pb, sr, pl = first_packet_info if first_packet_info else (LINK_FRAME_BITS, 1.0, LINK_FRAME_BITS)
    export_static_artifact(art, key_bytes, artifact_image_records, pb, sr, pl, target_ber, rician_k_db)
    R = os.path.join(art, "results")
    _wcsv(os.path.join(R, "per_image_main_results.csv"),
          ["image_index", "file", "shape", "plain_entropy", "cipher_entropy", "corr_h", "corr_v", "corr_d", "chi_square",
           "npcr", "uaci", "key_npcr", "key_uaci", "recovery_psnr", "recovery_ssim", "recovered_exactly", "source_mode",
           "modulation", "ldpc_rate", "raw_bit_errors", "raw_bits", "post_ldpc_bit_errors", "post_ldpc_bits",
           "retransmissions", "delivered"], per_image_security_rows)
    if ber_experiment_source_bits is not None and len(ber_experiment_source_bits) > 0:
        nb = len(experiment_bits)
        export_ber_arrays(art, "exp1_raw_ber_awgn", raw_snr_values, raw_ber_results, nb * BER_EXPERIMENT_TRIALS,
                          BER_EXPERIMENT_MODULATIONS)
        export_ber_arrays(art, "exp2_post_ldpc_ber_awgn", post_snr_values, post_ldpc_results,
                          nb * BER_EXPERIMENT_TRIALS, BER_EXPERIMENT_MODULATIONS)
        ncoded = len(ldpc_encode_bits(experiment_bits, k=BER_EXPERIMENT_LDPC_K, m=BER_EXPERIMENT_LDPC_M)[0])
        export_ber_arrays(art, "exp4_raw_ber_channels", channel_snr_values, channel_raw_results,
                          ncoded * CHANNEL_EXPERIMENT_TRIALS, CHANNEL_EXPERIMENT_CHANNELS)
        export_ber_arrays(art, "exp4_post_ldpc_ber_channels", channel_snr_values, channel_post_results,
                          nb * CHANNEL_EXPERIMENT_TRIALS, CHANNEL_EXPERIMENT_CHANNELS)
        _wcsv(os.path.join(R, "exp4_full_metrics.csv"), CHANNEL_EXPERIMENT_HEADERS, channel_condition_table)
    _wcsv(os.path.join(R, "exp3_source_adaptation.csv"), SOURCE_ADAPTATION_HEADERS, source_adaptation_table)
    _wcsv(os.path.join(R, "exp5_nist_sp800_22.csv"), NIST_HEADERS, nist_table)
    _wcsv(os.path.join(R, "exp6_attack_summary.csv"), ATTACK_HEADERS, attack_table)
    if attack_trials_csv_path and os.path.exists(attack_trials_csv_path):
        _shutil.copy(attack_trials_csv_path, os.path.join(R, "exp6_attack_trials.csv"))
    _wcsv(os.path.join(R, "exp7_security_ablation.csv"), ABLATION_SECURITY_HEADERS, ablation_security_table)
    _wcsv(os.path.join(R, "exp7_source_ablation.csv"), ABLATION_SOURCE_HEADERS, ablation_source_table)
    _wcsv(os.path.join(R, "exp7_link_ablation.csv"), ABLATION_LINK_HEADERS, ablation_link_table)
    _wcsv(os.path.join(R, "exp8_policy_summary.csv"), CONTROLLER_TRAJECTORY_HEADERS, controller_trajectory_table)
    _wcsv(os.path.join(R, "exp8_boundary.csv"), CONTROLLER_BOUNDARY_HEADERS, controller_boundary_table)
    if first_security_test_image is not None:
        pp = []
        for (ch, pol), lst in ctrl_res["per_packet"].items():
            for t, st in enumerate(lst):
                pp.append([ch, pol, t, round(float(ctrl_res["snr"][t]), 4), f"{st['mod']} R={LDPC_RATE_LABELS[(st['k'], st['m'])]}",
                           st["symbols"], st["retx"], st["first_bits"], st["first_errors"], st["ok"]])
        _wcsv(os.path.join(R, "exp8_per_packet.csv"),
              ["channel", "policy", "packet", "snr_db", "mode", "symbols", "retransmissions", "first_tx_bits",
               "first_tx_bit_errors", "delivered"], pp)
    _wcsv(os.path.join(R, "exp9b_sbox_statistics_summary.csv"), SBOX_STAT_HEADERS, sbox_stat_rows)
    _wcsv(os.path.join(R, "exp9b_sbox_per_key.csv"),
          ["key_hex", "NL", "NL_coord_min", "DU", "LAP", "SAC_mean", "SAC_max_dev", "BIC_SAC", "BIC_NL_min",
           "fixed_points", "opposite_fixed_points", "generation_ms"],
          zip(sbox_stat_vals["key_hex"], sbox_stat_vals["nl"], sbox_stat_vals["nl_coord_min"], sbox_stat_vals["du"],
              sbox_stat_vals["lap"], sbox_stat_vals["sac_mean"], sbox_stat_vals["sac_dev"], sbox_stat_vals["bic"],
              sbox_stat_vals["bicnl_min"], sbox_stat_vals["fp"], sbox_stat_vals["ofp"], sbox_stat_vals["t_ms"]))
    _wcsv(os.path.join(R, "exp9c_security_summary.csv"), SECURITY_DISPERSION_HEADERS, dispersion_rows)
    _wcsv(os.path.join(R, "exp9c_security_per_run.csv"),
          ["image", "key_hex", "entropy", "corr_h", "corr_v", "corr_d", "chi_square", "npcr", "uaci", "key_npcr", "key_uaci"],
          [[r["image"], r["key_hex"], r["ent"], r["ch"], r["cv"], r["cd"], r["chi"], r["npcr"], r["uaci"], r["knpcr"], r["kuaci"]]
           for r in dispersion_runs])
    _wcsv(os.path.join(R, "exp9d_ber_confidence_intervals.csv"), BER_CI_HEADERS, ber_ci_table)
    _wcsv(os.path.join(R, "exp10a_security_comparison.csv"), COMPARISON_SECURITY_HEADERS, comparison_security_table)
    _wcsv(os.path.join(R, "exp10a_security_comparison_per_trial.csv"),
          ["method", "image", "trial", "diff_npcr", "diff_uaci", "key_npcr", "key_uaci", "reencryption_npcr",
           "entropy", "max_abs_corr", "chi_square", "error_propagation_pct", "tamper_detected_pct"], comparison_trials)
    _wcsv(os.path.join(R, "exp10b_link_comparison.csv"), COMPARISON_LINK_HEADERS, comparison_link_table)
    _wcsv(os.path.join(R, "exp11_summary.csv"), GENERALIZATION_SUMMARY_HEADERS, gen["summary"])
    _wcsv(os.path.join(R, "exp11a_security_per_image.csv"), GENERALIZATION_SECURITY_HEADERS, gen["sec_rows"])
    _wcsv(os.path.join(R, "exp11b_source_thresholds_per_image.csv"), GENERALIZATION_SOURCE_HEADERS, gen["src_rows"])
    _wcsv(os.path.join(R, "exp11c_link_per_image.csv"), GENERALIZATION_LINK_HEADERS, gen["link_rows"])
    _wcsv(os.path.join(R, "exp11_image_list.csv"), ["image", "colour", "height", "width", "content", "source"],
          [[x["name"], x["colour"], x["array"].shape[0], x["array"].shape[1], x["content"], x["source"]]
           for x in gen["images"]])
    _wcsv(os.path.join(R, "exp10b_link_comparison_per_snr.csv"),
          ["channel", "framework", "snr_db", "exact_recovery", "mean_ssim", "mean_psnr_capped", "delivered_se",
           "undetected_corrupted"],
          [[ch, nm, p["snr"], p["exact"], p["ssim"], p["psnr"], p["se"], p["undetected"]]
           for (ch, nm), pts in cmp_curves.items() for p in pts])
    write_artifact_readme(art, key)
    artifact_zip_path = finalize_artifact(art)
    report += f"\nReproducibility artifact written to: {artifact_zip_path}\n"

    report += "\n\n==================================================\nIEEE 802.11n QC-LDPC VALIDATION (n=648, Z=27)\n==================================================\n"
    report += "\n".join(validate_ldpc_80211n()) + "\n"

    return (
        original_gallery,
        encrypted_gallery,
        decrypted_gallery,
        raw_ber_figure,
        post_ldpc_ber_figure,
        source_adaptation_table,
        channel_raw_ber_figure,
        channel_post_ldpc_ber_figure,
        channel_ber_before_table,
        channel_ber_after_table,
        channel_condition_table,
        nist_table,
        attack_table,
        attack_csv_path,
        ablation_security_table,
        ablation_security_figure,
        ablation_source_table,
        ablation_link_table,
        ablation_link_figure,
        controller_trajectory_table,
        controller_trajectory_figure,
        controller_policy_figure,
        controller_boundary_table,
        controller_boundary_figure,
        repro_env_rows,
        repro_exp_rows,
        repro_manifest_path,
        sbox_stat_rows,
        sbox_stat_figure,
        dispersion_rows,
        ber_ci_table,
        comparison_security_table,
        comparison_link_table,
        comparison_link_figure,
        gen["summary"],
        gen["sec_rows"],
        gen["src_rows"],
        gen["link_rows"],
        gen["figure"],
        artifact_zip_path,
        report,
    )

# ============================================================
# GRADIO UI
# ============================================================
demo = gr.Interface(
    fn=secure_system,
    inputs=[
        gr.File(file_count="multiple", type="filepath", label="Upload Images"),
        gr.Textbox(label="Secret Key", value="securekey"),
        gr.Slider(0.0, 30.0, value=10.0, step=0.5, label="SNR for Main Transmission Channel (dB)"),
        gr.Slider(1000, 10000000, value=1000000, step=1000, label="Bit Rate (bps)"),
        gr.Number(value=1e-5, label="Target BER for Adaptive Modulation"),
        gr.Dropdown(
            choices=["AWGN", "RAYLEIGH", "RICIAN"],
            value="AWGN",
            label="Main Transmission Channel",
        ),
        gr.Slider(
            0.0, 20.0, value=6.0, step=0.5,
            label="Rician K Factor (dB; used only for Rician)",
        ),
        gr.Textbox(label="Exp. 11 dataset folder (optional, e.g. /content/kodak or /content/usc_sipi_misc; "
                         "empty = built-in 16-image set at 256/512/1024)", value=""),
    ],
    outputs=[
        gr.Gallery(label="Original Images"),
        gr.Gallery(label="Encrypted Images"),
        gr.Gallery(label="Receiver Decrypted Images"),
        gr.Plot(label="Experiment 1: Raw BER vs SNR — BPSK/QPSK/16QAM"),
        gr.Plot(label="Experiment 2: Post-LDPC BER vs SNR — BPSK/QPSK/16QAM"),
        gr.Dataframe(
            headers=SOURCE_ADAPTATION_HEADERS,
            label="Experiment 3: Source Adaptation — RAW vs Adaptive Huffman/RAW",
            interactive=False,
        ),
        gr.Plot(label="Experiment 4A: Pre-LDPC BER — AWGN/Rayleigh/Rician"),
        gr.Plot(label="Experiment 4B: Post-LDPC BER — AWGN/Rayleigh/Rician"),
        gr.Dataframe(
            headers=CHANNEL_BER_BEFORE_HEADERS,
            label="Table 4A: BER BEFORE LDPC decoding — AWGN / Rician / Rayleigh (QPSK)",
            interactive=False,
        ),
        gr.Dataframe(
            headers=CHANNEL_BER_AFTER_HEADERS,
            label="Table 4B: BER AFTER LDPC decoding — AWGN / Rician / Rayleigh (QPSK, 802.11n LDPC R=2/3)",
            interactive=False,
        ),
        gr.Dataframe(
            headers=CHANNEL_EXPERIMENT_HEADERS,
            label="Experiment 4C: Full Channel Metrics Across All SNR Values",
            interactive=False,
        ),
        gr.Dataframe(
            headers=NIST_HEADERS,
            label="Experiment 5: NIST SP 800-22 Rev. 1a Ciphertext Randomness",
            interactive=False,
        ),
        gr.Dataframe(
            headers=ATTACK_HEADERS,
            label=f"Experiment 6: Many-Trial Attack Resistance Summary (N={ATTACK_TRIALS})",
            interactive=False,
        ),
        gr.File(
            label="Experiment 6 CSV — Download Attack Summary"
        ),
        gr.Dataframe(
            headers=ABLATION_SECURITY_HEADERS,
            label="Experiment 7A: Security Ablation (S-box / bidirectional diffusion / ChaCha20 masking)",
            interactive=False,
        ),
        gr.Plot(label="Experiment 7A: Security Ablation Figure"),
        gr.Dataframe(
            headers=ABLATION_SOURCE_HEADERS,
            label="Experiment 7B: Source Ablation (RAW / Huffman / adaptive)",
            interactive=False,
        ),
        gr.Dataframe(
            headers=ABLATION_LINK_HEADERS,
            label="Experiment 7C: Link Ablation (fixed vs adaptive coding/modulation)",
            interactive=False,
        ),
        gr.Plot(label="Experiment 7C: Goodput vs SNR — fixed vs adaptive"),
        gr.Dataframe(
            headers=CONTROLLER_TRAJECTORY_HEADERS,
            label="Experiment 8A: Controller vs 12 fixed policies on an SNR trajectory (identical channel realizations)",
            interactive=False,
        ),
        gr.Plot(label="Experiment 8A: SNR trajectory, selected modes, cumulative spectral efficiency"),
        gr.Plot(label="Experiment 8A: Spectral efficiency of every policy"),
        gr.Dataframe(
            headers=CONTROLLER_BOUNDARY_HEADERS,
            label="Experiment 8B: Switching-boundary evaluation",
            interactive=False,
        ),
        gr.Plot(label="Experiment 8B: Reliability/efficiency around switching thresholds"),
        gr.Dataframe(headers=REPRO_MANIFEST_HEADERS, label="Experiment 9A: Software environment and seeds", interactive=False),
        gr.Dataframe(headers=REPRO_EXPERIMENT_HEADERS, label="Experiment 9A: Experiment configuration (data, dimensions, repetitions, seeds, uncertainty)", interactive=False),
        gr.File(label="Experiment 9A: Reproducibility manifest (JSON)"),
        gr.Dataframe(headers=SBOX_STAT_HEADERS, label=f"Experiment 9B: S-box metrics over {SBOX_STAT_KEYS:,} independent keys", interactive=False),
        gr.Plot(label="Experiment 9B: Distribution of S-box metrics over keys"),
        gr.Dataframe(headers=SECURITY_DISPERSION_HEADERS, label="Experiment 9C: Security metrics over test images x keys", interactive=False),
        gr.Dataframe(headers=BER_CI_HEADERS, label="Experiment 9D: 95% Clopper-Pearson intervals of BER points", interactive=False),
        gr.Dataframe(headers=COMPARISON_SECURITY_HEADERS, label="Experiment 10A: Security comparison with baselines (same images, attack model, metrics)", interactive=False),
        gr.Dataframe(headers=COMPARISON_LINK_HEADERS, label="Experiment 10B: Secure-transmission comparison (identical channel realizations)", interactive=False),
        gr.Plot(label="Experiment 10B: Delivered spectral efficiency vs SNR"),
        gr.Dataframe(headers=GENERALIZATION_SUMMARY_HEADERS, label="Experiment 11: Generalization summary (by colour, size, texture)", interactive=False),
        gr.Dataframe(headers=GENERALIZATION_SECURITY_HEADERS, label="Experiment 11A: Security per image (same cryptographic parameters)", interactive=False),
        gr.Dataframe(headers=GENERALIZATION_SOURCE_HEADERS, label="Experiment 11B: Source coding and controller thresholds per image", interactive=False),
        gr.Dataframe(headers=GENERALIZATION_LINK_HEADERS, label="Experiment 11C: Controller effectiveness per image (link test)", interactive=False),
        gr.Plot(label="Experiment 11: Differential NPCR/UACI of every image by size"),
        gr.File(label="Reproducibility artifact (ZIP: code, config, seeds, S-boxes, LDPC matrices, thresholds, raw results)"),
        gr.Textbox(label="Full Metrics Report", lines=70)
    ],
    title=f"CACCM: Dynamic S-box and Bidirectional Diffusion-ChaCha20 Encryption with Context-Aware Channel Coding and Modulation [{CODE_VERSION}]",
    description="""
Image/Data → Adaptive Huffman/RAW Source Coding → Single key-dependent affine S-box (GF(2^8) inversion, NL=112, DU=4, no PSO) + Bidirectional Diffusion + ChaCha20 (RFC 8439) + HMAC → IEEE 802.11n QC-LDPC (n=648, R=1/2, 2/3, 3/4, 5/6) →
Adaptive BPSK/QPSK/16QAM Modulation → AWGN/Rayleigh/Rician Channel → Equalization/Demodulation → LDPC Decoding →
Soft-decision min-sum LDPC decoding → CRC/ARQ → MAC Verification → ChaCha20 Reversal → Inverse Diffusion → S-box Decryption → Source Decoding → Recovered Data

Additionally, Submit automatically runs:
(1) Raw BER vs SNR under AWGN, (2) Post-LDPC BER vs SNR under AWGN,
(3) source adaptation (RAW vs adaptive Huffman/RAW), and
(4) a fair AWGN/Rayleigh/Rician comparison using the same QPSK and fixed IEEE 802.11n LDPC R=2/3,
(5) a NIST SP 800-22 Rev. 1a ciphertext-randomness battery, and
(6) a many-trial attack-oriented evaluation covering random one-pixel differential sensitivity,
random one-bit key sensitivity, known/repeated-plaintext nonce separation, wrong-key decryption,
one-bit ciphertext tampering, structured chosen plaintexts, ciphertext-only statistics, and
analytical key-space reporting. Experiment 6 reports mean, standard deviation and 95% confidence
intervals and saves both detailed per-trial and summary CSV files.
Transmitted packets are authenticated with HMAC-SHA256 (encrypt-then-MAC); a failed MAC triggers ARQ retransmission.
The production encryption path uses a fresh 16-byte message nonce for every encryption and
transmits that nonce with the ciphertext packet.
(7) a systematic ablation study: removing bidirectional diffusion, removing the ChaCha20 masking stage,
S-box-only and ChaCha20-only baselines, forced RAW/Huffman vs adaptive source selection, and fixed vs
adaptive coding/modulation (goodput with CRC + ARQ + HMAC under AWGN and Rayleigh).
(8) an adaptive-controller evaluation: the proposed policy vs all 12 fixed BPSK/QPSK/16QAM x LDPC-rate
policies over one SNR trajectory with identical channel realizations (spectral efficiency, BER, LDPC/ARQ
and source-compression overhead), plus measured reliability/efficiency around every switching threshold.
(9) reproducibility: software versions, seeds and per-experiment configuration (JSON manifest), S-box
statistics over independent keys, security-metric dispersion over public test images x keys, and 95%
Clopper-Pearson intervals for all BER points. REPRODUCIBLE_MODE makes every run bit-exactly repeatable.
(10) a matched head-to-head comparison: the proposed cipher vs three re-implemented dynamic-S-box baselines
(chaotic-sorting S-box + forward diffusion; 2D-LSCM S-box + permutation + bidirectional diffusion; static AES
S-box + chaotic XOR) on the same images, attack model and metrics, and the proposed CACCM link vs fixed
encrypt-then-transmit frameworks (with and without ARQ) on identical channel realizations.
(11) generalization: the same cryptographic parameters and controller rule on a diverse image set (gray and
colour, 256-1024 px, smooth/medium/textured content; a user folder such as Kodak or USC-SIPI can be given),
with per-image security metrics, source-coding decisions, controller thresholds and link tests.
"""
)

if __name__ == "__main__":
    # close any Gradio app still running from an earlier run of this notebook,
    # so the printed gradio.live link always serves THIS version
    try:
        gr.close_all()
    except Exception:
        pass
    print("Starting", CODE_VERSION)
    demo.launch()