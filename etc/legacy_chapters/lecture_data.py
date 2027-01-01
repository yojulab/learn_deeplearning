"""Deterministic offline dataset generator and loader helpers for learn_deeplearning.

Run directly to regenerate all committed assets under ``data/``:
    python -m shared.lecture_data
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
OUTPUTS_DIR = DATA_DIR / "outputs"

XOR_SPIRAL_PATH = DATA_DIR / "tabular" / "xor_and_spiral.csv"
MICRO_DIGITS_PATH = DATA_DIR / "images" / "micro_digits_8x8.npz"
SENSOR_SEQ_PATH = DATA_DIR / "sequences" / "sensor_seq_attention.json"


def _make_digit_templates() -> np.ndarray:
    """Create 4 crisp 8x8 binary digit-like templates (0, 1, 2, 3)."""
    d0 = np.array([
        [0, 0, 1, 1, 1, 1, 0, 0],
        [0, 1, 1, 0, 0, 1, 1, 0],
        [0, 1, 0, 0, 0, 0, 1, 0],
        [0, 1, 0, 0, 0, 0, 1, 0],
        [0, 1, 0, 0, 0, 0, 1, 0],
        [0, 1, 0, 0, 0, 0, 1, 0],
        [0, 1, 1, 0, 0, 1, 1, 0],
        [0, 0, 1, 1, 1, 1, 0, 0],
    ], dtype=np.float32)
    d1 = np.array([
        [0, 0, 0, 1, 1, 0, 0, 0],
        [0, 0, 1, 1, 1, 0, 0, 0],
        [0, 0, 0, 1, 1, 0, 0, 0],
        [0, 0, 0, 1, 1, 0, 0, 0],
        [0, 0, 0, 1, 1, 0, 0, 0],
        [0, 0, 0, 1, 1, 0, 0, 0],
        [0, 0, 1, 1, 1, 1, 0, 0],
        [0, 0, 1, 1, 1, 1, 0, 0],
    ], dtype=np.float32)
    d2 = np.array([
        [0, 1, 1, 1, 1, 1, 0, 0],
        [0, 0, 0, 0, 0, 1, 1, 0],
        [0, 0, 0, 0, 1, 1, 0, 0],
        [0, 0, 1, 1, 1, 0, 0, 0],
        [0, 1, 1, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0, 0, 0],
        [0, 1, 1, 1, 1, 1, 1, 0],
        [0, 1, 1, 1, 1, 1, 1, 0],
    ], dtype=np.float32)
    d3 = np.array([
        [0, 1, 1, 1, 1, 1, 0, 0],
        [0, 0, 0, 0, 0, 1, 1, 0],
        [0, 0, 0, 0, 1, 1, 0, 0],
        [0, 0, 1, 1, 1, 0, 0, 0],
        [0, 0, 0, 0, 1, 1, 0, 0],
        [0, 0, 0, 0, 0, 1, 1, 0],
        [0, 1, 1, 1, 1, 1, 0, 0],
        [0, 0, 1, 1, 1, 0, 0, 0],
    ], dtype=np.float32)
    return np.stack([d0, d1, d2, d3], axis=0)


def generate_xor_and_spiral(seed: int = 42, out_path: Path = XOR_SPIRAL_PATH) -> Path:
    """Generate deterministic XOR (noisy 4-cluster) + 2D spiral classification CSV."""
    rng = np.random.default_rng(seed)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    # 160 noisy XOR points
    centers = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=np.float64)
    xor_labels = np.array([0, 1, 1, 0], dtype=np.int64)
    idx = rng.integers(0, 4, size=160)
    xor_x = centers[idx] + rng.normal(0.0, 0.16, size=(160, 2))
    for i in range(160):
        rows.append({
            "dataset": "xor",
            "x1": round(float(xor_x[i, 0]), 6),
            "x2": round(float(xor_x[i, 1]), 6),
            "label": int(xor_labels[idx[i]]),
        })

    # 160 2-arm 2D spiral points
    n_per_arm = 80
    for cls in (0, 1):
        r = np.linspace(0.1, 1.0, n_per_arm)
        theta = np.linspace(0.0, 3.0 * np.pi, n_per_arm) + cls * np.pi
        sx = r * np.cos(theta) + rng.normal(0.0, 0.04, size=n_per_arm)
        sy = r * np.sin(theta) + rng.normal(0.0, 0.04, size=n_per_arm)
        for i in range(n_per_arm):
            rows.append({
                "dataset": "spiral",
                "x1": round(float(sx[i]), 6),
                "x2": round(float(sy[i]), 6),
                "label": int(cls),
            })

    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["dataset", "x1", "x2", "label"])
        writer.writeheader()
        writer.writerows(rows)
    return out_path


def generate_micro_digits(seed: int = 42, out_path: Path = MICRO_DIGITS_PATH) -> Path:
    """Generate 8x8 digit pattern images and labels (4 classes x 12 samples = 48 images)."""
    rng = np.random.default_rng(seed)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    templates = _make_digit_templates()
    images: list[np.ndarray] = []
    labels: list[int] = []
    for cls in range(4):
        for _ in range(12):
            shift_y = int(rng.integers(-1, 2)) if rng.random() < 0.35 else 0
            shift_x = int(rng.integers(-1, 2)) if rng.random() < 0.35 else 0
            img = np.roll(np.roll(templates[cls], shift_y, axis=0), shift_x, axis=1)
            noisy = np.clip(img + rng.normal(0.0, 0.08, size=(8, 8)), 0.0, 1.0).astype(np.float32)
            images.append(noisy)
            labels.append(cls)
    arr_imgs = np.stack(images, axis=0)  # (48, 8, 8)
    arr_lbls = np.array(labels, dtype=np.int64)
    perm = rng.permutation(len(arr_lbls))
    np.savez_compressed(out_path, images=arr_imgs[perm], labels=arr_lbls[perm])
    return out_path


def generate_sensor_seq_attention(seed: int = 42, out_path: Path = SENSOR_SEQ_PATH) -> Path:
    """Generate long-dependency sensor sequences & Bahdanau attention target pairs."""
    rng = np.random.default_rng(seed)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seq_len = 32
    feat_dim = 8
    num_samples = 16
    samples: list[dict[str, Any]] = []
    for s_idx in range(num_samples):
        seq = rng.normal(0.0, 0.35, size=(seq_len, feat_dim))
        spike_t = int(rng.integers(2, seq_len - 4))
        spike_val = float(rng.uniform(1.8, 2.8)) * (1.0 if s_idx % 2 == 0 else -1.0)
        seq[spike_t, 0] += spike_val
        seq[spike_t, 1] += 0.7 * spike_val
        # Soft target attention peaked at spike_t
        idx = np.arange(seq_len, dtype=np.float64)
        attn_target = np.exp(-0.5 * ((idx - spike_t) / 1.5) ** 2)
        attn_target = attn_target / attn_target.sum()
        query = np.zeros(feat_dim, dtype=np.float64)
        query[0] = 1.0 if spike_val > 0 else -1.0
        query[1] = 0.5 * query[0]
        samples.append({
            "sample_id": s_idx,
            "spike_step": spike_t,
            "label": 1 if spike_val > 0 else 0,
            "query": np.round(query, 5).tolist(),
            "sequence": np.round(seq, 5).tolist(),
            "attention_target": np.round(attn_target, 6).tolist(),
        })
    payload = {
        "seq_len": seq_len,
        "feat_dim": feat_dim,
        "num_samples": num_samples,
        "samples": samples,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path


def generate_all(seed: int = 42) -> dict[str, str]:
    """Generate all deterministic data files for learn_deeplearning."""
    p_xor = generate_xor_and_spiral(seed=seed)
    p_img = generate_micro_digits(seed=seed)
    p_seq = generate_sensor_seq_attention(seed=seed)
    return {
        "xor_and_spiral": str(p_xor.relative_to(REPO_ROOT)),
        "micro_digits_8x8": str(p_img.relative_to(REPO_ROOT)),
        "sensor_seq_attention": str(p_seq.relative_to(REPO_ROOT)),
    }


def load_xor_and_spiral(subset: str = "xor") -> tuple[np.ndarray, np.ndarray]:
    """Load XOR or 2D spiral (X, y) arrays from ``data/tabular/xor_and_spiral.csv``."""
    if not XOR_SPIRAL_PATH.exists():
        generate_xor_and_spiral()
    xs: list[list[float]] = []
    ys: list[float] = []
    with XOR_SPIRAL_PATH.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["dataset"] == subset:
                xs.append([float(row["x1"]), float(row["x2"])])
                ys.append(float(row["label"]))
    if not xs:
        raise ValueError(f"Unknown subset={subset!r}; expected 'xor' or 'spiral'.")
    return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)[:, None]


def load_micro_digits() -> tuple[np.ndarray, np.ndarray]:
    """Load 8x8 digit images (N, 8, 8) and labels (N,) from ``data/images/micro_digits_8x8.npz``."""
    if not MICRO_DIGITS_PATH.exists():
        generate_micro_digits()
    with np.load(MICRO_DIGITS_PATH) as data:
        return data["images"].astype(np.float32), data["labels"].astype(np.int64)


def load_sensor_seq_attention() -> dict[str, Any]:
    """Load long-dependency sequence & attention pairs from JSON."""
    if not SENSOR_SEQ_PATH.exists():
        generate_sensor_seq_attention()
    return json.loads(SENSOR_SEQ_PATH.read_text(encoding="utf-8"))


def get_outputs_dir(subdir: str = "") -> Path:
    """Ensure and return ``data/outputs[/subdir]`` path."""
    path = OUTPUTS_DIR / subdir if subdir else OUTPUTS_DIR
    path.mkdir(parents=True, exist_ok=True)
    return path


if __name__ == "__main__":
    summary = generate_all(seed=42)
    print(json.dumps({"generated": summary}, ensure_ascii=False, indent=2))
