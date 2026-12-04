"""Compare output artifacts without treating timing as a correctness condition."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


def compare_images(first: Path, second: Path) -> dict:
    with Image.open(first) as left, Image.open(second) as right:
        if left.mode != right.mode or left.size != right.size:
            raise ValueError("Image dimensions or modes differ.")
        a, b = np.asarray(left), np.asarray(right)
    delta = np.abs(a.astype(np.int16) - b.astype(np.int16))
    return {
        "shape": list(delta.shape),
        "dtype": str(a.dtype),
        "changed_pixels": int(np.count_nonzero(np.any(delta, axis=-1))),
        "max_absolute_delta": int(delta.max()),
        "mean_absolute_delta": float(delta.mean()),
        "identical_png_bytes": hashlib.sha256(first.read_bytes()).digest() == hashlib.sha256(second.read_bytes()).digest(),
    }


def compare_predictions(local: dict, packaged: dict) -> dict:
    for key in ("image", "prediction", "review_required", "model_version"):
        if local[key] != packaged[key]:
            raise ValueError(f"{key} differs between local and MAP.")
    delta = abs(local["confidence"] - packaged["confidence"])
    if not delta <= 1e-6:
        raise ValueError(f"Confidence delta {delta} exceeds absolute tolerance 1e-6.")
    return {
        "image": local["image"],
        "prediction": local["prediction"],
        "review_required": local["review_required"],
        "model_version": local["model_version"],
        "local_confidence": local["confidence"],
        "map_confidence": packaged["confidence"],
        "confidence_absolute_delta": delta,
        "local_inference_time_ms": local["inference_time_ms"],
        "map_inference_time_ms": packaged["inference_time_ms"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["lab1", "simple-map", "mednist-map"])
    parser.add_argument("local", type=Path)
    parser.add_argument("other", type=Path)
    args = parser.parse_args()
    if args.kind == "mednist-map":
        result = compare_predictions(json.loads(args.local.read_text()), json.loads(args.other.read_text()))
    else:
        result = compare_images(args.local, args.other)
        if args.kind == "simple-map" and result["max_absolute_delta"] != 0:
            raise SystemExit(f"Simple Imaging MAP changed decoded pixels: {result}")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
