"""Render comparisons from real outputs and recompute the intermediate arrays for inspection."""

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage import filters, io

sys.path.insert(0, str(Path("apps/simple_imaging").resolve()))
from intensity_clipping_operator import clip_intensity

source = Path("upstream/simple_imaging_app/input/brain_mr_input.jpg")
output = Path("evidence/lab1")
samples = io.imread(source)[:, :, :3]


def montage(items, path):
    tiles = Image.new("RGB", (240 * len(items), 272), "#121b27")
    draw = ImageDraw.Draw(tiles)
    font = ImageFont.load_default(size=15)
    for index, (label, sample) in enumerate(items):
        image = Image.fromarray(sample)
        image.thumbnail((232, 235), Image.Resampling.LANCZOS)
        tiles.paste(image, (index * 240 + (240 - image.width) // 2, 8))
        draw.text((index * 240 + 12, 247), label, fill="white", font=font)
    tiles.save(path)


baseline = io.imread(output / "baseline.png")
modified = io.imread(output / "modified.png")
montage([("Official input", samples), ("Baseline output", baseline), ("Modified output", modified)], output / "comparison.png")

sobel = filters.sobel(samples)
median = filters.median(sobel, footprint=np.ones((5, 5, 1), dtype=bool))
clipped = clip_intensity(median, 0, 0.12)
gaussian = filters.gaussian(clipped, sigma=0.2, channel_axis=2)
np.testing.assert_array_equal((gaussian * 255).astype(np.uint8), modified)
montage(
    [(label, (array * 255).astype(np.uint8)) for label, array in (("Sobel", sobel), ("Median 5 x 5 x 1", median), ("Clip [0, 0.12]", clipped), ("Gaussian", gaussian))],
    output / "stages.png",
)
print(f"Input {samples.shape} {samples.dtype}; Sobel {sobel.shape} {sobel.dtype}; modified {modified.shape} {modified.dtype}")
print(f"Sobel max {sobel.max():.9f}; median max {median.max():.9f}; clipped max {clipped.max():.9f}; clipped samples {np.count_nonzero(median > 0.12)}")
print("Recomputed Gaussian image is pixel-identical to the modified graph output.")
