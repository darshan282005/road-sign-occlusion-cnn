"""Synthetic occlusion generator for road-sign images.

Three occluder families are simulated: leaves, mud splats and graffiti.
Each occluder produces an RGB layer plus an alpha mask; masks are merged so
that the true occluded fraction of the sign can be measured and used as a
label / analysis variable.
"""
from __future__ import annotations

import math
import random
from typing import Callable, Tuple

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

Layer = Tuple[Image.Image, Image.Image]  # (RGB texture, L mask)

LEAF_COLOURS = [(34, 110, 34), (60, 130, 40), (110, 90, 30), (140, 100, 40)]
MUD_COLOURS = [(75, 55, 35), (95, 70, 45), (60, 45, 30)]
GRAFFITI_COLOURS = [(230, 30, 30), (20, 20, 20), (240, 240, 240), (30, 90, 230), (250, 200, 20)]


def _blob_points(cx: float, cy: float, radius: float, rng: random.Random, n: int = 14):
    """Irregular closed outline around (cx, cy)."""
    pts = []
    for k in range(n):
        angle = 2 * math.pi * k / n
        r = radius * rng.uniform(0.6, 1.2)
        pts.append((cx + r * math.cos(angle), cy + r * math.sin(angle)))
    return pts


def leaf_layer(size: int, rng: random.Random) -> Layer:
    """A pointed leaf shape with a midrib, randomly rotated."""
    mask = Image.new("L", (size, size), 0)
    tex = Image.new("RGB", (size, size), rng.choice(LEAF_COLOURS))
    cx, cy = rng.uniform(0.15, 0.85) * size, rng.uniform(0.15, 0.85) * size
    length, width = rng.uniform(0.3, 0.6) * size, rng.uniform(0.15, 0.3) * size
    leaf = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(leaf)
    d.ellipse([cx - length / 2, cy - width / 2, cx + length / 2, cy + width / 2], fill=255)
    leaf = leaf.rotate(rng.uniform(0, 360), center=(cx, cy))
    mask = ImageChops.lighter(mask, leaf)
    rib = ImageDraw.Draw(tex)
    rib.line([(cx - length / 2, cy), (cx + length / 2, cy)], fill=(20, 60, 20), width=max(1, size // 40))
    return tex.rotate(0), mask


def mud_layer(size: int, rng: random.Random) -> Layer:
    """Soft-edged brown splat made of overlapping blobs plus droplets."""
    mask = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(mask)
    cx, cy = rng.uniform(0.2, 0.8) * size, rng.uniform(0.2, 0.8) * size
    d.polygon(_blob_points(cx, cy, rng.uniform(0.15, 0.3) * size, rng), fill=255)
    for _ in range(rng.randint(3, 8)):
        dx, dy = rng.gauss(0, 0.18 * size), rng.gauss(0, 0.18 * size)
        r = rng.uniform(0.02, 0.08) * size
        d.ellipse([cx + dx - r, cy + dy - r, cx + dx + r, cy + dy + r], fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(size / 60))
    # Add speckle so the mud is not a flat colour.
    base = np.array(Image.new("RGB", (size, size), rng.choice(MUD_COLOURS)), dtype=np.int16)
    noise = np.random.default_rng(rng.randint(0, 2**31)).integers(-15, 15, base.shape)
    tex = Image.fromarray(np.clip(base + noise, 0, 255).astype(np.uint8))
    return tex, mask.point(lambda v: 255 if v > 110 else 0)


def graffiti_layer(size: int, rng: random.Random) -> Layer:
    """Thick spray-paint strokes and scribbles in a single colour."""
    mask = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(mask)
    width = max(2, int(rng.uniform(0.06, 0.12) * size))
    for _ in range(rng.randint(2, 4)):
        x, y = rng.uniform(0, size), rng.uniform(0, size)
        pts = [(x, y)]
        for _ in range(rng.randint(3, 6)):
            x = float(np.clip(x + rng.gauss(0, 0.25 * size), 0, size))
            y = float(np.clip(y + rng.gauss(0, 0.25 * size), 0, size))
            pts.append((x, y))
        d.line(pts, fill=255, width=width, joint="curve")
    return Image.new("RGB", (size, size), rng.choice(GRAFFITI_COLOURS)), mask


OCCLUDERS: Tuple[Callable[[int, random.Random], Layer], ...] = (leaf_layer, mud_layer, graffiti_layer)


class SignOccluder:
    """Applies a random mix of occluders until a target coverage is reached.

    Args:
        min_coverage / max_coverage: bounds of the fraction of image area
            covered; the target is drawn uniformly between them.
        max_patches: safety cap on the number of occluders pasted.
    """

    def __init__(self, min_coverage: float = 0.10, max_coverage: float = 0.50, max_patches: int = 10):
        self.min_coverage = min_coverage
        self.max_coverage = max_coverage
        self.max_patches = max_patches

    def __call__(self, image: Image.Image, rng: random.Random) -> Tuple[Image.Image, float]:
        """Returns the occluded image and the fraction of pixels covered."""
        size = image.size[0]
        target = rng.uniform(self.min_coverage, self.max_coverage)
        canvas = image.copy()
        total_mask = Image.new("L", image.size, 0)
        coverage = 0.0
        for _ in range(self.max_patches):
            texture, mask = rng.choice(OCCLUDERS)(size, rng)
            candidate = ImageChops.lighter(total_mask, mask)
            new_cov = float((np.asarray(candidate) > 127).mean())
            if new_cov > self.max_coverage and coverage >= self.min_coverage:
                break
            canvas.paste(texture, mask=mask)
            total_mask, coverage = candidate, new_cov
            if coverage >= target:
                break
        return canvas, coverage
