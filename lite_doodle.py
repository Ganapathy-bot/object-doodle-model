"""
Lite doodle engine — no PyTorch, no Stable Diffusion, no downloads.

Photo → black-ink sketch using classical vision (NumPy + Pillow).
Instant load; suitable for Streamlit Cloud / CPU-only / demos.

Text mode draws a seed-based ink doodle inspired by the prompt
(not a generative model — use Pro mode for real text-to-image).
"""

from __future__ import annotations

import hashlib
import math
import random
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps


def _open_rgb_on_white(value) -> Image.Image:
    image = value.copy() if isinstance(value, Image.Image) else Image.open(value)
    image = ImageOps.exif_transpose(image)
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(white, rgba).convert("RGB")
    return image.convert("RGB")


def _fit_square(image: Image.Image, size: int = 512) -> Image.Image:
    image = _open_rgb_on_white(image)
    width, height = image.size
    scale = min(size / width, size / height)
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    image = image.resize(new_size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), "white")
    canvas.paste(image, ((size - new_size[0]) // 2, (size - new_size[1]) // 2))
    return canvas


def _to_gray(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 3:
        return (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]).astype(np.float32)
    return arr.astype(np.float32)


def _gaussian_blur(gray: np.ndarray, radius: float) -> np.ndarray:
    img = Image.fromarray(np.clip(gray, 0, 255).astype(np.uint8), mode="L")
    if radius > 0:
        img = img.filter(ImageFilter.GaussianBlur(radius=radius))
    return np.asarray(img, dtype=np.float32)


def _sobel_mag(gray: np.ndarray) -> np.ndarray:
    """Sobel gradient magnitude."""
    g = gray.astype(np.float32)
    # pad
    p = np.pad(g, 1, mode="edge")
    gx = (
        -p[:-2, :-2]
        + p[:-2, 2:]
        - 2 * p[1:-1, :-2]
        + 2 * p[1:-1, 2:]
        - p[2:, :-2]
        + p[2:, 2:]
    )
    gy = (
        -p[:-2, :-2]
        - 2 * p[:-2, 1:-1]
        - p[:-2, 2:]
        + p[2:, :-2]
        + 2 * p[2:, 1:-1]
        + p[2:, 2:]
    )
    mag = np.sqrt(gx * gx + gy * gy)
    mmax = float(mag.max()) or 1.0
    return (mag / mmax * 255.0).astype(np.float32)


def _threshold_ink(edge: np.ndarray, low: float, high: float) -> np.ndarray:
    """Map strong edges to black (0), background white (255)."""
    t = (edge - low) / max(high - low, 1e-6)
    t = np.clip(t, 0.0, 1.0)
    # soft-ish ink: higher edge → darker
    ink = 255.0 * (1.0 - t)
    return ink.astype(np.float32)


def _binarize(ink: np.ndarray, cut: float = 180.0) -> np.ndarray:
    out = np.where(ink < cut, 0.0, 255.0)
    return out.astype(np.float32)


def _dilate(binary_dark_on_white: np.ndarray, k: int = 1) -> np.ndarray:
    """Dilate black strokes (0) on white (255)."""
    img = Image.fromarray(binary_dark_on_white.astype(np.uint8), mode="L")
    # MinFilter expands dark pixels
    for _ in range(max(1, k)):
        img = img.filter(ImageFilter.MinFilter(3))
    return np.asarray(img, dtype=np.float32)


def _erode(binary_dark_on_white: np.ndarray, k: int = 1) -> np.ndarray:
    img = Image.fromarray(binary_dark_on_white.astype(np.uint8), mode="L")
    for _ in range(max(1, k)):
        img = img.filter(ImageFilter.MaxFilter(3))
    return np.asarray(img, dtype=np.float32)


def _pencil_texture(h: int, w: int, seed: int, amount: float = 0.12) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32)
    # streaky pencil grain
    span = float(noise.max() - noise.min()) + 1e-6
    tex = Image.fromarray(((noise - noise.min()) / span * 255).astype(np.uint8), mode="L")
    tex = tex.filter(ImageFilter.GaussianBlur(radius=0.6))
    tex = tex.filter(ImageFilter.SHARPEN)
    t = np.asarray(tex, dtype=np.float32) / 255.0
    return 1.0 - amount + amount * t


def _dodge_blend(gray: np.ndarray, blur: np.ndarray) -> np.ndarray:
    """Classic colour-dodge pencil sketch."""
    inv = 255.0 - gray
    return np.clip(inv * 255.0 / (255.0 - blur + 1e-4), 0, 255)


def _style_clean_ink(gray: np.ndarray, seed: int) -> np.ndarray:
    blur = _gaussian_blur(gray, 0.8)
    edge = _sobel_mag(blur)
    ink = _threshold_ink(edge, 18, 95)
    ink = _binarize(ink, 200)
    ink = _erode(ink, 1)
    return ink


def _style_sketchy(gray: np.ndarray, seed: int) -> np.ndarray:
    edge = _sobel_mag(_gaussian_blur(gray, 0.5))
    ink = _threshold_ink(edge, 12, 80)
    # pencil dodge for soft hatching
    g = _gaussian_blur(gray, 0.3)
    soft = _dodge_blend(g, _gaussian_blur(255 - g, 4.0))
    soft = 255 - np.clip((255 - soft) * 1.35, 0, 255)
    mix = np.minimum(ink, soft)
    grain = _pencil_texture(*mix.shape, seed=seed, amount=0.18)
    mix = 255 - (255 - mix) * grain
    # slight jitter: randomly thin some rows
    rng = np.random.default_rng(seed)
    mask = rng.random(mix.shape) > 0.04
    mix = np.where(mask, mix, 255)
    return np.clip(mix, 0, 255)


def _style_minimal(gray: np.ndarray, seed: int) -> np.ndarray:
    blur = _gaussian_blur(gray, 1.6)
    edge = _sobel_mag(blur)
    ink = _threshold_ink(edge, 30, 70)
    ink = _binarize(ink, 210)
    ink = _erode(ink, 1)
    return ink


def _style_bold(gray: np.ndarray, seed: int) -> np.ndarray:
    blur = _gaussian_blur(gray, 0.6)
    edge = _sobel_mag(blur)
    ink = _threshold_ink(edge, 15, 85)
    ink = _binarize(ink, 190)
    ink = _dilate(ink, 2)
    return ink


def _style_cartoon(gray: np.ndarray, seed: int) -> np.ndarray:
    # Smooth then posterize-ish, then outline
    soft = _gaussian_blur(gray, 1.2)
    levels = 5
    poster = np.floor(soft / 255.0 * levels) / levels * 255.0
    edge = _sobel_mag(poster)
    outline = _binarize(_threshold_ink(edge, 20, 90), 200)
    outline = _dilate(outline, 1)
    # light fill from dark regions
    fill = np.where(poster < 90, 230.0, 255.0)
    return np.minimum(outline, fill)


def _style_scientific(gray: np.ndarray, seed: int) -> np.ndarray:
    blur = _gaussian_blur(gray, 0.4)
    edge = _sobel_mag(blur)
    ink = _threshold_ink(edge, 22, 60)
    ink = _binarize(ink, 205)
    # clean thin lines
    ink = _erode(ink, 1)
    ink = _dilate(ink, 1)
    return ink


_STYLE_FN = {
    "Clean Ink": _style_clean_ink,
    "Sketchy": _style_sketchy,
    "Minimal Line": _style_minimal,
    "Bold Marker": _style_bold,
    "Cartoon Icon": _style_cartoon,
    "Scientific Diagram": _style_scientific,
}


def from_image(
    image,
    style: str = "Clean Ink",
    size: int = 512,
    seed: int = 42,
    strength: float = 1.0,
) -> Image.Image:
    """
    Convert a photo into a black-ink doodle (lite).

    strength: 0.5–1.5-ish. Higher → heavier / darker lines.
    """
    prepared = _fit_square(image, size=size)
    arr = np.asarray(prepared, dtype=np.float32)
    gray = _to_gray(arr)
    fn = _STYLE_FN.get(style, _style_clean_ink)
    ink = fn(gray, seed=seed)

    # strength: contrast around mid
    mid = 200.0
    ink = mid + (ink - mid) * float(strength)
    ink = np.clip(ink, 0, 255).astype(np.uint8)

    out = Image.fromarray(ink, mode="L").convert("RGB")
    # subtle paper white, pure black strokes
    out = ImageOps.autocontrast(out, cutoff=1)
    return out


def _seed_from_text(prompt: str, seed: int) -> int:
    h = hashlib.sha256(f"{prompt}::{seed}".encode("utf-8")).hexdigest()
    return int(h[:8], 16)


def from_text(
    prompt: str,
    style: str = "Clean Ink",
    size: int = 512,
    seed: int = 42,
) -> Image.Image:
    """
    Procedural ink doodle from text (lite placeholder).

    Not a neural text-to-image model — draws a unique line composition
    seeded by the prompt. Enable Pro mode for the real SD doodle model.
    """
    rng = random.Random(_seed_from_text(prompt, seed))
    img = Image.new("RGB", (size, size), "white")
    draw = ImageDraw.Draw(img)

    cx, cy = size // 2, size // 2
    words = [w for w in prompt.lower().replace(",", " ").split() if len(w) > 2]
    subject = " ".join(words[-6:]) if words else "object"

    # Outer blob / silhouette
    n_blob = rng.randint(6, 12)
    r_base = size * rng.uniform(0.18, 0.28)
    pts = []
    for i in range(n_blob):
        ang = 2 * math.pi * i / n_blob
        rr = r_base * rng.uniform(0.75, 1.25)
        pts.append((cx + rr * math.cos(ang), cy + rr * math.sin(ang)))
    pts.append(pts[0])

    stroke = 3 if style in ("Bold Marker", "Cartoon Icon") else 2
    if style == "Minimal Line":
        stroke = 2
        draw.line(pts, fill="black", width=stroke, joint="curve")
    else:
        draw.line(pts, fill="black", width=stroke, joint="curve")

    # Interior features
    for _ in range(rng.randint(4, 10)):
        kind = rng.choice(["arc", "line", "dot", "loop"])
        if kind == "line":
            x1 = cx + rng.uniform(-r_base, r_base)
            y1 = cy + rng.uniform(-r_base, r_base)
            x2 = cx + rng.uniform(-r_base, r_base)
            y2 = cy + rng.uniform(-r_base, r_base)
            draw.line((x1, y1, x2, y2), fill="black", width=max(1, stroke - 1))
        elif kind == "arc":
            box = [
                cx - r_base * rng.uniform(0.3, 0.9),
                cy - r_base * rng.uniform(0.3, 0.9),
                cx + r_base * rng.uniform(0.3, 0.9),
                cy + r_base * rng.uniform(0.3, 0.9),
            ]
            a0, a1 = rng.uniform(0, 360), rng.uniform(40, 200)
            draw.arc(box, a0, a0 + a1, fill="black", width=max(1, stroke - 1))
        elif kind == "loop":
            rx, ry = r_base * rng.uniform(0.1, 0.35), r_base * rng.uniform(0.1, 0.35)
            ox, oy = cx + rng.uniform(-0.5, 0.5) * r_base, cy + rng.uniform(-0.5, 0.5) * r_base
            draw.ellipse((ox - rx, oy - ry, ox + rx, oy + ry), outline="black", width=max(1, stroke - 1))
        else:
            ox = cx + rng.uniform(-0.6, 0.6) * r_base
            oy = cy + rng.uniform(-0.6, 0.6) * r_base
            rr = rng.uniform(2, 6)
            draw.ellipse((ox - rr, oy - rr, ox + rr, oy + rr), fill="black")

    # Grounding line / stem for "object" feel
    if rng.random() > 0.3:
        draw.line(
            (cx - r_base * 0.4, cy + r_base * 1.05, cx + r_base * 0.4, cy + r_base * 1.05),
            fill="black",
            width=stroke,
        )

    # Tiny caption ticks (not readable text — decorative)
    if style == "Scientific Diagram":
        for i in range(4):
            x = cx - r_base + i * (2 * r_base / 3)
            draw.line((x, cy + r_base * 1.2, x, cy + r_base * 1.3), fill="black", width=1)

    if style == "Sketchy":
        arr = np.asarray(img.convert("L"), dtype=np.float32)
        grain = _pencil_texture(size, size, seed=seed, amount=0.1)
        arr = 255 - (255 - arr) * grain
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L").convert("RGB")

    if style == "Bold Marker":
        arr = np.asarray(img.convert("L"), dtype=np.float32)
        arr = _dilate(arr, 2)
        img = Image.fromarray(arr.astype(np.uint8), mode="L").convert("RGB")

    # Store subject hash visually as small corner mark (debug-free: skip text)
    _ = subject
    return img.convert("RGB")


class LiteDoodleGenerator:
    """Drop-in-ish API matching DoodleGenerator for the Streamlit app."""

    def __init__(self, resolution: int = 512):
        self.resolution = resolution
        self.device = "cpu (lite)"
        self.base_model = "lite-classical"
        self.mode = "lite"

    def from_image(
        self,
        image,
        prompt=None,
        negative_prompt=None,
        steps=30,
        text_guidance_scale=7.0,
        image_guidance_scale=1.5,
        seed=42,
        style: str = "Clean Ink",
        strength: Optional[float] = None,
        **kwargs,
    ) -> Image.Image:
        # Map image_guidance-ish to line strength (higher guidance → stickier/heavier lines)
        if strength is None:
            strength = 0.7 + 0.4 * float(image_guidance_scale)
        return from_image(image, style=style, size=self.resolution, seed=int(seed), strength=strength)

    def from_text(
        self,
        prompt,
        negative_prompt=None,
        steps=30,
        guidance_scale=7.0,
        seed=42,
        style: str = "Clean Ink",
        **kwargs,
    ) -> Image.Image:
        return from_text(prompt or "object", style=style, size=self.resolution, seed=int(seed))
