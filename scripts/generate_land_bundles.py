#!/usr/bin/env python3
"""
Synthetic Tamil Nadu Land Record Bundle Generator (LandTitle AI — Realistic Scan Edition)
Generates 3 realistic multi-document case bundles (India Non-Judicial Stamp Paper deeds,
typewriter text, jagged human handwriting, distressed rubber stamps, aged/folded paper
scans, vector FMB sketches, and validated ground_truth.json files) for the
Tangled Land Records Agentic AI + Temenos Collateral Bridge pipeline.
"""

import io
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import freetype
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
import numpy as np
import uharfbuzz as hb
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas


# ---------------------------------------------------------------------------
# Paths, Constants & Fonts
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
BUNDLES_DIR = ROOT_DIR / "data" / "bundles"
DATA_DIR = ROOT_DIR / "data"
FONTS_DIR = Path(r"C:\Windows\Fonts")

RNG = np.random.default_rng(seed=42026)

PAGE_W, PAGE_H = 1400, 1980  # ~170 DPI A4 aspect ratio
LOCKED_FILES: List[Tuple[str, str]] = []


def load_font(candidates: List[str], size: int) -> ImageFont.FreeTypeFont:
    for name in candidates:
        fp = FONTS_DIR / name
        if fp.exists():
            return ImageFont.truetype(str(fp), size=size)
    return ImageFont.load_default()


FONTS = {
    "serif_b": lambda s: load_font(["timesbd.ttf", "georgiab.ttf", "arialbd.ttf"], s),
    "serif": lambda s: load_font(["times.ttf", "georgia.ttf", "arial.ttf"], s),
    "serif_i": lambda s: load_font(["timesi.ttf", "georgiai.ttf", "ariali.ttf"], s),
    "sans_b": lambda s: load_font(["arialbd.ttf", "calibrib.ttf"], s),
    "sans": lambda s: load_font(["arial.ttf", "calibri.ttf"], s),
    "type_b": lambda s: load_font(["courbd.ttf", "consolab.ttf", "arialbd.ttf"], s),
    "type": lambda s: load_font(["cour.ttf", "consola.ttf", "arial.ttf"], s),
    "mono_b": lambda s: load_font(["courbd.ttf", "arialbd.ttf"], s),
    "mono": lambda s: load_font(["cour.ttf", "arial.ttf"], s),
    "hand": lambda s: load_font(["Inkfree.ttf", "segoepr.ttf", "segoesc.ttf", "comic.ttf"], s),
    "hand_b": lambda s: load_font(["segoeprb.ttf", "segoescb.ttf", "Inkfree.ttf"], s),
}


# ---------------------------------------------------------------------------
# HarfBuzz + FreeType Bilingual Tamil & Latin Text Shaping Engine
# ---------------------------------------------------------------------------
def has_tamil(text: str) -> bool:
    return any("\u0B80" <= ch <= "\u0BFF" for ch in text)


def _font_is_bold(font: Optional[ImageFont.FreeTypeFont]) -> bool:
    if font is None:
        return False
    try:
        return "Bold" in str(font.getname())
    except Exception:
        return False


class TamilFontEngine:
    """HarfBuzz + FreeType shaper using Windows Nirmala UI / Latha fonts for crisp Tamil ligatures."""

    def __init__(self) -> None:
        self.regular_path, self.regular_idx = self._find_font(bold=False)
        self.bold_path, self.bold_idx = self._find_font(bold=True)
        self._hb_cache: Dict[Tuple[bool, int], Tuple[hb.Font, freetype.Face]] = {}
        self._blobs: Dict[Path, hb.Blob] = {}

    def _find_font(self, bold: bool) -> Tuple[Path, int]:
        candidates = (
            [("NirmalaB.ttf", 0), ("Nirmala.ttc", 1), ("lathab.ttf", 0), ("Nirmala.ttf", 0), ("latha.ttf", 0)]
            if bold
            else [("Nirmala.ttf", 0), ("Nirmala.ttc", 0), ("latha.ttf", 0)]
        )
        for fname, idx in candidates:
            fp = FONTS_DIR / fname
            if fp.exists():
                return fp, idx
        raise FileNotFoundError("No Tamil TrueType font found in C:\\Windows\\Fonts (expected Nirmala.ttc / Nirmala.ttf / latha.ttf)")

    def _get_faces(self, bold: bool, size: int) -> Tuple[hb.Font, freetype.Face]:
        key = (bold, size)
        if key not in self._hb_cache:
            path, idx = (self.bold_path, self.bold_idx) if bold else (self.regular_path, self.regular_idx)
            if path not in self._blobs:
                self._blobs[path] = hb.Blob.from_file_path(str(path))
            hb_face = hb.Face(self._blobs[path], idx)
            hb_font = hb.Font(hb_face)
            hb_font.scale = (size * 64, size * 64)
            ft_face = freetype.Face(str(path), index=idx)
            ft_face.set_pixel_sizes(0, size)
            self._hb_cache[key] = (hb_font, ft_face)
        return self._hb_cache[key]

    def shape(self, text: str, size: int, bold: bool = False):
        hb_font, ft_face = self._get_faces(bold, size)
        buf = hb.Buffer()
        buf.add_str(text)
        buf.guess_segment_properties()
        hb.shape(hb_font, buf)
        return ft_face, buf.glyph_infos, buf.glyph_positions

    def measure(self, text: str, size: int, bold: bool = False) -> Tuple[int, int, int]:
        if not text:
            _, ft_face = self._get_faces(bold, size)
            asc = ft_face.size.ascender >> 6
            desc = -(ft_face.size.descender >> 6)
            return 0, asc + desc, asc
        ft_face, _, positions = self.shape(text, size, bold)
        asc = ft_face.size.ascender >> 6
        desc = -(ft_face.size.descender >> 6)
        width = int(math.ceil(sum(p.x_advance for p in positions) / 64.0))
        return width, asc + desc, asc

    def render_rgba(
        self,
        text: str,
        size: int,
        bold: bool = False,
        color: Tuple[int, int, int, int] = (20, 24, 30, 255),
        pad_x: int = 4,
        pad_y: int = 4,
    ) -> Tuple[Image.Image, int]:
        if len(color) == 3:
            color = (color[0], color[1], color[2], 255)
        ft_face, infos, positions = self.shape(text, size, bold)
        asc = ft_face.size.ascender >> 6
        desc = -(ft_face.size.descender >> 6)
        adv_w = int(math.ceil(sum(p.x_advance for p in positions) / 64.0))
        total_w = max(8, adv_w + pad_x * 2 + 8)
        total_h = max(8, asc + desc + pad_y * 2 + 10)
        canvas_arr = np.zeros((total_h, total_w, 4), dtype=np.uint8)

        pen_x = float(pad_x)
        pen_y = float(pad_y + asc)
        for info, pos in zip(infos, positions):
            ft_face.load_glyph(info.codepoint, freetype.FT_LOAD_RENDER)
            slot = ft_face.glyph
            bmp = slot.bitmap
            w, h = bmp.width, bmp.rows
            if w > 0 and h > 0:
                arr = np.array(bmp.buffer, dtype=np.uint8).reshape((h, w))
                gx = int(round(pen_x + pos.x_offset / 64.0 + slot.bitmap_left))
                gy = int(round(pen_y - pos.y_offset / 64.0 - slot.bitmap_top))
                x1, y1 = max(0, gx), max(0, gy)
                x2, y2 = min(total_w, gx + w), min(total_h, gy + h)
                if x2 > x1 and y2 > y1:
                    src = arr[y1 - gy:y2 - gy, x1 - gx:x2 - gx].astype(np.float32) / 255.0
                    dst = canvas_arr[y1:y2, x1:x2]
                    alpha = src * (color[3] / 255.0)
                    inv_a = 1.0 - alpha
                    for c in range(3):
                        dst[:, :, c] = np.clip(color[c] * alpha + dst[:, :, c] * inv_a, 0, 255).astype(np.uint8)
                    dst[:, :, 3] = np.clip(dst[:, :, 3] + alpha * 255.0, 0, 255).astype(np.uint8)
            pen_x += pos.x_advance / 64.0
            pen_y -= pos.y_advance / 64.0

        return Image.fromarray(canvas_arr, mode="RGBA"), pad_y


TAMIL_ENGINE = TamilFontEngine()


def measure_text_auto(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont,
    bold: Optional[bool] = None,
) -> Tuple[int, int]:
    """Return (width, height) using HarfBuzz when Tamil is present, else Pillow textbbox."""
    if has_tamil(text):
        is_b = _font_is_bold(font) if bold is None else bold
        w, h, _ = TAMIL_ENGINE.measure(text, int(font.size), bold=is_b)
        return w, h
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def draw_text_auto(
    img: Image.Image,
    xy: Tuple[float, float],
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: Tuple[int, ...],
    bold: Optional[bool] = None,
) -> None:
    """Draw text onto an RGB or RGBA PIL image, using HarfBuzz shaping whenever Tamil is present."""
    x, y = int(round(xy[0])), int(round(xy[1]))
    if has_tamil(text):
        is_b = _font_is_bold(font) if bold is None else bold
        rgba_col = fill if len(fill) == 4 else (fill[0], fill[1], fill[2], 255)
        patch, pad_y = TAMIL_ENGINE.render_rgba(text, int(font.size), bold=is_b, color=rgba_col, pad_x=2, pad_y=2)
        if img.mode == "RGBA":
            img.alpha_composite(patch, (x - 2, y - pad_y))
        else:
            img.paste(patch, (x - 2, y - pad_y), patch)
    else:
        d = ImageDraw.Draw(img)
        d.text((x, y), text, fill=fill, font=font)


def draw_centered_text_auto(
    img: Image.Image,
    cx: float,
    y: float,
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: Tuple[int, ...],
    bold: Optional[bool] = None,
) -> None:
    d = ImageDraw.Draw(img)
    tw, _ = measure_text_auto(d, text, font, bold=bold)
    draw_text_auto(img, (cx - tw / 2.0, y), text, font, fill, bold=bold)


def fit_font_for_width(
    draw: ImageDraw.ImageDraw,
    text: str,
    font_fn,
    start_size: int,
    max_width: int,
    min_size: int = 10,
    bold: Optional[bool] = None,
) -> ImageFont.FreeTypeFont:
    """Shrink font size down to min_size if needed so text fits inside max_width."""
    for sz in range(start_size, min_size - 1, -1):
        f = font_fn(sz)
        tw, _ = measure_text_auto(draw, text, f, bold=bold)
        if tw <= max_width:
            return f
    return font_fn(min_size)


# ---------------------------------------------------------------------------
# Module 4: Physical Paper Aging, Fold Creases, Punch Holes, Staple Rust, Skew
# ---------------------------------------------------------------------------
def create_aged_paper(
    width: int,
    height: int,
    base_rgb: Tuple[int, int, int] = (239, 231, 211),
    mottle_strength: float = 9.0,
    fiber_strength: float = 4.2,
) -> Image.Image:
    """Create mottled, warm aged paper stock with subtle cellulose fiber noise."""
    # Low-frequency mottling via downsampled noise upscaled smoothly
    small_h, small_w = max(16, height // 48), max(16, width // 48)
    mottle = RNG.normal(0.0, mottle_strength, size=(small_h, small_w, 1)).astype(np.float32)
    mottle_img = Image.fromarray(np.clip(128 + mottle[:, :, 0] * 3.0, 0, 255).astype(np.uint8), mode="L")
    mottle_full = np.array(mottle_img.resize((width, height), resample=Image.BICUBIC), dtype=np.float32) - 128.0
    mottle_full = mottle_full / 3.0

    arr = np.zeros((height, width, 3), dtype=np.float32)
    arr[:, :, 0] = base_rgb[0] + mottle_full
    arr[:, :, 1] = base_rgb[1] + mottle_full * 0.95
    arr[:, :, 2] = base_rgb[2] + mottle_full * 0.85

    # Fine paper fiber grain
    grain = RNG.normal(0.0, fiber_strength, size=(height, width)).astype(np.float32)
    arr += grain[:, :, None]

    # Slight corner yellowing / age warmth
    yy, xx = np.mgrid[0:height, 0:width]
    nx = (xx - width / 2.0) / (width / 2.0)
    ny = (yy - height / 2.0) / (height / 2.0)
    radial = np.clip((nx ** 2 + ny ** 2) * 0.5, 0.0, 1.0)
    arr[:, :, 0] -= radial * 4.5
    arr[:, :, 1] -= radial * 6.5
    arr[:, :, 2] -= radial * 11.0

    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


def add_fold_creases(
    img: Image.Image,
    horizontal_fracs: Tuple[float, ...] = (0.33, 0.67),
    vertical_fracs: Tuple[float, ...] = (),
    intensity: float = 16.0,
) -> Image.Image:
    """Add realistic paper fold shadow + highlight lines across thirds/halves."""
    arr = np.array(img, dtype=np.float32)
    h, w, _ = arr.shape

    for frac in horizontal_fracs:
        cy = int(h * frac) + int(RNG.integers(-12, 12))
        jitter = RNG.normal(0.0, 0.6, size=w)
        for dy in range(-6, 7):
            y_idx = np.clip(cy + dy, 0, h - 1)
            # Shadow on top side of fold, subtle highlight just below
            delta = -intensity * math.exp(-((dy + 1.5) ** 2) / 4.2) + (intensity * 0.45) * math.exp(-((dy - 2.0) ** 2) / 3.5)
            arr[y_idx, :, :] += delta + jitter[:, None] * 0.4

    for frac in vertical_fracs:
        cx = int(w * frac) + int(RNG.integers(-10, 10))
        for dx in range(-5, 6):
            x_idx = np.clip(cx + dx, 0, w - 1)
            delta = -intensity * 0.7 * math.exp(-((dx + 1.2) ** 2) / 4.0) + (intensity * 0.3) * math.exp(-((dx - 1.8) ** 2) / 3.0)
            arr[:, x_idx, :] += delta

    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


def add_punch_holes_and_staple_rust(
    base: Image.Image,
    add_holes: bool = True,
    add_staple_rust: bool = True,
) -> Image.Image:
    """Draw realistic left-margin binder punch holes and top-left rust staple mark."""
    out = base.convert("RGBA")
    d = ImageDraw.Draw(out)

    if add_holes:
        for hy in (int(base.height * 0.34), int(base.height * 0.66)):
            hx = 48
            r = 17
            # Dark scanner hole backing + slight torn paper rim
            d.ellipse((hx - r - 3, hy - r - 3, hx + r + 3, hy + r + 3), fill=(195, 184, 162, 180))
            d.ellipse((hx - r, hy - r, hx + r, hy + r), fill=(48, 46, 44, 245), outline=(115, 105, 92, 220), width=2)

    if add_staple_rust:
        sx, sy = 72, 68
        # Faint rust stain halo
        stain = Image.new("RGBA", out.size, (0, 0, 0, 0))
        sd = ImageDraw.Draw(stain)
        sd.ellipse((sx - 18, sy - 10, sx + 56, sy + 26), fill=(138, 72, 34, 48))
        sd.ellipse((sx - 8, sy - 4, sx + 44, sy + 18), fill=(118, 52, 22, 62))
        stain = stain.filter(ImageFilter.GaussianBlur(radius=6.0))
        out.alpha_composite(stain)

        # Staple wire impression + pinholes
        d = ImageDraw.Draw(out)
        d.line((sx, sy + 8, sx + 38, sy - 3), fill=(92, 54, 34, 210), width=4)
        d.line((sx + 1, sy + 9, sx + 39, sy - 2), fill=(155, 118, 92, 160), width=1)
        d.ellipse((sx - 3, sy + 5, sx + 3, sy + 11), fill=(45, 32, 24, 230))
        d.ellipse((sx + 35, sy - 6, sx + 41, sy), fill=(45, 32, 24, 230))

    return out.convert("RGB")


def draw_coffee_ring_stain(base: Image.Image, cx: int, cy: int, radius: int = 88) -> Image.Image:
    """Draw a faint tea/coffee ring stain near an empty margin for phone-photo realism."""
    out = base.convert("RGBA")
    stain = Image.new("RGBA", out.size, (0, 0, 0, 0))
    sd = ImageDraw.Draw(stain)
    sd.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=(166, 126, 78, 22))
    sd.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), outline=(138, 96, 52, 62), width=6)
    sd.ellipse((cx - radius + 5, cy - radius + 4, cx + radius - 3, cy + radius - 6), outline=(152, 108, 62, 42), width=3)
    stain = stain.filter(ImageFilter.GaussianBlur(radius=3.5))
    out.alpha_composite(stain)
    return out.convert("RGB")


def draw_ink_blotch(base: Image.Image, cx: int, cy: int, radius: int = 34) -> Image.Image:
    """Draw a subtle ink smudge/blotch near an empty survey sheet margin."""
    out = base.convert("RGBA")
    blot = Image.new("RGBA", out.size, (0, 0, 0, 0))
    bd = ImageDraw.Draw(blot)
    bd.ellipse((cx - radius, cy - int(radius * 0.7), cx + radius, cy + int(radius * 0.7)), fill=(34, 48, 98, 42))
    bd.ellipse((cx - radius // 2, cy - radius // 2, cx + radius // 2, cy + radius // 2), fill=(26, 38, 86, 58))
    blot = blot.filter(ImageFilter.GaussianBlur(radius=5.0))
    out.alpha_composite(blot)
    return out.convert("RGB")


def create_ruled_notebook_paper(
    width: int,
    height: int,
    base_rgb: Tuple[int, int, int] = (242, 236, 220),
    line_step: int = 44,
) -> Image.Image:
    """Create aged blue-ruled notebook paper with double pink left margin."""
    img = create_aged_paper(width, height, base_rgb=base_rgb, mottle_strength=8.5, fiber_strength=4.0)
    d = ImageDraw.Draw(img)
    for ry in range(110, height - 70, line_step):
        d.line((55, ry, width - 55, ry), fill=(166, 192, 224), width=2)
    d.line((122, 55, 122, height - 55), fill=(214, 134, 142), width=2)
    d.line((129, 55, 129, height - 55), fill=(214, 134, 142), width=1)
    return img


def _apply_perspective_quad(img: Image.Image, fill_rgb: Tuple[int, int, int], strength: float = 20.0) -> Image.Image:
    """Apply subtle camera keystone warp for phone-photo realism while keeping text legible."""
    w, h = img.size
    dx1, dy1 = float(RNG.uniform(4, strength)), float(RNG.uniform(4, strength * 0.8))
    dx2, dy2 = float(RNG.uniform(4, strength)), float(RNG.uniform(4, strength * 0.8))
    # Map output quad corners back to slightly inset/skewed source coords
    coeffs_quad = (
        -dx1, -dy1 * 0.5,
        -dx2 * 0.4, h + dy2 * 0.6,
        w + dx2, h + dy1 * 0.5,
        w + dx1 * 0.5, -dy2,
    )
    warped = img.transform((w, h), Image.Transform.QUAD, coeffs_quad, resample=Image.Resampling.BICUBIC, fillcolor=fill_rgb)
    return warped


def apply_scan_degradation(
    img: Image.Image,
    mode: str = "aged_fold",
    angle_deg: Optional[float] = None,
    paper_rgb: Tuple[int, int, int] = (237, 229, 209),
    noise_std: float = 3.5,
    fold_horizontal: Tuple[float, ...] = (0.33, 0.67),
    fold_vertical: Tuple[float, ...] = (),
    punch_holes: bool = False,
    staple_rust: bool = False,
) -> Image.Image:
    """
    Apply physical scan/photo degradation modes:
    - clean_scan: light grain, minimal skew
    - aged_fold: aged tint, fold creases, punch holes/staple rust, 0.6-1.1 deg skew
    - faded_photocopy: lower toner contrast, copier streaks, patchy washout, soft blur, corner dog-ear, 1.8-2.5 deg skew
    - phone_photo_shadow: diagonal lamp/hand shadow, subtle perspective warp, compression noise
    """
    if mode == "clean_scan":
        arr = np.array(img.convert("RGB"), dtype=np.float32)
        arr += RNG.normal(0.0, 1.8, size=arr.shape[:2])[:, :, None]
        out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
        out = ImageEnhance.Contrast(out).enhance(1.03)
        ang = 0.25 if angle_deg is None else float(angle_deg)
        return out.rotate(ang, resample=Image.BICUBIC, fillcolor=(paper_rgb[0] - 4, paper_rgb[1] - 4, paper_rgb[2] - 4))

    if mode == "faded_photocopy":
        if fold_horizontal or fold_vertical:
            img = add_fold_creases(img, horizontal_fracs=fold_horizontal, vertical_fracs=fold_vertical, intensity=19.0)
        if punch_holes or staple_rust:
            img = add_punch_holes_and_staple_rust(img, add_holes=punch_holes, add_staple_rust=staple_rust)

        arr = np.array(img.convert("RGB"), dtype=np.float32)
        h, w, _ = arr.shape

        # Lift dark toner and reduce contrast like a worn 1980s photocopy
        arr = arr * 0.78 + 44.0
        # Heavier yellowing
        arr[:, :, 0] += 5.0
        arr[:, :, 2] -= 15.0

        # Stronger faint horizontal copier toner streaks & banding
        row_band = (np.sin(np.linspace(0, 34 * math.pi, h)) * 6.2 + RNG.normal(0.0, 3.6, size=h)).astype(np.float32)
        arr += row_band[:, None, None]
        # Uneven dark photocopy edge strip along left & top scanner cover margin
        for edge_x in range(44):
            strip_drop = 38.0 * ((44 - edge_x) / 44.0) ** 1.5 + float(RNG.uniform(-4.0, 4.0))
            arr[:, edge_x, :] -= max(0.0, strip_drop)
        for edge_y in range(28):
            top_drop = 26.0 * ((28 - edge_y) / 28.0) ** 1.6
            arr[edge_y, :, :] -= max(0.0, top_drop)
        # Faint vertical copier drum streaks
        for sx in (int(w * 0.24), int(w * 0.77)):
            arr[:, sx - 3:sx + 3, :] -= 10.5

        # Patchy washed-out light regions
        sm_h, sm_w = max(8, h // 36), max(8, w // 36)
        wash = RNG.uniform(-12.0, 18.0, size=(sm_h, sm_w)).astype(np.float32)
        wash_img = Image.fromarray(np.clip(128 + wash * 4.0, 0, 255).astype(np.uint8), mode="L")
        wash_full = (np.array(wash_img.resize((w, h), resample=Image.BICUBIC), dtype=np.float32) - 128.0) / 4.0
        arr += wash_full[:, :, None]

        # Sensor noise
        arr += RNG.normal(0.0, 5.4, size=(h, w))[:, :, None]

        out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
        # Faint dog-ear / corner tear in top-right
        d = ImageDraw.Draw(out)
        d.polygon([(w - 72, 0), (w, 0), (w, 72)], fill=(196, 186, 162))
        d.line((w - 72, 0, w, 72), fill=(128, 118, 98), width=2)

        out = out.filter(ImageFilter.GaussianBlur(radius=0.52))
        ang = float(RNG.choice([-1.0, 1.0]) * RNG.uniform(1.8, 2.4)) if angle_deg is None else float(angle_deg)
        return out.rotate(ang, resample=Image.BICUBIC, fillcolor=(paper_rgb[0] - 12, paper_rgb[1] - 14, paper_rgb[2] - 20))

    if mode == "phone_photo_shadow":
        if fold_horizontal or fold_vertical:
            img = add_fold_creases(img, horizontal_fracs=fold_horizontal, vertical_fracs=fold_vertical, intensity=15.0)
        arr = np.array(img.convert("RGB"), dtype=np.float32)
        h, w, _ = arr.shape

        # Diagonal uneven indoor phone/lamp shadow gradient (brighter top-left, shaded bottom-right)
        yy, xx = np.mgrid[0:h, 0:w]
        diag = (xx / float(w)) * 0.65 + (yy / float(h)) * 0.55
        shadow = np.clip((diag - 0.35) * 44.0, 0.0, 38.0)
        arr -= shadow[:, :, None]

        # Soft phone-hand shadow blob in one corner
        hand_dist = ((xx - w * 0.85) / (w * 0.45)) ** 2 + ((yy - h * 0.82) / (h * 0.35)) ** 2
        arr -= 18.0 * np.exp(-hand_dist * 1.4)[:, :, None]
        arr += RNG.normal(0.0, 3.6, size=(h, w))[:, :, None]

        out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
        out = ImageEnhance.Contrast(out).enhance(1.05)
        desk_bg = (142, 128, 112)
        out = _apply_perspective_quad(out, fill_rgb=desk_bg, strength=22.0)
        ang = float(RNG.uniform(-1.4, 1.4)) if angle_deg is None else float(angle_deg)
        return out.rotate(ang, resample=Image.BICUBIC, fillcolor=desk_bg)

    # Default: "aged_fold"
    if fold_horizontal or fold_vertical:
        img = add_fold_creases(img, horizontal_fracs=fold_horizontal, vertical_fracs=fold_vertical)
    if punch_holes or staple_rust:
        img = add_punch_holes_and_staple_rust(img, add_holes=punch_holes, add_staple_rust=staple_rust)

    arr = np.array(img.convert("RGB"), dtype=np.float32)

    # Scanner sensor speckle
    noise = RNG.normal(0.0, noise_std, size=arr.shape[:2])
    arr += noise[:, :, None]

    # Soft scanner outer edge shadow vignette
    h, w, _ = arr.shape
    edge = 22
    for i in range(edge):
        shade = -18.0 * ((edge - i) / edge) ** 1.6
        arr[i, :, :] += shade
        arr[h - 1 - i, :, :] += shade
        arr[:, i, :] += shade
        arr[:, w - 1 - i, :] += shade

    out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    out = ImageEnhance.Contrast(out).enhance(1.06)
    out = out.filter(ImageFilter.GaussianBlur(radius=0.22))
    ang = 0.75 if angle_deg is None else float(angle_deg)
    return out.rotate(ang, resample=Image.BICUBIC, fillcolor=(paper_rgb[0] - 8, paper_rgb[1] - 8, paper_rgb[2] - 8))


def apply_scan_effects(
    img: Image.Image,
    angle_deg: float = 0.75,
    paper_rgb: Tuple[int, int, int] = (237, 229, 209),
    noise_std: float = 3.5,
    fold_horizontal: Tuple[float, ...] = (0.33, 0.67),
    fold_vertical: Tuple[float, ...] = (),
    punch_holes: bool = False,
    staple_rust: bool = False,
    mode: str = "aged_fold",
) -> Image.Image:
    """Backward-compatible wrapper around apply_scan_degradation."""
    return apply_scan_degradation(
        img,
        mode=mode,
        angle_deg=angle_deg,
        paper_rgb=paper_rgb,
        noise_std=noise_std,
        fold_horizontal=fold_horizontal,
        fold_vertical=fold_vertical,
        punch_holes=punch_holes,
        staple_rust=staple_rust,
    )


# ---------------------------------------------------------------------------
# Module 3: Distressed Rubber Stamps & Official Seals
# ---------------------------------------------------------------------------
def _distress_stamp_alpha(stamp_rgba: Image.Image, drop_rate: float = 0.24) -> Image.Image:
    """Apply uneven rubber-pad ink dropout and paper-grain mottling to a stamp."""
    arr = np.array(stamp_rgba, dtype=np.float32)
    h, w, _ = arr.shape

    # Coarse blotchy ink pressure variation
    ch, cw = max(8, h // 10), max(8, w // 10)
    blotch = RNG.uniform(0.58, 1.08, size=(ch, cw)).astype(np.float32)
    blotch_img = Image.fromarray(np.clip(blotch * 200, 0, 255).astype(np.uint8), mode="L")
    blotch_full = np.array(blotch_img.resize((w, h), resample=Image.BICUBIC), dtype=np.float32) / 200.0

    # Fine speckled gaps where pad missed fiber valleys
    speckle = (RNG.random((h, w)) > drop_rate).astype(np.float32)
    # Soften speckles slightly so edges look like real ink bleed
    speckle_mix = 0.35 + 0.65 * speckle
    arr[:, :, 3] = np.clip(arr[:, :, 3] * blotch_full * speckle_mix, 0, 255)
    return Image.fromarray(arr.astype(np.uint8), mode="RGBA")


def draw_circular_stamp(
    base: Image.Image,
    cx: int,
    cy: int,
    radius: int,
    top_text: str,
    center_text: str,
    bottom_text: str,
    ink_rgba: Tuple[int, int, int, int] = (32, 54, 142, 195),
    tilt_deg: Optional[float] = None,
) -> Image.Image:
    """Draw a distressed double-ring circular rubber stamp (supports bilingual Tamil + English)."""
    if tilt_deg is None:
        tilt_deg = float(RNG.uniform(-6.0, 8.0))
    size = radius * 2 + 56
    stamp = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(stamp)
    c = size // 2

    d.ellipse((c - radius, c - radius, c + radius, c + radius), outline=ink_rgba, width=5)
    d.ellipse((c - radius + 11, c - radius + 11, c + radius - 11, c + radius - 11), outline=ink_rgba, width=2)
    d.line((c - radius + 18, c - 21, c + radius - 18, c - 21), fill=ink_rgba, width=2)
    d.line((c - radius + 18, c + 21, c + radius - 18, c + 21), fill=ink_rgba, width=2)

    sm_max = max(12, int(radius * 0.145))
    md_max = max(14, int(radius * 0.17))
    inner_w_mid = int((radius - 18) * 1.65)
    inner_w_band = int((radius - 20) * 1.24)

    for txt, y_off, start_sz, max_w in [
        (top_text, -radius // 2 - 4, sm_max, inner_w_band),
        (center_text, 0, md_max, inner_w_mid),
        (bottom_text, radius // 2 + 2, sm_max, inner_w_band),
    ]:
        f = fit_font_for_width(d, txt, FONTS["sans_b"], start_sz, max_w, min_size=10, bold=True)
        tw, th = measure_text_auto(d, txt, f, bold=True)
        draw_text_auto(stamp, (c - tw / 2.0, c + y_off - th / 2.0), txt, f, ink_rgba, bold=True)

    stamp = _distress_stamp_alpha(stamp, drop_rate=0.25)
    stamp = stamp.rotate(tilt_deg, resample=Image.BICUBIC)
    out = base.convert("RGBA")
    out.alpha_composite(stamp, (cx - size // 2, cy - size // 2))
    return out.convert("RGB")


def draw_oval_sro_seal(
    base: Image.Image,
    cx: int,
    cy: int,
    rx: int,
    ry: int,
    top_text: str,
    center_text: str,
    bottom_text: str,
    ink_rgba: Tuple[int, int, int, int] = (128, 28, 42, 190),
    tilt_deg: Optional[float] = None,
) -> Image.Image:
    """Draw a distressed SRO oval rubber seal (supports bilingual Tamil + English)."""
    if tilt_deg is None:
        tilt_deg = float(RNG.uniform(-6.0, 8.0))
    w, h = rx * 2 + 48, ry * 2 + 48
    stamp = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(stamp)
    ox, oy = w // 2, h // 2

    d.ellipse((ox - rx, oy - ry, ox + rx, oy + ry), outline=ink_rgba, width=4)
    d.ellipse((ox - rx + 9, oy - ry + 9, ox + rx - 9, oy + ry - 9), outline=ink_rgba, width=2)
    d.line((ox - rx + 20, oy - 19, ox + rx - 20, oy - 19), fill=ink_rgba, width=2)
    d.line((ox - rx + 20, oy + 19, ox + rx - 20, oy + 19), fill=ink_rgba, width=2)

    inner_w_mid = int((rx - 16) * 1.66)
    inner_w_band = int((rx - 22) * 1.26)
    for txt, dy, start_sz, max_w in [
        (top_text, -ry // 2, 14, inner_w_band),
        (center_text, 0, 16, inner_w_mid),
        (bottom_text, ry // 2, 14, inner_w_band),
    ]:
        f = fit_font_for_width(d, txt, FONTS["sans_b"], start_sz, max_w, min_size=10, bold=True)
        tw, th = measure_text_auto(d, txt, f, bold=True)
        draw_text_auto(stamp, (ox - tw / 2.0, oy + dy - th / 2.0), txt, f, ink_rgba, bold=True)

    stamp = _distress_stamp_alpha(stamp, drop_rate=0.26)
    stamp = stamp.rotate(tilt_deg, resample=Image.BICUBIC)
    out = base.convert("RGBA")
    out.alpha_composite(stamp, (cx - w // 2, cy - h // 2))
    return out.convert("RGB")


def draw_rect_stamp(
    base: Image.Image,
    x: int,
    y: int,
    w: int,
    h: int,
    lines: List[str],
    ink_rgba: Tuple[int, int, int, int] = (34, 52, 136, 195),
    tilt_deg: Optional[float] = None,
    font_size: int = 16,
) -> Image.Image:
    """Draw a distressed rectangular endorsement / CERTIFIED TRUE COPY stamp (supports Tamil + English)."""
    if tilt_deg is None:
        tilt_deg = float(RNG.uniform(-5.5, 6.5))
    stamp = Image.new("RGBA", (w + 48, h + 48), (0, 0, 0, 0))
    d = ImageDraw.Draw(stamp)
    ox, oy = 24, 24
    d.rectangle((ox, oy, ox + w, oy + h), outline=ink_rgba, width=3)
    d.rectangle((ox + 5, oy + 5, ox + w - 5, oy + h - 5), outline=ink_rgba, width=1)
    cur_y = oy + 12
    for line in lines:
        f = fit_font_for_width(d, line, FONTS["mono_b"], font_size, w - 26, min_size=10, bold=True)
        draw_text_auto(stamp, (ox + 13, cur_y), line, f, ink_rgba, bold=True)
        _, lh = measure_text_auto(d, line, f, bold=True)
        cur_y += max(f.size + 6, lh + 4)

    stamp = _distress_stamp_alpha(stamp, drop_rate=0.22)
    stamp = stamp.rotate(tilt_deg, resample=Image.BICUBIC)
    out = base.convert("RGBA")
    out.alpha_composite(stamp, (x - 24, y - 24))
    return out.convert("RGB")


# ---------------------------------------------------------------------------
# Module 2: Jagged, Imperfect Human Handwriting Engine & Typewriter Text
# ---------------------------------------------------------------------------
def _render_cluster_rgba(
    ft_face,
    cluster_items: List[Tuple],
    color_rgba: Tuple[int, int, int, int],
) -> Tuple[Image.Image, float, int, int]:
    """Render one HarfBuzz akshara/cluster (1 or more shaped glyphs) onto a tight RGBA patch."""
    asc = ft_face.size.ascender >> 6
    desc = -(ft_face.size.descender >> 6)
    adv = sum(pos.x_advance for _, pos in cluster_items) / 64.0
    patch_w = max(12, int(math.ceil(abs(adv))) + 28)
    patch_h = max(16, asc + desc + 28)
    pad_x, pad_y = 12, 12

    arr_out = np.zeros((patch_h, patch_w, 4), dtype=np.uint8)
    pen_x = float(pad_x)
    pen_y = float(pad_y + asc)
    for info, pos in cluster_items:
        ft_face.load_glyph(info.codepoint, freetype.FT_LOAD_RENDER)
        slot = ft_face.glyph
        bmp = slot.bitmap
        bw, bh = bmp.width, bmp.rows
        if bw > 0 and bh > 0:
            buf_arr = np.array(bmp.buffer, dtype=np.uint8).reshape((bh, bw))
            gx = int(round(pen_x + pos.x_offset / 64.0 + slot.bitmap_left))
            gy = int(round(pen_y - pos.y_offset / 64.0 - slot.bitmap_top))
            x1, y1 = max(0, gx), max(0, gy)
            x2, y2 = min(patch_w, gx + bw), min(patch_h, gy + bh)
            if x2 > x1 and y2 > y1:
                src = buf_arr[y1 - gy:y2 - gy, x1 - gx:x2 - gx].astype(np.float32) / 255.0
                dst = arr_out[y1:y2, x1:x2]
                alpha = src * (color_rgba[3] / 255.0)
                inv_a = 1.0 - alpha
                for c in range(3):
                    dst[:, :, c] = np.clip(color_rgba[c] * alpha + dst[:, :, c] * inv_a, 0, 255).astype(np.uint8)
                dst[:, :, 3] = np.clip(dst[:, :, 3] + alpha * 255.0, 0, 255).astype(np.uint8)
        pen_x += pos.x_advance / 64.0
        pen_y -= pos.y_advance / 64.0

    return Image.fromarray(arr_out, mode="RGBA"), adv, pad_x, pad_y


def draw_realistic_handwriting(
    base: Image.Image,
    x: int,
    y: int,
    text: str,
    font_size: int = 22,
    ink_rgb: Tuple[int, int, int] = (20, 44, 140),
    max_width: int = 750,
    line_spacing: int = 12,
    seed_offset: int = 0,
    double_underline_phrases: Optional[List[str]] = None,
    strike_replace: Optional[Tuple[str, str]] = None,
    line_slant_deg: float = 0.0,
) -> Tuple[Image.Image, int]:
    """
    Render human-like jagged ballpoint handwriting (both English & HarfBuzz-shaped Tamil aksharas)
    with baseline tremor (+-1.2 to 2.1px), per-cluster rotation (+-2 to 4 deg),
    variable alpha (185-245), double-pass stroke weight, optional double underlines,
    and optional crossed-out typo with correction written neatly above.
    """
    local_rng = np.random.default_rng(seed=9100 + seed_offset)
    font = FONTS["hand"](font_size)
    corr_font = FONTS["hand_b"](max(15, font_size - 4))
    out = base.convert("RGBA")
    overlay = Image.new("RGBA", out.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)

    # Word wrap (conservative width factor so jitter/spacing never overflows borders)
    tmp_d = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    wrap_limit = int(max_width * 0.88)
    words = text.split(" ")
    lines: List[str] = []
    cur = ""
    for w in words:
        cand = f"{cur} {w}".strip()
        cand_w, _ = measure_text_auto(tmp_d, cand, font, bold=False)
        if cand_w <= wrap_limit:
            cur = cand
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)

    cur_y = float(y)
    underline_spans: List[Tuple[int, int, int]] = []
    strike_spans: List[Tuple[int, int, int, str]] = []

    for l_idx, line in enumerate(lines):
        cur_x = float(x + local_rng.uniform(-2.5, 3.0))
        slope = math.tan(math.radians(line_slant_deg + local_rng.uniform(-0.45, 0.45)))

        # Track positions of special phrases in this line
        phrase_boxes = []
        if double_underline_phrases:
            for ph in double_underline_phrases:
                idx = line.find(ph)
                if idx != -1:
                    phrase_boxes.append(("underline", idx, idx + len(ph), ph))
        if strike_replace:
            wrong, right = strike_replace
            idx = line.find(wrong)
            if idx != -1:
                phrase_boxes.append(("strike", idx, idx + len(wrong), right))

        span_start_x: Dict[int, float] = {}
        span_end_x: Dict[int, float] = {}

        if has_tamil(line):
            ft_face, infos, positions = TAMIL_ENGINE.shape(line, font_size, bold=False)
            # Group shaped glyphs by HarfBuzz cluster so Tamil ligatures & vowel signs stay unified
            clusters: List[Tuple[int, List[Tuple]]] = []
            for info, pos in zip(infos, positions):
                if clusters and clusters[-1][0] == info.cluster:
                    clusters[-1][1].append((info, pos))
                else:
                    clusters.append((info.cluster, [(info, pos)]))

            for idx_cl, (cl_start, cl_items) in enumerate(clusters):
                cl_end = clusters[idx_cl + 1][0] if idx_cl + 1 < len(clusters) else len(line)
                for kind, s_i, e_i, _ in phrase_boxes:
                    if cl_start <= s_i < cl_end and s_i not in span_start_x:
                        span_start_x[s_i] = cur_x

                substr = line[cl_start:cl_end]
                if substr.strip() == "":
                    adv_sp = sum(p.x_advance for _, p in cl_items) / 64.0
                    cur_x += max(6.5, adv_sp + float(local_rng.uniform(-0.8, 1.4)))
                    for kind, s_i, e_i, _ in phrase_boxes:
                        if cl_start < e_i <= cl_end:
                            span_end_x[s_i] = cur_x
                    continue

                alpha = int(local_rng.integers(190, 246))
                col = (ink_rgb[0], ink_rgb[1], ink_rgb[2], alpha)
                patch, adv, pad_x, pad_y = _render_cluster_rgba(ft_face, cl_items, col)

                # Slight double-pass ballpoint ink weight
                if local_rng.random() > 0.45:
                    p2, _, _, _ = _render_cluster_rgba(
                        ft_face, cl_items, (ink_rgb[0], ink_rgb[1], ink_rgb[2], int(alpha * 0.32))
                    )
                    patch.alpha_composite(p2, (1, 0))

                rot = float(local_rng.uniform(-2.8, 2.8))
                patch = patch.rotate(rot, resample=Image.BICUBIC, expand=True)

                tremor_y = float(local_rng.uniform(-1.8, 1.8))
                slant_y = (cur_x - x) * slope
                px = int(cur_x - pad_x + local_rng.uniform(-0.5, 0.5))
                py = int(cur_y + slant_y + tremor_y - pad_y)
                if 0 <= px < out.width and 0 <= py < out.height:
                    overlay.alpha_composite(patch, (px, py))

                cur_x += adv + float(local_rng.uniform(-0.2, 0.9))
                for kind, s_i, e_i, _ in phrase_boxes:
                    if cl_start < e_i <= cl_end:
                        span_end_x[s_i] = cur_x
        else:
            for c_idx, ch in enumerate(line):
                for kind, s_i, e_i, _ in phrase_boxes:
                    if c_idx == s_i:
                        span_start_x[s_i] = cur_x

                if ch == " ":
                    cur_x += max(7.0, font_size * 0.34 + local_rng.uniform(-1.0, 1.5))
                    for kind, s_i, e_i, extra in phrase_boxes:
                        if c_idx == e_i - 1:
                            span_end_x[s_i] = cur_x
                    continue

                bbox = tmp_d.textbbox((0, 0), ch, font=font)
                cw = max(4, bbox[2] - bbox[0])
                ch_h = max(8, bbox[3] - bbox[1])
                pad = 10
                patch = Image.new("RGBA", (cw + pad * 2, ch_h + pad * 2), (0, 0, 0, 0))
                pd = ImageDraw.Draw(patch)

                alpha = int(local_rng.integers(185, 246))
                col = (ink_rgb[0], ink_rgb[1], ink_rgb[2], alpha)
                pd.text((pad - bbox[0], pad - bbox[1]), ch, fill=col, font=font)

                # Slight double-pass ballpoint ink variation
                if local_rng.random() > 0.45:
                    pd.text((pad - bbox[0] + 1, pad - bbox[1]), ch, fill=(ink_rgb[0], ink_rgb[1], ink_rgb[2], int(alpha * 0.35)), font=font)

                rot = float(local_rng.uniform(-4.0, 4.0))
                patch = patch.rotate(rot, resample=Image.BICUBIC, expand=True)

                tremor_y = float(local_rng.uniform(-2.1, 2.1))
                slant_y = (cur_x - x) * slope
                px = int(cur_x - pad + local_rng.uniform(-0.6, 0.6))
                py = int(cur_y + slant_y + tremor_y - pad + bbox[1])

                if 0 <= px < out.width and 0 <= py < out.height:
                    overlay.alpha_composite(patch, (px, py))

                cur_x += cw + local_rng.uniform(-0.4, 1.4)
                for kind, s_i, e_i, extra in phrase_boxes:
                    if c_idx == e_i - 1:
                        span_end_x[s_i] = cur_x

        for kind, s_i, e_i, extra in phrase_boxes:
            if s_i in span_start_x and s_i in span_end_x:
                sx1, sx2 = int(span_start_x[s_i]), int(span_end_x[s_i])
                sy_mid = int(cur_y + (sx1 - x) * slope)
                if kind == "underline":
                    underline_spans.append((sx1, sx2, sy_mid + font_size + 7))
                elif kind == "strike":
                    strike_spans.append((sx1, sx2, sy_mid, extra))

        cur_y += font_size + line_spacing + (4 if has_tamil(line) else 0)

    # Hand-drawn slightly wavy double underlines
    for ux1, ux2, uy in underline_spans:
        for offset_y in (0, 5):
            pts = []
            steps = max(4, (ux2 - ux1) // 18)
            for k in range(steps + 1):
                px = ux1 + (ux2 - ux1) * k / steps
                py = uy + offset_y + float(local_rng.uniform(-1.6, 1.6))
                pts.append((px, py))
            od.line(pts, fill=(176, 26, 36, 215), width=2)

    # Crossed-out word + neat correction written just above
    for sx1, sx2, sy_top, corr_word in strike_spans:
        mid_y = sy_top + int(font_size * 0.56)
        od.line([(sx1 - 3, mid_y + 3), (sx2 + 3, mid_y - 3)], fill=(176, 26, 36, 225), width=3)
        od.line([(sx1 - 2, mid_y - 2), (sx2 + 2, mid_y + 2)], fill=(176, 26, 36, 195), width=2)
        draw_text_auto(overlay, (sx1 + 2, sy_top - font_size + 3), corr_word, corr_font, (176, 26, 36, 235), bold=True)

    out.alpha_composite(overlay)
    return out.convert("RGB"), int(cur_y)


def draw_typewriter_text(
    base: Image.Image,
    x: int,
    y: int,
    text: str,
    font_size: int = 21,
    max_width: int = 1130,
    line_spacing: int = 12,
    bold: bool = False,
    seed_offset: int = 0,
) -> Tuple[Image.Image, int]:
    """
    Render mechanical office typewriter text with per-character baseline jitter (+-0.6px)
    and slight ink ribbon density variation for 1989 and 1994 deeds.
    """
    if has_tamil(text):
        out = base.copy()
        f = FONTS["serif_b"](font_size) if bold else FONTS["serif"](font_size)
        end_y = draw_wrapped_text(out, x, y, text, f, max_width, fill=(32, 34, 38), line_spacing=line_spacing)
        return out, end_y

    local_rng = np.random.default_rng(seed=3100 + seed_offset)
    font = FONTS["type_b"](font_size) if bold else FONTS["type"](font_size)
    out = base.convert("RGBA")
    overlay = Image.new("RGBA", out.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)

    char_adv = font_size * 0.62
    max_cols = max(20, int(max_width / char_adv))
    words = text.split(" ")
    lines: List[str] = []
    cur = ""
    for w in words:
        cand = f"{cur} {w}".strip()
        if len(cand) <= max_cols:
            cur = cand
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)

    cur_y = float(y)
    for line in lines:
        cur_x = float(x)
        for ch in line:
            if ch == " ":
                cur_x += char_adv
                continue
            jitter_y = float(local_rng.uniform(-0.65, 0.65))
            jitter_x = float(local_rng.uniform(-0.25, 0.25))
            ink_gray = int(local_rng.integers(22, 54))
            alpha = int(local_rng.integers(200, 248))
            od.text((cur_x + jitter_x, cur_y + jitter_y), ch, fill=(ink_gray, ink_gray + 2, ink_gray + 6, alpha), font=font)
            cur_x += char_adv
        cur_y += font_size + line_spacing

    out.alpha_composite(overlay)
    return out.convert("RGB"), int(cur_y)


def draw_thumbprint_smudge(base: Image.Image, cx: int, cy: int, seed: int = 1) -> Image.Image:
    """Draw a realistic ink-smudged LTI thumbprint inside a box."""
    lrng = np.random.default_rng(seed=770 + seed)
    w, h = 110, 130
    tp = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(tp)
    ox, oy = w // 2, h // 2

    # Base ink smudge halo
    d.ellipse((ox - 34, oy - 44, ox + 34, oy + 44), fill=(36, 46, 108, 65))
    tp = tp.filter(ImageFilter.GaussianBlur(radius=4.5))
    d = ImageDraw.Draw(tp)

    # Concentric fingerprint ridge arcs
    for r in range(6, 38, 4):
        rx = int(r * 0.78)
        ry = int(r * 1.08)
        for ang_deg in range(0, 360, 12):
            if lrng.random() < 0.22:
                continue
            a1 = math.radians(ang_deg)
            a2 = math.radians(ang_deg + 10)
            x1 = ox + rx * math.cos(a1) + lrng.uniform(-0.7, 0.7)
            y1 = oy + ry * math.sin(a1) + lrng.uniform(-0.7, 0.7)
            x2 = ox + rx * math.cos(a2)
            y2 = oy + ry * math.sin(a2)
            d.line((x1, y1, x2, y2), fill=(26, 36, 98, int(lrng.integers(140, 220))), width=2)

    tp = _distress_stamp_alpha(tp, drop_rate=0.18).rotate(float(lrng.uniform(-14, 10)), resample=Image.BICUBIC)
    out = base.convert("RGBA")
    out.alpha_composite(tp, (cx - w // 2, cy - h // 2))
    return out.convert("RGB")


# ---------------------------------------------------------------------------
# Module 1: Authentic Bilingual India Non-Judicial Stamp Paper Header Block
# ---------------------------------------------------------------------------
def draw_non_judicial_stamp_header(base: Image.Image, cfg: Dict) -> Image.Image:
    """
    Draw a detailed bilingual (Tamil + English) India Non-Judicial Stamp Paper top header (~525px tall) with:
    - Engraved guilloche sinusoidal border (greenish-teal for 1989/1994, reddish-ochre for 2018)
    - Central Ashoka Lion Capital emblem seal + Dharma Chakra
    - இந்திய நீதிசாரா முத்திரைத் தாள் / INDIA NON JUDICIAL | தமிழ்நாடு அரசு / GOVERNMENT OF TAMIL NADU
    - Denomination banner + Serial No. + Diagonal Stamp Vendor Endorsement
    """
    out = base.convert("RGBA")
    d = ImageDraw.Draw(out)

    is_modern = cfg["year"] >= 2010
    if is_modern:
        primary = (138, 42, 34, 235)
        accent = (176, 76, 52, 185)
        bg_tint = (242, 224, 212, 195)
    else:
        primary = (22, 86, 68, 235)
        accent = (48, 124, 98, 185)
        bg_tint = (222, 234, 221, 195)

    x0, y0, x1, y1 = 80, 62, PAGE_W - 80, 585
    d.rectangle((x0, y0, x1, y1), fill=bg_tint, outline=primary, width=4)
    d.rectangle((x0 + 18, y0 + 18, x1 - 18, y1 - 18), outline=primary, width=2)

    # Engraved guilloche sinusoidal ribbon patterns along top, bottom, left, right borders
    for phase in (0.0, math.pi * 0.5, math.pi):
        top_pts, bot_pts = [], []
        for px in range(x0 + 22, x1 - 22, 6):
            dy = 6.5 * math.sin((px - x0) * 0.09 + phase)
            top_pts.append((px, y0 + 10 + dy))
            bot_pts.append((px, y1 - 10 + dy))
        d.line(top_pts, fill=accent, width=1)
        d.line(bot_pts, fill=accent, width=1)

        left_pts, right_pts = [], []
        for py in range(y0 + 22, y1 - 22, 6):
            dx = 6.5 * math.sin((py - y0) * 0.09 + phase)
            left_pts.append((x0 + 10 + dx, py))
            right_pts.append((x1 - 10 + dx, py))
        d.line(left_pts, fill=accent, width=1)
        d.line(right_pts, fill=accent, width=1)

    # Corner guilloche rosettes
    for rcx, rcy in [(x0 + 62, y0 + 62), (x1 - 62, y0 + 62), (x0 + 62, y1 - 62), (x1 - 62, y1 - 62)]:
        for rr in (34, 26, 18):
            d.ellipse((rcx - rr, rcy - rr, rcx + rr, rcy + rr), outline=accent, width=2)
        for a in range(0, 360, 30):
            rad = math.radians(a)
            d.line((rcx, rcy, rcx + 34 * math.cos(rad), rcy + 34 * math.sin(rad)), fill=accent, width=1)

    # Left & Right Denomination Medallions
    denom = cfg["stamp_value"]
    for mcx in (x0 + 155, x1 - 155):
        mcy = y0 + 148
        d.ellipse((mcx - 72, mcy - 72, mcx + 72, mcy + 72), outline=primary, width=4, fill=(246, 242, 232, 220))
        d.ellipse((mcx - 60, mcy - 60, mcx + 60, mcy + 60), outline=accent, width=2)
        draw_centered_text_auto(out, mcx, mcy - 34, f"ரூ.{denom}", FONTS["sans_b"](22), primary, bold=True)
        draw_centered_text_auto(out, mcx, mcy - 6, f"Rs.{denom}", FONTS["serif_b"](25), primary, bold=True)
        draw_centered_text_auto(out, mcx, mcy + 24, "ரூபாய் / RUPEES", FONTS["sans_b"](11), primary, bold=True)

    # Central Ashoka Lion Capital Seal Emblem
    ecx, ecy = PAGE_W // 2, y0 + 126
    d.ellipse((ecx - 68, ecy - 74, ecx + 68, ecy + 74), outline=primary, width=3, fill=(248, 244, 234, 225))
    d.polygon([(ecx - 28, ecy + 12), (ecx - 20, ecy - 42), (ecx - 8, ecy - 52), (ecx + 8, ecy - 52),
               (ecx + 20, ecy - 42), (ecx + 28, ecy + 12)], fill=primary)
    d.ellipse((ecx - 12, ecy - 54, ecx + 12, ecy - 28), fill=primary)
    d.ellipse((ecx - 26, ecy - 40, ecx - 8, ecy - 18), fill=primary)
    d.ellipse((ecx + 8, ecy - 40, ecx + 26, ecy - 18), fill=primary)
    d.rectangle((ecx - 34, ecy + 12, ecx + 34, ecy + 31), outline=primary, width=2, fill=(248, 244, 234, 255))
    d.ellipse((ecx - 8, ecy + 13, ecx + 8, ecy + 30), outline=primary, width=2)
    for sp in range(0, 360, 45):
        sr = math.radians(sp)
        d.line((ecx, ecy + 22, ecx + 8 * math.cos(sr), ecy + 22 + 8 * math.sin(sr)), fill=primary, width=1)
    d.rectangle((ecx - 40, ecy + 31, ecx + 40, ecy + 42), fill=primary)
    draw_centered_text_auto(out, ecx, ecy + 46, "SATYAMEVA JAYATE", FONTS["sans_b"](9), primary, bold=True)
    draw_centered_text_auto(out, ecx, ecy + 76, "சத்யமேவ ஜயதே", FONTS["sans_b"](11), primary, bold=True)

    # Main Bilingual Engraved Titles
    hdr_ta = "இந்திய நீதிசாரா முத்திரைத் தாள்"
    draw_centered_text_auto(out, ecx, y0 + 220, hdr_ta, FONTS["sans_b"](27), primary, bold=True)
    hdr_en = "INDIA NON JUDICIAL"
    draw_centered_text_auto(out, ecx, y0 + 255, hdr_en, FONTS["serif_b"](34), primary, bold=True)

    hdr2 = "தமிழ்நாடு அரசு / GOVERNMENT OF TAMIL NADU"
    f_hdr2 = fit_font_for_width(d, hdr2, FONTS["sans_b"], 22, 1080, min_size=16, bold=True)
    draw_centered_text_auto(out, ecx, y0 + 298, hdr2, f_hdr2, primary, bold=True)

    hdr3 = f"{cfg['stamp_words_ta']} / {cfg['stamp_words']}"
    d.rectangle((ecx - 375, y0 + 334, ecx + 375, y0 + 380), outline=primary, width=2, fill=(248, 245, 236, 235))
    f_hdr3 = fit_font_for_width(d, hdr3, FONTS["sans_b"], 21, 720, min_size=14, bold=True)
    draw_centered_text_auto(out, ecx, y0 + 342, hdr3, f_hdr3, primary, bold=True)

    # Bilingual Serial Number & Treasury Line on left (clear of corner rosette); Vendor Endorsement on right
    draw_text_auto(
        out, (x0 + 114, y1 - 102),
        f"வரிசை எண் / SERIAL NO.: {cfg['stamp_serial']}",
        FONTS["sans_b"](19), (155, 26, 26, 240), bold=True,
    )
    draw_text_auto(
        out, (x0 + 114, y1 - 64),
        f"கருவூலம் / TREASURY: {cfg['treasury']} ({cfg['stamp_date']})",
        FONTS["sans"](16), (35, 42, 48, 230), bold=False,
    )

    out = out.convert("RGB")

    # Diagonal Stamp Vendor Endorsement in right-lower margin of Stamp Paper (clear of corner rosette)
    out = draw_rect_stamp(
        out, 775, 444, 470, 114,
        [
            f"முத்திரை விற்பனையாளர் / STAMP VENDOR ({cfg['stamp_date']})",
            f"Vendor: {cfg['stamp_vendor']} | Lic: {cfg['vendor_lic']}",
            f"Sl.No: {cfg['vendor_sl']} | Value: ரூ. / Rs. {denom}/-",
            f"Sold to: {cfg['vendee_name']}",
        ],
        ink_rgba=(42, 36, 132, 195),
        tilt_deg=-3.8,
        font_size=13,
    )
    return out


# ---------------------------------------------------------------------------
# Table & PDF Helpers
# ---------------------------------------------------------------------------
def draw_table(
    img: Image.Image,
    x: int,
    y: int,
    col_widths: List[int],
    headers: Optional[List[str]],
    rows: List[List[str]],
    font_hdr: ImageFont.FreeTypeFont,
    font_cell: ImageFont.FreeTypeFont,
    hdr_fill: Tuple[int, int, int] = (218, 214, 198),
    border_color: Tuple[int, int, int] = (55, 52, 48),
    text_color: Tuple[int, int, int] = (24, 24, 28),
    pad_x: int = 10,
    pad_y: int = 10,
) -> int:
    """Render a wrapped grid table (with HarfBuzz Tamil support) onto aged paper and return bottom Y."""
    draw = ImageDraw.Draw(img)

    def wrap_cell(txt: str, width: int, font: ImageFont.FreeTypeFont, is_hdr: bool) -> List[str]:
        out_lines: List[str] = []
        avail = max(24, width - 2 * pad_x)
        for para in str(txt).split("\n"):
            words = para.split(" ")
            cur = ""
            for w in words:
                cand = f"{cur} {w}".strip()
                cw, _ = measure_text_auto(draw, cand, font, bold=is_hdr if is_hdr else None)
                if cw <= avail:
                    cur = cand
                else:
                    if cur:
                        out_lines.append(cur)
                    cur = w
            out_lines.append(cur)
        return out_lines or [""]

    cur_y = y
    if headers:
        wrapped_hdrs = [wrap_cell(h, w, font_hdr, True) for h, w in zip(headers, col_widths)]
        max_lines = max(len(c) for c in wrapped_hdrs)
        hdr_line_h = max(24, int(font_hdr.size) + 7)
        row_h = max_lines * hdr_line_h + 2 * pad_y
        cur_x = x
        for w, lines in zip(col_widths, wrapped_hdrs):
            draw.rectangle((cur_x, cur_y, cur_x + w, cur_y + row_h), fill=hdr_fill, outline=border_color, width=2)
            ty = cur_y + pad_y
            for ln in lines:
                draw_text_auto(img, (cur_x + pad_x, ty), ln, font_hdr, text_color, bold=True)
                ty += hdr_line_h
            cur_x += w
        cur_y += row_h

    cell_line_h = max(23, int(font_cell.size) + 7)
    for row in rows:
        wrapped_cells = [wrap_cell(c, w, font_cell, False) for c, w in zip(row, col_widths)]
        max_lines = max(len(c) for c in wrapped_cells)
        row_h = max_lines * cell_line_h + 2 * pad_y
        cur_x = x
        for w, lines in zip(col_widths, wrapped_cells):
            draw.rectangle((cur_x, cur_y, cur_x + w, cur_y + row_h), outline=border_color, width=2)
            ty = cur_y + pad_y
            for ln in lines:
                draw_text_auto(img, (cur_x + pad_x, ty), ln, font_cell, text_color)
                ty += cell_line_h
            cur_x += w
        cur_y += row_h
    return cur_y


def draw_wrapped_text(
    img: Image.Image,
    x: int,
    y: int,
    text: str,
    font: ImageFont.FreeTypeFont,
    max_width: int,
    fill: Tuple[int, int, int] = (24, 24, 28),
    line_spacing: int = 8,
) -> int:
    draw = ImageDraw.Draw(img)
    lines: List[str] = []
    for para in str(text).split("\n"):
        words = para.split(" ")
        cur = ""
        for w in words:
            cand = f"{cur} {w}".strip()
            cw, _ = measure_text_auto(draw, cand, font)
            if cw <= max_width:
                cur = cand
            else:
                if cur:
                    lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
    for line in lines:
        draw_text_auto(img, (x, y), line, font, fill)
        _, lh = measure_text_auto(draw, line, font)
        y += max(int(font.size), lh) + line_spacing
    return y


def images_to_pdf(images: List[Image.Image], out_pdf: Path) -> bool:
    """Embed scanned PIL images into an A4 PDF via ReportLab. Logs PermissionError safely."""
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    try:
        c = canvas.Canvas(str(out_pdf), pagesize=A4)
        pw, ph = A4
        for idx, im in enumerate(images):
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=91)
            buf.seek(0)
            c.drawImage(ImageReader(buf), 0, 0, width=pw, height=ph)
            if idx < len(images) - 1:
                c.showPage()
        c.save()
        return True
    except PermissionError as e:
        LOCKED_FILES.append((out_pdf.as_posix(), str(e)))
        print(f"[LOCKED FILE - PERMISSION DENIED] {out_pdf} -> {e}", file=sys.stderr)
        return False


# ---------------------------------------------------------------------------
# Document Template Renderers (Upgraded Realism)
# ---------------------------------------------------------------------------
def build_sale_deed_pdf(out_pdf: Path, cfg: Dict, save_p1_preview: Optional[Path] = None) -> None:
    """Generate a realistic 2-page bilingual (Tamil + English) scanned Tamil Nadu Sale Deed PDF."""
    is_legacy = cfg["year"] < 2000
    paper_rgb = (233, 224, 202) if is_legacy else (242, 237, 224)
    ink = (26, 26, 30)

    # --- PAGE 1: Non-Judicial Stamp Paper + Recitals ---
    p1 = create_aged_paper(PAGE_W, PAGE_H, base_rgb=paper_rgb, mottle_strength=10.0 if is_legacy else 6.0)
    p1 = draw_non_judicial_stamp_header(p1, cfg)
    d1 = ImageDraw.Draw(p1)

    # Traditional Tamil Nadu green/red document margin line
    d1.line((150, 600, 150, PAGE_H - 95), fill=(138, 62, 58), width=2)

    y = 612
    title_bi = "கிரயப் பத்திரம் / DEED OF ABSOLUTE SALE"
    title_font = FONTS["sans_b"](27)
    draw_centered_text_auto(p1, 735, y, title_bi, title_font, ink, bold=True)
    tw_t, _ = measure_text_auto(d1, title_bi, title_font, bold=True)
    d1.line((735 - tw_t // 2 - 10, y + 38, 735 + tw_t // 2 + 10, y + 38), fill=ink, width=2)
    y += 56

    meta_line = f"ஆவண எண் (Doc No.): {cfg['doc_no']}  |  சார்பதிவாளர் அலுவலகம்: {cfg['sro']}  |  நாள் (Dated): {cfg['reg_date']}"
    f_meta = fit_font_for_width(d1, meta_line, FONTS["sans_b"], 18, 1140, min_size=14, bold=True)
    draw_text_auto(p1, (175, y), meta_line, f_meta, (32, 36, 56), bold=True)
    y += 42

    ta_preamble = (
        f"விற்பனை ஆவணம்: {cfg['village_ta']} ({cfg['village']}) கிராமம், {cfg['taluk_ta']} ({cfg['taluk']}) வட்டம், "
        f"{cfg['district_ta']} ({cfg['district']}) மாவட்டம் — சர்வே எண் (Survey No.): {cfg['survey_short']} | "
        f"விஸ்தீரணம் (Extent): {cfg['extent_acres']:.2f} ஏக்கர் ({int(round(cfg['extent_acres'] * 100))} சென்ட் / {cfg['extent_hectares']:.3f} ஹெக்டேர்)."
    )
    y = draw_wrapped_text(p1, 175, y, ta_preamble, FONTS["sans_b"](18), 1135, (36, 40, 48), 8) + 14

    paragraphs = [
        (
            True,
            f"THIS DEED OF ABSOLUTE SALE is executed on this {cfg['reg_date_words']} "
            f"by {cfg['vendor_name']}, {cfg['vendor_relation']}, residing at {cfg['vendor_address']} "
            f"(hereinafter called the VENDOR) of the ONE PART;"
        ),
        (
            True,
            f"IN FAVOUR OF {cfg['vendee_name']}, {cfg['vendee_relation']}, residing at "
            f"{cfg['vendee_address']} (hereinafter called the PURCHASER / VENDEE) of the OTHER PART."
        ),
        (
            False,
            f"WHEREAS the Vendor is the absolute owner in peaceful possession and enjoyment of the "
            f"immovable property at {cfg['village']} Village, {cfg['taluk']} Taluk, {cfg['district']} District, "
            f"within {cfg['sro']}, acquired vide {cfg['prior_title']}."
        ),
        (
            False,
            f"AND WHEREAS the Vendor has agreed to convey the Schedule property to the Purchaser for a "
            f"total sale consideration of Rs. {cfg['consideration']}/- ({cfg['consideration_words']}), "
            f"free from prior encumbrances or court attachments on the date of execution."
        ),
        (
            False,
            f"NOW THIS DEED WITNESSETH that in receipt of full consideration of Rs. {cfg['consideration']}/-, "
            "the Vendor hereby grants, conveys, and assigns unto the Purchaser all right, title, and "
            "possession in the Schedule property TO HOLD unto the Purchaser absolutely and forever."
        ),
    ]

    for idx, (is_bold, para) in enumerate(paragraphs):
        if is_legacy:
            p1, y = draw_typewriter_text(p1, 175, y, para, font_size=18, max_width=1135, line_spacing=10, bold=is_bold, seed_offset=10 + idx * 7)
            y += 14
        else:
            f = FONTS["serif_b"](21) if is_bold else FONTS["serif"](21)
            y = draw_wrapped_text(p1, 175, y, para, f, 1135, ink, 9) + 16

    # Vendor handwritten signature + bilingual SRO presentation stamp
    p1, _ = draw_realistic_handwriting(
        p1, 825, PAGE_H - 220, f"Vendor / விற்பனையாளர்: {cfg['vendor_name']}",
        font_size=21, ink_rgb=(20, 42, 130), max_width=470, seed_offset=200 + cfg["year"]
    )
    p1 = draw_oval_sro_seal(
        p1, 305, PAGE_H - 210, 142, 72,
        top_text=f"{cfg['sro_ta']} / {cfg['sro'].upper()}",
        center_text=f"தாக்கல் / PRESENTED {cfg['reg_date']}",
        bottom_text=f"ஆவண எண் / DOC {cfg['doc_no']}",
        ink_rgba=(128, 28, 42, 185),
    )
    d1 = ImageDraw.Draw(p1)
    d1.text((1110, PAGE_H - 115), "Page 1 of 2", fill=(70, 68, 64), font=FONTS["mono"](17))

    deg_mode = cfg.get("degradation_mode", "aged_fold")
    p1 = apply_scan_effects(
        p1,
        angle_deg=cfg.get("skew1", -0.85),
        paper_rgb=paper_rgb,
        noise_std=4.2 if is_legacy else 2.8,
        fold_horizontal=(0.34, 0.68),
        fold_vertical=(0.50,) if is_legacy else (),
        punch_holes=True,
        staple_rust=is_legacy,
        mode=deg_mode,
    )
    if save_p1_preview is not None:
        save_p1_preview.parent.mkdir(parents=True, exist_ok=True)
        p1.save(save_p1_preview, format="PNG")

    # --- PAGE 2: Property Schedule, Witnesses, Thumbprint & SRO Endorsement ---
    p2 = create_aged_paper(PAGE_W, PAGE_H, base_rgb=paper_rgb, mottle_strength=10.0 if is_legacy else 6.0)
    d2 = ImageDraw.Draw(p2)
    d2.line((150, 90, 150, PAGE_H - 95), fill=(138, 62, 58), width=2)

    y = 104
    sched_title = "சொத்து விவரம் / SCHEDULE OF PROPERTY"
    sched_font = FONTS["sans_b"](28)
    draw_centered_text_auto(p2, 735, y, sched_title, sched_font, ink, bold=True)
    tw_s, _ = measure_text_auto(d2, sched_title, sched_font, bold=True)
    d2.line((735 - tw_s // 2 - 10, y + 38, 735 + tw_s // 2 + 10, y + 38), fill=ink, width=2)
    y += 58

    cents = int(round(cfg["extent_acres"] * 100))
    sched_rows = [
        ["பதிவு மாவட்டம் / சார்பதிவகம்\n(Reg. District / Sub-District)", f"{cfg['reg_district_ta']} ({cfg['reg_district']}) / {cfg['sro_ta']} ({cfg['sro']})"],
        ["மாவட்டம் / வட்டம் / கிராமம்\n(District / Taluk / Village)", f"{cfg['district_ta']} ({cfg['district']}) / {cfg['taluk_ta']} ({cfg['taluk']}) / {cfg['village_ta']} ({cfg['village']})"],
        ["சர்வே எண் / உட்பிரிவு\n(Survey / Sub-Division No.)", cfg["survey_label_bi"]],
        ["நில வகைப்பாடு (Classification)", cfg["classification_bi"]],
        ["விஸ்தீரணம் (Total Extent)", f"{cfg['extent_acres']:.2f} ஏக்கர் / Acres ({cents} சென்ட் / {cfg['extent_hectares']:.3f} ஹெக்டேர்)"],
        ["பட்டா எண் (Patta Reference)", cfg["prior_patta_bi"]],
        ["வடக்கு / North Boundary", cfg["boundaries"]["north"]],
        ["தெற்கு / South Boundary", cfg["boundaries"]["south"]],
        ["கிழக்கு / East Boundary", cfg["boundaries"]["east"]],
        ["மேற்கு / West Boundary", cfg["boundaries"]["west"]],
    ]
    cell_font = FONTS["sans"](18)
    hdr_font = FONTS["sans_b"](18)
    y = draw_table(
        p2, 175, y, [415, 725],
        ["விவரம் / Particulars", "சொத்து விவர விளக்கம் / Property Schedule Description"],
        sched_rows, hdr_font, cell_font, pad_y=8,
    ) + 28

    draw_text_auto(p2, (175, y), "சாட்சிகள் / WITNESSES TO EXECUTION:", hdr_font, ink, bold=True)
    y += 34
    p2, y1_end = draw_realistic_handwriting(p2, 195, y, f"1. {cfg['witness_1']}", font_size=21, ink_rgb=(24, 42, 118), max_width=620, seed_offset=301 + cfg["year"])
    p2, y2_end = draw_realistic_handwriting(p2, 195, y1_end + 8, f"2. {cfg['witness_2']}", font_size=21, ink_rgb=(24, 42, 118), max_width=620, seed_offset=302 + cfg["year"])
    p2, _ = draw_realistic_handwriting(p2, 870, y + 6, f"Sd/- {cfg['vendor_name']}", font_size=24, ink_rgb=(20, 38, 125), max_width=420, seed_offset=303 + cfg["year"])
    draw_text_auto(p2, (880, y + 52), "(விற்பனையாளர் / Executant - Vendor)", FONTS["sans"](17), ink)
    y = max(y2_end, y + 88) + 24

    # Ink-smudged thumbprint box + Fee Receipt + SRO Registration Endorsement
    d2 = ImageDraw.Draw(p2)
    d2.rectangle((175, y, 365, y + 175), outline=(65, 62, 58), width=2)
    p2 = draw_thumbprint_smudge(p2, 270, y + 70, seed=cfg["year"])
    draw_centered_text_auto(p2, 270, y + 144, "இ.கை.ரேகை / LTI Vendor", FONTS["sans"](13), ink)

    p2 = draw_rect_stamp(
        p2, 405, y + 5, 815, 162,
        [
            f"பதிவு ஆவண எண் / REGISTERED DOC NO. {cfg['doc_no']} (BOOK 1)",
            f"VOL: {cfg['vol_no']} | PAGES: {cfg['pages']} | DATE: {cfg['reg_date']}",
            f"கட்டண ரசீது / REG FEE RECEIPT: {cfg['fee_receipt']} | PAID",
            f"சார்பதிவாளர் / SUB-REGISTRAR, {cfg['sro_ta']} ({cfg['sro'].upper()})",
        ],
        ink_rgba=(28, 48, 138, 195),
        tilt_deg=-2.4,
        font_size=15,
    )
    p2 = draw_oval_sro_seal(
        p2, 1105, y + 238, 144, 74,
        top_text=f"{cfg['sro_ta']} / {cfg['sro'].upper()}",
        center_text="சார்பதிவாளர் / SUB-REGISTRAR",
        bottom_text=f"ஆண்டு / YEAR {cfg['year']}",
        ink_rgba=(135, 28, 36, 190),
    )
    d2 = ImageDraw.Draw(p2)
    d2.text((1110, PAGE_H - 115), "Page 2 of 2", fill=(70, 68, 64), font=FONTS["mono"](17))

    p2 = apply_scan_effects(
        p2,
        angle_deg=cfg.get("skew2", 0.70),
        paper_rgb=paper_rgb,
        noise_std=4.2 if is_legacy else 2.8,
        fold_horizontal=(0.34, 0.68),
        fold_vertical=(0.50,) if is_legacy else (),
        punch_holes=True,
        staple_rust=False,
        mode=deg_mode,
    )
    images_to_pdf([p1, p2], out_pdf)


def build_patta_chitta_pdf(out_pdf: Path, cfg: Dict) -> None:
    """Generate a realistic bilingual (Tamil + English) Tamil Nadu Taluk Patta / Chitta Extract PDF."""
    paper_rgb = (242, 238, 228)
    img = create_aged_paper(PAGE_W, PAGE_H, base_rgb=paper_rgb, mottle_strength=5.5, fiber_strength=3.2)
    d = ImageDraw.Draw(img)
    ink = (20, 24, 30)

    d.rectangle((68, 68, PAGE_W - 68, PAGE_H - 78), outline=(45, 55, 72), width=3)
    d.rectangle((68, 68, PAGE_W - 68, 238), fill=(224, 230, 236), outline=(45, 55, 72), width=3)

    b1 = "தமிழ்நாடு அரசு — வருவாய்த் துறை / GOVERNMENT OF TAMIL NADU — REVENUE DEPARTMENT"
    f_b1 = fit_font_for_width(d, b1, FONTS["sans_b"], 23, PAGE_W - 180, min_size=16, bold=True)
    draw_centered_text_auto(img, PAGE_W // 2, 84, b1, f_b1, (22, 42, 86), bold=True)

    b2 = "பட்டா / சிட்டா விவரங்கள் (PATTA / CHITTA EXTRACT)"
    f_b2 = fit_font_for_width(d, b2, FONTS["sans_b"], 24, PAGE_W - 180, min_size=17, bold=True)
    draw_centered_text_auto(img, PAGE_W // 2, 128, b2, f_b2, ink, bold=True)

    b3 = f"படிவம் 10(1) / Form 10(1)  |  நாள் / Date: {cfg['issue_date']}  |  Ref: {cfg['ref_no']}"
    draw_centered_text_auto(img, PAGE_W // 2, 178, b3, FONTS["sans"](18), (55, 65, 80))

    y = 264
    meta_rows = [
        ["மாவட்டம் (District)", f"{cfg['district_ta']} ({cfg['district']})", "வட்டம் (Taluk)", f"{cfg['taluk_ta']} ({cfg['taluk']})"],
        ["கிராமம் (Village)", f"{cfg['village_ta']} ({cfg['village']})", "பட்டா எண் (Patta No.)", cfg["patta_no"]],
        ["புல எண் & உட்பிரிவு\n(Survey & Sub-div)", cfg["survey_subdiv_display"], "மாற்ற நிலை\n(Mutation Status)", cfg["mutation_status"]],
    ]
    y = draw_table(img, 95, y, [275, 330, 255, 350], None, meta_rows, FONTS["sans_b"](18), FONTS["sans"](18), hdr_fill=(226, 224, 214), pad_y=9) + 28

    draw_text_auto(img, (95, y), "1. பட்டாதாரர் பெயர் மற்றும் விவரம் / REGISTERED PATTADAR DETAILS", FONTS["sans_b"](21), (22, 42, 86), bold=True)
    y += 36
    y = draw_table(
        img, 95, y, [85, 395, 345, 385],
        ["வ.எண்\nSl.", "பட்டாதாரர் பெயர்\nRegistered Pattadar", "தந்தை / கணவர் பெயர்\nFather / Spouse Name", "வருவாய் குறிப்பு\nRevenue Remarks"],
        cfg["pattadars"], FONTS["sans_b"](17), FONTS["sans"](17), hdr_fill=(226, 228, 232), pad_y=9
    ) + 30

    draw_text_auto(img, (95, y), "2. புல எண் மற்றும் பரப்பளவு விவரம் / SURVEY NUMBER & EXTENT SCHEDULE", FONTS["sans_b"](21), (22, 42, 86), bold=True)
    y += 36
    y = draw_table(
        img, 95, y, [185, 225, 225, 195, 195, 185],
        ["புல எண்\nSurvey No.", "உட்பிரிவு / பழைய எண்\nSub-Div / Old Ref", "நில வகைப்பாடு\nClassification", "ஹெக்டேர்\nHectares", "ஏக்கர்\nAcres", "கிஸ்து / வரி\nKist (Rs.)"],
        cfg["land_rows"], FONTS["sans_b"](16), FONTS["sans"](17), hdr_fill=(226, 228, 232), pad_y=9
    ) + 28

    if cfg.get("notes"):
        d = ImageDraw.Draw(img)
        box_top = y
        d.rectangle((95, box_top, PAGE_W - 95, box_top + 162), fill=(246, 240, 220), outline=(140, 110, 45), width=2)
        draw_text_auto(img, (115, box_top + 14), "வருவாய்த் துறை குறிப்பு / REVENUE OFFICE OBSERVATION:", FONTS["sans_b"](18), (120, 75, 10), bold=True)
        draw_wrapped_text(img, 115, box_top + 48, cfg["notes"], FONTS["sans"](16), 1170, (40, 35, 20), 7)

    # QR Code mock + Digital Verification Box
    d = ImageDraw.Draw(img)
    qr_x, qr_y = 105, PAGE_H - 340
    d.rectangle((qr_x, qr_y, qr_x + 170, qr_y + 170), outline=ink, width=2)
    cell = 10
    for r in range(15):
        for col in range(15):
            if (r < 4 and col < 4) or (r < 4 and col > 10) or (r > 10 and col < 4) or RNG.random() > 0.52:
                d.rectangle((qr_x + 10 + col * cell, qr_y + 10 + r * cell, qr_x + 10 + (col + 1) * cell - 1, qr_y + 10 + (r + 1) * cell - 1), fill=ink)
    draw_text_auto(img, (qr_x, qr_y + 180), "TN e-Services சரிபார்ப்பு", FONTS["sans"](14), (60, 60, 60))

    d.rectangle((798, qr_y + 10, PAGE_W - 96, qr_y + 178), outline=(45, 95, 55), width=2)
    draw_text_auto(img, (814, qr_y + 22), "மின்-சரிபார்க்கப்பட்டது / DIGITALLY VERIFIED", FONTS["sans_b"](16), (35, 95, 45), bold=True)
    tahsildar_txt = f"மண்டல துணை வட்டாட்சியர் / Zonal Dy. Tahsildar, {cfg['taluk']}"
    f_tah = fit_font_for_width(d, tahsildar_txt, FONTS["sans"], 15, (PAGE_W - 96) - 828, min_size=12)
    draw_text_auto(img, (814, qr_y + 58), tahsildar_txt, f_tah, ink)
    draw_text_auto(img, (814, qr_y + 92), f"ஒப்பம் நாள் / Signed On: {cfg['issue_date']}", FONTS["sans"](16), ink)
    draw_text_auto(img, (814, qr_y + 128), "குறிப்பு: பட்டா வருவாய் ஆவணம் மட்டுமே.", FONTS["sans"](15), (80, 80, 85))

    img = draw_circular_stamp(
        img, 660, PAGE_H - 250, 96,
        top_text=f"வட்டாட்சியர் அலுவலகம், {cfg['taluk_ta']}",
        center_text="TAHSILDAR SEAL",
        bottom_text=f"{cfg['taluk'].upper()}, {cfg['district'].upper()}",
        ink_rgba=(32, 65, 145, 190),
    )
    img = draw_rect_stamp(
        img, 305, PAGE_H - 285, 255, 78,
        ["சான்றொப்ப நகல் / CERTIFIED COPY", f"வட்டம் / TALUK: {cfg['taluk'].upper()}"],
        ink_rgba=(138, 32, 42, 180),
        font_size=14,
    )
    img = apply_scan_effects(
        img,
        angle_deg=cfg.get("skew", 0.65),
        paper_rgb=paper_rgb,
        noise_std=3.0,
        fold_horizontal=(0.50,),
        punch_holes=True,
        mode=cfg.get("degradation_mode", "aged_fold"),
    )
    images_to_pdf([img], out_pdf)


def build_vao_adangal_png(out_png: Path, cfg: Dict) -> None:
    """Generate a scanned VAO Adangal register PNG (bilingual or pure Tamil-only) with jagged handwriting & seal."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    paper_rgb = (234, 226, 204)  # Aged VAO ledger paper
    img = create_aged_paper(PAGE_W, PAGE_H, base_rgb=paper_rgb, mottle_strength=9.5, fiber_strength=4.5)
    d = ImageDraw.Draw(img)
    ink = (25, 25, 30)
    tamil_only = bool(cfg.get("tamil_only", False))

    d.rectangle((62, 65, PAGE_W - 60, PAGE_H - 70), outline=(70, 55, 40), width=3)

    if tamil_only:
        h1 = "கிராமக் கணக்கு எண். 2 — அடங்கல் பதிவேடு"
        h2 = "தமிழ்நாடு அரசு வருவாய்த் துறை — கிராம நிர்வாக அலுவலகம்"
        h3 = f"மாவட்டம்: {cfg['district_ta']}  |  வட்டம்: {cfg['taluk_ta']}  |  கிராமம்: {cfg['village_ta']}"
        h4 = f"பசலி ஆண்டு: {cfg['fasli']}  |  வழங்கிய நாள்: {cfg['extract_date']}"
        draw_centered_text_auto(img, PAGE_W // 2, 82, h1, FONTS["sans_b"](25), ink, bold=True)
        draw_centered_text_auto(img, PAGE_W // 2, 120, h2, FONTS["sans_b"](19), (45, 45, 50), bold=True)
        f_h3 = fit_font_for_width(d, h3, FONTS["sans"], 18, PAGE_W - 180, min_size=14)
        draw_centered_text_auto(img, PAGE_W // 2, 154, h3, f_h3, ink)
        draw_centered_text_auto(img, PAGE_W // 2, 186, h4, FONTS["sans"](17), (60, 55, 50))
        d.line((75, 224, PAGE_W - 75, 224), fill=(70, 55, 40), width=2)

        y = 248
        y = draw_table(
            img, 82, y, [120, 115, 225, 165, 205],
            ["புல எண்", "பட்டா எண்", "பட்டாதாரர் பெயர்", "பரப்பளவு", "சாகுபடி / பயன்பாடு"],
            cfg["rows"], FONTS["sans_b"](16), FONTS["sans"](15), hdr_fill=(222, 214, 192), pad_x=8, pad_y=9
        ) + 28
        y = draw_table(
            img, 82, y, [275, 555],
            ["பதிவேடு தலைப்பு", "கிராம நிர்வாகப் பதிவு விவரம்"],
            cfg["ledger_details"], FONTS["sans_b"](16), FONTS["sans"](16), hdr_fill=(222, 214, 192), pad_x=8, pad_y=9
        ) + 34
    else:
        h1 = "கிராமக் கணக்கு எண். 2 — அடங்கல் பதிவேடு"
        h2 = "(VILLAGE ACCOUNT NO. 2 — ADANGAL EXTRACT)"
        h3 = (
            f"மாவட்டம் (District): {cfg['district_ta']} ({cfg['district']})  |  "
            f"வட்டம் (Taluk): {cfg['taluk_ta']} ({cfg['taluk']})  |  "
            f"கிராமம் (Village): {cfg['village_ta']} ({cfg['village']})"
        )
        h4 = f"பசலி ஆண்டு (Fasli Year): {cfg['fasli']}  |  நாள் (Extract Date): {cfg['extract_date']}"

        draw_centered_text_auto(img, PAGE_W // 2, 82, h1, FONTS["sans_b"](25), ink, bold=True)
        draw_centered_text_auto(img, PAGE_W // 2, 118, h2, FONTS["serif_b"](21), ink, bold=True)
        f_h3 = fit_font_for_width(d, h3, FONTS["sans"], 18, PAGE_W - 180, min_size=14)
        draw_centered_text_auto(img, PAGE_W // 2, 152, h3, f_h3, ink)
        draw_centered_text_auto(img, PAGE_W // 2, 184, h4, FONTS["sans"](17), (60, 55, 50))
        d.line((75, 222, PAGE_W - 75, 222), fill=(70, 55, 40), width=2)

        y = 248
        y = draw_table(
            img, 82, y, [130, 125, 215, 160, 200],
            ["புல எண்\nSurvey No.", "பட்டா எண்\nPatta No.", "பட்டாதாரர் பெயர்\nPattadar", "பரப்பளவு\nExtent", "சாகுபடி / பயன்பாடு\nCrop / Land Use"],
            cfg["rows"], FONTS["sans_b"](15), FONTS["sans"](15), hdr_fill=(222, 214, 192), pad_x=8, pad_y=8
        ) + 28

        y = draw_table(
            img, 82, y, [275, 555],
            ["பதிவேடு விவரம் / Register Field", "கிராம நிர்வாகப் பதிவு / VAO Ledger Entry"],
            cfg["ledger_details"], FONTS["sans_b"](16), FONTS["sans"](16), hdr_fill=(222, 214, 192), pad_x=8, pad_y=9
        ) + 34

    # Red margin vertical rule + handwritten VAO annotations
    blue_pen = (18, 42, 138)
    red_pen = (165, 24, 34)
    d = ImageDraw.Draw(img)
    d.line((928, 248, 928, 960), fill=red_pen, width=3)

    margin_hdr = "கிராம நிர்வாக அலுவலர் குறிப்பு:" if tamil_only else "VAO குறிப்பு / FIELD NOTE:"
    img, _ = draw_realistic_handwriting(
        img, 946, 252, margin_hdr,
        font_size=20 if tamil_only else 21, ink_rgb=red_pen, max_width=365, seed_offset=11, line_slant_deg=-0.5
    )

    my = 312 if tamil_only else 304
    for idx, line in enumerate(cfg["margin_note_lines"]):
        img, my = draw_realistic_handwriting(
            img, 948, my, line,
            font_size=19, ink_rgb=blue_pen, max_width=365, line_spacing=10,
            seed_offset=20 + idx * 13,
            double_underline_phrases=cfg.get("margin_underlines", ["ABSENT", "பட்டா 814-ல்", "செய்யப்படவில்லை!"]),
            line_slant_deg=-0.35,
        )
        my += 12

    # Bottom handwritten inspection & kist endorsement box
    box_top = max(y, 920)
    box_h = 470
    d = ImageDraw.Draw(img)
    d.rectangle((82, box_top, 910, box_top + box_h), outline=blue_pen, width=2)
    box_hdr = "கள ஆய்வு மற்றும் கிஸ்து குறிப்பு (கையெழுத்து):" if tamil_only else "VAO ஆய்வு & கிஸ்து குறிப்பு / Inspection Note (Handwritten):"
    img, _ = draw_realistic_handwriting(
        img, 100, box_top + 16, box_hdr,
        font_size=20, ink_rgb=red_pen, max_width=790, seed_offset=55
    )
    d = ImageDraw.Draw(img)
    d.line((100, box_top + 54, 740, box_top + 54), fill=red_pen, width=2)

    by = box_top + 76
    for idx, line in enumerate(cfg["bottom_note_lines"]):
        img, by = draw_realistic_handwriting(
            img, 102, by, line,
            font_size=20, ink_rgb=blue_pen, max_width=790, line_spacing=11,
            seed_offset=80 + idx * 17,
            double_underline_phrases=cfg.get("bottom_underlines", ["Rs. 420/-", "oral family split", "வாய்மொழி பாகப்பிரிவினை"]),
            line_slant_deg=0.25,
        )
        by += 14

    sig_prefix = "ஒப்பம் / " if tamil_only else "Sd/- "
    img, _ = draw_realistic_handwriting(
        img, 950, box_top + 275, f"{sig_prefix}{cfg['vao_name']}",
        font_size=22, ink_rgb=blue_pen, max_width=370, seed_offset=99, line_slant_deg=-1.8
    )
    if tamil_only:
        draw_text_auto(img, (946, box_top + 320), "கிராம நிர்வாக அலுவலர்", FONTS["sans"](16), ink)
        draw_text_auto(img, (946, box_top + 348), f"{cfg['village_ta']} கிராமம்", FONTS["sans"](16), ink)
        img = draw_circular_stamp(
            img, 1120, box_top + 145, 98,
            top_text="கிராம நிர்வாக அலுவலர்",
            center_text=cfg["village_ta"],
            bottom_text=f"{cfg['taluk_ta']} வட்டம்",
            ink_rgba=(28, 48, 138, 190),
        )
        img = draw_rect_stamp(
            img, 102, box_top + box_h + 26, 365, 76,
            ["உண்மை நகல்", f"கிராம நிர்வாக அலுவலர், {cfg['village_ta']}"],
            ink_rgba=(132, 26, 36, 180),
            font_size=15,
        )
    else:
        draw_text_auto(img, (946, box_top + 320), "கிராம நிர்வாக அலுவலர் / VAO", FONTS["sans"](16), ink)
        draw_text_auto(img, (946, box_top + 348), f"{cfg['village_ta']} ({cfg['village']} Village)", FONTS["sans"](16), ink)
        img = draw_circular_stamp(
            img, 1120, box_top + 145, 98,
            top_text=f"கிராம நிர்வாக அலுவலர், {cfg['village_ta']}",
            center_text=f"VAO SEAL, {cfg['village'].upper()}",
            bottom_text=f"{cfg['taluk_ta']} / {cfg['taluk'].upper()}",
            ink_rgba=(28, 48, 138, 190),
        )
        img = draw_rect_stamp(
            img, 102, box_top + box_h + 26, 365, 76,
            ["உண்மை நகல் / CERTIFIED TRUE COPY", f"VAO, {cfg['village_ta']} ({cfg['village'].upper()})"],
            ink_rgba=(132, 26, 36, 180),
            font_size=15,
        )

    img = apply_scan_effects(
        img,
        angle_deg=-0.95,
        paper_rgb=paper_rgb,
        noise_std=4.5,
        fold_horizontal=(0.33, 0.67),
        fold_vertical=(0.52,),
        punch_holes=True,
        staple_rust=True,
        mode=cfg.get("degradation_mode", "aged_fold"),
    )
    img.save(out_png, format="PNG")


def build_ec_pdf(out_pdf: Path, cfg: Dict) -> None:
    """Generate a scanned bilingual Sub-Registrar Encumbrance Certificate (EC / வில்லங்கச் சான்று) PDF."""
    paper_rgb = (242, 239, 230)
    img = create_aged_paper(PAGE_W, PAGE_H, base_rgb=paper_rgb, mottle_strength=5.8, fiber_strength=3.2)
    d = ImageDraw.Draw(img)
    ink = (20, 24, 30)

    d.rectangle((66, 66, PAGE_W - 66, PAGE_H - 74), outline=(45, 55, 70), width=3)
    d.rectangle((66, 66, PAGE_W - 66, 232), fill=(224, 229, 236), outline=(45, 55, 70), width=3)

    ec_h1 = "பதிவுத் துறை, தமிழ்நாடு அரசு / REGISTRATION DEPARTMENT — GOVT. OF TAMIL NADU"
    f_eh1 = fit_font_for_width(d, ec_h1, FONTS["sans_b"], 22, PAGE_W - 170, min_size=15, bold=True)
    draw_centered_text_auto(img, PAGE_W // 2, 82, ec_h1, f_eh1, (20, 40, 85), bold=True)

    ec_h2 = "வில்லங்கச் சான்று (ENCUMBRANCE CERTIFICATE — FORM NO. 15)"
    f_eh2 = fit_font_for_width(d, ec_h2, FONTS["sans_b"], 22, PAGE_W - 170, min_size=15, bold=True)
    draw_centered_text_auto(img, PAGE_W // 2, 124, ec_h2, f_eh2, ink, bold=True)

    ec_h3 = f"சார்பதிவகம் (SRO): {cfg['sro']}  |  சான்று எண் (Cert No): {cfg['cert_no']}  |  நாள்: {cfg['issue_date']}"
    draw_centered_text_auto(img, PAGE_W // 2, 172, ec_h3, FONTS["sans"](17), (55, 65, 80))

    y = 256
    hdr_rows = [
        ["தேடல் காலம்\n(Search Period)", cfg["period"], "கிராமம் & வட்டம்\n(Village & Taluk)", f"{cfg['village_ta']} ({cfg['village']}), {cfg['taluk_ta']} ({cfg['taluk']})"],
        ["சர்வே எண்\n(Survey / Sub-Div No.)", cfg["survey_no"], "விஸ்தீரணம்\n(Extent Searched)", cfg["extent"]],
        ["மொத்த பதிவுகள்\n(Total Entries Found)", str(len(cfg["entries"])), "விண்ணப்பதாரர்\n(Applicant)", cfg["applicant"]],
    ]
    y = draw_table(img, 88, y, [255, 365, 245, 360], None, hdr_rows, FONTS["sans_b"](16), FONTS["sans"](16), hdr_fill=(226, 224, 216), pad_y=8) + 28

    draw_text_auto(img, (88, y), "பதிவு செய்யப்பட்ட பரிவர்த்தனைகள் / INDEX OF REGISTERED TRANSACTIONS:", FONTS["sans_b"](19), (20, 40, 85), bold=True)
    y += 34

    ec_rows = []
    for idx, e in enumerate(cfg["entries"], 1):
        ec_rows.append([
            str(idx),
            f"{e['doc_no']}\n{e['reg_date']}",
            e["nature"],
            e["executant"],
            e["claimant"],
            f"{e['vol_page']}\n{e['value']}",
            f"{e['survey_extent']}\n{e['remarks']}",
        ])

    y = draw_table(
        img, 88, y, [70, 165, 165, 195, 210, 165, 255],
        [
            "வ.எண்\n(Sl.No)",
            "ஆவண எண் & ஆண்டு\n(Doc No & Year)",
            "ஆவணத் தன்மை\n(Nature)",
            "எழுதிக் கொடுத்தவர்\n(Executant)",
            "எழுதி வாங்கியவர்\n(Claimant)",
            "தொகுதி / மதிப்பு\n(Vol / Value)",
            "சொத்து விவரம்\n(Property Details)",
        ],
        ec_rows, FONTS["sans_b"](14), FONTS["sans"](15), hdr_fill=(224, 228, 232), pad_x=7, pad_y=9,
    ) + 32

    d = ImageDraw.Draw(img)
    d.rectangle((88, y, PAGE_W - 88, y + 148), fill=(246, 241, 226), outline=(110, 95, 70), width=2)
    draw_text_auto(img, (108, y + 14), "சான்று சுருக்கம் & தேடல் உறுதிமொழி / CERTIFICATE SUMMARY & SEARCH DECLARATION:", FONTS["sans_b"](17), ink, bold=True)
    draw_wrapped_text(img, 108, y + 48, cfg["summary_note"], FONTS["sans"](17), 1185, ink, 7)

    img = draw_rect_stamp(
        img, 105, PAGE_H - 255, 600, 122,
        [
            f"சார்பதிவாளர் அலுவலகம் / SRO: {cfg['sro_ta']} ({cfg['sro'].upper()})",
            f"தேடல் காலம் / EC PERIOD: {cfg['period']}",
            f"பதிவுகள் / ENTRIES CERTIFIED: {len(cfg['entries'])}",
        ],
        ink_rgba=(30, 55, 140, 190),
        font_size=15,
    )
    img = draw_oval_sro_seal(
        img, 1095, PAGE_H - 205, 144, 72,
        top_text=f"{cfg['sro_ta']} / {cfg['sro'].upper()}",
        center_text="வில்லங்கச் சான்று / ENCUMBRANCE",
        bottom_text="சான்றளிக்கப்பட்டது / CERTIFIED",
        ink_rgba=(135, 28, 35, 188),
    )
    img = apply_scan_effects(
        img,
        angle_deg=cfg.get("skew", -0.60),
        paper_rgb=paper_rgb,
        noise_std=3.0,
        fold_horizontal=(0.50,),
        punch_holes=True,
        mode=cfg.get("degradation_mode", "aged_fold"),
    )
    images_to_pdf([img], out_pdf)


def _make_label_box_rgba(
    text: str,
    font_size: int = 18,
    bold: bool = True,
    text_rgb: Tuple[int, int, int] = (17, 24, 39),
    bg_rgba: Optional[Tuple[int, int, int, int]] = (245, 241, 230, 235),
    edge_rgba: Optional[Tuple[int, int, int, int]] = (75, 85, 99, 255),
    edge_w: int = 2,
    pad_x: int = 12,
    pad_y: int = 8,
    rot_deg: float = 0.0,
) -> Image.Image:
    """Render a multi-line HarfBuzz-shaped Tamil+English label box as an RGBA image for FMB plots."""
    lines = str(text).split("\n")
    dummy_d = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    font = FONTS["sans_b"](font_size) if bold else FONTS["sans"](font_size)

    line_sizes = [measure_text_auto(dummy_d, ln, font, bold=bold) for ln in lines]
    max_w = max((w for w, _ in line_sizes), default=20)
    line_h = max(font_size + 6, max((h for _, h in line_sizes), default=font_size + 6))
    box_w = max_w + pad_x * 2
    box_h = len(lines) * line_h + pad_y * 2

    box = Image.new("RGBA", (box_w + 4, box_h + 4), (0, 0, 0, 0))
    bd = ImageDraw.Draw(box)
    if bg_rgba is not None or edge_rgba is not None:
        bd.rounded_rectangle(
            (2, 2, box_w + 1, box_h + 1),
            radius=8,
            fill=bg_rgba,
            outline=edge_rgba,
            width=edge_w if edge_rgba is not None else 0,
        )

    cy = 2 + pad_y
    for ln, (lw, _) in zip(lines, line_sizes):
        lx = 2 + (box_w - lw) / 2.0
        draw_text_auto(box, (lx, cy), ln, font, (*text_rgb, 255), bold=bold)
        cy += line_h

    if abs(rot_deg) > 0.5:
        box = box.rotate(rot_deg, resample=Image.BICUBIC, expand=True)
    return box


def build_fmb_sketch_png(out_png: Path, cfg: Dict) -> None:
    """Render sharp vector FMB geometry onto toned survey paper with HarfBuzz Tamil labels & seal."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    survey_bg = "#F1EAD7"
    dpi = 170
    fig, ax = plt.subplots(figsize=(10.5, 8.6), dpi=dpi)
    fig.patch.set_facecolor(survey_bg)
    ax.set_facecolor(survey_bg)

    poly_pts = np.array(cfg["poly_pts"])
    ax.add_patch(patches.Polygon(poly_pts, closed=True, facecolor="#E8DEC6", edgecolor="#18181B", linewidth=2.5))

    g_start, g_end = cfg["g_line"]
    ax.plot([g_start[0], g_end[0]], [g_start[1], g_end[1]], linestyle="--", color="#B91C1C", linewidth=1.7, label="G-Line (Chain Baseline)")
    for ox1, oy1, ox2, oy2 in cfg.get("offsets", []):
        ax.plot([ox1, ox2], [oy1, oy2], linestyle=":", color="#1D4ED8", linewidth=1.4)
    for sx1, sy1, sx2, sy2 in cfg.get("subdiv_lines", []):
        ax.plot([sx1, sx2], [sy1, sy2], linestyle="-.", color="#15803D", linewidth=1.6)
    for px1, py1, px2, py2 in cfg.get("pencil_splits", []):
        ax.plot([px1, px2], [py1, py2], linestyle=":", color="#4B5563", linewidth=2.1)

    zoom = 72.0 / dpi  # 1:1 pixel mapping inside matplotlib figure

    for px, py, ptxt in cfg.get("pencil_labels", []):
        p_im = _make_label_box_rgba(
            ptxt, font_size=14, bold=False, text_rgb=(55, 65, 81),
            bg_rgba=(232, 222, 198, 210), edge_rgba=(107, 114, 128, 180), edge_w=1, pad_x=6, pad_y=4,
        )
        ax.add_artist(AnnotationBbox(OffsetImage(np.asarray(p_im), zoom=zoom), (px, py), frameon=False))

    for lx, ly, txt, rot in cfg["edge_labels"]:
        lbl_im = _make_label_box_rgba(
            txt, font_size=16, bold=True, text_rgb=(17, 24, 39),
            bg_rgba=(241, 234, 215, 225), edge_rgba=None, pad_x=6, pad_y=4, rot_deg=rot,
        )
        ax.add_artist(AnnotationBbox(OffsetImage(np.asarray(lbl_im), zoom=zoom), (lx, ly), frameon=False))

    cx, cy = cfg["center_pos"]
    ctr_im = _make_label_box_rgba(
        cfg["center_label"], font_size=19, bold=True, text_rgb=(17, 24, 39),
        bg_rgba=(250, 247, 238, 242), edge_rgba=(55, 65, 81, 255), edge_w=2, pad_x=14, pad_y=10,
    )
    ax.add_artist(AnnotationBbox(OffsetImage(np.asarray(ctr_im), zoom=zoom), (cx, cy), frameon=False))

    for nx, ny, ntxt, is_conflict in cfg["neighbors"]:
        edge_col = (185, 28, 28, 255) if is_conflict else (75, 85, 99, 255)
        bg_col = (254, 226, 226, 242) if is_conflict else (245, 241, 230, 240)
        txt_col = (153, 27, 27) if is_conflict else (31, 41, 55)
        nb_im = _make_label_box_rgba(
            ntxt, font_size=16, bold=True, text_rgb=txt_col,
            bg_rgba=bg_col, edge_rgba=edge_col, edge_w=2, pad_x=11, pad_y=7,
        )
        ax.add_artist(AnnotationBbox(OffsetImage(np.asarray(nb_im), zoom=zoom), (nx, ny), frameon=False))

    ax.annotate("", xy=(9.45, 8.85), xytext=(9.45, 7.65),
                arrowprops=dict(facecolor="#111827", width=2.5, headwidth=10))
    n_im = _make_label_box_rgba(
        "வடக்கு / N", font_size=16, bold=True, text_rgb=(17, 24, 39),
        bg_rgba=(241, 234, 215, 220), edge_rgba=None, pad_x=4, pad_y=2,
    )
    ax.add_artist(AnnotationBbox(OffsetImage(np.asarray(n_im), zoom=zoom), (9.45, 7.35), frameon=False))

    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 9.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(1.8)
        spine.set_color("#374151")

    ax.legend(loc="lower left", frameon=True, facecolor="#FAF7EE", edgecolor="#9CA3AF", fontsize=9.5)
    fig.subplots_adjust(top=0.87, bottom=0.05, left=0.04, right=0.96)

    buf = io.BytesIO()
    fig.savefig(buf, format="PNG", dpi=dpi)
    plt.close(fig)
    buf.seek(0)

    im = Image.open(buf).convert("RGB")
    d_im = ImageDraw.Draw(im)

    # Bilingual FMB Sketch Title rendered via HarfBuzz at top margin
    t1 = cfg["title_bi"]
    t2 = (
        f"மாவட்டம் (District): {cfg['district_ta']} ({cfg['district']})  |  "
        f"வட்டம் (Taluk): {cfg['taluk_ta']} ({cfg['taluk']})  |  "
        f"கிராமம் (Village): {cfg['village_ta']} ({cfg['village']})  |  அளவு: 1:1000"
    )
    f_t1 = fit_font_for_width(d_im, t1, FONTS["sans_b"], 24, im.width - 120, min_size=16, bold=True)
    f_t2 = fit_font_for_width(d_im, t2, FONTS["sans"], 18, im.width - 120, min_size=13)
    draw_centered_text_auto(im, im.width // 2, 34, t1, f_t1, (17, 24, 39), bold=True)
    draw_centered_text_auto(im, im.width // 2, 74, t2, f_t2, (31, 41, 55))

    # Hand-lettered surveyor link annotation in bottom-right margin (clear of SOUTH box and circular seal)
    if cfg.get("surveyor_hand_note"):
        im, _ = draw_realistic_handwriting(
            im, 1140, im.height - 322, cfg["surveyor_hand_note"],
            font_size=16, ink_rgb=(20, 44, 138), max_width=560, line_spacing=8, seed_offset=410, line_slant_deg=-0.8
        )

    im = draw_circular_stamp(
        im, im.width - 175, im.height - 148, 84,
        top_text="நில அளவைத் துறை",
        center_text="TALUK SURVEY / FMB",
        bottom_text=f"{cfg['taluk_ta']} / {cfg['taluk'].upper()}",
        ink_rgba=(28, 54, 138, 190),
    )
    im = draw_rect_stamp(
        im, 95, 195, 310, 74,
        ["சான்றளிக்கப்பட்ட புலப்படம் / FMB COPY", f"வட்டம் / TALUK: {cfg['taluk'].upper()}"],
        ink_rgba=(132, 28, 36, 175),
        font_size=13,
    )
    if cfg.get("ink_blotch"):
        bx, by, br = cfg["ink_blotch"]
        im = draw_ink_blotch(im, bx, by, br)

    im = apply_scan_effects(
        im,
        angle_deg=0.60,
        paper_rgb=(241, 234, 215),
        noise_std=3.4,
        fold_horizontal=cfg.get("fold_horizontal", (0.50,)),
        fold_vertical=cfg.get("fold_vertical", (0.50,)),
        punch_holes=False,
        mode=cfg.get("degradation_mode", "aged_fold"),
    )
    im.save(out_png, format="PNG")


def build_koorchit_notebook_png(out_png: Path, cfg: Dict) -> None:
    """Render an informal handwritten Koorchit (family arrangement) on ruled notebook paper (phone-photo look)."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    paper_rgb = (240, 234, 216)
    img = create_ruled_notebook_paper(PAGE_W, PAGE_H, base_rgb=paper_rgb, line_step=48)
    img = draw_coffee_ring_stain(img, 1180, 240, radius=92)
    blue_pen = (18, 42, 138)
    black_pen = (28, 30, 36)

    img, y = draw_realistic_handwriting(
        img, 165, 112, cfg["title"],
        font_size=26, ink_rgb=(142, 24, 34), max_width=1080, seed_offset=501,
        double_underline_phrases=[cfg["underline_title"]], line_slant_deg=-0.4
    )
    img, y = draw_realistic_handwriting(
        img, 165, y + 18, cfg["date_line"],
        font_size=22, ink_rgb=blue_pen, max_width=1080, seed_offset=505, line_slant_deg=0.3
    )
    y += 26
    for idx, para in enumerate(cfg["paragraphs"]):
        img, y = draw_realistic_handwriting(
            img, 165, y, para,
            font_size=22, ink_rgb=blue_pen, max_width=1060, line_spacing=18,
            seed_offset=520 + idx * 19,
            double_underline_phrases=cfg.get("underlines", []),
            line_slant_deg=-0.25 if idx % 2 == 0 else 0.3,
        )
        y += 22

    # Informal handwritten share table / list
    y += 14
    for idx, row_line in enumerate(cfg["share_lines"]):
        img, y = draw_realistic_handwriting(
            img, 200, y, row_line,
            font_size=22, ink_rgb=black_pen, max_width=1010, line_spacing=14,
            seed_offset=600 + idx * 11,
            double_underline_phrases=cfg.get("share_underlines", []),
        )
        y += 12

    # Signatures & thumbprints of ONLY participating heirs + elder witness (no stamp, no SRO registration)
    y = max(y + 42, 1340)
    img, _ = draw_realistic_handwriting(
        img, 165, y, cfg["sign_heading"],
        font_size=21, ink_rgb=(142, 24, 34), max_width=1050, seed_offset=660
    )
    sy = y + 52
    for idx, sig in enumerate(cfg["signatories"]):
        img, _ = draw_realistic_handwriting(
            img, 190, sy, sig,
            font_size=22, ink_rgb=blue_pen, max_width=650, seed_offset=680 + idx * 13
        )
        img = draw_thumbprint_smudge(img, 1020, sy + 20, seed=70 + idx)
        sy += 110

    img, _ = draw_realistic_handwriting(
        img, 165, sy + 20, cfg["witness_line"],
        font_size=20, ink_rgb=black_pen, max_width=1050, seed_offset=740
    )

    img = apply_scan_degradation(
        img,
        mode="phone_photo_shadow",
        angle_deg=-1.1,
        paper_rgb=paper_rgb,
        fold_horizontal=(0.35, 0.70),
        fold_vertical=(0.50,),
    )
    img.save(out_png, format="PNG")


def build_lawyer_note_pdf(out_pdf: Path, cfg: Dict) -> None:
    """Render an advocate's 1-page preliminary title scrutiny slip & death record note."""
    paper_rgb = (245, 243, 238)
    img = create_aged_paper(PAGE_W, PAGE_H, base_rgb=paper_rgb, mottle_strength=3.5, fiber_strength=2.2)
    d = ImageDraw.Draw(img)
    ink = (22, 26, 34)

    # Letterhead border
    d.rectangle((72, 72, PAGE_W - 72, PAGE_H - 82), outline=(45, 58, 88), width=3)
    d.rectangle((72, 72, PAGE_W - 72, 255), fill=(228, 233, 242), outline=(45, 58, 88), width=3)

    draw_centered_text_auto(img, PAGE_W // 2, 92, cfg["advocate_name"], FONTS["sans_b"](25), (20, 38, 82), bold=True)
    draw_centered_text_auto(img, PAGE_W // 2, 132, cfg["advocate_title"], FONTS["sans_b"](19), ink, bold=True)
    draw_centered_text_auto(img, PAGE_W // 2, 168, cfg["advocate_addr"], FONTS["sans"](16), (55, 62, 75))
    draw_centered_text_auto(img, PAGE_W // 2, 206, f"Ref: {cfg['ref_no']}   |   Date: {cfg['date']}", FONTS["mono_b"](17), (35, 42, 60))

    y = 290
    draw_centered_text_auto(img, PAGE_W // 2, y, cfg["doc_heading"], FONTS["sans_b"](22), (138, 28, 36), bold=True)
    y += 52

    meta_rows = [[k, v] for k, v in cfg["meta_pairs"]]
    y = draw_table(img, 105, y, [380, 810], None, meta_rows, FONTS["sans_b"](17), FONTS["sans"](17), hdr_fill=(226, 228, 234)) + 34

    draw_text_auto(img, (105, y), cfg["produced_heading"], FONTS["sans_b"](19), (20, 38, 82), bold=True)
    y += 38
    for line in cfg["produced_items"]:
        y = draw_wrapped_text(img, 125, y, f"• {line}", FONTS["sans"](17), 1140, ink, 8) + 6

    y += 22
    draw_text_auto(img, (105, y), cfg["missing_heading"], FONTS["sans_b"](19), (148, 28, 34), bold=True)
    y += 38
    for idx, line in enumerate(cfg["missing_items"], 1):
        y = draw_wrapped_text(img, 125, y, f"{idx}. {line}", FONTS["sans"](17), 1140, ink, 8) + 8

    y += 24
    d = ImageDraw.Draw(img)
    d.rectangle((105, y, PAGE_W - 105, y + 148), fill=(249, 244, 228), outline=(140, 110, 45), width=2)
    draw_text_auto(img, (125, y + 14), "PRELIMINARY OPINION STATUS / முதற்கட்டக் குறிப்பு:", FONTS["sans_b"](18), (120, 72, 12), bold=True)
    draw_wrapped_text(img, 125, y + 48, cfg["status_note"], FONTS["sans"](17), 1150, (35, 32, 24), 7)

    img, _ = draw_realistic_handwriting(
        img, 910, PAGE_H - 255, f"Sd/- {cfg['sign_name']}",
        font_size=24, ink_rgb=(20, 42, 132), max_width=400, seed_offset=790, line_slant_deg=-1.5
    )
    draw_text_auto(img, (910, PAGE_H - 205), "Advocate / Title Scrutiny Counsel", FONTS["sans"](16), ink)
    img = draw_rect_stamp(
        img, 115, PAGE_H - 250, 395, 86,
        ["PRELIMINARY SCRUTINY ONLY", "NOT A FINAL TITLE OPINION", f"DATE: {cfg['date']}"],
        ink_rgba=(145, 28, 36, 185), font_size=14
    )

    img = apply_scan_degradation(img, mode="clean_scan", angle_deg=-0.30, paper_rgb=paper_rgb)
    images_to_pdf([img], out_pdf)


def build_stacked_koorchit_and_sale_memo_png(out_png: Path, cfg: Dict) -> None:
    """Render a tall phone-photo scan of 2 stacked unregistered family slips (2010 Koorchit + 2017 Sale Memo)."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    W, H = 1400, 2240
    desk_bg = (146, 132, 114)
    canvas_img = Image.new("RGB", (W, H), desk_bg)

    # Top slip: 2010 Unregistered Koorchit on ruled notebook paper
    top_h = 1040
    top_slip = create_ruled_notebook_paper(W - 80, top_h, base_rgb=(241, 234, 214), line_step=44)
    blue_pen = (18, 42, 138)
    black_pen = (28, 30, 36)
    red_pen = (158, 24, 34)

    top_slip, ty = draw_realistic_handwriting(
        top_slip, 155, 62, cfg["top_title"],
        font_size=24, ink_rgb=red_pen, max_width=1020, seed_offset=810,
        double_underline_phrases=[cfg["top_underline"]]
    )
    for idx, line in enumerate(cfg["top_lines"]):
        top_slip, ty = draw_realistic_handwriting(
            top_slip, 155, ty + 14, line,
            font_size=21, ink_rgb=blue_pen, max_width=1020, line_spacing=14,
            seed_offset=825 + idx * 13,
            double_underline_phrases=cfg.get("top_underlines", []),
        )
    ty += 22
    for idx, sig in enumerate(cfg["top_sigs"]):
        top_slip, _ = draw_realistic_handwriting(
            top_slip, 175 + idx * 450, ty, sig,
            font_size=21, ink_rgb=black_pen, max_width=400, seed_offset=870 + idx
        )
    top_slip = draw_coffee_ring_stain(top_slip, 1130, 860, radius=74)

    # Bottom slip: 2017 Unregistered Hand-to-Hand Sale Agreement / Cash Receipt
    bot_h = 1060
    bot_slip = create_aged_paper(W - 80, bot_h, base_rgb=(238, 231, 212), mottle_strength=9.0, fiber_strength=4.0)
    bd = ImageDraw.Draw(bot_slip)
    bd.rectangle((42, 40, W - 122, bot_h - 40), outline=(72, 62, 48), width=2)
    draw_centered_text_auto(bot_slip, (W - 80) // 2, 62, cfg["bot_title"], FONTS["sans_b"](22), red_pen, bold=True)
    draw_centered_text_auto(bot_slip, (W - 80) // 2, 102, cfg["bot_sub"], FONTS["sans_b"](17), black_pen, bold=True)
    bd.line((65, 138, W - 145, 138), fill=(72, 62, 48), width=2)

    by = 160
    for idx, para in enumerate(cfg["bot_lines"]):
        bot_slip, by = draw_realistic_handwriting(
            bot_slip, 78, by, para,
            font_size=21, ink_rgb=blue_pen, max_width=1140, line_spacing=14,
            seed_offset=900 + idx * 17,
            double_underline_phrases=cfg.get("bot_underlines", []),
        )
        by += 14

    by = max(by + 16, 760)
    for idx, sig in enumerate(cfg["bot_sigs"]):
        bot_slip, _ = draw_realistic_handwriting(
            bot_slip, 85 + idx * 520, by, sig,
            font_size=21, ink_rgb=black_pen, max_width=460, seed_offset=960 + idx
        )
        bot_slip = draw_thumbprint_smudge(bot_slip, 290 + idx * 520, by + 90, seed=90 + idx)

    canvas_img.paste(top_slip, (40, 48))
    canvas_img.paste(bot_slip, (40, 1130))

    out_img = apply_scan_degradation(
        canvas_img,
        mode="phone_photo_shadow",
        angle_deg=0.95,
        paper_rgb=desk_bg,
        fold_horizontal=(0.24, 0.76),
    )
    out_img.save(out_png, format="PNG")


def build_death_and_moneylender_pdf(out_pdf: Path, cfg: Dict) -> None:
    """Render 2-page PDF: Page 1 Bilingual Death Certificate; Page 2 Private Moneylender Demand Notice."""
    # --- Page 1: Bilingual Death Certificate ---
    p1_bg = (240, 237, 228)
    p1 = create_aged_paper(PAGE_W, PAGE_H, base_rgb=p1_bg, mottle_strength=5.5, fiber_strength=3.0)
    d1 = ImageDraw.Draw(p1)
    ink = (20, 24, 30)

    d1.rectangle((68, 68, PAGE_W - 68, PAGE_H - 78), outline=(45, 58, 78), width=4)
    d1.rectangle((80, 80, PAGE_W - 80, PAGE_H - 90), outline=(45, 58, 78), width=1)
    d1.rectangle((80, 80, PAGE_W - 80, 250), fill=(224, 231, 238), outline=(45, 58, 78), width=2)

    draw_centered_text_auto(p1, PAGE_W // 2, 100, "தமிழ்நாடு அரசு / GOVERNMENT OF TAMIL NADU", FONTS["sans_b"](24), (20, 42, 86), bold=True)
    draw_centered_text_auto(p1, PAGE_W // 2, 140, "இறப்புச் சான்றிதழ் / DEATH CERTIFICATE", FONTS["sans_b"](26), ink, bold=True)
    draw_centered_text_auto(p1, PAGE_W // 2, 188, f"Form No. 6  |  Reg. No.: {cfg['death_reg_no']}  |  Issued: {cfg['death_issue_date']}", FONTS["mono"](17), (55, 62, 74))

    dc_rows = [[k, v] for k, v in cfg["death_rows"]]
    y = draw_table(p1, 105, 290, [440, 750], ["விவரம் / Field", "பதிவு விவரம் / Registered Entry"], dc_rows, FONTS["sans_b"](18), FONTS["sans"](18), hdr_fill=(224, 228, 234)) + 55

    draw_wrapped_text(p1, 105, y, cfg["death_cert_footer"], FONTS["sans"](18), 1180, ink, 9)
    p1 = draw_circular_stamp(
        p1, 310, PAGE_H - 255, 92,
        top_text="பிறப்பு இறப்பு பதிவாளர்",
        center_text="REGISTRAR SEAL",
        bottom_text=cfg["death_office_short"],
        ink_rgba=(28, 52, 138, 185),
    )
    p1, _ = draw_realistic_handwriting(p1, 880, PAGE_H - 270, "Sd/- Registrar (Birth & Death)", font_size=22, ink_rgb=(20, 42, 130), max_width=410, seed_offset=1010)
    draw_text_auto(p1, (880, PAGE_H - 220), cfg["death_office_full"], FONTS["sans"](16), ink)
    p1 = apply_scan_degradation(p1, mode="aged_fold", angle_deg=-0.65, paper_rgb=p1_bg, fold_horizontal=(0.50,), punch_holes=True)

    # --- Page 2: 2026 Private Moneylender Demand Notice ---
    p2_bg = (242, 236, 222)
    p2 = create_aged_paper(PAGE_W, PAGE_H, base_rgb=p2_bg, mottle_strength=6.5, fiber_strength=3.5)
    d2 = ImageDraw.Draw(p2)
    d2.rectangle((70, 70, PAGE_W - 70, PAGE_H - 80), outline=(128, 32, 32), width=3)
    d2.rectangle((70, 70, PAGE_W - 70, 240), fill=(246, 232, 228), outline=(128, 32, 32), width=3)

    draw_centered_text_auto(p2, PAGE_W // 2, 94, cfg["lender_name"], FONTS["sans_b"](27), (138, 22, 28), bold=True)
    draw_centered_text_auto(p2, PAGE_W // 2, 138, cfg["lender_sub"], FONTS["sans_b"](18), ink, bold=True)
    draw_centered_text_auto(p2, PAGE_W // 2, 182, f"Ref: {cfg['notice_ref']}   |   Date: {cfg['notice_date']}", FONTS["mono_b"](17), (45, 45, 52))

    y = 278
    draw_centered_text_auto(p2, PAGE_W // 2, y, cfg["notice_heading"], FONTS["sans_b"](22), (145, 22, 28), bold=True)
    y += 54
    y = draw_wrapped_text(p2, 105, y, f"TO:\n{cfg['borrower_block']}", FONTS["sans_b"](18), 1180, ink, 7) + 22

    for para in cfg["notice_paragraphs"]:
        y = draw_wrapped_text(p2, 105, y, para, FONTS["sans"](18), 1180, ink, 9) + 18

    loan_rows = [[k, v] for k, v in cfg["loan_summary_rows"]]
    y = draw_table(p2, 105, y + 8, [430, 760], None, loan_rows, FONTS["sans_b"](17), FONTS["sans"](17), hdr_fill=(242, 226, 222)) + 36

    p2, _ = draw_realistic_handwriting(p2, 870, PAGE_H - 255, f"For {cfg['lender_short']}", font_size=23, ink_rgb=(135, 22, 28), max_width=410, seed_offset=1050)
    draw_text_auto(p2, (870, PAGE_H - 205), "Proprietor / Authorized Signatory", FONTS["sans"](16), ink)
    p2 = draw_rect_stamp(
        p2, 105, PAGE_H - 255, 430, 90,
        ["FINAL DEMAND NOTICE", f"DEED CUSTODY PLEDGE: {cfg['deed_custody_ref']}", "15 DAYS TO SETTLE"],
        ink_rgba=(158, 22, 28, 195), font_size=14
    )
    p2 = apply_scan_degradation(p2, mode="aged_fold", angle_deg=0.70, paper_rgb=p2_bg, fold_horizontal=(0.33, 0.67), punch_holes=True)

    images_to_pdf([p1, p2], out_pdf)


def build_lawyer_notice_and_suit_pdf(out_pdf: Path, cfg: Dict) -> None:
    """Render 2-page PDF: Page 1 Advocate Draft Family Notice (clean_scan); Page 2 Rival Claim & Civil Suit Summary (aged_fold)."""
    # --- Page 1: Advocate Draft Sale / Partition Notice ---
    p1_bg = (246, 245, 242)
    p1 = create_aged_paper(PAGE_W, PAGE_H, base_rgb=p1_bg, mottle_strength=2.5, fiber_strength=1.8)
    d1 = ImageDraw.Draw(p1)
    ink = (22, 24, 30)

    d1.rectangle((70, 70, PAGE_W - 70, PAGE_H - 80), outline=(40, 52, 78), width=3)
    d1.rectangle((70, 70, PAGE_W - 70, 240), fill=(228, 234, 242), outline=(40, 52, 78), width=3)
    draw_centered_text_auto(p1, PAGE_W // 2, 92, cfg["advocate_name"], FONTS["sans_b"](24), (20, 38, 84), bold=True)
    draw_centered_text_auto(p1, PAGE_W // 2, 132, cfg["advocate_sub"], FONTS["sans"](17), ink)
    draw_centered_text_auto(p1, PAGE_W // 2, 178, f"Date: {cfg['draft_date']}   |   Ref: {cfg['draft_ref']}", FONTS["mono_b"](17), (45, 52, 65))

    y = 278
    draw_centered_text_auto(p1, PAGE_W // 2, y, cfg["draft_heading"], FONTS["sans_b"](21), (138, 28, 34), bold=True)
    y += 52
    for para in cfg["draft_paragraphs"]:
        y = draw_wrapped_text(p1, 105, y, para, FONTS["sans"](18), 1180, ink, 9) + 18

    seller_rows = [[k, v] for k, v in cfg["proposed_sellers_rows"]]
    y = draw_table(p1, 105, y + 6, [340, 850], ["Party Role", "Declared Sellers / Instructions Only"], seller_rows, FONTS["sans_b"](17), FONTS["sans"](17), hdr_fill=(228, 232, 238)) + 34

    p1 = draw_rect_stamp(p1, 110, PAGE_H - 245, 420, 84, ["DRAFT LEGAL NOTICE", "INSTRUCTED BY V. MURUGAN", "SUBJECT TO CLIENT RECORDS"], ink_rgba=(32, 52, 138, 180), font_size=14)
    p1, _ = draw_realistic_handwriting(p1, 900, PAGE_H - 240, f"Sd/- {cfg['advocate_short']}", font_size=23, ink_rgb=(20, 42, 130), max_width=380, seed_offset=1120)
    p1 = apply_scan_degradation(p1, mode="clean_scan", angle_deg=-0.25, paper_rgb=p1_bg)

    # --- Page 2: Rival Claim Objection & Civil Suit Summons Summary ---
    p2_bg = (238, 231, 214)
    p2 = create_aged_paper(PAGE_W, PAGE_H, base_rgb=p2_bg, mottle_strength=7.5, fiber_strength=3.8)
    d2 = ImageDraw.Draw(p2)
    d2.rectangle((68, 68, PAGE_W - 68, PAGE_H - 78), outline=(55, 48, 42), width=3)
    d2.rectangle((68, 68, PAGE_W - 68, 245), fill=(236, 224, 214), outline=(55, 48, 42), width=3)

    draw_centered_text_auto(p2, PAGE_W // 2, 92, cfg["suit_court_title"], FONTS["sans_b"](23), (128, 24, 28), bold=True)
    draw_centered_text_auto(p2, PAGE_W // 2, 136, cfg["suit_title"], FONTS["sans_b"](21), ink, bold=True)
    draw_centered_text_auto(p2, PAGE_W // 2, 184, cfg["suit_ref_line"], FONTS["mono_b"](17), (45, 45, 52))

    y = 280
    suit_rows = [[k, v] for k, v in cfg["suit_meta_rows"]]
    y = draw_table(p2, 100, y, [370, 830], None, suit_rows, FONTS["sans_b"](17), FONTS["sans"](17), hdr_fill=(228, 220, 206)) + 30

    draw_text_auto(p2, (100, y), "SUMMARY OF RIVAL CLAIM & REVENUE / COURT PROCEEDINGS:", FONTS["sans_b"](19), (128, 24, 28), bold=True)
    y += 38
    for para in cfg["suit_paragraphs"]:
        y = draw_wrapped_text(p2, 100, y, para, FONTS["sans"](18), 1190, ink, 8) + 16

    p2 = draw_circular_stamp(
        p2, 270, PAGE_H - 235, 88,
        top_text="SUB-COURT OFFICE",
        center_text="O.S. 184/2025",
        bottom_text="POONAMALLEE",
        ink_rgba=(132, 28, 34, 185),
    )
    p2 = draw_rect_stamp(
        p2, 710, PAGE_H - 255, 575, 92,
        ["PENDING DISPUTE — AUTHORITY BOUNDARY", f"REVENUE ENQUIRY: {cfg['tahsildar_ref']}", "CIVIL COURT ADJUDICATION REQUIRED"],
        ink_rgba=(28, 48, 138, 190), font_size=14
    )
    p2 = apply_scan_degradation(p2, mode="aged_fold", angle_deg=0.80, paper_rgb=p2_bg, fold_horizontal=(0.34, 0.67), punch_holes=True)

    images_to_pdf([p1, p2], out_pdf)


# ---------------------------------------------------------------------------
# Bundle Definitions (Exact Data Contracts Preserved)
# ---------------------------------------------------------------------------
def generate_bundle_a() -> None:
    bdir = BUNDLES_DIR / "bundle_a_unpartitioned_estate"
    bdir.mkdir(parents=True, exist_ok=True)

    build_sale_deed_pdf(
        bdir / "01_sale_deed_1994.pdf",
        {
            "year": 1994,
            "stamp_value": "100",
            "stamp_words": "ONE HUNDRED RUPEES",
            "stamp_words_ta": "நூறு ரூபாய்",
            "stamp_serial": "AA 482910",
            "treasury": "Tambaram Sub-Treasury",
            "stamp_date": "11-07-1994",
            "stamp_vendor": "S. Natarajan",
            "vendor_lic": "42/TBM/1988",
            "vendor_sl": "1844/94",
            "doc_no": "1482/1994",
            "fee_receipt": "TBM/94/08921",
            "sro": "SRO Tambaram",
            "sro_ta": "சார்பதிவாளர் அலுவலகம், தாம்பரம்",
            "reg_date": "14-07-1994",
            "reg_date_words": "Fourteenth day of July, One Thousand Nine Hundred and Ninety-Four",
            "vendor_name": "M. Loganathan",
            "vendor_relation": "S/o Late V. Marimuthu, aged 52 years",
            "vendor_address": "No. 14, East Mada Street, Selaiyur, Chennai - 600073",
            "vendee_name": "K. Subramanian",
            "vendee_relation": "S/o Krishnamoorthy Iyer, aged 44 years",
            "vendee_address": "No. 28, Bharathi Nagar, Madambakkam, Tambaram - 600126",
            "district": "Chengalpattu",
            "district_ta": "செங்கல்பட்டு",
            "reg_district": "Chennai South",
            "reg_district_ta": "தென் சென்னை",
            "taluk": "Tambaram",
            "taluk_ta": "தாம்பரம்",
            "village": "Madambakkam",
            "village_ta": "மாடம்பாக்கம்",
            "prior_title": "Registered Sale Deed Doc No. 618/1976 at SRO Tambaram",
            "consideration": "1,85,000",
            "consideration_words": "Rupees One Lakh Eighty-Five Thousand Only",
            "survey_short": "142/3B",
            "survey_label": "Survey No. 142/3B",
            "survey_label_bi": "சர்வே எண் / Survey No. 142/3B",
            "classification": "Ryotwari Punja (Dry Agricultural Land)",
            "classification_bi": "ரயத்வாரி புஞ்சை நிலம் / Ryotwari Punja (Dry Land)",
            "extent_acres": 1.40,
            "extent_hectares": 0.565,
            "prior_patta": "Patta No. 412 (Vendor's Patta)",
            "prior_patta_bi": "பட்டா எண் / Patta No. 412 (விற்பனையாளர் பட்டா)",
            "boundaries": {
                "north": "வடக்கு / North: சர்வே எண் 142/3A (Survey No. 142/3A — R. Venkataraman நிலம்)",
                "south": "தெற்கு / South: சர்வே எண் 142/4 (Survey No. 142/4 — ஊராட்சி வண்டிப் பாதை / Cart Track)",
                "east": "கிழக்கு / East: சர்வே எண் 143/1 (Survey No. 143/1 — S. Natarajan புஞ்சை நிலம்)",
                "west": "மேற்கு / West: சர்வே எண் 141/2 (Survey No. 141/2 — வாய்க்கால் & P. Murugan நிலம்)",
            },
            "witness_1": "R. Soundararajan, S/o Ramasamy, Selaiyur",
            "witness_2": "P. Arumugam, S/o Perumal, Madambakkam",
            "vol_no": "1492",
            "pages": "112 - 117",
            "skew1": -0.95,
            "skew2": 0.80,
        },
        save_p1_preview=None,
    )

    build_patta_chitta_pdf(bdir / "02_taluk_patta_chitta_2025.pdf", {
        "district": "Chengalpattu",
        "district_ta": "செங்கல்பட்டு",
        "taluk": "Tambaram",
        "taluk_ta": "தாம்பரம்",
        "village": "Madambakkam",
        "village_ta": "மாடம்பாக்கம்",
        "patta_no": "814",
        "survey_subdiv_display": "142/3B (ஊரக ரயத்வாரி அளவை / Rural Ryotwari)",
        "issue_date": "18-11-2025",
        "ref_no": "TN-PAT-2025-814-1423B",
        "mutation_status": "மாற்றம் இல்லை / UNMUTATED (Standing in Original Pattadar Name)",
        "pattadars": [
            ["1", "கே. சுப்பிரமணியன் / K. Subramaniyan", "கிருஷ்ணமூர்த்தி ஐயர் / Krishnamoorthy Iyer", "Original Pattadar (இறப்பு 12-03-2011; வாரிசு மாற்றம் இல்லை / No legal heir mutation)"],
        ],
        "land_rows": [
            ["142", "3B", "புஞ்சை / Punja (Dry)", "0.53.8 ஹெக்டேர்", "1.33 ஏக்கர்", "Rs. 140.00"],
        ],
        "notes": (
            "இப்பட்டா வருவாய்த்துறை கணக்கு அடிப்படையில் வழங்கப்பட்டது. பதிவு ஆவணங்கள் மற்றும் புல அளவை வரைபடத்துடன் "
            "விண்ணப்பதாரர் தனியாகச் சரிபார்க்கவும். / Extract issued solely from Taluk revenue records. "
            "Cross-verification with registered title deeds and FMB sketch must be done separately."
        ),
        "skew": 0.65,
    })

    build_vao_adangal_png(bdir / "03_vao_adangal_handwritten_note.png", {
        "district": "Chengalpattu",
        "district_ta": "செங்கல்பட்டு",
        "taluk": "Tambaram",
        "taluk_ta": "தாம்பரம்",
        "village": "Madambakkam",
        "village_ta": "மாடம்பாக்கம்",
        "fasli": "1434 (2024-2025)",
        "extract_date": "04-12-2025",
        "vao_name": "V. Muthukrishnan",
        "rows": [
            ["142/3B", "814", "கே. சுப்பிரமணியன்\nK. Subramaniyan (Deceased)", "1.33 ஏக்கர்\n(0.53.8 Ha)", "சிறுதானியம் / தரிசு\nSeasonal Millets"],
        ],
        "ledger_details": [
            ["கிஸ்து & நிலுவை\nKist Demand & Arrears", "ஆண்டு கிஸ்து Rs. 140/- | நிலுவை (Pending Arrears): Rs. 420/- (Fasli 1432-1434)"],
            ["அனுபவம் / சுவாதீனம்\nEnjoyment / Possession", "3 உள்ளூர் வாரிசுகள் (S. Raghavan, S. Prakash, S. Kavitha) கூட்டு அனுபவம்"],
            ["பதிவு பாகப்பிரிவினை\nRegistered Partition Ref.", "இல்லை / NONE PRODUCED IN VAO OFFICE"],
        ],
        "margin_note_lines": [
            "பட்டாதாரர் K. Subramaniyan இறந்துவிட்டார் (12/03/2011).",
            "வாரிசுகள் 4 பேர் (3 உள்ளூர் + மகள் D. Meenakshi, Singapore - ABSENT).",
            "பட்டா 814-ல் வாரிசு மாற்றம் செய்யப்படவில்லை! (No Legal Heir mutation done!)",
        ],
        "bottom_note_lines": [
            "2012-ல் மூத்த மகன் S. Raghavan மூலம் வாய்மொழி பாகப்பிரிவினை (oral family split) — 3 வாரிசுகள் மட்டும்.",
            "4-வது வாரிசு D. Meenakshi சம்மதம் / பதிவு பாகப்பிரிவினை பத்திரம் இல்லை.",
            "நிலுவை கிஸ்து Rs. 420/- (பசலி 1432-1434). 2008 கூட்டுறவு சங்க கடன் நோட்டீஸ் சரிபார்க்கவும்.",
        ],
    })

    build_ec_pdf(bdir / "04_subregistrar_ec_1990_2026.pdf", {
        "sro": "SRO Tambaram",
        "sro_ta": "தாம்பரம்",
        "cert_no": "EC/TBM/2026/004192",
        "issue_date": "10-04-2026",
        "period": "01-01-1990 to 31-03-2026",
        "district": "Chengalpattu",
        "district_ta": "செங்கல்பட்டு",
        "taluk": "Tambaram",
        "taluk_ta": "தாம்பரம்",
        "village": "Madambakkam",
        "village_ta": "மாடம்பாக்கம்",
        "survey_no": "142/3B",
        "extent": "1.40 ஏக்கர் / Acres (per Doc 1482/1994)",
        "applicant": "S. Raghavan (Loan Applicant)",
        "entries": [
            {
                "doc_no": "Doc 1482/1994",
                "reg_date": "14-07-1994",
                "nature": "கிரயம் / Sale",
                "executant": "1. M. Loganathan",
                "claimant": "1. K. Subramanian",
                "vol_page": "Bk1 V1492/112",
                "value": "Rs. 1,85,000",
                "survey_extent": "சர்வே 142/3B | 1.40 Acres",
                "remarks": "மூலப் பத்திரம் / Mother Title",
            },
            {
                "doc_no": "Doc 3915/2008",
                "reg_date": "22-08-2008",
                "nature": "சாதா அடமானம்\nSimple Mortgage",
                "executant": "1. K. Subramanian",
                "claimant": "1. Tambaram Primary Agrl. Co-op Credit Society (PACCS)",
                "vol_page": "Bk1 V3104/48",
                "value": "Rs. 3,50,000",
                "survey_extent": "சர்வே 142/3B | 1.40 Acres",
                "remarks": "ACTIVE - கடன் தீர்வு ரசீது பதிவு இல்லை (NO DISCHARGE)",
            },
        ],
        "summary_note": (
            "சர்வே எண் 142/3B (01-01-1990 முதல் 31-03-2026 வரை) தேடலில் 2 பதிவுகள் உள்ளன. "
            "ஆவண எண் 3915/2008 (கூட்டுறவு சங்க அடமானம்) ரத்து செய்யப்படாமல் நிலுவையில் உள்ளது (UNCANCELLED). "
            "1994–2026 இடையே பதிவு செய்யப்பட்ட பாகப்பிரிவினை / விடுதலைப் பத்திரம் இல்லை."
        ),
        "skew": -0.60,
    })

    build_fmb_sketch_png(bdir / "05_fmb_boundary_sketch.png", {
        "title_bi": "புலப்படச் சுவடி (FMB SKETCH) — சர்வே எண். 142/3B (மாடம்பாக்கம் கிராமம்)",
        "district": "Chengalpattu",
        "district_ta": "செங்கல்பட்டு",
        "taluk": "Tambaram",
        "taluk_ta": "தாம்பரம்",
        "village": "Madambakkam",
        "village_ta": "மாடம்பாக்கம்",
        "poly_pts": [(2.2, 2.3), (8.0, 2.5), (8.3, 7.1), (2.5, 7.0)],
        "g_line": ((2.2, 2.3), (8.3, 7.1)),
        "offsets": [(2.5, 7.0, 5.2, 4.7), (8.0, 2.5, 5.3, 4.7)],
        "subdiv_lines": [(2.35, 4.7, 8.15, 4.8)],
        "edge_labels": [
            (5.4, 7.35, "வடக்கு (N): 84.2 m (421 Links)", 1),
            (5.1, 2.05, "தெற்கு (S): 85.0 m (425 Links)", 2),
            (8.62, 4.8, "கிழக்கு (E): 64.5 m", 88),
            (1.88, 4.65, "மேற்கு (W): 63.8 m", 87),
        ],
        "center_pos": (5.25, 5.3),
        "center_label": "சர்வே எண் / S.No. 142/3B\nபரப்பளவு: 0.53.8 ஹெக்டேர் (1.33 ஏக்கர் / Acres)\n(அங்கீகாரமற்ற வாய்மொழி பிரிவினைக் கோடு)",
        "neighbors": [
            (5.4, 8.45, "வடக்கு / NORTH: ச.எண் 142/3A (R. Venkataraman)", False),
            (5.1, 1.05, "தெற்கு / SOUTH: ச.எண் 142/4 (வண்டிப் பாதை / Cart Track)", False),
            (9.35, 4.8, "கிழக்கு / EAST\n143/1", False),
            (0.95, 4.6, "மேற்கு / WEST\n141/2", False),
        ],
        "surveyor_hand_note": "அளவை சரிபார்ப்பு: 421x322 links = 0.53.8 Ha (1.33 Ac). Sub-div unapproved.",
    })

    # 6. Family Koorchit (2012) - phone-photo look, 3 resident heirs only, zero spoilers
    build_koorchit_notebook_png(bdir / "06_unregistered_koorchit_2012.png", {
        "title": "குடும்ப கூறுசீட்டு / FAMILY ARRANGEMENT NOTE (KOORCHIT)",
        "underline_title": "FAMILY ARRANGEMENT NOTE",
        "date_line": "தேதி / Date: 19-08-2012  |  கிராமம் / Village: மாடம்பாக்கம் (Madambakkam)",
        "paragraphs": [
            "நாங்கள் மூன்று பேரும் (S. Raghavan, S. Prakash, S. Kavitha) நமது தந்தை காலஞ்சென்ற கே. சுப்பிரமணியன் "
            "பெயரில் உள்ள சர்வே எண் 142/3B (1.40 ஏக்கர் / Acres) நிலத்தை கீழ்க்கண்டவாறு வாய்மொழியாகப் பிரித்துக் கொள்கிறோம்:",
            "எங்கள் குடும்ப நிலத்தை மேலே கண்டவாறு மூன்று பாகங்களாகப் பிரித்து அவரவர் அனுபவத்தில் வைத்துக் கொள்வது என "
            "சம்மதித்து எழுதிக் கொண்ட குடும்ப ஏற்பாடு. / Family arrangement signed among the undersigned family members "
            "regarding possession and cultivation of the three shares.",
        ],
        "underlines": ["1.40 ஏக்கர்", "வாய்மொழியாகப்"],
        "share_lines": [
            "1. S. Raghavan (மூத்த மகன் / Eldest Son) — 50 சென்ட் (0.50 Acres) [North portion]",
            "2. S. Prakash (இளைய மகன் / Younger Son) — 50 சென்ட் (0.50 Acres) [Middle portion]",
            "3. S. Kavitha (மகள் / Daughter) — 40 சென்ட் (0.40 Acres) [South portion]",
        ],
        "share_underlines": ["50 சென்ட்", "40 சென்ட்"],
        "sign_heading": "பங்குதாரர்கள் கையொப்பம் & பெருவிரல் ரேகை / Signed by Family Members:",
        "signatories": [
            "1. Sd/- S. Raghavan (S/o K. Subramaniyan)",
            "2. Sd/- S. Prakash (S/o K. Subramaniyan)",
            "3. Sd/- S. Kavitha (D/o K. Subramaniyan)",
        ],
        "witness_line": "சாட்சி / Witness: Sd/- K. Subbaiah (Village Elder, Madambakkam)",
    })

    # 7. Lawyer Preliminary Scrutiny Note (2025) - partial lawyer silo piece, zero spoilers
    build_lawyer_note_pdf(bdir / "07_lawyer_preliminary_note_2025.pdf", {
        "advocate_name": "S. BALASUBRAMANIAN, B.A., B.L.",
        "advocate_title": "Advocate & Title Scrutiny Counsel — Tambaram Bar Association",
        "advocate_addr": "No. 19, Court Road, West Tambaram, Chennai - 600045",
        "ref_no": "SLIP/TBM/2025/118",
        "date": "15-12-2025",
        "doc_heading": "PRELIMINARY DOCUMENT SCRUTINY SLIP & DEATH RECORD NOTE",
        "meta_pairs": [
            ["Client / Prospective Applicant", "S. Raghavan, S/o Late K. Subramaniyan"],
            ["Subject Property Cited", "Survey No. 142/3B, Madambakkam Village, Tambaram Taluk"],
            ["Recorded Death Verification", "K. Subramaniyan — Died on 12-03-2011 (Tambaram Municipal Death Reg. No. D-2011-33-0412)"],
        ],
        "produced_heading": "DOCUMENTS PRODUCED AT OFFICE TODAY:",
        "produced_items": [
            "Photocopy only of Registered Sale Deed Doc No. 1482/1994 (SRO Tambaram) — original not yet submitted.",
            "Municipal Death Certificate Extract confirming demise of K. Subramaniyan on 12-03-2011.",
        ],
        "missing_heading": "DOCUMENTS REQUIRED BEFORE ISSUING FORMAL LEGAL TITLE OPINION:",
        "missing_items": [
            "Tahsildar-issued Legal Heirship Certificate (வாரிசு சான்றிதழ் / Varisu Certificate) listing all surviving Class-I heirs.",
            "Latest Computerized Patta / Chitta Extract and Village A-Register / VAO Adangal Extract.",
            "Certified Encumbrance Certificate (EC) from SRO Tambaram covering 1990 to 2026.",
            "Taluk Surveyor Field Measurement Book (FMB) sketch and original parent title deed for custody check.",
        ],
        "status_note": (
            "Client produced only a 1994 deed photocopy and death date extract. Formal title opinion, partition verification, "
            "and collateral clearance cannot be issued until original deeds, Varisu certificate, EC, Patta, VAO Adangal, and FMB are furnished."
        ),
        "sign_name": "S. Balasubramanian, Adv.",
    })

    gt_a = {
        "bundle_id": "bundle_a_unpartitioned_estate",
        "case_name": "Hero Demo Case — Unpartitioned Ancestral Estate with Deceased Pattadar & Area Drift",
        "case_type": "UNPARTITIONED_ESTATE",
        "language_detected": ["ta", "en"],
        "jurisdiction": {
            "state": "Tamil Nadu",
            "district": "Chengalpattu",
            "taluk": "Tambaram",
            "village": "Madambakkam",
            "sro": "SRO Tambaram",
        },
        "loan_application_context": {
            "applicant_name": "S. Raghavan",
            "requested_loan_inr": 2500000,
            "loan_purpose": "Agri-Enterprise Term Loan Against Land Collateral",
            "temenos_product_code": "TEM-AGRI-SEC-01",
        },
        "canonical_property": {
            "old_survey_number": None,
            "survey_number": "142/3B",
            "patta_number": "814",
            "extent_acres": 1.33,
            "deed_extent_acres": 1.40,
            "extent_hectares": 0.538,
            "boundaries": {
                "north": "Survey No. 142/3A",
                "south": "Survey No. 142/4",
                "east": "Survey No. 143/1",
                "west": "Survey No. 141/2",
            },
        },
        "legal_heirs": [
            {"name": "S. Raghavan", "relationship": "Son (Loan Applicant)", "status": "LIVING_RESIDENT", "consent_obtained": True},
            {"name": "S. Prakash", "relationship": "Son", "status": "LIVING_RESIDENT", "consent_obtained": True},
            {"name": "S. Kavitha", "relationship": "Daughter", "status": "LIVING_RESIDENT", "consent_obtained": True},
            {
                "name": "D. Meenakshi",
                "relationship": "Daughter",
                "status": "LIVING_ABSENT_OVERSEAS",
                "consent_obtained": False,
                "notes": "Residing in Singapore; omitted from 2012 unregistered Koorchit.",
            },
        ],
        "documents": [
            {
                "filename": "01_sale_deed_1994.pdf",
                "doc_type": "SALE_DEED",
                "holder_silo": "DOCUMENT_WRITER_SUBREGISTRAR",
                "issue_date": "1994-07-14",
                "key_claims": {"doc_no": "1482/1994", "vendee": "K. Subramanian", "survey_no": "142/3B", "extent_acres": 1.40},
            },
            {
                "filename": "02_taluk_patta_chitta_2025.pdf",
                "doc_type": "PATTA_CHITTA",
                "holder_silo": "TALUK_OFFICE",
                "issue_date": "2025-11-18",
                "key_claims": {"patta_no": "814", "pattadar": "K. Subramaniyan", "survey_no": "142/3B", "extent_acres": 1.33, "kist_inr": 140.0, "mutated": False},
            },
            {
                "filename": "03_vao_adangal_handwritten_note.png",
                "doc_type": "VAO_ADANGAL",
                "holder_silo": "VILLAGE_ACCOUNTANT",
                "issue_date": "2025-12-04",
                "key_claims": {"oral_split_year": 2012, "legal_heirs_total": 4, "absent_heirs": 1, "annual_kist_inr": 140, "unpaid_kist_inr": 420},
            },
            {
                "filename": "04_subregistrar_ec_1990_2026.pdf",
                "doc_type": "ENCUMBRANCE_CERTIFICATE",
                "holder_silo": "DOCUMENT_WRITER_SUBREGISTRAR",
                "issue_date": "2026-04-10",
                "key_claims": {"partition_deed_found": False, "active_mortgage_doc": "3915/2008", "mortgagee": "Tambaram PACCS"},
            },
            {
                "filename": "05_fmb_boundary_sketch.png",
                "doc_type": "FMB_SKETCH",
                "holder_silo": "TALUK_OFFICE",
                "issue_date": "2025-11-18",
                "key_claims": {"survey_no": "142/3B", "extent_hectares": 0.538, "extent_acres": 1.33},
            },
            {
                "filename": "06_unregistered_koorchit_2012.png",
                "doc_type": "UNREGISTERED_KOORCHIT",
                "holder_silo": "FAMILY_LAWYER",
                "issue_date": "2012-08-19",
                "key_claims": {"registered": False, "heirs_signed": 3, "shares_cents": [50, 50, 40], "absent_heir_omitted": "D. Meenakshi"},
            },
            {
                "filename": "07_lawyer_preliminary_note_2025.pdf",
                "doc_type": "LAWYER_SCRUTINY_NOTE",
                "holder_silo": "FAMILY_LAWYER",
                "issue_date": "2025-12-15",
                "key_claims": {"owner_death_date": "2011-03-12", "only_photocopy_produced": True, "varisu_cert_missing": True},
            },
        ],
        "discrepancies": [
            {
                "discrepancy_id": "DISC-A-01",
                "category": "UNMUTATED_DECEASED_PATTADAR",
                "severity": "CRITICAL",
                "resolution_track": "ADMINISTRATIVE_OR_CONSENSUAL",
                "summary": "Taluk Patta No. 814 (2025) still stands in deceased grandfather K. Subramaniyan's name (expired 12-03-2011) with no legal heir mutation.",
                "conflicting_sources": ["02_taluk_patta_chitta_2025.pdf", "03_vao_adangal_handwritten_note.png", "07_lawyer_preliminary_note_2025.pdf"],
                "remediation_action": "Obtain Legal Heirship Certificate and process joint/individual Patta mutation via Tahsildar.",
            },
            {
                "discrepancy_id": "DISC-A-02",
                "category": "AREA_EXTENT_DRIFT",
                "severity": "HIGH",
                "resolution_track": "REVENUE_AUTHORITY_DECISION",
                "summary": "0.07-acre area drift: 1994 Sale Deed and 2012 Koorchit recite 1.40 Acres, whereas 2025 Patta, VAO Adangal, and FMB sketch record 1.33 Acres (0.53.8 Ha).",
                "conflicting_sources": ["01_sale_deed_1994.pdf", "06_unregistered_koorchit_2012.png", "02_taluk_patta_chitta_2025.pdf", "05_fmb_boundary_sketch.png"],
                "remediation_action": "Commission Taluk Surveyor demarcation under TN Survey & Boundaries Act, 1923 and cap valuation at 1.33 Acres.",
            },
            {
                "discrepancy_id": "DISC-A-03",
                "category": "NAME_SPELLING_MISMATCH",
                "severity": "MEDIUM",
                "resolution_track": "ADMINISTRATIVE_OR_CONSENSUAL",
                "summary": "Pattadar name spelling mismatch: 'K. Subramanian' in 1994 Sale Deed & EC vs 'K. Subramaniyan' in 2025 Patta, VAO Adangal, Koorchit & Death Extract.",
                "conflicting_sources": ["01_sale_deed_1994.pdf", "04_subregistrar_ec_1990_2026.pdf", "02_taluk_patta_chitta_2025.pdf"],
                "remediation_action": "Submit identity/one-and-the-same affidavit and reconcile spelling during Patta mutation.",
            },
            {
                "discrepancy_id": "DISC-A-04",
                "category": "ABSENT_CO_HEIR_UNPARTITIONED",
                "severity": "CRITICAL",
                "resolution_track": "ADMINISTRATIVE_OR_CONSENSUAL",
                "summary": "1 absent co-heir (D. Meenakshi, Singapore) among 4 legal heirs; 2012 unregistered Koorchit and VAO note show an informal split among 3 resident heirs only, while EC 1990-2026 shows no registered Partition Deed.",
                "conflicting_sources": ["03_vao_adangal_handwritten_note.png", "06_unregistered_koorchit_2012.png", "04_subregistrar_ec_1990_2026.pdf"],
                "remediation_action": "Execute registered Partition/Release Deed with all 4 legal heirs (including consular POA from D. Meenakshi).",
            },
            {
                "discrepancy_id": "DISC-A-05",
                "category": "UNRELEASED_MORTGAGE_ENCUMBRANCE",
                "severity": "CRITICAL",
                "resolution_track": "ADMINISTRATIVE_OR_CONSENSUAL",
                "summary": "Uncancelled 2008 Simple Mortgage (Doc No. 3915/2008) in favor of Tambaram Primary Agricultural Co-op Credit Society (Rs. 3,50,000/-) with no registered Discharge Receipt in EC, plus Rs. 420/- unpaid kist arrears.",
                "conflicting_sources": ["04_subregistrar_ec_1990_2026.pdf", "03_vao_adangal_handwritten_note.png"],
                "remediation_action": "Clear PACCS loan balance, register Discharge Receipt at SRO Tambaram, and remit pending kist arrears.",
            },
        ],
        "supporting_encumbrance_risks": [
            {
                "doc_no": "3915/2008",
                "nature": "Simple Mortgage (Tambaram PACCS, Rs. 3,50,000)",
                "status": "UNCANCELLED_IN_EC",
                "note": "No Discharge Receipt registered in 04_subregistrar_ec_1990_2026.pdf; kist arrears Rs. 420 pending.",
            }
        ],
        "readiness_assessment": {
            "overall_status": "HOLD_REMEDIABLE_WITH_HEIR_CONSENT",
            "fair_sale_readiness": "BLOCKED",
            "inheritance_readiness": "INCOMPLETE",
            "bank_pledge_readiness": "HOLD",
            "dispute_delay_risk": "HIGH",
            "resolution_path": [
                "Obtain Legal Heirship (Varisu) Certificate and consular POA/release from D. Meenakshi (Singapore).",
                "Execute and register a formal Partition Deed among all 4 legal heirs at SRO Tambaram.",
                "Clear Tambaram PACCS mortgage Doc 3915/2008 and register Discharge Receipt + pay Rs. 420 kist arrears.",
                "Apply for Patta mutation, name-spelling reconciliation, and Taluk FMB extent verification (1.33 Acres).",
            ],
        },
        "expected_outcome": {
            "discrepancy_count": 5,
            "collateral_status": "COLLATERAL_HOLD",
            "bankability_score": 28,
            "temenos_collateral_bridge": {
                "collateralDecision": "HOLD",
                "riskGrade": "D-HOLD",
                "ltvCapPercent": 0,
                "blockingConditions": [
                    "Unmutated deceased pattadar (Patta 814)",
                    "Absent 4th co-heir / unregistered 2012 Koorchit / missing registered Partition Deed",
                    "0.07-acre extent drift & pattadar spelling mismatch",
                    "Uncancelled 2008 cooperative mortgage (Doc 3915/2008)",
                ],
            },
        },
    }
    with open(bdir / "ground_truth.json", "w", encoding="utf-8") as f:
        json.dump(gt_a, f, indent=2)


def generate_bundle_b() -> None:
    bdir = BUNDLES_DIR / "bundle_b_boundary_drift"
    bdir.mkdir(parents=True, exist_ok=True)

    build_sale_deed_pdf(bdir / "01_pre_resurvey_sale_deed_1989.pdf", {
        "year": 1989,
        "stamp_value": "100",
        "stamp_words": "ONE HUNDRED RUPEES",
        "stamp_words_ta": "நூறு ரூபாய்",
        "stamp_serial": "AB 119042",
        "treasury": "Sriperumbudur Sub-Treasury",
        "stamp_date": "05-05-1989",
        "stamp_vendor": "K. Arjunan",
        "vendor_lic": "19/SRP/1982",
        "vendor_sl": "712/89",
        "doc_no": "742/1989",
        "fee_receipt": "SRP/89/03104",
        "sro": "SRO Sriperumbudur",
        "sro_ta": "சார்பதிவாளர் அலுவலகம், ஸ்ரீபெரும்புதூர்",
        "reg_date": "09-05-1989",
        "reg_date_words": "Ninth day of May, One Thousand Nine Hundred and Eighty-Nine",
        "vendor_name": "P. Thirumalai",
        "vendor_relation": "S/o Periasamy, aged 48 years",
        "vendor_address": "12, Pillaiyar Koil Street, Nemili, Sriperumbudur - 602105",
        "vendee_name": "R. Balasubramanian",
        "vendee_relation": "S/o Ramalingam, aged 36 years",
        "vendee_address": "45, Gandhi Road, Sriperumbudur - 602105",
        "district": "Kancheepuram",
        "district_ta": "காஞ்சிபுரம்",
        "reg_district": "Chengalpattu",
        "reg_district_ta": "செங்கல்பட்டு",
        "taluk": "Sriperumbudur",
        "taluk_ta": "ஸ்ரீபெரும்புதூர்",
        "village": "Nemili",
        "village_ta": "நெமிலி",
        "prior_title": "Ancestral Settlement Deed Doc No. 214/1968",
        "consideration": "72,500",
        "consideration_words": "Rupees Seventy-Two Thousand Five Hundred Only",
        "survey_short": "Old S.No. 88/2",
        "survey_label": "Old Survey No. 88/2 (Pre-Resurvey)",
        "survey_label_bi": "பழைய சர்வே எண் / Old Survey No. 88/2 (மறு அளவைக்கு முந்தையது)",
        "classification": "Ryotwari Punja (Dry Land)",
        "classification_bi": "ரயத்வாரி புஞ்சை நிலம் / Ryotwari Punja (Dry Land)",
        "extent_acres": 0.85,
        "extent_hectares": 0.345,
        "prior_patta": "Old Patta No. 193",
        "prior_patta_bi": "பழைய பட்டா எண் / Old Patta No. 193",
        "boundaries": {
            "north": "வடக்கு / North: பழைய ச.எண் 88/1 (Old Survey No. 88/1 — Muthusamy நிலம்)",
            "south": "தெற்கு / South: பழைய ச.எண் 88/3 (Old Survey No. 88/3 — ஊராட்சி சாலை / Road)",
            "east": "கிழக்கு / East: பழைய ச.எண் 89/1 (Old Survey No. 89/1 — K. Selvam நிலம்)",
            "west": "மேற்கு / West: பழைய ச.எண் 87/4 (Old Survey No. 87/4 — R. Ganesan நிலம்)",
        },
        "witness_1": "N. Kuppusamy, Nemili Village",
        "witness_2": "S. Mani, Sriperumbudur",
        "vol_no": "894",
        "pages": "51 - 56",
        "skew1": 0.90,
        "skew2": -0.75,
    })

    build_patta_chitta_pdf(bdir / "02_current_patta_resurvey_2025.pdf", {
        "district": "Kancheepuram",
        "district_ta": "காஞ்சிபுரம்",
        "taluk": "Sriperumbudur",
        "taluk_ta": "ஸ்ரீபெரும்புதூர்",
        "village": "Nemili",
        "village_ta": "நெமிலி",
        "patta_no": "1192",
        "survey_subdiv_display": "119/4A (மறு அளவை / Post-Resurvey UDR; பழைய எண் இணைப்பு இல்லை)",
        "issue_date": "02-12-2025",
        "ref_no": "TN-PAT-2025-1192-1194A",
        "mutation_status": "பட்டா மாற்றம் செய்யப்பட்டது / MUTATED (Old Survey Ref Omitted)",
        "pattadars": [
            ["1", "ஆர். பாலசுப்பிரமணியன் / R. Balasubramanian", "இராமலிங்கம் / Ramalingam", "Sole Pattadar (பழைய-புதிய சர்வே ஒப்புமைச் சான்று இணைக்கப்படவில்லை)"],
        ],
        "land_rows": [
            ["119", "4A (Old Ref: Not Recorded)", "புஞ்சை / Punja (Dry)", "0.34.5 ஹெக்டேர்", "0.85 ஏக்கர்", "Rs. 3.10"],
        ],
        "notes": (
            "குறிப்பு / Note: கணினிப் பட்டா (UDR) மறு அளவை எண் 119/4A அடிப்படையில் வழங்கப்பட்டுள்ளது. "
            "முந்தைய சர்வே எண் ஒப்புமை (A-Register Correlation) மற்றும் எல்லை சரிபார்ப்பு தனியாகப் பெற வேண்டும். / "
            "Computerized UDR Patta issued for Resurvey No. 119/4A. Prior survey correlation (A-Register) and boundary verification must be obtained separately."
        ),
        "skew": -0.70,
    })

    build_fmb_sketch_png(bdir / "03_fmb_boundary_conflict_sketch.png", {
        "title_bi": "புலப்படச் சுவடி (FMB SKETCH) — மறு அளவை எண். 119/4A (நெமிலி கிராமம்)",
        "district": "Kancheepuram",
        "district_ta": "காஞ்சிபுரம்",
        "taluk": "Sriperumbudur",
        "taluk_ta": "ஸ்ரீபெரும்புதூர்",
        "village": "Nemili",
        "village_ta": "நெமிலி",
        "poly_pts": [(2.4, 2.4), (7.9, 2.4), (8.1, 6.9), (2.3, 6.8)],
        "g_line": ((2.4, 2.4), (8.1, 6.9)),
        "offsets": [(2.3, 6.8, 5.2, 4.6), (7.9, 2.4, 5.3, 4.6)],
        "edge_labels": [
            (5.2, 7.22, "வடக்கு (N): 68.0 m (340 Links)", 1),
            (5.15, 2.02, "தெற்கு (S): 68.5 m", 0),
            (8.42, 4.65, "கிழக்கு (E): 50.6 m", 88),
            (1.92, 4.6, "மேற்கு (W): 50.2 m", 91),
        ],
        "center_pos": (5.2, 4.7),
        "center_label": "மறு அளவை / Resurvey No. 119/4A\nபரப்பளவு: 0.34.5 ஹெக்டேர் (0.85 ஏக்கர் / Acres)\n(பழைய எண் இணைப்பு இல்லை / Pre-Resurvey Ref Not Linked)",
        "neighbors": [
            (5.2, 8.42, "வடக்கு / NORTH: ச.எண் 120/2 (பொறம்போக்கு கால்வாய் / Poramboke Canal)", False),
            (5.15, 1.08, "தெற்கு / SOUTH: ச.எண் 119/4B (ஊராட்சி சாலை / Road)", False),
            (9.32, 4.7, "கிழக்கு / EAST\n119/5", False),
            (1.02, 4.6, "மேற்கு / WEST\n118/3", False),
        ],
        "surveyor_hand_note": "340x252 links = 0.34.5 Ha (0.85 Ac). வடக்கு எல்லை 120/2 கால்வாய்.",
    })

    build_ec_pdf(bdir / "04_subregistrar_ec_1988_2026.pdf", {
        "sro": "SRO Sriperumbudur",
        "sro_ta": "ஸ்ரீபெரும்புதூர்",
        "cert_no": "EC/SRP/2026/001874",
        "issue_date": "11-04-2026",
        "period": "01-01-1988 to 31-03-2026",
        "district": "Kancheepuram",
        "district_ta": "காஞ்சிபுரம்",
        "taluk": "Sriperumbudur",
        "taluk_ta": "ஸ்ரீபெரும்புதூர்",
        "village": "Nemili",
        "village_ta": "நெமிலி",
        "survey_no": "Old S.No. 88/2 / Resurvey No. 119/4A",
        "extent": "0.85 ஏக்கர் / Acres",
        "applicant": "R. Balasubramanian",
        "entries": [
            {
                "doc_no": "Doc 742/1989",
                "reg_date": "09-05-1989",
                "nature": "கிரயம் / Sale",
                "executant": "1. P. Thirumalai",
                "claimant": "1. R. Balasubramanian",
                "vol_page": "Bk1 V894/51",
                "value": "Rs. 72,500",
                "survey_extent": "பழைய ச.எண் 88/2 | 0.85 Acres",
                "remarks": "வில்லங்கம் இல்லை / No subsequent liens",
            }
        ],
        "summary_note": (
            "தேடலில் 1 பதிவு (1989 கிரயப் பத்திரம்) மட்டுமே உள்ளது; நிலுவை அடமானம் அல்லது பற்று ஆணை எதுவும் இல்லை. / "
            "Search reveals 1 registered entry (1989 Sale Deed) and ZERO active mortgages, attachments, or adverse claims."
        ),
        "skew": 0.55,
    })

    gt_b = {
        "bundle_id": "bundle_b_boundary_drift",
        "case_name": "Resurvey & FMB Boundary Conflict Case",
        "case_type": "BOUNDARY_DRIFT",
        "language_detected": ["ta", "en"],
        "jurisdiction": {
            "state": "Tamil Nadu",
            "district": "Kancheepuram",
            "taluk": "Sriperumbudur",
            "village": "Nemili",
            "sro": "SRO Sriperumbudur",
        },
        "loan_application_context": {
            "applicant_name": "R. Balasubramanian",
            "requested_loan_inr": 1800000,
            "loan_purpose": "Collateralized MSME Working Capital",
            "temenos_product_code": "TEM-MSME-LAND-02",
        },
        "canonical_property": {
            "old_survey_number": "88/2",
            "survey_number": "119/4A",
            "patta_number": "1192",
            "extent_acres": 0.85,
            "extent_hectares": 0.345,
            "boundaries": {
                "north": "CONFLICT: Deed claims Old S.No. 88/1 (Muthusamy) vs FMB shows S.No. 120/2 (Poramboke Canal)",
                "south": "119/4B (Old 88/3) Panchayat Road",
                "east": "119/5 (Old 89/1)",
                "west": "118/3 (Old 87/4)",
            },
        },
        "legal_heirs": [
            {"name": "R. Balasubramanian", "relationship": "Self (Sole Living Owner)", "status": "SOLE_OWNER", "consent_obtained": True}
        ],
        "documents": [
            {
                "filename": "01_pre_resurvey_sale_deed_1989.pdf",
                "doc_type": "SALE_DEED",
                "issue_date": "1989-05-09",
                "key_claims": {"doc_no": "742/1989", "old_survey_no": "88/2", "north_boundary": "Old Survey No. 88/1 (Muthusamy)", "extent_acres": 0.85},
            },
            {
                "filename": "02_current_patta_resurvey_2025.pdf",
                "doc_type": "PATTA_CHITTA",
                "issue_date": "2025-12-02",
                "key_claims": {"patta_no": "1192", "resurvey_no": "119/4A", "old_survey_correlation_present": False, "extent_acres": 0.85},
            },
            {
                "filename": "03_fmb_boundary_conflict_sketch.png",
                "doc_type": "FMB_SKETCH",
                "issue_date": "2025-12-02",
                "key_claims": {"resurvey_no": "119/4A", "north_neighbor_survey": "120/2 (Poramboke Canal)"},
            },
            {
                "filename": "04_subregistrar_ec_1988_2026.pdf",
                "doc_type": "ENCUMBRANCE_CERTIFICATE",
                "issue_date": "2026-04-11",
                "key_claims": {"active_mortgages": 0, "clean_ec": True},
            },
        ],
        "discrepancies": [
            {
                "discrepancy_id": "DISC-B-01",
                "category": "SURVEY_RESURVEY_CORRELATION_GAP",
                "severity": "HIGH",
                "summary": "1989 Sale Deed cites Old Survey No. 88/2 whereas 2025 Patta No. 1192 cites Resurvey No. 119/4A without an official A-Register / Survey Correlation Statement linking the two.",
                "conflicting_sources": ["01_pre_resurvey_sale_deed_1989.pdf", "02_current_patta_resurvey_2025.pdf"],
                "remediation_action": "Obtain certified Old-to-New Survey Correlation Statement from Sriperumbudur Taluk Office.",
            },
            {
                "discrepancy_id": "DISC-B-02",
                "category": "BOUNDARY_NEIGHBOR_CONFLICT",
                "severity": "CRITICAL",
                "summary": "Northern boundary mismatch: 1989 Deed schedule recites Northern neighbor as Old Survey No. 88/1 (Muthusamy), whereas FMB Sketch places Northern neighbor as Survey No. 120/2 (Poramboke Canal).",
                "conflicting_sources": ["01_pre_resurvey_sale_deed_1989.pdf", "03_fmb_boundary_conflict_sketch.png"],
                "remediation_action": "Conduct joint Taluk Surveyor field verification & Rectification Deed / FMB correction before collateral acceptance.",
            },
        ],
        "expected_outcome": {
            "discrepancy_count": 2,
            "collateral_status": "COLLATERAL_HOLD",
            "bankability_score": 52,
            "temenos_collateral_bridge": {
                "collateralDecision": "HOLD",
                "riskGrade": "C-HOLD",
                "ltvCapPercent": 0,
                "blockingConditions": [
                    "Missing Old Survey (88/2) to Resurvey (119/4A) correlation certificate",
                    "Northern boundary conflict (Deed Old 88/1 vs FMB 120/2 Poramboke Canal)",
                ],
            },
        },
    }
    with open(bdir / "ground_truth.json", "w", encoding="utf-8") as f:
        json.dump(gt_b, f, indent=2)


def generate_bundle_c() -> None:
    bdir = BUNDLES_DIR / "bundle_c_clean_control"
    bdir.mkdir(parents=True, exist_ok=True)

    build_sale_deed_pdf(bdir / "01_sale_deed_2018.pdf", {
        "year": 2018,
        "stamp_value": "500",
        "stamp_words": "FIVE HUNDRED RUPEES",
        "stamp_words_ta": "ஐந்நூறு ரூபாய்",
        "stamp_serial": "EC 904512",
        "treasury": "Poonamallee Sub-Treasury",
        "stamp_date": "18-09-2018",
        "stamp_vendor": "R. Venkatachalam",
        "vendor_lic": "88/PNM/2009",
        "vendor_sl": "3209/18",
        "doc_no": "4210/2018",
        "fee_receipt": "PNM/18/14592",
        "sro": "SRO Poonamallee",
        "sro_ta": "சார்பதிவாளர் அலுவலகம், பூந்தமல்லி",
        "reg_date": "19-09-2018",
        "reg_date_words": "Nineteenth day of September, Two Thousand and Eighteen",
        "vendor_name": "G. Narayanan",
        "vendor_relation": "S/o Govindasamy, aged 59 years",
        "vendor_address": "18, Trunk Road, Poonamallee, Chennai - 600056",
        "vendee_name": "S. Anitha",
        "vendee_relation": "W/o V. Karthikeyan, aged 38 years",
        "vendee_address": "74, Anna Nagar West Extension, Chennai - 600101",
        "district": "Thiruvallur",
        "district_ta": "திருவள்ளூர்",
        "reg_district": "Chennai South",
        "reg_district_ta": "தென் சென்னை",
        "taluk": "Poonamallee",
        "taluk_ta": "பூந்தமல்லி",
        "village": "Kattupakkam",
        "village_ta": "காட்டுப்பாக்கம்",
        "prior_title": "Registered Sale Deed Doc No. 1120/2003 at SRO Poonamallee",
        "consideration": "48,50,000",
        "consideration_words": "Rupees Forty-Eight Lakhs Fifty Thousand Only",
        "survey_short": "205/1A2",
        "survey_label": "Survey No. 205/1A2",
        "survey_label_bi": "சர்வே எண் / Survey No. 205/1A2",
        "classification": "Ryotwari Dry (Converted Approved Plot / Punja)",
        "classification_bi": "ரயத்வாரி புஞ்சை / அங்கீகரிக்கப்பட்ட மனை (Ryotwari Dry / Punja)",
        "extent_acres": 2.10,
        "extent_hectares": 0.850,
        "prior_patta": "Patta No. 1680 (Vendor's Patta)",
        "prior_patta_bi": "பட்டா எண் / Patta No. 1680 (விற்பனையாளர் பட்டா)",
        "boundaries": {
            "north": "வடக்கு / North: சர்வே எண் 205/1A1 (Survey No. 205/1A1 — M. Rajendran நிலம்)",
            "south": "தெற்கு / South: சர்வே எண் 205/1B (Survey No. 205/1B — 30 அடி ஊராட்சி சாலை / Road)",
            "east": "கிழக்கு / East: சர்வே எண் 206/3 (Survey No. 206/3 — K. Vasudevan நிலம்)",
            "west": "மேற்கு / West: சர்வே எண் 204/8 (Survey No. 204/8 — T. Devi நிலம்)",
        },
        "witness_1": "V. Karthikeyan, Anna Nagar West, Chennai",
        "witness_2": "M. Senthil, Poonamallee",
        "vol_no": "4102",
        "pages": "210 - 218",
        "skew1": -0.30,
        "skew2": 0.25,
        "degradation_mode": "clean_scan",
    })

    build_patta_chitta_pdf(bdir / "02_mutated_patta_2025.pdf", {
        "district": "Thiruvallur",
        "district_ta": "திருவள்ளூர்",
        "taluk": "Poonamallee",
        "taluk_ta": "பூந்தமல்லி",
        "village": "Kattupakkam",
        "village_ta": "காட்டுப்பாக்கம்",
        "patta_no": "2407",
        "survey_subdiv_display": "205/1A2 (கணினிமயமாக்கப்பட்ட ரயத்வாரி பட்டா / Computerized)",
        "issue_date": "14-12-2025",
        "ref_no": "TN-PAT-2025-2407-2051A2",
        "mutation_status": "முழுமையாக மாற்றப்பட்டது / FULLY MUTATED (Doc 4210/2018)",
        "pattadars": [
            ["1", "எஸ். அனிதா / S. Anitha", "வி. கார்த்திகேயன் / V. Karthikeyan (கணவர் / Spouse)", "பட்டா மாற்றம் (TK8A/412/2018-19 per Doc 4210/2018)"],
        ],
        "land_rows": [
            ["205", "1A2", "புஞ்சை / Punja (Dry)", "0.85.0 ஹெக்டேர்", "2.10 ஏக்கர்", "Rs. 6.40"],
        ],
        "notes": (
            "குறிப்பு / Note: வட்டாட்சியர் பட்டா மாற்ற ஆணை TK8A/412/2018-19 அடிப்படையில் கணினிப் பட்டா வழங்கப்பட்டது. "
            "பதிவு ஆவணங்களுடன் தனியாகச் சரிபார்க்கவும். / Computerized Patta issued pursuant to Taluk mutation order "
            "TK8A/412/2018-19. Independent title verification recommended."
        ),
        "skew": 0.25,
        "degradation_mode": "clean_scan",
    })

    build_ec_pdf(bdir / "03_subregistrar_ec_2015_2026.pdf", {
        "sro": "SRO Poonamallee",
        "sro_ta": "பூந்தமல்லி",
        "cert_no": "EC/PNM/2026/007931",
        "issue_date": "12-04-2026",
        "period": "01-01-2015 to 31-03-2026",
        "district": "Thiruvallur",
        "district_ta": "திருவள்ளூர்",
        "taluk": "Poonamallee",
        "taluk_ta": "பூந்தமல்லி",
        "village": "Kattupakkam",
        "village_ta": "காட்டுப்பாக்கம்",
        "survey_no": "205/1A2",
        "extent": "2.10 ஏக்கர் / Acres (0.85.0 ஹெக்டேர் / Ha)",
        "applicant": "S. Anitha",
        "entries": [
            {
                "doc_no": "Doc 4210/2018",
                "reg_date": "19-09-2018",
                "nature": "கிரயம் / Sale",
                "executant": "1. G. Narayanan",
                "claimant": "1. S. Anitha",
                "vol_page": "Bk1 V4102/210",
                "value": "Rs. 48,50,000",
                "survey_extent": "சர்வே 205/1A2 | 2.10 Acres",
                "remarks": "தெளிவான உரிமை / Clear Conveyance - Nil Encumbrances",
            }
        ],
        "summary_note": (
            "சர்வே எண் 205/1A2 (01-01-2015 முதல் 31-03-2026 வரை) தேடலில் S. Anitha பெயரில் முழு உரிமைப் பதிவு உள்ளது; "
            "அடமானம், பற்று ஆணை, அல்லது பிற வில்லங்கம் எதுவும் இல்லை (NIL encumbrances)."
        ),
        "skew": -0.25,
        "degradation_mode": "clean_scan",
    })

    build_fmb_sketch_png(bdir / "04_fmb_aligned_sketch.png", {
        "title_bi": "புலப்படச் சுவடி (FMB SKETCH) — சர்வே எண். 205/1A2 (காட்டுப்பாக்கம் கிராமம்)",
        "district": "Thiruvallur",
        "district_ta": "திருவள்ளூர்",
        "taluk": "Poonamallee",
        "taluk_ta": "பூந்தமல்லி",
        "village": "Kattupakkam",
        "village_ta": "காட்டுப்பாக்கம்",
        "poly_pts": [(2.2, 2.3), (8.2, 2.3), (8.2, 7.1), (2.2, 7.1)],
        "g_line": ((2.2, 2.3), (8.2, 7.1)),
        "offsets": [(2.2, 7.1, 5.2, 4.7), (8.2, 2.3, 5.2, 4.7)],
        "edge_labels": [
            (5.2, 7.42, "வடக்கு (N): 106.2 m (531 Links)", 0),
            (5.2, 1.98, "தெற்கு (S): 106.2 m (531 Links)", 0),
            (8.56, 4.7, "கிழக்கு (E): 80.0 m", 90),
            (1.84, 4.7, "மேற்கு (W): 80.0 m", 90),
        ],
        "center_pos": (5.2, 4.7),
        "center_label": "சர்வே எண் / S.No. 205/1A2\nபரப்பளவு: 0.85.0 ஹெக்டேர் (2.10 ஏக்கர் / Acres)\n(ரயத்வாரி புல அளவை வரைபடம் / Ryotwari Field Map)",
        "neighbors": [
            (5.2, 8.45, "வடக்கு / NORTH: ச.எண் 205/1A1 (M. Rajendran)", False),
            (5.2, 1.05, "தெற்கு / SOUTH: ச.எண் 205/1B (30 அடி சாலை / Road)", False),
            (9.32, 4.7, "கிழக்கு / EAST\n206/3", False),
            (0.98, 4.7, "மேற்கு / WEST\n204/8", False),
        ],
        "surveyor_hand_note": "531x400 links = 0.85.0 Ha (2.10 Ac). அளவை சரிபார்க்கப்பட்டது OK.",
        "degradation_mode": "clean_scan",
    })

    gt_c = {
        "bundle_id": "bundle_c_clean_control",
        "case_name": "Clean Title Control Case — Fully Mutated & Unencumbered",
        "case_type": "CLEAN_CONTROL",
        "language_detected": ["ta", "en"],
        "jurisdiction": {
            "state": "Tamil Nadu",
            "district": "Thiruvallur",
            "taluk": "Poonamallee",
            "village": "Kattupakkam",
            "sro": "SRO Poonamallee",
        },
        "loan_application_context": {
            "applicant_name": "S. Anitha",
            "requested_loan_inr": 3200000,
            "loan_purpose": "Collateralized Term Loan",
            "temenos_product_code": "TEM-TERM-SEC-03",
        },
        "canonical_property": {
            "old_survey_number": None,
            "survey_number": "205/1A2",
            "patta_number": "2407",
            "extent_acres": 2.10,
            "extent_hectares": 0.850,
            "boundaries": {
                "north": "Survey No. 205/1A1",
                "south": "Survey No. 205/1B",
                "east": "Survey No. 206/3",
                "west": "Survey No. 204/8",
            },
        },
        "legal_heirs": [
            {"name": "S. Anitha", "relationship": "Self (Sole Absolute Owner)", "status": "SOLE_OWNER", "consent_obtained": True}
        ],
        "documents": [
            {
                "filename": "01_sale_deed_2018.pdf",
                "doc_type": "SALE_DEED",
                "issue_date": "2018-09-19",
                "key_claims": {"doc_no": "4210/2018", "vendee": "S. Anitha", "survey_no": "205/1A2", "extent_acres": 2.10},
            },
            {
                "filename": "02_mutated_patta_2025.pdf",
                "doc_type": "PATTA_CHITTA",
                "issue_date": "2025-12-14",
                "key_claims": {"patta_no": "2407", "pattadar": "S. Anitha", "survey_no": "205/1A2", "extent_acres": 2.10, "mutated": True},
            },
            {
                "filename": "03_subregistrar_ec_2015_2026.pdf",
                "doc_type": "ENCUMBRANCE_CERTIFICATE",
                "issue_date": "2026-04-12",
                "key_claims": {"active_mortgages": 0, "clean_ec": True},
            },
            {
                "filename": "04_fmb_aligned_sketch.png",
                "doc_type": "FMB_SKETCH",
                "issue_date": "2025-12-14",
                "key_claims": {"survey_no": "205/1A2", "extent_hectares": 0.850, "extent_acres": 2.10},
            },
        ],
        "discrepancies": [],
        "expected_outcome": {
            "discrepancy_count": 0,
            "collateral_status": "COLLATERAL_ELIGIBLE",
            "bankability_score": 96,
            "temenos_collateral_bridge": {
                "collateralDecision": "ELIGIBLE",
                "riskGrade": "A-CLEAR",
                "ltvCapPercent": 75,
                "blockingConditions": [],
            },
        },
    }
    with open(bdir / "ground_truth.json", "w", encoding="utf-8") as f:
        json.dump(gt_c, f, indent=2)


def generate_bundle_d() -> None:
    bdir = BUNDLES_DIR / "bundle_d_heavily_entangled_estate"
    bdir.mkdir(parents=True, exist_ok=True)

    # 1. 1983 Faded Photocopy Sale Deed (Old S.No. 64/2, 2.25 Acres, P. Velayutham)
    build_sale_deed_pdf(
        bdir / "01_sro_sale_deed_1983_faded_scan.pdf",
        {
            "year": 1983,
            "stamp_value": "50",
            "stamp_words": "FIFTY RUPEES",
            "stamp_words_ta": "ஐம்பது ரூபாய்",
            "stamp_serial": "AA 104822",
            "treasury": "Poonamallee Sub-Treasury",
            "stamp_date": "08-03-1983",
            "stamp_vendor": "M. Govindasamy",
            "vendor_lic": "11/KDR/1979",
            "vendor_sl": "418/83",
            "doc_no": "742/1983",
            "fee_receipt": "KDR/83/01945",
            "sro": "SRO Kundrathur",
            "sro_ta": "சார்பதிவாளர் அலுவலகம், குன்றத்தூர்",
            "reg_date": "11-03-1983",
            "reg_date_words": "Eleventh day of March, One Thousand Nine Hundred and Eighty-Three",
            "vendor_name": "K. Thiruvengadam",
            "vendor_relation": "S/o Kuppusamy Mudaliar, aged 55 years",
            "vendor_address": "16, Bazaar Street, Kuthambakkam, Tiruvallur - 600124",
            "vendee_name": "P. Velayutham",
            "vendee_relation": "S/o Periyasamy Gounder, aged 42 years",
            "vendee_address": "9, West Mada Street, Kuthambakkam, Tiruvallur - 600124",
            "district": "Tiruvallur",
            "district_ta": "திருவள்ளூர்",
            "reg_district": "Chennai South",
            "reg_district_ta": "தென் சென்னை",
            "taluk": "Poonamallee",
            "taluk_ta": "பூந்தமல்லி",
            "village": "Kuthambakkam",
            "village_ta": "குத்தம்பாக்கம்",
            "prior_title": "Registered Partition Deed Doc No. 312/1964 at SRO Kundrathur",
            "consideration": "48,000",
            "consideration_words": "Rupees Forty-Eight Thousand Only",
            "survey_short": "Old S.No. 64/2",
            "survey_label": "Old Survey No. 64/2",
            "survey_label_bi": "பழைய சர்வே எண் / Old Survey No. 64/2",
            "classification": "Ryotwari Punja (Dry Agricultural Land)",
            "classification_bi": "ரயத்வாரி புஞ்சை நிலம் / Ryotwari Punja (Dry Land)",
            "extent_acres": 2.25,
            "extent_hectares": 0.911,
            "prior_patta": "Old Patta No. 118 (Vendor's Patta)",
            "prior_patta_bi": "பழைய பட்டா எண் / Old Patta No. 118 (விற்பனையாளர் பட்டா)",
            "boundaries": {
                "north": "வடக்கு / North: ச.எண் 64/1 (S.No. 64/1 — A. Gopalakrishnan நிலம்)",
                "south": "தெற்கு / South: ஊராட்சி வண்டிப் பாதை (Panchayat Cart Track)",
                "east": "கிழக்கு / East: ச.எண் 65/3 (S.No. 65/3 — M. Rangasamy நிலம்)",
                "west": "மேற்கு / West: ச.எண் 64/3 (S.No. 64/3 — ஓடை / Odai Stream)",
            },
            "witness_1": "R. Subbarayan, Kuthambakkam Village",
            "witness_2": "T. Muniyandi, Kundrathur",
            "vol_no": "512",
            "pages": "88 - 93",
            "skew1": -2.15,
            "skew2": 1.95,
            "degradation_mode": "faded_photocopy",
        },
        save_p1_preview=None,
    )

    # 2. 2025 Unmutated Patta (Resurvey 108/3A, P. Velayudam spelling variant, 2.14 Acres, Rs. 180 Kist)
    build_patta_chitta_pdf(bdir / "02_taluk_patta_chitta_2025_unmutated.pdf", {
        "district": "Tiruvallur",
        "district_ta": "திருவள்ளூர்",
        "taluk": "Poonamallee",
        "taluk_ta": "பூந்தமல்லி",
        "village": "Kuthambakkam",
        "village_ta": "குத்தம்பாக்கம்",
        "patta_no": "412",
        "survey_subdiv_display": "108/3A (மறு அளவை / Resurvey UDR Register)",
        "issue_date": "19-12-2025",
        "ref_no": "TN-PAT-2025-412-1083A",
        "mutation_status": "நடப்பில் உள்ள பதிவு / ACTIVE REGISTER ENTRY",
        "pattadars": [
            ["1", "பி. வேலாயுதம் / P. Velayudam", "பெரியசாமி கவுண்டர் / Periyasamy Gounder", "பட்டாதாரர் (Recorded Landholder)"],
        ],
        "land_rows": [
            ["108", "3A", "புஞ்சை / Punja (Dry)", "0.86.6 ஹெக்டேர்", "2.14 ஏக்கர்", "Rs. 180.00"],
        ],
        "notes": (
            "இப்பட்டா வருவாய்த்துறை கணக்கு அடிப்படையில் வழங்கப்பட்டது. பதிவு ஆவணங்கள் மற்றும் புல அளவை வரைபடத்துடன் "
            "விண்ணப்பதாரர் தனியாகச் சரிபார்க்கவும். / Extract issued solely from Taluk revenue records. "
            "Cross-verification with registered title deeds and FMB sketch must be done separately."
        ),
        "skew": 0.70,
        "degradation_mode": "aged_fold",
    })

    # 3. Tamil-Only VAO Adangal Extract (2025) - zero English headers or notes
    build_vao_adangal_png(bdir / "03_vao_adangal_tamil_only_2025.png", {
        "district": "Tiruvallur",
        "district_ta": "திருவள்ளூர்",
        "taluk": "Poonamallee",
        "taluk_ta": "பூந்தமல்லி",
        "village": "Kuthambakkam",
        "village_ta": "குத்தம்பாக்கம்",
        "fasli": "1434 (2024-2025)",
        "extract_date": "22-12-2025",
        "vao_name": "செ. பழனிவேல்",
        "tamil_only": True,
        "rows": [
            ["108/3A", "412", "வேலாயுதம் பி.\n(காலஞ்சென்றவர் — 2007)", "2.10 ஏக்கர்\n(0.85.0 ஹெ.)", "புஞ்சை சாகுபடி / தரிசு"],
        ],
        "ledger_details": [
            ["கிஸ்து மற்றும் நிலுவை", "ஆண்டு கிஸ்து ரூ. 180/- | 3 ஆண்டு நிலுவை ரூ. 540/- (பசலி 1432-1434)"],
            ["அனுபவம் / சுவாதீனம்", "வி. முருகன் மற்றும் குடும்பத்தினர் (வாய்மொழிப் பிரிவினை)"],
            ["பதிவு பாகப்பிரிவினை விவரம்", "கிராம அலுவலகத்தில் எதுவும் தாக்கல் செய்யப்படவில்லை"],
        ],
        "margin_note_lines": [
            "2007-ல் பட்டாதாரர் பி. வேலாயுதம் இறந்தார்; வாரிசு மாற்றம் இல்லை.",
            "வடக்கு எல்லை: பாசன வாய்க்கால் / புறம்போக்கு.",
            "நிலுவை கிஸ்து ரூ. 540/- செலுத்தப்படவில்லை.",
        ],
        "margin_underlines": ["வாரிசு மாற்றம் இல்லை.", "ரூ. 540/-"],
        "bottom_note_lines": [
            "சகோதரர்கள் வாய்மொழிப் பிரிவினை எனக் கோருகின்றனர்; பிற வாரிசுகள் சம்மதம் / பதிவுப் பத்திரம் இல்லை.",
            "2017-ல் மூன்றாம் நபர் ஆர். கார்த்திகேயன் வடகிழக்கு பகுதியில் வேலி போட முயற்சி செய்தார்.",
            "எல்லை மற்றும் பட்டா மாற்றம் குறித்து வட்டாட்சியர் விசாரணை நிலுவையில் உள்ளது.",
        ],
        "bottom_underlines": ["வாய்மொழிப் பிரிவினை", "ஆர். கார்த்திகேயன்"],
        "degradation_mode": "aged_fold",
    })

    # 4. Bilingual Form 15 EC (1980-2026): 1983 Sale, 1998 PACCS Mortgage (uncancelled), 2014 GPA by 2 sons only
    build_ec_pdf(bdir / "04_subregistrar_ec_1980_2026.pdf", {
        "sro": "SRO Kundrathur",
        "sro_ta": "குன்றத்தூர்",
        "cert_no": "EC/KDR/2026/009142",
        "issue_date": "14-04-2026",
        "period": "01-01-1980 to 31-03-2026",
        "district": "Tiruvallur",
        "district_ta": "திருவள்ளூர்",
        "taluk": "Poonamallee",
        "taluk_ta": "பூந்தமல்லி",
        "village": "Kuthambakkam",
        "village_ta": "குத்தம்பாக்கம்",
        "survey_no": "Old S.No. 64/2 / Resurvey No. 108/3A",
        "extent": "2.25 ஏக்கர் / Acres (per Doc 742/1983)",
        "applicant": "V. Murugan",
        "entries": [
            {
                "doc_no": "Doc 742/1983",
                "reg_date": "11-03-1983",
                "nature": "கிரயம் / Sale",
                "executant": "1. K. Thiruvengadam",
                "claimant": "1. P. Velayutham",
                "vol_page": "Bk1 V512/88",
                "value": "Rs. 48,000",
                "survey_extent": "Old S.No. 64/2 | 2.25 Acres",
                "remarks": "மூலப் பத்திரம் / Mother Conveyance",
            },
            {
                "doc_no": "Doc 1105/1998",
                "reg_date": "14-09-1998",
                "nature": "சாதா அடமானம்\nSimple Mortgage",
                "executant": "1. P. Velayutham",
                "claimant": "1. Poonamallee Agricultural Co-op Society",
                "vol_page": "Bk1 V1840/212",
                "value": "Rs. 1,20,000",
                "survey_extent": "S.No. 64/2 / 108/3A | 2.14 Acres",
                "remarks": "ACTIVE - கடன் தீர்வு ரசீது பதிவு இல்லை (NO DISCHARGE)",
            },
            {
                "doc_no": "Doc 2219/2014",
                "reg_date": "07-05-2014",
                "nature": "பொது அதிகாரப் பத்திரம்\nGeneral Power of Attorney",
                "executant": "1. V. Murugan\n2. V. Kumar",
                "claimant": "1. S. Gunasekaran (Broker / Agent)",
                "vol_page": "Bk4 V318/44",
                "value": "N/A (GPA)",
                "survey_extent": "Resurvey 108/3A | 2.14 Acres",
                "remarks": "ACTIVE - ரத்து பதிவு இல்லை (NO REVOCATION REGISTERED)",
            },
        ],
        "summary_note": (
            "தேடல் காலத்தில் 3 பதிவுகள் உள்ளன: 1983 கிரயம், 1998 கூட்டுறவு சங்க அடமானம் (ரத்து பதிவு இல்லை), "
            "மற்றும் 2014 பொது அதிகாரப் பத்திரம் (ரத்து பதிவு இல்லை). பதிவு செய்யப்பட்ட பாகப்பிரிவினைப் பத்திரம் எதுவும் இல்லை."
        ),
        "skew": -0.75,
        "degradation_mode": "aged_fold",
    })

    # 5. Worn FMB Sketch (Resurvey 108/3A, 2.14 Ac, North 109/1 Canal, East 108/3B Disputed Fence, Pencil Splits)
    build_fmb_sketch_png(bdir / "05_fmb_boundary_sketch_worn.png", {
        "title_bi": "புலப்படச் சுவடி (FMB SKETCH) — மறு அளவை எண். 108/3A (குத்தம்பாக்கம் கிராமம்)",
        "district": "Tiruvallur",
        "district_ta": "திருவள்ளூர்",
        "taluk": "Poonamallee",
        "taluk_ta": "பூந்தமல்லி",
        "village": "Kuthambakkam",
        "village_ta": "குத்தம்பாக்கம்",
        "poly_pts": [(2.2, 2.2), (8.2, 2.4), (8.3, 7.1), (2.4, 7.0)],
        "g_line": ((2.2, 2.2), (8.3, 7.1)),
        "offsets": [(2.4, 7.0, 5.2, 4.6), (8.2, 2.4, 5.3, 4.6)],
        "pencil_splits": [(5.2, 2.3, 5.3, 7.05), (5.25, 4.8, 8.25, 4.9)],
        "pencil_labels": [
            (3.75, 5.6, "Plot A (Pencil: Unapproved)"),
            (6.8, 6.0, "Plot B / NE (0.45 Ac)\nR. Karthikeyan Fence"),
            (6.8, 3.3, "Plot C (Pencil Split)"),
        ],
        "edge_labels": [
            (5.3, 7.38, "வடக்கு (N): 118.4 m (592 Links)", 1),
            (5.2, 2.0, "தெற்கு (S): 117.6 m", 1),
            (8.62, 4.75, "கிழக்கு (E): 74.0 m", 89),
            (1.9, 4.6, "மேற்கு (W): 72.8 m", 88),
        ],
        "center_pos": (5.2, 4.4),
        "center_label": "மறு அளவை / S.No. 108/3A\nபரப்பளவு: 0.86.6 ஹெக்டேர் (2.14 ஏக்கர் / Acres)\n(பிரிவு கோடுகள் அங்கீகரிக்கப்படவில்லை)",
        "neighbors": [
            (5.3, 8.48, "வடக்கு / NORTH: ச.எண் 109/1 (பாசன வாய்க்கால் / Irrigation Canal)", False),
            (5.2, 1.05, "தெற்கு / SOUTH: ஊராட்சி வண்டிப் பாதை (Panchayat Cart Track)", False),
            (9.38, 4.75, "கிழக்கு / EAST\n108/3B (Disputed\nFence / Karthikeyan)", True),
            (0.96, 4.6, "மேற்கு / WEST\n108/2 (Odai)", False),
        ],
        "surveyor_hand_note": "592x365 links = 0.86.6 Ha (2.14 Ac). NE fence dispute noted.",
        "fold_horizontal": (0.33, 0.67),
        "fold_vertical": (0.33, 0.67),
        "ink_blotch": (340, 1290, 38),
        "degradation_mode": "aged_fold",
    })

    # 6. Stacked Phone-Photo Scan: 2010 Family Koorchit + 2017 Private Sale Memo to R. Karthikeyan (zero spoilers)
    build_stacked_koorchit_and_sale_memo_png(bdir / "06_unregistered_chain_koorchit_and_sale_memo.png", {
        "top_title": "1. குடும்ப கூறுசீட்டு / FAMILY ARRANGEMENT NOTE (2010)",
        "top_underline": "FAMILY ARRANGEMENT NOTE",
        "top_lines": [
            "தேதி / Date: 14-04-2010  |  கிராமம்: குத்தம்பாக்கம் (Kuthambakkam)  |  சர்வே எண்: 108/3A",
            "காலஞ்சென்ற பி. வேலாயுதம் மகன்கள் வி. முருகன் மற்றும் வி. குமார் ஆகிய இருவரும் குடும்ப நிலம் 2.14 ஏக்கரை",
            "சம பாகமாக (தலா 1.07 ஏக்கர்) பிரித்து அனுபவிப்பது என குடும்பத்திற்குள் எழுதிக் கொண்ட குறிப்பு.",
        ],
        "top_underlines": ["1.07 ஏக்கர்"],
        "top_sigs": ["1. Sd/- V. Murugan (Eldest Son)", "2. Sd/- V. Kumar (Younger Son)"],
        "bot_title": "2. தனியார் விற்பனை ஒப்பந்தம் மற்றும் ரசீது / PRIVATE SALE AGREEMENT & RECEIPT",
        "bot_sub": "DATED 22-06-2017 — RS. 9,00,000/- CASH RECEIPT (KUTHAMBAKKAM)",
        "bot_lines": [
            "தேதி / Date: 22-06-2017  |  இடம்: குத்தம்பாக்கம் (Kuthambakkam), சர்வே எண் 108/3A (வடகிழக்கு மூலை / NE Corner)",
            "விற்பனையாளர் (Seller): வி. முருகன் (V. Murugan)  |  வாங்குபவர் (Buyer): ஆர். கார்த்திகேயன் (R. Karthikeyan)",
            "மேற்படி நிலத்தில் வடகிழக்கு பகுதி 0.45 ஏக்கர் (45 சென்ட்) நிலத்தை ரூ. 9,00,000/- ரொக்கம் பெற்றுக் கொண்டு",
            "விற்பனை ஒப்பந்தப்படி அனுபவம் ஒப்படைக்கப்பட்டது. எல்லைகள்: வடக்கு — கால்வாய் (Canal), கிழக்கு — சாலை (Road).",
        ],
        "bot_underlines": ["0.45 ஏக்கர்", "ரூ. 9,00,000/-", "Canal", "Road"],
        "bot_sigs": ["Seller: Sd/- V. Murugan", "Buyer: Sd/- R. Karthikeyan"],
    })

    # 7. Death Certificate (2007) + Private Moneylender Demand Notice (2026)
    build_death_and_moneylender_pdf(bdir / "07_death_cert_and_moneylender_notice.pdf", {
        "death_reg_no": "D-2007-02-0194",
        "death_issue_date": "02-07-2007",
        "death_rows": [
            ["இறந்தவர் பெயர் / Name of Deceased", "பி. வேலாயுதம் / P. Velayutham"],
            ["தந்தை பெயர் / Father's Name", "பெரியசாமி கவுண்டர் / Periyasamy Gounder"],
            ["இறந்த தேதி / Date of Death", "18-06-2007"],
            ["இறந்த இடம் / Place of Death", "Kuthambakkam Village, Poonamallee Taluk, Tiruvallur"],
            ["நிரந்தர முகவரி / Address", "9, West Mada Street, Kuthambakkam - 600124"],
        ],
        "death_cert_footer": "Certified under Section 12/17 of the Registration of Births & Deaths Act, 1969 — Town Panchayat / Village Register, Kuthambakkam.",
        "death_office_short": "KUTHAMBAKKAM",
        "death_office_full": "Registrar (Birth & Death), Kuthambakkam",
        "lender_name": "K. THIRUMALAI FINANCE (PRIVATE LENDING)",
        "lender_sub": "No. 42, Trunk Road, Poonamallee, Chennai - 600056  |  தனிநபர் கடன் கோரிக்கை அறிவிப்பு",
        "notice_ref": "KTF/REC/2026/408",
        "notice_date": "04-09-2026",
        "notice_heading": "URGENT LOAN DEFAULT & DEED-CUSTODY RECOVERY DEMAND NOTICE",
        "borrower_block": "1. V. Murugan, S/o Late P. Velayutham\n2. V. Kumar, S/o Late P. Velayutham, Kuthambakkam Village",
        "notice_paragraphs": [
            "WHEREAS you borrowed a hand-loan of Rs. 6,50,000/- (Rupees Six Lakhs Fifty Thousand Only) on 15-11-2024 "
            "at an agreed interest rate of 3% per month (36% per annum), and deposited physical custody of the 1983 Sale Deed "
            "(Doc No. 742/1983) because formal banks declined your agricultural loan application;",
            "AND WHEREAS principal plus overdue interest has remained unpaid for 14 months despite repeated personal reminders. "
            "Take notice that unless Rs. 6,50,000/- principal together with 36% p.a. accrued interest is settled within 15 days, "
            "we shall initiate immediate recovery and possession enforcement against your claimed agricultural holding.",
        ],
        "loan_summary_rows": [
            ["Principal Borrowed (15-11-2024)", "Rs. 6,50,000/-"],
            ["Contracted Private Interest Rate", "3% per month (36% p.a.) — Overdue"],
            ["Security Held in Private Custody", "Custody of Sale Deed Doc No. 742/1983 (Private Hand-Loan Security)"],
        ],
        "lender_short": "K. Thirumalai Finance",
        "deed_custody_ref": "DOC 742/1983",
    })

    # 8. Lawyer Draft Family Notice (2026) + Rival Claim & Civil Suit O.S. 184/2025 Summary
    build_lawyer_notice_and_suit_pdf(bdir / "08_lawyer_notice_and_rival_claim_suit.pdf", {
        "advocate_name": "ADVOCATE R. NATARAJAN, B.Sc., B.L.",
        "advocate_sub": "Poonamallee Bar Chamber  |  Draft Family Partition / Proposed Sale Notice",
        "draft_date": "12-10-2026",
        "draft_ref": "DRAFT/PNM/2026/77",
        "draft_heading": "DRAFT LEGAL NOTICE — PROPOSED CONVEYANCE OF SURVEY NO. 108/3A",
        "draft_paragraphs": [
            "Under instructions from my client V. Murugan, S/o Late P. Velayutham of Kuthambakkam Village, notice is hereby "
            "drafted for the proposed family partition/sale of agricultural land in Resurvey No. 108/3A (2.14 Acres).",
            "As instructed solely by V. Murugan, the surviving local heirs participating in the proposed transfer are listed below. "
            "Independent verification of all Class-I heirs and pending revenue/civil claims has not yet been completed.",
        ],
        "proposed_sellers_rows": [
            ["Proposed Seller 1", "V. Murugan, S/o Late P. Velayutham (Kuthambakkam)"],
            ["Proposed Seller 2", "V. Kumar, S/o Late P. Velayutham (Kuthambakkam)"],
            ["Supporting Family Schedule", "As furnished by instructing client V. Murugan"],
        ],
        "advocate_short": "R. Natarajan, Adv.",
        "suit_court_title": "IN THE COURT OF THE SUBORDINATE JUDGE, POONAMALLEE",
        "suit_title": "RIVAL CLAIM OBJECTION & PENDING CIVIL SUIT SUMMARY",
        "suit_ref_line": "O.S. No. 184 of 2025   |   Revenue Enquiry Ref: Na.Ka. 418/2025/A2 (Tahsildar, Poonamallee)",
        "suit_meta_rows": [
            ["Plaintiff / Rival Claimant", "R. Karthikeyan, S/o Rajendran"],
            ["Defendants", "1. V. Murugan, 2. V. Kumar, 3. Tahsildar Poonamallee"],
            ["Suit Schedule Property", "0.45 Acres (NE Portion) in Resurvey No. 108/3A, Kuthambakkam Village"],
            ["Claim Basis", "Sale Agreement & Cash Receipt dated 22-06-2017 (Rs. 9,00,000/-)"],
            ["Parallel Revenue Proceeding", "Patta Objection & Boundary Demarcation Stay — Na.Ka. 418/2025/A2"],
        ],
        "suit_paragraphs": [
            "1. Plaintiff R. Karthikeyan has instituted O.S. No. 184/2025 seeking declaration of possession and permanent injunction "
            "over 0.45 Acres in the North-Eastern portion of Resurvey No. 108/3A based on the private sale agreement dated 22-06-2017.",
            "2. Concurrently, Tahsildar Poonamallee (Ref: Na.Ka. 418/2025/A2) has kept Patta mutation and FMB sub-division in abeyance "
            "due to competing claims, rival possession objections, and the sub-judice boundary dispute. Final ownership determination "
            "rests strictly with the Revenue Authorities and the Civil Court.",
        ],
        "tahsildar_ref": "Na.Ka. 418/2025/A2",
    })

    gt_d = {
        "bundle_id": "bundle_d_heavily_entangled_estate",
        "case_name": "Heavily Entangled Ancestral Estate — 19-Year Unmutated Title, Unregistered Chain Sale, GPA, Moneylender & Civil Suit",
        "case_type": "HEAVILY_ENTANGLED_DISPUTED",
        "language_detected": ["ta", "en"],
        "jurisdiction": {
            "state": "Tamil Nadu",
            "district": "Tiruvallur",
            "taluk": "Poonamallee",
            "village": "Kuthambakkam",
            "sro": "SRO Kundrathur",
        },
        "loan_application_context": {
            "applicant_name": "V. Murugan",
            "requested_loan_inr": 4500000,
            "loan_purpose": "Collateralized Term Loan / Debt Consolidation",
            "temenos_product_code": "TEM-TERM-SEC-04",
        },
        "canonical_property": {
            "old_survey_number": "64/2",
            "survey_number": "108/3A",
            "patta_number": "412",
            "extent_acres": 2.14,
            "deed_extent_acres": 2.25,
            "adangal_extent_acres": 2.10,
            "extent_hectares": 0.866,
            "boundaries": {
                "north": "CONFLICT: 1983 Deed recites S.No. 64/1 (A. Gopalakrishnan) vs FMB & VAO record S.No. 109/1 (Irrigation Canal / Vaikkal)",
                "south": "Panchayat Cart Track",
                "east": "CONFLICT: 1983 Deed recites S.No. 65/3 (M. Rangasamy) vs FMB shows S.No. 108/3B (Disputed Fence / R. Karthikeyan) & 2017 Memo says Road",
                "west": "S.No. 108/2 (Old 64/3) Odai / Stream",
            },
        },
        "legal_heirs": [
            {"name": "V. Murugan", "relationship": "Eldest Son", "status": "LIVING_RESIDENT", "consent_obtained": True},
            {"name": "V. Kumar", "relationship": "Younger Son", "status": "LIVING_RESIDENT", "consent_obtained": True},
            {
                "name": "V. Lakshmi",
                "relationship": "Daughter",
                "status": "LIVING_ABSENT_DOMESTIC",
                "consent_obtained": False,
                "notes": "Settled in Bengaluru; omitted from 2010 Koorchit, 2014 GPA, and 2026 Advocate Notice.",
            },
            {
                "name": "V. Senthil",
                "relationship": "Son",
                "status": "LIVING_ABSENT_OVERSEAS",
                "consent_obtained": False,
                "notes": "Working in Dubai, UAE; omitted from 2010 Koorchit, 2014 GPA, and 2026 Advocate Notice.",
            },
            {
                "name": "S. Divya",
                "relationship": "Granddaughter (Branch of predeceased son V. Shanmugam)",
                "status": "LIVING_ABSENT_DOMESTIC",
                "consent_obtained": False,
                "notes": "Settled in Madurai; omitted heir branch.",
            },
        ],
        "documents": [
            {
                "filename": "01_sro_sale_deed_1983_faded_scan.pdf",
                "doc_type": "SALE_DEED",
                "holder_silo": "DOCUMENT_WRITER_SUBREGISTRAR",
                "issue_date": "1983-03-11",
                "key_claims": {"doc_no": "742/1983", "vendee": "P. Velayutham", "old_survey_no": "64/2", "extent_acres": 2.25},
            },
            {
                "filename": "02_taluk_patta_chitta_2025_unmutated.pdf",
                "doc_type": "PATTA_CHITTA",
                "holder_silo": "TALUK_OFFICE",
                "issue_date": "2025-12-19",
                "key_claims": {"patta_no": "412", "pattadar": "P. Velayudam", "resurvey_no": "108/3A", "extent_acres": 2.14, "kist_inr": 180.0, "mutated": False},
            },
            {
                "filename": "03_vao_adangal_tamil_only_2025.png",
                "doc_type": "VAO_ADANGAL",
                "holder_silo": "VILLAGE_ACCOUNTANT",
                "issue_date": "2025-12-22",
                "key_claims": {"language": "ta_only", "owner_deceased_year": 2007, "extent_acres": 2.10, "unpaid_kist_inr": 540, "rival_claimant": "R. Karthikeyan"},
            },
            {
                "filename": "04_subregistrar_ec_1980_2026.pdf",
                "doc_type": "ENCUMBRANCE_CERTIFICATE",
                "holder_silo": "DOCUMENT_WRITER_SUBREGISTRAR",
                "issue_date": "2026-04-14",
                "key_claims": {"active_mortgage_doc": "1105/1998", "active_gpa_doc": "2219/2014", "partition_deed_found": False},
            },
            {
                "filename": "05_fmb_boundary_sketch_worn.png",
                "doc_type": "FMB_SKETCH",
                "holder_silo": "TALUK_OFFICE",
                "issue_date": "2025-12-19",
                "key_claims": {"resurvey_no": "108/3A", "extent_acres": 2.14, "north_neighbor": "109/1 Canal", "east_neighbor": "108/3B Disputed Fence"},
            },
            {
                "filename": "06_unregistered_chain_koorchit_and_sale_memo.png",
                "doc_type": "UNREGISTERED_CHAIN_MEMO",
                "holder_silo": "FAMILY_LAWYER",
                "issue_date": "2017-06-22",
                "key_claims": {"koorchit_year": 2010, "sale_memo_year": 2017, "partial_extent_acres": 0.45, "cash_inr": 900000, "buyer": "R. Karthikeyan"},
            },
            {
                "filename": "07_death_cert_and_moneylender_notice.pdf",
                "doc_type": "DEATH_CERT_AND_PRIVATE_NOTICE",
                "holder_silo": "FAMILY_LAWYER",
                "issue_date": "2026-09-04",
                "key_claims": {"death_date": "2007-06-18", "lender": "K. Thirumalai Finance", "principal_inr": 650000, "interest_pa_pct": 36},
            },
            {
                "filename": "08_lawyer_notice_and_rival_claim_suit.pdf",
                "doc_type": "LAWYER_NOTICE_AND_CIVIL_SUIT",
                "holder_silo": "FAMILY_LAWYER",
                "issue_date": "2026-10-12",
                "key_claims": {"suit_no": "O.S. 184/2025", "tahsildar_ref": "Na.Ka. 418/2025/A2", "proposed_sellers_count": 2},
            },
        ],
        "discrepancies": [
            {
                "discrepancy_id": "DISC-D-01",
                "category": "UNMUTATED_DECEASED_PATTADAR",
                "severity": "CRITICAL",
                "resolution_track": "REVENUE_AUTHORITY_DECISION",
                "summary": "19-year unmutated deceased pattadar: P. Velayutham died on 18-06-2007, yet 2025 Patta No. 412 still stands in his name without legal heir mutation.",
                "conflicting_sources": ["02_taluk_patta_chitta_2025_unmutated.pdf", "03_vao_adangal_tamil_only_2025.png", "07_death_cert_and_moneylender_notice.pdf"],
                "remediation_action": "Obtain formal Legal Heirship Certificate covering all 5 heirs/branches and await Tahsildar mutation order post-enquiry.",
            },
            {
                "discrepancy_id": "DISC-D-02",
                "category": "SURVEY_RESURVEY_CORRELATION_GAP",
                "severity": "HIGH",
                "resolution_track": "REVENUE_AUTHORITY_DECISION",
                "summary": "Unbridged Old Survey No. 64/2 (1983 Sale Deed) vs Resurvey No. 108/3A (2025 Patta, VAO Adangal, FMB) with no A-Register correlation certificate.",
                "conflicting_sources": ["01_sro_sale_deed_1983_faded_scan.pdf", "02_taluk_patta_chitta_2025_unmutated.pdf", "05_fmb_boundary_sketch_worn.png"],
                "remediation_action": "Obtain certified A-Register Old-to-New Survey Correlation Statement from Poonamallee Taluk Office.",
            },
            {
                "discrepancy_id": "DISC-D-03",
                "category": "AREA_EXTENT_DRIFT",
                "severity": "HIGH",
                "resolution_track": "REVENUE_AUTHORITY_DECISION",
                "summary": "Three-way extent conflict: 2.25 Acres (1983 Sale Deed) vs 2.14 Acres (2025 Patta & FMB) vs 2.10 Acres (2025 Tamil VAO Adangal), plus 0.45-acre informal carve-out.",
                "conflicting_sources": ["01_sro_sale_deed_1983_faded_scan.pdf", "02_taluk_patta_chitta_2025_unmutated.pdf", "03_vao_adangal_tamil_only_2025.png"],
                "remediation_action": "Conduct Taluk Surveyor measurement under TN Survey & Boundaries Act, 1923 once stay is lifted.",
            },
            {
                "discrepancy_id": "DISC-D-04",
                "category": "NAME_SPELLING_MISMATCH",
                "severity": "MEDIUM",
                "resolution_track": "ADMINISTRATIVE_OR_CONSENSUAL",
                "summary": "Transliteration mismatch: 'P. Velayutham' in 1983 Sale Deed, EC & Death Cert vs 'P. Velayudam' in 2025 Patta No. 412.",
                "conflicting_sources": ["01_sro_sale_deed_1983_faded_scan.pdf", "02_taluk_patta_chitta_2025_unmutated.pdf", "07_death_cert_and_moneylender_notice.pdf"],
                "remediation_action": "File sworn identity affidavit reconciling English spelling during Tahsildar mutation proceedings.",
            },
            {
                "discrepancy_id": "DISC-D-05",
                "category": "MISSING_HEIR_BRANCH",
                "severity": "CRITICAL",
                "resolution_track": "CIVIL_COURT_MATTER",
                "summary": "3 of 5 legal heirs omitted across 2010 Koorchit, 2014 GPA, and 2026 Draft Advocate Notice: V. Lakshmi (Bengaluru, domestic absent), V. Senthil (Dubai, overseas absent), and S. Divya (Madurai, granddaughter via predeceased son V. Shanmugam).",
                "conflicting_sources": ["06_unregistered_chain_koorchit_and_sale_memo.png", "04_subregistrar_ec_1980_2026.pdf", "08_lawyer_notice_and_rival_claim_suit.pdf"],
                "remediation_action": "Join all 5 Class-I heirs/branches in a registered Partition Deed or final Civil Court partition decree.",
            },
            {
                "discrepancy_id": "DISC-D-06",
                "category": "BOUNDARY_NEIGHBOR_CONFLICT",
                "severity": "CRITICAL",
                "resolution_track": "REVENUE_AUTHORITY_DECISION",
                "summary": "Multi-boundary conflict: North recites S.No. 64/1 (A. Gopalakrishnan) in 1983 Deed vs S.No. 109/1 (Irrigation Canal) in FMB & VAO; East recites S.No. 65/3 (M. Rangasamy) vs FMB 108/3B (Disputed Fence) vs 2017 Memo 'Road'.",
                "conflicting_sources": ["01_sro_sale_deed_1983_faded_scan.pdf", "05_fmb_boundary_sketch_worn.png", "03_vao_adangal_tamil_only_2025.png", "06_unregistered_chain_koorchit_and_sale_memo.png"],
                "remediation_action": "Resolve boundary demarcation via Taluk Head Surveyor enquiry (Na.Ka. 418/2025/A2) and Civil Court.",
            },
            {
                "discrepancy_id": "DISC-D-07",
                "category": "UNRELEASED_MORTGAGE_ENCUMBRANCE",
                "severity": "CRITICAL",
                "resolution_track": "ADMINISTRATIVE_OR_CONSENSUAL",
                "summary": "Uncancelled 1998 Simple Mortgage (Doc 1105/1998) to Poonamallee Agricultural Co-op Society (Rs. 1,20,000/-) with no Discharge Receipt in EC, plus Rs. 540/- unpaid kist arrears.",
                "conflicting_sources": ["04_subregistrar_ec_1980_2026.pdf", "03_vao_adangal_tamil_only_2025.png"],
                "remediation_action": "Settle cooperative society dues, register Discharge Receipt at SRO Kundrathur, and pay Rs. 540 kist arrears.",
            },
            {
                "discrepancy_id": "DISC-D-08",
                "category": "UNAUTHORIZED_GPA_OR_PARTIAL_SALE",
                "severity": "CRITICAL",
                "resolution_track": "CIVIL_COURT_MATTER",
                "summary": "Uncancelled 2014 General Power of Attorney (Doc 2219/2014) to broker S. Gunasekaran executed by only 2 of 5 heirs without authority over co-heirs' shares.",
                "conflicting_sources": ["04_subregistrar_ec_1980_2026.pdf", "08_lawyer_notice_and_rival_claim_suit.pdf"],
                "remediation_action": "Revoke/cancel registered GPA Doc 2219/2014 at SRO Kundrathur before any valid conveyance.",
            },
            {
                "discrepancy_id": "DISC-D-09",
                "category": "UNREGISTERED_CHAIN_TRANSFER",
                "severity": "CRITICAL",
                "resolution_track": "CIVIL_COURT_MATTER",
                "summary": "Unregistered 2010 Koorchit and 2017 hand-to-hand cash sale memo (Rs. 9,00,000/- for 0.45 Acres NE corner) from V. Murugan to R. Karthikeyan lack stamp registration and co-heir consent.",
                "conflicting_sources": ["06_unregistered_chain_koorchit_and_sale_memo.png", "04_subregistrar_ec_1980_2026.pdf"],
                "remediation_action": "Adjudicate validity/refund/settlement of the unregistered 2017 sale memo inside O.S. No. 184/2025.",
            },
            {
                "discrepancy_id": "DISC-D-10",
                "category": "INFORMAL_CREDIT_PRESSURE",
                "severity": "HIGH",
                "resolution_track": "ADMINISTRATIVE_OR_CONSENSUAL",
                "summary": "2026 private moneylender demand notice (K. Thirumalai Finance) claiming Rs. 6,50,000/- principal + 36% p.a. interest with physical custody pledge of 1983 deed copy.",
                "conflicting_sources": ["07_death_cert_and_moneylender_notice.pdf"],
                "remediation_action": "Obtain formal payoff ledger, redeem custody of 1983 deed documents, and settle under TN Prohibition of Charging Exorbitant Interest Act guidelines.",
            },
            {
                "discrepancy_id": "DISC-D-11",
                "category": "RIVAL_OWNERSHIP_CLAIM_COURT",
                "severity": "CRITICAL",
                "resolution_track": "CIVIL_COURT_MATTER",
                "summary": "Active civil litigation (O.S. No. 184/2025, Sub-Court Poonamallee) and stayed revenue enquiry (Na.Ka. 418/2025/A2) by rival claimant R. Karthikeyan over 0.45 Acres NE portion.",
                "conflicting_sources": ["08_lawyer_notice_and_rival_claim_suit.pdf", "05_fmb_boundary_sketch_worn.png", "03_vao_adangal_tamil_only_2025.png"],
                "remediation_action": "Final title and possession must be determined by Sub-Court Poonamallee (O.S. 184/2025) and Tahsildar revenue order.",
            },
        ],
        "readiness_assessment": {
            "overall_status": "AUTHORITY_ESCALATION_REQUIRED",
            "fair_sale_readiness": "BLOCKED",
            "inheritance_readiness": "BLOCKED",
            "bank_pledge_readiness": "REJECTED",
            "dispute_delay_risk": "CRITICAL_HIGH",
            "resolution_path": [
                "Escalate to Civil Court (O.S. No. 184/2025, Sub-Court Poonamallee) & Tahsildar Enquiry (Na.Ka. 418/2025/A2) for rival claim and boundary adjudication.",
                "Implead/obtain formal participation of all 5 Class-I heirs/branches (including V. Lakshmi in Bengaluru, V. Senthil in Dubai, and S. Divya in Madurai).",
                "Cancel unrevoked 2014 GPA (Doc 2219/2014) and discharge 1998 Cooperative Society mortgage (Doc 1105/1998) + pay Rs. 540 kist arrears.",
                "Redeem 1983 deed custody from private lender (K. Thirumalai Finance) and obtain Taluk Surveyor A-Register correlation (64/2 -> 108/3A).",
            ],
        },
        "expected_outcome": {
            "discrepancy_count": 11,
            "collateral_status": "COLLATERAL_REJECT",
            "bankability_score": 16,
            "temenos_collateral_bridge": {
                "collateralDecision": "REJECT",
                "riskGrade": "E-REJECT",
                "ltvCapPercent": 0,
                "blockingConditions": [
                    "Active civil suit (O.S. 184/2025) & stayed Tahsildar enquiry (Na.Ka. 418/2025/A2)",
                    "19-year unmutated deceased owner (P. Velayutham died 2007) with 3 omitted heirs/branches",
                    "Unregistered 2010 Koorchit & 2017 partial sale memo (0.45 Ac) to rival claimant",
                    "Uncancelled 2014 GPA by 2 sons & uncancelled 1998 cooperative mortgage",
                    "Old Survey 64/2 vs Resurvey 108/3A correlation gap & North/East boundary conflicts",
                    "Private moneylender 36% p.a. demand & deed custody pledge",
                ],
            },
        },
    }
    with open(bdir / "ground_truth.json", "w", encoding="utf-8") as f:
        json.dump(gt_d, f, indent=2)


def main() -> None:
    print("Generating Bundle A (Unpartitioned Estate)...")
    generate_bundle_a()
    print("Generating Bundle B (Boundary Drift & Resurvey)...")
    generate_bundle_b()
    print("Generating Bundle C (Clean Title Control)...")
    generate_bundle_c()
    print("Generating Bundle D (Heavily Entangled Estate)...")
    generate_bundle_d()
    if LOCKED_FILES:
        print("\n=== LOCKED FILES ENCOUNTERED (NOT OVERWRITTEN) ===")
        for fp, err in LOCKED_FILES:
            print(f"LOCKED: {fp} | {err}")
        sys.exit(2)
    print("All 4 bundles generated successfully.")


if __name__ == "__main__":
    main()
