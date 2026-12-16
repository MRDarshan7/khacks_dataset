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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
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


def apply_scan_effects(
    img: Image.Image,
    angle_deg: float = 0.75,
    paper_rgb: Tuple[int, int, int] = (237, 229, 209),
    noise_std: float = 3.5,
    fold_horizontal: Tuple[float, ...] = (0.33, 0.67),
    fold_vertical: Tuple[float, ...] = (),
    punch_holes: bool = False,
    staple_rust: bool = False,
) -> Image.Image:
    """Apply fold creases, punch holes, scanner speckle, vignette, contrast, and skew."""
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
    # Scanner skew (0.5 to 1.3 deg)
    out = out.rotate(angle_deg, resample=Image.BICUBIC, fillcolor=(paper_rgb[0] - 8, paper_rgb[1] - 8, paper_rgb[2] - 8))
    return out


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
    """Draw a distressed double-ring circular rubber stamp."""
    if tilt_deg is None:
        tilt_deg = float(RNG.uniform(-6.0, 8.0))
    size = radius * 2 + 50
    stamp = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(stamp)
    c = size // 2

    d.ellipse((c - radius, c - radius, c + radius, c + radius), outline=ink_rgba, width=5)
    d.ellipse((c - radius + 11, c - radius + 11, c + radius - 11, c + radius - 11), outline=ink_rgba, width=2)
    d.line((c - radius + 18, c - 20, c + radius - 18, c - 20), fill=ink_rgba, width=2)
    d.line((c - radius + 18, c + 20, c + radius - 18, c + 20), fill=ink_rgba, width=2)

    f_sm = FONTS["sans_b"](max(13, int(radius * 0.145)))
    f_md = FONTS["sans_b"](max(15, int(radius * 0.17)))

    for txt, y_off, font in [
        (top_text, -radius // 2 - 4, f_sm),
        (center_text, 0, f_md),
        (bottom_text, radius // 2 + 2, f_sm),
    ]:
        bbox = d.textbbox((0, 0), txt, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        d.text((c - tw // 2, c + y_off - th // 2), txt, fill=ink_rgba, font=font)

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
    """Draw a distressed SRO oval rubber seal."""
    if tilt_deg is None:
        tilt_deg = float(RNG.uniform(-6.0, 8.0))
    w, h = rx * 2 + 44, ry * 2 + 44
    stamp = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(stamp)
    ox, oy = w // 2, h // 2

    d.ellipse((ox - rx, oy - ry, ox + rx, oy + ry), outline=ink_rgba, width=4)
    d.ellipse((ox - rx + 9, oy - ry + 9, ox + rx - 9, oy + ry - 9), outline=ink_rgba, width=2)
    d.line((ox - rx + 20, oy - 18, ox + rx - 20, oy - 18), fill=ink_rgba, width=2)
    d.line((ox - rx + 20, oy + 18, ox + rx - 20, oy + 18), fill=ink_rgba, width=2)

    f_sm = FONTS["sans_b"](14)
    f_md = FONTS["sans_b"](17)
    for txt, dy, font in [(top_text, -ry // 2, f_sm), (center_text, 0, f_md), (bottom_text, ry // 2, f_sm)]:
        bbox = d.textbbox((0, 0), txt, font=font)
        d.text((ox - (bbox[2] - bbox[0]) // 2, oy + dy - (bbox[3] - bbox[1]) // 2), txt, fill=ink_rgba, font=font)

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
    """Draw a distressed rectangular endorsement / CERTIFIED TRUE COPY stamp."""
    if tilt_deg is None:
        tilt_deg = float(RNG.uniform(-5.5, 6.5))
    stamp = Image.new("RGBA", (w + 48, h + 48), (0, 0, 0, 0))
    d = ImageDraw.Draw(stamp)
    ox, oy = 24, 24
    d.rectangle((ox, oy, ox + w, oy + h), outline=ink_rgba, width=3)
    d.rectangle((ox + 5, oy + 5, ox + w - 5, oy + h - 5), outline=ink_rgba, width=1)
    f = FONTS["mono_b"](font_size)
    cur_y = oy + 13
    for line in lines:
        d.text((ox + 13, cur_y), line, fill=ink_rgba, font=f)
        cur_y += font_size + 7

    stamp = _distress_stamp_alpha(stamp, drop_rate=0.22)
    stamp = stamp.rotate(tilt_deg, resample=Image.BICUBIC)
    out = base.convert("RGBA")
    out.alpha_composite(stamp, (x - 24, y - 24))
    return out.convert("RGB")


# ---------------------------------------------------------------------------
# Module 2: Jagged, Imperfect Human Handwriting Engine & Typewriter Text
# ---------------------------------------------------------------------------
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
    Render human-like jagged ballpoint handwriting character-by-character with
    baseline tremor (+-1.2 to 2.2px), per-char rotation (+-2 to 4 deg),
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
    wrap_limit = int(max_width * 0.86)
    words = text.split(" ")
    lines: List[str] = []
    cur = ""
    for w in words:
        cand = f"{cur} {w}".strip()
        if tmp_d.textbbox((0, 0), cand, font=font)[2] <= wrap_limit:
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
                    underline_spans.append((sx1, sx2, sy_mid + font_size + 4))
                elif kind == "strike":
                    strike_spans.append((sx1, sx2, sy_mid, extra))

        cur_y += font_size + line_spacing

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
        od.text((sx1 + 2, sy_top - font_size + 3), corr_word, fill=(176, 26, 36, 235), font=corr_font)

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
# Module 1: Authentic India Non-Judicial Stamp Paper Header Block
# ---------------------------------------------------------------------------
def draw_non_judicial_stamp_header(base: Image.Image, cfg: Dict) -> Image.Image:
    """
    Draw a detailed India Non-Judicial Stamp Paper top header (~620px tall) with:
    - Engraved guilloche sinusoidal border (greenish-teal for 1989/1994, reddish-ochre for 2018)
    - Central Ashoka Lion Capital emblem seal + Dharma Chakra
    - INDIA NON JUDICIAL / TAMIL NADU / Denomination banner + Serial No.
    - Diagonal Stamp Vendor Endorsement in upper margin
    """
    out = base.convert("RGBA")
    d = ImageDraw.Draw(out)

    is_modern = cfg["year"] >= 2010
    if is_modern:
        # Reddish-ochre / maroon Rs. 500 stamp palette
        primary = (138, 42, 34, 235)
        accent = (176, 76, 52, 185)
        bg_tint = (242, 224, 212, 195)
    else:
        # Classic greenish-teal Rs. 100 stamp palette
        primary = (22, 86, 68, 235)
        accent = (48, 124, 98, 185)
        bg_tint = (222, 234, 221, 195)

    x0, y0, x1, y1 = 80, 62, PAGE_W - 80, 565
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
    for mcx in (x0 + 165, x1 - 165):
        mcy = y0 + 190
        d.ellipse((mcx - 74, mcy - 74, mcx + 74, mcy + 74), outline=primary, width=4, fill=(246, 242, 232, 220))
        d.ellipse((mcx - 62, mcy - 62, mcx + 62, mcy + 62), outline=accent, width=2)
        t1 = f"Rs.{denom}"
        b1 = d.textbbox((0, 0), t1, font=FONTS["serif_b"](32))
        d.text((mcx - (b1[2] - b1[0]) // 2, mcy - 22), t1, fill=primary, font=FONTS["serif_b"](32))
        t2 = "RUPEES"
        b2 = d.textbbox((0, 0), t2, font=FONTS["sans_b"](13))
        d.text((mcx - (b2[2] - b2[0]) // 2, mcy + 20), t2, fill=primary, font=FONTS["sans_b"](13))

    # Central Ashoka Lion Capital Seal Emblem
    ecx, ecy = PAGE_W // 2, y0 + 148
    d.ellipse((ecx - 72, ecy - 78, ecx + 72, ecy + 78), outline=primary, width=3, fill=(248, 244, 234, 225))
    # Stylized three-crowned Lion Capital silhouette + abacus + wheel
    d.polygon([(ecx - 30, ecy + 14), (ecx - 22, ecy - 44), (ecx - 8, ecy - 54), (ecx + 8, ecy - 54),
               (ecx + 22, ecy - 44), (ecx + 30, ecy + 14)], fill=primary)
    d.ellipse((ecx - 13, ecy - 56, ecx + 13, ecy - 30), fill=primary)
    d.ellipse((ecx - 28, ecy - 42, ecx - 8, ecy - 18), fill=primary)
    d.ellipse((ecx + 8, ecy - 42, ecx + 28, ecy - 18), fill=primary)
    # Abacus & Dharma Chakra wheel
    d.rectangle((ecx - 36, ecy + 14, ecx + 36, ecy + 34), outline=primary, width=2, fill=(248, 244, 234, 255))
    d.ellipse((ecx - 9, ecy + 15, ecx + 9, ecy + 33), outline=primary, width=2)
    for sp in range(0, 360, 45):
        sr = math.radians(sp)
        d.line((ecx, ecy + 24, ecx + 8 * math.cos(sr), ecy + 24 + 8 * math.sin(sr)), fill=primary, width=1)
    # Pedestal + Satyameva Jayate
    d.rectangle((ecx - 42, ecy + 34, ecx + 42, ecy + 46), fill=primary)
    sj = "SATYAMEVA JAYATE"
    bsj = d.textbbox((0, 0), sj, font=FONTS["sans_b"](11))
    d.text((ecx - (bsj[2] - bsj[0]) // 2, ecy + 52), sj, fill=primary, font=FONTS["sans_b"](11))

    # Main Engraved Titles
    hdr1 = "INDIA NON JUDICIAL"
    bh1 = d.textbbox((0, 0), hdr1, font=FONTS["serif_b"](40))
    d.text((ecx - (bh1[2] - bh1[0]) // 2, y0 + 242), hdr1, fill=primary, font=FONTS["serif_b"](40))

    hdr2 = "GOVERNMENT OF TAMIL NADU"
    bh2 = d.textbbox((0, 0), hdr2, font=FONTS["serif_b"](25))
    d.text((ecx - (bh2[2] - bh2[0]) // 2, y0 + 294), hdr2, fill=primary, font=FONTS["serif_b"](25))

    hdr3 = cfg["stamp_words"]
    bh3 = d.textbbox((0, 0), hdr3, font=FONTS["serif_b"](24))
    d.rectangle((ecx - 270, y0 + 334, ecx + 270, y0 + 378), outline=primary, width=2, fill=(248, 245, 236, 235))
    d.text((ecx - (bh3[2] - bh3[0]) // 2, y0 + 342), hdr3, fill=primary, font=FONTS["serif_b"](24))

    # Serial Number & Treasury Stamp Line
    d.text((x0 + 115, y1 - 78), f"SERIAL NO.: {cfg['stamp_serial']}", fill=(155, 26, 26, 240), font=FONTS["mono_b"](23))
    d.text((x0 + 630, y1 - 76), f"TREASURY: {cfg['treasury']} ({cfg['stamp_date']})", fill=(35, 42, 48, 230), font=FONTS["mono"](18))

    out = out.convert("RGB")

    # Diagonal Stamp Vendor Endorsement in right-margin of Stamp Paper
    out = draw_rect_stamp(
        out, 835, 392, 470, 122,
        [
            f"STAMP VENDOR ENDORSEMENT ({cfg['stamp_date']})",
            f"Vendor: {cfg['stamp_vendor']} | Lic: {cfg['vendor_lic']}",
            f"Sl.No: {cfg['vendor_sl']} | Value: Rs. {denom}/-",
            f"Sold to: {cfg['vendee_name']}",
        ],
        ink_rgba=(42, 36, 132, 195),
        tilt_deg=-4.5,
        font_size=13,
    )
    return out


# ---------------------------------------------------------------------------
# Table & PDF Helpers
# ---------------------------------------------------------------------------
def draw_table(
    draw: ImageDraw.ImageDraw,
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
    """Render a wrapped grid table onto aged paper and return bottom Y."""
    def wrap_cell(txt: str, width: int, font: ImageFont.FreeTypeFont) -> List[str]:
        out = []
        for para in str(txt).split("\n"):
            words = para.split(" ")
            cur = ""
            for w in words:
                cand = f"{cur} {w}".strip()
                if draw.textbbox((0, 0), cand, font=font)[2] <= width - 2 * pad_x:
                    cur = cand
                else:
                    if cur:
                        out.append(cur)
                    cur = w
            out.append(cur)
        return out or [""]

    cur_y = y
    if headers:
        wrapped_hdrs = [wrap_cell(h, w, font_hdr) for h, w in zip(headers, col_widths)]
        max_lines = max(len(c) for c in wrapped_hdrs)
        row_h = max_lines * 24 + 2 * pad_y
        cur_x = x
        for w, lines in zip(col_widths, wrapped_hdrs):
            draw.rectangle((cur_x, cur_y, cur_x + w, cur_y + row_h), fill=hdr_fill, outline=border_color, width=2)
            ty = cur_y + pad_y
            for ln in lines:
                draw.text((cur_x + pad_x, ty), ln, fill=text_color, font=font_hdr)
                ty += 24
            cur_x += w
        cur_y += row_h

    for row in rows:
        wrapped_cells = [wrap_cell(c, w, font_cell) for c, w in zip(row, col_widths)]
        max_lines = max(len(c) for c in wrapped_cells)
        row_h = max_lines * 23 + 2 * pad_y
        cur_x = x
        for w, lines in zip(col_widths, wrapped_cells):
            draw.rectangle((cur_x, cur_y, cur_x + w, cur_y + row_h), outline=border_color, width=2)
            ty = cur_y + pad_y
            for ln in lines:
                draw.text((cur_x + pad_x, ty), ln, fill=text_color, font=font_cell)
                ty += 23
            cur_x += w
        cur_y += row_h
    return cur_y


def draw_wrapped_text(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    font: ImageFont.FreeTypeFont,
    max_width: int,
    fill: Tuple[int, int, int] = (24, 24, 28),
    line_spacing: int = 8,
) -> int:
    words = text.split(" ")
    lines, cur = [], ""
    for w in words:
        cand = f"{cur} {w}".strip()
        if draw.textbbox((0, 0), cand, font=font)[2] <= max_width:
            cur = cand
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    for line in lines:
        draw.text((x, y), line, fill=fill, font=font)
        bbox = draw.textbbox((0, 0), line, font=font)
        y += (bbox[3] - bbox[1]) + line_spacing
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
    """Generate a realistic 2-page scanned Tamil Nadu Sale Deed PDF."""
    is_legacy = cfg["year"] < 2000
    paper_rgb = (233, 224, 202) if is_legacy else (242, 237, 224)
    ink = (26, 26, 30)

    # --- PAGE 1: Non-Judicial Stamp Paper + Recitals ---
    p1 = create_aged_paper(PAGE_W, PAGE_H, base_rgb=paper_rgb, mottle_strength=10.0 if is_legacy else 6.0)
    p1 = draw_non_judicial_stamp_header(p1, cfg)
    d1 = ImageDraw.Draw(p1)

    # Traditional Tamil Nadu green/red document margin line
    d1.line((150, 585, 150, PAGE_H - 95), fill=(138, 62, 58), width=2)

    y = 605
    title_font = FONTS["type_b"](28) if is_legacy else FONTS["serif_b"](32)
    d1.text((465, y), "DEED OF ABSOLUTE SALE", fill=ink, font=title_font)
    d1.line((460, y + 36, 915, y + 36), fill=ink, width=2)
    y += 58

    meta_line = f"Document No. {cfg['doc_no']}  |  {cfg['sro']}  |  Dated: {cfg['reg_date']}"
    if is_legacy:
        p1, y = draw_typewriter_text(p1, 175, y, meta_line, font_size=19, max_width=1140, bold=True, seed_offset=1)
    else:
        d1.text((175, y), meta_line, fill=(32, 36, 56), font=FONTS["mono_b"](20))
        y += 34
    y += 18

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
            p1, y = draw_typewriter_text(p1, 175, y, para, font_size=19, max_width=1135, line_spacing=11, bold=is_bold, seed_offset=10 + idx * 7)
            y += 18
        else:
            d1 = ImageDraw.Draw(p1)
            f = FONTS["serif_b"](22) if is_bold else FONTS["serif"](22)
            y = draw_wrapped_text(d1, 175, y, para, f, 1135, ink, 10) + 20

    # Vendor handwritten signature + SRO presentation stamp
    p1, _ = draw_realistic_handwriting(
        p1, 830, PAGE_H - 220, f"Vendor: {cfg['vendor_name']}",
        font_size=24, ink_rgb=(20, 42, 130), max_width=450, seed_offset=200 + cfg["year"]
    )
    p1 = draw_oval_sro_seal(
        p1, 275, PAGE_H - 210, 108, 66,
        top_text=cfg["sro"].upper(),
        center_text=f"PRESENTED {cfg['reg_date']}",
        bottom_text=f"DOC {cfg['doc_no']}",
        ink_rgba=(128, 28, 42, 185),
    )
    d1 = ImageDraw.Draw(p1)
    d1.text((1130, PAGE_H - 115), "Page 1 of 2", fill=(70, 68, 64), font=FONTS["mono"](17))

    p1 = apply_scan_effects(
        p1,
        angle_deg=cfg.get("skew1", -0.85),
        paper_rgb=paper_rgb,
        noise_std=4.2 if is_legacy else 2.8,
        fold_horizontal=(0.34, 0.68),
        fold_vertical=(0.50,) if is_legacy else (),
        punch_holes=True,
        staple_rust=is_legacy,
    )
    if save_p1_preview is not None:
        save_p1_preview.parent.mkdir(parents=True, exist_ok=True)
        p1.save(save_p1_preview, format="PNG")

    # --- PAGE 2: Property Schedule, Witnesses, Thumbprint & SRO Endorsement ---
    p2 = create_aged_paper(PAGE_W, PAGE_H, base_rgb=paper_rgb, mottle_strength=10.0 if is_legacy else 6.0)
    d2 = ImageDraw.Draw(p2)
    d2.line((150, 90, 150, PAGE_H - 95), fill=(138, 62, 58), width=2)

    y = 108
    d2.text((465, y), "SCHEDULE OF PROPERTY", fill=ink, font=title_font)
    d2.line((460, y + 36, 915, y + 36), fill=ink, width=2)
    y += 62

    sched_rows = [
        ["Registration District / Sub-District", f"{cfg['reg_district']} / {cfg['sro']}"],
        ["Revenue District / Taluk / Village", f"{cfg['district']} / {cfg['taluk']} / {cfg['village']}"],
        ["Survey / Sub-Division Number", cfg["survey_label"]],
        ["Land Classification", cfg["classification"]],
        ["Total Extent", f"{cfg['extent_acres']:.2f} Acres ({cfg['extent_hectares']:.3f} Hectares)"],
        ["Patta Reference (at execution)", cfg["prior_patta"]],
        ["North Boundary", cfg["boundaries"]["north"]],
        ["South Boundary", cfg["boundaries"]["south"]],
        ["East Boundary", cfg["boundaries"]["east"]],
        ["West Boundary", cfg["boundaries"]["west"]],
    ]
    cell_font = FONTS["type"](18) if is_legacy else FONTS["serif"](20)
    hdr_font = FONTS["type_b"](18) if is_legacy else FONTS["serif_b"](20)
    y = draw_table(d2, 175, y, [405, 735], ["Particulars", "Property Schedule Description"], sched_rows, hdr_font, cell_font) + 38

    d2.text((175, y), "WITNESSES TO EXECUTION:", fill=ink, font=hdr_font)
    y += 38
    p2, y1_end = draw_realistic_handwriting(p2, 195, y, f"1. {cfg['witness_1']}", font_size=21, ink_rgb=(24, 42, 118), max_width=620, seed_offset=301 + cfg["year"])
    p2, y2_end = draw_realistic_handwriting(p2, 195, y1_end + 8, f"2. {cfg['witness_2']}", font_size=21, ink_rgb=(24, 42, 118), max_width=620, seed_offset=302 + cfg["year"])
    p2, _ = draw_realistic_handwriting(p2, 870, y + 6, f"Sd/- {cfg['vendor_name']}", font_size=24, ink_rgb=(20, 38, 125), max_width=420, seed_offset=303 + cfg["year"])
    d2 = ImageDraw.Draw(p2)
    d2.text((880, y + 52), "(Executant / Vendor)", fill=ink, font=FONTS["serif"](18))
    y = max(y2_end, y + 88) + 28

    # Ink-smudged thumbprint box + Fee Receipt + SRO Registration Endorsement
    d2.rectangle((175, y, 360, y + 170), outline=(65, 62, 58), width=2)
    p2 = draw_thumbprint_smudge(p2, 268, y + 72, seed=cfg["year"])
    d2 = ImageDraw.Draw(p2)
    d2.text((196, y + 142), "LTI of Vendor", fill=ink, font=FONTS["sans"](16))

    p2 = draw_rect_stamp(
        p2, 415, y + 5, 795, 162,
        [
            f"REGISTERED AS DOC NO. {cfg['doc_no']} (BOOK 1)",
            f"VOL: {cfg['vol_no']} | PAGES: {cfg['pages']} | DATE: {cfg['reg_date']}",
            f"REG FEE RECEIPT: {cfg['fee_receipt']} | PAID & VERIFIED",
            f"SUB-REGISTRAR, {cfg['sro'].upper()}",
        ],
        ink_rgba=(28, 48, 138, 195),
        tilt_deg=-2.4,
        font_size=15,
    )
    p2 = draw_oval_sro_seal(
        p2, 1110, y + 235, 115, 70,
        top_text=cfg["sro"].upper(),
        center_text="SUB-REGISTRAR",
        bottom_text=f"YEAR {cfg['year']}",
        ink_rgba=(135, 28, 36, 190),
    )
    d2 = ImageDraw.Draw(p2)
    d2.text((1130, PAGE_H - 115), "Page 2 of 2", fill=(70, 68, 64), font=FONTS["mono"](17))

    p2 = apply_scan_effects(
        p2,
        angle_deg=cfg.get("skew2", 0.70),
        paper_rgb=paper_rgb,
        noise_std=4.2 if is_legacy else 2.8,
        fold_horizontal=(0.34, 0.68),
        fold_vertical=(0.50,) if is_legacy else (),
        punch_holes=True,
        staple_rust=False,
    )
    images_to_pdf([p1, p2], out_pdf)


def build_patta_chitta_pdf(out_pdf: Path, cfg: Dict) -> None:
    """Generate a realistic scanned Tamil Nadu Taluk Patta / Chitta Extract PDF."""
    paper_rgb = (242, 238, 228)
    img = create_aged_paper(PAGE_W, PAGE_H, base_rgb=paper_rgb, mottle_strength=5.5, fiber_strength=3.2)
    d = ImageDraw.Draw(img)
    ink = (20, 24, 30)

    d.rectangle((68, 68, PAGE_W - 68, PAGE_H - 78), outline=(45, 55, 72), width=3)
    d.rectangle((68, 68, PAGE_W - 68, 225), fill=(224, 230, 236), outline=(45, 55, 72), width=3)

    d.text((370, 90), "GOVERNMENT OF TAMIL NADU — REVENUE DEPARTMENT", fill=(22, 42, 86), font=FONTS["sans_b"](25))
    d.text((345, 130), "EXTRACT OF PERMANENT LAND REGISTER (PATTA / CHITTA)", fill=ink, font=FONTS["sans_b"](23))
    d.text((425, 172), f"Form 10(1)  |  Generated Date: {cfg['issue_date']}  |  Ref: {cfg['ref_no']}", fill=(55, 65, 80), font=FONTS["mono"](18))

    y = 258
    meta_rows = [
        ["District", cfg["district"], "Taluk", cfg["taluk"]],
        ["Revenue Village", cfg["village"], "Patta No.", cfg["patta_no"]],
        ["Survey Reference Type", cfg["survey_type"], "Mutation Status", cfg["mutation_status"]],
    ]
    y = draw_table(d, 95, y, [270, 335, 250, 355], None, meta_rows, FONTS["sans_b"](19), FONTS["sans"](19), hdr_fill=(226, 224, 214)) + 34

    d.text((95, y), "1. REGISTERED PATTADAR / LANDHOLDER DETAILS", fill=(22, 42, 86), font=FONTS["sans_b"](22))
    y += 34
    y = draw_table(
        d, 95, y, [95, 390, 340, 385],
        ["Sl.", "Pattadar Name", "Father / Spouse Name", "Revenue Remarks"],
        cfg["pattadars"], FONTS["sans_b"](18), FONTS["sans"](18), hdr_fill=(226, 228, 232)
    ) + 38

    d.text((95, y), "2. SURVEY NUMBER & EXTENT SCHEDULE", fill=(22, 42, 86), font=FONTS["sans_b"](22))
    y += 34
    y = draw_table(
        d, 95, y, [210, 220, 220, 180, 180, 200],
        ["Survey No.", "Sub-Div / Old Ref", "Classification", "Hectares (Ha)", "Acres", "Kist / Tax (Rs.)"],
        cfg["land_rows"], FONTS["sans_b"](17), FONTS["mono"](18), hdr_fill=(226, 228, 232)
    ) + 38

    if cfg.get("notes"):
        d.rectangle((95, y, PAGE_W - 95, y + 115), fill=(246, 240, 220), outline=(140, 110, 45), width=2)
        d.text((115, y + 16), "REVENUE OFFICE / SYSTEM OBSERVATION:", fill=(120, 75, 10), font=FONTS["sans_b"](18))
        draw_wrapped_text(d, 115, y + 48, cfg["notes"], FONTS["mono"](17), 1170, (40, 35, 20), 6)

    # QR Code mock + Digital Verification Box
    qr_x, qr_y = 105, PAGE_H - 340
    d.rectangle((qr_x, qr_y, qr_x + 170, qr_y + 170), outline=ink, width=2)
    cell = 10
    for r in range(15):
        for col in range(15):
            if (r < 4 and col < 4) or (r < 4 and col > 10) or (r > 10 and col < 4) or RNG.random() > 0.52:
                d.rectangle((qr_x + 10 + col * cell, qr_y + 10 + r * cell, qr_x + 10 + (col + 1) * cell - 1, qr_y + 10 + (r + 1) * cell - 1), fill=ink)
    d.text((qr_x, qr_y + 180), "TN e-Services Verify", fill=(60, 60, 60), font=FONTS["mono"](14))

    d.rectangle((830, qr_y + 10, PAGE_W - 105, qr_y + 175), outline=(45, 95, 55), width=2)
    d.text((850, qr_y + 25), "DIGITALLY VERIFIED / TALUK RECORD", fill=(35, 95, 45), font=FONTS["sans_b"](17))
    d.text((850, qr_y + 62), f"Zonal Deputy Tahsildar, {cfg['taluk']}", fill=ink, font=FONTS["sans"](18))
    d.text((850, qr_y + 94), f"Signed On: {cfg['issue_date']}", fill=ink, font=FONTS["mono"](17))
    d.text((850, qr_y + 126), "Note: Patta is a revenue record only.", fill=(80, 80, 85), font=FONTS["sans"](15))

    img = draw_circular_stamp(
        img, 670, PAGE_H - 250, 88,
        top_text=f"TALUK OFFICE {cfg['taluk'].upper()}",
        center_text="TAHSILDAR SEAL",
        bottom_text=cfg["district"].upper(),
        ink_rgba=(32, 65, 145, 190),
    )
    img = draw_rect_stamp(
        img, 315, PAGE_H - 285, 250, 72,
        ["CERTIFIED TRUE COPY", f"TALUK: {cfg['taluk'].upper()}"],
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
    )
    images_to_pdf([img], out_pdf)


def build_vao_adangal_png(out_png: Path, cfg: Dict) -> None:
    """Generate a scanned VAO Adangal register PNG with jagged human handwriting & distressed seal."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    paper_rgb = (234, 226, 204)  # Aged VAO ledger paper
    img = create_aged_paper(PAGE_W, PAGE_H, base_rgb=paper_rgb, mottle_strength=9.5, fiber_strength=4.5)
    d = ImageDraw.Draw(img)
    ink = (25, 25, 30)

    d.rectangle((62, 65, PAGE_W - 60, PAGE_H - 70), outline=(70, 55, 40), width=3)
    d.text((310, 95), "VILLAGE ACCOUNT NO. 2 — ADANGAL EXTRACT (VAO REGISTER)", fill=ink, font=FONTS["serif_b"](25))
    d.text((385, 138), f"District: {cfg['district']}  |  Taluk: {cfg['taluk']}  |  Village: {cfg['village']}", fill=ink, font=FONTS["serif"](20))
    d.text((455, 172), f"Fasli Year: {cfg['fasli']}  |  Extract Date: {cfg['extract_date']}", fill=(60, 55, 50), font=FONTS["mono"](18))
    d.line((75, 210, PAGE_W - 75, 210), fill=(70, 55, 40), width=2)

    y = 240
    y = draw_table(
        d, 85, y, [135, 135, 195, 150, 210],
        ["Survey No.", "Patta No.", "Registered Pattadar", "Extent (Ac)", "Crop / Land Use"],
        cfg["rows"], FONTS["sans_b"](16), FONTS["mono"](16), hdr_fill=(222, 214, 192),
    ) + 34

    y = draw_table(
        d, 85, y, [270, 555],
        ["Register Field", "VAO Ledger Entry"],
        cfg["ledger_details"], FONTS["sans_b"](17), FONTS["sans"](17), hdr_fill=(222, 214, 192),
    ) + 46

    # Red margin vertical rule + handwritten VAO annotations
    blue_pen = (18, 42, 138)
    red_pen = (165, 24, 34)
    d.line((932, 240, 932, 910), fill=red_pen, width=3)

    img, _ = draw_realistic_handwriting(
        img, 950, 246, "VAO FIELD NOTE:",
        font_size=22, ink_rgb=red_pen, max_width=355, seed_offset=11, line_slant_deg=-0.5
    )

    my = 298
    for idx, line in enumerate(cfg["margin_note_lines"]):
        img, my = draw_realistic_handwriting(
            img, 952, my, line,
            font_size=20, ink_rgb=blue_pen, max_width=355, line_spacing=10,
            seed_offset=20 + idx * 13,
            double_underline_phrases=["ABSENT", "Patta 814!"],
            line_slant_deg=-0.35,
        )
        my += 14

    # Bottom handwritten inspection & kist endorsement box
    d = ImageDraw.Draw(img)
    d.rectangle((85, y, 912, y + 405), outline=blue_pen, width=2)
    img, _ = draw_realistic_handwriting(
        img, 102, y + 18, "VAO Inspection & Kist Endorsement (Handwritten):",
        font_size=22, ink_rgb=red_pen, max_width=780, seed_offset=55
    )
    d = ImageDraw.Draw(img)
    d.line((102, y + 54, 650, y + 54), fill=red_pen, width=2)

    by = y + 78
    for idx, line in enumerate(cfg["bottom_note_lines"]):
        sr = ("2011", "2012") if idx == 0 else None
        img, by = draw_realistic_handwriting(
            img, 104, by, line,
            font_size=22, ink_rgb=blue_pen, max_width=780, line_spacing=12,
            seed_offset=80 + idx * 17,
            double_underline_phrases=["Rs. 420/-", "oral family split"],
            strike_replace=sr,
            line_slant_deg=0.3,
        )
        by += 16

    # Jagged VAO signature + distressed VAO round seal + Certified True Copy stamp
    img, _ = draw_realistic_handwriting(
        img, 960, y + 255, f"Sd/- {cfg['vao_name']}",
        font_size=25, ink_rgb=blue_pen, max_width=360, seed_offset=99, line_slant_deg=-1.8
    )
    d = ImageDraw.Draw(img)
    d.text((952, y + 300), "Village Administrative Officer", fill=ink, font=FONTS["sans"](17))
    d.text((952, y + 328), f"{cfg['village']} Village", fill=ink, font=FONTS["sans"](17))

    img = draw_circular_stamp(
        img, 1110, y + 145, 86,
        top_text="VAO SEAL",
        center_text=cfg["village"].upper(),
        bottom_text=cfg["taluk"].upper(),
        ink_rgba=(28, 48, 138, 190),
    )
    img = draw_rect_stamp(
        img, 105, y + 435, 315, 74,
        ["CERTIFIED TRUE COPY", f"VAO, {cfg['village'].upper()}"],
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
    )
    img.save(out_png, format="PNG")


def build_ec_pdf(out_pdf: Path, cfg: Dict) -> None:
    """Generate a scanned Sub-Registrar Encumbrance Certificate (EC / Villangam) PDF."""
    paper_rgb = (242, 239, 230)
    img = create_aged_paper(PAGE_W, PAGE_H, base_rgb=paper_rgb, mottle_strength=5.8, fiber_strength=3.2)
    d = ImageDraw.Draw(img)
    ink = (20, 24, 30)

    d.rectangle((66, 66, PAGE_W - 66, PAGE_H - 74), outline=(45, 55, 70), width=3)
    d.rectangle((66, 66, PAGE_W - 66, 215), fill=(224, 229, 236), outline=(45, 55, 70), width=3)

    d.text((310, 86), "REGISTRATION DEPARTMENT — GOVERNMENT OF TAMIL NADU", fill=(20, 40, 85), font=FONTS["sans_b"](24))
    d.text((340, 125), "CERTIFICATE OF ENCUMBRANCE ON PROPERTY (FORM NO. 15)", fill=ink, font=FONTS["sans_b"](21))
    d.text((365, 166), f"SRO: {cfg['sro']}  |  Certificate No: {cfg['cert_no']}  |  Dated: {cfg['issue_date']}", fill=(55, 65, 80), font=FONTS["mono"](18))

    y = 240
    hdr_rows = [
        ["Search Period", cfg["period"], "Village & Taluk", f"{cfg['village']}, {cfg['taluk']}"],
        ["Survey / Sub-Div No.", cfg["survey_no"], "Extent Searched", cfg["extent"]],
        ["Total Entries Found", str(len(cfg["entries"])), "Applicant", cfg["applicant"]],
    ]
    y = draw_table(d, 88, y, [240, 380, 230, 375], None, hdr_rows, FONTS["sans_b"](17), FONTS["sans"](17), hdr_fill=(226, 224, 216)) + 30

    d.text((88, y), "INDEX OF REGISTERED TRANSACTIONS / ENCUMBRANCES:", fill=(20, 40, 85), font=FONTS["sans_b"](20))
    y += 32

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
        d, 88, y, [55, 160, 165, 200, 215, 165, 265],
        ["Sl", "Doc No & Date", "Nature", "Executant(s)", "Claimant(s)", "Vol / Value", "Property & Status"],
        ec_rows, FONTS["sans_b"](15), FONTS["mono"](15), hdr_fill=(224, 228, 232), pad_x=8, pad_y=10,
    ) + 35

    d.rectangle((88, y, PAGE_W - 88, y + 140), fill=(246, 241, 226), outline=(110, 95, 70), width=2)
    d.text((108, y + 15), "CERTIFICATE SUMMARY & SEARCH DECLARATION:", fill=ink, font=FONTS["sans_b"](18))
    draw_wrapped_text(d, 108, y + 48, cfg["summary_note"], FONTS["sans"](18), 1185, ink, 7)

    img = draw_rect_stamp(
        img, 105, PAGE_H - 255, 560, 118,
        [
            f"SUB-REGISTRAR OFFICE: {cfg['sro'].upper()}",
            f"EC PERIOD: {cfg['period']}",
            f"ENTRIES CERTIFIED: {len(cfg['entries'])}",
        ],
        ink_rgba=(30, 55, 140, 190),
    )
    img = draw_oval_sro_seal(
        img, 1110, PAGE_H - 205, 112, 68,
        top_text=cfg["sro"].upper(),
        center_text="ENCUMBRANCE",
        bottom_text="CERTIFIED",
        ink_rgba=(135, 28, 35, 188),
    )
    img = apply_scan_effects(
        img,
        angle_deg=cfg.get("skew", -0.60),
        paper_rgb=paper_rgb,
        noise_std=3.0,
        fold_horizontal=(0.50,),
        punch_holes=True,
    )
    images_to_pdf([img], out_pdf)


def build_fmb_sketch_png(out_png: Path, cfg: Dict) -> None:
    """Render sharp vector FMB geometry onto toned survey paper with hand-lettered notes & distressed seal."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    survey_bg = "#F1EAD7"
    fig, ax = plt.subplots(figsize=(10.5, 8.2), dpi=170)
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

    for lx, ly, txt, rot in cfg["edge_labels"]:
        ax.text(lx, ly, txt, fontsize=10.5, fontweight="bold", color="#111827", ha="center", va="center", rotation=rot,
                bbox=dict(boxstyle="round,pad=0.22", facecolor=survey_bg, edgecolor="none", alpha=0.88))

    cx, cy = cfg["center_pos"]
    ax.text(cx, cy, cfg["center_label"], fontsize=13, fontweight="bold", color="#111827", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#FAF7EE", edgecolor="#374151", linewidth=1.3))

    for nx, ny, ntxt, is_conflict in cfg["neighbors"]:
        edge_col = "#B91C1C" if is_conflict else "#4B5563"
        bg_col = "#FEE2E2" if is_conflict else "#F5F1E6"
        txt_col = "#991B1B" if is_conflict else "#1F2937"
        ax.text(nx, ny, ntxt, fontsize=11, fontweight="bold", color=txt_col, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.35", facecolor=bg_col, edgecolor=edge_col, linewidth=1.2))

    ax.annotate("N", xy=(9.3, 8.7), xytext=(9.3, 7.3),
                arrowprops=dict(facecolor="#111827", width=2.5, headwidth=10),
                fontsize=14, fontweight="bold", ha="center", va="bottom", color="#111827")

    ax.set_title(
        f"FIELD MEASUREMENT BOOK (FMB) SKETCH — {cfg['title']}\n"
        f"District: {cfg['district']}  |  Taluk: {cfg['taluk']}  |  Village: {cfg['village']}  |  Scale: 1:1000 (Metric Links)",
        fontsize=12, fontweight="bold", pad=14, color="#111827"
    )
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 9.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(1.8)
        spine.set_color("#374151")

    ax.legend(loc="lower left", frameon=True, facecolor="#FAF7EE", edgecolor="#9CA3AF", fontsize=9.5)
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="PNG", dpi=170)
    plt.close(fig)
    buf.seek(0)

    im = Image.open(buf).convert("RGB")
    # Hand-lettered surveyor link annotation in bottom-right margin
    if cfg.get("surveyor_hand_note"):
        im, _ = draw_realistic_handwriting(
            im, 1080, im.height - 270, cfg["surveyor_hand_note"],
            font_size=18, ink_rgb=(20, 44, 138), max_width=560, seed_offset=410, line_slant_deg=-0.8
        )

    im = draw_circular_stamp(
        im, im.width - 185, im.height - 150, 74,
        top_text="TALUK SURVEY",
        center_text="FMB EXTRACT",
        bottom_text=cfg["taluk"].upper(),
        ink_rgba=(28, 54, 138, 190),
    )
    im = draw_rect_stamp(
        im, 95, 118, 255, 68,
        ["CERTIFIED FMB COPY", f"TALUK: {cfg['taluk'].upper()}"],
        ink_rgba=(132, 28, 36, 175),
        font_size=13,
    )
    im = apply_scan_effects(
        im,
        angle_deg=0.60,
        paper_rgb=(241, 234, 215),
        noise_std=3.4,
        fold_horizontal=(0.50,),
        fold_vertical=(0.50,),
        punch_holes=False,
    )
    im.save(out_png, format="PNG")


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
            "stamp_serial": "AA 482910",
            "treasury": "Tambaram Sub-Treasury",
            "stamp_date": "11-07-1994",
            "stamp_vendor": "S. Natarajan",
            "vendor_lic": "42/TBM/1988",
            "vendor_sl": "1844/94",
            "doc_no": "1482/1994",
            "fee_receipt": "TBM/94/08921",
            "sro": "SRO Tambaram",
            "reg_date": "14-07-1994",
            "reg_date_words": "Fourteenth day of July, One Thousand Nine Hundred and Ninety-Four",
            "vendor_name": "M. Loganathan",
            "vendor_relation": "S/o Late V. Marimuthu, aged 52 years",
            "vendor_address": "No. 14, East Mada Street, Selaiyur, Chennai - 600073",
            "vendee_name": "K. Subramanian",
            "vendee_relation": "S/o Krishnamoorthy Iyer, aged 44 years",
            "vendee_address": "No. 28, Bharathi Nagar, Madambakkam, Tambaram - 600126",
            "district": "Chengalpattu",
            "reg_district": "Chennai South",
            "taluk": "Tambaram",
            "village": "Madambakkam",
            "prior_title": "Registered Sale Deed Doc No. 618/1976 at SRO Tambaram",
            "consideration": "1,85,000",
            "consideration_words": "Rupees One Lakh Eighty-Five Thousand Only",
            "survey_label": "Survey No. 142/3B",
            "classification": "Ryotwari Punja (Dry Agricultural Land)",
            "extent_acres": 1.40,
            "extent_hectares": 0.565,
            "prior_patta": "Patta No. 412 (Vendor's Patta)",
            "boundaries": {
                "north": "Survey No. 142/3A (Land belonging to R. Venkataraman)",
                "south": "Survey No. 142/4 (Panchayat Cart Track / Road)",
                "east": "Survey No. 143/1 (Dry land of S. Natarajan)",
                "west": "Survey No. 141/2 (Irrigation Channel & Land of P. Murugan)",
            },
            "witness_1": "R. Soundararajan, S/o Ramasamy, Selaiyur",
            "witness_2": "P. Arumugam, S/o Perumal, Madambakkam",
            "vol_no": "1492",
            "pages": "112 - 117",
            "skew1": -0.95,
            "skew2": 0.80,
        },
        save_p1_preview=DATA_DIR / "preview_stamp_deed_p1.png",
    )

    build_patta_chitta_pdf(bdir / "02_taluk_patta_chitta_2025.pdf", {
        "district": "Chengalpattu",
        "taluk": "Tambaram",
        "village": "Madambakkam",
        "patta_no": "814",
        "issue_date": "18-11-2025",
        "ref_no": "TN-PAT-2025-814-1423B",
        "survey_type": "Rural Ryotwari Survey",
        "mutation_status": "UNMUTATED (Standing in Original Pattadar Name)",
        "pattadars": [
            ["1", "K. Subramaniyan", "Krishnamoorthy", "Original Pattadar (Reported Deceased 12-03-2011; no legal heir mutation recorded)"],
        ],
        "land_rows": [
            ["142", "3B", "Punja (Dry)", "0.53.8", "1.33", "Rs. 4.80"],
        ],
        "notes": (
            "Notice: Patta No. 814 continues in the name of K. Subramaniyan (spelling variant vs Sale Deed 'K. Subramanian'). "
            "Taluk extent recorded as 1.33 Acres (0.53.8 Ha) vs 1.40 Acres recited in Doc 1482/1994."
        ),
        "skew": 0.65,
    })

    build_vao_adangal_png(bdir / "03_vao_adangal_handwritten_note.png", {
        "district": "Chengalpattu",
        "taluk": "Tambaram",
        "village": "Madambakkam",
        "fasli": "1434 (2024-2025)",
        "extract_date": "04-12-2025",
        "vao_name": "V. Muthukrishnan",
        "rows": [
            ["142/3B", "814", "K. Subramaniyan\n(Deceased)", "1.33 Ac\n(0.53.8 Ha)", "Seasonal Millets /\nFallow"],
        ],
        "ledger_details": [
            ["Kist Demand & Arrears", "Annual Kist Rs. 140/- | Pending Arrears: Rs. 420/- (Fasli 1432-1434 unpaid)"],
            ["Enjoyment / Possession", "Jointly occupied by 3 local heirs (S. Raghavan, S. Prakash, S. Kavitha)"],
            ["Registered Partition Ref.", "NONE PRODUCED IN VAO OFFICE"],
        ],
        "margin_note_lines": [
            "Pattadar K. Subramaniyan died 12/03/2011.",
            "Legal heirs = 4 (3 local + 1 daughter D. Meenakshi settled in Singapore - ABSENT).",
            "No Legal Heir mutation done in Patta 814!",
        ],
        "bottom_note_lines": [
            "Informal 2011 oral family split claimed by eldest son S. Raghavan among 3 resident heirs only.",
            "4th co-heir (D. Meenakshi) never signed consent / no regd. Partition Deed or Release Deed produced.",
            "Unpaid Kist Rs. 420/- pending for Fasli 1432-1434. Also check 2008 Coop Society loan notice.",
        ],
    })

    build_ec_pdf(bdir / "04_subregistrar_ec_1990_2026.pdf", {
        "sro": "SRO Tambaram",
        "cert_no": "EC/TBM/2026/004192",
        "issue_date": "10-04-2026",
        "period": "01-01-1990 to 31-03-2026",
        "district": "Chengalpattu",
        "taluk": "Tambaram",
        "village": "Madambakkam",
        "survey_no": "142/3B",
        "extent": "1.40 Acres (per Doc 1482/1994)",
        "applicant": "S. Raghavan (Loan Applicant)",
        "entries": [
            {
                "doc_no": "Doc 1482/1994",
                "reg_date": "14-07-1994",
                "nature": "Sale",
                "executant": "1. M. Loganathan",
                "claimant": "1. K. Subramanian",
                "vol_page": "Bk1 V1492/112",
                "value": "Rs. 1,85,000",
                "survey_extent": "S.No. 142/3B | 1.40 Acres",
                "remarks": "Mother Title Conveyance",
            },
            {
                "doc_no": "Doc 3915/2008",
                "reg_date": "22-08-2008",
                "nature": "Simple Mortgage\n(Without Possession)",
                "executant": "1. K. Subramanian",
                "claimant": "1. Tambaram Primary Agrl. Co-op Credit Society (PACCS)",
                "vol_page": "Bk1 V3104/48",
                "value": "Rs. 3,50,000",
                "survey_extent": "S.No. 142/3B | 1.40 Acres",
                "remarks": "ACTIVE - NO DISCHARGE RECEIPT REGISTERED",
            },
        ],
        "summary_note": (
            "Search for Survey No. 142/3B (01-01-1990 to 31-03-2026) reveals 2 entries. "
            "Doc No. 3915/2008 (Cooperative Society Mortgage) remains UNCANCELLED on record. "
            "No registered Partition Deed, Release Deed, or Legal Heir Conveyance exists between 1994 and 2026."
        ),
        "skew": -0.60,
    })

    build_fmb_sketch_png(bdir / "05_fmb_boundary_sketch.png", {
        "title": "SURVEY NO. 142/3B (MADAMBAKKAM VILLAGE)",
        "district": "Chengalpattu",
        "taluk": "Tambaram",
        "village": "Madambakkam",
        "poly_pts": [(2.2, 2.3), (8.0, 2.5), (8.3, 7.1), (2.5, 7.0)],
        "g_line": ((2.2, 2.3), (8.3, 7.1)),
        "offsets": [(2.5, 7.0, 5.2, 4.7), (8.0, 2.5, 5.3, 4.7)],
        "subdiv_lines": [(2.35, 4.7, 8.15, 4.8)],
        "edge_labels": [
            (5.4, 7.32, "N: 84.2 m (421 Links)", 1),
            (5.1, 2.08, "S: 85.0 m (425 Links)", 2),
            (8.55, 4.8, "E: 64.5 m", 88),
            (1.95, 4.65, "W: 63.8 m", 87),
        ],
        "center_pos": (5.25, 5.3),
        "center_label": "S.No. 142/3B\nArea: 0.53.8 Ha (1.33 Acres)\n(Informal Oral Split Line Dotted)",
        "neighbors": [
            (5.4, 8.4, "NORTH: S.No. 142/3A (R. Venkataraman)", False),
            (5.1, 1.1, "SOUTH: S.No. 142/4 (Cart Track / Road)", False),
            (9.2, 4.8, "EAST\n143/1", False),
            (1.0, 4.6, "WEST\n141/2", False),
        ],
        "surveyor_hand_note": "Chain check: 421x322 links = 0.53.8 Ha (1.33 Ac). Sub-div unapproved.",
    })

    gt_a = {
        "bundle_id": "bundle_a_unpartitioned_estate",
        "case_name": "Hero Demo Case — Unpartitioned Ancestral Estate with Deceased Pattadar & Area Drift",
        "case_type": "UNPARTITIONED_ESTATE",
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
                "notes": "Residing in Singapore; omitted from 2012 oral family split.",
            },
        ],
        "documents": [
            {
                "filename": "01_sale_deed_1994.pdf",
                "doc_type": "SALE_DEED",
                "issue_date": "1994-07-14",
                "key_claims": {"doc_no": "1482/1994", "vendee": "K. Subramanian", "survey_no": "142/3B", "extent_acres": 1.40},
            },
            {
                "filename": "02_taluk_patta_chitta_2025.pdf",
                "doc_type": "PATTA_CHITTA",
                "issue_date": "2025-11-18",
                "key_claims": {"patta_no": "814", "pattadar": "K. Subramaniyan", "survey_no": "142/3B", "extent_acres": 1.33, "mutated": False},
            },
            {
                "filename": "03_vao_adangal_handwritten_note.png",
                "doc_type": "VAO_ADANGAL",
                "issue_date": "2025-12-04",
                "key_claims": {"oral_split_year": 2012, "legal_heirs_total": 4, "absent_heirs": 1, "unpaid_kist_inr": 420},
            },
            {
                "filename": "04_subregistrar_ec_1990_2026.pdf",
                "doc_type": "ENCUMBRANCE_CERTIFICATE",
                "issue_date": "2026-04-10",
                "key_claims": {"partition_deed_found": False, "active_mortgage_doc": "3915/2008", "mortgagee": "Tambaram PACCS"},
            },
            {
                "filename": "05_fmb_boundary_sketch.png",
                "doc_type": "FMB_SKETCH",
                "issue_date": "2025-11-18",
                "key_claims": {"survey_no": "142/3B", "extent_hectares": 0.538, "extent_acres": 1.33},
            },
        ],
        "discrepancies": [
            {
                "discrepancy_id": "DISC-A-01",
                "category": "UNMUTATED_DECEASED_PATTADAR",
                "severity": "CRITICAL",
                "summary": "Taluk Patta No. 814 (2025) still stands in deceased grandfather K. Subramaniyan's name (expired 12-03-2011) with no legal heir mutation.",
                "conflicting_sources": ["02_taluk_patta_chitta_2025.pdf", "03_vao_adangal_handwritten_note.png"],
                "remediation_action": "Obtain Legal Heirship Certificate and process joint/individual Patta mutation via Tahsildar.",
            },
            {
                "discrepancy_id": "DISC-A-02",
                "category": "AREA_EXTENT_DRIFT",
                "severity": "HIGH",
                "summary": "0.07-acre area drift: 1994 Sale Deed recites 1.40 Acres, whereas 2025 Patta, VAO Adangal, and FMB sketch record 1.33 Acres (0.53.8 Ha).",
                "conflicting_sources": ["01_sale_deed_1994.pdf", "02_taluk_patta_chitta_2025.pdf", "05_fmb_boundary_sketch.png"],
                "remediation_action": "Commission Taluk Surveyor demarcation under TN Survey & Boundaries Act, 1923 and cap valuation at 1.33 Acres.",
            },
            {
                "discrepancy_id": "DISC-A-03",
                "category": "NAME_SPELLING_MISMATCH",
                "severity": "MEDIUM",
                "summary": "Pattadar name spelling mismatch: 'K. Subramanian' in 1994 Sale Deed & EC vs 'K. Subramaniyan' in 2025 Patta & VAO Adangal.",
                "conflicting_sources": ["01_sale_deed_1994.pdf", "04_subregistrar_ec_1990_2026.pdf", "02_taluk_patta_chitta_2025.pdf"],
                "remediation_action": "Submit identity/one-and-the-same affidavit and reconcile spelling during Patta mutation.",
            },
            {
                "discrepancy_id": "DISC-A-04",
                "category": "ABSENT_CO_HEIR_UNPARTITIONED",
                "severity": "CRITICAL",
                "summary": "1 absent co-heir (D. Meenakshi, Singapore) among 4 legal heirs; VAO notes an informal 2012 oral family split, while EC 1990-2026 shows no registered Partition Deed (plus an uncancelled 2008 PACCS mortgage Doc 3915/2008).",
                "conflicting_sources": ["03_vao_adangal_handwritten_note.png", "04_subregistrar_ec_1990_2026.pdf"],
                "remediation_action": "Execute registered Partition/Release Deed with all 4 legal heirs (including POA from D. Meenakshi), clear kist arrears, and register Discharge Receipt for Doc 3915/2008.",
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
        "expected_outcome": {
            "discrepancy_count": 4,
            "collateral_status": "COLLATERAL_HOLD",
            "bankability_score": 34,
            "temenos_collateral_bridge": {
                "collateralDecision": "HOLD",
                "riskGrade": "D-HOLD",
                "ltvCapPercent": 0,
                "blockingConditions": [
                    "Unmutated deceased pattadar (Patta 814)",
                    "Absent 4th co-heir / missing registered Partition Deed",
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
        "stamp_serial": "AB 119042",
        "treasury": "Sriperumbudur Sub-Treasury",
        "stamp_date": "05-05-1989",
        "stamp_vendor": "K. Arjunan",
        "vendor_lic": "19/SRP/1982",
        "vendor_sl": "712/89",
        "doc_no": "742/1989",
        "fee_receipt": "SRP/89/03104",
        "sro": "SRO Sriperumbudur",
        "reg_date": "09-05-1989",
        "reg_date_words": "Ninth day of May, One Thousand Nine Hundred and Eighty-Nine",
        "vendor_name": "P. Thirumalai",
        "vendor_relation": "S/o Periasamy, aged 48 years",
        "vendor_address": "12, Pillaiyar Koil Street, Nemili, Sriperumbudur - 602105",
        "vendee_name": "R. Balasubramanian",
        "vendee_relation": "S/o Ramalingam, aged 36 years",
        "vendee_address": "45, Gandhi Road, Sriperumbudur - 602105",
        "district": "Kancheepuram",
        "reg_district": "Chengalpattu",
        "taluk": "Sriperumbudur",
        "village": "Nemili",
        "prior_title": "Ancestral Settlement Deed Doc No. 214/1968",
        "consideration": "72,500",
        "consideration_words": "Rupees Seventy-Two Thousand Five Hundred Only",
        "survey_label": "Old Survey No. 88/2 (Pre-Resurvey)",
        "classification": "Ryotwari Punja (Dry Land)",
        "extent_acres": 0.85,
        "extent_hectares": 0.345,
        "prior_patta": "Old Patta No. 193",
        "boundaries": {
            "north": "Old Survey No. 88/1 (Patta Land belonging to Muthusamy)",
            "south": "Old Survey No. 88/3 (Panchayat Road)",
            "east": "Old Survey No. 89/1 (Land of K. Selvam)",
            "west": "Old Survey No. 87/4 (Dry Land of R. Ganesan)",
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
        "taluk": "Sriperumbudur",
        "village": "Nemili",
        "patta_no": "1192",
        "issue_date": "02-12-2025",
        "ref_no": "TN-PAT-2025-1192-1194A",
        "survey_type": "Post-Resurvey (UDR / Natham-Resurvey)",
        "mutation_status": "MUTATED (Current Owner Listed; Old Survey Cross-Ref Omitted)",
        "pattadars": [
            ["1", "R. Balasubramanian", "Ramalingam", "Sole Pattadar (No old-to-new survey correlation annexure attached)"],
        ],
        "land_rows": [
            ["119", "4A (Old Ref: Not Recorded)", "Punja (Dry)", "0.34.5", "0.85", "Rs. 3.10"],
        ],
        "notes": (
            "Note: Resurvey No. 119/4A printed without Old Survey No. correlation certificate. "
            "Verify Taluk A-Register correlation from pre-resurvey Old S.No. 88/2 prior to mortgage."
        ),
        "skew": -0.70,
    })

    build_fmb_sketch_png(bdir / "03_fmb_boundary_conflict_sketch.png", {
        "title": "RESURVEY NO. 119/4A (NEMILI VILLAGE)",
        "district": "Kancheepuram",
        "taluk": "Sriperumbudur",
        "village": "Nemili",
        "poly_pts": [(2.4, 2.4), (7.9, 2.4), (8.1, 6.9), (2.3, 6.8)],
        "g_line": ((2.4, 2.4), (8.1, 6.9)),
        "offsets": [(2.3, 6.8, 5.2, 4.6), (7.9, 2.4, 5.3, 4.6)],
        "edge_labels": [
            (5.2, 7.18, "N: 68.0 m (340 Links)", 1),
            (5.15, 2.05, "S: 68.5 m", 0),
            (8.35, 4.65, "E: 50.6 m", 88),
            (2.0, 4.6, "W: 50.2 m", 91),
        ],
        "center_pos": (5.2, 4.7),
        "center_label": "Resurvey No. 119/4A\nArea: 0.34.5 Ha (0.85 Acres)\n(Pre-Resurvey Ref: Not Linked)",
        "neighbors": [
            (5.2, 8.35, "NORTH: S.No. 120/2 (Poramboke Canal)", False),
            (5.15, 1.15, "SOUTH: S.No. 119/4B (Panchayat Road)", False),
            (9.2, 4.7, "EAST\n119/5", False),
            (1.1, 4.6, "WEST\n118/3", False),
        ],
        "surveyor_hand_note": "340x252 links = 0.34.5 Ha. North abuts 120/2 Canal.",
    })

    build_ec_pdf(bdir / "04_subregistrar_ec_1988_2026.pdf", {
        "sro": "SRO Sriperumbudur",
        "cert_no": "EC/SRP/2026/001874",
        "issue_date": "11-04-2026",
        "period": "01-01-1988 to 31-03-2026",
        "district": "Kancheepuram",
        "taluk": "Sriperumbudur",
        "village": "Nemili",
        "survey_no": "Old S.No. 88/2 / Resurvey No. 119/4A",
        "extent": "0.85 Acres",
        "applicant": "R. Balasubramanian",
        "entries": [
            {
                "doc_no": "Doc 742/1989",
                "reg_date": "09-05-1989",
                "nature": "Sale",
                "executant": "1. P. Thirumalai",
                "claimant": "1. R. Balasubramanian",
                "vol_page": "Bk1 V894/51",
                "value": "Rs. 72,500",
                "survey_extent": "Old S.No. 88/2 | 0.85 Acres",
                "remarks": "No subsequent mortgages or liens",
            }
        ],
        "summary_note": (
            "Search reveals 1 entry (1989 Sale Deed) and ZERO active mortgages, attachments, or adverse claims. "
            "Note: Registration record indexes Old Survey No. 88/2; no resurvey correlation document is registered."
        ),
        "skew": 0.55,
    })

    gt_b = {
        "bundle_id": "bundle_b_boundary_drift",
        "case_name": "Resurvey & FMB Boundary Conflict Case",
        "case_type": "BOUNDARY_DRIFT",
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
        "stamp_serial": "EC 904512",
        "treasury": "Poonamallee Sub-Treasury",
        "stamp_date": "18-09-2018",
        "stamp_vendor": "R. Venkatachalam",
        "vendor_lic": "88/PNM/2009",
        "vendor_sl": "3209/18",
        "doc_no": "4210/2018",
        "fee_receipt": "PNM/18/14592",
        "sro": "SRO Poonamallee",
        "reg_date": "19-09-2018",
        "reg_date_words": "Nineteenth day of September, Two Thousand and Eighteen",
        "vendor_name": "G. Narayanan",
        "vendor_relation": "S/o Govindasamy, aged 59 years",
        "vendor_address": "18, Trunk Road, Poonamallee, Chennai - 600056",
        "vendee_name": "S. Anitha",
        "vendee_relation": "W/o V. Karthikeyan, aged 38 years",
        "vendee_address": "74, Anna Nagar West Extension, Chennai - 600101",
        "district": "Thiruvallur",
        "reg_district": "Chennai South",
        "taluk": "Poonamallee",
        "village": "Kattupakkam",
        "prior_title": "Registered Sale Deed Doc No. 1120/2003 at SRO Poonamallee",
        "consideration": "48,50,000",
        "consideration_words": "Rupees Forty-Eight Lakhs Fifty Thousand Only",
        "survey_label": "Survey No. 205/1A2",
        "classification": "Ryotwari Dry (Converted Approved Plot / Punja)",
        "extent_acres": 2.10,
        "extent_hectares": 0.850,
        "prior_patta": "Patta No. 1680 (Vendor's Patta)",
        "boundaries": {
            "north": "Survey No. 205/1A1 (Land of M. Rajendran)",
            "south": "Survey No. 205/1B (30-Feet Panchayat Road)",
            "east": "Survey No. 206/3 (Land of K. Vasudevan)",
            "west": "Survey No. 204/8 (Agricultural Land of T. Devi)",
        },
        "witness_1": "V. Karthikeyan, Anna Nagar West, Chennai",
        "witness_2": "M. Senthil, Poonamallee",
        "vol_no": "4102",
        "pages": "210 - 218",
        "skew1": -0.55,
        "skew2": 0.50,
    })

    build_patta_chitta_pdf(bdir / "02_mutated_patta_2025.pdf", {
        "district": "Thiruvallur",
        "taluk": "Poonamallee",
        "village": "Kattupakkam",
        "patta_no": "2407",
        "issue_date": "14-12-2025",
        "ref_no": "TN-PAT-2025-2407-2051A2",
        "survey_type": "Computerized Ryotwari Patta",
        "mutation_status": "FULLY MUTATED (Matches Registered Doc No. 4210/2018)",
        "pattadars": [
            ["1", "S. Anitha", "V. Karthikeyan (Spouse)", "Mutated vide TK8A/412/2018-19 per Doc 4210/2018"],
        ],
        "land_rows": [
            ["205", "1A2", "Punja (Dry)", "0.85.0", "2.10", "Rs. 6.40"],
        ],
        "notes": "Verified clean record: Pattadar name, Survey No. 205/1A2, and Extent (2.10 Acres / 0.85.0 Ha) fully match Sale Deed Doc 4210/2018.",
        "skew": 0.50,
    })

    build_ec_pdf(bdir / "03_subregistrar_ec_2015_2026.pdf", {
        "sro": "SRO Poonamallee",
        "cert_no": "EC/PNM/2026/007931",
        "issue_date": "12-04-2026",
        "period": "01-01-2015 to 31-03-2026",
        "district": "Thiruvallur",
        "taluk": "Poonamallee",
        "village": "Kattupakkam",
        "survey_no": "205/1A2",
        "extent": "2.10 Acres (0.85.0 Hectares)",
        "applicant": "S. Anitha",
        "entries": [
            {
                "doc_no": "Doc 4210/2018",
                "reg_date": "19-09-2018",
                "nature": "Sale",
                "executant": "1. G. Narayanan",
                "claimant": "1. S. Anitha",
                "vol_page": "Bk1 V4102/210",
                "value": "Rs. 48,50,000",
                "survey_extent": "S.No. 205/1A2 | 2.10 Acres",
                "remarks": "Clear Conveyance - Nil Subsequent Encumbrances",
            }
        ],
        "summary_note": (
            "Search for Survey No. 205/1A2 (01-01-2015 to 31-03-2026) shows absolute conveyance to S. Anitha "
            "with NIL mortgages, NIL attachments, and NIL adverse claims."
        ),
        "skew": -0.50,
    })

    build_fmb_sketch_png(bdir / "04_fmb_aligned_sketch.png", {
        "title": "SURVEY NO. 205/1A2 (KATTUPAKKAM VILLAGE) — CLEAN ALIGNMENT",
        "district": "Thiruvallur",
        "taluk": "Poonamallee",
        "village": "Kattupakkam",
        "poly_pts": [(2.2, 2.3), (8.2, 2.3), (8.2, 7.1), (2.2, 7.1)],
        "g_line": ((2.2, 2.3), (8.2, 7.1)),
        "offsets": [(2.2, 7.1, 5.2, 4.7), (8.2, 2.3, 5.2, 4.7)],
        "edge_labels": [
            (5.2, 7.38, "N: 106.2 m (531 Links)", 0),
            (5.2, 2.02, "S: 106.2 m (531 Links)", 0),
            (8.5, 4.7, "E: 80.0 m", 90),
            (1.9, 4.7, "W: 80.0 m", 90),
        ],
        "center_pos": (5.2, 4.7),
        "center_label": "S.No. 205/1A2\nArea: 0.85.0 Ha (2.10 Acres)\n(All Boundaries Match Deed 4210/2018)",
        "neighbors": [
            (5.2, 8.4, "NORTH: S.No. 205/1A1 (M. Rajendran)", False),
            (5.2, 1.1, "SOUTH: S.No. 205/1B (30-ft Panchayat Road)", False),
            (9.2, 4.7, "EAST\n206/3", False),
            (1.0, 4.7, "WEST\n204/8", False),
        ],
        "surveyor_hand_note": "531x400 links = 0.85.0 Ha (2.10 Ac). Verified OK.",
    })

    gt_c = {
        "bundle_id": "bundle_c_clean_control",
        "case_name": "Clean Title Control Case — Fully Mutated & Unencumbered",
        "case_type": "CLEAN_CONTROL",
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


def main() -> None:
    print("Generating Bundle A (Unpartitioned Estate)...")
    generate_bundle_a()
    print("Generating Bundle B (Boundary Drift & Resurvey)...")
    generate_bundle_b()
    print("Generating Bundle C (Clean Title Control)...")
    generate_bundle_c()
    if LOCKED_FILES:
        print("\n=== LOCKED FILES ENCOUNTERED (NOT OVERWRITTEN) ===")
        for fp, err in LOCKED_FILES:
            print(f"LOCKED: {fp} | {err}")
        sys.exit(2)
    print("All 3 bundles generated successfully.")


if __name__ == "__main__":
    main()
