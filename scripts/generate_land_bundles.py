#!/usr/bin/env python3
"""
Synthetic Tamil Nadu Land Record Bundle Generator
Generates 3 realistic multi-document case bundles (scanned PDFs, handwritten VAO notes,
vector FMB boundary sketches, and validated ground_truth.json files) for the
Tangled Land Records Agentic AI + Temenos Collateral Bridge pipeline.
"""

import io
import json
import math
import os
import textwrap
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas


# ---------------------------------------------------------------------------
# Paths & Font Loading
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
BUNDLES_DIR = ROOT_DIR / "data" / "bundles"
FONTS_DIR = Path(r"C:\Windows\Fonts")

RNG = np.random.default_rng(seed=42026)

PAGE_W, PAGE_H = 1400, 1980  # ~170 DPI A4 aspect ratio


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
    "mono_b": lambda s: load_font(["courbd.ttf", "arialbd.ttf"], s),
    "mono": lambda s: load_font(["cour.ttf", "arial.ttf"], s),
    "hand": lambda s: load_font(["Inkfree.ttf", "segoepr.ttf", "segoesc.ttf", "comic.ttf"], s),
    "hand_b": lambda s: load_font(["segoeprb.ttf", "segoescb.ttf", "Inkfree.ttf"], s),
}


# ---------------------------------------------------------------------------
# Visual Helpers: Scan Effects, Stamps, Tables, PDF Export
# ---------------------------------------------------------------------------
def apply_scan_effects(
    img: Image.Image,
    angle_deg: float = 0.5,
    paper_rgb: Tuple[int, int, int] = (247, 243, 232),
    noise_std: float = 4.0,
    fold_line: bool = False,
) -> Image.Image:
    """Apply subtle scanner noise, paper grain, optional fold crease, and slight skew."""
    arr = np.array(img.convert("RGB"), dtype=np.float32)

    # Subtle paper speckle/grain
    noise = RNG.normal(0.0, noise_std, size=arr.shape[:2])
    arr += noise[:, :, None]

    # Optional horizontal paper fold crease (common in older 1989/1994 deeds)
    if fold_line:
        mid_y = arr.shape[0] // 2 + int(RNG.integers(-25, 25))
        for dy in range(-4, 5):
            shade = -14.0 * math.exp(-(dy ** 2) / 4.5)
            arr[mid_y + dy, :, :] += shade

    # Slight scanner shadow near outer borders
    h, w, _ = arr.shape
    border = 14
    arr[:border, :, :] -= 8
    arr[-border:, :, :] -= 8
    arr[:, :border, :] -= 8
    arr[:, -border:, :] -= 8

    arr = np.clip(arr, 0, 255).astype(np.uint8)
    out = Image.fromarray(arr, mode="RGB")
    out = out.filter(ImageFilter.GaussianBlur(radius=0.25))
    out = out.rotate(angle_deg, resample=Image.BICUBIC, fillcolor=paper_rgb)
    return out


def draw_circular_stamp(
    base: Image.Image,
    cx: int,
    cy: int,
    radius: int,
    top_text: str,
    center_text: str,
    bottom_text: str,
    ink_rgba: Tuple[int, int, int, int] = (32, 58, 148, 175),
    tilt_deg: float = -8.0,
) -> Image.Image:
    """Draw a realistic double-ring circular rubber stamp with ink transparency."""
    size = radius * 2 + 40
    stamp = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(stamp)
    c = size // 2

    d.ellipse((c - radius, c - radius, c + radius, c + radius), outline=ink_rgba, width=4)
    d.ellipse((c - radius + 12, c - radius + 12, c + radius - 12, c + radius - 12), outline=ink_rgba, width=2)
    d.line((c - radius + 18, c - 20, c + radius - 18, c - 20), fill=ink_rgba, width=2)
    d.line((c - radius + 18, c + 20, c + radius - 18, c + 20), fill=ink_rgba, width=2)

    f_sm = FONTS["sans_b"](max(13, int(radius * 0.14)))
    f_md = FONTS["sans_b"](max(15, int(radius * 0.17)))

    for txt, y_off, font in [
        (top_text, -radius // 2 - 4, f_sm),
        (center_text, 0, f_md),
        (bottom_text, radius // 2 + 2, f_sm),
    ]:
        bbox = d.textbbox((0, 0), txt, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        d.text((c - tw // 2, c + y_off - th // 2), txt, fill=ink_rgba, font=font)

    stamp = stamp.rotate(tilt_deg, resample=Image.BICUBIC)
    base_rgba = base.convert("RGBA")
    base_rgba.alpha_composite(stamp, (cx - size // 2, cy - size // 2))
    return base_rgba.convert("RGB")


def draw_rect_stamp(
    base: Image.Image,
    x: int,
    y: int,
    w: int,
    h: int,
    lines: List[str],
    ink_rgba: Tuple[int, int, int, int] = (145, 28, 38, 175),
    tilt_deg: float = -3.0,
) -> Image.Image:
    """Draw a rectangular office endorsement stamp."""
    stamp = Image.new("RGBA", (w + 40, h + 40), (0, 0, 0, 0))
    d = ImageDraw.Draw(stamp)
    ox, oy = 20, 20
    d.rectangle((ox, oy, ox + w, oy + h), outline=ink_rgba, width=3)
    d.rectangle((ox + 5, oy + 5, ox + w - 5, oy + h - 5), outline=ink_rgba, width=1)
    f = FONTS["mono_b"](17)
    cur_y = oy + 14
    for line in lines:
        d.text((ox + 14, cur_y), line, fill=ink_rgba, font=f)
        cur_y += 24
    stamp = stamp.rotate(tilt_deg, resample=Image.BICUBIC)
    base_rgba = base.convert("RGBA")
    base_rgba.alpha_composite(stamp, (x - 20, y - 20))
    return base_rgba.convert("RGB")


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
    """Draw word-wrapped text and return final Y coordinate."""
    words = text.split(" ")
    lines = []
    cur = ""
    for w in words:
        cand = f"{cur} {w}".strip()
        bbox = draw.textbbox((0, 0), cand, font=font)
        if bbox[2] - bbox[0] <= max_width:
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


def draw_table(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    col_widths: List[int],
    headers: Optional[List[str]],
    rows: List[List[str]],
    font_hdr: ImageFont.FreeTypeFont,
    font_cell: ImageFont.FreeTypeFont,
    hdr_fill: Tuple[int, int, int] = (224, 231, 239),
    border_color: Tuple[int, int, int] = (55, 65, 81),
    text_color: Tuple[int, int, int] = (20, 22, 26),
    pad_x: int = 10,
    pad_y: int = 10,
) -> int:
    """Render an auto-wrapped grid table and return bottom Y."""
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


def images_to_pdf(images: List[Image.Image], out_pdf: Path) -> None:
    """Embed one or more scanned PIL images into an A4 PDF via ReportLab."""
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(out_pdf), pagesize=A4)
    pw, ph = A4
    for idx, im in enumerate(images):
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=90)
        buf.seek(0)
        c.drawImage(ImageReader(buf), 0, 0, width=pw, height=ph)
        if idx < len(images) - 1:
            c.showPage()
    c.save()


# ---------------------------------------------------------------------------
# Document Template Renderers
# ---------------------------------------------------------------------------
def build_sale_deed_pdf(out_pdf: Path, cfg: Dict) -> None:
    """Generate a realistic 2-page scanned Tamil Nadu Sale Deed PDF."""
    paper = (247, 242, 229) if cfg["year"] < 2000 else (249, 249, 246)
    ink = (25, 25, 30)

    # --- PAGE 1 ---
    p1 = Image.new("RGB", (PAGE_W, PAGE_H), paper)
    d1 = ImageDraw.Draw(p1)

    # Decorative Stamp Paper Header Box
    d1.rectangle((70, 60, PAGE_W - 70, 265), fill=(232, 238, 226), outline=(55, 85, 55), width=4)
    d1.rectangle((80, 70, PAGE_W - 80, 255), outline=(55, 85, 55), width=2)
    d1.text((430, 85), "INDIA NON JUDICIAL", fill=(35, 65, 35), font=FONTS["serif_b"](38))
    d1.text((495, 134), "GOVERNMENT OF TAMIL NADU", fill=(45, 75, 45), font=FONTS["serif_b"](24))
    d1.text((380, 174), f"STAMP DUTY: Rs. {cfg['stamp_value']}/-   |   STAMP NO: {cfg['stamp_serial']}", fill=(35, 55, 35), font=FONTS["mono_b"](22))
    d1.text((470, 212), f"ISSUED AT: {cfg['treasury']}  |  DATE: {cfg['stamp_date']}", fill=(45, 55, 45), font=FONTS["mono"](18))

    # Left SRO Filing Margin
    d1.line((150, 290, 150, PAGE_H - 90), fill=(150, 140, 130), width=2)

    y = 295
    d1.text((480, y), "DEED OF ABSOLUTE SALE", fill=ink, font=FONTS["serif_b"](32))
    d1.line((475, y + 38, 915, y + 38), fill=ink, width=2)
    y += 65

    d1.text(
        (175, y),
        f"Document No. {cfg['doc_no']}   |   Registered at {cfg['sro']}   |   Date: {cfg['reg_date']}",
        fill=(30, 35, 60),
        font=FONTS["mono_b"](20),
    )
    y += 50

    intro = (
        f"THIS DEED OF ABSOLUTE SALE is executed on this {cfg['reg_date_words']} "
        f"by {cfg['vendor_name']}, {cfg['vendor_relation']}, residing at {cfg['vendor_address']} "
        f"(hereinafter called the VENDOR, which expression shall include his/her heirs, executors, "
        f"and legal representatives) of the ONE PART;"
    )
    y = draw_wrapped_text(d1, 175, y, intro, FONTS["serif"](23), 1140, ink, 11) + 22

    in_favor = (
        f"IN FAVOUR OF {cfg['vendee_name']}, {cfg['vendee_relation']}, residing at "
        f"{cfg['vendee_address']} (hereinafter called the PURCHASER / VENDEE, which expression shall "
        f"mean and include his/her heirs, successors, and assigns) of the OTHER PART."
    )
    y = draw_wrapped_text(d1, 175, y, in_favor, FONTS["serif_b"](23), 1140, ink, 11) + 28

    recital1 = (
        f"WHEREAS the Vendor is the absolute and lawful owner in peaceful possession and enjoyment of "
        f"the immovable property situated at {cfg['village']} Village, {cfg['taluk']} Taluk, "
        f"{cfg['district']} District, within the Sub-Registration District of {cfg['sro']}, "
        f"more fully described in the Schedule hereunder, having acquired the same through {cfg['prior_title']}."
    )
    y = draw_wrapped_text(d1, 175, y, recital1, FONTS["serif"](22), 1140, ink, 11) + 22

    recital2 = (
        f"AND WHEREAS the Vendor, for family necessity and valid consideration, offered to sell the "
        f"Schedule-mentioned property to the Purchaser for a total sale consideration of Rs. {cfg['consideration']}/- "
        f"({cfg['consideration_words']}), and the Purchaser has agreed to purchase the same free from all "
        f"prior encumbrances, charges, or court attachments as on the date of execution."
    )
    y = draw_wrapped_text(d1, 175, y, recital2, FONTS["serif"](22), 1140, ink, 11) + 22

    recital3 = (
        "NOW THIS DEED WITNESSETH that in pursuance of the aforesaid agreement and in consideration of "
        f"the full receipt of Rs. {cfg['consideration']}/- paid by the Purchaser, the Vendor hereby grants, "
        "conveys, transfers, and assigns unto the Purchaser all right, title, interest, and possession in the "
        "Schedule property together with all easements, pathways, and appurtenances thereto, TO HOLD the same "
        "unto the Purchaser absolutely and forever."
    )
    y = draw_wrapped_text(d1, 175, y, recital3, FONTS["serif"](22), 1140, ink, 11) + 35

    d1.text((175, PAGE_H - 150), f"Signature of Vendor: ({cfg['vendor_name']})", fill=(30, 45, 110), font=FONTS["hand"](24))
    d1.text((920, PAGE_H - 150), "Page 1 of 2", fill=(70, 70, 70), font=FONTS["mono"](18))

    p1 = draw_circular_stamp(
        p1, 250, 1590, 92,
        top_text=cfg["sro"].upper(),
        center_text=f"DOC {cfg['doc_no']}",
        bottom_text=cfg["reg_date"],
        tilt_deg=-11.0,
    )
    p1 = apply_scan_effects(p1, angle_deg=cfg.get("skew1", -0.55), paper_rgb=paper, fold_line=(cfg["year"] < 2000))

    # --- PAGE 2 ---
    p2 = Image.new("RGB", (PAGE_W, PAGE_H), paper)
    d2 = ImageDraw.Draw(p2)
    d2.line((150, 90, 150, PAGE_H - 90), fill=(150, 140, 130), width=2)

    y = 110
    d2.text((485, y), "SCHEDULE OF PROPERTY", fill=ink, font=FONTS["serif_b"](30))
    d2.line((480, y + 36, 905, y + 36), fill=ink, width=2)
    y += 65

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
    y = draw_table(
        d2, 175, y, [410, 730],
        ["Particulars", "Property Schedule Description"],
        sched_rows, FONTS["serif_b"](20), FONTS["serif"](20),
        hdr_fill=(230, 226, 214),
    ) + 45

    d2.text((175, y), "WITNESSES TO EXECUTION:", fill=ink, font=FONTS["serif_b"](22))
    y += 38
    d2.text((195, y), f"1. {cfg['witness_1']}", fill=ink, font=FONTS["serif"](21))
    d2.text((195, y + 36), f"2. {cfg['witness_2']}", fill=ink, font=FONTS["serif"](21))
    d2.text((880, y + 10), f"Sd/- {cfg['vendor_name']}", fill=(28, 42, 108), font=FONTS["hand"](24))
    d2.text((880, y + 44), "(Executant / Vendor)", fill=ink, font=FONTS["serif"](18))
    y += 110

    # Thumb impression & SRO endorsement block
    d2.rectangle((175, y, 360, y + 150), outline=(60, 60, 65), width=2)
    d2.ellipse((230, y + 25, 305, y + 115), fill=(70, 75, 115), outline=(40, 45, 85), width=1)
    d2.text((190, y + 122), "LTI of Vendor", fill=ink, font=FONTS["sans"](16))

    p2 = draw_rect_stamp(
        p2, 430, y + 5, 760, 145,
        [
            f"REGISTERED AS DOC NO. {cfg['doc_no']}",
            f"BOOK 1 | VOL: {cfg['vol_no']} | PAGES: {cfg['pages']}",
            f"PRESENTED ON: {cfg['reg_date']} AT {cfg['sro'].upper()}",
            "FEE & STAMP DUTY VERIFIED - SUB-REGISTRAR",
        ],
        ink_rgba=(30, 50, 140, 185),
        tilt_deg=-1.8,
    )
    p2 = draw_circular_stamp(
        p2, 1130, y + 190, 95,
        top_text=cfg["sro"].upper(),
        center_text="SUB-REGISTRAR",
        bottom_text=f"YEAR {cfg['year']}",
        ink_rgba=(140, 28, 36, 175),
        tilt_deg=9.0,
    )
    d2 = ImageDraw.Draw(p2)
    d2.text((920, PAGE_H - 140), "Page 2 of 2", fill=(70, 70, 70), font=FONTS["mono"](18))
    p2 = apply_scan_effects(p2, angle_deg=cfg.get("skew2", 0.45), paper_rgb=paper, fold_line=(cfg["year"] < 2000))

    images_to_pdf([p1, p2], out_pdf)


def build_patta_chitta_pdf(out_pdf: Path, cfg: Dict) -> None:
    """Generate a realistic scanned Tamil Nadu Taluk Patta / Chitta Extract PDF."""
    paper = (248, 250, 252)
    img = Image.new("RGB", (PAGE_W, PAGE_H), paper)
    d = ImageDraw.Draw(img)
    ink = (18, 22, 28)

    # Official Revenue Border & Header
    d.rectangle((65, 65, PAGE_W - 65, PAGE_H - 75), outline=(40, 55, 80), width=3)
    d.rectangle((65, 65, PAGE_W - 65, 225), fill=(228, 236, 245), outline=(40, 55, 80), width=3)

    d.text((380, 90), "GOVERNMENT OF TAMIL NADU — REVENUE DEPARTMENT", fill=(20, 40, 85), font=FONTS["sans_b"](25))
    d.text((355, 130), "EXTRACT OF PERMANENT LAND REGISTER (PATTA / CHITTA)", fill=ink, font=FONTS["sans_b"](23))
    d.text((435, 172), f"Form 10(1)  |  Generated Date: {cfg['issue_date']}  |  Ref: {cfg['ref_no']}", fill=(55, 65, 80), font=FONTS["mono"](18))

    y = 260
    meta_rows = [
        ["District", cfg["district"], "Taluk", cfg["taluk"]],
        ["Revenue Village", cfg["village"], "Patta No.", cfg["patta_no"]],
        ["Survey Reference Type", cfg["survey_type"], "Mutation Status", cfg["mutation_status"]],
    ]
    y = draw_table(
        d, 95, y, [270, 335, 250, 355],
        None, meta_rows, FONTS["sans_b"](19), FONTS["sans"](19),
    ) + 35

    d.text((95, y), "1. REGISTERED PATTADAR / LANDHOLDER DETAILS", fill=(20, 40, 85), font=FONTS["sans_b"](22))
    y += 34
    y = draw_table(
        d, 95, y, [95, 390, 340, 385],
        ["Sl.", "Pattadar Name", "Father / Spouse Name", "Revenue Remarks"],
        cfg["pattadars"],
        FONTS["sans_b"](18), FONTS["sans"](18),
    ) + 40

    d.text((95, y), "2. SURVEY NUMBER & EXTENT SCHEDULE", fill=(20, 40, 85), font=FONTS["sans_b"](22))
    y += 34
    y = draw_table(
        d, 95, y, [210, 220, 220, 180, 180, 200],
        ["Survey No.", "Sub-Div / Old Ref", "Classification", "Hectares (Ha)", "Acres", "Kist / Tax (Rs.)"],
        cfg["land_rows"],
        FONTS["sans_b"](17), FONTS["mono"](18),
    ) + 40

    if cfg.get("notes"):
        d.rectangle((95, y, PAGE_W - 95, y + 110), fill=(252, 248, 232), outline=(140, 110, 45), width=2)
        d.text((115, y + 16), "REVENUE OFFICE / SYSTEM OBSERVATION:", fill=(120, 75, 10), font=FONTS["sans_b"](18))
        draw_wrapped_text(d, 115, y + 48, cfg["notes"], FONTS["mono"](17), 1170, (40, 35, 20), 6)
        y += 135

    # QR Code mock + Digital Signature Box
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
        ink_rgba=(32, 65, 145, 175),
        tilt_deg=-6.0,
    )
    img = apply_scan_effects(img, angle_deg=cfg.get("skew", 0.4), paper_rgb=paper)
    images_to_pdf([img], out_pdf)


def build_vao_adangal_png(out_png: Path, cfg: Dict) -> None:
    """Generate a scanned VAO Adangal register PNG with authentic handwritten margin notes."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    paper = (244, 240, 224)  # Register ledger cream paper
    img = Image.new("RGB", (PAGE_W, PAGE_H), paper)
    d = ImageDraw.Draw(img)
    ink = (25, 25, 30)

    # Ledger double border
    d.rectangle((55, 65, PAGE_W - 55, PAGE_H - 70), outline=(70, 55, 40), width=3)
    d.text((310, 95), "VILLAGE ACCOUNT NO. 2 — ADANGAL EXTRACT (VAO REGISTER)", fill=ink, font=FONTS["serif_b"](25))
    d.text((385, 138), f"District: {cfg['district']}  |  Taluk: {cfg['taluk']}  |  Village: {cfg['village']}", fill=ink, font=FONTS["serif"](20))
    d.text((455, 172), f"Fasli Year: {cfg['fasli']}  |  Extract Date: {cfg['extract_date']}", fill=(60, 55, 50), font=FONTS["mono"](18))
    d.line((75, 210, PAGE_W - 75, 210), fill=(70, 55, 40), width=2)

    y = 240
    # Leave right margin (x=940..1320) slightly spacious for handwritten VAO note!
    y = draw_table(
        d, 80, y, [140, 140, 190, 150, 210],
        ["Survey No.", "Patta No.", "Registered Pattadar", "Extent (Ac)", "Crop / Land Use"],
        cfg["rows"],
        FONTS["sans_b"](16), FONTS["mono"](16),
        hdr_fill=(228, 222, 202),
    ) + 35

    y = draw_table(
        d, 80, y, [270, 560],
        ["Register Field", "VAO Ledger Entry"],
        cfg["ledger_details"],
        FONTS["sans_b"](17), FONTS["sans"](17),
        hdr_fill=(228, 222, 202),
    ) + 50

    # Handwritten VAO Margin & Bottom Annotation in Blue/Red Ballpoint Pen
    blue_pen = (22, 48, 148)
    red_pen = (172, 24, 34)

    # Side margin callout box / bracket
    d.line((935, 245, 935, 860), fill=red_pen, width=3)
    d.text((955, 250), "VAO FIELD NOTE:", fill=red_pen, font=FONTS["hand_b"](22))
    my = 295
    for line in cfg["margin_note_lines"]:
        my = draw_wrapped_text(d, 955, my, line, FONTS["hand"](21), 355, blue_pen, 8) + 12

    # Bottom handwritten legal heir / kist remark
    d.rectangle((80, y, 910, y + 360), outline=blue_pen, width=2)
    d.text((100, y + 18), "VAO Inspection & Kist Endorsement (Handwritten):", fill=red_pen, font=FONTS["hand_b"](23))
    d.line((100, y + 52, 620, y + 52), fill=red_pen, width=2)
    by = y + 72
    for line in cfg["bottom_note_lines"]:
        by = draw_wrapped_text(d, 100, by, line, FONTS["hand"](22), 785, blue_pen, 10) + 10

    # VAO Signature & Stamp
    d.text((960, y + 250), f"Sd/- {cfg['vao_name']}", fill=blue_pen, font=FONTS["hand_b"](24))
    d.text((950, y + 290), f"Village Administrative Officer", fill=ink, font=FONTS["sans"](17))
    d.text((950, y + 318), f"{cfg['village']} Village", fill=ink, font=FONTS["sans"](17))

    img = draw_circular_stamp(
        img, 1110, y + 140, 84,
        top_text="VAO SEAL",
        center_text=cfg["village"].upper(),
        bottom_text=cfg["taluk"].upper(),
        ink_rgba=(30, 52, 138, 175),
        tilt_deg=-10.0,
    )
    img = apply_scan_effects(img, angle_deg=-0.65, paper_rgb=paper, noise_std=4.8)
    img.save(out_png, format="PNG")


def build_ec_pdf(out_pdf: Path, cfg: Dict) -> None:
    """Generate a scanned Sub-Registrar Encumbrance Certificate (EC / Villangam) PDF."""
    paper = (248, 249, 251)
    img = Image.new("RGB", (PAGE_W, PAGE_H), paper)
    d = ImageDraw.Draw(img)
    ink = (20, 24, 30)

    d.rectangle((60, 60, PAGE_W - 60, PAGE_H - 70), outline=(45, 55, 70), width=3)
    d.rectangle((60, 60, PAGE_W - 60, 215), fill=(230, 235, 242), outline=(45, 55, 70), width=3)

    d.text((310, 82), "REGISTRATION DEPARTMENT — GOVERNMENT OF TAMIL NADU", fill=(20, 40, 85), font=FONTS["sans_b"](24))
    d.text((340, 122), "CERTIFICATE OF ENCUMBRANCE ON PROPERTY (FORM NO. 15)", fill=ink, font=FONTS["sans_b"](21))
    d.text((365, 165), f"SRO: {cfg['sro']}  |  Certificate No: {cfg['cert_no']}  |  Dated: {cfg['issue_date']}", fill=(55, 65, 80), font=FONTS["mono"](18))

    y = 240
    hdr_rows = [
        ["Search Period", cfg["period"], "Village & Taluk", f"{cfg['village']}, {cfg['taluk']}"],
        ["Survey / Sub-Div No.", cfg["survey_no"], "Extent Searched", cfg["extent"]],
        ["Total Entries Found", str(len(cfg["entries"])), "Applicant", cfg["applicant"]],
    ]
    y = draw_table(d, 85, y, [240, 380, 230, 380], None, hdr_rows, FONTS["sans_b"](17), FONTS["sans"](17)) + 30

    d.text((85, y), "INDEX OF REGISTERED TRANSACTIONS / ENCUMBRANCES:", fill=(20, 40, 85), font=FONTS["sans_b"](20))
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
        d, 85, y, [55, 160, 165, 200, 215, 165, 270],
        ["Sl", "Doc No & Date", "Nature", "Executant(s)", "Claimant(s)", "Vol / Value", "Property & Status"],
        ec_rows,
        FONTS["sans_b"](15), FONTS["mono"](15),
        pad_x=8, pad_y=10,
    ) + 35

    # Summary / Negative Search / Caution Box
    d.rectangle((85, y, PAGE_W - 85, y + 135), fill=(250, 246, 238), outline=(110, 95, 70), width=2)
    d.text((105, y + 15), "CERTIFICATE SUMMARY & SEARCH DECLARATION:", fill=ink, font=FONTS["sans_b"](18))
    draw_wrapped_text(d, 105, y + 48, cfg["summary_note"], FONTS["sans"](18), 1190, ink, 7)

    img = draw_rect_stamp(
        img, 105, PAGE_H - 250, 560, 115,
        [
            f"SUB-REGISTRAR OFFICE: {cfg['sro'].upper()}",
            f"EC PERIOD: {cfg['period']}",
            f"ENTRIES CERTIFIED: {len(cfg['entries'])}",
        ],
        ink_rgba=(30, 55, 140, 180),
        tilt_deg=-1.5,
    )
    img = draw_circular_stamp(
        img, 1120, PAGE_H - 200, 90,
        top_text=cfg["sro"].upper(),
        center_text="ENCUMBRANCE",
        bottom_text="CERTIFIED",
        ink_rgba=(135, 28, 35, 175),
        tilt_deg=8.0,
    )
    img = apply_scan_effects(img, angle_deg=cfg.get("skew", -0.35), paper_rgb=paper)
    images_to_pdf([img], out_pdf)


def build_fmb_sketch_png(out_png: Path, cfg: Dict) -> None:
    """Render a vector FMB boundary sketch via matplotlib, then composite survey seal & scan look."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10.5, 8.2), dpi=170)
    fig.patch.set_facecolor("#FAF8F1")
    ax.set_facecolor("#FAF8F1")

    # Main Survey Field Polygon
    poly_pts = np.array(cfg["poly_pts"])
    ax.add_patch(patches.Polygon(poly_pts, closed=True, facecolor="#EFEAD8", edgecolor="#1A1A1A", linewidth=2.4))

    # G-line (survey chain baseline) & offset dashed lines
    g_start, g_end = cfg["g_line"]
    ax.plot([g_start[0], g_end[0]], [g_start[1], g_end[1]], linestyle="--", color="#B91C1C", linewidth=1.6, label="G-Line (Chain Baseline)")
    for ox1, oy1, ox2, oy2 in cfg.get("offsets", []):
        ax.plot([ox1, ox2], [oy1, oy2], linestyle=":", color="#1D4ED8", linewidth=1.3)

    # Subdivision lines if any
    for sx1, sy1, sx2, sy2 in cfg.get("subdiv_lines", []):
        ax.plot([sx1, sx2], [sy1, sy2], linestyle="-.", color="#15803D", linewidth=1.5)

    # Edge dimension labels
    for lx, ly, txt, rot in cfg["edge_labels"]:
        ax.text(lx, ly, txt, fontsize=10.5, fontweight="bold", color="#111827", ha="center", va="center", rotation=rot,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#FAF8F1", edgecolor="none", alpha=0.85))

    # Center Survey ID Label
    cx, cy = cfg["center_pos"]
    ax.text(cx, cy, cfg["center_label"], fontsize=13.5, fontweight="bold", color="#111827", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#FFFFFF", edgecolor="#374151", linewidth=1.2))

    # Neighboring Survey Numbers on N / S / E / W
    for nx, ny, ntxt, is_conflict in cfg["neighbors"]:
        edge_col = "#B91C1C" if is_conflict else "#4B5563"
        bg_col = "#FEE2E2" if is_conflict else "#F3F4F6"
        txt_col = "#991B1B" if is_conflict else "#1F2937"
        ax.text(nx, ny, ntxt, fontsize=11, fontweight="bold", color=txt_col, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.35", facecolor=bg_col, edgecolor=edge_col, linewidth=1.6 if is_conflict else 1.0))

    # North Arrow
    ax.annotate("N", xy=(9.3, 8.7), xytext=(9.3, 7.3),
                arrowprops=dict(facecolor="#111827", width=2.5, headwidth=10),
                fontsize=14, fontweight="bold", ha="center", va="bottom", color="#111827")

    # Title & Metadata Frame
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

    ax.legend(loc="lower left", frameon=True, facecolor="#FFFFFF", edgecolor="#9CA3AF", fontsize=9.5)
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="PNG", dpi=170)
    plt.close(fig)
    buf.seek(0)

    im = Image.open(buf).convert("RGB")
    im = draw_circular_stamp(
        im, im.width - 175, im.height - 150, 72,
        top_text="TALUK SURVEY",
        center_text="FMB EXTRACT",
        bottom_text=cfg["taluk"].upper(),
        ink_rgba=(30, 58, 138, 170),
        tilt_deg=-7.0,
    )
    if cfg.get("conflict_stamp"):
        im = draw_rect_stamp(
            im, 85, 110, 470, 80,
            cfg["conflict_stamp"],
            ink_rgba=(165, 22, 28, 190),
            tilt_deg=-2.0,
        )
    im = apply_scan_effects(im, angle_deg=0.35, paper_rgb=(250, 248, 241), noise_std=3.2)
    im.save(out_png, format="PNG")


# ---------------------------------------------------------------------------
# Bundle Definitions (Bundles A, B, C)
# ---------------------------------------------------------------------------
def generate_bundle_a() -> None:
    bdir = BUNDLES_DIR / "bundle_a_unpartitioned_estate"
    bdir.mkdir(parents=True, exist_ok=True)

    # 1. Sale Deed 1994
    build_sale_deed_pdf(bdir / "01_sale_deed_1994.pdf", {
        "year": 1994,
        "stamp_value": "100",
        "stamp_serial": "TN-CH-94/384210",
        "treasury": "Tambaram Sub-Treasury",
        "stamp_date": "11-07-1994",
        "doc_no": "1482/1994",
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
        "skew1": -0.60,
        "skew2": 0.50,
    })

    # 2. Taluk Patta / Chitta 2025 (deceased K. Subramaniyan, 1.33 Acres)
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
        "skew": 0.45,
    })

    # 3. VAO Adangal Handwritten Note PNG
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
            "Informal 2012 oral family split claimed by eldest son S. Raghavan among 3 resident heirs only.",
            "4th co-heir (D. Meenakshi) never signed consent / no regd. Partition Deed or Release Deed produced.",
            "Unpaid Kist Rs. 420/- pending for Fasli 1432-1434. Also check 2008 Coop Society loan notice.",
        ],
    })

    # 4. Sub-Registrar EC 1990-2026 PDF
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
        "skew": -0.40,
    })

    # 5. FMB Boundary Sketch PNG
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
    })

    # 6. Ground Truth JSON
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

    # 1. Pre-resurvey Sale Deed 1989 (Old Survey 88/2)
    build_sale_deed_pdf(bdir / "01_pre_resurvey_sale_deed_1989.pdf", {
        "year": 1989,
        "stamp_value": "100",
        "stamp_serial": "TN-KP-89/119042",
        "treasury": "Sriperumbudur Sub-Treasury",
        "stamp_date": "05-05-1989",
        "doc_no": "742/1989",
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
        "skew1": 0.65,
        "skew2": -0.45,
    })

    # 2. Current Patta referencing Resurvey 119/4A (no correlation table)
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
        "skew": -0.50,
    })

    # 3. FMB Sketch with Northern boundary neighbor conflict (120/2 instead of 88/1 / 119/3)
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
    })

    # 4. Clean EC PDF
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
        "skew": 0.35,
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

    # 1. Sale Deed 2018 (Survey 205/1A2, 2.10 Acres, S. Anitha)
    build_sale_deed_pdf(bdir / "01_sale_deed_2018.pdf", {
        "year": 2018,
        "stamp_value": "100",
        "stamp_serial": "TN-TV-18/904512",
        "treasury": "Poonamallee Sub-Treasury",
        "stamp_date": "18-09-2018",
        "doc_no": "4210/2018",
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
        "skew1": -0.30,
        "skew2": 0.30,
    })

    # 2. Fully Mutated Patta 2025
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
        "skew": 0.25,
    })

    # 3. Clean Nil-Encumbrance EC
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
        "skew": -0.25,
    })

    # 4. Aligned FMB Sketch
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
    print("All 3 bundles generated successfully.")


if __name__ == "__main__":
    main()
