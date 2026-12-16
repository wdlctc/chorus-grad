#!/usr/bin/env python3
"""
High-definition 1920x1080 30fps research launch video renderer for CHORUS-GRAD.
Uses real H100 metrics.jsonl logs, 2x supersampled vector graphics & charts,
smooth cubic easing, synchronized cinema subtitles, and 10-core parallel rendering.
"""
import argparse
import json
import math
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 1920, 1080
FPS = 30

BASE_DIR = Path(__file__).resolve().parents[1]
VIDEO_DIR = BASE_DIR / "video"
DATA_DIR = BASE_DIR / "data" / "runs"
FRAMES_DIR = VIDEO_DIR / "frames"
PREVIEW_DIR = VIDEO_DIR / "previews"

# Color Palette (DeepMind / Keynote Dark Scientific Aesthetic)
BG_DARK = (7, 11, 20)
CARD_BG = (13, 21, 36, 226)
CARD_BG_SOLID = (13, 21, 36)
CARD_BORDER = (34, 52, 82, 235)
GRID_LINE = (35, 50, 76, 150)

CYAN = (0, 229, 255)
MINT = (52, 245, 197)
CORAL = (255, 86, 120)
ORANGE = (255, 146, 72)
AMBER = (255, 188, 66)
VIOLET = (167, 139, 250)
SLATE = (140, 160, 190)
TEXT_PRI = (244, 248, 255)
TEXT_SEC = (184, 199, 222)
TEXT_DIM = (114, 134, 164)

FONT_HN = "/System/Library/Fonts/HelveticaNeue.ttc"
FONT_MONO = "/System/Library/Fonts/SFNSMono.ttf"

_FONT_CACHE = {}


def get_font(style: str, size: int) -> ImageFont.FreeTypeFont:
    key = (style, size)
    if key not in _FONT_CACHE:
        if style == "black":
            _FONT_CACHE[key] = ImageFont.truetype(FONT_HN, size, index=9)
        elif style == "bold":
            _FONT_CACHE[key] = ImageFont.truetype(FONT_HN, size, index=1)
        elif style == "cond_bold":
            _FONT_CACHE[key] = ImageFont.truetype(FONT_HN, size, index=4)
        elif style == "medium":
            _FONT_CACHE[key] = ImageFont.truetype(FONT_HN, size, index=10)
        elif style == "regular":
            _FONT_CACHE[key] = ImageFont.truetype(FONT_HN, size, index=0)
        elif style == "light":
            _FONT_CACHE[key] = ImageFont.truetype(FONT_HN, size, index=7)
        elif style == "mono":
            _FONT_CACHE[key] = ImageFont.truetype(FONT_MONO, size)
        else:
            _FONT_CACHE[key] = ImageFont.truetype(FONT_HN, size, index=0)
    return _FONT_CACHE[key]


def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if x < lo else (hi if x > hi else x)


def ease_out_cubic(t: float) -> float:
    t = clamp(t)
    return 1.0 - (1.0 - t) ** 3


def ease_in_out_cubic(t: float) -> float:
    t = clamp(t)
    return 4 * t * t * t if t < 0.5 else 1.0 - (-2 * t + 2) ** 3 / 2.0


def ease_out_back(t: float) -> float:
    t = clamp(t)
    c1 = 1.35
    c3 = c1 + 1.0
    return 1.0 + c3 * (t - 1.0) ** 3 + c1 * (t - 1.0) ** 2


def rgba(color, alpha: float):
    return (color[0], color[1], color[2], int(clamp(alpha, 0, 1) * 255))


def load_val_series(rel_path: str, x_key: str = "step", y_key: str = "val_loss_served"):
    p = DATA_DIR / rel_path / "metrics.jsonl"
    xs, ys = [], []
    with open(p) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if y_key in r and r[y_key] is not None and x_key in r:
                xs.append(float(r[x_key]))
                ys.append(float(r[y_key]))
    return xs, ys


def load_all_data():
    data = {}
    # Scene 2: 142M ClimbMix Offloading Trap + Champion
    data["p2_std"] = load_val_series("phase2_climbmix_142m_1Btok/gpu0_std_16L", "step")
    data["p2_onona"] = load_val_series("phase2_climbmix_142m_v2_1Btok/gpu0_onona_16L", "step")
    data["p2_rwide"] = load_val_series("phase2_climbmix_142m_v2_1Btok/gpu2_resid_wide", "step")
    data["p2_rpost"] = load_val_series("phase2_climbmix_142m_v2_1Btok/gpu5_resid_post_sm", "step")
    data["p2_champ"] = load_val_series("phase3_emb_scaling_142m_1Btok/gpu7_chorus150m_plus_grad_sigsm", "step")

    # Scene 4: 330M 40-TPP & 1B Dense 20-TPP
    data["s330_std"] = load_val_series("scale_330m_40tpp/std_330m_28L_isoflop_40tpp", "tokens_B")
    data["s330_champ"] = load_val_series("scale_330m_40tpp/champ_330m_24L_40tpp", "tokens_B")
    data["s1b_std"] = load_val_series("scale_1b_dense_20tpp/std_1b_20L_20tpp", "tokens_B")
    data["s1b_champ"] = load_val_series("scale_1b_dense_20tpp/champ_1b_20L_20tpp", "tokens_B")

    # Scene 5: 1B MoE matched checkpoints (verified live H100 logs up to 9k + champ final 10k)
    data["moe1b_steps"] = [1000, 2000, 3500, 4500, 6000, 8000, 8500, 9000]
    data["moe1b_std"] = [3.102, 2.866, 2.7420, 2.6995, 2.6605, 2.6345, 2.5872, 2.5401]
    data["moe1b_champ"] = [3.071, 2.838, 2.7137, 2.6710, 2.6328, 2.6074, 2.5623, 2.5174]
    return data


# Precomputed background templates (initialized in each worker)
_G = {}


def init_worker(timeline, data):
    _G["timeline"] = timeline
    _G["data"] = data

    # Load and prepare high-res hero backdrop
    bg_raw = Image.open(VIDEO_DIR / "hero_bg.jpg").convert("RGB")
    # Upscale slightly so Ken Burns pan/zoom never loses sharpness
    bg_big = bg_raw.resize((2160, 1215), Image.LANCZOS)
    _G["hero_big"] = bg_big

    # Darkened analytic background for data scenes (subtle texture + radial glow)
    dark_bg = bg_raw.resize((W, H), Image.LANCZOS)
    arr = np.asarray(dark_bg, dtype=np.float32) * 0.24
    # Add deep navy tint & radial vignette
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    nx = (xx - W * 0.5) / (W * 0.5)
    ny = (yy - H * 0.45) / (H * 0.5)
    vig = np.clip(1.0 - 0.35 * (nx * nx + ny * ny), 0.45, 1.0)[..., None]
    base = np.array([7.0, 11.0, 20.0], dtype=np.float32)
    out = np.clip(arr * vig + base * 0.78, 0, 255).astype(np.uint8)
    _G["analytic_bg"] = Image.fromarray(out)

    # Hero scene darkened slightly at center for ultra crisp text
    hero_arr = np.asarray(bg_big, dtype=np.float32)
    hy, hx = np.mgrid[0:1215, 0:2160].astype(np.float32)
    hnx = (hx - 1080.0) / 1080.0
    hny = (hy - 607.5) / 607.5
    center_dim = 1.0 - 0.48 * np.exp(-(hnx * hnx * 2.2 + hny * hny * 2.8))
    hero_out = np.clip(hero_arr * center_dim[..., None] * 0.88, 0, 255).astype(np.uint8)
    _G["hero_dim"] = Image.fromarray(hero_out)


def get_ken_burns_bg(t_norm: float, zoom_start=1.0, zoom_end=1.07, bright=True) -> Image.Image:
    src = _G["hero_dim"] if bright else _G["hero_big"]
    sw, sh = src.size
    zoom = zoom_start + (zoom_end - zoom_start) * clamp(t_norm)
    cw = int(W / zoom * (sw / W))
    ch = int(H / zoom * (sh / H))
    cw = min(cw, sw)
    ch = min(ch, sh)
    cx = sw // 2 + int(22 * math.sin(t_norm * math.pi))
    cy = sh // 2 - int(12 * t_norm)
    x0 = int(clamp(cx - cw // 2, 0, sw - cw))
    y0 = int(clamp(cy - ch // 2, 0, sh - ch))
    crop = src.crop((x0, y0, x0 + cw, y0 + ch))
    return crop.resize((W, H), Image.BILINEAR)


def draw_rounded_card(draw: ImageDraw.ImageDraw, box, radius=20, fill=CARD_BG,
                      outline=CARD_BORDER, width=2, accent_color=None, alpha=1.0):
    x0, y0, x1, y1 = [int(v) for v in box]
    f = (fill[0], fill[1], fill[2], int((fill[3] if len(fill) == 4 else 255) * alpha))
    o = (outline[0], outline[1], outline[2], int((outline[3] if len(outline) == 4 else 255) * alpha))
    draw.rounded_rectangle([x0, y0, x1, y1], radius=radius, fill=f, outline=o, width=width)
    if accent_color is not None and alpha > 0.05:
        ac = rgba(accent_color, 0.92 * alpha)
        draw.rounded_rectangle([x0 + 20, y0, x1 - 20, y0 + 4], radius=2, fill=ac)


def draw_pill(draw: ImageDraw.ImageDraw, x, y, text, font, bg_color, text_color,
              border_color=None, pad_x=18, pad_y=8, alpha=1.0, anchor="lt"):
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pw, ph = tw + pad_x * 2, th + pad_y * 2
    if anchor == "mt":
        x0, y0 = x - pw // 2, y
    elif anchor == "rt":
        x0, y0 = x - pw, y
    elif anchor == "mm":
        x0, y0 = x - pw // 2, y - ph // 2
    else:
        x0, y0 = x, y
    bg = (bg_color[0], bg_color[1], bg_color[2], int((bg_color[3] if len(bg_color) == 4 else 220) * alpha))
    bd = rgba(border_color, 0.85 * alpha) if border_color else None
    draw.rounded_rectangle([x0, y0, x0 + pw, y0 + ph], radius=ph // 2, fill=bg, outline=bd, width=2 if bd else 0)
    tx = x0 + pad_x - bbox[0]
    ty = y0 + pad_y - bbox[1]
    draw.text((tx, ty), text, font=font, fill=rgba(text_color, alpha))
    return pw, ph


def draw_text_centered(draw, cx, y, text, font, color, alpha=1.0):
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    draw.text((cx - tw / 2 - bbox[0], y - bbox[1]), text, font=font, fill=rgba(color, alpha))


def draw_text_right(draw, rx, y, text, font, color, alpha=1.0):
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    draw.text((rx - tw - bbox[0], y - bbox[1]), text, font=font, fill=rgba(color, alpha))


def draw_glow_circle(overlay: Image.Image, cx, cy, r, color, alpha=0.35):
    if alpha <= 0.01:
        return
    pad = int(r * 2.2)
    sz = pad * 2
    patch = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
    d = ImageDraw.Draw(patch)
    d.ellipse([pad - r, pad - r, pad + r, pad + r], fill=rgba(color, alpha))
    patch = patch.filter(ImageFilter.GaussianBlur(radius=r * 0.65))
    overlay.alpha_composite(patch, (int(cx - pad), int(cy - pad)))


def draw_hud(img: Image.Image, t_global: float, total_sec: float, chapter_label: str, show_hud: float = 1.0):
    if show_hud <= 0.01:
        return
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    # Top progress bar
    prog = clamp(t_global / max(total_sec, 1e-6))
    d.rectangle([0, 0, W, 4], fill=(22, 34, 56, int(190 * show_hud)))
    bar_w = int(W * prog)
    if bar_w > 0:
        d.rectangle([0, 0, bar_w, 4], fill=rgba(CYAN, 0.95 * show_hud))
        d.rectangle([max(0, bar_w - 60), 0, bar_w, 4], fill=rgba(MINT, 1.0 * show_hud))

    # Top-left wordmark + chapter pill
    f_brand = get_font("bold", 20)
    f_chap = get_font("mono", 17)
    draw_pill(d, 54, 28, "CHORUS-GRAD", f_brand, (12, 24, 44, 215), CYAN,
              border_color=CYAN, pad_x=16, pad_y=7, alpha=show_hud)
    d.text((254, 37), chapter_label, font=f_chap, fill=rgba(TEXT_DIM, show_hud))

    # Top-right zero-overhead live status pill
    pulse = 0.65 + 0.35 * math.sin(t_global * 3.5)
    f_badge = get_font("mono", 17)
    pw, ph = draw_pill(d, W - 54, 28, "    1.0x LM-HEAD INFERENCE FLOPs", f_badge,
                       (12, 24, 44, 215), MINT, border_color=(40, 120, 115),
                       pad_x=18, pad_y=7, alpha=show_hud, anchor="rt")
    # pulsing dot cleanly inside left margin of pill
    dot_x = W - 54 - pw + 22
    dot_y = 28 + ph // 2
    d.ellipse([dot_x - 5, dot_y - 5, dot_x + 5, dot_y + 5], fill=rgba(MINT, pulse * show_hud))

    img.alpha_composite(ov)


def split_subtitles(narration: str, speak_start: float, speak_end: float):
    # Split into crisp visual chunks (sentences / clauses) proportional to character length
    raw_parts = []
    for sent in narration.replace(" — ", " —|").split(". "):
        sent = sent.strip()
        if not sent:
            continue
        if not sent.endswith("."):
            sent += "."
        # Further split long sentences (> 98 chars) on em-dash or colon or comma near middle
        if len(sent) > 105:
            if " —|" in sent:
                a, b = sent.split(" —|", 1)
                raw_parts.extend([a.strip() + " —", b.strip()])
            elif ": " in sent:
                a, b = sent.split(": ", 1)
                raw_parts.extend([a.strip() + ":", b.strip()])
            else:
                mid = len(sent) // 2
                idx = sent.find(", ", mid - 25)
                if idx != -1 and idx < len(sent) - 18:
                    raw_parts.extend([sent[:idx + 1].strip(), sent[idx + 2:].strip()])
                else:
                    raw_parts.append(sent.replace(" —|", " — "))
        else:
            raw_parts.append(sent.replace(" —|", " — "))

    total_chars = sum(max(len(p), 1) for p in raw_parts)
    dur = max(speak_end - speak_start, 0.5)
    cues = []
    cur = speak_start
    for p in raw_parts:
        seg = dur * (len(p) / total_chars)
        cues.append((cur, cur + seg, p))
        cur += seg
    return cues


def draw_subtitle(img: Image.Image, t_global: float, cues):
    active = None
    for s, e, txt in cues:
        if s - 0.08 <= t_global <= e + 0.15:
            fade_in = clamp((t_global - (s - 0.08)) / 0.18)
            fade_out = clamp(((e + 0.15) - t_global) / 0.18)
            active = (txt, min(fade_in, fade_out))
            break
    if not active:
        return
    txt, alpha = active
    if alpha <= 0.02:
        return

    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    font = get_font("medium", 27)
    bbox = d.textbbox((0, 0), txt, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]

    # Wrap to 2 lines if wider than 1520px
    lines = [txt]
    if tw > 1520:
        words = txt.split()
        mid = len(words) // 2
        lines = [" ".join(words[:mid]), " ".join(words[mid:])]

    line_sizes = [d.textbbox((0, 0), ln, font=font) for ln in lines]
    max_w = max(b[2] - b[0] for b in line_sizes)
    line_h = 36
    box_w = max_w + 56
    box_h = len(lines) * line_h + 24
    x0 = (W - box_w) // 2
    y0 = H - 34 - box_h

    d.rounded_rectangle([x0, y0, x0 + box_w, y0 + box_h], radius=16,
                        fill=(6, 10, 18, int(218 * alpha)),
                        outline=(44, 68, 104, int(170 * alpha)), width=1)
    for i, (ln, b) in enumerate(zip(lines, line_sizes)):
        lw = b[2] - b[0]
        lx = W // 2 - lw / 2 - b[0]
        ly = y0 + 13 + i * line_h - b[1]
        d.text((lx, ly), ln, font=font, fill=rgba(TEXT_PRI, 0.96 * alpha))
    img.alpha_composite(ov)


# -----------------------------------------------------------------------------
# SUPERSAMPLED 2X CHART ENGINE
# -----------------------------------------------------------------------------
def render_chart_2x(w, h, x_range, y_range, series_list, progress: float,
                    title="", subtitle="", x_label="", y_label="",
                    x_ticks=None, y_ticks=None, shaded_zone=None,
                    callout=None, bridge=None):
    """
    Renders an ultra-sharp 2x supersampled animated line chart with LANCZOS downsample.
    series_list items: dict(xs, ys, color, label, width=5, dashed=False, start_p=0.0, end_p=1.0, end_badge=None)
    """
    S = 2
    cw, ch = w * S, h * S
    canvas = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    d = ImageDraw.Draw(canvas)

    # Card container
    d.rounded_rectangle([0, 0, cw - 1, ch - 1], radius=22 * S,
                        fill=(12, 20, 35, 232), outline=(34, 54, 86, 235), width=2 * S)
    d.rounded_rectangle([24 * S, 0, cw - 24 * S, 4 * S], radius=2 * S, fill=rgba(CYAN, 0.75))

    # Header
    f_title = get_font("bold", 25 * S)
    f_sub = get_font("regular", 17 * S)
    f_axis = get_font("mono", 15 * S)
    f_label = get_font("medium", 17 * S)
    f_leg = get_font("bold", 16 * S)

    d.text((34 * S, 22 * S), title, font=f_title, fill=rgba(TEXT_PRI, 1.0))
    if subtitle:
        d.text((34 * S, 54 * S), subtitle, font=f_sub, fill=rgba(TEXT_DIM, 1.0))

    # Dedicated clean horizontal Legend row right below subtitle (zero overlap!)
    ly = 84 * S
    lx = 34 * S
    for ser in series_list:
        if not ser.get("label"):
            continue
        lbl = ser["label"]
        d.line([(lx, ly + 10 * S), (lx + 22 * S, ly + 10 * S)], fill=rgba(ser["color"], 1.0), width=4 * S)
        lx += 30 * S
        d.text((lx, ly), lbl, font=f_leg, fill=rgba(TEXT_SEC, 0.96))
        bb = d.textbbox((0, 0), lbl, font=f_leg)
        lx += (bb[2] - bb[0]) + 28 * S

    # Plot area
    px0, py0 = 96 * S, 134 * S
    px1, py1 = cw - 42 * S, ch - 74 * S
    pw, ph = px1 - px0, py1 - py0

    xmin, xmax = x_range
    ymin, ymax = y_range

    def to_px(xv, yv):
        fx = (xv - xmin) / max(xmax - xmin, 1e-9)
        fy = (yv - ymin) / max(ymax - ymin, 1e-9)
        return px0 + fx * pw, py1 - fy * ph

    # Shaded zone (e.g., Cooldown Cliff)
    if shaded_zone is not None:
        zx0, zx1, z_col, z_txt, z_p = shaded_zone
        za = ease_out_cubic(clamp((progress - z_p) / 0.16))
        if za > 0.01:
            sx0, _ = to_px(zx0, ymin)
            sx1, _ = to_px(zx1, ymin)
            d.rectangle([sx0, py0, sx1, py1], fill=rgba(z_col, 0.14 * za))
            d.line([(sx0, py0), (sx0, py1)], fill=rgba(z_col, 0.55 * za), width=2 * S)
            f_z = get_font("mono", 15 * S)
            d.text((sx0 + 10 * S, py0 + 10 * S), z_txt, font=f_z, fill=rgba(z_col, 0.95 * za))

    # Grid & Ticks
    if y_ticks:
        for yv in y_ticks:
            _, py = to_px(xmin, yv)
            d.line([(px0, py), (px1, py)], fill=(35, 52, 78, 130), width=1 * S)
            lbl = f"{yv:.2f}"
            b = d.textbbox((0, 0), lbl, font=f_axis)
            d.text((px0 - 12 * S - (b[2] - b[0]), py - (b[3] - b[1]) / 2 - b[1]),
                   lbl, font=f_axis, fill=rgba(TEXT_DIM, 0.95))
    if x_ticks:
        for xv, xlbl in x_ticks:
            px, _ = to_px(xv, ymin)
            d.line([(px, py0), (px, py1)], fill=(30, 44, 68, 95), width=1 * S)
            b = d.textbbox((0, 0), xlbl, font=f_axis)
            d.text((px - (b[2] - b[0]) / 2, py1 + 12 * S), xlbl, font=f_axis, fill=rgba(TEXT_DIM, 0.95))

    # Axes spines
    d.line([(px0, py1), (px1, py1)], fill=(70, 96, 134, 210), width=2 * S)
    d.line([(px0, py0), (px0, py1)], fill=(70, 96, 134, 210), width=2 * S)

    if x_label:
        b = d.textbbox((0, 0), x_label, font=f_label)
        d.text(((px0 + px1) / 2 - (b[2] - b[0]) / 2, ch - 34 * S), x_label, font=f_label, fill=rgba(TEXT_SEC, 0.9))
    if y_label:
        d.text((22 * S, py0 - 28 * S), y_label, font=f_axis, fill=rgba(TEXT_SEC, 0.85))

    # Series curves (animated left-to-right, strictly clipped inside plot rectangle!)
    plot_layer = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    pd = ImageDraw.Draw(plot_layer)
    pending_badges = []

    for ser in series_list:
        xs, ys = ser["xs"], ser["ys"]
        if len(xs) < 2:
            continue
        sp = ser.get("start_p", 0.0)
        ep = ser.get("end_p", 0.85)
        loc_p = ease_out_cubic(clamp((progress - sp) / max(ep - sp, 1e-6)))
        if loc_p <= 0.005:
            continue

        # Interpolate polyline up to fraction loc_p of x range
        pts = [to_px(x, y) for x, y in zip(xs, ys)]
        n_seg = len(pts) - 1
        target_f = loc_p * n_seg
        idx = int(target_f)
        frac = target_f - idx
        vis_pts = pts[:idx + 1]
        if idx < n_seg:
            p0, p1 = pts[idx], pts[idx + 1]
            vis_pts.append((p0[0] + (p1[0] - p0[0]) * frac, p0[1] + (p1[1] - p0[1]) * frac))

        col = ser["color"]
        lw = int(ser.get("width", 4) * S)
        dashed = ser.get("dashed", False)

        # Glow under primary highlight curves
        if ser.get("glow", False) and len(vis_pts) >= 2:
            pd.line(vis_pts, fill=rgba(col, 0.24), width=lw + 10 * S, joint="curve")

        if dashed:
            dash_len = 14 * S
            gap_len = 9 * S
            acc = 0.0
            for i in range(len(vis_pts) - 1):
                ax, ay = vis_pts[i]
                bx, by = vis_pts[i + 1]
                seg_l = math.hypot(bx - ax, by - ay)
                if seg_l < 1e-3:
                    continue
                pos = 0.0
                while pos < seg_l:
                    cycle = (acc + pos) % (dash_len + gap_len)
                    if cycle < dash_len:
                        step = min(dash_len - cycle, seg_l - pos)
                        t0 = pos / seg_l
                        t1 = (pos + step) / seg_l
                        pd.line([(ax + (bx - ax) * t0, ay + (by - ay) * t0),
                                 (ax + (bx - ax) * t1, ay + (by - ay) * t1)],
                                fill=rgba(col, 0.92), width=lw)
                        pos += step
                    else:
                        pos += min((dash_len + gap_len) - cycle, seg_l - pos)
                acc += seg_l
        else:
            if len(vis_pts) >= 2:
                pd.line(vis_pts, fill=rgba(col, 0.98), width=lw, joint="curve")

        # Glowing head dot at drawing frontier
        hx, hy = vis_pts[-1]
        r_dot = int((6 if ser.get("glow") else 4.5) * S)
        pd.ellipse([hx - r_dot - 3 * S, hy - r_dot - 3 * S, hx + r_dot + 3 * S, hy + r_dot + 3 * S],
                   fill=rgba(col, 0.30))
        pd.ellipse([hx - r_dot, hy - r_dot, hx + r_dot, hy + r_dot], fill=rgba(col, 1.0))

        # Queue end value badge to draw ABOVE all curves
        if ser.get("end_badge") and loc_p > 0.92:
            ba = clamp((loc_p - 0.92) / 0.08)
            pending_badges.append((hx, hy, col, ser["end_badge"], ba))

    # Strictly crop plot_layer to plot box (plus small margin for dots) so high early values never leak!
    clip_box = (int(px0 - 4 * S), int(py0 - 4 * S), int(px1 + 12 * S), int(py1 + 12 * S))
    clipped = plot_layer.crop(clip_box)
    canvas.alpha_composite(clipped, (clip_box[0], clip_box[1]))

    # Draw queued end badges cleanly on top of all curves
    for hx, hy, col, badge_spec, ba in pending_badges:
        if len(badge_spec) == 3:
            b_txt, dx_off, dy_off = badge_spec
        else:
            b_txt, dy_off = badge_spec
            dx_off = -12
        b_font = get_font("mono", 15 * S)
        bb = d.textbbox((0, 0), b_txt, font=b_font)
        bw, bh = bb[2] - bb[0] + 18 * S, bb[3] - bb[1] + 10 * S
        bx0 = min(hx + dx_off * S - bw, px1 - bw - 6 * S)
        by0 = clamp(hy + dy_off * S - bh // 2, py0 + 6 * S, py1 - bh - 4 * S)
        d.rounded_rectangle([bx0, by0, bx0 + bw, by0 + bh], radius=8 * S,
                            fill=(8, 14, 26, int(242 * ba)), outline=rgba(col, 0.95 * ba), width=2 * S)
        d.text((bx0 + 9 * S - bb[0], by0 + 5 * S - bb[1]), b_txt, font=b_font, fill=rgba(col, ba))

    # Horizontal token-efficiency bridge (Scene 4)
    if bridge is not None:
        bx_a, bx_b, by_val, b_txt, b_col, b_p = bridge
        ba = ease_out_cubic(clamp((progress - b_p) / 0.16))
        if ba > 0.01:
            ax, ay = to_px(bx_a, by_val)
            bx, _ = to_px(bx_b, by_val)
            cur_bx = ax + (bx - ax) * ba
            d.line([(ax, ay), (cur_bx, ay)], fill=rgba(b_col, 0.95 * ba), width=3 * S)
            # end caps
            d.ellipse([ax - 6 * S, ay - 6 * S, ax + 6 * S, ay + 6 * S], fill=rgba(b_col, ba))
            d.ellipse([cur_bx - 6 * S, ay - 6 * S, cur_bx + 6 * S, ay + 6 * S], fill=rgba(b_col, ba))
            # label pill above bridge
            bf = get_font("bold", 17 * S)
            bb = d.textbbox((0, 0), b_txt, font=bf)
            bw, bh = bb[2] - bb[0] + 24 * S, bb[3] - bb[1] + 12 * S
            mx = (ax + bx) / 2
            my = ay - bh - 12 * S
            d.rounded_rectangle([mx - bw / 2, my, mx + bw / 2, my + bh], radius=10 * S,
                                fill=(10, 26, 36, int(238 * ba)), outline=rgba(b_col, 0.95 * ba), width=2 * S)
            d.text((mx - (bb[2] - bb[0]) / 2 - bb[0], my + 6 * S - bb[1]), b_txt, font=bf, fill=rgba(b_col, ba))

    # Callout box (e.g., Cooldown Collapse)
    if callout is not None:
        cx_v, cy_v, c_txt, c_col, c_p = callout
        ca = ease_out_back(clamp((progress - c_p) / 0.18))
        if ca > 0.02:
            px, py = to_px(cx_v, cy_v)
            cf = get_font("bold", 18 * S)
            bb = d.textbbox((0, 0), c_txt, font=cf)
            bw, bh = bb[2] - bb[0] + 26 * S, bb[3] - bb[1] + 14 * S
            bx0 = px - bw / 2
            by0 = py - bh / 2
            d.rounded_rectangle([bx0, by0, bx0 + bw, by0 + bh], radius=10 * S,
                                fill=(34, 12, 22, int(238 * clamp(ca))),
                                outline=rgba(c_col, 0.95 * clamp(ca)), width=2 * S)
            d.text((bx0 + 13 * S - bb[0], by0 + 7 * S - bb[1]), c_txt, font=cf, fill=rgba(c_col, clamp(ca)))

    return canvas.resize((w, h), Image.LANCZOS)


# -----------------------------------------------------------------------------
# SCENE 1: THE DUAL VOCABULARY BOTTLENECK (0.0 -> 18.51s)
# -----------------------------------------------------------------------------
def render_scene1(t: float, dur: float) -> Image.Image:
    # Hero background with gentle zoom
    bg = get_ken_burns_bg(t / max(dur, 1), zoom_start=1.00, zoom_end=1.08, bright=True)
    img = bg.convert("RGBA")
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    # Phase A (0 -> 4.5s): Center Hero Title Lockup, then smoothly lifts upward (4.5 -> 5.8s)
    intro_a = ease_out_cubic(clamp(t / 1.2))
    lift_p = ease_in_out_cubic(clamp((t - 4.0) / 1.1))

    title_y = int(340 - 215 * lift_p)
    title_sz = int(124 - 46 * lift_p)
    sub_y = int(490 - 265 * lift_p)
    sub_sz = int(34 - 8 * lift_p)

    # Subtle cyan aurora behind title
    draw_glow_circle(ov, W // 2, title_y + 45, 190, CYAN, alpha=0.16 * intro_a)

    f_title = get_font("black", title_sz)
    f_sub = get_font("medium", sub_sz)
    draw_text_centered(d, W // 2, title_y, "CHORUS-GRAD", f_title, TEXT_PRI, intro_a)

    # Glowing underline accent
    line_w = int((340 - 110 * lift_p) * ease_out_cubic(clamp((t - 0.35) / 0.9)))
    if line_w > 4:
        uy = title_y + title_sz + 14
        d.rounded_rectangle([W // 2 - line_w, uy, W // 2 + line_w, uy + 5], radius=3, fill=rgba(CYAN, 0.9 * intro_a))

    sub_a = ease_out_cubic(clamp((t - 0.55) / 1.0))
    draw_text_centered(d, W // 2, sub_y,
                       "Escaping the Vocabulary Bottleneck Without Paying at Inference",
                       f_sub, TEXT_SEC, sub_a)

    # Subtle paper meta tag during opening only
    meta_a = ease_out_cubic(clamp((t - 1.1) / 0.9)) * (1.0 - lift_p)
    if meta_a > 0.02:
        draw_pill(d, W // 2, 570, "ZERO EXTRA LM-HEAD FLOPs   •   SCALED FROM 142M TO 1B DENSE & MoE",
                  get_font("mono", 19), (12, 24, 42, 210), MINT,
                  border_color=(42, 130, 128), pad_x=24, pad_y=10, alpha=meta_a, anchor="mt")

    # Phase B (4.6s -> 18.5s): Dual Bottleneck Diagnostic Cards
    card_l_p = ease_out_cubic(clamp((t - 4.7) / 0.9))
    card_r_p = ease_out_cubic(clamp((t - 7.8) / 0.9))

    if card_l_p > 0.01:
        y_off = int((1.0 - card_l_p) * 50)
        box_l = (110, 300 + y_off, 920, 790 + y_off)
        draw_rounded_card(d, box_l, radius=24, accent_color=CORAL, alpha=card_l_p)
        draw_pill(d, 150, 336 + y_off, "FORWARD BOTTLENECK", get_font("mono", 17),
                  (56, 18, 30, 220), CORAL, border_color=CORAL, pad_x=14, pad_y=6, alpha=card_l_p)
        d.text((150, 388 + y_off), "Rank-d Softmax Squeeze", font=get_font("bold", 34),
               fill=rgba(TEXT_PRI, card_l_p))
        d.text((150, 434 + y_off), "One narrow d-dim door for V = 50,304 vocabulary logits",
               font=get_font("regular", 21), fill=rgba(TEXT_SEC, card_l_p))

        # Animated bottleneck prism schematic inside left card
        cx_l = 515
        cy_l = 605 + y_off
        # Left wide V bar -> narrow d neck -> right V logits
        # Draw flowing rays converging into narrow door
        ray_p = ease_out_cubic(clamp((t - 5.2) / 1.4))
        for k in range(-4, 5):
            y_src = cy_l + k * 24
            y_mid = cy_l + k * 4.5
            d.line([(210, y_src), (cx_l - 42, y_mid)], fill=rgba(CORAL, 0.35 * card_l_p * ray_p), width=3)
            d.line([(cx_l + 42, y_mid), (820, y_src)], fill=rgba(SLATE, 0.30 * card_l_p * ray_p), width=3)
            # animated token dot
            phase = ((t * 0.75 + (k + 4) * 0.11) % 1.0)
            if phase < 0.5:
                f = phase * 2.0
                px = 210 + (cx_l - 42 - 210) * f
                py = y_src + (y_mid - y_src) * f
            else:
                f = (phase - 0.5) * 2.0
                px = (cx_l + 42) + (820 - (cx_l + 42)) * f
                py = y_mid + (y_src - y_mid) * f
            d.ellipse([px - 4, py - 4, px + 4, py + 4], fill=rgba(CORAL, 0.9 * card_l_p * ray_p))

        # Narrow doorway box
        d.rounded_rectangle([cx_l - 54, cy_l - 38, cx_l + 54, cy_l + 38], radius=12,
                            fill=(46, 16, 28, int(235 * card_l_p)), outline=rgba(CORAL, card_l_p), width=3)
        draw_text_centered(d, cx_l, cy_l - 22, "rank <= d", get_font("mono", 18), CORAL, card_l_p)
        draw_text_centered(d, cx_l, cy_l + 4, "d << V", get_font("mono", 17), TEXT_PRI, card_l_p)

        d.text((155, 725 + y_off), "V = 50,304 tokens", font=get_font("mono", 17), fill=rgba(TEXT_DIM, card_l_p))
        draw_text_right(d, 875, 725 + y_off, "Limits expressivity & multi-modal logits",
                        get_font("medium", 18), CORAL, card_l_p)

    if card_r_p > 0.01:
        y_off = int((1.0 - card_r_p) * 50)
        box_r = (1000, 300 + y_off, 1810, 790 + y_off)
        draw_rounded_card(d, box_r, radius=24, accent_color=AMBER, alpha=card_r_p)
        draw_pill(d, 1040, 336 + y_off, "BACKWARD BOTTLENECK", get_font("mono", 17),
                  (54, 38, 12, 220), AMBER, border_color=AMBER, pad_x=14, pad_y=6, alpha=card_r_p)
        d.text((1040, 388 + y_off), "98.6% Gradient Energy Lost", font=get_font("bold", 34),
               fill=rgba(TEXT_PRI, card_r_p))
        d.text((1040, 434 + y_off), "Null-space projection annihilates logit gradients (Eq. 10)",
               font=get_font("regular", 21), fill=rgba(TEXT_SEC, card_r_p))

        # Supersampled 2x radial gauge on left + explanation on right
        gauge_p = ease_out_cubic(clamp((t - 8.3) / 1.8))
        val_pct = 98.6 * gauge_p
        g_sz = 230
        g2 = Image.new("RGBA", (g_sz * 2, g_sz * 2), (0, 0, 0, 0))
        gd = ImageDraw.Draw(g2)
        pad = 24
        gd.arc([pad, pad, g_sz * 2 - pad, g_sz * 2 - pad], 0, 360, fill=(38, 52, 78, 180), width=28)
        sweep = 360.0 * (val_pct / 100.0)
        gd.arc([pad, pad, g_sz * 2 - pad, g_sz * 2 - pad], -90, -90 + sweep, fill=rgba(AMBER, 0.96), width=28)
        # tiny surviving cyan sliver
        if gauge_p > 0.85:
            gd.arc([pad, pad, g_sz * 2 - pad, g_sz * 2 - pad], -90 + sweep, -90 + 360, fill=rgba(CYAN, 1.0), width=28)
        g_img = g2.resize((g_sz, g_sz), Image.LANCZOS)
        ov.alpha_composite(g_img, (1070, 500 + y_off))

        draw_text_centered(d, 1070 + g_sz // 2, 582 + y_off, f"{val_pct:.1f}%",
                           get_font("bold", 42), AMBER, card_r_p)
        draw_text_centered(d, 1070 + g_sz // 2, 634 + y_off, "LOST IN NULL SPACE",
                           get_font("mono", 14), TEXT_DIM, card_r_p)

        # Stats beside gauge
        sx = 1345
        d.text((sx, 530 + y_off), "Measured @ 330M 40-TPP:", font=get_font("mono", 17), fill=rgba(TEXT_DIM, card_r_p))
        d.text((sx, 566 + y_off), "|| Pi_perp  grad_z L ||", font=get_font("mono", 21), fill=rgba(AMBER, card_r_p))
        d.line([(sx, 598 + y_off), (sx + 320, 598 + y_off)], fill=rgba(TEXT_DIM, 0.7 * card_r_p), width=2)
        d.text((sx + 56, 608 + y_off), "|| grad_z L ||", font=get_font("mono", 21), fill=rgba(TEXT_PRI, card_r_p))
        d.text((sx, 666 + y_off), "Only ~1.4% survives backprop", font=get_font("bold", 22), fill=rgba(CYAN, card_r_p))
        d.text((sx, 700 + y_off), "into the Transformer backbone.", font=get_font("regular", 20), fill=rgba(TEXT_SEC, card_r_p))

    # Phase C (13.4s -> 18.5s): Solution Hero Strip
    sol_p = ease_out_back(clamp((t - 13.4) / 0.9))
    if sol_p > 0.02:
        a = clamp(sol_p)
        y_bar = int(832 + (1.0 - a) * 28)
        d.rounded_rectangle([240, y_bar, W - 240, y_bar + 74], radius=37,
                            fill=(8, 32, 46, int(235 * a)), outline=rgba(CYAN, 0.95 * a), width=2)
        draw_text_centered(d, W // 2, y_bar + 21,
                           "CHORUS-GRAD  •  Breaks Both Bottlenecks at Strictly 1.0x LM-Head Inference FLOPs",
                           get_font("bold", 26), MINT, a)

    img.alpha_composite(ov)
    return img


# -----------------------------------------------------------------------------
# SCENE 2: THE DILEMMA & THE OFFLOADING TRAP (18.51s -> 35.41s)
# -----------------------------------------------------------------------------
def render_scene2(t: float, dur: float) -> Image.Image:
    img = _G["analytic_bg"].copy().convert("RGBA")
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    data = _G["data"]

    # Header
    ha = ease_out_cubic(clamp(t / 0.7))
    d.text((64, 96), "Why Prior Fixes Stall: The Tradeoff & The Offloading Trap",
           font=get_font("bold", 42), fill=rgba(TEXT_PRI, ha))
    d.text((64, 150), "Controlled 142M ClimbMix ablation (1.05B tokens, 4,000 steps, WSD cooldown at step 3,200)",
           font=get_font("regular", 22), fill=rgba(TEXT_DIM, ha))

    # Left column: Two Dilemma Cards
    c1_p = ease_out_cubic(clamp((t - 0.7) / 0.9))
    if c1_p > 0.01:
        y0 = 212 + int((1 - c1_p) * 32)
        draw_rounded_card(d, (64, y0, 740, y0 + 286), radius=20, accent_color=AMBER, alpha=c1_p)
        draw_pill(d, 96, y0 + 28, "APPROACH 1  •  MULTI-PROJECTION HEADS", get_font("mono", 15),
                  (52, 36, 14, 220), AMBER, border_color=AMBER, pad_x=14, pad_y=5, alpha=c1_p)
        d.text((96, y0 + 74), "Twin / Dual Heads (e.g. onona)", font=get_font("bold", 28), fill=rgba(TEXT_PRI, c1_p))
        d.text((96, y0 + 122), "• 2.0x LM-Head inference FLOPs on every token", font=get_font("medium", 21), fill=rgba(CORAL, c1_p))
        d.text((96, y0 + 158), "• Extra vocabulary projection doubles serving memory BW", font=get_font("regular", 20), fill=rgba(TEXT_SEC, c1_p))
        d.text((96, y0 + 194), "• Regresses on 1B MoE (-0.014 nats vs Std MoE)", font=get_font("medium", 21), fill=rgba(CORAL, c1_p))
        d.text((96, y0 + 236), "Verdict: Pays a permanent serving tax & hurts MoE.", font=get_font("mono", 16), fill=rgba(AMBER, c1_p))

    c2_p = ease_out_cubic(clamp((t - 5.8) / 0.9))
    if c2_p > 0.01:
        y0 = 532 + int((1 - c2_p) * 32)
        draw_rounded_card(d, (64, y0, 740, y0 + 346), radius=20, accent_color=CORAL, alpha=c2_p)
        draw_pill(d, 96, y0 + 28, "APPROACH 2  •  TRAINING-ONLY WIDE HEADS", get_font("mono", 15),
                  (56, 18, 30, 220), CORAL, border_color=CORAL, pad_x=14, pad_y=5, alpha=c2_p)
        d.text((96, y0 + 74), "The Offloading Trap (Discovered)", font=get_font("bold", 28), fill=rgba(TEXT_PRI, c2_p))
        d.text((96, y0 + 122), "• Wide aux head carries hard logit discrimination", font=get_font("regular", 20), fill=rgba(TEXT_SEC, c2_p))
        d.text((96, y0 + 158), "• Base head coasts on the training plateau", font=get_font("regular", 20), fill=rgba(TEXT_SEC, c2_p))
        d.text((96, y0 + 194), "• Annealing wide branch triggers a +0.30 nat cliff!", font=get_font("bold", 21), fill=rgba(CORAL, c2_p))
        d.rounded_rectangle([96, y0 + 242, 706, y0 + 318], radius=12,
                            fill=(36, 14, 24, int(210 * c2_p)), outline=rgba(CORAL, 0.7 * c2_p), width=1)
        d.text((116, y0 + 256), "ResidWide: 3.3340   |   ResidPostSM: 3.1259", font=get_font("mono", 18), fill=rgba(CORAL, c2_p))
        d.text((116, y0 + 286), "vs Std 16L: 3.0311   |   CHORUS-GRAD: 2.9986", font=get_font("mono", 18), fill=rgba(CYAN, c2_p))

    # Right panel: Real H100 animated validation loss chart showing Cooldown Cliff!
    chart_p = clamp((t - 2.0) / 11.5)
    series = [
        dict(xs=data["p2_std"][0], ys=data["p2_std"][1], color=SLATE, label="Std 16L",
             width=3.5, dashed=True, start_p=0.0, end_p=0.68, end_badge=("3.031", -16)),
        dict(xs=data["p2_rpost"][0], ys=data["p2_rpost"][1], color=ORANGE, label="ResidPostSM",
             width=3.5, start_p=0.22, end_p=0.78, end_badge=("3.126", -18)),
        dict(xs=data["p2_rwide"][0], ys=data["p2_rwide"][1], color=CORAL, label="ResidWide (Trap)",
             width=4.5, glow=True, start_p=0.22, end_p=0.82, end_badge=("3.334 (+0.30!)", -24)),
        dict(xs=data["p2_champ"][0], ys=data["p2_champ"][1], color=CYAN, label="CHORUS-GRAD",
             width=5.0, glow=True, start_p=0.45, end_p=0.95, end_badge=("2.999 (-0.033)", 22)),
    ]
    chart = render_chart_2x(
        1080, 666,
        x_range=(400, 4150), y_range=(2.95, 3.85),
        series_list=series, progress=chart_p,
        title="142M Served Val Loss: Cooldown Collapse vs CHORUS-GRAD",
        subtitle="Real H100 ClimbMix logs  •  Lower is better (nats)",
        x_label="Training Step (WSD Cooldown starts at Step 3,200)",
        y_label="Served Val Loss (nats)",
        x_ticks=[(500, "500"), (1500, "1.5k"), (2500, "2.5k"), (3200, "3.2k"), (4000, "4.0k")],
        y_ticks=[3.00, 3.20, 3.40, 3.60, 3.80],
        shaded_zone=(3200, 4050, CORAL, "ANNEAL / COOLDOWN", 0.56),
        callout=(3580, 3.55, "OFFLOADING TRAP: +0.30 NATS CLIFF", CORAL, 0.72),
    )
    ov.alpha_composite(chart, (776, 212))
    img.alpha_composite(ov)
    return img


# -----------------------------------------------------------------------------
# SCENE 3: THE CHORUS-GRAD ARCHITECTURE (35.41s -> 59.11s)
# -----------------------------------------------------------------------------
def render_scene3(t: float, dur: float) -> Image.Image:
    img = _G["analytic_bg"].copy().convert("RGBA")
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    ha = ease_out_cubic(clamp(t / 0.7))
    d.text((64, 94), "CHORUS-GRAD: Asymmetric Input Memory + Rank-Lifted Folding Head",
           font=get_font("bold", 40), fill=rgba(TEXT_PRI, ha))
    d.text((64, 146), "Zero extra output matmuls at serving  •  Host-offloadable multi-granularity memory + 2-scalar Sigsoftmax",
           font=get_font("regular", 21), fill=rgba(TEXT_DIM, ha))

    # Timing beats synced to narration:
    # 0.0 -> 3.0s: Overview backbone appears
    # 2.8 -> 11.0s: Pillar 1 (Chorus-PLE) lights up + animated packets flow into odd layers
    # 10.5 -> 18.0s: Pillar 2 (Grad-Tied Residual + 2-Scalar Sigsoftmax) lights up + backward gradient waves
    # 18.0 -> 23.7s: Serving Fold! Training branches algebraically fold into 1 standard LM head!
    p_spine = ease_out_cubic(clamp((t - 0.3) / 0.9))
    p_left = ease_out_cubic(clamp((t - 2.6) / 1.0))
    p_right = ease_out_cubic(clamp((t - 10.2) / 1.0))
    p_fold = ease_in_out_cubic(clamp((t - 17.8) / 1.4))

    # --- LEFT PILLAR: CHORUS-PLE (x=64..620) ---
    if p_left > 0.01:
        draw_rounded_card(d, (64, 210, 624, 874), radius=22, accent_color=CYAN, alpha=p_left)
        draw_pill(d, 94, 238, "PILLAR 1  •  INPUT SIDE", get_font("mono", 15),
                  (10, 42, 54, 225), CYAN, border_color=CYAN, pad_x=14, pad_y=5, alpha=p_left)
        d.text((94, 282), "Chorus-PLE Memory", font=get_font("bold", 30), fill=rgba(TEXT_PRI, p_left))
        d.text((94, 322), "1 upfront host-memory fetch per token", font=get_font("regular", 19), fill=rgba(TEXT_SEC, p_left))

        # Three stacked n-gram memory tables
        tables = [
            ("Unigram Token Table", "O(1) lookup • exact token id", CYAN),
            ("Bigram / Suffix Hash", "Multi-head prime hashing", MINT),
            ("Host RAM / NVMe Offload", "0 GPU HBM • async prefetch", VIOLET),
        ]
        for i, (tn, ts, tc) in enumerate(tables):
            tp = ease_out_cubic(clamp((t - (3.3 + i * 0.5)) / 0.6))
            ty = 374 + i * 94
            d.rounded_rectangle([94, ty, 594, ty + 76], radius=14,
                                fill=(18, 30, 50, int(230 * tp)), outline=rgba(tc, 0.85 * tp), width=2)
            d.text((116, ty + 14), tn, font=get_font("bold", 21), fill=rgba(tc, tp))
            d.text((116, ty + 43), ts, font=get_font("mono", 15), fill=rgba(TEXT_SEC, tp))

        # Contextual RMS Gating formula box
        gp = ease_out_cubic(clamp((t - 6.0) / 0.8))
        d.rounded_rectangle([94, 672, 594, 838], radius=16,
                            fill=(8, 28, 40, int(230 * gp)), outline=rgba(MINT, 0.8 * gp), width=2)
        d.text((116, 690), "Contextual RMS Gating (Odd Layers)", font=get_font("bold", 20), fill=rgba(MINT, gp))
        d.text((116, 728), "g_l = sigmoid( RMS(h_l) . RMS(k_l) / sqrt(d) )", font=get_font("mono", 16), fill=rgba(TEXT_PRI, gp))
        d.text((116, 764), "h_l <- h_l + g_l * V_l(e_mem)", font=get_font("mono", 17), fill=rgba(CYAN, gp))
        d.text((116, 800), "Zero router conflict in MoE; zero LM-head cost.", font=get_font("regular", 16), fill=rgba(TEXT_DIM, gp))

    # --- CENTER SPINE: TRANSFORMER BACKBONE (x=720..1180) ---
    if p_spine > 0.01:
        draw_rounded_card(d, (720, 210, 1180, 874), radius=22, accent_color=SLATE, alpha=p_spine)
        draw_text_centered(d, 950, 238, "TRANSFORMER BACKBONE", get_font("mono", 16), TEXT_DIM, p_spine)
        draw_text_centered(d, 950, 266, "Standard Attention + FFN / MoE", get_font("bold", 24), TEXT_PRI, p_spine)

        layers = [
            ("Layer 1  (Odd)", True),
            ("Layer 2  (Even)", False),
            ("Layer 3  (Odd)", True),
            ("  ...  ", False),
            ("Layer L-1 (Odd)", True),
            ("Layer L  (Final)", False),
        ]
        layer_ys = []
        for idx, (lname, is_odd) in enumerate(layers):
            ly = 324 + idx * 82
            layer_ys.append((ly + 30, is_odd))
            if lname.strip() == "...":
                draw_text_centered(d, 950, ly + 16, "•   •   •", get_font("bold", 26), TEXT_DIM, p_spine)
                continue
            bc = CYAN if (is_odd and p_left > 0.3) else (62, 84, 118)
            bf = (16, 34, 52, int(230 * p_spine)) if (is_odd and p_left > 0.3) else (20, 29, 46, int(220 * p_spine))
            d.rounded_rectangle([760, ly, 1140, ly + 60], radius=12, fill=bf, outline=rgba(bc, 0.9 * p_spine), width=2)
            draw_text_centered(d, 950, ly + 18, lname, get_font("bold", 20),
                               CYAN if (is_odd and p_left > 0.3) else TEXT_PRI, p_spine)

        # Animated arrows from Chorus-PLE into Odd Layers!
        if p_left > 0.35:
            for j, (ly_c, is_odd) in enumerate(layer_ys):
                if not is_odd:
                    continue
                ax0, ax1 = 624, 756
                d.line([(ax0, ly_c), (ax1, ly_c)], fill=rgba(CYAN, 0.55 * p_left), width=3)
                # arrowhead
                d.polygon([(ax1, ly_c), (ax1 - 12, ly_c - 7), (ax1 - 12, ly_c + 7)], fill=rgba(CYAN, 0.9 * p_left))
                # flowing packet dot
                ph = ((t * 1.15 + j * 0.27) % 1.0)
                px = ax0 + (ax1 - ax0) * ph
                d.ellipse([px - 6, ly_c - 6, px + 6, ly_c + 6], fill=rgba(MINT, 1.0 * p_left))

        # Backward amber gradient arrows pulsing from Right Pillar into Layer L & up the spine
        if p_right > 0.35:
            ax0, ax1 = 1274, 1144
            ly_final = layer_ys[-1][0]
            d.line([(ax0, ly_final), (ax1, ly_final)], fill=rgba(AMBER, 0.7 * p_right), width=4)
            d.polygon([(ax1, ly_final), (ax1 + 14, ly_final - 8), (ax1 + 14, ly_final + 8)], fill=rgba(AMBER, 0.95 * p_right))
            # flowing backward gradient packet
            ph = ((t * 1.3) % 1.0)
            px = ax0 + (ax1 - ax0) * ph
            d.ellipse([px - 7, ly_final - 7, px + 7, ly_final + 7], fill=rgba(AMBER, 1.0 * p_right))
            # upward wave along right edge of backbone
            up_y = ly_final - ph * 380
            d.ellipse([1146 - 5, up_y - 5, 1146 + 5, up_y + 5], fill=rgba(AMBER, 0.85 * p_right))
            draw_pill(d, 950, 824, "2.17x BACKWARD ||grad h||", get_font("mono", 16),
                      (52, 36, 12, 225), AMBER, border_color=AMBER, pad_x=14, pad_y=6, alpha=p_right, anchor="mt")

    # --- RIGHT PILLAR: GRAD-TIED SIGSOFTMAX + SERVING FOLD (x=1276..1856) ---
    if p_right > 0.01:
        draw_rounded_card(d, (1276, 210, 1856, 874), radius=22, accent_color=AMBER, alpha=p_right)
        draw_pill(d, 1306, 238, "PILLAR 2  •  OUTPUT HEAD", get_font("mono", 15),
                  (52, 36, 12, 225), AMBER, border_color=AMBER, pad_x=14, pad_y=5, alpha=p_right)
        d.text((1306, 282), "Grad-Tied Sigsoftmax", font=get_font("bold", 30), fill=rgba(TEXT_PRI, p_right))
        d.text((1306, 322), "Breaks forward rank & backward gradient limits", font=get_font("regular", 19), fill=rgba(TEXT_SEC, p_right))

        # Box A: Gradient-Scaled Residual Tying (shrinks/folds smoothly when p_fold -> 1)
        f_inv = 1.0 - p_fold
        b1_y = int(374 + 45 * p_fold)
        b2_y = int(532 - 35 * p_fold)

        if f_inv > 0.05:
            d.rounded_rectangle([1306, b1_y, 1826, b1_y + 132], radius=14,
                                fill=(24, 28, 48, int(230 * p_right * f_inv)),
                                outline=rgba(AMBER, 0.85 * p_right * f_inv), width=2)
            d.text((1328, b1_y + 16), "1. Gradient-Scaled Residual Tying", font=get_font("bold", 21), fill=rgba(AMBER, p_right * f_inv))
            d.text((1328, b1_y + 52), "W_head = W_tie + s * Delta_W   (s = 0.05)", font=get_font("mono", 17), fill=rgba(TEXT_PRI, p_right * f_inv))
            d.text((1328, b1_y + 88), "Decouples input/output grad scales smoothly", font=get_font("regular", 17), fill=rgba(TEXT_SEC, p_right * f_inv))

            p_sig = ease_out_cubic(clamp((t - 12.6) / 0.9))
            d.rounded_rectangle([1306, b2_y, 1826, b2_y + 148], radius=14,
                                fill=(16, 32, 46, int(230 * p_sig * f_inv)),
                                outline=rgba(MINT, 0.9 * p_sig * f_inv), width=2)
            d.text((1328, b2_y + 16), "2. Two-Scalar Generalized Sigsoftmax", font=get_font("bold", 21), fill=rgba(MINT, p_sig * f_inv))
            d.text((1328, b2_y + 52), "p_i  ~  exp(z_i) * sigmoid(alpha*z_i + beta)", font=get_font("mono", 16), fill=rgba(TEXT_PRI, p_sig * f_inv))
            d.text((1328, b2_y + 86), "Literally 2 scalars • Beats +2L deeper baseline alone!", font=get_font("bold", 17), fill=rgba(CYAN, p_sig * f_inv))
            d.text((1328, b2_y + 114), "0 extra matrix multiplications", font=get_font("mono", 16), fill=rgba(TEXT_DIM, p_sig * f_inv))

        # Serving Fold State (fades in smoothly at t=17.8s!)
        if p_fold > 0.05:
            draw_glow_circle(ov, 1566, 540, 140, MINT, alpha=0.22 * p_fold)
            d.rounded_rectangle([1306, 392, 1826, 686], radius=18,
                                fill=(8, 36, 44, int(242 * p_fold)),
                                outline=rgba(MINT, 1.0 * p_fold), width=3)
            draw_pill(d, 1566, 422, "ALGEBRAIC SERVING FOLD  •  COMPLETE", get_font("mono", 16),
                      (10, 62, 54, 240), MINT, border_color=MINT, pad_x=16, pad_y=6, alpha=p_fold, anchor="mt")
            draw_text_centered(d, 1566, 480, "1 Standard LM Head", get_font("bold", 34), TEXT_PRI, p_fold)
            draw_text_centered(d, 1566, 534, "W_served = W_tie + s * Delta_W", get_font("mono", 20), CYAN, p_fold)
            draw_text_centered(d, 1566, 578, "Parity verified: max |Delta logit| < 5e-3", get_font("mono", 17), TEXT_SEC, p_fold)
            draw_text_centered(d, 1566, 624, "STRICTLY 1.0x LM-HEAD FLOPs", get_font("bold", 24), MINT, p_fold)

        # Bottom summary chip in Right Pillar
        d.rounded_rectangle([1306, 718, 1826, 838], radius=14,
                            fill=(14, 24, 42, int(230 * p_right)), outline=rgba(CYAN, 0.55 * p_right), width=1)
        d.text((1328, 736), "Super-Additive Synergy @ 142M:", font=get_font("bold", 19), fill=rgba(CYAN, p_right))
        d.text((1328, 768), "Chorus-PLE (-0.023) + Sigsoftmax (-0.006)", font=get_font("mono", 16), fill=rgba(TEXT_SEC, p_right))
        d.text((1328, 798), "Combined: -0.0325 nats (beats onona by -0.013!)", font=get_font("bold", 17), fill=rgba(MINT, p_right))

    img.alpha_composite(ov)
    return img


# -----------------------------------------------------------------------------
# SCENE 4: SCALING FROM 330M TO 1B DENSE (59.11s -> 83.90s)
# -----------------------------------------------------------------------------
def render_scene4(t: float, dur: float) -> Image.Image:
    img = _G["analytic_bg"].copy().convert("RGBA")
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    data = _G["data"]

    ha = ease_out_cubic(clamp(t / 0.7))
    d.text((64, 94), "Zero-Attenuation Scaling: 330M (40 TPP) to 1B Dense (20 TPP)",
           font=get_font("bold", 42), fill=rgba(TEXT_PRI, ha))
    d.text((64, 146), "Exact real H100 DDP validation trajectories on ClimbMix  •  Zero extra LM-head inference FLOPs",
           font=get_font("regular", 21), fill=rgba(TEXT_DIM, ha))

    # Filter out initial steep warmup points so curves show crisp scaling separation
    def filt(xs, ys, x_min):
        out_x, out_y = [], []
        for x, y in zip(xs, ys):
            if x >= x_min:
                out_x.append(x)
                out_y.append(y)
        return out_x, out_y

    x330_s, y330_s = filt(*data["s330_std"], 2.0)
    x330_c, y330_c = filt(*data["s330_champ"], 2.0)
    x1b_s, y1b_s = filt(*data["s1b_std"], 3.0)
    x1b_c, y1b_c = filt(*data["s1b_champ"], 3.0)

    # Left chart animates 0.8 -> 12.5s; Right chart animates 10.5 -> 22.0s
    p_left = clamp((t - 0.8) / 11.5)
    p_right = clamp((t - 10.2) / 11.5)

    c_left = render_chart_2x(
        878, 565,
        x_range=(1.8, 13.8), y_range=(2.50, 2.90),
        series_list=[
            dict(xs=x330_s, ys=y330_s, color=SLATE, label="Std 28L (376M)", width=3.5, dashed=True,
                 start_p=0.0, end_p=0.78, end_badge=("2.5535", -14, -30)),
            dict(xs=x330_c, ys=y330_c, color=CYAN, label="CHORUS-GRAD 24L (349M)", width=5.0, glow=True,
                 start_p=0.06, end_p=0.84, end_badge=("2.5373 (-0.0162)", -10, 24)),
        ],
        progress=p_left,
        title="330M Dense • 40 TPP (13.2B Tokens)",
        subtitle="24L CHORUS-GRAD beats deeper 28L Iso-FLOP baseline",
        x_label="Training Tokens (Billions)",
        y_label="Val Loss (nats)",
        x_ticks=[(2, "2B"), (4, "4B"), (6, "6B"), (8, "8B"), (10, "10B"), (12, "12B"), (13.2, "13.2B")],
        y_ticks=[2.55, 2.65, 2.75, 2.85],
        bridge=(6.29, 10.49, 2.719, "1.67x Token Efficiency", MINT, 0.56),
    )

    c_right = render_chart_2x(
        878, 565,
        x_range=(2.8, 21.6), y_range=(2.33, 2.72),
        series_list=[
            dict(xs=x1b_s, ys=y1b_s, color=SLATE, label="Std 20L (1.03B)", width=3.5, dashed=True,
                 start_p=0.0, end_p=0.78, end_badge=("2.3819", -14, -30)),
            dict(xs=x1b_c, ys=y1b_c, color=CYAN, label="CHORUS-GRAD 20L (1.05B)", width=5.0, glow=True,
                 start_p=0.06, end_p=0.84, end_badge=("2.3667 (-0.0152)", -10, 24)),
        ],
        progress=p_right,
        title="1B Dense • 20 TPP (20.7B Tokens)",
        subtitle="Zero attenuation across a 3x scale jump",
        x_label="Training Tokens (Billions)",
        y_label="Val Loss (nats)",
        x_ticks=[(4, "4B"), (8, "8B"), (12, "12B"), (16, "16B"), (20.7, "20.7B")],
        y_ticks=[2.35, 2.45, 2.55, 2.65],
        bridge=(11.6, 16.25, 2.507, "1.40x Token Efficiency", MINT, 0.56),
    )

    ov.alpha_composite(c_left, (64, 204))
    ov.alpha_composite(c_right, (978, 204))

    # Bottom 3 KPI Metric Tiles
    kpis = [
        ("330M 40-TPP LEAD", "-0.0162 nats", "Beats 28L Iso-FLOP w/ 4 fewer layers  •  1.67x tok eff.", CYAN, 7.0),
        ("1B DENSE 20-TPP LEAD", "-0.0152 nats", "Zero attenuation at 1B  •  1.40x token efficiency", MINT, 16.0),
        ("BACKWARD GRADIENT GAIN", "1.81x – 2.17x", "Higher ||grad h|| norm  •  +13.5% retained signal @ 1B", AMBER, 19.0),
    ]
    for i, (k_lbl, k_val, k_sub, k_col, t_in) in enumerate(kpis):
        kp = ease_out_cubic(clamp((t - t_in) / 0.8))
        if kp <= 0.01:
            continue
        x0 = 64 + i * 608
        y0 = 796 + int((1 - kp) * 24)
        draw_rounded_card(d, (x0, y0, x0 + 576, y0 + 114), radius=16, accent_color=k_col, alpha=kp)
        d.text((x0 + 22, y0 + 16), k_lbl, font=get_font("mono", 14), fill=rgba(TEXT_DIM, kp))
        d.text((x0 + 22, y0 + 38), k_val, font=get_font("bold", 34), fill=rgba(k_col, kp))
        d.text((x0 + 22, y0 + 82), k_sub, font=get_font("regular", 16), fill=rgba(TEXT_SEC, kp))

    img.alpha_composite(ov)
    return img


# -----------------------------------------------------------------------------
# SCENE 5: DOWNSTREAM EXPLOSION & 8-EXPERT MoE VICTORY (83.90s -> 111.46s)
# -----------------------------------------------------------------------------
def render_scene5(t: float, dur: float) -> Image.Image:
    img = _G["analytic_bg"].copy().convert("RGBA")
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    ha = ease_out_cubic(clamp(t / 0.7))
    d.text((64, 94), "Downstream Gains Double at 1B & Eliminate MoE Routing Conflict",
           font=get_font("bold", 41), fill=rgba(TEXT_PRI, ha))
    d.text((64, 146), "Zero-shot 8-task benchmark suite (exact arXiv:2611.10556 protocol) + 8-expert Top-2 MoE validation",
           font=get_font("regular", 21), fill=rgba(TEXT_DIM, ha))

    # --- LEFT CARD: 1B DENSE 8-TASK DELTA BARS (x=64..950) ---
    lp = ease_out_cubic(clamp((t - 0.5) / 0.9))
    draw_rounded_card(d, (64, 204, 954, 902), radius=22, accent_color=CYAN, alpha=lp)
    draw_pill(d, 96, 232, "1B DENSE (20 TPP)  •  WINS 7 OF 8 TASKS", get_font("mono", 15),
              (10, 42, 54, 225), CYAN, border_color=CYAN, pad_x=14, pad_y=5, alpha=lp)

    # Big aggregate stat header
    d.text((96, 276), "58.51%", font=get_font("black", 58), fill=rgba(MINT, lp))
    d.text((314, 286), "+1.62 pp vs Std 1B (56.89%)", font=get_font("bold", 24), fill=rgba(TEXT_PRI, lp))
    d.text((314, 318), "Beats 40-TPP onona (58.08%) using 1/2 the tokens!", font=get_font("medium", 19), fill=rgba(AMBER, lp))

    tasks = [
        ("BoolQ", 63.36, +5.96),
        ("ARC-Easy", 70.41, +3.49),
        ("SciQ", 92.00, +1.50),
        ("LAMBADA Acc", 42.46, +1.03),
        ("MMLU", 28.29, +0.70),
        ("HellaSwag", 56.82, +0.44),
        ("PIQA", 74.86, +0.43),
        ("ARC-Challenge", 39.85, -0.59),
    ]
    bar_x0 = 300
    bar_max_w = 370
    max_delta = 6.2
    for i, (tname, val, delta) in enumerate(tasks):
        bp = ease_out_cubic(clamp((t - (1.8 + i * 0.45)) / 0.9))
        by = 376 + i * 54
        d.text((96, by + 6), tname, font=get_font("bold", 20), fill=rgba(TEXT_PRI, lp))
        # track
        d.rounded_rectangle([bar_x0, by + 6, bar_x0 + bar_max_w, by + 32], radius=8,
                            fill=(22, 34, 54, int(190 * lp)))
        if delta > 0:
            bw = max(12, int((delta / max_delta) * bar_max_w * bp))
            col = MINT if delta >= 1.5 else CYAN
            d.rounded_rectangle([bar_x0, by + 6, bar_x0 + bw, by + 32], radius=8, fill=rgba(col, 0.95 * lp))
            d.text((bar_x0 + bw + 14, by + 5), f"+{delta:.2f} pp", font=get_font("mono", 19), fill=rgba(col, bp))
        else:
            bw = max(10, int((abs(delta) / max_delta) * bar_max_w * bp))
            d.rounded_rectangle([bar_x0, by + 6, bar_x0 + bw, by + 32], radius=8, fill=rgba(SLATE, 0.65 * lp))
            d.text((bar_x0 + bw + 14, by + 5), f"{delta:.2f} pp", font=get_font("mono", 19), fill=rgba(SLATE, bp))
        draw_text_right(d, 922, by + 7, f"{val:.2f}%", font=get_font("mono", 18), color=TEXT_DIM, alpha=lp)

    # LAMBADA PPL hero strip at bottom of left card
    ppl_p = ease_out_cubic(clamp((t - 8.5) / 0.8))
    if ppl_p > 0.02:
        d.rounded_rectangle([96, 818, 922, 876], radius=14,
                            fill=(10, 34, 46, int(230 * ppl_p)), outline=rgba(CYAN, 0.85 * ppl_p), width=2)
        d.text((118, 835), "LAMBADA Perplexity:", font=get_font("bold", 20), fill=rgba(TEXT_PRI, ppl_p))
        d.text((344, 835), "17.58 -> 15.71", font=get_font("mono", 21), fill=rgba(CYAN, ppl_p))
        draw_text_right(d, 900, 835, "-10.6% PPL  •  1.0x Head FLOPs", font=get_font("bold", 19), color=MINT, alpha=ppl_p)

    # --- RIGHT CARD: 8-EXPERT MoE VICTORY (x=988..1856) ---
    rp = ease_out_cubic(clamp((t - 13.5) / 1.0))
    if rp > 0.01:
        draw_rounded_card(d, (988, 204, 1856, 902), radius=22, accent_color=MINT, alpha=rp)
        draw_pill(d, 1020, 232, "8-EXPERT TOP-2 MoE  •  SOLVING onona's FAILURE MODE", get_font("mono", 15),
                  (10, 46, 42, 225), MINT, border_color=MINT, pad_x=14, pad_y=5, alpha=rp)
        d.text((1020, 276), "Eliminates MoE Routing Conflict", font=get_font("bold", 32), fill=rgba(TEXT_PRI, rp))
        d.text((1020, 318), "Why? Chorus-PLE adds orthogonal memory — never competing with experts.",
               font=get_font("regular", 19), fill=rgba(TEXT_SEC, rp))

        # 3-row Head-to-Head Comparison Cards inside Right Panel
        moe_cards = [
            ("onona 1B MoE (Prior Work)", "-0.014 nats  (REGRESSES)",
             "Dual-head gradient interference degrades MoE routing + 2.0x head FLOPs",
             CORAL, (46, 16, 26, 220), 15.0),
            ("CHORUS-GRAD 142M MoE (1.05B tok)", "-0.0352 nats  |  +0.99 pp 8-Task",
             "LAMBADA PPL -15.4% (140.7 -> 119.1)  •  WikiText-2 -7.5%  •  Wins 6/8",
             CYAN, (12, 30, 48, 230), 17.5),
            ("CHORUS-GRAD 1B MoE (5.24B tok)", "-0.028 nats Plateau Lead",
             "Final Val 2.4643  •  LAMBADA PPL 21.84 (beats 40-TPP onona 22.8 w/ 1/8 tok!)",
             MINT, (10, 38, 42, 235), 20.0),
        ]
        for j, (mt, mv, ms, mc, mbg, t_in) in enumerate(moe_cards):
            mp = ease_out_cubic(clamp((t - t_in) / 0.9))
            if mp <= 0.01:
                continue
            my = 370 + j * 134 + int((1 - mp) * 20)
            d.rounded_rectangle([1020, my, 1824, my + 114], radius=16,
                                fill=(mbg[0], mbg[1], mbg[2], int(mbg[3] * mp)),
                                outline=rgba(mc, 0.9 * mp), width=2)
            d.text((1044, my + 14), mt, font=get_font("mono", 16), fill=rgba(TEXT_SEC, mp))
            d.text((1044, my + 40), mv, font=get_font("bold", 28), fill=rgba(mc, mp))
            d.text((1044, my + 80), ms, font=get_font("regular", 17), fill=rgba(TEXT_PRI, 0.92 * mp))

        # Mini live-bar comparison of matched 1B MoE plateau gap at bottom of right panel
        gp = ease_out_cubic(clamp((t - 22.0) / 1.4))
        if gp > 0.02:
            d.rounded_rectangle([1020, 782, 1824, 876], radius=14,
                                fill=(12, 22, 38, int(230 * gp)), outline=rgba(MINT, 0.65 * gp), width=1)
            d.text((1044, 796), "1B MoE Matched Validation Gap (Steps 3.5k -> 9.0k):",
                   font=get_font("mono", 15), fill=rgba(TEXT_DIM, gp))
            steps_lbl = [("3.5k", "-0.0283"), ("4.5k", "-0.0285"), ("8.0k", "-0.0271"), ("8.5k", "-0.0249"), ("9.0k", "-0.0227")]
            for k, (st, dv) in enumerate(steps_lbl):
                kx = 1042 + k * 155
                d.text((kx, 827), f"{st}:", font=get_font("mono", 15), fill=rgba(TEXT_SEC, gp))
                d.text((kx + 50, 825), dv, font=get_font("bold", 18), fill=rgba(MINT, gp))

    img.alpha_composite(ov)
    return img


# -----------------------------------------------------------------------------
# SCENE 6: FINALE — ZERO OVERHEAD, MAXIMUM SCALE (111.46s -> 122.10s)
# -----------------------------------------------------------------------------
def render_scene6(t: float, dur: float) -> Image.Image:
    bg = get_ken_burns_bg(t / max(dur, 1), zoom_start=1.08, zoom_end=1.00, bright=True)
    img = bg.convert("RGBA")
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    # Gentle fade-out in final 1.2 seconds
    fade_out = 1.0 - ease_in_out_cubic(clamp((t - (dur - 1.3)) / 1.2))

    # 3 Hero Kinetic Stat Pillars synced to narration
    pillars = [
        ("1.0x", "LM-HEAD FLOPs", "Zero Extra Output Matmuls", CYAN, 0.3),
        ("1.67x", "TOKEN EFFICIENCY", "330M 40-TPP  •  1.40x @ 1B", MINT, 2.3),
        ("+1.62 pp", "1B 8-TASK GAIN", "Beats 40-TPP onona w/ 1/2 Tok", AMBER, 4.4),
    ]
    for i, (big, lbl, sub, col, t_in) in enumerate(pillars):
        pp = ease_out_back(clamp((t - t_in) / 0.85))
        a = clamp(pp) * fade_out
        if a <= 0.01:
            continue
        x0 = 156 + i * 556
        y0 = 186 + int((1.0 - clamp(pp)) * 45)
        draw_glow_circle(ov, x0 + 248, y0 + 115, 110, col, alpha=0.16 * a)
        draw_rounded_card(d, (x0, y0, x0 + 496, y0 + 258), radius=24, accent_color=col, alpha=a)
        draw_text_centered(d, x0 + 248, y0 + 36, big, get_font("black", 84), col, a)
        draw_text_centered(d, x0 + 248, y0 + 148, lbl, get_font("mono", 21), TEXT_PRI, a)
        draw_text_centered(d, x0 + 248, y0 + 190, sub, get_font("regular", 19), TEXT_SEC, a)

    # Centerpiece Brand Lockup
    logo_p = ease_out_cubic(clamp((t - 5.8) / 1.1)) * fade_out
    if logo_p > 0.01:
        draw_glow_circle(ov, W // 2, 645, 220, CYAN, alpha=0.18 * logo_p)
        draw_text_centered(d, W // 2, 540, "CHORUS-GRAD", get_font("black", 118), TEXT_PRI, logo_p)
        lw = int(310 * logo_p)
        d.rounded_rectangle([W // 2 - lw, 680, W // 2 + lw, 686], radius=3, fill=rgba(CYAN, 0.95 * logo_p))
        draw_text_centered(d, W // 2, 714,
                           "Multi-Granularity Conditional Memory  +  Gradient-Scaled Residual Sigsoftmax",
                           get_font("medium", 27), TEXT_SEC, logo_p)
        draw_pill(d, W // 2, 782, "FULL CODE  •  H100 SCALING LOGS  •  ARXIV PAPER READY",
                  get_font("mono", 18), (10, 26, 44, 225), MINT,
                  border_color=(42, 130, 128), pad_x=26, pad_y=10, alpha=logo_p, anchor="mt")

    img.alpha_composite(ov)
    # Apply black fade-out veil at very end
    if fade_out < 0.999:
        veil = Image.new("RGBA", (W, H), (0, 0, 0, int((1.0 - fade_out) * 255)))
        img.alpha_composite(veil)
    return img


SCENE_CHAPTERS = {
    "scene1_hook": "01 / THE DUAL VOCABULARY BOTTLENECK",
    "scene2_dilemma": "02 / THE OFFLOADING TRAP",
    "scene3_arch": "03 / ARCHITECTURE & SERVING FOLD",
    "scene4_scaling": "04 / SCALING TO 1B DENSE",
    "scene5_downstream_moe": "05 / DOWNSTREAM & 8-EXPERT MoE",
    "scene6_outro": "06 / ZERO OVERHEAD AT SCALE",
}

SCENE_FUNCS = {
    "scene1_hook": render_scene1,
    "scene2_dilemma": render_scene2,
    "scene3_arch": render_scene3,
    "scene4_scaling": render_scene4,
    "scene5_downstream_moe": render_scene5,
    "scene6_outro": render_scene6,
}


def render_frame_at(t_global: float) -> Image.Image:
    tl = _G["timeline"]
    scenes = tl["scenes"]
    total_sec = tl["total_sec"]

    # Locate current scene
    cur_idx = len(scenes) - 1
    for i, sc in enumerate(scenes):
        if sc["start"] <= t_global < sc["end"]:
            cur_idx = i
            break
    sc = scenes[cur_idx]
    t_loc = max(0.0, t_global - sc["start"])
    img = SCENE_FUNCS[sc["id"]](t_loc, sc["duration"])

    # Smooth 0.42s cross-dissolve from previous scene
    xfade = 0.42
    if cur_idx > 0 and t_loc < xfade:
        prev_sc = scenes[cur_idx - 1]
        prev_img = SCENE_FUNCS[prev_sc["id"]](prev_sc["duration"], prev_sc["duration"])
        a = ease_in_out_cubic(t_loc / xfade)
        img = Image.blend(prev_img, img, a)

    # Persistent HUD (hidden during first 4.2s hero lockup & last 1.3s fadeout)
    hud_a = 1.0
    if t_global < 4.5:
        hud_a = ease_out_cubic(clamp((t_global - 3.6) / 0.9))
    elif t_global > total_sec - 1.4:
        hud_a = 1.0 - ease_in_out_cubic(clamp((t_global - (total_sec - 1.4)) / 1.2))
    draw_hud(img, t_global, total_sec, SCENE_CHAPTERS[sc["id"]], show_hud=hud_a)

    # Synchronized cinema subtitles
    cues = split_subtitles(sc["narration"], sc["speak_start"], sc["speak_end"])
    draw_subtitle(img, t_global, cues)

    return img.convert("RGB")


def worker_render_chunk(args):
    frame_indices, out_dir = args
    for idx in frame_indices:
        t_global = idx / float(FPS)
        frame = render_frame_at(t_global)
        frame.save(os.path.join(out_dir, f"frame_{idx:05d}.jpg"), format="JPEG", quality=92, optimize=False)
    return len(frame_indices)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true", help="Render 6 peak keyframes for visual inspection")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    with open(VIDEO_DIR / "timeline.json") as f:
        timeline = json.load(f)
    data = load_all_data()

    if args.preview:
        PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
        init_worker(timeline, data)
        # Pick the richest peak timestamp inside each scene
        peaks = [
            ("scene1_peak.jpg", 14.8),
            ("scene2_peak.jpg", 33.0),
            ("scene3_mid.jpg", 50.0),
            ("scene3_fold.jpg", 57.5),
            ("scene4_peak.jpg", 81.5),
            ("scene5_peak.jpg", 109.0),
            ("scene6_peak.jpg", 119.5),
        ]
        for fname, ts in peaks:
            im = render_frame_at(ts)
            out_p = PREVIEW_DIR / fname
            im.save(out_p, quality=94)
            print(f"Saved preview {out_p} (t={ts:.2f}s)")
        return

    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    total_frames = int(math.ceil(timeline["total_sec"] * FPS))
    print(f"Rendering {total_frames} frames ({timeline['total_sec']:.2f}s @ {FPS}fps) using {args.workers} workers...")

    # Interleave chunks so heavy scenes balance evenly across workers
    chunks = [[] for _ in range(args.workers * 4)]
    for i in range(total_frames):
        chunks[i % len(chunks)].append(i)
    tasks = [(c, str(FRAMES_DIR)) for c in chunks if c]

    done = 0
    with Pool(processes=args.workers, initializer=init_worker, initargs=(timeline, data)) as pool:
        for cnt in pool.imap_unordered(worker_render_chunk, tasks):
            done += cnt
            if done % 300 < cnt or done == total_frames:
                print(f"  progress: {done}/{total_frames} ({100.0 * done / total_frames:.1f}%)", flush=True)
    print("All frames rendered successfully!")


if __name__ == "__main__":
    main()
