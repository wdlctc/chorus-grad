#!/usr/bin/env python3
"""
Continuous single-shot (ZERO scene cuts, ZERO hard transitions) 1920x1080 30fps
architecture explainer for CHORUS-GRAD.

Every component lives on ONE persistent spatial blueprint from t=0 to t=end:
  - Top bar: smoothly sliding 7-stage spotlight breadcrumb capsule
  - Upper highway: Input (E) -> Transformer Backbone (L1..L) -> Output Head (W_tie + s*Delta_W -> Sigsoftmax)
  - Upper arc: Weight Tying arc (E <-> W_tie)
  - Lower-Left dock: Chorus-PLE Host Memory Bank + Contextual RMS Gating -> 3 vertical conduits into Odd Layers
  - Lower-Right dock: Live Telemetry & Math Inspector (smoothly cross-blends in place)
  - Beat 7: Continuous physical Serving Fold (W_tie and s*Delta_W glide together and fuse into W_served!)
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
FRAMES_DIR = VIDEO_DIR / "arch_frames"
PREVIEW_DIR = VIDEO_DIR / "arch_previews"

# Palette
CYAN = (0, 229, 255)
MINT = (52, 245, 197)
CORAL = (255, 86, 120)
AMBER = (255, 188, 66)
VIOLET = (167, 139, 250)
SLATE = (130, 152, 184)
TEXT_PRI = (244, 248, 255)
TEXT_SEC = (182, 198, 222)
TEXT_DIM = (112, 132, 162)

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
        elif style == "medium":
            _FONT_CACHE[key] = ImageFont.truetype(FONT_HN, size, index=10)
        elif style == "regular":
            _FONT_CACHE[key] = ImageFont.truetype(FONT_HN, size, index=0)
        elif style == "mono":
            _FONT_CACHE[key] = ImageFont.truetype(FONT_MONO, size)
        else:
            _FONT_CACHE[key] = ImageFont.truetype(FONT_HN, size, index=0)
    return _FONT_CACHE[key]


def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if x < lo else (hi if x > hi else x)


def smoothstep(x: float) -> float:
    x = clamp(x)
    return x * x * (3.0 - 2.0 * x)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * clamp(t)


def lerp_rgb(c0, c1, t: float):
    t = clamp(t)
    return (
        int(c0[0] + (c1[0] - c0[0]) * t),
        int(c0[1] + (c1[1] - c0[1]) * t),
        int(c0[2] + (c1[2] - c0[2]) * t),
    )


def rgba(color, alpha: float):
    return (color[0], color[1], color[2], int(clamp(alpha, 0.0, 1.0) * 255))


def draw_text_centered(d: ImageDraw.ImageDraw, cx: float, y: float, text: str, font, color, alpha=1.0):
    b = d.textbbox((0, 0), text, font=font)
    tw = b[2] - b[0]
    d.text((cx - tw / 2.0 - b[0], y - b[1]), text, font=font, fill=rgba(color, alpha))


def draw_text_right(d: ImageDraw.ImageDraw, rx: float, y: float, text: str, font, color, alpha=1.0):
    b = d.textbbox((0, 0), text, font=font)
    tw = b[2] - b[0]
    d.text((rx - tw - b[0], y - b[1]), text, font=font, fill=rgba(color, alpha))


def draw_pill(d: ImageDraw.ImageDraw, x, y, text, font, bg_color, text_color,
              border_color=None, pad_x=14, pad_y=6, alpha=1.0, anchor="lt"):
    b = d.textbbox((0, 0), text, font=font)
    tw, th = b[2] - b[0], b[3] - b[1]
    pw, ph = tw + pad_x * 2, th + pad_y * 2
    if anchor == "mt":
        x0, y0 = x - pw // 2, y
    elif anchor == "mm":
        x0, y0 = x - pw // 2, y - ph // 2
    elif anchor == "rt":
        x0, y0 = x - pw, y
    else:
        x0, y0 = x, y
    bg = (bg_color[0], bg_color[1], bg_color[2], int((bg_color[3] if len(bg_color) == 4 else 220) * alpha))
    bd = rgba(border_color, 0.9 * alpha) if border_color else None
    d.rounded_rectangle([x0, y0, x0 + pw, y0 + ph], radius=ph // 2, fill=bg, outline=bd, width=2 if bd else 0)
    d.text((x0 + pad_x - b[0], y0 + pad_y - b[1]), text, font=font, fill=rgba(text_color, alpha))
    return pw, ph


def draw_glow_box(ov: Image.Image, box, color, intensity: float, radius=20):
    if intensity <= 0.04:
        return
    x0, y0, x1, y1 = [int(v) for v in box]
    pad = 26
    gw, gh = (x1 - x0) + pad * 2, (y1 - y0) + pad * 2
    patch = Image.new("RGBA", (gw, gh), (0, 0, 0, 0))
    pd = ImageDraw.Draw(patch)
    pd.rounded_rectangle([pad, pad, gw - pad, gh - pad], radius=radius,
                         outline=rgba(color, 0.55 * intensity), width=8)
    patch = patch.filter(ImageFilter.GaussianBlur(radius=12))
    ov.alpha_composite(patch, (x0 - pad, y0 - pad))


def draw_arrow_head(d: ImageDraw.ImageDraw, x, y, direction: str, color, alpha=1.0, sz=8):
    fill = rgba(color, alpha)
    if direction == "right":
        d.polygon([(x, y), (x - sz * 1.4, y - sz * 0.75), (x - sz * 1.4, y + sz * 0.75)], fill=fill)
    elif direction == "left":
        d.polygon([(x, y), (x + sz * 1.4, y - sz * 0.75), (x + sz * 1.4, y + sz * 0.75)], fill=fill)
    elif direction == "up":
        d.polygon([(x, y), (x - sz * 0.75, y + sz * 1.4), (x + sz * 0.75, y + sz * 1.4)], fill=fill)
    elif direction == "down":
        d.polygon([(x, y), (x - sz * 0.75, y - sz * 1.4), (x + sz * 0.75, y - sz * 1.4)], fill=fill)


def draw_packet(d: ImageDraw.ImageDraw, x, y, color, alpha=1.0, r=5):
    if alpha <= 0.03:
        return
    d.ellipse([x - r - 4, y - r - 4, x + r + 4, y + r + 4], fill=rgba(color, 0.28 * alpha))
    d.ellipse([x - r, y - r, x + r, y + r], fill=rgba(color, alpha))


def split_subtitles(narration: str, speak_start: float, speak_end: float):
    raw_parts = []
    for sent in narration.replace(" — ", " —|").split(". "):
        sent = sent.strip()
        if not sent:
            continue
        if not sent.endswith("."):
            sent += "."
        if len(sent) > 100:
            if " —|" in sent:
                a, b = sent.split(" —|", 1)
                raw_parts.extend([a.strip() + " —", b.strip()])
            elif ": " in sent:
                a, b = sent.split(": ", 1)
                raw_parts.extend([a.strip() + ":", b.strip()])
            else:
                mid = len(sent) // 2
                idx = sent.find(", ", mid - 26)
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


def draw_subtitle(img: Image.Image, t_global: float, all_cues):
    active = None
    for s, e, txt in all_cues:
        if s - 0.08 <= t_global <= e + 0.14:
            fi = clamp((t_global - (s - 0.08)) / 0.16)
            fo = clamp(((e + 0.14) - t_global) / 0.16)
            active = (txt, min(fi, fo))
            break
    if not active or active[1] <= 0.02:
        return
    txt, alpha = active
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    font = get_font("medium", 25)
    b = d.textbbox((0, 0), txt, font=font)
    tw = b[2] - b[0]
    lines = [txt]
    if tw > 1580:
        words = txt.split()
        mid = len(words) // 2
        lines = [" ".join(words[:mid]), " ".join(words[mid:])]
    line_bs = [d.textbbox((0, 0), ln, font=font) for ln in lines]
    max_w = max(lb[2] - lb[0] for lb in line_bs)
    lh = 33
    bw, bh = max_w + 52, len(lines) * lh + 20
    x0 = (W - bw) // 2
    y0 = H - 26 - bh
    d.rounded_rectangle([x0, y0, x0 + bw, y0 + bh], radius=15,
                        fill=(6, 10, 18, int(222 * alpha)),
                        outline=(44, 68, 104, int(170 * alpha)), width=1)
    for i, (ln, lb) in enumerate(zip(lines, line_bs)):
        lw = lb[2] - lb[0]
        d.text((W // 2 - lw / 2 - lb[0], y0 + 11 + i * lh - lb[1]), ln, font=font, fill=rgba(TEXT_PRI, 0.96 * alpha))
    img.alpha_composite(ov)


# Precomputed static blueprint backdrop (initialized per worker)
_G = {}


def init_worker(timeline):
    _G["timeline"] = timeline
    all_cues = []
    for b in timeline["beats"]:
        all_cues.extend(split_subtitles(b["narration"], b["speak_start"], b["speak_end"]))
    _G["cues"] = all_cues

    # Subtle obsidian dark blueprint canvas with faint hero nebula texture + subtle engineering dot grid
    bg_raw = Image.open(VIDEO_DIR / "hero_bg.jpg").convert("RGB").resize((W, H), Image.LANCZOS)
    arr = np.asarray(bg_raw, dtype=np.float32) * 0.16
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    nx = (xx - W * 0.5) / (W * 0.5)
    ny = (yy - H * 0.48) / (H * 0.5)
    vig = np.clip(1.0 - 0.30 * (nx * nx + ny * ny), 0.5, 1.0)[..., None]
    base = np.array([7.0, 11.0, 20.0], dtype=np.float32)
    out = np.clip(arr * vig + base * 0.84, 0, 255).astype(np.uint8)
    bg_img = Image.fromarray(out).convert("RGBA")

    # Add subtle blueprint dot-grid overlay (40px pitch)
    grid = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gd = ImageDraw.Draw(grid)
    for gx in range(40, W, 40):
        for gy in range(100, H - 90, 40):
            gd.point((gx, gy), fill=(48, 72, 108, 42))
    bg_img.alpha_composite(grid)
    _G["bg"] = bg_img


def compute_beat_weights(t: float, beats):
    """
    Returns smooth, continuous beat activation weights w[0..6] summing to 1.0,
    with 1.0s silky smoothstep transitions (ZERO cuts!) plus continuous slider position.
    """
    n = len(beats)
    w = [0.0] * n
    trans = 1.0  # 1.0s smooth spotlight glide between beats
    for i, b in enumerate(beats):
        s, e = b["start"], b["end"]
        in_w = 1.0 if i == 0 else smoothstep((t - (s - trans * 0.5)) / trans)
        out_w = 1.0 if i == n - 1 else (1.0 - smoothstep((t - (e - trans * 0.5)) / trans))
        w[i] = clamp(in_w * out_w)
    tot = sum(w)
    if tot > 1e-6:
        w = [v / tot for v in w]
    else:
        w[-1] = 1.0
    # continuous beat index for sliding breadcrumb pill
    slider_idx = sum(i * v for i, v in enumerate(w))
    return w, slider_idx


def draw_inspector_content(ov: Image.Image, d: ImageDraw.ImageDraw, t: float, w, fold_p: float, beats):
    """
    Renders the Lower-Right Live Telemetry & Math Inspector (x=1192..1868, y=516..918).
    Smoothly cross-blends internal metrics inside the persistent glass card (no screen cut!).
    """
    bx0, by0, bx1, by1 = 1192, 516, 1868, 918
    # Determine accent color smoothly from active beat
    beat_cols = [CORAL, CYAN, MINT, AMBER, MINT, AMBER, MINT]
    acc_r = int(sum(w[i] * beat_cols[i][0] for i in range(7)))
    acc_g = int(sum(w[i] * beat_cols[i][1] for i in range(7)))
    acc_b = int(sum(w[i] * beat_cols[i][2] for i in range(7)))
    acc_col = (acc_r, acc_g, acc_b)

    d.rounded_rectangle([bx0, by0, bx1, by1], radius=20,
                        fill=(12, 20, 35, 232), outline=rgba(acc_col, 0.72), width=2)
    d.rounded_rectangle([bx0 + 24, by0, bx1 - 24, by0 + 4], radius=2, fill=rgba(acc_col, 0.92))
    d.text((bx0 + 26, by0 + 20), "LIVE TELEMETRY & MATH INSPECTOR",
           font=get_font("mono", 15), fill=rgba(TEXT_DIM, 0.95))

    # Each beat's readout draws with its smooth alpha w[i] (skip if < 0.03)
    ix = bx0 + 26
    iy = by0 + 54
    iw = (bx1 - bx0) - 52

    # --- BEAT 0: BOTTLENECK ---
    a = w[0]
    if a > 0.03:
        d.text((ix, iy), "Standard LM-Head Dual Bottleneck", font=get_font("bold", 26), fill=rgba(CORAL, a))
        d.text((ix, iy + 40), "Forward:  rank(Z) <= d << V  (V = 50,304)", font=get_font("mono", 17), fill=rgba(TEXT_PRI, a))
        d.text((ix, iy + 72), "Backward: ||Pi_perp grad_z L|| / ||grad_z L||", font=get_font("mono", 16), fill=rgba(AMBER, a))
        # Animated null-space loss bar
        fill_p = smoothstep((t - 6.0) / 3.0)
        bar_w = int((iw - 20) * 0.986 * fill_p)
        d.text((ix, iy + 120), "Null-Space Gradient Energy Lost (Eq. 10):", font=get_font("medium", 18), fill=rgba(TEXT_SEC, a))
        d.rounded_rectangle([ix, iy + 154, ix + iw, iy + 194], radius=10, fill=(24, 34, 54, int(220 * a)))
        if bar_w > 6:
            d.rounded_rectangle([ix, iy + 154, ix + bar_w, iy + 194], radius=10, fill=rgba(CORAL, 0.92 * a))
        if fill_p > 0.85:
            d.rounded_rectangle([ix + iw - 14, iy + 154, ix + iw, iy + 194], radius=4, fill=rgba(CYAN, a))
        d.text((ix, iy + 208), f"{98.6 * fill_p:.1f}% ANNIIHILATED".replace("II", "I"), font=get_font("bold", 26), fill=rgba(CORAL, a))
        draw_text_right(d, bx1 - 26, iy + 214, "Only ~1.4% reaches Layer L", font=get_font("mono", 16), color=CYAN, alpha=a)
        d.rounded_rectangle([ix, iy + 258, bx1 - 26, iy + 324], radius=12,
                            fill=(38, 16, 26, int(190 * a)), outline=rgba(CORAL, 0.55 * a), width=1)
        d.text((ix + 16, iy + 272), "Goal: Lift forward rank + unblock backward gradients", font=get_font("medium", 17), fill=rgba(TEXT_PRI, a))
        d.text((ix + 16, iy + 298), "at strictly 1.0x LM-head inference FLOPs.", font=get_font("bold", 17), fill=rgba(MINT, a))

    # --- BEAT 1: CHORUS-PLE ---
    a = w[1]
    if a > 0.03:
        d.text((ix, iy), "Chorus-PLE: Upfront O(1) Host Fetch", font=get_font("bold", 26), fill=rgba(CYAN, a))
        d.text((ix, iy + 40), "e_mem = [ E_uni(x_t) || E_bi(h(x_{t-1:t})) || E_suf ]", font=get_font("mono", 15), fill=rgba(TEXT_PRI, a))
        rows = [
            ("Lookups per Token", "1 upfront O(1) fetch", CYAN),
            ("GPU HBM Footprint", "0.0 GB (Host RAM / NVMe)", MINT),
            ("Prefetch Overlap", "Async (depends only on IDs)", VIOLET),
            ("Memory Capacity", "+150M to +500M offloaded", TEXT_PRI),
        ]
        for k, (rk, rv, rc) in enumerate(rows):
            ry = iy + 92 + k * 56
            d.rounded_rectangle([ix, ry, bx1 - 26, ry + 44], radius=10,
                                fill=(18, 30, 48, int(215 * a)), outline=(40, 62, 94, int(160 * a)), width=1)
            d.text((ix + 16, ry + 11), rk, font=get_font("medium", 18), fill=rgba(TEXT_SEC, a))
            draw_text_right(d, bx1 - 42, ry + 11, rv, font=get_font("mono", 17), color=rc, alpha=a)

    # --- BEAT 2: ODD-LAYER GATING ---
    a = w[2]
    if a > 0.03:
        d.text((ix, iy), "Contextual RMS Gating (Odd Layers)", font=get_font("bold", 26), fill=rgba(MINT, a))
        d.text((ix, iy + 38), "g_l = sigmoid( RMS(h_l) . RMS(k_l) / sqrt(d) )", font=get_font("mono", 16), fill=rgba(TEXT_PRI, a))
        d.text((ix, iy + 66), "h_l <- h_l + g_l * v_l    (for l in {1, 3, ..., L-1})", font=get_font("mono", 16), fill=rgba(CYAN, a))

        # Live oscillating contextual gate activations across 3 odd layers
        d.text((ix, iy + 108), "Live Context-Dependent Gate Activations:", font=get_font("medium", 17), fill=rgba(TEXT_SEC, a))
        gate_specs = [
            ("Layer 1 (Odd)", 0.68 + 0.16 * math.sin(t * 2.1), CYAN),
            ("Layer 3 (Odd)", 0.44 + 0.22 * math.sin(t * 1.7 + 1.4), MINT),
            ("Layer L-1 (Odd)", 0.80 + 0.12 * math.cos(t * 2.4 + 0.6), CYAN),
        ]
        for k, (glbl, gval, gc) in enumerate(gate_specs):
            gy = iy + 142 + k * 46
            d.text((ix, gy + 6), glbl, font=get_font("mono", 16), fill=rgba(TEXT_PRI, a))
            gx0, gx1 = ix + 170, bx1 - 110
            d.rounded_rectangle([gx0, gy + 5, gx1, gy + 29], radius=7, fill=(22, 34, 54, int(210 * a)))
            gw = int((gx1 - gx0) * clamp(gval))
            d.rounded_rectangle([gx0, gy + 5, gx0 + gw, gy + 29], radius=7, fill=rgba(gc, 0.92 * a))
            draw_text_right(d, bx1 - 26, gy + 6, f"{gval:.2f}", font=get_font("mono", 17), color=gc, alpha=a)

        d.rounded_rectangle([ix, iy + 286, bx1 - 26, iy + 332], radius=10,
                            fill=(10, 40, 44, int(215 * a)), outline=rgba(MINT, 0.75 * a), width=1)
        draw_text_centered(d, (bx0 + bx1) / 2, iy + 298,
                           "Orthogonal to MoE Routers -> Zero Expert Conflict!",
                           get_font("bold", 18), MINT, a)

    # --- BEAT 3: GRADIENT-SCALED RESIDUAL TYING ---
    a = w[3]
    if a > 0.03:
        d.text((ix, iy), "Gradient-Scaled Residual Tying", font=get_font("bold", 26), fill=rgba(AMBER, a))
        d.text((ix, iy + 40), "W_head = W_tie + s * Delta_W     (s = 0.05)", font=get_font("mono", 18), fill=rgba(TEXT_PRI, a))
        d.text((ix, iy + 78), "Effective Backward Gradient Scales:", font=get_font("medium", 17), fill=rgba(TEXT_SEC, a))

        # Two clean bars comparing gradient scale on W_tie vs Delta_W
        bars = [
            ("W_tie (Tied to E)", 1.00, "1.00x grad", CYAN),
            ("Delta_W (Output Residual)", 0.14, "s = 0.05x grad", AMBER),
        ]
        for k, (bl, frac, btxt, bc) in enumerate(bars):
            by = iy + 114 + k * 58
            d.text((ix, by), bl, font=get_font("bold", 17), fill=rgba(TEXT_PRI, a))
            draw_text_right(d, bx1 - 26, by, btxt, font=get_font("mono", 17), color=bc, alpha=a)
            d.rounded_rectangle([ix, by + 26, bx1 - 26, by + 44], radius=6, fill=(22, 34, 54, int(210 * a)))
            d.rounded_rectangle([ix, by + 26, ix + int(iw * frac), by + 44], radius=6, fill=rgba(bc, 0.92 * a))

        d.rounded_rectangle([ix, iy + 242, bx1 - 26, iy + 328], radius=12,
                            fill=(36, 28, 14, int(205 * a)), outline=rgba(AMBER, 0.75 * a), width=1)
        d.text((ix + 16, iy + 256), "Why NO Offloading Trap?", font=get_font("bold", 18), fill=rgba(AMBER, a))
        d.text((ix + 16, iy + 284), "No branch is ever discarded or annealed away:", font=get_font("regular", 17), fill=rgba(TEXT_PRI, a))
        d.text((ix + 16, iy + 306), "training always supervises the exact served sum.", font=get_font("medium", 17), fill=rgba(MINT, a))

    # --- BEAT 4: 2-SCALAR GENERALIZED SIGSOFTMAX ---
    a = w[4]
    if a > 0.03:
        d.text((ix, iy), "Two-Scalar Generalized Sigsoftmax", font=get_font("bold", 26), fill=rgba(MINT, a))
        d.text((ix, iy + 38), "p_i  ~  exp(z_i) * sigmoid(alpha * z_i + beta)", font=get_font("mono", 17), fill=rgba(TEXT_PRI, a))

        # Mini live nonlinear logit-warp curve plot (2x crisp!)
        px0, py0, px1, py1 = ix, iy + 78, bx1 - 26, iy + 242
        d.rounded_rectangle([px0, py0, px1, py1], radius=12, fill=(9, 16, 28, int(230 * a)),
                            outline=(42, 66, 98, int(190 * a)), width=1)
        # draw dashed linear baseline (standard softmax log-prob slope=1) & curved sigsoftmax warp
        pts_lin, pts_sig = [], []
        n_pts = 48
        warp_t = smoothstep((t - beats[4]["start"] - 2.0) / 3.5)
        for k in range(n_pts):
            u = k / (n_pts - 1)
            z = -4.0 + 8.0 * u
            y_lin = z
            sig = 1.0 / (1.0 + math.exp(-(1.25 * z - 0.6)))
            y_sig = z + warp_t * 2.2 * math.log(max(sig, 1e-4))
            # normalize to box
            cx = px0 + 26 + u * (px1 - px0 - 52)
            cy_l = py1 - 24 - clamp((y_lin + 6.0) / 10.5) * (py1 - py0 - 44)
            cy_s = py1 - 24 - clamp((y_sig + 6.0) / 10.5) * (py1 - py0 - 44)
            pts_lin.append((cx, cy_l))
            pts_sig.append((cx, cy_s))
        for k in range(0, len(pts_lin) - 2, 2):
            d.line([pts_lin[k], pts_lin[k + 1]], fill=rgba(SLATE, 0.7 * a), width=2)
        d.line(pts_sig, fill=rgba(MINT, 0.96 * a), width=4, joint="curve")
        d.text((px0 + 16, py0 + 10), "log-prob warp: Softmax (dashed) vs Sigsoftmax (mint)",
               font=get_font("mono", 14), fill=rgba(TEXT_DIM, a))

        # 3 concise stat chips below mini-plot
        chips = [("2 Scalars", CYAN), ("0 Extra Matmuls", MINT), ("Beats +2L Baseline!", AMBER)]
        cw_each = (iw - 20) // 3
        for k, (ct, cc) in enumerate(chips):
            cx0 = ix + k * (cw_each + 10)
            d.rounded_rectangle([cx0, iy + 264, cx0 + cw_each, iy + 324], radius=12,
                                fill=(16, 28, 46, int(225 * a)), outline=rgba(cc, 0.85 * a), width=2)
            draw_text_centered(d, cx0 + cw_each / 2, iy + 284, ct, get_font("bold", 17), cc, a)

    # --- BEAT 5: BACKWARD GRADIENT FLOW ---
    a = w[5]
    if a > 0.03:
        d.text((ix, iy), "Unblocked Backward Gradient Flow", font=get_font("bold", 26), fill=rgba(AMBER, a))
        d.text((ix, iy + 38), "Measured ||grad h_final|| entering Transformer backbone:", font=get_font("regular", 18), fill=rgba(TEXT_SEC, a))

        surge = smoothstep((t - beats[5]["start"] - 1.5) / 3.0)
        m_bars = [
            ("Standard Softmax", 1.00, 1.00, "1.00x (Baseline)", SLATE),
            ("CHORUS-GRAD @ 1B", 1.00 + 0.81 * surge, 1.81, f"{1.00 + 0.81 * surge:.2f}x  (+13.5% retained)", CYAN),
            ("CHORUS-GRAD @ 330M", 1.00 + 1.17 * surge, 2.17, f"{1.00 + 1.17 * surge:.2f}x  (||grad h||)", AMBER),
        ]
        for k, (ml, mval, _, mtxt, mc) in enumerate(m_bars):
            my = iy + 84 + k * 74
            d.text((ix, my), ml, font=get_font("bold", 18), fill=rgba(TEXT_PRI, a))
            draw_text_right(d, bx1 - 26, my, mtxt, font=get_font("mono", 17), color=mc, alpha=a)
            d.rounded_rectangle([ix, my + 28, bx1 - 26, my + 52], radius=8, fill=(22, 34, 54, int(215 * a)))
            bw = int(iw * (mval / 2.35))
            d.rounded_rectangle([ix, my + 28, ix + bw, my + 52], radius=8, fill=rgba(mc, 0.95 * a))

        d.text((ix, iy + 308), "Stronger, richer gradient waves travel L -> L-1 -> ... -> L1.",
               font=get_font("medium", 17), fill=rgba(MINT, a))

    # --- BEAT 6: CONTINUOUS SERVING FOLD ---
    a = w[6]
    if a > 0.03:
        d.text((ix, iy), "In-Place Serving Fold: Zero Overhead", font=get_font("bold", 26), fill=rgba(MINT, a))
        d.text((ix, iy + 38), "W_served = W_tie + s * Delta_W   (Exact Algebraic Fold)", font=get_font("mono", 16), fill=rgba(CYAN, a))

        specs = [
            ("LM-Head Inference FLOPs", "1.00x (Zero Extra Matmuls)", MINT),
            ("Folding Logit Parity", "< 4.6e-3 max |Delta|", CYAN),
            ("330M / 1B Token Efficiency", "1.67x  /  1.40x", AMBER),
            ("1B Zero-Shot 8-Task Avg", "58.51% (+1.62 pp, 7/8 wins)", MINT),
        ]
        for k, (sk, sv, sc) in enumerate(specs):
            sy = iy + 86 + k * 58
            d.rounded_rectangle([ix, sy, bx1 - 26, sy + 46], radius=10,
                                fill=(10, 34, 42, int(225 * a)), outline=rgba(sc, 0.72 * a), width=1)
            d.text((ix + 16, sy + 12), sk, font=get_font("medium", 18), fill=rgba(TEXT_SEC, a))
            draw_text_right(d, bx1 - 42, sy + 12, sv, font=get_font("mono", 17), color=sc, alpha=a)


def render_frame_at(t: float) -> Image.Image:
    tl = _G["timeline"]
    beats = tl["beats"]
    total_sec = tl["total_sec"]

    img = _G["bg"].copy()
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    w, slider_idx = compute_beat_weights(t, beats)
    # Global intro fade-in (0.8s) and gentle outro fade-out (final 1.3s)
    master_a = smoothstep(t / 0.8) * (1.0 - smoothstep((t - (total_sec - 1.4)) / 1.3))

    # Continuous fold progress during Beat 7 (starts 2.0s into Beat 7, completes over 4.2s!)
    fold_start = beats[6]["start"] + 1.8
    fold_p = smoothstep((t - fold_start) / 4.2)

    # Module spotlight focus intensities (always >= 0.34 so full architecture NEVER disappears!)
    def f_lvl(active_sum: float) -> float:
        return 0.36 + 0.64 * clamp(active_sum)

    f_input = f_lvl(w[0] * 0.7 + w[1] * 0.9 + w[3] * 0.6 + w[6] * 0.9)
    f_backbone = f_lvl(w[0] * 0.8 + w[2] * 1.0 + w[5] * 1.0 + w[6] * 0.85)
    f_ple_bank = f_lvl(w[1] * 1.0 + w[2] * 0.55 + w[6] * 0.85)
    f_ple_gate = f_lvl(w[1] * 0.45 + w[2] * 1.0 + w[6] * 0.85)
    f_tying = f_lvl(w[3] * 1.0 + w[5] * 0.75 + w[6] * 1.0)
    f_sigsm = f_lvl(w[0] * 0.65 + w[4] * 1.0 + w[5] * 0.9 + w[6] * 1.0)
    f_bneck = clamp(w[0])
    f_backprop = clamp(w[5])

    # =========================================================================
    # 1. TOP PROGRESS BAR & CONTINUOUS SLIDING BREADCRUMB RAIL (y = 0..94)
    # =========================================================================
    prog = clamp(t / max(total_sec, 1e-6))
    d.rectangle([0, 0, W, 4], fill=(22, 34, 56, 200))
    if prog > 0:
        d.rectangle([0, 0, int(W * prog), 4], fill=rgba(CYAN, 0.96))

    pw_hdr, _ = draw_pill(d, 52, 22, "CHORUS-GRAD ARCHITECTURE", get_font("bold", 19),
                          (12, 26, 46, 225), CYAN, border_color=CYAN, pad_x=16, pad_y=8)
    d.text((52 + pw_hdr + 20, 32), "Single-Shot Walkthrough", font=get_font("mono", 16), fill=rgba(TEXT_DIM, 0.95))

    # 7-step Breadcrumb Rail on top-right with smoothly gliding highlight capsule
    rail_x0, rail_y0, rail_w, rail_h = 758, 22, 1110, 42
    d.rounded_rectangle([rail_x0, rail_y0, rail_x0 + rail_w, rail_y0 + rail_h], radius=21,
                        fill=(12, 20, 35, 225), outline=(36, 54, 84, 210), width=1)
    seg_w = rail_w / 7.0
    cap_x = rail_x0 + slider_idx * seg_w
    d.rounded_rectangle([cap_x + 4, rail_y0 + 4, cap_x + seg_w - 4, rail_y0 + rail_h - 4], radius=17,
                        fill=(14, 52, 68, 240), outline=rgba(CYAN, 0.95), width=2)
    f_bc = get_font("mono", 13)
    for i, b in enumerate(beats):
        cx = rail_x0 + (i + 0.5) * seg_w
        col = lerp_rgb(TEXT_DIM, TEXT_PRI, w[i])
        draw_text_centered(d, cx, rail_y0 + 13, b["label"], f_bc, col, 0.98)

    d.line([(52, 84), (W - 52, 84)], fill=(34, 52, 80, 140), width=1)

    # =========================================================================
    # 2. WEIGHT TYING ARCH ABOVE BACKBONE (E at x=144 <-> W_tie at x=1368)
    # =========================================================================
    arc_col = lerp_rgb(SLATE, AMBER, clamp(w[3] + w[6] * (1.0 - fold_p)))
    arc_a = 0.25 + 0.70 * clamp(w[3] + w[5] * 0.4 + w[6] * (1.0 - fold_p * 0.65))
    ax_l, ax_r, ay_top, ay_bot = 144, 1368, 118, 176
    # Clean rounded rectilinear top rail
    d.line([(ax_l, ay_bot), (ax_l, ay_top), (ax_r, ay_top), (ax_r, 204)], fill=rgba(arc_col, arc_a), width=3 if w[3] > 0.3 else 2)
    draw_arrow_head(d, ax_r, 204, "down", arc_col, arc_a, sz=7)
    # Traveling golden pulse along tying arc during Beat 4 (drawn underneath pill label!)
    if w[3] > 0.15:
        ph = (t * 0.45) % 1.0
        px = ax_l + (ax_r - ax_l) * ph
        draw_packet(d, px, ay_top, AMBER, w[3], r=5)
    tie_lbl = "Weight Tying  ( E <-> W_tie )" if fold_p < 0.6 else "Folded Weight  ( W_served = W_tie + s*Delta_W )"
    draw_pill(d, (ax_l + ax_r) // 2, ay_top - 15, tie_lbl, get_font("mono", 14),
              (12, 20, 34, 244), arc_col, border_color=arc_col if w[3] > 0.25 else (44, 66, 98),
              pad_x=14, pad_y=4, alpha=max(0.45, arc_a), anchor="mt")

    # =========================================================================
    # 3. FAR-LEFT: INPUT TOKENS & BASE EMBEDDING (x=52..236, y=176..436)
    # =========================================================================
    in_box = (52, 176, 236, 436)
    draw_glow_box(ov, in_box, CYAN, w[1] * 0.7 + w[0] * 0.4, radius=18)
    d.rounded_rectangle(in_box, radius=18, fill=(13, 22, 38, 235),
                        outline=rgba(lerp_rgb(SLATE, CYAN, f_input), 0.85), width=2)
    draw_text_centered(d, 144, 196, "INPUT", get_font("mono", 14), CYAN if f_input > 0.6 else TEXT_DIM, f_input)
    draw_text_centered(d, 144, 224, "Token Stream", get_font("bold", 21), TEXT_PRI, f_input)
    draw_pill(d, 144, 260, "x_{t-1},  x_t", get_font("mono", 16), (18, 32, 54, 230), CYAN,
              border_color=(42, 92, 128), pad_x=12, pad_y=6, alpha=f_input, anchor="mt")
    d.rounded_rectangle([74, 318, 214, 412], radius=12, fill=(18, 30, 50, 230),
                        outline=rgba(lerp_rgb(SLATE, AMBER, w[3]), 0.85), width=2)
    draw_text_centered(d, 144, 336, "Embedding E", get_font("bold", 18), TEXT_PRI, f_input)
    draw_text_centered(d, 144, 364, "V = 50,304", get_font("mono", 14), TEXT_DIM, f_input)
    draw_text_centered(d, 144, 384, "h_0 in R^d", get_font("mono", 14), CYAN, f_input)

    # Wire DOWN from Input (x=144, y=436) -> Chorus-PLE Host Bank (y=550)
    down_col = lerp_rgb(SLATE, CYAN, clamp(w[1] + w[2] * 0.6 + w[6] * 0.7))
    d.line([(144, 436), (144, 550)], fill=rgba(down_col, 0.78), width=3)
    draw_arrow_head(d, 144, 550, "down", down_col, 0.9, sz=7)
    d.text((156, 466), "Raw Token IDs", font=get_font("mono", 13), fill=rgba(down_col, 0.9))
    d.text((156, 484), "(1 upfront fetch)", font=get_font("mono", 12), fill=rgba(TEXT_DIM, 0.85))
    if w[1] + w[2] + w[6] > 0.1:
        ph = (t * 0.95) % 1.0
        draw_packet(d, 144, 436 + (550 - 436) * ph, CYAN, clamp(w[1] + w[2] + w[6]), r=5)

    # =========================================================================
    # 4. CENTER SPINE: TRANSFORMER BACKBONE (L1..L, x=278..1128, y=176..436)
    # =========================================================================
    layers = [
        ("L1", "ODD", True, 278, 410),
        ("L2", "EVEN", False, 446, 578),
        ("L3", "ODD", True, 614, 746),
        ("L-1", "ODD", True, 834, 966),
        ("L", "FINAL", False, 1002, 1128),
    ]
    # Horizontal forward pipes between blocks (y=306)
    pipe_segs = [(236, 278), (410, 446), (578, 614), (746, 834), (966, 1002), (1128, 1192)]
    fwd_col = lerp_rgb(SLATE, CYAN, clamp(w[0] + w[1] * 0.4 + w[2] * 0.8 + w[6]))
    for sx0, sx1 in pipe_segs:
        d.line([(sx0, 306), (sx1, 306)], fill=rgba(fwd_col, 0.65), width=3)
        if sx1 - sx0 < 60:
            draw_arrow_head(d, sx1, 306, "right", fwd_col, 0.85, sz=6)
    draw_text_centered(d, 790, 286, "• • •", get_font("bold", 24), TEXT_DIM, 0.85)

    # Continuous flowing forward token pulse along y=306 (all beats except heavy Beat 6 focus)
    fwd_vis = 1.0 - 0.65 * f_backprop
    if fwd_vis > 0.1:
        for k in range(3):
            ph = ((t * 0.34 + k / 3.0) % 1.0)
            px = 236 + (1192 - 236) * ph
            draw_packet(d, px, 306, CYAN, 0.9 * fwd_vis, r=5)

    # Backward gradient highway (y=154 above backbone, right-to-left) glowing brightly during Beat 6!
    if f_backprop > 0.08:
        b_y = 154
        d.line([(1192, 204), (1192, b_y), (278, b_y)], fill=rgba(AMBER, 0.85 * f_backprop), width=4)
        draw_arrow_head(d, 278, b_y, "left", AMBER, f_backprop, sz=8)
        for k in range(5):
            ph = ((t * 0.58 + k / 5.0) % 1.0)
            px = 1192 - (1192 - 278) * ph
            draw_packet(d, px, b_y, AMBER, f_backprop, r=6)
        # Tap downward arrows into each layer top
        for lx_c in [344, 512, 680, 900, 1065]:
            d.line([(lx_c, b_y), (lx_c, 174)], fill=rgba(AMBER, 0.72 * f_backprop), width=2)
            draw_arrow_head(d, lx_c, 176, "down", AMBER, f_backprop, sz=5)

    # Draw each Transformer Layer Card
    odd_gate_xs = []
    for lname, tag, is_odd, lx0, lx1 in layers:
        lbox = (lx0, 176, lx1, 436)
        lcx = (lx0 + lx1) // 2
        # Highlight odd layers strongly during Beat 3 (Gating), all layers during Beat 6 (Backprop)
        l_active = w[2] if is_odd else 0.0
        l_col = lerp_rgb(SLATE, MINT if is_odd else CYAN, clamp(l_active + w[6] * 0.5))
        if f_backprop > 0.25:
            l_col = lerp_rgb(l_col, AMBER, f_backprop * 0.85)
        l_alpha = f_lvl(w[0] * 0.65 + (w[2] if is_odd else w[2] * 0.15) + w[5] + w[6] * 0.85)

        if is_odd and w[2] > 0.15:
            draw_glow_box(ov, lbox, MINT, w[2] * 0.85, radius=16)
        elif f_backprop > 0.2:
            draw_glow_box(ov, lbox, AMBER, f_backprop * 0.55, radius=16)

        d.rounded_rectangle(lbox, radius=16, fill=(14, 23, 40, 236),
                            outline=rgba(l_col, 0.88 if l_alpha > 0.6 else 0.45), width=2)
        draw_text_centered(d, lcx, 200, f"Layer {lname}", get_font("bold", 21), TEXT_PRI, l_alpha)

        tag_col = MINT if is_odd else (AMBER if tag == "FINAL" else TEXT_DIM)
        tag_bg = (10, 44, 46, 225) if is_odd else (24, 34, 52, 220)
        draw_pill(d, lcx, 236, tag, get_font("mono", 13), tag_bg, tag_col,
                  border_color=tag_col if (is_odd and l_alpha > 0.5) else None,
                  pad_x=10, pad_y=3, alpha=l_alpha, anchor="mt")

        # Internal Attn + FFN/MoE micro-bars
        d.rounded_rectangle([lx0 + 14, 276, lx1 - 14, 318], radius=8, fill=(20, 32, 52, int(225 * l_alpha)))
        draw_text_centered(d, lcx, 289, "Attention", get_font("mono", 14), TEXT_SEC, l_alpha)
        d.rounded_rectangle([lx0 + 14, 330, lx1 - 14, 372], radius=8, fill=(20, 32, 52, int(225 * l_alpha)))
        draw_text_centered(d, lcx, 343, "FFN / MoE", get_font("mono", 14), TEXT_SEC, l_alpha)

        if is_odd:
            odd_gate_xs.append(lcx)
            # Bottom gate injection port (+ o)
            g_col = lerp_rgb(SLATE, MINT, clamp(w[2] + w[1] * 0.4 + w[6] * 0.8))
            d.rounded_rectangle([lcx - 36, 392, lcx + 36, 424], radius=10,
                                fill=(10, 42, 46, int(235 * l_alpha)), outline=rgba(g_col, 0.95), width=2)
            draw_text_centered(d, lcx, 400, "+ g*v", get_font("mono", 14), g_col, max(0.55, l_alpha))
        else:
            draw_text_centered(d, lcx, 400, "pass-thru", get_font("mono", 12), TEXT_DIM, l_alpha * 0.75)

    # --- BOTTLENECK BARRIER between Layer L (x=1128) and Output Head (x=1192) ---
    bn_x = 1160
    if f_bneck > 0.05:
        pulse = 0.7 + 0.3 * math.sin(t * 5.0)
        d.rounded_rectangle([bn_x - 6, 178, bn_x + 6, 434], radius=6,
                            fill=rgba(CORAL, 0.85 * f_bneck * pulse))
        # Animated bounced red gradient dot hitting wall from right
        bph = (t * 1.4) % 1.0
        if bph < 0.5:
            bx = 1218 - (1218 - (bn_x + 12)) * (bph * 2.0)
            by = 250
        else:
            f = (bph - 0.5) * 2.0
            bx = (bn_x + 12) + 46 * f
            by = 250 + 52 * f
        draw_packet(d, bx, by, CORAL, f_bneck, r=5)

    # =========================================================================
    # 5. UPPER-RIGHT: OUTPUT HEAD + CONTINUOUS IN-PLACE SERVING FOLD (x=1192..1868)
    # =========================================================================
    oh_box = (1192, 152, 1868, 464)
    oh_col = lerp_rgb(SLATE, AMBER, clamp(w[3] + w[5] * 0.7))
    oh_col = lerp_rgb(oh_col, MINT, clamp(w[4] + w[6]))
    oh_glow = clamp(w[3] + w[4] + w[5] * 0.6 + w[6])
    draw_glow_box(ov, oh_box, oh_col, oh_glow * 0.7, radius=22)
    d.rounded_rectangle(oh_box, radius=22, fill=(13, 21, 36, 236),
                        outline=rgba(oh_col, 0.85 if oh_glow > 0.25 else 0.45), width=2)

    oh_title = "OUTPUT HEAD  •  TRAINING" if fold_p < 0.5 else "OUTPUT HEAD  •  SERVING (1.0x FLOPs)"
    oh_tcol = AMBER if fold_p < 0.5 else MINT
    d.text((1218, 168), oh_title, font=get_font("mono", 15), fill=rgba(oh_tcol, 0.96))

    # --- LINEAR PROJECTION: Continuous Physical Fold of W_tie + s*Delta_W -> W_served! ---
    # When fold_p = 0: Top box y=204..294, Bottom box y=326..416
    # When fold_p = 1: Both glide smoothly to center y=250..374 and fuse into ONE glowing W_served block!
    top_y = lerp(206, 260, fold_p)
    bot_y = lerp(328, 260, fold_p)
    sep_a = 1.0 - smoothstep((fold_p - 0.35) / 0.45)  # separate cards fade cleanly as they overlap
    mer_a = smoothstep((fold_p - 0.45) / 0.45)        # unified W_served card blooms seamlessly!

    if sep_a > 0.02:
        # W_tie box
        wt_box = (1216, top_y, 1500, top_y + 92)
        d.rounded_rectangle(wt_box, radius=14, fill=(18, 30, 50, int(238 * sep_a)),
                            outline=rgba(CYAN if f_tying > 0.6 else SLATE, 0.9 * sep_a), width=2)
        draw_text_centered(d, 1358, top_y + 18, "W_tie  (Tied to E)", get_font("bold", 20), CYAN, f_tying * sep_a)
        draw_text_centered(d, 1358, top_y + 52, "grad scale = 1.00x", get_font("mono", 15), TEXT_SEC, f_tying * sep_a)

        # s * Delta_W box
        dw_box = (1216, bot_y, 1500, bot_y + 92)
        d.rounded_rectangle(dw_box, radius=14, fill=(34, 26, 16, int(238 * sep_a)),
                            outline=rgba(AMBER if f_tying > 0.6 else SLATE, 0.95 * sep_a), width=2)
        draw_text_centered(d, 1358, bot_y + 18, "+ s * Delta_W", get_font("bold", 20), AMBER, f_tying * sep_a)
        draw_text_centered(d, 1358, bot_y + 52, "s = 0.05  (residual)", get_font("mono", 15), TEXT_SEC, f_tying * sep_a)

        # Sum node (+) connecting both matrices to logits z
        d.line([(1500, top_y + 46), (1532, 310)], fill=rgba(CYAN, 0.8 * sep_a), width=2)
        d.line([(1500, bot_y + 46), (1532, 310)], fill=rgba(AMBER, 0.8 * sep_a), width=2)
        d.ellipse([1518, 296, 1546, 324], fill=(16, 34, 52, int(245 * sep_a)), outline=rgba(TEXT_PRI, sep_a), width=2)
        draw_text_centered(d, 1532, 300, "+", get_font("bold", 20), TEXT_PRI, sep_a)

    if mer_a > 0.02:
        # Unified Folded W_served Standard LM Head!
        ws_box = (1216, 232, 1516, 396)
        draw_glow_box(ov, ws_box, MINT, mer_a * 0.95, radius=18)
        d.rounded_rectangle(ws_box, radius=18, fill=(8, 42, 48, int(246 * mer_a)),
                            outline=rgba(MINT, 1.0 * mer_a), width=3)
        draw_pill(d, 1366, 248, "ALGEBRAICALLY FOLDED", get_font("mono", 13),
                  (10, 64, 56, 240), MINT, border_color=MINT, pad_x=10, pad_y=3, alpha=mer_a, anchor="mt")
        draw_text_centered(d, 1366, 286, "W_served", get_font("black", 34), TEXT_PRI, mer_a)
        draw_text_centered(d, 1366, 330, "= W_tie + s * Delta_W", get_font("mono", 16), CYAN, mer_a)
        draw_text_centered(d, 1366, 360, "1 Standard LM Head (1.0x)", get_font("bold", 16), MINT, mer_a)

    # Wire from linear head -> Sigsoftmax (logits z)
    d.line([(1546 if sep_a > 0.4 else 1516, 310), (1578, 310)], fill=rgba(CYAN, 0.85), width=3)
    draw_arrow_head(d, 1578, 310, "right", CYAN, 0.9, sz=6)
    d.text((1548, 280), "z", font=get_font("mono", 16), fill=rgba(TEXT_PRI, 0.9))

    # --- RIGHT SUB-BLOCK: 2-SCALAR GENERALIZED SIGSOFTMAX (x=1578..1846, y=206..420) ---
    sig_box = (1578, 206, 1846, 420)
    # Morphs from standard Softmax (Beat 1) -> Generalized Sigsoftmax (from Beat 2 onward, spotlight Beat 5!)
    sig_on = smoothstep((t - beats[4]["start"] + 1.5) / 2.2)
    sig_col = lerp_rgb(CORAL if f_bneck > 0.3 else SLATE, MINT, sig_on)
    if w[4] > 0.15:
        draw_glow_box(ov, sig_box, MINT, w[4] * 0.9, radius=16)
    d.rounded_rectangle(sig_box, radius=16, fill=(12, 28, 42, 238),
                        outline=rgba(sig_col, 0.92 if f_sigsm > 0.55 else 0.5), width=2)

    if sig_on < 0.45:
        a_sm = (1.0 - sig_on / 0.45) * f_sigsm
        draw_text_centered(d, 1712, 238, "Standard Softmax", get_font("bold", 21), CORAL if f_bneck > 0.3 else TEXT_SEC, a_sm)
        draw_text_centered(d, 1712, 278, "p_i = exp(z_i) / Z", get_font("mono", 16), TEXT_PRI, a_sm)
        draw_text_centered(d, 1712, 322, "Linear rank <= d", get_font("mono", 15), CORAL, a_sm)
        draw_text_centered(d, 1712, 356, "98.6% grad lost", get_font("mono", 15), AMBER, a_sm)
    else:
        a_sg = clamp((sig_on - 0.45) / 0.45) * f_sigsm
        draw_pill(d, 1712, 222, "2 LEARNABLE SCALARS", get_font("mono", 12),
                  (10, 52, 48, 235), MINT, border_color=MINT, pad_x=10, pad_y=3, alpha=a_sg, anchor="mt")
        draw_text_centered(d, 1712, 258, "Generalized", get_font("bold", 21), TEXT_PRI, a_sg)
        draw_text_centered(d, 1712, 284, "Sigsoftmax", get_font("bold", 23), MINT, a_sg)
        draw_text_centered(d, 1712, 322, "exp(z) * sig(a*z + b)", get_font("mono", 15), CYAN, a_sg)
        # Two tiny glowing scalar pills (alpha) and (beta)
        draw_pill(d, 1666, 360, "alpha", get_font("mono", 14), (16, 40, 56, 235), AMBER, border_color=AMBER, pad_x=10, pad_y=4, alpha=a_sg, anchor="mt")
        draw_pill(d, 1758, 360, "beta", get_font("mono", 14), (16, 40, 56, 235), AMBER, border_color=AMBER, pad_x=12, pad_y=4, alpha=a_sg, anchor="mt")

    # =========================================================================
    # 6. LOWER-LEFT DOCK: CHORUS-PLE HOST MEMORY & ODD-LAYER GATING (x=52..1128, y=516..918)
    # =========================================================================
    ple_box = (52, 516, 1128, 918)
    ple_col = lerp_rgb(SLATE, CYAN, clamp(w[1] + w[2] * 0.8 + w[6] * 0.7))
    draw_glow_box(ov, ple_box, CYAN, clamp(w[1] + w[2]) * 0.65, radius=20)
    d.rounded_rectangle(ple_box, radius=20, fill=(12, 20, 35, 232),
                        outline=rgba(ple_col, 0.85 if (w[1] + w[2]) > 0.25 else 0.45), width=2)
    d.rounded_rectangle([76, 516, 1104, 520], radius=2, fill=rgba(ple_col, 0.9))

    d.text((78, 534), "PILLAR 1  •  CHORUS-PLE MULTI-GRANULARITY CONDITIONAL MEMORY",
           font=get_font("mono", 15), fill=rgba(CYAN if (w[1] + w[2]) > 0.25 else TEXT_DIM, 0.96))

    # Left Sub-panel: Host RAM / NVMe Lookup Tables (x=76..534, y=568..892)
    bank_box = (76, 568, 534, 892)
    if w[1] > 0.15:
        draw_glow_box(ov, bank_box, CYAN, w[1] * 0.85, radius=14)
    d.rounded_rectangle(bank_box, radius=14, fill=(15, 25, 44, 235),
                        outline=rgba(CYAN if w[1] > 0.25 else (44, 66, 98), 0.9), width=2)
    draw_pill(d, 96, 584, "HOST RAM / NVMe  •  0 GPU HBM", get_font("mono", 13),
              (34, 24, 58, 235), VIOLET, border_color=VIOLET, pad_x=10, pad_y=4, alpha=f_ple_bank)
    d.text((96, 622), "1x Upfront O(1) Table Fetch", font=get_font("bold", 22), fill=rgba(TEXT_PRI, f_ple_bank))

    sub_tables = [
        ("Unigram Token Table", "Exact x_t ID lookup", CYAN),
        ("Bigram Hash Table", "Prime-hash (x_{t-1}, x_t)", MINT),
        ("Suffix N-Gram Hash", "Multi-head contextual n-gram", VIOLET),
    ]
    for k, (st, sd, sc) in enumerate(sub_tables):
        sy = 664 + k * 72
        d.rounded_rectangle([96, sy, 514, sy + 58], radius=10, fill=(18, 31, 52, int(235 * f_ple_bank)),
                            outline=rgba(sc, 0.85 * f_ple_bank), width=2)
        d.text((114, sy + 9), st, font=get_font("bold", 17), fill=rgba(sc, f_ple_bank))
        d.text((114, sy + 33), sd, font=get_font("mono", 14), fill=rgba(TEXT_SEC, f_ple_bank))
        # Animated active lookup sparkle during Beat 2
        if w[1] > 0.15:
            ph = (t * 1.4 + k * 0.33) % 1.0
            sx = 114 + 380 * ph
            draw_packet(d, sx, sy + 29, sc, w[1] * 0.9, r=4)

    # Connecting bus from Host Bank -> Gating Circuit (e_mem)
    d.line([(534, 730), (576, 730)], fill=rgba(CYAN, 0.85 * max(f_ple_bank, f_ple_gate)), width=3)
    draw_arrow_head(d, 576, 730, "right", CYAN, 0.9, sz=7)
    d.text((536, 704), "e_mem", font=get_font("mono", 13), fill=rgba(CYAN, 0.92))

    # Right Sub-panel: Contextual RMS Gating Micro-Circuit (x=576..1104, y=568..892)
    gate_box = (576, 568, 1104, 892)
    if w[2] > 0.15:
        draw_glow_box(ov, gate_box, MINT, w[2] * 0.9, radius=14)
    d.rounded_rectangle(gate_box, radius=14, fill=(11, 28, 40, 236),
                        outline=rgba(MINT if w[2] > 0.25 else (44, 66, 98), 0.92), width=2)
    draw_pill(d, 598, 584, "PER ODD LAYER  •  CONTEXTUAL GATE", get_font("mono", 13),
              (10, 48, 44, 235), MINT, border_color=MINT, pad_x=10, pad_y=4, alpha=f_ple_gate)
    d.text((598, 622), "Contextual RMS Gating Circuit", font=get_font("bold", 22), fill=rgba(TEXT_PRI, f_ple_gate))

    # Clean visual micro-circuit diagram inside gate_box
    # [e_mem] -> [Key k_l / Val v_l] -> [RMS(h_l) . RMS(k_l) / sqrt(d)] -> [sigmoid g_l] -> [g_l * v_l]
    d.rounded_rectangle([598, 668, 766, 742], radius=10, fill=(18, 34, 52, int(235 * f_ple_gate)),
                        outline=rgba(CYAN, 0.85 * f_ple_gate), width=2)
    draw_text_centered(d, 682, 684, "Projections", get_font("bold", 16), CYAN, f_ple_gate)
    draw_text_centered(d, 682, 710, "k_l, v_l = P_l(e)", get_font("mono", 13), TEXT_SEC, f_ple_gate)

    d.line([(766, 705), (798, 705)], fill=rgba(MINT, 0.85 * f_ple_gate), width=2)
    draw_arrow_head(d, 798, 705, "right", MINT, f_ple_gate, sz=6)

    d.rounded_rectangle([798, 668, 1082, 742], radius=10, fill=(14, 40, 46, int(235 * f_ple_gate)),
                        outline=rgba(MINT, 0.9 * f_ple_gate), width=2)
    draw_text_centered(d, 940, 682, "RMS Cosine Gate", get_font("bold", 16), MINT, f_ple_gate)
    draw_text_centered(d, 940, 709, "g_l = sig(RMS(h)*RMS(k)/sqrt(d))", get_font("mono", 13), TEXT_PRI, f_ple_gate)

    # Output residual injection equation bar
    d.rounded_rectangle([598, 766, 1082, 822], radius=10, fill=(16, 30, 48, int(230 * f_ple_gate)),
                        outline=rgba(CYAN, 0.75 * f_ple_gate), width=1)
    draw_text_centered(d, 840, 785, "Odd-Layer Injection:  h_l <- h_l + g_l * v_l",
                       get_font("mono", 15), CYAN, f_ple_gate)

    d.text((598, 844), "• Even layers untouched (zero interference with MoE routing)",
           font=get_font("regular", 16), fill=rgba(TEXT_SEC, f_ple_gate))
    d.text((598, 867), "• Zero extra output LM-head matrix multiplications",
           font=get_font("medium", 16), fill=rgba(MINT, f_ple_gate))

    # --- 3 VERTICAL CONDUITS rising from Chorus-PLE Dock (y=516) -> Odd Layers (y=436) ---
    cond_col = lerp_rgb(SLATE, MINT, clamp(w[2] + w[1] * 0.45 + w[6] * 0.85))
    cond_a = 0.35 + 0.65 * clamp(w[2] + w[1] * 0.45 + w[6] * 0.85)
    for j, ox in enumerate(odd_gate_xs):
        d.line([(ox, 516), (ox, 436)], fill=rgba(cond_col, cond_a), width=3)
        draw_arrow_head(d, ox, 436, "up", cond_col, cond_a, sz=7)
        if w[2] + w[1] + w[6] > 0.1:
            ph = ((t * 1.15 + j * 0.31) % 1.0)
            py = 516 - (516 - 436) * ph
            draw_packet(d, ox, py, MINT, clamp(w[2] + w[1] * 0.5 + w[6]), r=5)

    # =========================================================================
    # 7. LOWER-RIGHT DOCK: LIVE TELEMETRY & MATH INSPECTOR (x=1192..1868)
    # =========================================================================
    draw_inspector_content(ov, d, t, w, fold_p, beats)

    # Top-most unobstructed floating status callouts (drawn ABOVE all boxes!)
    if f_bneck > 0.05:
        draw_pill(d, 1160, 474, "BOTTLENECK: 98.6% LOST", get_font("mono", 13),
                  (56, 16, 28, 246), CORAL, border_color=CORAL, pad_x=12, pad_y=4, alpha=f_bneck, anchor="mt")
    if f_backprop > 0.08:
        draw_pill(d, 704, 468, "SURGING BACKWARD GRADIENT WAVE  (up to 2.17x ||grad h||)",
                  get_font("mono", 14), (56, 36, 10, 246), AMBER, border_color=AMBER,
                  pad_x=14, pad_y=4, alpha=f_backprop, anchor="mt")

    img.alpha_composite(ov)

    # Synchronized cinema subtitles
    draw_subtitle(img, t, _G["cues"])

    # Gentle master intro/outro fade veil (no mid-video cuts!)
    if master_a < 0.998:
        veil = Image.new("RGBA", (W, H), (0, 0, 0, int((1.0 - master_a) * 255)))
        img.alpha_composite(veil)

    return img.convert("RGB")


def worker_render_chunk(args):
    frame_indices, out_dir = args
    for idx in frame_indices:
        frame = render_frame_at(idx / float(FPS))
        frame.save(os.path.join(out_dir, f"frame_{idx:05d}.jpg"), format="JPEG", quality=92, optimize=False)
    return len(frame_indices)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true", help="Render 1 peak frame per continuous beat")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    with open(VIDEO_DIR / "arch_timeline.json") as f:
        timeline = json.load(f)

    if args.preview:
        PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
        init_worker(timeline)
        for i, b in enumerate(timeline["beats"]):
            # Pick ~65% into each beat (or 75% for Beat 7 after fold completes)
            frac = 0.72 if i == 6 else 0.58
            ts = b["start"] + b["duration"] * frac
            im = render_frame_at(ts)
            out_p = PREVIEW_DIR / f"beat{i + 1}_{b['id']}.jpg"
            im.save(out_p, quality=94)
            print(f"Saved preview {out_p} (t={ts:.2f}s)")
        return

    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    total_frames = int(math.ceil(timeline["total_sec"] * FPS))
    print(f"Rendering {total_frames} frames ({timeline['total_sec']:.2f}s @ {FPS}fps) using {args.workers} workers...")

    chunks = [[] for _ in range(args.workers * 4)]
    for i in range(total_frames):
        chunks[i % len(chunks)].append(i)
    tasks = [(c, str(FRAMES_DIR)) for c in chunks if c]

    done = 0
    with Pool(processes=args.workers, initializer=init_worker, initargs=(timeline,)) as pool:
        for cnt in pool.imap_unordered(worker_render_chunk, tasks):
            done += cnt
            if done % 400 < cnt or done == total_frames:
                print(f"  progress: {done}/{total_frames} ({100.0 * done / total_frames:.1f}%)", flush=True)
    print("All continuous architecture frames rendered successfully!")


if __name__ == "__main__":
    main()
