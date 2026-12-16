"""Build synchronized narration (macOS Daniel en_GB) + custom DeepMind-style ambient synth score.
Outputs:
  - paper/video/audio_mix.wav (48kHz stereo master)
  - paper/video/timeline.json (exact millisecond-accurate scene timestamps for frame renderer)
"""
from __future__ import annotations

import json
import os
import subprocess
import wave
from pathlib import Path

import numpy as np

VID_DIR = Path(__file__).resolve().parent
VID_DIR.mkdir(parents=True, exist_ok=True)
SR = 48000

SCENES = [
    {
        "id": "scene1_hook",
        "title": "The Dual Vocabulary Bottleneck",
        "pad_before": 0.7,
        "pad_after": 0.9,
        "narration": (
            "Every large language model squeezes fifty thousand words through a single narrow door. "
            "Forward, a rank-d softmax limits output expressivity. "
            "Backward, ninety-eight percent of gradient energy vanishes in the null space. "
            "Introducing Chorus-Grad: escaping the vocabulary bottleneck at zero LM-head overhead."
        ),
    },
    {
        "id": "scene2_dilemma",
        "title": "The Dilemma & The Offloading Trap",
        "pad_before": 0.5,
        "pad_after": 0.8,
        "narration": (
            "Prior fixes face a harsh tradeoff. "
            "Multi-projection heads like onona double LM-head inference flops and regress on one-billion MoE. "
            "Meanwhile, training-only wide heads fall into what we call the Offloading Trap: "
            "the base head coasts on the plateau and collapses once the wide branch anneals away."
        ),
    },
    {
        "id": "scene3_arch",
        "title": "The Chorus-Grad Architecture",
        "pad_before": 0.5,
        "pad_after": 0.9,
        "narration": (
            "Chorus-Grad solves both sides with zero extra output matmuls. "
            "First, Chorus-PLE performs one upfront host-memory fetch of multi-granularity n-grams, "
            "injected across odd layers via contextual gating. "
            "Second, Gradient-Scaled Residual Tying and a two-scalar Generalized Sigsoftmax "
            "lift output rank and double backward gradient flow — folding cleanly into one standard LM head at serving."
        ),
    },
    {
        "id": "scene4_scaling",
        "title": "Scaling from 330M to 1B Dense",
        "pad_before": 0.5,
        "pad_after": 0.9,
        "narration": (
            "The gains scale with zero attenuation. "
            "At 330 million parameters over 13.2 billion tokens, a 24-layer Chorus-Grad model "
            "beats a deeper 28-layer standard baseline by 0.016 nats, delivering 1.67x token efficiency. "
            "At 1 billion dense parameters, it maintains 1.40x token efficiency and a 0.015 nat lead."
        ),
    },
    {
        "id": "scene5_downstream_moe",
        "title": "Downstream Explosion & MoE Victory",
        "pad_before": 0.5,
        "pad_after": 0.9,
        "narration": (
            "Downstream gains double with scale. "
            "At 1 billion parameters, Chorus-Grad boosts 8-task accuracy by 1.62 percentage points to 58.51 percent — "
            "winning 7 of 8 tasks, slashing LAMBADA perplexity by 10.6 percent, "
            "and surpassing 40-TPP onona using half the training tokens. "
            "Better yet, on 8-expert MoE, Chorus-Grad eliminates routing conflict and leads standard MoE by 0.028 nats."
        ),
    },
    {
        "id": "scene6_outro",
        "title": "Zero Overhead, Maximum Scale",
        "pad_before": 0.5,
        "pad_after": 2.2,
        "narration": (
            "One-x LM-head flops. Up to 1.67x token efficiency. Zero attenuation to one billion parameters. "
            "Chorus-Grad."
        ),
    },
]


def synth_narration(scene_id: str, text: str) -> np.ndarray:
    aiff_path = VID_DIR / f"_tmp_{scene_id}.aiff"
    wav_path = VID_DIR / f"_tmp_{scene_id}.wav"
    subprocess.run(["say", "-v", "Daniel", "-r", "184", "-o", str(aiff_path), text], check=True)
    # Native macOS afconvert: AIFF -> 48kHz mono 16-bit PCM WAV (zero Homebrew dependency!)
    subprocess.run(
        ["afconvert", "-f", "WAVE", "-d", f"LEI16@{SR}", "-c", "1", str(aiff_path), str(wav_path)],
        check=True,
    )
    with wave.open(str(wav_path), "rb") as wf:
        raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    aiff_path.unlink(missing_ok=True)
    wav_path.unlink(missing_ok=True)
    # Clean normalization & gentle soft-clipping for crisp broadcast voice presence
    raw = raw - float(np.mean(raw))
    rms = float(np.sqrt(np.mean(raw * raw) + 1e-10))
    raw = raw * (0.19 / max(rms, 1e-5))
    raw = np.tanh(raw * 1.15) / 1.15
    return raw.astype(np.float32)


def synth_ambient_score(total_sec: float, transition_times: list[float]) -> np.ndarray:
    """Warm, cinematic DeepMind-style dark ambient synth pad + subtle pulse + soft transition chimes."""
    n = int(total_sec * SR)
    t = np.linspace(0.0, total_sec, n, endpoint=False, dtype=np.float64)

    # Chord progression (Hz): Dm9 -> Bbmaj7 -> Fmaj9 -> Csus4 (cycling every 16s)
    chords = [
        [73.42, 146.83, 220.00, 261.63, 329.63, 349.23],  # Dm9
        [58.27, 116.54, 174.61, 220.00, 293.66, 349.23],  # Bbmaj7
        [87.31, 174.61, 220.00, 261.63, 329.63, 392.00],  # Fmaj9
        [65.41, 130.81, 196.00, 261.63, 293.66, 349.23],  # Csus4
    ]
    bar_len = 4.0
    pad_l = np.zeros(n, dtype=np.float64)
    pad_r = np.zeros(n, dtype=np.float64)

    num_bars = int(np.ceil(total_sec / bar_len))
    for b in range(num_bars):
        t0 = b * bar_len
        t1 = min(total_sec, (b + 1) * bar_len)
        i0 = int(t0 * SR)
        i1 = int(t1 * SR)
        seg_t = t[i0:i1] - t0
        dur = max(1e-6, t1 - t0)
        # Smooth crossfade envelope per chord bar
        fade = min(0.85, dur * 0.35)
        env = np.ones_like(seg_t)
        up = seg_t < fade
        dn = seg_t > (dur - fade)
        env[up] = 0.5 - 0.5 * np.cos(np.pi * seg_t[up] / fade)
        env[dn] = 0.5 - 0.5 * np.cos(np.pi * (dur - seg_t[dn]) / fade)

        freqs = chords[b % len(chords)]
        sig_l = np.zeros_like(seg_t)
        sig_r = np.zeros_like(seg_t)
        for idx, f in enumerate(freqs):
            # Subtle stereo detune for lush wide soundstage
            w = 0.22 if idx == 0 else (0.14 if idx == 1 else 0.085)
            det = 0.0022 * (1 if idx % 2 == 0 else -1)
            sig_l += w * (np.sin(2 * np.pi * f * (1 + det) * t[i0:i1]) + 0.25 * np.sin(2 * np.pi * 2 * f * t[i0:i1]))
            sig_r += w * (np.sin(2 * np.pi * f * (1 - det) * t[i0:i1]) + 0.25 * np.sin(2 * np.pi * 2 * f * t[i0:i1]))
        pad_l[i0:i1] += sig_l * env
        pad_r[i0:i1] += sig_r * env

    # Subtle 120 BPM soft filtered pulse (0.5s period)
    pulse_env = np.exp(-((t % 0.5) * 9.0)) * 0.14
    pulse = np.sin(2 * np.pi * 110.0 * t) * pulse_env
    pad_l += pulse
    pad_r += pulse

    # Soft crystalline bell chime at each scene transition
    for tt in transition_times:
        i0 = int(tt * SR)
        dur_c = 1.6
        i1 = min(n, i0 + int(dur_c * SR))
        if i1 <= i0:
            continue
        ct = np.linspace(0.0, (i1 - i0) / SR, i1 - i0, endpoint=False)
        c_env = np.exp(-ct * 3.4) * (1.0 - np.exp(-ct * 60.0))
        chime = 0.11 * (np.sin(2 * np.pi * 587.33 * ct) + 0.5 * np.sin(2 * np.pi * 880.0 * ct)) * c_env
        pad_l[i0:i1] += chime
        pad_r[i0:i1] += chime * 0.92

    # Master fade in/out
    fade_in = int(1.0 * SR)
    fade_out = int(2.2 * SR)
    pad_l[:fade_in] *= np.linspace(0, 1, fade_in)
    pad_r[:fade_in] *= np.linspace(0, 1, fade_in)
    pad_l[-fade_out:] *= np.linspace(1, 0, fade_out)
    pad_r[-fade_out:] *= np.linspace(1, 0, fade_out)

    stereo = np.stack([pad_l, pad_r], axis=1)
    peak = np.max(np.abs(stereo)) + 1e-8
    return (stereo / peak * 0.32).astype(np.float32)


def main():
    voice_chunks = []
    timeline = []
    cursor = 0.0
    transition_times = []

    for sc in SCENES:
        v = synth_narration(sc["id"], sc["narration"])
        dur_v = len(v) / SR
        start = cursor
        speak_start = start + sc["pad_before"]
        speak_end = speak_start + dur_v
        end = speak_end + sc["pad_after"]
        if cursor > 0.1:
            transition_times.append(start)
        timeline.append({
            "id": sc["id"],
            "title": sc["title"],
            "start": round(start, 3),
            "speak_start": round(speak_start, 3),
            "speak_end": round(speak_end, 3),
            "end": round(end, 3),
            "duration": round(end - start, 3),
            "narration": sc["narration"],
        })
        voice_chunks.append((speak_start, v))
        cursor = end

    total_sec = cursor
    n_total = int(np.ceil(total_sec * SR))
    voice_track = np.zeros(n_total, dtype=np.float32)
    voice_mask = np.zeros(n_total, dtype=np.float32)

    for s_time, v in voice_chunks:
        i0 = int(s_time * SR)
        i1 = min(n_total, i0 + len(v))
        voice_track[i0:i1] = v[: i1 - i0]
        voice_mask[i0:i1] = 1.0

    # Smooth ducking envelope (music drops to 0.28 while speaking, rises to 0.72 in pauses)
    win = int(0.35 * SR)
    kernel = np.ones(win, dtype=np.float32) / win
    smooth_mask = np.convolve(voice_mask, kernel, mode="same")
    duck = 0.72 - 0.46 * np.clip(smooth_mask * 1.4, 0.0, 1.0)

    music = synth_ambient_score(total_sec, transition_times)
    if len(music) < n_total:
        music = np.pad(music, ((0, n_total - len(music)), (0, 0)))
    else:
        music = music[:n_total]

    mix_l = voice_track * 0.92 + music[:, 0] * duck
    mix_r = voice_track * 0.92 + music[:, 1] * duck
    mix = np.stack([mix_l, mix_r], axis=1)
    peak = np.max(np.abs(mix)) + 1e-8
    if peak > 0.96:
        mix = mix / peak * 0.96

    out_wav = VID_DIR / "audio_mix.wav"
    pcm = (np.clip(mix, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())

    meta = {"total_sec": round(total_sec, 3), "fps": 30, "scenes": timeline}
    (VID_DIR / "timeline.json").write_text(json.dumps(meta, indent=2))
    print(f"Built audio_mix.wav ({total_sec:.2f}s) & timeline.json!")
    for s in timeline:
        print(f"  {s['id']:22s}: {s['start']:5.2f}s -> {s['end']:5.2f}s ({s['duration']:5.2f}s)")


if __name__ == "__main__":
    main()
