#!/usr/bin/env python3
"""
Builds synchronized voiceover + seamless continuous ambient synth score
for the single-shot (no scene cuts) CHORUS-GRAD architecture explainer video.
Saves arch_audio_mix.wav & arch_timeline.json (leaves original promo untouched).
"""
import json
import subprocess
import wave
from pathlib import Path
import numpy as np

VIDEO_DIR = Path(__file__).resolve().parent
TMP_DIR = VIDEO_DIR / "tmp_arch_audio"
TMP_DIR.mkdir(parents=True, exist_ok=True)

SR = 44100

# 7 continuous beats on ONE persistent architecture canvas (no cuts!)
BEATS = [
    {
        "id": "beat1_bottleneck",
        "label": "1. Bottleneck",
        "lead_pad": 0.8,
        "tail_pad": 0.9,
        "text": (
            "Welcome to a continuous walkthrough of the Chorus-Grad architecture. "
            "In a standard Transformer, every token flows left to right into a single rank-d output head. "
            "Forward, this squeezes fifty thousand vocabulary logits through a narrow bottleneck. "
            "Backward, ninety-eight point six percent of logit gradient energy vanishes in the null space before reaching the backbone."
        ),
    },
    {
        "id": "beat2_chorus_ple",
        "label": "2. Chorus-PLE",
        "lead_pad": 0.5,
        "tail_pad": 0.8,
        "text": (
            "Chorus-Grad attacks both ends of this pipeline with zero extra output matmuls. "
            "On the input side, Chorus-PLE performs one upfront O-of-1 lookup per token across multi-granularity unigram, bigram, and suffix hash tables. "
            "Because this lookup depends only on raw token IDs, the entire memory bank lives in host RAM or NVMe with zero GPU HBM overhead and asynchronous prefetching."
        ),
    },
    {
        "id": "beat3_gating",
        "label": "3. Odd-Layer Gate",
        "lead_pad": 0.5,
        "tail_pad": 0.8,
        "text": (
            "Rather than dumping memory only at layer zero, Chorus-PLE injects projected memory vectors into every odd Transformer layer via contextual RMS gating. "
            "Each odd layer compares its normalized hidden state against a memory key through a sigmoid gate, dynamically pulling in lexical facts only when context demands it — "
            "completely orthogonal to MoE expert routing."
        ),
    },
    {
        "id": "beat4_residual_tying",
        "label": "4. Residual Tying",
        "lead_pad": 0.5,
        "tail_pad": 0.8,
        "text": (
            "Now follow the hidden state to the output head. "
            "Instead of a training-only wide head that triggers the Offloading Trap, we decompose the unembedding into a tied embedding matrix plus a gradient-scaled residual: W-tie plus s times Delta-W, with s equal to 0.05. "
            "This gently decouples input and output gradient scales while always supervising the exact served projection."
        ),
    },
    {
        "id": "beat5_sigsoftmax",
        "label": "5. 2-Scalar Head",
        "lead_pad": 0.5,
        "tail_pad": 0.8,
        "text": (
            "Next, right before normalization, we replace standard softmax with a two-scalar Generalized Sigsoftmax: "
            "probability proportional to exp of z times sigmoid of alpha z plus beta. "
            "With literally two learnable scalars and zero extra matrix multiplications, this nonlinear warp breaks the rank-d softmax bottleneck and beats a two-layer deeper baseline on its own."
        ),
    },
    {
        "id": "beat6_backprop",
        "label": "6. Gradient Flow",
        "lead_pad": 0.5,
        "tail_pad": 0.9,
        "text": (
            "Now watch backpropagation reverse across the exact same canvas. "
            "Because Generalized Sigsoftmax reshapes the Jacobian and residual tying unlocks specialized output directions, "
            "backward gradient norm entering the Transformer backbone surges by up to two point one seven times — fueling faster learning across every layer."
        ),
    },
    {
        "id": "beat7_fold",
        "label": "7. Serving Fold",
        "lead_pad": 0.6,
        "tail_pad": 2.4,
        "text": (
            "Finally, when training ends, watch the serving fold happen right in place. "
            "W-tie and s times Delta-W algebraically collapse into one standard LM-head matrix with parity below five times ten to the minus three. "
            "At inference, Chorus-Grad runs at strictly 1.0x LM-head flops — one upfront host fetch, gated odd layers, and one standard output head."
        ),
    },
]


def synth_tts(text: str, out_wav: Path):
    aiff = out_wav.with_suffix(".aiff")
    subprocess.run(["say", "-v", "Daniel", "-r", "182", "-o", str(aiff), text], check=True)
    subprocess.run(
        ["/usr/bin/afconvert", "-f", "WAVE", "-d", f"LEI16@{SR}", "-c", "1", str(aiff), str(out_wav)],
        check=True,
    )
    aiff.unlink(missing_ok=True)
    with wave.open(str(out_wav), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    # Trim leading/trailing near-silence gently
    nz = np.where(np.abs(samples) > 0.008)[0]
    if len(nz) > 0:
        s0 = max(0, nz[0] - int(0.06 * SR))
        s1 = min(len(samples), nz[-1] + int(0.12 * SR))
        samples = samples[s0:s1]
    return samples


def build_ambient_bed(total_samples: int, beat_starts_sec: list[float]) -> np.ndarray:
    t = np.arange(total_samples, dtype=np.float32) / SR
    # Smooth, meditative DeepMind/3Blue1Brown style warm pad progression (Am9 -> Fmaj9 -> Cmaj9 -> Gsus4)
    chords = [
        [110.00, 164.81, 220.00, 261.63, 329.63, 493.88],  # Am9
        [87.31,  130.81, 174.61, 220.00, 261.63, 392.00],  # Fmaj9
        [130.81, 196.00, 246.94, 293.66, 329.63, 392.00],  # Cmaj9
        [98.00,  146.83, 196.00, 261.63, 293.66, 392.00],  # Gsus4
    ]
    bar_sec = 8.0
    left = np.zeros(total_samples, dtype=np.float32)
    right = np.zeros(total_samples, dtype=np.float32)

    # Smooth crossfaded chord pads
    n_bars = int(np.ceil((total_samples / SR) / bar_sec)) + 1
    for b in range(n_bars):
        c = chords[b % len(chords)]
        t0 = b * bar_sec
        t1 = (b + 1) * bar_sec
        i0 = max(0, int((t0 - 1.5) * SR))
        i1 = min(total_samples, int((t1 + 1.5) * SR))
        if i0 >= i1:
            continue
        seg_t = t[i0:i1]
        env = np.clip((seg_t - (t0 - 1.5)) / 2.2, 0, 1) * np.clip(((t1 + 1.5) - seg_t) / 2.2, 0, 1)
        env = env * env * (3 - 2 * env)  # smoothstep
        pad_l = np.zeros_like(seg_t)
        pad_r = np.zeros_like(seg_t)
        for k, freq in enumerate(c):
            detune = 1.0 + (0.0018 if k % 2 == 0 else -0.0018)
            w = 0.24 / (1.0 + 0.35 * k)
            pad_l += w * np.sin(2 * np.pi * freq * seg_t + k * 0.7)
            pad_r += w * np.sin(2 * np.pi * (freq * detune) * seg_t + k * 1.1)
        left[i0:i1] += pad_l * env
        right[i0:i1] += pad_r * env

    # Subtle gentle pulse shimmer (soft arpeggiated sine plucks, low volume, zero jarring rhythm)
    shimmer_freqs = [329.63, 392.00, 493.88, 523.25, 440.00, 392.00]
    step_sec = 1.0
    n_steps = int(total_samples / SR / step_sec)
    for s in range(n_steps):
        st = s * step_sec
        idx0 = int(st * SR)
        dur_n = min(int(1.6 * SR), total_samples - idx0)
        if dur_n <= 0:
            break
        lt = np.arange(dur_n, dtype=np.float32) / SR
        f = shimmer_freqs[s % len(shimmer_freqs)]
        env = np.exp(-lt * 2.8) * np.clip(lt / 0.03, 0, 1) * 0.055
        tone = np.sin(2 * np.pi * f * lt) * env
        pan = 0.35 if s % 2 == 0 else 0.65
        left[idx0:idx0 + dur_n] += tone * (1.0 - pan)
        right[idx0:idx0 + dur_n] += tone * pan

    # Very subtle glassy bell ping whenever the spotlight glides to a new beat
    for k, bs in enumerate(beat_starts_sec[1:], start=1):
        idx0 = int(bs * SR)
        dur_n = min(int(1.8 * SR), total_samples - idx0)
        if dur_n <= 0:
            break
        lt = np.arange(dur_n, dtype=np.float32) / SR
        f = 587.33 if k % 2 == 1 else 659.25
        bell = (0.7 * np.sin(2 * np.pi * f * lt) + 0.3 * np.sin(2 * np.pi * f * 2.0 * lt))
        bell *= np.exp(-lt * 2.6) * np.clip(lt / 0.015, 0, 1) * 0.09
        left[idx0:idx0 + dur_n] += bell * 0.9
        right[idx0:idx0 + dur_n] += bell * 1.1

    # Normalize bed gently & apply fade in / fade out
    bed = np.stack([left, right], axis=1)
    peak = np.max(np.abs(bed)) + 1e-6
    bed = bed / peak * 0.20

    fade_in = np.clip(t / 1.5, 0, 1)[:, None]
    fade_out = np.clip(((total_samples / SR) - t) / 2.2, 0, 1)[:, None]
    bed *= fade_in * fade_out
    return bed


def main():
    timeline_beats = []
    voice_clips = []
    cur_t = 0.0

    for b in BEATS:
        wav_p = TMP_DIR / f"{b['id']}.wav"
        clip = synth_tts(b["text"], wav_p)
        speak_start = cur_t + b["lead_pad"]
        speak_end = speak_start + len(clip) / SR
        beat_end = speak_end + b["tail_pad"]
        timeline_beats.append({
            "id": b["id"],
            "label": b["label"],
            "start": round(cur_t, 3),
            "speak_start": round(speak_start, 3),
            "speak_end": round(speak_end, 3),
            "end": round(beat_end, 3),
            "duration": round(beat_end - cur_t, 3),
            "narration": b["text"],
        })
        voice_clips.append((speak_start, clip))
        cur_t = beat_end

    total_sec = cur_t
    total_samples = int(np.ceil(total_sec * SR))
    voice_track = np.zeros(total_samples, dtype=np.float32)
    voice_env = np.zeros(total_samples, dtype=np.float32)

    for s_t, clip in voice_clips:
        i0 = int(s_t * SR)
        i1 = min(total_samples, i0 + len(clip))
        voice_track[i0:i1] += clip[:i1 - i0]
        # smooth ducking envelope around speech
        pad_n = int(0.25 * SR)
        d0 = max(0, i0 - pad_n)
        d1 = min(total_samples, i1 + pad_n)
        voice_env[d0:d1] = 1.0

    # Smooth ducking envelope with box filter
    win = int(0.35 * SR)
    kernel = np.ones(win, dtype=np.float32) / win
    duck_smooth = np.convolve(voice_env, kernel, mode="same")
    duck_gain = 1.0 - 0.56 * np.clip(duck_smooth, 0, 1)

    # Normalize voice cleanly
    v_peak = np.max(np.abs(voice_track)) + 1e-6
    voice_track = voice_track / v_peak * 0.86

    bed = build_ambient_bed(total_samples, [b["start"] for b in timeline_beats])
    mix = bed * duck_gain[:, None] + voice_track[:, None]
    mix = np.tanh(mix * 1.05) * 0.94  # clean soft limiter

    out_wav = VIDEO_DIR / "arch_audio_mix.wav"
    pcm = (np.clip(mix, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())

    tl = {"total_sec": round(total_sec, 3), "fps": 30, "beats": timeline_beats}
    with open(VIDEO_DIR / "arch_timeline.json", "w") as f:
        json.dump(tl, f, indent=2)

    print(f"Built arch_audio_mix.wav ({total_sec:.2f}s) & arch_timeline.json!")
    for b in timeline_beats:
        print(f"  {b['id']:22s}: {b['start']:6.2f}s -> {b['end']:6.2f}s ({b['duration']:5.2f}s)")


if __name__ == "__main__":
    main()
