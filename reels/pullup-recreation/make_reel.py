#!/usr/bin/env python3
"""Put a newly filmed clip on the pull-up reel's song, at the same timing as the original.

Film the clip with song.m4a playing out loud. This script listens for the song
in the clip's own sound, lines the clip up so the song's second 0 is the reel's
second 0, then swaps the recorded sound for the clean song.

Usage:
    python3 make_reel.py CLIP.mov [--out reel.mp4] [--start SECONDS]

--start SECONDS   skip the listening step: the second of the clip where the
                  reel should begin (use it when the song wasn't played out loud;
                  in the original, the jump starts at 0.9 s and the grab is at 1.4 s).

Needs ffmpeg, numpy, scipy and librosa.
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SONG = os.path.join(HERE, "song.m4a")
SR = 22050
HOP = 128  # 5.8 ms per step, finer than one video frame
MIN_CONFIDENCE = 6.0  # peak height in standard deviations of the cross-correlation


def duration(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", path],
        capture_output=True, text=True, check=True).stdout
    return float(json.loads(out)["format"]["duration"])


def decode(path):
    """Mono float audio at SR, decoded by ffmpeg."""
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
        capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


def onset_envelope(y):
    import librosa
    env = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)
    return (env - env.mean()) / (env.std() + 1e-9)


def find_song(clip_path):
    """Seconds into the clip where the song's second 0 is heard, and a confidence score."""
    from scipy.signal import correlate
    clip_audio = decode(clip_path)
    if clip_audio.size < SR:
        return None, 0.0
    song_env = onset_envelope(decode(SONG))
    clip_env = onset_envelope(clip_audio)
    corr = correlate(clip_env, song_env, mode="full", method="fft")
    lags = np.arange(-len(song_env) + 1, len(clip_env))
    best = int(np.argmax(corr))
    confidence = float((corr[best] - corr.mean()) / (corr.std() + 1e-9))
    # parabolic refinement between neighbouring steps
    frac = 0.0
    if 0 < best < len(corr) - 1:
        a, b, c = corr[best - 1], corr[best], corr[best + 1]
        denom = a - 2 * b + c
        if denom != 0:
            frac = 0.5 * (a - c) / denom
    return (lags[best] + frac) * HOP / SR, confidence


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clip")
    ap.add_argument("--out", default=None)
    ap.add_argument("--start", type=float, default=None)
    args = ap.parse_args()

    reel_len = duration(SONG)
    clip_len = duration(args.clip)
    out = args.out or os.path.splitext(args.clip)[0] + "_reel.mp4"

    if args.start is not None:
        start, how = args.start, "set by hand"
    else:
        start, confidence = find_song(args.clip)
        if start is None or confidence < MIN_CONFIDENCE:
            sys.exit(f"Couldn't hear the song in the clip (confidence {confidence:.1f}, need {MIN_CONFIDENCE}). "
                     "Re-run with --start SECONDS: the second of the clip where the reel should begin.")
        how = f"found by listening, confidence {confidence:.1f}"

    # If the clip starts after the song did, hold its first frame; if it ends early, hold its last.
    pad_front = max(0.0, -start)
    seek = max(0.0, start)
    pad_back = max(0.0, reel_len - (clip_len - seek + pad_front))

    vf = []
    if pad_front or pad_back:
        vf.append(f"tpad=start_mode=clone:start_duration={pad_front:.3f}:stop_mode=clone:stop_duration={pad_back + 0.1:.3f}")
    vf.append("scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,setsar=1,fps=30,format=yuv420p")

    cmd = ["ffmpeg", "-v", "error", "-y",
           "-ss", f"{seek:.3f}", "-i", args.clip,
           "-i", SONG,
           "-map", "0:v:0", "-map", "1:a:0",
           "-vf", ",".join(vf),
           "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-profile:v", "high",
           "-c:a", "aac", "-b:a", "256k", "-ar", "48000",
           "-t", f"{reel_len:.3f}", "-movflags", "+faststart", out]
    subprocess.run(cmd, check=True)

    print(f"Reel starts at {start:+.2f} s of the clip ({how}).")
    if pad_front:
        print(f"Warning: the clip started {pad_front:.2f} s after the song, so its first frame is held that long.")
    if pad_back:
        print(f"Warning: the clip ran out {pad_back:.2f} s early, so its last frame is held that long.")
    print(f"Wrote {out}: {duration(out):.2f} s, 1080x1920, 30 fps.")


if __name__ == "__main__":
    main()
