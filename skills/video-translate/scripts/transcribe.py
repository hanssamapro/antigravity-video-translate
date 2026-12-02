#!/usr/bin/env python3
"""Transcribe video speech locally into an SRT file using faster-whisper (0 LLM tokens)."""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

from common import SrtEntry, ffmpeg_exe, format_srt


def extract_wav(video: Path, wav: Path) -> None:
    subprocess.run(
        [ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000", str(wav)],
        check=True,
    )


def pick_device(device: str, compute_type: str) -> tuple[str, str]:
    if device != "auto":
        ct = compute_type if compute_type != "auto" else ("float16" if device == "cuda" else "int8")
        return device, ct
    try:
        import ctranslate2
        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda", (compute_type if compute_type != "auto" else "float16")
    except Exception:
        pass
    return "cpu", (compute_type if compute_type != "auto" else "int8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Transcribe video speech to SRT using faster-whisper")
    ap.add_argument("video", help="Input video file")
    ap.add_argument("--output", default="work/source.srt", help="Output SRT file")
    ap.add_argument("--lang", default=None, help="Source language code (e.g. zh, en, ja, ko). Omit for auto-detect")
    ap.add_argument("--model", default="medium", help="Whisper model size: tiny, base, small, medium, large-v3")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--compute-type", default="auto", help="float16, int8, float32, or auto")
    args = ap.parse_args()

    try:
        from faster_whisper import WhisperModel
    except ImportError:
        sys.exit("faster-whisper not installed. Run scripts/doctor.py first.")

    video = Path(args.video).resolve()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    device, compute_type = pick_device(args.device, args.compute_type)
    print(f"Loading faster-whisper '{args.model}' on {device} ({compute_type})...")
    model = WhisperModel(args.model, device=device, compute_type=compute_type)

    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "audio_16k.wav"
        extract_wav(video, wav)
        segments, info = model.transcribe(
            str(wav),
            language=args.lang,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 300},
        )
        print(f"Detected language: {info.language} (prob {info.language_probability:.2f})")
        entries = [
            SrtEntry(
                index=i,
                start_ms=int(round(seg.start * 1000)),
                end_ms=int(round(seg.end * 1000)),
                text=seg.text.strip(),
            )
            for i, seg in enumerate(segments, start=1)
            if seg.text.strip()
        ]

    out.write_text(format_srt(entries), encoding="utf-8")
    print(f"Wrote {len(entries)} lines to {out}")


if __name__ == "__main__":
    main()
