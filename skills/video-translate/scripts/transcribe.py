#!/usr/bin/env python3
"""Transcribe video speech locally into an SRT file using faster-whisper (0 LLM tokens)."""
import argparse
import os
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from common import SrtEntry, emit_progress, ensure_demucs_stems, ffmpeg_exe, format_srt, probe_video


def extract_wav(audio_src: Path, wav: Path) -> None:
    subprocess.run(
        [ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(audio_src), "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav)],
        check=True,
    )


def load_wav_float32(wav: Path):
    import numpy as np

    with wave.open(str(wav), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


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
    ap.add_argument("--vad", action="store_true", help="Enable Silero VAD filter (may skip soft/BGM-mixed speech)")
    ap.add_argument("--separate-vocals", action="store_true", help="Separate clean vocals with Demucs (cached for dub.py)")
    ap.add_argument("--stems-dir", default=None, help="Shared Demucs cache directory (default: <video_dir>/stems)")
    ap.add_argument("--diarize", action="store_true", help="Run acoustic speaker diarization (CAM++ ONNX) from original audio")
    ap.add_argument("--diarize-threshold", type=float, default=0.46, help="Cosine distance threshold for speaker clustering")
    ap.add_argument("--max-speakers", type=int, default=6, help="Maximum speaker clusters for diarization")
    args = ap.parse_args()

    try:
        from faster_whisper import WhisperModel
    except ImportError:
        sys.exit("faster-whisper not installed. Run scripts/doctor.py first.")

    video = Path(args.video).resolve()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    _, _, total_dur_s, has_audio = probe_video(video)
    if not has_audio:
        sys.exit("Video này không có track âm thanh để tách thoại.")

    device, compute_type = pick_device(args.device, args.compute_type)
    emit_progress(8, f"Đang nạp model Whisper '{args.model}' ({device})...")
    print(f"Loading faster-whisper '{args.model}' on {device} ({compute_type})...", flush=True)
    model = WhisperModel(args.model, device=device, compute_type=compute_type)

    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "audio_16k.wav"
        audio_src = video
        if args.separate_vocals:
            emit_progress(12, "Đang tách vocal sạch BGM bằng Demucs...")
            stems_dir = Path(args.stems_dir) if args.stems_dir else None
            vocals_wav, _ = ensure_demucs_stems(
                video,
                cache_dir=stems_dir,
                progress_cb=lambda msg: emit_progress(15, msg),
            )
            audio_src = vocals_wav
        emit_progress(18, "Đang tách âm thanh 16kHz...")
        extract_wav(audio_src, wav)
        audio_arr = load_wav_float32(wav)
        emit_progress(25, "Đang nhận diện giọng nói...")
        transcribe_kwargs = {
            "language": args.lang,
            "condition_on_previous_text": True,
            "no_speech_threshold": 0.75,
        }
        if args.vad:
            transcribe_kwargs["vad_filter"] = True
            transcribe_kwargs["vad_parameters"] = {"threshold": 0.25, "min_silence_duration_ms": 250, "speech_pad_ms": 100}
        else:
            transcribe_kwargs["vad_filter"] = False
        segments, info = model.transcribe(audio_arr, **transcribe_kwargs)
        print(f"Detected language: {info.language} (prob {info.language_probability:.2f})", flush=True)
        entries = []
        last_pct = 25
        for seg in segments:
            txt = seg.text.strip()
            if not txt:
                continue
            entries.append(
                SrtEntry(
                    index=len(entries) + 1,
                    start_ms=int(round(seg.start * 1000)),
                    end_ms=int(round(seg.end * 1000)),
                    text=txt,
                )
            )
            if total_dur_s > 0:
                pct = min(98, max(25, int(25 + (seg.end / total_dur_s) * 73)))
                if pct >= last_pct + 3:
                    last_pct = pct
                    emit_progress(pct, f"Đang tách thoại ({seg.end:.1f}s / {total_dur_s:.1f}s · {len(entries)} câu)")

        if args.diarize and entries:
            try:
                from diarize import diarize_audio_array, ensure_diarization_model, OnnxSpeakerEmbedder, save_diarization_result

                emit_progress(95, "Đang quét giọng nói gốc để tách người nói (CAM++ ONNX)...")
                mpath = ensure_diarization_model(progress_cb=lambda msg: emit_progress(95, msg))
                res = diarize_audio_array(
                    audio_arr,
                    entries,
                    sr=16000,
                    max_speakers=max(1, args.max_speakers),
                    distance_threshold=max(0.20, min(0.75, args.diarize_threshold)),
                    embedder=OnnxSpeakerEmbedder(mpath),
                )
                sp_path = out.parent / "speakers.json"
                roles_path = out.parent / "vi.roles.json"
                save_diarization_result(res, sp_path, roles_path)
                print(f"Diarized {len(res.get('speakers') or {})} speaker(s) -> {sp_path}", flush=True)
            except Exception as exc:
                print(f"Diarization warning: {exc}", flush=True)

    out.write_text(format_srt(entries), encoding="utf-8")
    emit_progress(100, f"Tách xong {len(entries)} câu thoại")
    print(f"Wrote {len(entries)} lines to {out}", flush=True)


if __name__ == "__main__":
    main()
