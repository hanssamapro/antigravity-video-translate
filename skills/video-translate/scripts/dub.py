#!/usr/bin/env python3
"""Generate synchronized Vietnamese AI dubbing (edge-tts) and mix with background audio."""
import argparse
import array
import asyncio
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

from common import SrtEntry, build_ass, emit_progress, ffmpeg_exe, parse_srt, probe_video, run_ffmpeg_with_progress
from render_sub import build_video_filter

SAMPLE_RATE = 44100


def normalize_rate(rate: str | None) -> str:
    """Normalize Edge-TTS speaking rate to strict `^[+-]\\d+%$` format."""
    val = (rate or "").strip()
    if not val:
        return "+0%"
    if re.fullmatch(r"[+-]\d+%", val):
        return val
    if re.fullmatch(r"[+-]?\d+", val):
        return f"+{val}%" if not val.startswith(("+", "-")) else f"{val}%"
    if re.fullmatch(r"\d+%", val):
        return f"+{val}"
    return "+0%"


def atempo_chain(speed: float) -> str:
    """Build valid FFmpeg atempo filter chain (each stage 0.5..2.0)."""
    stages = []
    s = speed
    while s > 2.0:
        stages.append("atempo=2.0")
        s /= 2.0
    while s < 0.5:
        stages.append("atempo=0.5")
        s /= 0.5
    stages.append(f"atempo={s:.4f}")
    return ",".join(stages)


async def synth_cues(entries: list[SrtEntry], tmp_dir: Path, voice: str, rate: str) -> list[Path]:
    import edge_tts

    safe_rate = normalize_rate(rate)
    paths: list[Path] = []
    for i, e in enumerate(entries):
        pct = int(5 + ((i + 1) / max(1, len(entries))) * 38)
        emit_progress(pct, f"Đang tạo giọng Edge-TTS câu {i + 1}/{len(entries)}...")
        mp3_path = tmp_dir / f"cue_{i:04d}.mp3"
        text = e.text.replace("\n", " ").strip()
        if not text:
            text = "..."
        last_err: Exception | None = None
        for attempt in range(5):
            try:
                comm = edge_tts.Communicate(text, voice=voice, rate=safe_rate)
                await comm.save(str(mp3_path))
                if mp3_path.exists() and mp3_path.stat().st_size > 0:
                    last_err = None
                    break
            except Exception as exc:
                last_err = exc
                await asyncio.sleep(1.2 * (attempt + 1))
        if last_err is not None:
            raise last_err
        paths.append(mp3_path)
        if i + 1 < len(entries):
            await asyncio.sleep(0.25)
    return paths


def wav_duration_ms(wav_path: Path) -> float:
    with wave.open(str(wav_path), "rb") as wf:
        return (wf.getnframes() / wf.getframerate()) * 1000.0


def decode_and_fit(mp3_path: Path, wav_out: Path, slot_ms: float, max_speed: float) -> None:
    raw_wav = wav_out.with_suffix(".raw.wav")
    ff = ffmpeg_exe()
    subprocess.run(
        [
            ff, "-y", "-loglevel", "error", "-i", str(mp3_path),
            "-af", "silenceremove=start_periods=1:start_threshold=-45dB,areverse,silenceremove=start_periods=1:start_threshold=-45dB,areverse",
            "-ar", str(SAMPLE_RATE), "-ac", "1", "-c:a", "pcm_s16le", str(raw_wav),
        ],
        check=True,
    )
    dur_ms = wav_duration_ms(raw_wav)
    if dur_ms <= 20:
        subprocess.run(
            [ff, "-y", "-loglevel", "error", "-i", str(mp3_path), "-ar", str(SAMPLE_RATE), "-ac", "1", "-c:a", "pcm_s16le", str(raw_wav)],
            check=True,
        )
        dur_ms = wav_duration_ms(raw_wav)
    if slot_ms > 150 and dur_ms > slot_ms:
        speed = min(max_speed, dur_ms / slot_ms)
        subprocess.run(
            [ff, "-y", "-loglevel", "error", "-i", str(raw_wav), "-filter:a", atempo_chain(speed), "-ar", str(SAMPLE_RATE), "-ac", "1", "-c:a", "pcm_s16le", str(wav_out)],
            check=True,
        )
    else:
        shutil.move(str(raw_wav), str(wav_out))


def build_dub_track(entries: list[SrtEntry], mp3_paths: list[Path], total_dur_s: float, tmp_dir: Path, max_speed: float) -> Path:
    """Assemble all fitted Vietnamese voice clips onto one timeline WAV."""
    total_samples = max(int(math.ceil(total_dur_s * SAMPLE_RATE)), 1)
    buf = array.array("h", [0]) * total_samples

    for i, (e, mp3) in enumerate(zip(entries, mp3_paths)):
        next_start = entries[i + 1].start_ms if i + 1 < len(entries) else int(total_dur_s * 1000)
        orig_dur = max(200, e.end_ms - e.start_ms)
        gap_limit = next_start - e.start_ms - 30
        slot_ms = min(orig_dur + 250, gap_limit) if gap_limit > 250 else orig_dur
        wav_path = tmp_dir / f"fit_{i:04d}.wav"
        decode_and_fit(mp3, wav_path, slot_ms, max_speed)

        with wave.open(str(wav_path), "rb") as wf:
            frames = array.array("h")
            frames.frombytes(wf.readframes(wf.getnframes()))

        start_idx = int((e.start_ms / 1000.0) * SAMPLE_RATE)
        limit_idx = int((next_start / 1000.0) * SAMPLE_RATE) if i + 1 < len(entries) else total_samples
        avail = max(0, limit_idx - start_idx)
        max_len = min(len(frames), avail)
        fade_len = min(int(0.01 * SAMPLE_RATE), max_len) if len(frames) > avail else 0
        for j in range(max_len):
            pos = start_idx + j
            if pos >= len(buf):
                break
            sample = frames[j]
            if fade_len and j >= max_len - fade_len:
                sample = int(sample * ((max_len - j) / fade_len))
            val = buf[pos] + sample
            buf[pos] = max(-32768, min(32767, val))

    dub_wav = tmp_dir / "dub_track.wav"
    with wave.open(str(dub_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(buf.tobytes())
    return dub_wav


def separate_bgm(video: Path, tmp_dir: Path) -> Path:
    """Use demucs (two-stems=vocals) to extract clean background music + SFX."""
    orig_wav = tmp_dir / "orig.wav"
    subprocess.run(
        [ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(video), "-vn", "-ar", str(SAMPLE_RATE), "-ac", "2", str(orig_wav)],
        check=True,
    )
    demucs_out = tmp_dir / "demucs"
    subprocess.run(
        [sys.executable, "-m", "demucs", "--two-stems=vocals", "-o", str(demucs_out), str(orig_wav)],
        check=True,
    )
    candidates = list(demucs_out.rglob("no_vocals.wav"))
    if not candidates:
        raise RuntimeError("demucs did not produce no_vocals.wav")
    return candidates[0]


def main() -> None:
    ap = argparse.ArgumentParser(description="Create Vietnamese dubbed MP4 or audio-only track from SRT")
    ap.add_argument("video", help="Input video file (or '-' when --audio-only is used without a video)")
    ap.add_argument("srt", help="Translated Vietnamese SRT file")
    ap.add_argument("--output", default="output/dubbed.mp4", help="Output MP4 (or MP3/WAV with --audio-only)")
    ap.add_argument("--audio-only", action="store_true", help="Export only the synced Vietnamese voiceover audio file (skip video render)")
    ap.add_argument("--voice", default="vi-VN-NamMinhNeural", help="edge-tts voice (vi-VN-NamMinhNeural / vi-VN-HoaiMyNeural)")
    ap.add_argument("--rate", default="+5%", help="edge-tts base speaking rate, e.g. +0%%, +10%%")
    ap.add_argument("--max-speed", type=float, default=1.6, help="Max auto-fit speedup per cue")
    ap.add_argument("--separate-vocals", action="store_true", help="Strip original speech with demucs, preserving BGM/SFX")
    ap.add_argument("--bgm-volume", type=float, default=0.35, help="Background volume when --separate-vocals is used")
    ap.add_argument("--with-sub", action="store_true", help="Also burn Vietnamese ASS subtitles")
    ap.add_argument("--mask-mode", default="none", choices=["none", "blur", "box", "blur_always", "box_always"])
    ap.add_argument("--mask-box", default=None, help="Normalized x,y,w,h to mask source hardsubs")
    ap.add_argument("--mask-always", action="store_true", help="Apply mask across the entire video instead of only during SRT cues")
    ap.add_argument("--crf", type=int, default=20)
    args = ap.parse_args()

    try:
        import edge_tts  # noqa: F401
    except ImportError:
        sys.exit("edge-tts not installed. Run scripts/doctor.py first.")

    srt_path = Path(args.srt).resolve()
    out = Path(args.output).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    entries = parse_srt(srt_path.read_text(encoding="utf-8"))
    if not entries:
        sys.exit(f"No subtitle entries in {srt_path}")

    has_video = args.video not in ("-", "none", "NONE", "") and Path(args.video).exists()
    if not has_video and not args.audio_only:
        sys.exit(f"Video file not found: {args.video}")

    if has_video:
        video = Path(args.video).resolve()
        width, height, dur_s, has_audio = probe_video(video)
    else:
        video = None
        width, height, dur_s, has_audio = 0, 0, 0.0, False

    if dur_s <= 0:
        dur_s = (entries[-1].end_ms / 1000.0) + 0.5

    tmp_out = out.with_name(f".{out.stem}.tmp{out.suffix or '.mp4'}")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            emit_progress(4, f"Đang tạo giọng đọc {len(entries)} câu...")
            print(f"Synthesizing {len(entries)} cues with {args.voice}...", flush=True)
            mp3s = asyncio.run(synth_cues(entries, tmp_dir, args.voice, args.rate))
            emit_progress(55 if args.audio_only else 45, "Đang ghép timeline giọng nói...")
            dub_wav = build_dub_track(entries, mp3s, dur_s, tmp_dir, args.max_speed)

            ff = ffmpeg_exe()
            if args.audio_only:
                emit_progress(78, f"Đang xuất file audio ({out.suffix.lower() or '.mp3'})...")
                ext = out.suffix.lower()
                if ext == ".wav":
                    shutil.copy2(str(dub_wav), str(tmp_out))
                elif ext == ".m4a":
                    subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(dub_wav), "-ac", "2", "-c:a", "aac", "-b:a", "192k", str(tmp_out)], check=True)
                else:
                    subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(dub_wav), "-ac", "2", "-c:a", "libmp3lame", "-b:a", "192k", str(tmp_out)], check=True)
                os.replace(str(tmp_out), str(out))
                emit_progress(100, "Xuất Audio Lồng Tiếng hoàn tất")
                print("Rendered dubbed audio:", out, flush=True)
                return

            assert video is not None
            cmd = [ff, "-y", "-loglevel", "error", "-i", str(video), "-i", str(dub_wav)]
            if not has_audio:
                af = "[1:a]pan=stereo|c0=c0|c1=c0[aout]"
            elif args.separate_vocals:
                emit_progress(50, "Đang tách nhạc nền bằng demucs...")
                bgm = separate_bgm(video, tmp_dir)
                cmd += ["-i", str(bgm)]
                af = f"[2:a]volume={args.bgm_volume}[bgm];[1:a]pan=stereo|c0=c0|c1=c0[vox];[bgm][vox]amix=inputs=2:duration=first:normalize=0[aout]"
            else:
                af = (
                    "[1:a]pan=stereo|c0=c0|c1=c0,asplit=2[sc][vox];"
                    "[0:a][sc]sidechaincompress=threshold=0.02:ratio=6:attack=20:release=250[ducked];"
                    "[ducked][vox]amix=inputs=2:duration=first:normalize=0[aout]"
                )

            if args.with_sub:
                (tmp_dir / "sub.ass").write_text(build_ass(entries, width, height), encoding="utf-8")
                vf = build_video_filter(args.mask_mode, args.mask_box, width, height, "sub.ass", entries=entries, mask_always=args.mask_always)
                if "[v]" not in vf:
                    vf = f"[0:v]{vf}[v]"
                fc = f"{vf};{af}"
                cmd += ["-filter_complex", fc, "-map", "[v]", "-map", "[aout]", "-c:v", "libx264", "-preset", "medium", "-crf", str(args.crf), "-pix_fmt", "yuv420p"]
            else:
                cmd += ["-filter_complex", af, "-map", "0:v", "-map", "[aout]", "-c:v", "copy"]

            cmd += ["-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(tmp_out)]
            emit_progress(52, "Đang render video & trộn âm thanh...")
            run_ffmpeg_with_progress(cmd, dur_s, cwd=tmp_dir, pct_start=52, pct_end=99, label="Render Lồng Tiếng")
            os.replace(str(tmp_out), str(out))
    finally:
        if tmp_out.exists():
            tmp_out.unlink(missing_ok=True)

    emit_progress(100, "Xuất Lồng Tiếng MP4 hoàn tất")
    print("Rendered dubbed video:", out, flush=True)


if __name__ == "__main__":
    main()
