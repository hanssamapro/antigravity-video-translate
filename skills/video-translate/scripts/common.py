"""Shared utilities for video-translate scripts (FFmpeg, SRT/ASS parsing, masking)."""
from __future__ import annotations

import functools
import json
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path


def ensure_utf8_stdio() -> None:
    """Force UTF-8 stdout/stderr on Windows piped subprocesses to avoid cp1252 crashes."""
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


ensure_utf8_stdio()


@dataclass
class SrtEntry:
    index: int
    start_ms: int
    end_ms: int
    text: str


def ffmpeg_exe() -> str:
    """Return system ffmpeg path or bundled imageio-ffmpeg binary."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        sys.exit("ffmpeg not found. Run scripts/doctor.py first.")


def probe_video(path: Path) -> tuple[int, int, float, bool]:
    """Return (width, height, duration_seconds, has_audio) by parsing `ffmpeg -i` output."""
    proc = subprocess.run(
        [ffmpeg_exe(), "-hide_banner", "-i", str(path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    info = proc.stderr or ""
    dur_m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", info)
    dur = 0.0
    if dur_m:
        h, m, s = int(dur_m.group(1)), int(dur_m.group(2)), float(dur_m.group(3))
        dur = h * 3600 + m * 60 + s

    # Match video stream dimensions like ", 1080x1920"
    res_m = re.search(r"Video:.*?,\s*(\d{2,5})x(\d{2,5})(?:\s|,|\[)", info)
    if not res_m:
        raise RuntimeError(f"Could not detect video resolution for {path}")
    has_audio = bool(re.search(r"Stream\s+#\d+:\d+.*?Audio:", info))
    return int(res_m.group(1)), int(res_m.group(2)), dur, has_audio


def ts_to_ms(ts: str) -> int:
    """Parse SRT timestamp `HH:MM:SS,mmm` (or `.mmm`) to milliseconds."""
    m = re.match(r"^\s*(\d+):(\d{2}):(\d{2})[,.](\d{1,3})\s*$", ts)
    if not m:
        raise ValueError(f"Invalid SRT timestamp: {ts!r}")
    h, mn, s, ms = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4).ljust(3, "0"))
    return ((h * 3600) + (mn * 60) + s) * 1000 + ms


def ms_to_srt(ms: int) -> str:
    ms = max(0, int(round(ms)))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, milli = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{milli:03d}"


def ms_to_ass(ms: int) -> str:
    ms = max(0, int(round(ms)))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, milli = divmod(rem, 1000)
    cs = milli // 10
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def parse_srt(content: str) -> list[SrtEntry]:
    """Parse SRT file text into SrtEntry objects."""
    blocks = re.split(r"\r?\n\s*\r?\n", content.strip().lstrip("\ufeff"))
    entries: list[SrtEntry] = []
    for block in blocks:
        lines = [ln.rstrip() for ln in block.splitlines() if ln.strip() != ""]
        if len(lines) < 2:
            continue
        # Handle optional missing index line gracefully
        if "-->" in lines[0]:
            idx = len(entries) + 1
            time_line = lines[0]
            text_lines = lines[1:]
        else:
            try:
                idx = int(lines[0].strip())
            except ValueError:
                idx = len(entries) + 1
            time_line = lines[1]
            text_lines = lines[2:]
        if "-->" not in time_line:
            continue
        start_s, end_s = time_line.split("-->", 1)
        entries.append(
            SrtEntry(
                index=idx,
                start_ms=ts_to_ms(start_s),
                end_ms=ts_to_ms(end_s),
                text="\n".join(text_lines).strip(),
            )
        )
    return entries


def format_srt(entries: list[SrtEntry]) -> str:
    out = []
    for i, e in enumerate(entries, start=1):
        out.append(f"{i}\n{ms_to_srt(e.start_ms)} --> {ms_to_srt(e.end_ms)}\n{e.text.strip()}\n")
    return "\n".join(out)


def build_ass(
    entries: list[SrtEntry],
    width: int,
    height: int,
    font_name: str = "Arial",
    font_size: int | None = None,
    margin_v: int | None = None,
) -> str:
    """Build a crisp ASS subtitle file scaled to the target video dimensions."""
    is_vertical = height > width
    fs = font_size or (max(36, int(height * 0.028)) if is_vertical else max(30, int(height * 0.044)))
    mv = margin_v if margin_v is not None else (int(height * 0.14) if is_vertical else int(height * 0.06))
    outline = max(2, round(fs / 14))

    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {width}\n"
        f"PlayResY: {height}\n"
        "WrapStyle: 0\n"
        "ScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
        "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
        "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,{font_name},{fs},&H00FFFFFF,&H000000FF,&H00141414,&H96000000,"
        f"-1,0,0,0,100,100,0,0,1,{outline},1,2,40,40,{mv},1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

    events = []
    for e in entries:
        clean = e.text.replace("\r\n", "\n").replace("\n", r"\N")
        events.append(f"Dialogue: 0,{ms_to_ass(e.start_ms)},{ms_to_ass(e.end_ms)},Default,,0,0,0,,{clean}")
    return header + "\n".join(events) + "\n"


def parse_mask_box(box_str: str, width: int, height: int) -> tuple[int, int, int, int]:
    """Convert normalized `x,y,w,h` (0..1) into clamped pixel coordinates."""
    parts = [float(p.strip()) for p in box_str.split(",")]
    if len(parts) != 4:
        raise ValueError("mask-box must have 4 comma-separated floats: x,y,w,h")
    nx, ny, nw, nh = parts
    x = max(0, min(width - 2, int(round(nx * width))))
    y = max(0, min(height - 2, int(round(ny * height))))
    w = max(2, min(width - x, int(round(nw * width))))
    h = max(2, min(height - y, int(round(nh * height))))
    # Make even dimensions for yuv420p compatibility
    w -= w % 2
    h -= h % 2
    return x, y, max(2, w), max(2, h)


def emit_progress(pct: int, msg: str) -> None:
    """Emit standardized progress line parsed by Web UI."""
    clamped = max(0, min(100, int(pct)))
    print(f"[PROGRESS {clamped}%] {msg}", flush=True)


def run_ffmpeg_with_progress(
    cmd: list[str],
    total_dur_s: float,
    cwd: Path | None = None,
    pct_start: int = 0,
    pct_end: int = 99,
    label: str = "Đang render FFmpeg",
) -> None:
    """Execute FFmpeg and emit real-time [PROGRESS N%] updates using -progress pipe:1."""
    full_cmd = list(cmd)
    if "-progress" not in full_cmd:
        insert_idx = 2 if len(full_cmd) > 2 and full_cmd[1] == "-y" else 1
        full_cmd[insert_idx:insert_idx] = ["-progress", "pipe:1", "-nostats"]

    proc = subprocess.Popen(
        full_cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.stdout is not None
    last_pct = -1
    err_lines: list[str] = []
    dur = max(0.5, float(total_dur_s or 0.0))

    for raw in proc.stdout:
        line = raw.strip()
        if not line:
            continue
        if line.startswith("out_time_us="):
            try:
                us = int(line.split("=", 1)[1])
                cur_s = max(0.0, us / 1_000_000.0)
                frac = min(1.0, cur_s / dur)
                pct = int(pct_start + frac * (pct_end - pct_start))
                pct = max(pct_start, min(pct_end, pct))
                if pct != last_pct:
                    last_pct = pct
                    emit_progress(pct, f"{label} ({cur_s:.1f}s / {dur:.1f}s)")
            except ValueError:
                pass
        elif "=" not in line or line.startswith("progress="):
            if not line.startswith("progress="):
                err_lines.append(line)
                if len(err_lines) > 30:
                    err_lines.pop(0)

    rc = proc.wait()
    if rc != 0:
        if err_lines:
            print("\n".join(err_lines), file=sys.stderr, flush=True)
        raise subprocess.CalledProcessError(rc, full_cmd)


def compute_cue_slot_ms(entries: list[SrtEntry], idx: int, total_dur_ms: int | None = None) -> float:
    """Compute available time slot (ms) for cue `idx` matching dub timeline placement."""
    e = entries[idx]
    if idx + 1 < len(entries):
        next_start = entries[idx + 1].start_ms
    elif total_dur_ms is not None and total_dur_ms > e.end_ms:
        next_start = total_dur_ms
    else:
        next_start = e.end_ms + 300
    orig_dur = max(200, e.end_ms - e.start_ms)
    gap_limit = next_start - e.start_ms - 30
    return float(min(orig_dur + 250, gap_limit) if gap_limit > 250 else orig_dur)


@functools.lru_cache(maxsize=1)
def nvenc_available() -> bool:
    """Verify whether FFmpeg `h264_nvenc` is both compiled and supported by the local GPU driver."""
    ff = ffmpeg_exe()
    try:
        enc_proc = subprocess.run(
            [ff, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=8,
        )
        if "h264_nvenc" not in (enc_proc.stdout or ""):
            return False
        probe_proc = subprocess.run(
            [
                ff, "-y", "-loglevel", "error",
                "-f", "lavfi", "-i", "color=c=black:s=128x128:d=0.04",
                "-frames:v", "1", "-c:v", "h264_nvenc", "-f", "null", "-",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
        return probe_proc.returncode == 0
    except Exception:
        return False


def video_encode_args(crf: int = 20, encoder: str = "auto") -> tuple[str, list[str]]:
    """Return `(encoder_name, ffmpeg_args)` for `h264_nvenc` or `libx264`."""
    choice = (encoder or "auto").strip().lower()
    use_nvenc = choice == "nvenc" or (choice == "auto" and nvenc_available())
    if use_nvenc:
        return "h264_nvenc", [
            "-c:v", "h264_nvenc",
            "-preset", "p4",
            "-rc", "vbr",
            "-cq", str(crf),
            "-b:v", "0",
            "-pix_fmt", "yuv420p",
        ]
    return "libx264", [
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", str(crf),
        "-pix_fmt", "yuv420p",
    ]


def run_video_render_with_fallback(
    cmd_prefix: list[str],
    out_tmp: Path,
    total_dur_s: float,
    cwd: Path,
    pct_start: int,
    pct_end: int,
    label: str,
    crf: int = 20,
    encoder: str = "auto",
    tail_args: list[str] | None = None,
) -> str:
    """Run video render using NVENC when available, automatically falling back to libx264 on failure."""
    enc_name, enc_args = video_encode_args(crf=crf, encoder=encoder)
    tail = list(tail_args or [])
    print(f"Video encoder selected: {enc_name}", flush=True)
    cmd = [*cmd_prefix, *enc_args, *tail, str(out_tmp)]
    try:
        run_ffmpeg_with_progress(cmd, total_dur_s, cwd=cwd, pct_start=pct_start, pct_end=pct_end, label=label)
        return enc_name
    except subprocess.CalledProcessError:
        if enc_name != "h264_nvenc" or (encoder or "auto").strip().lower() == "nvenc":
            raise
        if out_tmp.exists():
            out_tmp.unlink(missing_ok=True)
        print("h264_nvenc failed at runtime, falling back to libx264...", flush=True)
        emit_progress(pct_start, "NVENC không khả dụng, chuyển sang libx264...")
        fb_name, fb_args = video_encode_args(crf=crf, encoder="libx264")
        fb_cmd = [*cmd_prefix, *fb_args, *tail, str(out_tmp)]
        run_ffmpeg_with_progress(fb_cmd, total_dur_s, cwd=cwd, pct_start=pct_start, pct_end=pct_end, label=label)
        return fb_name


def ensure_demucs_stems(
    video: Path,
    cache_dir: Path | None = None,
    sample_rate: int = 44100,
    progress_cb=None,
) -> tuple[Path, Path]:
    """Run Demucs two-stems separation once per source video and cache vocals.wav + no_vocals.wav."""
    video = Path(video).resolve()
    stems_dir = Path(cache_dir).resolve() if cache_dir else (video.parent / "stems")
    stems_dir.mkdir(parents=True, exist_ok=True)

    vocals_dst = stems_dir / "vocals.wav"
    bgm_dst = stems_dir / "no_vocals.wav"
    meta_path = stems_dir / "meta.json"

    st = video.stat()
    expected_meta = {
        "source_name": video.name,
        "source_size": st.st_size,
        "source_mtime_ns": st.st_mtime_ns,
        "sample_rate": sample_rate,
    }

    if vocals_dst.is_file() and vocals_dst.stat().st_size > 0 and bgm_dst.is_file() and bgm_dst.stat().st_size > 0 and meta_path.is_file():
        try:
            cur_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if all(cur_meta.get(k) == v for k, v in expected_meta.items()):
                print(f"Reusing cached Demucs stems from {stems_dir}", flush=True)
                if progress_cb:
                    progress_cb("Tái sử dụng vocal/BGM đã tách từ cache")
                return vocals_dst, bgm_dst
        except Exception:
            pass

    if progress_cb:
        progress_cb("Đang tách vocal & nhạc nền bằng Demucs (chạy 1 lần, lưu cache)...")
    print(f"Separating vocals/BGM with Demucs -> {stems_dir}...", flush=True)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        orig_wav = tmp_dir / "orig.wav"
        subprocess.run(
            [ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(video), "-vn", "-ar", str(sample_rate), "-ac", "2", str(orig_wav)],
            check=True,
        )
        demucs_out = tmp_dir / "demucs"
        subprocess.run(
            [sys.executable, "-m", "demucs", "--two-stems=vocals", "-o", str(demucs_out), str(orig_wav)],
            check=True,
        )
        vocals_src = next(demucs_out.rglob("vocals.wav"), None)
        bgm_src = next(demucs_out.rglob("no_vocals.wav"), None)
        if not vocals_src or not bgm_src:
            raise RuntimeError("demucs did not produce vocals.wav and no_vocals.wav")

        v_tmp = stems_dir / ".vocals.tmp.wav"
        b_tmp = stems_dir / ".no_vocals.tmp.wav"
        shutil.copy2(str(vocals_src), str(v_tmp))
        shutil.copy2(str(bgm_src), str(b_tmp))
        v_tmp.replace(vocals_dst)
        b_tmp.replace(bgm_dst)
        meta_path.write_text(json.dumps(expected_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    return vocals_dst, bgm_dst


def cleanup_project_temp(
    pdir: Path,
    ui_temp_dir: Path | None = None,
    dry_run: bool = False,
    protected_paths: list[Path] | None = None,
) -> dict[str, int | float]:
    """Remove intermediate caches/temp files in a project dir while preserving SRTs, source video, and final outputs."""
    pdir = Path(pdir)
    if not pdir.is_dir():
        return {"removed_files": 0, "freed_bytes": 0, "freed_mb": 0.0}

    protected_resolved = {Path(p).resolve() for p in (protected_paths or []) if p}
    protected_names = {
        "source.srt",
        "vi.srt",
        ".srt_meta.json",
        ".project.json",
        "vietsub.mp4",
        "dubbed.mp4",
        "dubbed_voice.mp3",
    }
    temp_dirs = {"stems", "demucs", "__pycache__"}
    temp_globs = (
        "_ui_frame.jpg",
        "mask_preview*.jpg",
        ".*.tmp*",
        "*.raw.wav",
        "orig.wav",
        "dub_track.wav",
        "fit_*.wav",
        "cue_*.mp3",
        "*.bak",
        "*.old.*",
    )

    removed_files = 0
    freed_bytes = 0
    targets_files: list[Path] = []
    targets_dirs: list[Path] = []

    for dname in temp_dirs:
        sub = pdir / dname
        if sub.is_dir():
            targets_dirs.append(sub)
            for f in sub.rglob("*"):
                if f.is_file():
                    removed_files += 1
                    freed_bytes += f.stat().st_size

    seen_files: set[Path] = set()
    for pat in temp_globs:
        for f in pdir.glob(pat):
            if (
                f.is_file()
                and f.name not in protected_names
                and f.resolve() not in protected_resolved
                and f not in seen_files
            ):
                seen_files.add(f)
                targets_files.append(f)
                removed_files += 1
                freed_bytes += f.stat().st_size

    if ui_temp_dir and Path(ui_temp_dir).is_dir():
        frame_tmp = Path(ui_temp_dir) / f"{pdir.name}_frame.jpg"
        if frame_tmp.is_file() and frame_tmp not in seen_files:
            seen_files.add(frame_tmp)
            targets_files.append(frame_tmp)
            removed_files += 1
            freed_bytes += frame_tmp.stat().st_size

    if not dry_run:
        for f in targets_files:
            f.unlink(missing_ok=True)
        for d in targets_dirs:
            shutil.rmtree(d, ignore_errors=True)

    return {
        "removed_files": removed_files,
        "freed_bytes": freed_bytes,
        "freed_mb": round(freed_bytes / (1024 * 1024), 2),
    }
