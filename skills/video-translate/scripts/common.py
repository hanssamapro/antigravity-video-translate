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


def video_encode_args(
    crf: int = 20,
    encoder: str = "auto",
    keyframe_sec: float = 0.0,
    fps: float = 30.0,
) -> tuple[str, list[str]]:
    """Return `(encoder_name, ffmpeg_args)` for `h264_nvenc` or `libx264`."""
    choice = (encoder or "auto").strip().lower()
    use_nvenc = choice == "nvenc" or (choice == "auto" and nvenc_available())
    gop_args: list[str] = []
    if keyframe_sec and float(keyframe_sec) > 0:
        gop = max(2, int(round(max(15.0, min(60.0, float(fps))) * float(keyframe_sec))))
        gop_args = ["-g", str(gop), "-keyint_min", str(gop)]

    if use_nvenc:
        return "h264_nvenc", [
            "-c:v", "h264_nvenc",
            "-preset", "p4",
            "-rc", "vbr",
            "-cq", str(crf),
            "-b:v", "0",
            *gop_args,
            "-pix_fmt", "yuv420p",
        ]
    return "libx264", [
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", str(crf),
        *gop_args,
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
    keyframe_sec: float = 0.0,
    fps: float = 30.0,
) -> str:
    """Run video render using NVENC when available, automatically falling back to libx264 on failure."""
    enc_name, enc_args = video_encode_args(crf=crf, encoder=encoder, keyframe_sec=keyframe_sec, fps=fps)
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
        fb_name, fb_args = video_encode_args(crf=crf, encoder="libx264", keyframe_sec=keyframe_sec, fps=fps)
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


ASSETS_DIR = Path(__file__).resolve().parents[3] / "assets"


def probe_fps(path: Path) -> float:
    """Detect approximate video frame rate (clamped 15..60 fps, fallback 30)."""
    proc = subprocess.run(
        [ffmpeg_exe(), "-hide_banner", "-i", str(path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    info = proc.stderr or ""
    m = re.search(r"Video:.*?,\s*(\d+(?:\.\d+)?)\s*(?:fps|tbr)", info)
    if m:
        try:
            fps = float(m.group(1))
            if 10.0 <= fps <= 120.0:
                return min(60.0, max(15.0, fps))
        except ValueError:
            pass
    return 30.0


def metadata_ffmpeg_args(
    clean_metadata: bool = False,
    title: str = "",
    author: str = "",
) -> list[str]:
    """Build FFmpeg flags for stripping source metadata and writing clean studio tags."""
    args: list[str] = []
    if clean_metadata:
        args.extend(["-map_metadata", "-1", "-map_chapters", "-1"])
    if (title or "").strip():
        args.extend(["-metadata", f"title={title.strip()}"])
    if (author or "").strip():
        args.extend(["-metadata", f"artist={author.strip()}"])
    return args


def build_custom_bgm_filter(
    bgm_input_idx: int,
    total_dur_s: float,
    bgm_volume: float = 0.30,
    voice_pad: str | None = None,
    duck: bool = True,
    out_pad: str = "[aout]",
) -> str:
    """Build FFmpeg audio filter graph to loop/trim custom BGM and optionally duck under speech."""
    vol = max(0.0, min(3.0, float(bgm_volume)))
    dur = max(0.2, float(total_dur_s))
    bgm_norm = (
        f"[{bgm_input_idx}:a]atrim=0:{dur:.3f},asetpts=PTS-STARTPTS,"
        f"aresample=44100:async=1:first_pts=0,aformat=sample_fmts=fltp:channel_layouts=stereo,"
        f"volume={vol:.3f}[bgm_raw]"
    )
    if not voice_pad:
        return bgm_norm.replace("[bgm_raw]", out_pad)
    if duck:
        return (
            f"{bgm_norm};"
            f"{voice_pad}aresample=44100:async=1:first_pts=0,aformat=sample_fmts=fltp:channel_layouts=stereo,asplit=2[sc_bgm][v_bgm_mix];"
            f"[bgm_raw][sc_bgm]sidechaincompress=threshold=0.025:ratio=4:attack=25:release=300[bgm_duck];"
            f"[bgm_duck][v_bgm_mix]amix=inputs=2:duration=first:normalize=0{out_pad}"
        )
    return (
        f"{bgm_norm};"
        f"{voice_pad}aresample=44100:async=1:first_pts=0,aformat=sample_fmts=fltp:channel_layouts=stereo[v_bgm_mix];"
        f"[bgm_raw][v_bgm_mix]amix=inputs=2:duration=first:normalize=0{out_pad}"
    )


def append_intro_outro_filter(
    main_v_pad: str,
    main_a_pad: str | None,
    main_w: int,
    main_h: int,
    main_fps: float,
    main_dur: float,
    intro_path: Path | None,
    outro_path: Path | None,
    next_input_idx: int,
) -> tuple[list[str], str, str, str, float]:
    """Concatenate optional intro/outro around processed main A/V pads inside one filter_complex."""
    fps_s = f"{round(max(15.0, min(60.0, main_fps)), 3):g}"
    extra_inputs: list[str] = []
    parts: list[str] = []
    concat_inputs: list[str] = []
    total_dur = max(0.1, float(main_dur))
    cur_idx = next_input_idx

    def add_bumper(path: Path, tag: str) -> None:
        nonlocal cur_idx, total_dur
        _, _, b_dur, b_has_a = probe_video(path)
        b_dur = max(0.2, float(b_dur or 2.0))
        extra_inputs.extend(["-i", str(path)])
        parts.append(
            f"[{cur_idx}:v]scale={main_w}:{main_h}:force_original_aspect_ratio=decrease,"
            f"pad={main_w}:{main_h}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1,"
            f"fps={fps_s},format=yuv420p,setpts=PTS-STARTPTS[v_{tag}]"
        )
        if b_has_a:
            parts.append(
                f"[{cur_idx}:a]aresample=44100:async=1:first_pts=0,"
                f"aformat=sample_fmts=fltp:channel_layouts=stereo,asetpts=PTS-STARTPTS[a_{tag}]"
            )
        else:
            parts.append(f"anullsrc=channel_layout=stereo:sample_rate=44100:d={b_dur:.3f}[a_{tag}]")
        concat_inputs.append(f"[v_{tag}][a_{tag}]")
        total_dur += b_dur
        cur_idx += 1

    if intro_path and intro_path.is_file():
        add_bumper(intro_path, "intro")

    parts.append(f"{main_v_pad}setsar=1,fps={fps_s},format=yuv420p,setpts=PTS-STARTPTS[v_mid]")
    if main_a_pad:
        parts.append(
            f"{main_a_pad}aresample=44100:async=1:first_pts=0,"
            f"aformat=sample_fmts=fltp:channel_layouts=stereo,asetpts=PTS-STARTPTS[a_mid]"
        )
    else:
        parts.append(f"anullsrc=channel_layout=stereo:sample_rate=44100:d={max(0.2, main_dur):.3f}[a_mid]")
    concat_inputs.append("[v_mid][a_mid]")

    if outro_path and outro_path.is_file():
        add_bumper(outro_path, "outro")

    seg_count = len(concat_inputs)
    parts.append("".join(concat_inputs) + f"concat=n={seg_count}:v=1:a=1[vfinal][afinal]")
    return extra_inputs, ";".join(parts), "[vfinal]", "[afinal]", total_dur


def _load_studio_font(size: int, bold: bool = True):
    from PIL import ImageFont

    candidates = (
        [
            r"C:\Windows\Fonts\segoeuib.ttf",
            r"C:\Windows\Fonts\arialbd.ttf",
            r"C:\Windows\Fonts\tahomabd.ttf",
        ]
        if bold
        else [
            r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\arial.ttf",
            r"C:\Windows\Fonts\tahoma.ttf",
        ]
    )
    for fp in candidates:
        if Path(fp).is_file():
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    return ImageFont.load_default()


def ensure_demo_bumper(kind: str, out_path: Path | None = None, force: bool = False) -> Path:
    """Generate a clean 2.2s studio demo intro or outro MP4 (1280x720, 30fps, stereo chime)."""
    import array
    import math
    import wave
    from PIL import Image, ImageDraw

    if kind not in ("intro", "outro"):
        raise ValueError(f"Unsupported demo bumper kind: {kind}")

    target = Path(out_path) if out_path else (ASSETS_DIR / f"{kind}_demo.mp4")
    if not force and target.is_file() and target.stat().st_size > 8192:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)

    w, h = 1280, 720
    dur_s = 2.2
    img = Image.new("RGB", (w, h), (11, 17, 32))
    draw = ImageDraw.Draw(img)

    # Subtle dark-navy vignette gradient + cyan accent frame
    for y in range(h):
        t = y / max(1, h - 1)
        r = int(10 + 9 * (1 - abs(t - 0.5) * 2))
        g = int(16 + 15 * (1 - abs(t - 0.5) * 2))
        b = int(32 + 24 * (1 - abs(t - 0.5) * 2))
        draw.line([(0, y), (w, y)], fill=(r, g, b))

    draw.rounded_rectangle([80, 64, w - 80, h - 64], radius=28, outline=(34, 211, 238), width=3)
    draw.rounded_rectangle([94, 78, w - 94, h - 78], radius=22, outline=(30, 58, 95), width=1)

    font_tag = _load_studio_font(24, bold=True)
    font_main = _load_studio_font(62 if kind == "intro" else 56, bold=True)
    font_sub = _load_studio_font(28, bold=False)

    tag_text = "PRESENTS" if kind == "intro" else "END OF EPISODE"
    main_text = "VIDEO TRANSLATE STUDIO" if kind == "intro" else "CẢM ƠN ĐÃ XEM VIDEO"
    sub_text = "Phụ đề Việt ngữ · Lồng tiếng AI" if kind == "intro" else "Đăng ký kênh & bật thông báo để xem tập tiếp theo"

    def draw_centered(text: str, cy: int, font, fill) -> None:
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        draw.text(((w - tw) / 2, cy - th / 2), text, font=font, fill=fill)

    draw_centered(tag_text, 235, font_tag, (34, 211, 238))
    draw_centered(main_text, 330, font_main, (241, 245, 249))
    draw.rounded_rectangle([w // 2 - 140, 396, w // 2 + 140, 402], radius=3, fill=(34, 211, 238))
    draw_centered(sub_text, 455, font_sub, (148, 163, 184))

    # Synthesize gentle ambient studio chime (rising fifth for intro, resolving fourth for outro)
    sr = 44100
    n_samples = int(sr * dur_s)
    freqs = (261.63, 392.00, 523.25) if kind == "intro" else (392.00, 329.63, 261.63)
    pcm = array.array("h", [0]) * (n_samples * 2)
    for i in range(n_samples):
        t = i / sr
        env_in = min(1.0, t / 0.18)
        env_out = min(1.0, max(0.0, (dur_s - t) / 0.65))
        env = env_in * env_out
        sig = (
            0.42 * math.sin(2.0 * math.pi * freqs[0] * t)
            + 0.30 * math.sin(2.0 * math.pi * freqs[1] * max(0.0, t - 0.12)) * (1.0 if t >= 0.12 else 0.0)
            + 0.22 * math.sin(2.0 * math.pi * freqs[2] * max(0.0, t - 0.28)) * (1.0 if t >= 0.28 else 0.0)
        )
        val = max(-32767, min(32767, int(sig * env * 5200)))
        pcm[i * 2] = val
        pcm[i * 2 + 1] = val

    tmp_out = target.with_name(f".{target.stem}.tmp.mp4")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            png_p = td / "slate.png"
            wav_p = td / "chime.wav"
            img.save(png_p)
            with wave.open(str(wav_p), "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(pcm.tobytes())
            subprocess.run(
                [
                    ffmpeg_exe(), "-y", "-loglevel", "error",
                    "-loop", "1", "-t", f"{dur_s:.2f}", "-i", str(png_p),
                    "-i", str(wav_p),
                    "-vf", f"fade=t=in:st=0:d=0.45,fade=t=out:st={dur_s - 0.45:.2f}:d=0.45,fps=30,format=yuv420p",
                    "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart",
                    str(tmp_out),
                ],
                check=True,
            )
            tmp_out.replace(target)
    finally:
        if tmp_out.exists():
            tmp_out.unlink(missing_ok=True)
    return target


def resolve_bumper_path(spec: str | None, kind: str) -> Path | None:
    """Resolve 'demo' or a custom bumper file path to an existing video Path."""
    val = (spec or "").strip()
    if not val or val.lower() in ("none", "off", "0"):
        return None
    if val.lower() == "demo":
        return ensure_demo_bumper(kind)
    p = Path(val).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Không tìm thấy file {kind}: {val}")
    return p


COLOR_PRESETS: dict[str, tuple[float, float, float, float]] = {
    "none": (0.0, 1.0, 1.0, 0.0),
    "vivid": (0.03, 1.08, 1.15, 0.40),
    "cinema": (-0.02, 1.12, 0.94, 0.30),
    "crisp": (0.02, 1.05, 1.06, 0.65),
    "warm": (0.02, 1.06, 1.10, 0.25),
}

LAYOUT_DIMS: dict[str, tuple[int, int]] = {
    "16x9": (1920, 1080),
    "16:9": (1920, 1080),
    "landscape": (1920, 1080),
    "9x16": (1080, 1920),
    "9:16": (1080, 1920),
    "vertical": (1080, 1920),
    "1x1": (1080, 1080),
    "1:1": (1080, 1080),
    "square": (1080, 1080),
}


def resolve_color_settings(
    preset: str = "none",
    brightness: float | None = None,
    contrast: float | None = None,
    saturation: float | None = None,
    sharpness: float | None = None,
) -> tuple[float, float, float, float]:
    """Resolve color preset overridden by any explicit slider values."""
    pb, pc, psat, psharp = COLOR_PRESETS.get((preset or "none").strip().lower(), (0.0, 1.0, 1.0, 0.0))
    b = max(-0.5, min(0.5, float(pb if brightness is None else brightness)))
    c = max(0.5, min(2.0, float(pc if contrast is None else contrast)))
    sat = max(0.0, min(2.5, float(psat if saturation is None else saturation)))
    sh = max(0.0, min(1.5, float(psharp if sharpness is None else sharpness)))
    return b, c, sat, sh


def detect_black_bars(video: Path, width: int, height: int, dur_s: float) -> tuple[int, int, int, int] | None:
    """Sample frames with FFmpeg cropdetect to locate non-black active frame bounds."""
    ff = ffmpeg_exe()
    samples = [max(0.0, dur_s * frac) for frac in (0.18, 0.50, 0.80)] if dur_s > 2.5 else [0.0]
    found: list[tuple[int, int, int, int]] = []
    for t in samples:
        proc = subprocess.run(
            [ff, "-hide_banner", "-ss", f"{t:.2f}", "-i", str(video), "-t", "0.8", "-vf", "cropdetect=24:2:0", "-f", "null", "-"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
        for m in re.finditer(r"crop=(\d+):(\d+):(\d+):(\d+)", proc.stderr or ""):
            cw, ch, cx, cy = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
            if cw >= width * 0.45 and ch >= height * 0.45 and cw <= width and ch <= height:
                found.append((cw, ch, cx, cy))
    if not found:
        return None
    x0 = min(cx for _, _, cx, _ in found)
    y0 = min(cy for _, _, _, cy in found)
    x1 = max(cx + cw for cw, _, cx, _ in found)
    y1 = max(cy + ch for _, ch, _, cy in found)
    cw = max(16, (x1 - x0) & ~1)
    ch = max(16, (y1 - y0) & ~1)
    cw = min(cw, width - x0) & ~1
    ch = min(ch, height - y0) & ~1
    if width - cw < 12 and height - ch < 12:
        return None
    return cw, ch, x0, y0


def create_watermark_png(
    out_png: Path,
    canvas_w: int,
    canvas_h: int,
    logo_path: Path | None = None,
    text: str = "",
    opacity: float = 0.75,
) -> bool:
    """Create a scaled RGBA watermark PNG from a logo image or channel text badge."""
    from PIL import Image, ImageDraw

    op = max(0.1, min(1.0, float(opacity)))
    if logo_path and Path(logo_path).is_file():
        img = Image.open(logo_path).convert("RGBA")
        target_h = max(24, min(96, int(min(canvas_w, canvas_h) * 0.065)))
        scale = target_h / max(1, img.height)
        target_w = max(24, min(int(canvas_w * 0.28), int(round(img.width * scale))))
        if img.width > 0 and img.height > 0:
            ratio = min(target_w / img.width, target_h / img.height)
            nw, nh = max(8, int(round(img.width * ratio))), max(8, int(round(img.height * ratio)))
            img = img.resize((nw, nh), Image.Resampling.LANCZOS)
        if op < 0.999:
            r, g, b, a = img.split()
            a = a.point(lambda px: int(round(px * op)))
            img = Image.merge("RGBA", (r, g, b, a))
        img.save(out_png)
        return True

    clean_txt = (text or "").strip()
    if not clean_txt:
        return False

    fs = max(18, min(38, int(min(canvas_w, canvas_h) * 0.032)))
    font = _load_studio_font(fs, bold=True)
    dummy = Image.new("RGBA", (10, 10))
    bb = ImageDraw.Draw(dummy).textbbox((0, 0), clean_txt, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    pad_x, pad_y = max(12, fs // 2), max(6, fs // 3)
    bw, bh = tw + pad_x * 2, th + pad_y * 2
    img = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    bg_a = int(round(145 * op))
    fg_a = int(round(245 * op))
    bd_a = int(round(190 * op))
    draw.rounded_rectangle([0, 0, bw - 1, bh - 1], radius=max(8, bh // 3), fill=(15, 23, 42, bg_a), outline=(56, 189, 248, bd_a), width=2)
    draw.text((pad_x - bb[0], pad_y - bb[1]), clean_txt, font=font, fill=(248, 250, 252, fg_a))
    img.save(out_png)
    return True


def create_title_banner_png(out_png: Path, canvas_w: int, canvas_h: int, title_text: str) -> bool:
    """Create a clean top title/hook RGBA pill banner auto-wrapped for any video width."""
    from PIL import Image, ImageDraw

    raw = (title_text or "").strip()
    if not raw:
        return False

    fs = max(22, min(52, int(canvas_w * (0.044 if canvas_h > canvas_w else 0.028))))
    font = _load_studio_font(fs, bold=True)
    dummy = Image.new("RGBA", (10, 10))
    d_draw = ImageDraw.Draw(dummy)
    max_text_w = int(canvas_w * 0.80)

    lines: list[str] = []
    for para in raw.splitlines():
        words = para.split()
        cur = ""
        for w in words:
            cand = f"{cur} {w}".strip()
            bb = d_draw.textbbox((0, 0), cand, font=font)
            if (bb[2] - bb[0]) <= max_text_w or not cur:
                cur = cand
            else:
                lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
    lines = lines[:3]
    if not lines:
        return False

    line_boxes = [d_draw.textbbox((0, 0), ln, font=font) for ln in lines]
    max_lw = max(bb[2] - bb[0] for bb in line_boxes)
    line_hs = [max(fs, bb[3] - bb[1]) for bb in line_boxes]
    gap = max(6, fs // 4)
    tot_th = sum(line_hs) + gap * (len(lines) - 1)
    pad_x, pad_y = max(20, fs // 2), max(12, fs // 3)
    bw = min(int(canvas_w * 0.92), max_lw + pad_x * 2)
    bh = tot_th + pad_y * 2

    img = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([0, 0, bw - 1, bh - 1], radius=max(12, bh // 4), fill=(11, 17, 32, 205), outline=(34, 211, 238, 220), width=2)
    cy = pad_y
    for ln, bb, lh in zip(lines, line_boxes, line_hs):
        lw = bb[2] - bb[0]
        draw.text(((bw - lw) / 2 - bb[0], cy - bb[1]), ln, font=font, fill=(248, 250, 252, 255))
        cy += lh + gap
    img.save(out_png)
    return True


def watermark_overlay_coords(pos: str, pad_px: int) -> str:
    """Return FFmpeg overlay x:y expression for a corner preset."""
    mapping = {
        "top-left": f"{pad_px}:{pad_px}",
        "top-right": f"W-w-{pad_px}:{pad_px}",
        "bottom-left": f"{pad_px}:H-h-{pad_px}",
        "bottom-right": f"W-w-{pad_px}:H-h-{pad_px}",
    }
    return mapping.get((pos or "top-right").strip().lower(), mapping["top-right"])


def apply_loudnorm_filter(af: str, has_audio: bool = True) -> str:
    """Append EBU R128 loudness normalization (-14 LUFS) ending in [aout]."""
    ln = "loudnorm=I=-14:TP=-1.5:LRA=11"
    if not af:
        return f"[0:a]{ln}[aout]" if has_audio else ""
    if "[aout]" in af:
        return af.replace("[aout]", "[apre]") + f";[apre]{ln}[aout]"
    return f"{af},{ln}[aout]"


def compose_video_polish_filter(
    video: Path,
    width: int,
    height: int,
    dur_s: float,
    mask_filter: str = "",
    auto_crop: bool = False,
    crop_pct: float = 0.0,
    layout: str = "keep",
    color_preset: str = "none",
    brightness: float | None = None,
    contrast: float | None = None,
    saturation: float | None = None,
    sharpness: float | None = None,
    fade_sec: float = 0.0,
    ass_filename: str | None = None,
    overlay_dir: Path | None = None,
    title_banner: str = "",
    title_sec: float = 4.0,
    watermark_file: Path | None = None,
    watermark_text: str = "",
    watermark_pos: str = "top-right",
    watermark_opacity: float = 0.75,
) -> tuple[str, int, int]:
    """Chain mask -> crop -> color/sharpness -> layout(keep/16:9/9:16/1:1) -> fade -> banner/logo -> ASS.

    Returns `(filter_graph, final_width, final_height)`. `filter_graph` ends with `[v]`
    unless no video ops and no subtitles are requested (when `filter_graph` is empty).
    """
    parts: list[str] = []
    cur_pad = "[0:v]"
    cur_w, cur_h = width, height

    if mask_filter:
        parts.append(mask_filter)
        cur_pad = "[vmask]"

    # 1. Crop (auto black bars + optional edge trim %)
    cx, cy, cw, ch = 0, 0, cur_w, cur_h
    if auto_crop:
        bar_box = detect_black_bars(video, cur_w, cur_h, dur_s)
        if bar_box:
            cw, ch, cx, cy = bar_box
    pct = max(0.0, min(15.0, float(crop_pct or 0.0)))
    if pct > 0.0:
        dx = int(round(cw * (pct / 100.0)))
        dy = int(round(ch * (pct / 100.0)))
        cx += dx
        cy += dy
        cw = max(16, (cw - 2 * dx) & ~1)
        ch = max(16, (ch - 2 * dy) & ~1)
    if (cx, cy, cw, ch) != (0, 0, cur_w, cur_h):
        parts.append(f"{cur_pad}crop={cw}:{ch}:{cx}:{cy}[vcrop]")
        cur_pad = "[vcrop]"
        cur_w, cur_h = cw, ch

    # 2. Color grading & sharpening
    b, c, sat, sh = resolve_color_settings(color_preset, brightness, contrast, saturation, sharpness)
    color_ops: list[str] = []
    if abs(b) > 1e-3 or abs(c - 1.0) > 1e-3 or abs(sat - 1.0) > 1e-3:
        color_ops.append(f"eq=brightness={b:.3f}:contrast={c:.3f}:saturation={sat:.3f}")
    if sh > 1e-3:
        color_ops.append(f"unsharp=5:5:{sh:.2f}:5:5:0.0")
    if color_ops:
        parts.append(f"{cur_pad}{','.join(color_ops)}[vcol]")
        cur_pad = "[vcol]"

    # 3. Framing / Layout (16:9 horizontal, 9:16 vertical, or 1:1 square with blurred fill)
    lay = (layout or "keep").strip().lower()
    if lay in LAYOUT_DIMS:
        tw, th = LAYOUT_DIMS[lay]
        parts.append(
            f"{cur_pad}split=2[lbg][lfg];"
            f"[lbg]scale={tw}:{th}:force_original_aspect_ratio=increase,crop={tw}:{th},boxblur=24:2,eq=brightness=-0.10[lbg2];"
            f"[lfg]scale={tw}:{th}:force_original_aspect_ratio=decrease,crop=trunc(iw/2)*2:trunc(ih/2)*2[lfg2];"
            f"[lbg2][lfg2]overlay=(W-w)/2:(H-h)/2[vlay]"
        )
        cur_pad = "[vlay]"
        cur_w, cur_h = tw, th

    # 4. Fade-in / fade-out
    fsec = max(0.0, min(2.0, float(fade_sec or 0.0)))
    if fsec > 0.05 and dur_s > fsec * 2.2:
        parts.append(f"{cur_pad}fade=t=in:st=0:d={fsec:.2f},fade=t=out:st={dur_s - fsec:.2f}:d={fsec:.2f}[vfade]")
        cur_pad = "[vfade]"

    # 5. Optional top title banner & corner logo/watermark PNG overlays
    if overlay_dir is not None:
        if (title_banner or "").strip() and create_title_banner_png(overlay_dir / "banner.png", cur_w, cur_h, title_banner):
            t_sec = max(0.0, float(title_sec or 0.0))
            en = f":enable='between(t,0,{t_sec:.2f})'" if t_sec > 0.1 else ""
            top_y = max(14, int(cur_h * 0.035))
            parts.append(f"movie=banner.png[vban_img];{cur_pad}[vban_img]overlay=(W-w)/2:{top_y}{en}[vban]")
            cur_pad = "[vban]"

        if ((watermark_file and Path(watermark_file).is_file()) or (watermark_text or "").strip()) and create_watermark_png(
            overlay_dir / "wm.png", cur_w, cur_h, watermark_file, watermark_text, watermark_opacity
        ):
            pad_px = max(16, int(min(cur_w, cur_h) * 0.025))
            xy = watermark_overlay_coords(watermark_pos, pad_px)
            parts.append(f"movie=wm.png[vwm_img];{cur_pad}[vwm_img]overlay={xy}[vwm]")
            cur_pad = "[vwm]"

    # 6. ASS subtitles burned last at final canvas size
    if ass_filename:
        parts.append(f"{cur_pad}ass={ass_filename}[v]")
        cur_pad = "[v]"
    elif parts:
        parts[-1] = re.sub(r"\[[^\]]+\]$", "[v]", parts[-1])
        cur_pad = "[v]"

    return ";".join(parts), cur_w, cur_h


def add_video_polish_args(ap) -> None:
    """Register shared color, crop, framing layout, banner/logo, loudnorm, fade, and keyframe CLI flags."""
    ap.add_argument("--color-preset", default="none", choices=list(COLOR_PRESETS.keys()), help="Color grading preset")
    ap.add_argument("--brightness", type=float, default=None, help="Brightness override (-0.5..0.5)")
    ap.add_argument("--contrast", type=float, default=None, help="Contrast override (0.5..2.0)")
    ap.add_argument("--saturation", type=float, default=None, help="Saturation override (0.0..2.5)")
    ap.add_argument("--sharpness", type=float, default=None, help="Unsharp strength (0.0..1.5)")
    ap.add_argument("--auto-crop", action="store_true", help="Auto-crop black letterbox/pillarbox bars")
    ap.add_argument("--crop-pct", type=float, default=0.0, help="Trim edge percentage per side (0..15)")
    ap.add_argument("--layout", default="keep", choices=["keep", "16x9", "9x16", "1x1"], help="Output frame layout")
    ap.add_argument("--fade-sec", type=float, default=0.0, help="Video fade-in/out duration (seconds)")
    ap.add_argument("--keyframe-sec", type=float, default=0.0, help="Force GOP keyframe interval in seconds (e.g. 2.0)")
    ap.add_argument("--title-banner", default="", help="Optional top title banner text")
    ap.add_argument("--title-sec", type=float, default=4.0, help="Seconds to show title banner (0 = full video)")
    ap.add_argument("--watermark-file", default=None, help="Optional corner logo PNG/JPG path")
    ap.add_argument("--watermark-text", default="", help="Optional corner channel watermark text (used if no file)")
    ap.add_argument("--watermark-pos", default="top-right", choices=["top-left", "top-right", "bottom-left", "bottom-right"])
    ap.add_argument("--watermark-opacity", type=float, default=0.75, help="Watermark opacity (0.1..1.0)")
    ap.add_argument("--loudnorm", action="store_true", help="Normalize output audio loudness to -14 LUFS")


def polish_kwargs_from_args(args, overlay_dir: Path | None = None) -> dict:
    """Extract keyword arguments for `compose_video_polish_filter` from parsed CLI args."""
    wm_file = Path(args.watermark_file).resolve() if getattr(args, "watermark_file", None) else None
    return {
        "auto_crop": bool(getattr(args, "auto_crop", False)),
        "crop_pct": float(getattr(args, "crop_pct", 0.0) or 0.0),
        "layout": getattr(args, "layout", "keep") or "keep",
        "color_preset": getattr(args, "color_preset", "none") or "none",
        "brightness": getattr(args, "brightness", None),
        "contrast": getattr(args, "contrast", None),
        "saturation": getattr(args, "saturation", None),
        "sharpness": getattr(args, "sharpness", None),
        "fade_sec": float(getattr(args, "fade_sec", 0.0) or 0.0),
        "overlay_dir": overlay_dir,
        "title_banner": getattr(args, "title_banner", "") or "",
        "title_sec": float(getattr(args, "title_sec", 4.0) or 0.0),
        "watermark_file": wm_file,
        "watermark_text": getattr(args, "watermark_text", "") or "",
        "watermark_pos": getattr(args, "watermark_pos", "top-right") or "top-right",
        "watermark_opacity": float(getattr(args, "watermark_opacity", 0.75) or 0.75),
    }
