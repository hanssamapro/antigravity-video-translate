"""Shared utilities for video-translate scripts (FFmpeg, SRT/ASS parsing, masking)."""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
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
