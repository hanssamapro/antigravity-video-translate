#!/usr/bin/env python3
"""Burn styled Vietnamese ASS subtitles and optionally mask/blur hardcoded source text."""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

from common import build_ass, emit_progress, ffmpeg_exe, parse_mask_box, parse_srt, probe_video, run_ffmpeg_with_progress


def build_mask_enable_expr(
    entries: list,
    pad_ms: int = 80,
    merge_gap_ms: int = 350,
    max_terms: int = 80,
) -> str:
    """Build an FFmpeg enable='between(t,...)+...' expression from SRT cue intervals."""
    raw = sorted(
        (max(0, e.start_ms - pad_ms), e.end_ms + pad_ms)
        for e in entries
        if (e.text or "").strip() and e.end_ms > e.start_ms
    )
    if not raw:
        return ""

    def merge_with_gap(gap: int) -> list[tuple[int, int]]:
        merged: list[list[int]] = [[raw[0][0], raw[0][1]]]
        for st, en in raw[1:]:
            if st <= merged[-1][1] + gap:
                merged[-1][1] = max(merged[-1][1], en)
            else:
                merged.append([st, en])
        return [(a, b) for a, b in merged]

    gap = merge_gap_ms
    intervals = merge_with_gap(gap)
    while len(intervals) > max_terms and gap < 10000:
        gap = int(gap * 1.6) + 100
        intervals = merge_with_gap(gap)
    return "+".join(f"between(t,{a / 1000:.3f},{b / 1000:.3f})" for a, b in intervals)


def build_video_filter(
    mask_mode: str,
    mask_box: str | None,
    width: int,
    height: int,
    ass_filename: str = "sub.ass",
    entries: list | None = None,
    mask_always: bool = False,
) -> str:
    if mask_mode == "none" or not mask_box:
        return f"ass={ass_filename}"

    base_mode = mask_mode
    if base_mode.endswith("_always"):
        base_mode = base_mode[: -len("_always")]
        mask_always = True

    enable_suffix = ""
    if not mask_always and entries is not None:
        expr = build_mask_enable_expr(entries)
        if not expr:
            return f"ass={ass_filename}"
        enable_suffix = f":enable='{expr}'"

    x, y, w, h = parse_mask_box(mask_box, width, height)
    if base_mode == "blur":
        blur_r = max(2, min(18, (min(w, h) // 4) - 1))
        return (
            f"[0:v]split=2[base][tmp];"
            f"[tmp]crop={w}:{h}:{x}:{y},boxblur={blur_r}:2[blurred];"
            f"[base][blurred]overlay={x}:{y}{enable_suffix},ass={ass_filename}[v]"
        )
    if base_mode == "box":
        return f"[0:v]drawbox=x={x}:y={y}:w={w}:h={h}:color=black@0.82:t=fill{enable_suffix},ass={ass_filename}[v]"
    raise ValueError(f"Unknown mask mode: {mask_mode}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Render VietSub MP4 with optional hardsub masking")
    ap.add_argument("video", help="Input video file")
    ap.add_argument("srt", help="Translated Vietnamese SRT file")
    ap.add_argument("--output", default="output/vietsub.mp4", help="Output MP4 path")
    ap.add_argument("--mask-mode", default="none", choices=["none", "blur", "box", "blur_always", "box_always"])
    ap.add_argument("--mask-box", default=None, help="Normalized x,y,w,h (e.g. 0.05,0.75,0.90,0.14)")
    ap.add_argument("--mask-always", action="store_true", help="Apply mask across the entire video instead of only during SRT cues")
    ap.add_argument("--font", default="Arial", help="Subtitle font name")
    ap.add_argument("--font-size", type=int, default=None, help="Override font size")
    ap.add_argument("--margin-v", type=int, default=None, help="Override bottom margin in px")
    ap.add_argument("--crf", type=int, default=20, help="x264 quality (lower = sharper)")
    args = ap.parse_args()

    video = Path(args.video).resolve()
    srt_path = Path(args.srt).resolve()
    out = Path(args.output).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    entries = parse_srt(srt_path.read_text(encoding="utf-8"))
    if not entries:
        sys.exit(f"No subtitle entries in {srt_path}")

    width, height, dur_s, _ = probe_video(video)
    if dur_s <= 0:
        dur_s = (entries[-1].end_ms / 1000.0) + 1.0
    ass_text = build_ass(entries, width, height, args.font, args.font_size, args.margin_v)
    vf = build_video_filter(args.mask_mode, args.mask_box, width, height, "sub.ass", entries=entries, mask_always=args.mask_always)

    import os

    tmp_out = out.with_name(f".{out.stem}.tmp{out.suffix}")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        (tmp_dir / "sub.ass").write_text(ass_text, encoding="utf-8")
        cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(video)]
        if "[v]" in vf:
            cmd += ["-filter_complex", vf, "-map", "[v]", "-map", "0:a?"]
        else:
            cmd += ["-vf", vf]
        cmd += [
            "-c:v", "libx264", "-preset", "medium", "-crf", str(args.crf), "-pix_fmt", "yuv420p",
            "-c:a", "copy", "-movflags", "+faststart", str(tmp_out),
        ]
        emit_progress(5, "Bắt đầu ghép phụ đề VietSub...")
        try:
            run_ffmpeg_with_progress(cmd, dur_s, cwd=tmp_dir, pct_start=5, pct_end=99, label="Render VietSub")
            os.replace(str(tmp_out), str(out))
        finally:
            if tmp_out.exists():
                tmp_out.unlink(missing_ok=True)

    emit_progress(100, "Xuất VietSub hoàn tất")
    print("Rendered VietSub:", out, flush=True)


if __name__ == "__main__":
    main()
