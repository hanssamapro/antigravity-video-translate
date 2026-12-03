#!/usr/bin/env python3
"""Burn styled Vietnamese ASS subtitles and optionally mask/blur hardcoded source text."""
import argparse
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from common import (
    build_ass,
    emit_progress,
    ffmpeg_exe,
    parse_mask_box,
    parse_srt,
    probe_video,
    run_video_render_with_fallback,
)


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


def create_feathered_mask(mask_path: Path, width: int, height: int, feather_px: int) -> bool:
    """Write a smooth cosine-feathered grayscale alpha mask PNG for `alphamerge`."""
    try:
        from PIL import Image
    except ImportError:
        return False

    fx = max(1, min(feather_px, (width - 2) // 2))
    fy = max(1, min(feather_px, (height - 2) // 2))
    if fx < 2 or fy < 2:
        return False

    ax = [1.0 if min(x, width - 1 - x) >= fx else 0.5 * (1.0 - math.cos(math.pi * (min(x, width - 1 - x) + 0.5) / fx)) for x in range(width)]
    ay = [1.0 if min(y, height - 1 - y) >= fy else 0.5 * (1.0 - math.cos(math.pi * (min(y, height - 1 - y) + 0.5) / fy)) for y in range(height)]
    buf = bytes(int(round(255.0 * a_x * a_y)) for a_y in ay for a_x in ax)
    Image.frombytes("L", (width, height), buf).save(mask_path)
    return True


def build_video_filter(
    mask_mode: str,
    mask_box: str | None,
    width: int,
    height: int,
    ass_filename: str = "sub.ass",
    entries: list | None = None,
    mask_always: bool = False,
    feather_px: int = -1,
    mask_dir: Path | None = None,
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
        auto_feather = max(8, min(28, min(w, h) // 5)) if feather_px < 0 else feather_px
        if auto_feather > 0 and mask_dir is not None and create_feathered_mask(mask_dir / "fmask.png", w, h, auto_feather):
            return (
                f"[0:v]split=2[base][tmp];"
                f"[tmp]crop={w}:{h}:{x}:{y},boxblur={blur_r}:2,format=rgba[blurred];"
                f"movie=fmask.png,format=gray[fmask];"
                f"[blurred][fmask]alphamerge[fblurred];"
                f"[base][fblurred]overlay={x}:{y}{enable_suffix},ass={ass_filename}[v]"
            )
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
    ap.add_argument("--feather", type=int, default=-1, help="Blur edge feather radius in px (-1 = auto, 0 = sharp box)")
    ap.add_argument("--font", default="Arial", help="Subtitle font name")
    ap.add_argument("--font-size", type=int, default=None, help="Override font size")
    ap.add_argument("--margin-v", type=int, default=None, help="Override bottom margin in px")
    ap.add_argument("--crf", type=int, default=20, help="Video quality (CRF/CQ, lower = sharper)")
    ap.add_argument("--encoder", default="auto", choices=["auto", "nvenc", "libx264"], help="Video encoder (auto prefers h264_nvenc with libx264 fallback)")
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

    tmp_out = out.with_name(f".{out.stem}.tmp{out.suffix}")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        (tmp_dir / "sub.ass").write_text(ass_text, encoding="utf-8")
        vf = build_video_filter(
            args.mask_mode,
            args.mask_box,
            width,
            height,
            "sub.ass",
            entries=entries,
            mask_always=args.mask_always,
            feather_px=args.feather,
            mask_dir=tmp_dir,
        )
        cmd_prefix = [ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(video)]
        if "[v]" in vf:
            cmd_prefix += ["-filter_complex", vf, "-map", "[v]", "-map", "0:a?"]
        else:
            cmd_prefix += ["-vf", vf]
        emit_progress(5, "Bắt đầu ghép phụ đề VietSub...")
        try:
            run_video_render_with_fallback(
                cmd_prefix,
                tmp_out,
                dur_s,
                cwd=tmp_dir,
                pct_start=5,
                pct_end=99,
                label="Render VietSub",
                crf=args.crf,
                encoder=args.encoder,
                tail_args=["-c:a", "copy", "-movflags", "+faststart"],
            )
            os.replace(str(tmp_out), str(out))
        finally:
            if tmp_out.exists():
                tmp_out.unlink(missing_ok=True)

    emit_progress(100, "Xuất VietSub hoàn tất")
    print("Rendered VietSub:", out, flush=True)


if __name__ == "__main__":
    main()
