#!/usr/bin/env python3
"""Extract a sample video frame with a 0..1 coordinate grid to pick hardsub mask coordinates."""
import argparse
import subprocess
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

from common import ffmpeg_exe


def main() -> None:
    ap = argparse.ArgumentParser(description="Preview frame with normalized coordinate grid")
    ap.add_argument("video", help="Input video file")
    ap.add_argument("--output", default="work/mask_preview.jpg", help="Output preview image")
    ap.add_argument("--time", type=float, default=2.0, help="Timestamp in seconds")
    ap.add_argument("--no-grid", action="store_true", help="Save clean frame without coordinate grid")
    args = ap.parse_args()

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    subprocess.run(
        [
            ffmpeg_exe(),
            "-y",
            "-loglevel",
            "error",
            "-ss",
            str(args.time),
            "-i",
            str(Path(args.video).resolve()),
            "-frames:v",
            "1",
            "-q:v",
            "2",
            str(out),
        ],
        check=True,
    )

    if not args.no_grid:
        im = Image.open(out).convert("RGBA")
        overlay = Image.new("RGBA", im.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(overlay)
        w, h = im.size
        font = ImageFont.load_default()
        for i in range(1, 10):
            frac = i / 10.0
            x = int(w * frac)
            y = int(h * frac)
            d.line([(x, 0), (x, h)], fill=(0, 255, 255, 130), width=1)
            d.line([(0, y), (w, y)], fill=(0, 255, 255, 130), width=1)
            d.rectangle([x + 2, 4, x + 36, 20], fill=(0, 0, 0, 180))
            d.text((x + 4, 6), f"{frac:.1f}", fill=(255, 255, 0, 255), font=font)
            d.rectangle([4, y + 2, 38, y + 18], fill=(0, 0, 0, 180))
            d.text((6, y + 4), f"{frac:.1f}", fill=(255, 255, 0, 255), font=font)
        Image.alpha_composite(im, overlay).convert("RGB").save(out, quality=92)

    print("Saved preview:", out.resolve())


if __name__ == "__main__":
    main()
