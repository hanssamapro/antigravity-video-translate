#!/usr/bin/env python3
"""Download a video from a URL using yt-dlp."""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description="Download video from URL using yt-dlp")
    ap.add_argument("url", help="Video URL (YouTube, TikTok, Douyin, Bilibili, etc.)")
    ap.add_argument("--output", default="work/input.mp4", help="Output MP4 path")
    args = ap.parse_args()

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    cmd = [sys.executable, "-m", "yt_dlp", "-f", "bv*+ba/b", "--merge-output-format", "mp4", "-o", str(out), args.url]
    if shutil.which("yt-dlp"):
        cmd = ["yt-dlp", "-f", "bv*+ba/b", "--merge-output-format", "mp4", "-o", str(out), args.url]

    subprocess.run(cmd, check=True)
    print("Downloaded:", out.resolve())


if __name__ == "__main__":
    main()
