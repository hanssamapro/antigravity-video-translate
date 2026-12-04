#!/usr/bin/env python3
"""Check and install dependencies for video-translate."""
import argparse
import importlib.util
import shutil
import subprocess
import sys

CORE = {
    "faster_whisper": "faster-whisper",
    "edge_tts": "edge-tts",
    "PIL": "pillow",
    "deep_translator": "deep-translator",
    "numpy": "numpy",
    "scipy": "scipy",
    "onnxruntime": "onnxruntime",
}
OPTIONAL = {
    "yt_dlp": "yt-dlp",
    "demucs": "demucs",
}


def pip_install(pkgs: list[str]) -> bool:
    for extra in ([], ["--user"], ["--break-system-packages"]):
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *extra, *pkgs])
        if r.returncode == 0:
            return True
    return False


def main() -> None:
    ap = argparse.ArgumentParser(description="Install dependencies for video-translate")
    ap.add_argument("--full", action="store_true", help="Also install yt-dlp and demucs (vocal separation)")
    args = ap.parse_args()

    wanted = dict(CORE)
    if args.full:
        wanted.update(OPTIONAL)
    if not shutil.which("ffmpeg") and importlib.util.find_spec("imageio_ffmpeg") is None:
        wanted["imageio_ffmpeg"] = "imageio-ffmpeg"

    missing = [pkg for mod, pkg in wanted.items() if importlib.util.find_spec(mod) is None]
    if missing:
        print("Installing:", ", ".join(missing))
        if not pip_install(missing):
            sys.exit("Failed to install: " + ", ".join(missing))
    print("video-translate environment ready.")


if __name__ == "__main__":
    main()
