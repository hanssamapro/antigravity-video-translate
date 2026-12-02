---
name: video-translate
description: >-
  Low-token local video translation pipeline supporting VietSub (hardcoded ASS subtitles),
  hardcoded source subtitle masking/blurring, and Vietnamese AI voiceover/dubbing (edge-tts + ffmpeg)
  with optional BGM preservation. Use whenever the user asks to translate a video/movie (Chinese,
  English, Japanese, Korean, etc.) into Vietnamese subtitles or dubbed MP4.
---

# Video Translate & Dubbing Skill

Translate and localize videos (especially Chinese AI shorts, Douyin/TikTok/YouTube videos) into Vietnamese using local Python + FFmpeg tools so LLM token usage stays minimal (only the short `.srt` text needs translation).

All script paths below are relative to this skill's directory (`<SKILL_DIR>`). Run all commands with `python` on Windows.

## Modes Supported

1. **Local Web UI (`ui.py`)** — Interactive browser dashboard (`http://127.0.0.1:8765`) to upload video, drag-select the hardsub mask box visually, run transcribe/translate, edit SRT lines, and export VietSub or Dubbed MP4.
2. **VietSub only (`render_sub.py`)** — Clean ASS subtitles burned into video.
2. **VietSub + Mask original hardsub (`preview_mask.py` + `render_sub.py`)** — Blur or cover existing burned-in Chinese/source captions before burning Vietnamese subtitles.
3. **Vietnamese Dubbing / Voiceover (`dub.py`)** — Synthesize Vietnamese speech per SRT line (`edge-tts`), time-fit each line to its slot, preserve original audio via auto-ducking or `demucs` vocal separation (`--separate-vocals`), and optionally burn VietSub (`--with-sub`).
4. **Zero-token batch translation (`translate_srt.py`)** — Optional automatic SRT translation via `deep-translator` or local Ollama/OpenAI-compatible endpoint when the user prefers 0-LLM-token translation over agent-crafted translation.

---

## Step 1: Check Environment

```powershell
python "<SKILL_DIR>\scripts\doctor.py"          # core: faster-whisper, edge-tts, imageio-ffmpeg, pillow, deep-translator
python "<SKILL_DIR>\scripts\doctor.py" --full   # adds yt-dlp and demucs (for clean vocal/BGM separation)
```

*(Optional UI mode: run `python "<SKILL_DIR>\scripts\ui.py" --workdir .` to open the browser dashboard.)*

## Step 2: Confirm Brief (1 concise question if unspecified)

Ask only what is missing:
1. **Output mode:** VietSub only, Vietnamese dubbing (thuyết minh/lồng tiếng), or both?
2. **Source hardsub:** Does the video already have burned-in subtitles on screen that should be blurred/covered?
3. **Genre/tone (if agent-translating):** Modern/casual, cultivation/historical (tu tiên/cổ trang), comedy, horror, or documentary?
4. **Voice (if dubbing):** Male (`vi-VN-NamMinhNeural`) or Female (`vi-VN-HoaiMyNeural`)?

## Step 3: Download (if URL provided) & Transcribe (0 tokens)

If the user gives a URL:
```powershell
python "<SKILL_DIR>\scripts\fetch.py" "<URL>" --output work/input.mp4
```

Transcribe speech locally using `faster-whisper` (use `--device cuda --compute-type float16` on NVIDIA GPUs, or `--device cpu --compute-type int8` on CPU):
```powershell
python "<SKILL_DIR>\scripts\transcribe.py" work/input.mp4 --output work/source.srt --lang zh --model medium --device auto
```

*(Tip: `small` is fast on CPU; `medium` or `large-v3` gives best Chinese accuracy on GPU.)*

## Step 4: Translate SRT (Low-Token or 0-Token)

- **Recommended (Best quality, minimal tokens):** Read `work/source.srt`, consult [translation-prompts.md](./references/translation-prompts.md) for natural Vietnamese phrasing matching the genre, and write `work/vi.srt` keeping every index and `HH:MM:SS,mmm --> HH:MM:SS,mmm` timestamp identical.
- **0-Token mode (or local Ollama):**
  ```powershell
  python "<SKILL_DIR>\scripts\translate_srt.py" work/source.srt --output work/vi.srt --src zh-CN --dest vi --backend google
  # Or local Ollama:
  python "<SKILL_DIR>\scripts\translate_srt.py" work/source.srt --output work/vi.srt --backend ollama --model qwen2.5:7b --genre "tu tiên hài"
  ```

## Step 5A: VietSub (+ Optional Hardsub Mask)

If the video has burned-in Chinese captions, first generate a coordinate grid preview (`work/mask_preview.jpg`) and inspect it with `read_file`:
```powershell
python "<SKILL_DIR>\scripts\preview_mask.py" work/input.mp4 --output work/mask_preview.jpg --time 2.0
```
Pick the normalized bounding box `x,y,w,h` (in `0.0–1.0` fractions, e.g. `0.05,0.78,0.90,0.14` — see [mask-and-styling.md](./references/mask-and-styling.md)).

Render the VietSub MP4:
```powershell
python "<SKILL_DIR>\scripts\render_sub.py" work/input.mp4 work/vi.srt --output output/vietsub.mp4 --mask-mode blur --mask-box 0.05,0.78,0.90,0.14
```
Omit `--mask-mode` / `--mask-box` when there is no hardcoded text to cover.

## Step 5B: Vietnamese Dubbing (with Optional VietSub)

Render dubbed MP4:
```powershell
# Lightweight (auto-ducks original audio when voice plays, no heavy model needed):
python "<SKILL_DIR>\scripts\dub.py" work/input.mp4 work/vi.srt --output output/dubbed.mp4 --voice vi-VN-NamMinhNeural --with-sub

# High-quality BGM preservation (uses demucs to strip original speech while keeping SFX & music):
python "<SKILL_DIR>\scripts\dub.py" work/input.mp4 work/vi.srt --output output/dubbed.mp4 --voice vi-VN-NamMinhNeural --separate-vocals --with-sub
```
Add `--mask-mode blur --mask-box ...` if combining dubbing + VietSub over source hardsubs.

## Step 6: Verify Output

Extract a verification frame from the final output MP4 using `preview_mask.py` (without `--grid`) or `ffmpeg`, inspect it with `read_file` to confirm subtitle legibility, placement, and mask alignment, and report output file paths clearly.
