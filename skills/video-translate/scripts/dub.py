#!/usr/bin/env python3
"""Generate synchronized Vietnamese AI dubbing (edge-tts) and mix with background audio."""
import argparse
import array
import asyncio
import base64
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import wave
from pathlib import Path

from common import (
    SrtEntry,
    add_video_polish_args,
    append_intro_outro_filter,
    apply_loudnorm_filter,
    build_ass,
    build_custom_bgm_filter,
    compose_video_polish_filter,
    compute_cue_slot_ms,
    emit_progress,
    ensure_demucs_stems,
    ffmpeg_exe,
    metadata_ffmpeg_args,
    parse_srt,
    polish_kwargs_from_args,
    probe_fps,
    probe_video,
    resolve_bumper_path,
    run_ffmpeg_with_progress,
    run_video_render_with_fallback,
)
from render_sub import build_video_filter
from translate_srt import collect_gemini_keys, gemini_call_with_pool

SAMPLE_RATE = 44100
GEMINI_TTS_MODELS = {
    "gemini-lite": "gemini-3.8-flash-lite-tts",
    "gemini-flash": "gemini-3.8-flash-tts",
}
GEMINI_MALE_POOL = ["Charon", "Puck", "Fenrir", "Orus"]
GEMINI_FEMALE_POOL = ["Kore", "Aoede", "Zephyr", "Leda"]
EDGE_PITCH_STEPS = ["+0Hz", "-12Hz", "+10Hz", "-18Hz", "+16Hz", "-6Hz"]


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


async def synth_cues(
    entries: list[SrtEntry],
    tmp_dir: Path,
    voice: str,
    rate: str,
    concurrency: int = 4,
    cue_voices: list[str] | None = None,
    cue_pitches: list[str] | None = None,
) -> list[Path]:
    import edge_tts

    safe_rate = normalize_rate(rate)
    total = len(entries)
    sem = asyncio.Semaphore(max(1, concurrency))
    completed = 0

    async def synth_one(i: int, e: SrtEntry) -> Path:
        nonlocal completed
        mp3_path = tmp_dir / f"cue_{i:04d}.mp3"
        text = e.text.replace("\n", " ").strip() or "..."
        target_voice = cue_voices[i] if (cue_voices and i < len(cue_voices)) else voice
        target_pitch = (cue_pitches[i] if (cue_pitches and i < len(cue_pitches)) else "+0Hz") or "+0Hz"
        last_err: Exception | None = None
        async with sem:
            for attempt in range(5):
                try:
                    comm = edge_tts.Communicate(text, voice=target_voice, rate=safe_rate, pitch=target_pitch)
                    await comm.save(str(mp3_path))
                    if mp3_path.exists() and mp3_path.stat().st_size > 0:
                        last_err = None
                        break
                except Exception as exc:
                    last_err = exc
                    await asyncio.sleep(1.2 * (attempt + 1))
            if last_err is not None:
                raise last_err
        completed += 1
        pct = int(5 + (completed / max(1, total)) * 38)
        emit_progress(pct, f"Đang tạo giọng Edge-TTS {completed}/{total}...")
        return mp3_path

    return list(await asyncio.gather(*(synth_one(i, e) for i, e in enumerate(entries))))


def load_speakers_meta(srt_path: Path, speakers_file: str | None = None) -> dict[str, dict]:
    """Load acoustic speaker metadata (`speakers.json`) mapping speaker ID -> `{gender, f0_hz, ...}`."""
    cand = Path(speakers_file) if speakers_file else (srt_path.parent / "speakers.json")
    if not cand.is_file():
        return {}
    try:
        raw = json.loads(cand.read_text(encoding="utf-8"))
        sp = raw.get("speakers") if isinstance(raw, dict) else None
        if isinstance(sp, dict):
            return {str(k).strip().upper(): v for k, v in sp.items() if isinstance(v, dict)}
    except Exception:
        pass
    return {}


def load_roles_map(srt_path: Path, roles_file: str | None = None, speakers_file: str | None = None) -> dict[str, str]:
    """Load per-cue speaker IDs (`S1`, `S2`, ... or legacy `M`/`F`) from JSON."""
    cand = Path(roles_file) if roles_file else srt_path.with_suffix(".roles.json")
    if cand.is_file():
        try:
            raw = json.loads(cand.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return {str(k): str(v).strip().upper() for k, v in raw.items() if str(v).strip()}
        except Exception:
            pass
    sp_cand = Path(speakers_file) if speakers_file else (srt_path.parent / "speakers.json")
    if sp_cand.is_file():
        try:
            raw = json.loads(sp_cand.read_text(encoding="utf-8"))
            roles = raw.get("roles") if isinstance(raw, dict) else None
            if isinstance(roles, dict):
                return {str(k): str(v).strip().upper() for k, v in roles.items() if str(v).strip()}
        except Exception:
            pass
    return {}


def _parse_speaker_voice_spec(raw_spec: str | None) -> dict[str, str]:
    txt = (raw_spec or "").strip()
    if not txt:
        return {}
    data: dict | None = None
    p = Path(txt)
    if p.is_file():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            data = None
    elif txt.startswith("{"):
        try:
            data = json.loads(txt)
        except Exception:
            data = None
    if not isinstance(data, dict):
        return {}
    return {str(k).strip().upper(): str(v).strip() for k, v in data.items() if str(v).strip()}


def build_speaker_voice_map(
    roles_map: dict[str, str],
    speakers_meta: dict[str, dict],
    tts_engine: str,
    default_voice: str,
    male_voice: str,
    female_voice: str,
    explicit_map: dict[str, str] | None = None,
) -> tuple[dict[str, str], dict[str, str]]:
    """Assign distinct voices (and subtle pitch offsets on Edge-TTS) to `S1`, `S2`, ... speakers."""
    explicit = explicit_map or {}
    seen_sids: list[str] = []
    for k in sorted(speakers_meta.keys()):
        if k not in seen_sids:
            seen_sids.append(k)
    for r in roles_map.values():
        if r and r not in ("M", "F") and r not in seen_sids:
            seen_sids.append(r)

    voice_map: dict[str, str] = {"M": male_voice or default_voice, "F": female_voice or default_voice}
    pitch_map: dict[str, str] = {"M": "+0Hz", "F": "+0Hz"}
    m_idx = 0
    f_idx = 0
    edge_gender_count = {"M": 0, "F": 0, "": 0}

    for rank, sid in enumerate(seen_sids):
        exp = explicit.get(sid, "")
        if exp:
            if "|" in exp:
                v_part, p_part = exp.split("|", 1)
                voice_map[sid] = v_part.strip() or default_voice
                pitch_map[sid] = p_part.strip() or "+0Hz"
            else:
                voice_map[sid] = exp
                pitch_map[sid] = "+0Hz"
            continue

        gender = str((speakers_meta.get(sid) or {}).get("gender") or "").upper()
        if tts_engine in GEMINI_TTS_MODELS:
            if gender == "M":
                voice_map[sid] = GEMINI_MALE_POOL[m_idx % len(GEMINI_MALE_POOL)]
                m_idx += 1
            elif gender == "F":
                voice_map[sid] = GEMINI_FEMALE_POOL[f_idx % len(GEMINI_FEMALE_POOL)]
                f_idx += 1
            else:
                pool = GEMINI_MALE_POOL if rank % 2 == 0 else GEMINI_FEMALE_POOL
                voice_map[sid] = pool[(rank // 2) % len(pool)]
            pitch_map[sid] = "+0Hz"
        else:
            if gender == "M":
                v_edge = male_voice or default_voice
            elif gender == "F":
                v_edge = female_voice or default_voice
            else:
                v_edge = (male_voice or default_voice) if rank % 2 == 0 else (female_voice or default_voice)
            g_cnt = edge_gender_count.get(gender, 0)
            edge_gender_count[gender] = g_cnt + 1
            voice_map[sid] = v_edge
            pitch_map[sid] = EDGE_PITCH_STEPS[g_cnt % len(EDGE_PITCH_STEPS)]

    return voice_map, pitch_map


def resolve_cue_voices(
    entries: list[SrtEntry],
    default_voice: str,
    multi_voice: bool = False,
    roles_map: dict[str, str] | None = None,
    male_voice: str = "",
    female_voice: str = "",
    speaker_voice_map: dict[str, str] | None = None,
) -> list[str]:
    if not multi_voice or not roles_map:
        return [default_voice] * len(entries)
    smap = speaker_voice_map or {}
    out: list[str] = []
    for e in entries:
        r = roles_map.get(str(e.index), "")
        if r and r in smap and smap[r]:
            out.append(smap[r])
        elif r == "M" and male_voice:
            out.append(male_voice)
        elif r == "F" and female_voice:
            out.append(female_voice)
        else:
            out.append(default_voice)
    return out


def resolve_cue_pitches(
    entries: list[SrtEntry],
    multi_voice: bool = False,
    roles_map: dict[str, str] | None = None,
    speaker_pitch_map: dict[str, str] | None = None,
) -> list[str]:
    if not multi_voice or not roles_map or not speaker_pitch_map:
        return ["+0Hz"] * len(entries)
    return [speaker_pitch_map.get(roles_map.get(str(e.index), ""), "+0Hz") for e in entries]


def _post_gemini_api(url: str, key: str, payload: dict, timeout: int = 90) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": key},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _extract_audio_bytes_from_interaction(data: dict) -> bytes:
    out_audio = data.get("output_audio")
    if isinstance(out_audio, dict) and out_audio.get("data"):
        return base64.b64decode(out_audio["data"])
    for step in data.get("steps") or []:
        if step.get("type") == "model_output":
            for block in reversed(step.get("content") or []):
                if block.get("type") == "audio" and block.get("data"):
                    return base64.b64decode(block["data"])
    for out in data.get("outputs") or []:
        if out.get("type") == "audio" and out.get("data"):
            return base64.b64decode(out["data"])
    raise RuntimeError("Gemini TTS không trả về dữ liệu audio.")


def create_or_get_gemini_voice(
    prompt: str,
    tts_model: str,
    keys: list[str],
    gender: str = "neutral",
    cache_path: Path | None = None,
    force_refresh: bool = False,
) -> tuple[str, bytes | None]:
    """Design (or fetch cached) persistent Gemini Voice Design `voice_id` from natural-language prompt."""
    clean_p = (prompt or "").strip()
    if not clean_p:
        raise ValueError("Chưa nhập mô tả giọng đọc cho Voice Design.")

    cache_key = hashlib.sha1(f"{tts_model}|{gender}|{clean_p}".encode("utf-8")).hexdigest()[:16]
    cache_data: dict = {}
    if cache_path and cache_path.is_file():
        try:
            cache_data = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache_data = {}
    if not force_refresh and isinstance(cache_data.get(cache_key), dict):
        vid = str(cache_data[cache_key].get("voice_id") or "").strip()
        if vid:
            return vid, None

    url = "https://generativelanguage.googleapis.com/v1beta/voices"

    def _create_call(m: str, k: str) -> dict:
        voice_obj = {
            "model": m,
            "type": "prompted",
            "display_name": f"Studio Voice {cache_key[:6]}",
            "language_code": "vi-VN",
            "prompted": {"input": clean_p},
        }
        if gender in ("male", "female"):
            voice_obj["gender"] = gender
        try:
            return _post_gemini_api(url, k, {"store": True, "voice": voice_obj}, timeout=90)
        except urllib.error.HTTPError as exc:
            body_err = exc.read().decode("utf-8", errors="replace")
            if exc.code == 400 and "language" in body_err.lower():
                voice_obj.pop("language_code", None)
                return _post_gemini_api(url, k, {"store": True, "voice": voice_obj}, timeout=90)
            raise

    resp, _, _ = gemini_call_with_pool(keys, tts_model, _create_call, fallback_model="gemini-3.8-flash-lite-tts")
    assert isinstance(resp, dict)
    voice_id = str(resp.get("id") or "").strip()
    if not voice_id:
        raise RuntimeError(f"Tạo giọng Gemini thất bại: {resp}")

    sample_bytes = None
    sa = resp.get("sample_audio")
    if isinstance(sa, dict) and sa.get("data"):
        sample_bytes = base64.b64decode(sa["data"])

    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_data[cache_key] = {"voice_id": voice_id, "prompt": clean_p, "model": tts_model}
        cache_path.write_text(json.dumps(cache_data, ensure_ascii=False, indent=2), encoding="utf-8")
    return voice_id, sample_bytes


async def synth_cues_gemini(
    entries: list[SrtEntry],
    tmp_dir: Path,
    cue_voices: list[str],
    tts_model: str,
    keys: list[str],
    style: str = "",
    concurrency: int = 3,
) -> list[Path]:
    """Synthesize cues using Gemini 3.8 TTS via Interactions API across the Gemini API key pool."""
    total = len(entries)
    sem = asyncio.Semaphore(max(1, min(concurrency, 3)))
    completed = 0
    url = "https://generativelanguage.googleapis.com/v1beta/interactions"
    clean_style = (style or "").strip()

    async def synth_one(i: int, e: SrtEntry) -> Path:
        nonlocal completed
        wav_path = tmp_dir / f"cue_{i:04d}.wav"
        text = e.text.replace("\n", " ").strip() or "..."
        target_voice = cue_voices[i] if i < len(cue_voices) else "Kore"
        content_item: dict = {"type": "text", "text": text}
        if clean_style:
            content_item["annotations"] = [{"type": "speech_metadata", "style": clean_style}]

        def _sync_call() -> bytes:
            def _do(m: str, k: str) -> bytes:
                payload = {
                    "model": m,
                    "input": [{"type": "user_input", "content": [content_item]}],
                    "response_format": {"type": "audio"},
                    "generation_config": {"speech_config": [{"voice": target_voice}]},
                }
                return _extract_audio_bytes_from_interaction(_post_gemini_api(url, k, payload, timeout=90))

            audio_bytes, _, _ = gemini_call_with_pool(
                keys,
                tts_model,
                _do,
                fallback_model="gemini-3.8-flash-lite-tts",
                start_idx=i,
            )
            return audio_bytes  # type: ignore[return-value]

        async with sem:
            audio_data = await asyncio.to_thread(_sync_call)
            wav_path.write_bytes(audio_data)

        completed += 1
        pct = int(5 + (completed / max(1, total)) * 38)
        emit_progress(pct, f"Đang tạo giọng Gemini TTS {completed}/{total}...")
        return wav_path

    return list(await asyncio.gather(*(synth_one(i, e) for i, e in enumerate(entries))))


def wav_duration_ms(wav_path: Path) -> float:
    with wave.open(str(wav_path), "rb") as wf:
        return (wf.getnframes() / wf.getframerate()) * 1000.0


def decode_and_fit(mp3_path: Path, wav_out: Path, slot_ms: float, max_speed: float) -> float:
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
    speed = 1.0
    if slot_ms > 150 and dur_ms > slot_ms:
        speed = min(max_speed, dur_ms / slot_ms)
        subprocess.run(
            [ff, "-y", "-loglevel", "error", "-i", str(raw_wav), "-filter:a", atempo_chain(speed), "-ar", str(SAMPLE_RATE), "-ac", "1", "-c:a", "pcm_s16le", str(wav_out)],
            check=True,
        )
    else:
        shutil.move(str(raw_wav), str(wav_out))
    return speed


def build_dub_track(entries: list[SrtEntry], mp3_paths: list[Path], total_dur_s: float, tmp_dir: Path, max_speed: float) -> Path:
    """Assemble all fitted Vietnamese voice clips onto one timeline WAV."""
    total_dur_ms = int(total_dur_s * 1000)
    total_samples = max(int(math.ceil(total_dur_s * SAMPLE_RATE)), 1)
    buf = array.array("h", [0]) * total_samples
    rushed_cues = 0

    for i, (e, mp3) in enumerate(zip(entries, mp3_paths)):
        next_start = entries[i + 1].start_ms if i + 1 < len(entries) else total_dur_ms
        slot_ms = compute_cue_slot_ms(entries, i, total_dur_ms)
        wav_path = tmp_dir / f"fit_{i:04d}.wav"
        used_speed = decode_and_fit(mp3, wav_path, slot_ms, max_speed)
        if used_speed > 1.25:
            rushed_cues += 1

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

    if rushed_cues:
        print(f"Note: {rushed_cues}/{len(entries)} cue(s) required >1.25x speedup to fit slot.", flush=True)

    dub_wav = tmp_dir / "dub_track.wav"
    with wave.open(str(dub_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(buf.tobytes())
    return dub_wav


def separate_bgm(video: Path, stems_dir: Path | None = None) -> Path:
    """Extract clean background music + SFX using cached Demucs stems."""
    _, bgm_wav = ensure_demucs_stems(
        video,
        cache_dir=stems_dir,
        sample_rate=SAMPLE_RATE,
        progress_cb=lambda msg: emit_progress(50, msg),
    )
    return bgm_wav


def main() -> None:
    ap = argparse.ArgumentParser(description="Create Vietnamese dubbed MP4 or audio-only track from SRT")
    ap.add_argument("video", help="Input video file (or '-' when --audio-only is used without a video)")
    ap.add_argument("srt", help="Translated Vietnamese SRT file")
    ap.add_argument("--output", default="output/dubbed.mp4", help="Output MP4 (or MP3/WAV with --audio-only)")
    ap.add_argument("--audio-only", action="store_true", help="Export only the synced Vietnamese voiceover audio file (skip video render)")
    ap.add_argument("--voice", default="vi-VN-NamMinhNeural", help="Default voice (Edge-TTS voice or Gemini prebuilt/voice_id)")
    ap.add_argument("--tts-engine", default="edge", choices=["edge", "gemini-lite", "gemini-flash"], help="TTS synthesis backend")
    ap.add_argument("--voice-prompt", default="", help="Free-form Voice Design prompt when using Gemini TTS")
    ap.add_argument("--voice-style", default="", help="Optional turn-level speech style (Gemini TTS, e.g. 'natural and expressive')")
    ap.add_argument("--voice-cache-file", default=None, help="JSON path caching designed Gemini voice IDs")
    ap.add_argument("--api-key", default=None, help="Gemini API key(s) for Gemini TTS")
    ap.add_argument("--env-file", default=None, help="Optional .env file for Gemini TTS")
    ap.add_argument("--multi-voice", action="store_true", help="Switch speaker voices automatically using roles/speakers JSON")
    ap.add_argument("--roles-file", default=None, help="Optional speaker role map JSON path")
    ap.add_argument("--speakers-file", default=None, help="Optional speakers.json metadata path from audio diarization")
    ap.add_argument("--speaker-voices", default="", help="JSON string or file overriding voice per speaker ID (e.g. '{\"S1\":\"Charon\",\"S2\":\"Puck\"}')")
    ap.add_argument("--male-voice", default="", help="Male voice override when --multi-voice is set")
    ap.add_argument("--female-voice", default="", help="Female voice override when --multi-voice is set")
    ap.add_argument("--rate", default="+5%", help="edge-tts base speaking rate, e.g. +0%%, +10%%")
    ap.add_argument("--max-speed", type=float, default=1.6, help="Max auto-fit speedup per cue")
    ap.add_argument("--tts-concurrency", type=int, default=4, help="Max parallel Edge-TTS requests")
    ap.add_argument("--separate-vocals", action="store_true", help="Strip original speech with demucs, preserving BGM/SFX")
    ap.add_argument("--stems-dir", default=None, help="Shared Demucs cache directory (default: <video_dir>/stems)")
    ap.add_argument("--bgm-volume", type=float, default=0.35, help="Background volume when --separate-vocals is used")
    ap.add_argument("--with-sub", action="store_true", help="Also burn Vietnamese ASS subtitles")
    ap.add_argument("--mask-mode", default="none", choices=["none", "blur", "box", "blur_always", "box_always"])
    ap.add_argument("--mask-box", default=None, help="Normalized x,y,w,h to mask source hardsubs")
    ap.add_argument("--mask-always", action="store_true", help="Apply mask across the entire video instead of only during SRT cues")
    ap.add_argument("--feather", type=int, default=-1, help="Blur edge feather radius in px (-1 = auto, 0 = sharp box)")
    ap.add_argument("--crf", type=int, default=20)
    ap.add_argument("--encoder", default="auto", choices=["auto", "nvenc", "libx264"], help="Video encoder when --with-sub is set")
    ap.add_argument("--intro", default=None, help="Intro video path or 'demo'")
    ap.add_argument("--outro", default=None, help="Outro video path or 'demo'")
    ap.add_argument("--bgm-file", default=None, help="Replacement background music file (replaces original audio/BGM under dub voice)")
    ap.add_argument("--clean-metadata", action="store_true", help="Strip upstream metadata tags before export")
    ap.add_argument("--meta-title", default="", help="Optional clean metadata title")
    ap.add_argument("--meta-author", default="", help="Optional clean metadata artist/channel")
    add_video_polish_args(ap)
    args = ap.parse_args()

    if args.tts_engine == "edge":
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

    roles_map = load_roles_map(srt_path, args.roles_file, args.speakers_file) if args.multi_voice else {}
    speakers_meta = load_speakers_meta(srt_path, args.speakers_file) if args.multi_voice else {}
    explicit_sp_voices = _parse_speaker_voice_spec(args.speaker_voices) if args.multi_voice else {}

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
    intro_path = resolve_bumper_path(args.intro, "intro") if not args.audio_only else None
    outro_path = resolve_bumper_path(args.outro, "outro") if not args.audio_only else None
    bgm_path = Path(args.bgm_file).resolve() if (args.bgm_file and Path(args.bgm_file).is_file()) else None
    meta_args = metadata_ffmpeg_args(args.clean_metadata, args.meta_title, args.meta_author)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            emit_progress(4, f"Đang tạo giọng đọc {len(entries)} câu...")
            if args.tts_engine in GEMINI_TTS_MODELS:
                tts_model = GEMINI_TTS_MODELS[args.tts_engine]
                g_keys = collect_gemini_keys(args.api_key, args.env_file)
                if not g_keys:
                    sys.exit("Chưa có GEMINI_API_KEY để chạy Gemini 3.8 TTS! Hãy nhập API Key hoặc nạp .env.")
                base_voice = args.voice if (args.voice and "Neural" not in args.voice) else "Kore"
                if (args.voice_prompt or "").strip():
                    emit_progress(3, "Đang tạo/nạp Voice Design tự do từ Gemini...")
                    cache_p = Path(args.voice_cache_file) if args.voice_cache_file else (srt_path.parent / ".gemini_voices.json")
                    base_voice, _ = create_or_get_gemini_voice(args.voice_prompt, tts_model, g_keys, cache_path=cache_p)
                m_voice = args.male_voice or "Charon"
                f_voice = args.female_voice or "Kore"
                sp_vmap, _ = build_speaker_voice_map(
                    roles_map, speakers_meta, args.tts_engine, base_voice, m_voice, f_voice, explicit_sp_voices
                )
                cue_voices = resolve_cue_voices(entries, base_voice, args.multi_voice, roles_map, m_voice, f_voice, sp_vmap)
                print(f"Synthesizing {len(entries)} cues with {tts_model} (base={base_voice}, multi_voice={bool(args.multi_voice and roles_map)})...", flush=True)
                mp3s = asyncio.run(
                    synth_cues_gemini(
                        entries,
                        tmp_dir,
                        cue_voices,
                        tts_model,
                        g_keys,
                        style=args.voice_style,
                        concurrency=args.tts_concurrency,
                    )
                )
            else:
                m_voice = args.male_voice or "vi-VN-NamMinhNeural"
                f_voice = args.female_voice or "vi-VN-HoaiMyNeural"
                sp_vmap, sp_pmap = build_speaker_voice_map(
                    roles_map, speakers_meta, args.tts_engine, args.voice, m_voice, f_voice, explicit_sp_voices
                )
                cue_voices = resolve_cue_voices(entries, args.voice, args.multi_voice, roles_map, m_voice, f_voice, sp_vmap)
                cue_pitches = resolve_cue_pitches(entries, args.multi_voice, roles_map, sp_pmap)
                print(f"Synthesizing {len(entries)} cues with {args.voice} (multi_voice={bool(args.multi_voice and roles_map)})...", flush=True)
                mp3s = asyncio.run(
                    synth_cues(
                        entries,
                        tmp_dir,
                        args.voice,
                        args.rate,
                        concurrency=args.tts_concurrency,
                        cue_voices=cue_voices,
                        cue_pitches=cue_pitches,
                    )
                )
            emit_progress(55 if args.audio_only else 45, "Đang ghép timeline giọng nói...")
            dub_wav = build_dub_track(entries, mp3s, dur_s, tmp_dir, args.max_speed)

            ff = ffmpeg_exe()
            if args.audio_only:
                emit_progress(78, f"Đang xuất file audio ({out.suffix.lower() or '.mp3'})...")
                ext = out.suffix.lower()
                ln_args = ["-af", "loudnorm=I=-14:TP=-1.5:LRA=11"] if args.loudnorm else []
                if ext == ".wav" and not ln_args:
                    shutil.copy2(str(dub_wav), str(tmp_out))
                elif ext == ".wav":
                    subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(dub_wav), *ln_args, "-ar", str(SAMPLE_RATE), "-ac", "1", "-c:a", "pcm_s16le", str(tmp_out)], check=True)
                elif ext == ".m4a":
                    subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(dub_wav), *ln_args, *meta_args, "-ac", "2", "-c:a", "aac", "-b:a", "192k", str(tmp_out)], check=True)
                else:
                    subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(dub_wav), *ln_args, *meta_args, "-ac", "2", "-c:a", "libmp3lame", "-b:a", "192k", str(tmp_out)], check=True)
                os.replace(str(tmp_out), str(out))
                emit_progress(100, "Xuất Audio Lồng Tiếng hoàn tất")
                print("Rendered dubbed audio:", out, flush=True)
                return

            assert video is not None
            cmd = [ff, "-y", "-loglevel", "error", "-i", str(video), "-i", str(dub_wav)]
            next_idx = 2
            if bgm_path:
                cmd += ["-stream_loop", "-1", "-i", str(bgm_path)]
                af = build_custom_bgm_filter(2, dur_s, args.bgm_volume, voice_pad="[1:a]", duck=True, out_pad="[aout]")
                next_idx = 3
            elif not has_audio:
                af = "[1:a]pan=stereo|c0=c0|c1=c0[aout]"
            elif args.separate_vocals:
                emit_progress(50, "Đang chuẩn bị nhạc nền (Demucs cache)...")
                stems_dir = Path(args.stems_dir) if args.stems_dir else None
                bgm = separate_bgm(video, stems_dir)
                cmd += ["-i", str(bgm)]
                af = f"[2:a]volume={args.bgm_volume}[bgm];[1:a]pan=stereo|c0=c0|c1=c0[vox];[bgm][vox]amix=inputs=2:duration=first:normalize=0[aout]"
                next_idx = 3
            else:
                af = (
                    "[1:a]pan=stereo|c0=c0|c1=c0,asplit=2[sc][vox];"
                    "[0:a][sc]sidechaincompress=threshold=0.02:ratio=6:attack=20:release=250[ducked];"
                    "[ducked][vox]amix=inputs=2:duration=first:normalize=0[aout]"
                )
            if args.loudnorm:
                af = apply_loudnorm_filter(af, has_audio=True)

            emit_progress(52, "Đang render video & trộn âm thanh...")
            main_fps = probe_fps(video)
            mask_vf = ""
            if args.with_sub:
                mask_vf = build_video_filter(
                    args.mask_mode,
                    args.mask_box,
                    width,
                    height,
                    "sub.ass",
                    entries=entries,
                    mask_always=args.mask_always,
                    feather_px=args.feather,
                    mask_dir=tmp_dir,
                    apply_ass=False,
                    out_pad="[vmask]",
                )
            vf, final_w, final_h = compose_video_polish_filter(
                video,
                width,
                height,
                dur_s,
                mask_filter=mask_vf,
                ass_filename="sub.ass" if args.with_sub else None,
                **polish_kwargs_from_args(args, overlay_dir=tmp_dir),
            )
            if args.with_sub:
                (tmp_dir / "sub.ass").write_text(build_ass(entries, final_w, final_h), encoding="utf-8")

            if intro_path or outro_path:
                main_v_pad = "[v]" if vf else "[0:v]"
                extra_in, concat_fc, out_v, out_a, total_dur_s = append_intro_outro_filter(
                    main_v_pad, "[aout]", final_w, final_h, main_fps, dur_s, intro_path, outro_path, next_idx
                )
                cmd += extra_in
                fc = ";".join(part for part in (vf, af, concat_fc) if part)
                cmd_prefix = [*cmd, "-filter_complex", fc, "-map", out_v, "-map", out_a]
                run_video_render_with_fallback(
                    cmd_prefix,
                    tmp_out,
                    total_dur_s,
                    cwd=tmp_dir,
                    pct_start=52,
                    pct_end=99,
                    label="Render Lồng Tiếng",
                    crf=args.crf,
                    encoder=args.encoder,
                    tail_args=[*meta_args, "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart"],
                    keyframe_sec=args.keyframe_sec,
                    fps=main_fps,
                )
            elif vf or args.keyframe_sec > 0:
                fc = f"{vf};{af}" if vf else af
                map_v = "[v]" if vf else "0:v"
                cmd_prefix = [*cmd, "-filter_complex", fc, "-map", map_v, "-map", "[aout]"]
                tail = [*meta_args, "-c:a", "aac", "-b:a", "192k", *([] if bgm_path else ["-shortest"]), "-movflags", "+faststart"]
                run_video_render_with_fallback(
                    cmd_prefix,
                    tmp_out,
                    dur_s,
                    cwd=tmp_dir,
                    pct_start=52,
                    pct_end=99,
                    label="Render Lồng Tiếng",
                    crf=args.crf,
                    encoder=args.encoder,
                    tail_args=tail,
                    keyframe_sec=args.keyframe_sec,
                    fps=main_fps,
                )
            else:
                tail = [*meta_args, "-c:a", "aac", "-b:a", "192k", *([] if bgm_path else ["-shortest"]), "-movflags", "+faststart", str(tmp_out)]
                cmd += ["-filter_complex", af, "-map", "0:v", "-map", "[aout]", "-c:v", "copy", *tail]
                run_ffmpeg_with_progress(cmd, dur_s, cwd=tmp_dir, pct_start=52, pct_end=99, label="Render Lồng Tiếng")
            os.replace(str(tmp_out), str(out))
    finally:
        if tmp_out.exists():
            tmp_out.unlink(missing_ok=True)

    emit_progress(100, "Xuất Lồng Tiếng MP4 hoàn tất")
    print("Rendered dubbed video:", out, flush=True)


if __name__ == "__main__":
    main()
