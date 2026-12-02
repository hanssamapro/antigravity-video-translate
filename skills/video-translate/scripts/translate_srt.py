#!/usr/bin/env python3
"""Translate an SRT file while preserving exact indices and timestamps.

Backends:
  - google : 0-token translation via deep-translator (GoogleTranslator)
  - ollama : Local LLM via Ollama HTTP API (e.g. qwen2.5:7b)
  - openai : OpenAI-compatible HTTP API (uses OPENAI_API_KEY)
"""
import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

from common import SrtEntry, format_srt, parse_srt


def translate_google(entries: list[SrtEntry], src: str, dest: str, batch_size: int = 20) -> list[SrtEntry]:
    try:
        from deep_translator import GoogleTranslator
    except ImportError:
        sys.exit("deep-translator not installed. Run scripts/doctor.py first.")

    tr = GoogleTranslator(source=src, target=dest)
    out: list[SrtEntry] = []
    for i in range(0, len(entries), batch_size):
        chunk = entries[i : i + batch_size]
        texts = [e.text.replace("\n", " ") for e in chunk]
        translated = tr.translate_batch(texts)
        for e, t in zip(chunk, translated):
            out.append(SrtEntry(e.index, e.start_ms, e.end_ms, (t or e.text).strip()))
    return out


def _llm_chat(url: str, headers: dict[str, str], model: str, prompt: str) -> str:
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.3,
    }).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


def translate_llm(
    entries: list[SrtEntry],
    backend: str,
    model: str,
    genre: str,
    base_url: str | None,
    batch_size: int = 25,
) -> list[SrtEntry]:
    if backend == "ollama":
        url = (base_url or "http://127.0.0.1:11434/v1").rstrip("/") + "/chat/completions"
        headers = {"Content-Type": "application/json"}
    else:
        api_key = os.environ.get("OPENAI_API_KEY", "")
        if not api_key and not base_url:
            sys.exit("OPENAI_API_KEY is not set.")
        url = (base_url or "https://api.openai.com/v1").rstrip("/") + "/chat/completions"
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}

    out: list[SrtEntry] = []
    for i in range(0, len(entries), batch_size):
        chunk = entries[i : i + batch_size]
        payload = {str(e.index): e.text for e in chunk}
        prompt = (
            f"Translate these video subtitles into natural Vietnamese matching genre '{genre}'. "
            "Keep each line concise and punchy for subtitles/dubbing. "
            "Return ONLY a JSON object mapping the exact string keys to Vietnamese strings.\n\n"
            + json.dumps(payload, ensure_ascii=False)
        )
        raw = _llm_chat(url, headers, model, prompt).strip()
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        mapping = json.loads(raw)
        for e in chunk:
            vi = str(mapping.get(str(e.index), e.text)).strip()
            out.append(SrtEntry(e.index, e.start_ms, e.end_ms, vi))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Translate SRT subtitles preserving timestamps")
    ap.add_argument("srt", help="Input source SRT path")
    ap.add_argument("--output", default="work/vi.srt", help="Output translated SRT path")
    ap.add_argument("--backend", default="google", choices=["google", "ollama", "openai"])
    ap.add_argument("--src", default="zh-CN", help="Source language code for Google backend (e.g. zh-CN, en, auto)")
    ap.add_argument("--dest", default="vi", help="Target language code for Google backend")
    ap.add_argument("--model", default="qwen2.5:7b", help="Model name for ollama/openai backend")
    ap.add_argument("--genre", default="đời thường tự nhiên", help="Tone/genre hint for LLM backend")
    ap.add_argument("--base-url", default=None, help="Custom OpenAI-compatible base URL")
    args = ap.parse_args()

    src_path = Path(args.srt)
    entries = parse_srt(src_path.read_text(encoding="utf-8"))
    if not entries:
        sys.exit(f"No subtitle entries found in {src_path}")

    if args.backend == "google":
        translated = translate_google(entries, args.src, args.dest)
    else:
        translated = translate_llm(entries, args.backend, args.model, args.genre, args.base_url)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(format_srt(translated), encoding="utf-8")
    print(f"Translated {len(translated)} cues -> {out}")


if __name__ == "__main__":
    main()
