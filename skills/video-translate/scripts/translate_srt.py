#!/usr/bin/env python3
"""Translate an SRT file while preserving exact indices and timestamps.

Backends:
  - gemini : High-quality context-aware translation via Google Gemini API (GEMINI_API_KEY)
  - google : 0-token translation via Google Translate GTX endpoint
  - ollama : Local LLM via Ollama HTTP API (e.g. qwen2.5:7b)
  - openai : OpenAI-compatible HTTP API (uses OPENAI_API_KEY)
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from common import SrtEntry, emit_progress, format_srt, parse_srt


def _gtx_translate(text: str, src: str, dest: str, timeout: int = 12) -> str:
    q = urllib.parse.quote(text)
    sl = "auto" if not src or src == "auto" else src
    url = f"https://translate.googleapis.com/translate_a/single?client=gtx&sl={urllib.parse.quote(sl)}&tl={urllib.parse.quote(dest)}&dt=t&q={q}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return "".join(seg[0] for seg in (data[0] or []) if seg and seg[0]).strip()


def translate_google(entries: list[SrtEntry], src: str, dest: str, batch_size: int = 15) -> list[SrtEntry]:
    out: list[SrtEntry] = []

    def translate_single(text: str) -> str:
        for attempt in range(4):
            try:
                return _gtx_translate(text, src, dest) or text
            except Exception:
                time.sleep(1.0 * (attempt + 1))
        return text

    for i in range(0, len(entries), batch_size):
        chunk = entries[i : i + batch_size]
        pct = int(10 + (i / max(1, len(entries))) * 80)
        emit_progress(pct, f"Đang dịch Gemini cụm {i + 1}–{min(len(entries), i + len(chunk))}/{len(entries)}...")
        texts = [e.text.replace("\n", " ").strip() for e in chunk]
        joined = "\n".join(f"[{idx}] {t}" for idx, t in enumerate(texts))
        mapped: list[str] | None = None
        for attempt in range(3):
            try:
                raw = _gtx_translate(joined, src, dest)
                lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
                if len(lines) == len(texts):
                    cleaned = []
                    for ln in lines:
                        if ln.startswith("[") and "]" in ln[:8]:
                            ln = ln.split("]", 1)[1].strip()
                        cleaned.append(ln)
                    mapped = cleaned
                break
            except Exception:
                time.sleep(1.0 * (attempt + 1))

        if mapped is None:
            mapped = []
            for t in texts:
                time.sleep(0.25)
                mapped.append(translate_single(t))

        for e, t in zip(chunk, mapped):
            out.append(SrtEntry(e.index, e.start_ms, e.end_ms, (t or e.text).strip()))
        if i + batch_size < len(entries):
            time.sleep(0.25)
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


def check_gemini_key(api_key: str | None, model: str = "gemini-3.5-flash-lite", timeout: int = 8) -> tuple[bool, str]:
    """Validate Gemini API key & model availability using lightweight model metadata GET."""
    key = (api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    if not key:
        return False, "Chưa có Gemini API Key! Hãy dán key (AIza...) vào ô Gemini API Key."
    chosen_model = (model or "gemini-3.5-flash-lite").strip()
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{urllib.parse.quote(chosen_model)}?key={urllib.parse.quote(key)}"
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return True, f"Gemini API OK ({data.get('displayName') or chosen_model})"
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        try:
            err_msg = json.loads(err_body).get("error", {}).get("message") or err_body[:240]
        except Exception:
            err_msg = err_body[:240]
        return False, f"Gemini API từ chối (HTTP {exc.code}): {err_msg}"
    except Exception as exc:
        return False, f"Không kết nối được Gemini API: {exc}"


def _extract_json_mapping(raw: str) -> dict:
    txt = raw.strip()
    if txt.startswith("```"):
        txt = txt.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    return json.loads(txt)


def translate_gemini(
    entries: list[SrtEntry],
    model: str,
    genre: str,
    api_key: str | None = None,
    batch_size: int = 60,
) -> list[SrtEntry]:
    key = (api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    if not key:
        sys.exit("Chưa có GEMINI_API_KEY! Hãy nhập API Key trên Web UI hoặc truyền --api-key.")

    chosen_model = (model or "gemini-3.5-flash-lite").strip()
    fallback_model = "gemini-3.5-flash-lite"

    def build_url(m: str) -> str:
        return f"https://generativelanguage.googleapis.com/v1beta/models/{urllib.parse.quote(m)}:generateContent?key={urllib.parse.quote(key)}"

    system_instruction = (
        "Bạn là biên dịch viên phim và đạo diễn lồng tiếng Việt chuyên nghiệp.\n"
        f"Văn phong yêu cầu: {genre}.\n"
        "Quy tắc bắt buộc:\n"
        "1. Đọc toàn bộ hội thoại để hiểu rõ ngữ cảnh, mối quan hệ nhân vật, giữ xưng hô nhất quán xuyên suốt (vd: anh - em, tôi - cô, huynh - muội).\n"
        "2. Tuyệt đối KHÔNG dịch word-by-word máy móc. Phải chuyển ngữ tự nhiên, đúng nghĩa tiếng lóng/thành ngữ (vd: '戴帽子/戴绿帽' = 'cắm sừng', '男闺蜜' = 'bạn thân khác giới', '废物' = 'đồ vô dụng').\n"
        "3. Độ dài câu dịch phải GỌN, tự nhiên theo khẩu ngữ và khớp với thời lượng `sec` (khoảng 3-4 âm tiết/giây) để đọc thuyết minh/lồng tiếng không bị nói quá nhanh.\n"
        "4. Trả về DUY NHẤT một JSON object map chính xác key số thứ tự sang chuỗi tiếng Việt."
    )

    out: list[SrtEntry] = []
    prev_context: list[dict[str, str]] = []

    for i in range(0, len(entries), batch_size):
        chunk = entries[i : i + batch_size]
        pct = int(10 + (i / max(1, len(entries))) * 80)
        emit_progress(pct, f"Đang dịch Gemini cụm {i + 1}–{min(len(entries), i + len(chunk))}/{len(entries)}...")
        items = {
            str(e.index): {
                "sec": round(max(0.4, (e.end_ms - e.start_ms) / 1000.0), 2),
                "text": e.text,
            }
            for e in chunk
        }
        prompt_parts = []
        if prev_context:
            prompt_parts.append("Ngữ cảnh các câu ngay trước đó (để giữ đúng mạch xưng hô):\n" + json.dumps(prev_context, ensure_ascii=False))
        prompt_parts.append("Dịch các câu thoại sau sang tiếng Việt:\n" + json.dumps(items, ensure_ascii=False))

        req_body = json.dumps({
            "systemInstruction": {"parts": [{"text": system_instruction}]},
            "contents": [{"role": "user", "parts": [{"text": "\n\n".join(prompt_parts)}]}],
            "generationConfig": {
                "temperature": 0.25,
                "responseMimeType": "application/json",
            },
        }).encode("utf-8")

        raw_resp = ""
        active_model = chosen_model
        for attempt in range(3):
            try:
                req = urllib.request.Request(build_url(active_model), data=req_body, headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(req, timeout=120) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                raw_resp = data["candidates"][0]["content"]["parts"][0]["text"]
                break
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="replace")
                if exc.code == 404 and active_model != fallback_model:
                    print(f"Model '{active_model}' không khả dụng (404), tự động chuyển sang '{fallback_model}'...")
                    active_model = fallback_model
                    continue
                if exc.code in (429, 503) and attempt < 2:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                sys.exit(f"Gemini API lỗi HTTP {exc.code}: {err_body[:400]}")
            except Exception as exc:
                if attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                sys.exit(f"Lỗi kết nối Gemini API: {exc}")

        mapping = _extract_json_mapping(raw_resp)
        chunk_out: list[SrtEntry] = []
        for e in chunk:
            vi = str(mapping.get(str(e.index), e.text)).strip()
            entry = SrtEntry(e.index, e.start_ms, e.end_ms, vi)
            out.append(entry)
            chunk_out.append(entry)
        prev_context = [{"src": c.text, "vi": v.text} for c, v in zip(chunk[-5:], chunk_out[-5:])]
    return out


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
        pct = int(10 + (i / max(1, len(entries))) * 80)
        emit_progress(pct, f"Đang dịch Gemini cụm {i + 1}–{min(len(entries), i + len(chunk))}/{len(entries)}...")
        payload = {str(e.index): e.text for e in chunk}
        prompt = (
            f"Translate these video subtitles into natural Vietnamese matching genre '{genre}'. "
            "Keep each line concise and punchy for subtitles/dubbing. "
            "Return ONLY a JSON object mapping the exact string keys to Vietnamese strings.\n\n"
            + json.dumps(payload, ensure_ascii=False)
        )
        raw = _llm_chat(url, headers, model, prompt).strip()
        mapping = _extract_json_mapping(raw)
        for e in chunk:
            vi = str(mapping.get(str(e.index), e.text)).strip()
            out.append(SrtEntry(e.index, e.start_ms, e.end_ms, vi))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Translate SRT subtitles preserving timestamps")
    ap.add_argument("srt", nargs="?", help="Input source SRT path")
    ap.add_argument("--output", default="work/vi.srt", help="Output translated SRT path")
    ap.add_argument("--backend", default="gemini", choices=["gemini", "google", "ollama", "openai"])
    ap.add_argument("--src", default="zh-CN", help="Source language code for Google backend (e.g. zh-CN, en, auto)")
    ap.add_argument("--dest", default="vi", help="Target language code for Google backend")
    ap.add_argument("--model", default="gemini-3.5-flash-lite", help="Model name for gemini/ollama/openai backend")
    ap.add_argument("--genre", default="đời thường / ngôn tình / drama (xưng hô anh - em tự nhiên)", help="Tone/genre hint for AI translation")
    ap.add_argument("--api-key", default=None, help="API key for Gemini (or set GEMINI_API_KEY)")
    ap.add_argument("--base-url", default=None, help="Custom OpenAI-compatible base URL")
    ap.add_argument("--check-only", action="store_true", help="Only verify Gemini API key and exit")
    args = ap.parse_args()

    if args.check_only:
        ok, msg = check_gemini_key(args.api_key, args.model)
        print(msg)
        if not ok:
            sys.exit(1)
        return

    if not args.srt:
        sys.exit("Missing input SRT path.")

    src_path = Path(args.srt)
    entries = parse_srt(src_path.read_text(encoding="utf-8"))
    if not entries:
        sys.exit(f"No subtitle entries found in {src_path}")

    if args.backend == "gemini":
        translated = translate_gemini(entries, args.model, args.genre, args.api_key)
    elif args.backend == "google":
        translated = translate_google(entries, args.src, args.dest)
    else:
        translated = translate_llm(entries, args.backend, args.model, args.genre, args.base_url)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(format_srt(translated), encoding="utf-8")
    meta_path = out.parent / ".srt_meta.json"
    meta_path.write_text(
        json.dumps({
            "backend": args.backend,
            "model": args.model,
            "source_mtime": src_path.stat().st_mtime,
            "vi_mtime": out.stat().st_mtime,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Translated {len(translated)} cues -> {out}")


if __name__ == "__main__":
    main()
