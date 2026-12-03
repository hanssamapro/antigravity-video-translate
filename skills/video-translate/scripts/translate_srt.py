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
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from common import SrtEntry, emit_progress, format_srt, parse_srt


def mask_key(key: str) -> str:
    k = key.strip()
    if len(k) <= 10:
        return "***"
    return f"{k[:6]}...{k[-4:]}"


def parse_api_keys(raw_text: str) -> list[str]:
    """Extract unique Gemini API keys from .env, .txt, CSV, or JSON content."""
    text = (raw_text or "").strip().lstrip("\ufeff")
    if not text:
        return []

    found: list[str] = []
    seen: set[str] = set()

    def add_key(val: str) -> None:
        v = val.strip().strip('"').strip("'").strip()
        if not v or v.startswith("#"):
            return
        if v not in seen:
            seen.add(v)
            found.append(v)

    # Support JSON array / {"keys": [...]}
    if text.startswith("[") or text.startswith("{"):
        try:
            obj = json.loads(text)
            if isinstance(obj, list):
                for item in obj:
                    if isinstance(item, str):
                        add_key(item)
                return found
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if isinstance(v, list):
                        for item in v:
                            if isinstance(item, str):
                                add_key(item)
                    elif isinstance(v, str) and ("GEMINI" in k.upper() or "GOOGLE" in k.upper() or "KEY" in k.upper()):
                        for part in re.split(r"[,;\s]+", v):
                            add_key(part)
                if found:
                    return found
        except Exception:
            pass

    for line in text.splitlines():
        ln = line.strip()
        if not ln or ln.startswith("#"):
            continue
        if ln.lower().startswith("export "):
            ln = ln[7:].strip()
        if "=" in ln:
            var, val = ln.split("=", 1)
            var_u = var.strip().upper()
            # Strip inline comments if value isn't quoted
            val_s = val.strip()
            if val_s and val_s[0] in ('"', "'") and val_s.count(val_s[0]) >= 2:
                q = val_s[0]
                val_s = val_s[1 : val_s.index(q, 1)]
            elif " #" in val_s:
                val_s = val_s.split(" #", 1)[0].strip()
            if any(tok in var_u for tok in ("GEMINI", "GOOGLE_API", "API_KEY")):
                for part in re.split(r"[,;\s]+", val_s):
                    add_key(part)
            else:
                for m in re.findall(r"AIza[0-9A-Za-z_-]{20,}", val_s):
                    add_key(m)
        else:
            for part in re.split(r"[,;\s]+", ln):
                add_key(part)
    return found


def collect_gemini_keys(api_key: str | None = None, env_file: str | None = None) -> list[str]:
    """Collect unique Gemini keys from explicit arg, .env file, and environment."""
    keys: list[str] = []
    seen: set[str] = set()

    def extend(items: list[str]) -> None:
        for k in items:
            if k and k not in seen:
                seen.add(k)
                keys.append(k)

    if api_key:
        extend(parse_api_keys(api_key))
    if env_file and Path(env_file).is_file():
        extend(parse_api_keys(Path(env_file).read_text(encoding="utf-8", errors="replace")))

    for env_name in ("GEMINI_API_KEYS", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        if os.environ.get(env_name):
            extend(parse_api_keys(os.environ[env_name]))
    for env_name, env_val in sorted(os.environ.items()):
        up = env_name.upper()
        if (up.startswith("GEMINI_API_KEY") or up.startswith("GOOGLE_API_KEY")) and env_val:
            extend(parse_api_keys(env_val))
    return keys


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
    """Validate one or more Gemini API keys and return (any_ok, summary)."""
    ok, msg, _ = check_gemini_keys(collect_gemini_keys(api_key), model=model, timeout=timeout)
    return ok, msg


def check_gemini_keys(keys: list[str], model: str = "gemini-3.5-flash-lite", timeout: int = 8) -> tuple[bool, str, list[str]]:
    """Validate a list of Gemini API keys; returns (any_ok, message, valid_keys)."""
    if not keys:
        return False, "Chưa có Gemini API Key! Hãy dán key (AIza...) hoặc nạp file .env.", []
    chosen_model = (model or "gemini-3.5-flash-lite").strip()
    valid: list[str] = []
    errors: list[str] = []
    for k in keys:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{urllib.parse.quote(chosen_model)}?key={urllib.parse.quote(k)}"
        req = urllib.request.Request(url, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                json.loads(resp.read().decode("utf-8"))
            valid.append(k)
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            try:
                err_msg = json.loads(err_body).get("error", {}).get("message") or err_body[:160]
            except Exception:
                err_msg = err_body[:160]
            errors.append(f"{mask_key(k)}: HTTP {exc.code} ({err_msg})")
        except Exception as exc:
            errors.append(f"{mask_key(k)}: {exc}")

    if valid:
        summary = f"Gemini API OK: {len(valid)}/{len(keys)} key sẵn sàng"
        if errors:
            summary += f" (lỗi {len(errors)} key: {errors[0]})"
        return True, summary, valid
    return False, f"Tất cả {len(keys)} key đều lỗi — {errors[0]}", []


def _extract_json_mapping(raw: str) -> dict:
    txt = raw.strip()
    if txt.startswith("```"):
        txt = txt.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    return json.loads(txt)


def build_translation_instructions(genre: str, custom_prompt: str | None = None) -> str:
    g = (genre or "").strip()
    is_auto = not g or g.lower() == "auto"
    lines = [
        "Bạn là biên dịch viên phim và đạo diễn lồng tiếng Việt chuyên nghiệp.",
    ]
    if is_auto:
        lines.append(
            "Chế độ ngữ cảnh: TỰ ĐỘNG phân tích toàn bộ nội dung SRT gốc để xác định đúng chủ đề/thể loại "
            "(vd: giải thích kiến thức, review, hài, drama, cổ trang...), giọng điệu và mối quan hệ xưng hô tự nhiên nhất."
        )
    else:
        lines.append(f"Gợi ý văn phong / thể loại: {g}.")
    if custom_prompt and custom_prompt.strip():
        lines.append(f"Yêu cầu riêng của người dùng (ƯU TIÊN TUYỆT ĐỐI): {custom_prompt.strip()}")
    lines.extend([
        "Quy tắc bắt buộc:",
        "1. Đọc toàn bộ hội thoại/ngữ cảnh đã cung cấp trước khi dịch để hiểu mạch truyện, thuật ngữ chuyên ngành và giữ xưng hô nhất quán từ đầu đến cuối.",
        "2. Tuyệt đối KHÔNG dịch word-by-word máy móc. Chuyển ngữ tự nhiên, đúng nghĩa tiếng lóng/thành ngữ (vd: '戴帽子/戴绿帽' = 'cắm sừng', '男闺蜜' = 'bạn thân khác giới', '废物' = 'đồ vô dụng').",
        "3. Nếu một câu bị Whisper ngắt qua 2 dòng liên tiếp, hãy dựa vào mạch câu liền kề để dịch trọn nghĩa đúng ngữ pháp tiếng Việt rồi phân bổ hợp lý theo từng key.",
        "4. Độ dài câu dịch phải GỌN, tự nhiên theo khẩu ngữ và khớp với thời lượng `sec` (khoảng 3-4 âm tiết/giây) để đọc thuyết minh/lồng tiếng không bị quá nhanh.",
        "5. Trả về DUY NHẤT một JSON object map chính xác key số thứ tự sang chuỗi tiếng Việt.",
    ])
    return "\n".join(lines)


def translate_gemini(
    entries: list[SrtEntry],
    model: str,
    genre: str,
    api_key: str | None = None,
    env_file: str | None = None,
    custom_prompt: str | None = None,
    batch_size: int = 60,
) -> list[SrtEntry]:
    keys = collect_gemini_keys(api_key, env_file)
    if not keys:
        sys.exit("Chưa có GEMINI_API_KEY! Hãy nhập API Key hoặc nạp file .env trên Web UI.")

    print(f"Loaded {len(keys)} Gemini API key(s) for failover pool.", flush=True)
    chosen_model = (model or "gemini-3.5-flash-lite").strip()
    fallback_model = "gemini-3.5-flash-lite"

    def build_url(m: str, key: str) -> str:
        return f"https://generativelanguage.googleapis.com/v1beta/models/{urllib.parse.quote(m)}:generateContent?key={urllib.parse.quote(key)}"

    def call_gemini(m: str, key: str, body_bytes: bytes) -> str:
        req = urllib.request.Request(
            build_url(m, key),
            data=body_bytes,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["candidates"][0]["content"]["parts"][0]["text"]

    system_instruction = build_translation_instructions(genre, custom_prompt)
    # Full script outline (up to 160 lines) gives Gemini complete context from line 1
    full_outline = "\n".join(f"[{e.index}] {e.text}" for e in entries[:160])

    out: list[SrtEntry] = []
    prev_context: list[dict[str, str]] = []
    dead_keys: set[str] = set()
    key_idx = 0
    active_model = chosen_model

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
        prompt_parts = [
            "Toàn bộ nội dung SRT gốc (đọc trước để nắm đúng bối cảnh, chủ đề & xưng hô):\n" + full_outline
        ]
        if prev_context:
            prompt_parts.append("Bản dịch các câu ngay trước đó (để giữ đúng mạch xưng hô):\n" + json.dumps(prev_context, ensure_ascii=False))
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
        last_err = ""
        max_rounds = 2
        succeeded = False

        for round_no in range(max_rounds):
            live_keys = [k for k in keys if k not in dead_keys]
            if not live_keys:
                break
            for _ in range(len(live_keys)):
                # Advance to next non-dead key
                while keys[key_idx % len(keys)] in dead_keys:
                    key_idx = (key_idx + 1) % len(keys)
                cur_key = keys[key_idx % len(keys)]
                key_label = f"Key #{(key_idx % len(keys)) + 1} ({mask_key(cur_key)})"
                try:
                    raw_resp = call_gemini(active_model, cur_key, req_body)
                    succeeded = True
                    break
                except urllib.error.HTTPError as exc:
                    err_body = exc.read().decode("utf-8", errors="replace")
                    is_free_zero = exc.code == 429 and ("limit: 0" in err_body.lower() or "limit:0" in err_body.lower())
                    if (exc.code == 404 or is_free_zero) and active_model != fallback_model:
                        reason = "404 không khả dụng" if exc.code == 404 else "gói Free bị limit: 0 (yêu cầu trả phí)"
                        print(f"Model '{active_model}' {reason}, tự chuyển sang '{fallback_model}'...", flush=True)
                        active_model = fallback_model
                        try:
                            raw_resp = call_gemini(active_model, cur_key, req_body)
                            succeeded = True
                            break
                        except urllib.error.HTTPError as exc2:
                            exc = exc2
                            err_body = exc2.read().decode("utf-8", errors="replace")
                    last_err = f"{key_label} HTTP {exc.code}: {err_body[:240]}"
                    if exc.code in (400, 401, 403):
                        print(f"{key_label} không hợp lệ/bị khóa (HTTP {exc.code}) -> bỏ qua key này.", flush=True)
                        dead_keys.add(cur_key)
                    else:
                        print(f"{key_label} bị nghẽn/lỗi (HTTP {exc.code}) -> xoay sang key tiếp theo...", flush=True)
                    key_idx = (key_idx + 1) % len(keys)
                except Exception as exc:
                    last_err = f"{key_label}: {exc}"
                    print(f"{key_label} lỗi kết nối ({exc}) -> xoay sang key tiếp theo...", flush=True)
                    key_idx = (key_idx + 1) % len(keys)

            if succeeded:
                break
            if round_no + 1 < max_rounds and any(k not in dead_keys for k in keys):
                if active_model != fallback_model:
                    print(f"Model '{active_model}' quá tải/hết quota trên toàn bộ key -> chuyển sang '{fallback_model}'...", flush=True)
                    active_model = fallback_model
                emit_progress(pct, "Các key tạm nghẽn, đang chờ 3s rồi thử lại...")
                time.sleep(3.0)

        if not succeeded:
            sys.exit(f"Tất cả Gemini API key đều thất bại/nghẽn. Chi tiết cuối: {last_err}")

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
    custom_prompt: str | None = None,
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

    instructions = build_translation_instructions(genre, custom_prompt)
    full_outline = "\n".join(f"[{e.index}] {e.text}" for e in entries[:120])
    out: list[SrtEntry] = []
    for i in range(0, len(entries), batch_size):
        chunk = entries[i : i + batch_size]
        pct = int(10 + (i / max(1, len(entries))) * 80)
        emit_progress(pct, f"Đang dịch LLM cụm {i + 1}–{min(len(entries), i + len(chunk))}/{len(entries)}...")
        payload = {str(e.index): e.text for e in chunk}
        prompt = (
            f"{instructions}\n\n"
            f"Ngữ cảnh toàn bộ SRT gốc:\n{full_outline}\n\n"
            f"Dịch cụm sau sang tiếng Việt:\n{json.dumps(payload, ensure_ascii=False)}"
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
    ap.add_argument("--genre", default="auto", help="Style preset or 'auto' to infer context from source SRT")
    ap.add_argument("--custom-prompt", default="", help="Custom user prompt/instructions for translation style & context")
    ap.add_argument("--api-key", default=None, help="One or multiple comma-separated Gemini API keys")
    ap.add_argument("--env-file", default=None, help="Path to .env or .txt file containing Gemini API key(s)")
    ap.add_argument("--base-url", default=None, help="Custom OpenAI-compatible base URL")
    ap.add_argument("--check-only", action="store_true", help="Only verify Gemini API key(s) and exit")
    args = ap.parse_args()

    if args.check_only:
        ok, msg, _ = check_gemini_keys(collect_gemini_keys(args.api_key, args.env_file), args.model)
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
        translated = translate_gemini(entries, args.model, args.genre, args.api_key, args.env_file, args.custom_prompt)
    elif args.backend == "google":
        translated = translate_google(entries, args.src, args.dest)
    else:
        translated = translate_llm(entries, args.backend, args.model, args.genre, args.base_url, args.custom_prompt)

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
