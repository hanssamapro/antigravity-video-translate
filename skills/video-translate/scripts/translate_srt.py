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
import math
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from common import SrtEntry, compute_cue_slot_ms, emit_progress, format_srt, parse_srt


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


def _clean_mapped_text(val: object) -> str:
    """Convert a JSON translation value into a clean string without turning None into 'None'."""
    if val is None:
        return ""
    if isinstance(val, str):
        return val.strip()
    return str(val).strip()


_ROLE_PREFIX_RE = re.compile(r"^\s*\[(M|F|Nam|Nữ)\]\s*", flags=re.IGNORECASE)


def _normalize_role(raw_role: object) -> str:
    r = str(raw_role or "").strip().lower()
    m_spk = re.fullmatch(r"s(\d+)", r)
    if m_spk:
        return f"S{int(m_spk.group(1))}"
    if r in ("m", "male", "nam", "man", "boy"):
        return "M"
    if r in ("f", "female", "nu", "nữ", "woman", "girl"):
        return "F"
    return ""


def _split_role_and_text(raw_val: object) -> tuple[str, str]:
    """Parse `{text, role}` dict, `[M]/[F] text` prefix, or plain string cleanly."""
    if isinstance(raw_val, dict):
        role = _normalize_role(raw_val.get("role") or raw_val.get("gender") or raw_val.get("speaker"))
        txt = _clean_mapped_text(raw_val.get("text") or raw_val.get("vi") or "")
        m = _ROLE_PREFIX_RE.match(txt)
        if m:
            if not role:
                role = _normalize_role(m.group(1))
            txt = txt[m.end() :].strip()
        return role, txt
    txt = _clean_mapped_text(raw_val)
    m = _ROLE_PREFIX_RE.match(txt)
    if m:
        return _normalize_role(m.group(1)), txt[m.end() :].strip()
    return "", txt


def gemini_call_with_pool(
    keys: list[str],
    initial_model: str,
    call_fn,
    fallback_model: str | None = "gemini-3.5-flash-lite",
    max_rounds: int = 3,
    start_idx: int = 0,
    on_wait_cb=None,
) -> tuple[object, int, str]:
    """Execute a Gemini API call across key pool with dead-key pruning, 404/free-tier fallback, and key rotation."""
    if not keys:
        raise RuntimeError("Chưa có GEMINI_API_KEY! Hãy nhập API Key hoặc nạp file .env.")
    dead_keys: set[str] = set()
    key_idx = start_idx % len(keys)
    active_model = initial_model
    last_err = ""

    for round_no in range(max_rounds):
        live_keys = [k for k in keys if k not in dead_keys]
        if not live_keys:
            break
        for _ in range(len(live_keys)):
            while keys[key_idx % len(keys)] in dead_keys:
                key_idx = (key_idx + 1) % len(keys)
            cur_key = keys[key_idx % len(keys)]
            key_label = f"Key #{(key_idx % len(keys)) + 1} ({mask_key(cur_key)})"
            try:
                res = call_fn(active_model, cur_key)
                key_idx = (key_idx + 1) % len(keys)
                return res, key_idx, active_model
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="replace")
                is_free_zero = exc.code == 429 and ("limit: 0" in err_body.lower() or "limit:0" in err_body.lower())
                if fallback_model and (exc.code == 404 or is_free_zero) and active_model != fallback_model:
                    reason = "404 không khả dụng" if exc.code == 404 else "gói Free bị limit: 0 (yêu cầu trả phí)"
                    print(f"Model '{active_model}' {reason}, tự chuyển sang '{fallback_model}'...", flush=True)
                    active_model = fallback_model
                    try:
                        res = call_fn(active_model, cur_key)
                        key_idx = (key_idx + 1) % len(keys)
                        return res, key_idx, active_model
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

        if round_no + 1 < max_rounds and any(k not in dead_keys for k in keys):
            if fallback_model and round_no + 1 == max_rounds - 1 and active_model != fallback_model:
                print(f"Model '{active_model}' quá tải/hết quota trên toàn bộ key -> chuyển sang '{fallback_model}'...", flush=True)
                active_model = fallback_model
            if on_wait_cb:
                on_wait_cb()
            time.sleep(3.0)

    raise RuntimeError(f"Tất cả Gemini API key đều thất bại/nghẽn. Chi tiết cuối: {last_err}")


def _extract_gemini_text(data: dict) -> str:
    """Extract non-thought text parts from a Gemini response, raising a clear error if blocked/empty."""
    cands = data.get("candidates") or []
    if not cands:
        block = (data.get("promptFeedback") or {}).get("blockReason")
        raise RuntimeError(f"Gemini không trả về candidates (blockReason={block or 'unknown'})")
    cand = cands[0] or {}
    parts = (cand.get("content") or {}).get("parts") or []
    texts = [p["text"] for p in parts if isinstance(p, dict) and not p.get("thought") and isinstance(p.get("text"), str)]
    joined = "\n".join(t for t in texts if t).strip()
    if not joined:
        finish = cand.get("finishReason") or "unknown"
        raise RuntimeError(f"Gemini trả về nội dung rỗng (finishReason={finish})")
    return joined


def _extract_json_mapping(raw: str) -> dict:
    txt = raw.strip()
    if txt.startswith("```"):
        txt = txt.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    try:
        obj = json.loads(txt)
    except json.JSONDecodeError:
        lbrace = txt.find("{")
        rbrace = txt.rfind("}")
        if lbrace != -1 and rbrace > lbrace:
            obj = json.loads(txt[lbrace : rbrace + 1])
        else:
            raise
    if not isinstance(obj, dict):
        raise ValueError("Expected JSON object mapping")
    return obj


def build_script_outline(entries: list[SrtEntry], max_lines: int = 600) -> str:
    """Build a representative full-script outline covering opening, middle, and ending."""
    if len(entries) <= max_lines:
        return "\n".join(f"[{e.index}] {e.text}" for e in entries)
    head_n = max_lines // 3
    tail_n = max_lines // 3
    mid_n = max_lines - head_n - tail_n
    head = entries[:head_n]
    tail = entries[-tail_n:]
    mid_pool = entries[head_n : len(entries) - tail_n]
    step = max(1.0, len(mid_pool) / max(1, mid_n))
    mid = [mid_pool[int(k * step)] for k in range(mid_n) if int(k * step) < len(mid_pool)]
    lines = [f"[{e.index}] {e.text}" for e in head]
    lines.append("... (phần giữa lược trích) ...")
    lines.extend(f"[{e.index}] {e.text}" for e in mid)
    lines.append("... (phần cuối) ...")
    lines.extend(f"[{e.index}] {e.text}" for e in tail)
    return "\n".join(lines)


def build_local_context(entries: list[SrtEntry], start_idx: int, end_idx: int, radius: int = 30) -> str:
    """Return raw lines immediately surrounding `[start_idx, end_idx)` for local dialogue continuity."""
    lo = max(0, start_idx - radius)
    hi = min(len(entries), end_idx + radius)
    return "\n".join(f"[{e.index}] {e.text}" for e in entries[lo:hi])


def format_translation_bible(bible: dict) -> str:
    """Format extracted glossary & pronoun lock into a concise pinned instruction block."""
    if not isinstance(bible, dict) or not bible:
        return ""
    parts: list[str] = ["BẢNG KHÓA NHẤT QUÁN TOÀN PHIM (BẮT BUỘC TUÂN THỦ GIỮA CÁC CỤM):"]
    if bible.get("genre_tone"):
        parts.append(f"- Thể loại & giọng điệu chung: {bible['genre_tone']}")
    pronouns = bible.get("pronoun_map")
    if isinstance(pronouns, list) and pronouns:
        parts.append("- Xưng hô cố định:\n  + " + "\n  + ".join(str(p) for p in pronouns[:20]))
    elif isinstance(pronouns, dict) and pronouns:
        parts.append("- Xưng hô cố định:\n  + " + "\n  + ".join(f"{k}: {v}" for k, v in list(pronouns.items())[:20]))
    glossary = bible.get("glossary")
    if isinstance(glossary, dict) and glossary:
        items = ", ".join(f'"{k}" -> "{v}"' for k, v in list(glossary.items())[:40])
        parts.append(f"- Thuật ngữ / tên riêng / tiếng lóng cố định: {items}")
    rules = bible.get("style_rules")
    if isinstance(rules, list) and rules:
        parts.append("- Quy tắc văn phong xuyên suốt: " + "; ".join(str(r) for r in rules[:8]))
    return "\n".join(parts) if len(parts) > 1 else ""


def count_vi_words(text: str) -> int:
    """Count spoken Vietnamese word/syllable tokens."""
    return len(re.findall(r"[^\W_]+", text or "", flags=re.UNICODE))


def estimate_vi_speech_ms(text: str, base_rate_pct: int = 5) -> float:
    """Estimate natural Vietnamese TTS duration (ms) for a cue."""
    words = count_vi_words(text)
    if words == 0:
        return 0.0
    pauses = text.count(",") * 70 + sum(text.count(ch) for ch in (".", "!", "?", ";", ":")) * 130
    rate_scale = max(0.5, 1.0 + base_rate_pct / 100.0)
    return (words * (263.0 / rate_scale)) + pauses


def max_vi_words_for_slot(slot_ms: float, max_speed_ratio: float = 1.25, base_rate_pct: int = 5) -> int:
    """Compute recommended max Vietnamese words to fit `slot_ms` within `max_speed_ratio`."""
    rate_scale = max(0.5, 1.0 + base_rate_pct / 100.0)
    budget_s = max(0.25, slot_ms / 1000.0)
    return max(2, int(math.floor(budget_s * 3.8 * rate_scale * max_speed_ratio)))


def build_translation_instructions(
    genre: str,
    custom_prompt: str | None = None,
    detect_roles: bool = False,
) -> str:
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
    ])
    if detect_roles:
        lines.append(
            "5. Trả về DUY NHẤT JSON object map từng key số thứ tự sang object "
            '{"text": "câu tiếng Việt sạch KHÔNG kèm nhãn", "role": "M" hoặc "F"} '
            "(M = giọng nam/kể chuyện nam, F = giọng nữ/kể chuyện nữ suy từ ngữ cảnh hội thoại)."
        )
    else:
        lines.append("5. Trả về DUY NHẤT một JSON object map chính xác key số thứ tự sang chuỗi tiếng Việt.")
    return "\n".join(lines)


def translate_gemini(
    entries: list[SrtEntry],
    model: str,
    genre: str,
    api_key: str | None = None,
    env_file: str | None = None,
    custom_prompt: str | None = None,
    batch_size: int = 0,
    duration_rewrite: bool = True,
    max_speed_ratio: float = 1.25,
    base_rate_pct: int = 5,
    detect_roles: bool = False,
    roles_out: dict[str, str] | None = None,
    speaker_hints: dict[str, str] | None = None,
) -> list[SrtEntry]:
    keys = collect_gemini_keys(api_key, env_file)
    if not keys:
        sys.exit("Chưa có GEMINI_API_KEY! Hãy nhập API Key hoặc nạp file .env trên Web UI.")

    print(f"Loaded {len(keys)} Gemini API key(s) for failover pool.", flush=True)
    chosen_model = (model or "gemini-3.5-flash-lite").strip()
    fallback_model = "gemini-3.5-flash-lite"

    # Auto batch sizing: keep short/medium SRTs (<= 180 cues) in a single call for 100% consistency,
    # and chunk longer SRTs at 120 cues with a pinned Global Translation Bible.
    eff_batch_size = batch_size if batch_size and batch_size > 0 else (len(entries) if len(entries) <= 180 else 120)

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
        return _extract_gemini_text(data)

    base_instruction = build_translation_instructions(genre, custom_prompt, detect_roles=detect_roles)
    key_idx = 0
    active_model = chosen_model

    def call_gemini_json(sys_inst: str, prompt_text: str, pct: int, temperature: float = 0.25) -> dict:
        nonlocal key_idx, active_model
        req_body = json.dumps({
            "systemInstruction": {"parts": [{"text": sys_inst}]},
            "contents": [{"role": "user", "parts": [{"text": prompt_text}]}],
            "generationConfig": {
                "temperature": temperature,
                "responseMimeType": "application/json",
            },
        }).encode("utf-8")

        try:
            raw_resp, key_idx, active_model = gemini_call_with_pool(
                keys,
                active_model,
                lambda m, k: call_gemini(m, k, req_body),
                fallback_model=fallback_model,
                max_rounds=3,
                start_idx=key_idx,
                on_wait_cb=lambda: emit_progress(pct, "Các key tạm nghẽn, đang chờ 3s rồi thử lại..."),
            )
        except RuntimeError as exc:
            sys.exit(str(exc))

        return _extract_json_mapping(str(raw_resp))

    # When splitting into multiple batches, extract a Global Translation Bible first so pronouns/terms stay locked
    bible_block = ""
    if len(entries) > eff_batch_size:
        emit_progress(6, f"Sub dài ({len(entries)} câu): đang phân tích toàn bộ để khóa xưng hô & thuật ngữ...")
        bible_sys = (
            "Bạn là đạo diễn lồng tiếng Việt. Hãy đọc kịch bản SRT bên dưới và lập BẢNG KHÓA NHẤT QUÁN "
            "để chia nhiều phần dịch không bị lệch xưng hô hay đổi thuật ngữ.\n"
            "Trả về DUY NHẤT một JSON object với các key:\n"
            '- "genre_tone": chuỗi ngắn mô tả thể loại và giọng điệu\n'
            '- "pronoun_map": danh sách cặp xưng hô cố định (vd: "Nam chính <-> Nữ chính: anh - em")\n'
            '- "glossary": object map các từ/tên riêng/tiếng lóng lặp lại sang bản dịch tiếng Việt cố định\n'
            '- "style_rules": danh sách 2-4 quy tắc ngắn cần giữ xuyên suốt'
        )
        if custom_prompt and custom_prompt.strip():
            bible_sys += f"\nYêu cầu riêng của người dùng (ưu tiên tuyệt đối): {custom_prompt.strip()}"
        try:
            bible_json = call_gemini_json(
                bible_sys,
                "Phân tích kịch bản sau để tạo bảng khóa nhất quán:\n" + build_script_outline(entries, max_lines=600),
                pct=6,
                temperature=0.15,
            )
            bible_block = format_translation_bible(bible_json)
            if bible_block:
                print(f"Locked Global Translation Bible across {len(entries)} cues.", flush=True)
        except Exception as exc:
            print(f"Global Bible extraction skipped ({exc}); continuing with sliding context.", flush=True)

    system_instruction = f"{base_instruction}\n\n{bible_block}" if bible_block else base_instruction

    def build_items_payload(chunk_entries: list[SrtEntry], start_idx: int) -> dict:
        items = {}
        for offset, e in enumerate(chunk_entries):
            slot_ms = compute_cue_slot_ms(entries, start_idx + offset)
            obj = {
                "sec": round(max(0.4, slot_ms / 1000.0), 2),
                "max_words": max_vi_words_for_slot(slot_ms, max_speed_ratio=max_speed_ratio, base_rate_pct=base_rate_pct),
                "text": e.text,
            }
            if speaker_hints and str(e.index) in speaker_hints:
                obj["speaker"] = speaker_hints[str(e.index)]
            items[str(e.index)] = obj
        return items

    def translate_chunk_with_recovery(
        chunk_entries: list[SrtEntry],
        start_idx: int,
        prev_ctx: list[dict[str, str]],
        pct: int,
    ) -> list[SrtEntry]:
        local_ctx = build_local_context(entries, start_idx, start_idx + len(chunk_entries), radius=30)
        items = build_items_payload(chunk_entries, start_idx)
        prompt_parts = [
            "Ngữ cảnh hội thoại quanh đoạn đang dịch (để nắm đúng mạch truyện & xưng hô):\n" + local_ctx
        ]
        if prev_ctx:
            prompt_parts.append(
                "Bản dịch 12 câu ngay trước đó (BẮT BUỘC nối đúng xưng hô và văn phong):\n"
                + json.dumps(prev_ctx[-12:], ensure_ascii=False)
            )
        prompt_parts.append(
            "Dịch các câu thoại sau sang tiếng Việt (giữ số tiếng <= max_words để khớp slot sec):\n"
            + json.dumps(items, ensure_ascii=False)
        )

        mapping: dict | None = None
        try:
            mapping = call_gemini_json(system_instruction, "\n\n".join(prompt_parts), pct=pct, temperature=0.25)
        except Exception as exc:
            if len(chunk_entries) > 20:
                print(f"Chunk [{start_idx + 1}..{start_idx + len(chunk_entries)}] JSON/output error ({exc}); splitting in half...", flush=True)
                mid = len(chunk_entries) // 2
                left = translate_chunk_with_recovery(chunk_entries[:mid], start_idx, prev_ctx, pct)
                next_ctx = prev_ctx + [{"src": c.text, "vi": v.text} for c, v in zip(chunk_entries[:mid][-12:], left[-12:])]
                right = translate_chunk_with_recovery(chunk_entries[mid:], start_idx + mid, next_ctx[-12:], pct)
                return left + right
            raise

        missing = [
            (offset, e)
            for offset, e in enumerate(chunk_entries)
            if str(e.index) not in mapping or not _split_role_and_text(mapping.get(str(e.index)))[1]
        ]
        if missing and len(missing) > max(3, len(chunk_entries) // 5) and len(chunk_entries) > 20:
            print(f"Chunk missed {len(missing)}/{len(chunk_entries)} keys; splitting in half...", flush=True)
            mid = len(chunk_entries) // 2
            left = translate_chunk_with_recovery(chunk_entries[:mid], start_idx, prev_ctx, pct)
            next_ctx = prev_ctx + [{"src": c.text, "vi": v.text} for c, v in zip(chunk_entries[:mid][-12:], left[-12:])]
            right = translate_chunk_with_recovery(chunk_entries[mid:], start_idx + mid, next_ctx[-12:], pct)
            return left + right

        if missing:
            miss_items = {}
            for offset, e in missing:
                slot_ms = compute_cue_slot_ms(entries, start_idx + offset)
                miss_items[str(e.index)] = {
                    "sec": round(max(0.4, slot_ms / 1000.0), 2),
                    "max_words": max_vi_words_for_slot(slot_ms, max_speed_ratio=max_speed_ratio, base_rate_pct=base_rate_pct),
                    "text": e.text,
                }
            try:
                miss_prompt = (
                    "Ngữ cảnh quanh đoạn bị sót:\n" + local_ctx + "\n\n"
                    "Bổ sung dịch nốt các key còn thiếu sang tiếng Việt:\n"
                    + json.dumps(miss_items, ensure_ascii=False)
                )
                extra_map = call_gemini_json(system_instruction, miss_prompt, pct=pct, temperature=0.25)
                if isinstance(extra_map, dict):
                    mapping.update(extra_map)
            except Exception as exc:
                print(f"Missing-key recovery warning: {exc}", flush=True)

        chunk_out: list[SrtEntry] = []
        for e in chunk_entries:
            role, vi = _split_role_and_text(mapping.get(str(e.index)))
            if roles_out is not None and role:
                roles_out[str(e.index)] = role
            chunk_out.append(SrtEntry(e.index, e.start_ms, e.end_ms, vi or e.text))
        return chunk_out

    out: list[SrtEntry] = []
    prev_context: list[dict[str, str]] = []

    for i in range(0, len(entries), eff_batch_size):
        chunk = entries[i : i + eff_batch_size]
        pct = int(10 + (i / max(1, len(entries))) * 76)
        emit_progress(pct, f"Đang dịch Gemini cụm {i + 1}–{min(len(entries), i + len(chunk))}/{len(entries)}...")
        chunk_out = translate_chunk_with_recovery(chunk, i, prev_context, pct)
        out.extend(chunk_out)
        prev_context = [{"src": c.text, "vi": v.text} for c, v in zip(chunk[-12:], chunk_out[-12:])]

    if duration_rewrite and out:
        over_indices: list[int] = []
        for idx, e in enumerate(out):
            slot_ms = compute_cue_slot_ms(out, idx)
            if count_vi_words(e.text) > 3 and estimate_vi_speech_ms(e.text, base_rate_pct) > slot_ms * max_speed_ratio:
                over_indices.append(idx)

        if over_indices:
            emit_progress(89, f"Đang rút gọn {len(over_indices)} câu quá dài cho khớp thời lượng...")
            rewrite_sys = (
                "Bạn là biên tập viên lồng tiếng Việt. Nhiệm vụ: rút gọn các câu dịch bị dài hơn thời lượng cho phép "
                "để đọc tự nhiên không bị tua nhanh.\n"
                "Quy tắc:\n"
                "1. Giữ nguyên ý chính, cảm xúc và đại từ xưng hô hiện có.\n"
                "2. Cắt bỏ từ thừa/lặp ý, chuyển sang khẩu ngữ ngắn gọn nhưng vẫn trôi chảy.\n"
                "3. Mỗi câu viết lại KHÔNG được vượt quá `target_max_words` tiếng.\n"
                "4. Trả về DUY NHẤT JSON object map key số thứ tự sang chuỗi tiếng Việt đã rút gọn."
            )
            if bible_block:
                rewrite_sys += "\n\n" + bible_block
            if custom_prompt and custom_prompt.strip():
                rewrite_sys += f"\nYêu cầu riêng cần giữ: {custom_prompt.strip()}"

            rewritten_count = 0
            for pos in range(0, len(over_indices), 40):
                batch_idxs = over_indices[pos : pos + 40]
                pct = min(97, 89 + int((pos / max(1, len(over_indices))) * 8))
                payload = {}
                for idx in batch_idxs:
                    slot_ms = compute_cue_slot_ms(out, idx)
                    payload[str(out[idx].index)] = {
                        "src": entries[idx].text,
                        "vi": out[idx].text,
                        "slot_sec": round(slot_ms / 1000.0, 2),
                        "target_max_words": max_vi_words_for_slot(
                            slot_ms,
                            max_speed_ratio=max(1.0, max_speed_ratio * 0.94),
                            base_rate_pct=base_rate_pct,
                        ),
                    }
                try:
                    rw_map = call_gemini_json(
                        rewrite_sys,
                        "Rút gọn các câu sau cho vừa khung thời lượng:\n" + json.dumps(payload, ensure_ascii=False),
                        pct=pct,
                        temperature=0.2,
                    )
                    for idx in batch_idxs:
                        cand = _clean_mapped_text(rw_map.get(str(out[idx].index)))
                        if cand and count_vi_words(cand) < count_vi_words(out[idx].text):
                            out[idx] = SrtEntry(out[idx].index, out[idx].start_ms, out[idx].end_ms, cand)
                            rewritten_count += 1
                except Exception as exc:
                    print(f"Duration-aware rewrite warning: {exc}", flush=True)
            print(f"Duration-aware rewrite: shortened {rewritten_count}/{len(over_indices)} over-budget cue(s).", flush=True)

    return out


def generate_post_info(
    entries: list[SrtEntry],
    model: str = "gemini-3.5-flash-lite",
    api_key: str | None = None,
    env_file: str | None = None,
    custom_prompt: str | None = None,
) -> dict:
    """Generate 3 viral Vietnamese titles, a concise description, and hashtags from SRT content."""
    keys = collect_gemini_keys(api_key, env_file)
    if not keys:
        raise RuntimeError("Chưa có GEMINI_API_KEY để tạo Title/Mô tả/Hashtag.")

    outline = build_script_outline(entries, max_lines=160)
    sys_inst = (
        "Bạn là biên tập viên nội dung mạng xã hội (YouTube, TikTok, Facebook Reels). "
        "Dựa trên nội dung phụ đề dưới đây, hãy viết bộ thông tin đăng bài hấp dẫn bằng tiếng Việt.\n"
        "Trả về DUY NHẤT JSON object với đúng 3 key:\n"
        '- "titles": mảng gồm đúng 3 gợi ý tiêu đề ngắn gọn, tò mò, không giật tít sai nội dung\n'
        '- "description": đoạn mô tả tóm tắt 2-4 câu tự nhiên\n'
        '- "hashtags": chuỗi 5-8 hashtag tiếng Việt/tiếng Anh phù hợp chủ đề (cách nhau dấu cách)'
    )
    if custom_prompt and custom_prompt.strip():
        sys_inst += f"\nBối cảnh / phong cách kênh: {custom_prompt.strip()}"

    req_body = json.dumps({
        "systemInstruction": {"parts": [{"text": sys_inst}]},
        "contents": [{"role": "user", "parts": [{"text": "Nội dung video:\n" + outline}]}],
        "generationConfig": {"temperature": 0.5, "responseMimeType": "application/json"},
    }).encode("utf-8")

    def _call(m: str, k: str) -> str:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{urllib.parse.quote(m)}:generateContent?key={urllib.parse.quote(k)}"
        req = urllib.request.Request(url, data=req_body, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=60) as resp:
            return _extract_gemini_text(json.loads(resp.read().decode("utf-8")))

    raw, _, _ = gemini_call_with_pool(keys, (model or "gemini-3.5-flash-lite").strip(), _call, fallback_model="gemini-3.5-flash-lite")
    obj = _extract_json_mapping(str(raw))
    titles = [str(t).strip() for t in (obj.get("titles") or []) if str(t).strip()][:5]
    desc = _clean_mapped_text(obj.get("description"))
    tags_raw = obj.get("hashtags")
    if isinstance(tags_raw, list):
        hashtags = " ".join(str(x).strip() for x in tags_raw if str(x).strip())
    else:
        hashtags = _clean_mapped_text(tags_raw)
    return {"titles": titles, "description": desc, "hashtags": hashtags}


def format_post_info_txt(info: dict) -> str:
    """Render structured post_info dict as ready-to-copy Vietnamese text."""
    lines = ["=== GỢI Ý TIÊU ĐỀ ==="]
    for i, t in enumerate(info.get("titles") or [], start=1):
        lines.append(f"{i}. {t}")
    lines.extend(["", "=== MÔ TẢ ===", info.get("description") or "", "", "=== HASHTAGS ===", info.get("hashtags") or ""])
    return "\n".join(lines).strip() + "\n"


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
    eff_batch_size = batch_size if batch_size and batch_size > 0 else (len(entries) if len(entries) <= 45 else 30)
    out: list[SrtEntry] = []
    prev_ctx: list[dict[str, str]] = []
    for i in range(0, len(entries), eff_batch_size):
        chunk = entries[i : i + eff_batch_size]
        pct = int(10 + (i / max(1, len(entries))) * 80)
        emit_progress(pct, f"Đang dịch LLM cụm {i + 1}–{min(len(entries), i + len(chunk))}/{len(entries)}...")
        local_ctx = build_local_context(entries, i, i + len(chunk), radius=20)
        payload = {str(e.index): e.text for e in chunk}
        ctx_parts = [instructions, f"Ngữ cảnh đoạn hội thoại:\n{local_ctx}"]
        if prev_ctx:
            ctx_parts.append("Bản dịch ngay trước đó (giữ nguyên xưng hô):\n" + json.dumps(prev_ctx[-10:], ensure_ascii=False))
        ctx_parts.append(f"Dịch cụm sau sang tiếng Việt:\n{json.dumps(payload, ensure_ascii=False)}")
        raw = _llm_chat(url, headers, model, "\n\n".join(ctx_parts)).strip()
        mapping = _extract_json_mapping(raw)
        chunk_out: list[SrtEntry] = []
        for e in chunk:
            vi = _clean_mapped_text(mapping.get(str(e.index))) or e.text
            chunk_out.append(SrtEntry(e.index, e.start_ms, e.end_ms, vi))
        out.extend(chunk_out)
        prev_ctx = [{"src": c.text, "vi": v.text} for c, v in zip(chunk[-10:], chunk_out[-10:])]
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
    ap.add_argument("--batch-size", type=int, default=0, help="Cues per request (0 = auto: 1-shot up to 180 cues, 120 with Global Bible above)")
    ap.add_argument("--no-duration-rewrite", action="store_true", help="Disable post-translation shortening for cues exceeding speaking budget")
    ap.add_argument("--max-speed-ratio", type=float, default=1.25, help="Target max TTS speed ratio before triggering duration rewrite")
    ap.add_argument("--base-rate-pct", type=int, default=5, help="Expected TTS base rate percent (e.g. 5 for +5%%)")
    ap.add_argument("--detect-roles", action="store_true", help="Detect speaker gender (M/F) per cue into <output>.roles.json")
    ap.add_argument("--speakers-file", default=None, help="Optional speakers.json from acoustic diarization to preserve real speaker turns")
    ap.add_argument("--post-info", action="store_true", help="Also generate post_info.txt (titles, description, hashtags)")
    ap.add_argument("--post-info-only", action="store_true", help="Only generate post_info.txt from input SRT and exit")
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

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    if args.post_info_only:
        info = generate_post_info(entries, args.model, args.api_key, args.env_file, args.custom_prompt)
        (out.parent / "post_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        (out.parent / "post_info.txt").write_text(format_post_info_txt(info), encoding="utf-8")
        print(f"Generated post_info.txt -> {out.parent / 'post_info.txt'}")
        return

    speaker_hints: dict[str, str] = {}
    has_audio_speakers = False
    sp_cand = Path(args.speakers_file) if args.speakers_file else (out.parent / "speakers.json")
    if not sp_cand.is_file():
        sp_cand = src_path.parent / "speakers.json"
    if sp_cand.is_file():
        try:
            sp_data = json.loads(sp_cand.read_text(encoding="utf-8"))
            sp_meta = sp_data.get("speakers") or {}
            sp_roles = sp_data.get("roles") or {}
            if sp_roles:
                has_audio_speakers = True
                for k_idx, sid in sp_roles.items():
                    meta_s = sp_meta.get(sid) or {}
                    g_lbl = "Nam" if meta_s.get("gender") == "M" else ("Nữ" if meta_s.get("gender") == "F" else "")
                    speaker_hints[str(k_idx)] = f"{sid} ({g_lbl})" if g_lbl else str(sid)
        except Exception:
            has_audio_speakers = False

    use_text_roles = bool(args.detect_roles and not has_audio_speakers)
    roles_map: dict[str, str] = {}
    if args.backend == "gemini":
        translated = translate_gemini(
            entries,
            args.model,
            args.genre,
            args.api_key,
            args.env_file,
            args.custom_prompt,
            batch_size=args.batch_size,
            duration_rewrite=not args.no_duration_rewrite,
            max_speed_ratio=args.max_speed_ratio,
            base_rate_pct=args.base_rate_pct,
            detect_roles=use_text_roles,
            roles_out=roles_map if use_text_roles else None,
            speaker_hints=speaker_hints or None,
        )
    elif args.backend == "google":
        translated = translate_google(entries, args.src, args.dest)
    else:
        translated = translate_llm(entries, args.backend, args.model, args.genre, args.base_url, args.custom_prompt, batch_size=args.batch_size)

    out.write_text(format_srt(translated), encoding="utf-8")
    if use_text_roles and roles_map:
        out.with_suffix(".roles.json").write_text(json.dumps(roles_map, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved {len(roles_map)} speaker role tags -> {out.with_suffix('.roles.json')}")
    has_any_roles = bool(roles_map) or out.with_suffix(".roles.json").is_file()
    if args.post_info:
        try:
            emit_progress(98, "Đang tạo Title, Mô tả & Hashtag...")
            info = generate_post_info(translated, args.model, args.api_key, args.env_file, args.custom_prompt)
            (out.parent / "post_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
            (out.parent / "post_info.txt").write_text(format_post_info_txt(info), encoding="utf-8")
        except Exception as exc:
            print(f"Post info warning: {exc}", flush=True)
    meta_path = out.parent / ".srt_meta.json"
    meta_path.write_text(
        json.dumps({
            "backend": args.backend,
            "model": args.model,
            "source_mtime": src_path.stat().st_mtime,
            "vi_mtime": out.stat().st_mtime,
            "has_roles": has_any_roles,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    emit_progress(100, f"Dịch hoàn tất {len(translated)} câu")
    print(f"Translated {len(translated)} cues -> {out}")


if __name__ == "__main__":
    main()
