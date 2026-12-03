#!/usr/bin/env python3
"""Lightweight zero-dependency local Web UI for video-translate (Python stdlib + HTML5)."""
import argparse
import http.server
import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
import urllib.parse
import webbrowser
from pathlib import Path

from common import SrtEntry, ffmpeg_exe, format_srt, parse_srt
from translate_srt import check_gemini_keys, collect_gemini_keys, mask_key, parse_api_keys

SCRIPTS_DIR = Path(__file__).resolve().parent
STATE_LOCK = threading.Lock()
JOB_STATE = {
    "running": False,
    "state": "idle",
    "job_name": "",
    "progress": 0,
    "stage_text": "Sẵn sàng",
    "started_at": 0.0,
    "elapsed_s": 0.0,
    "logs": [],
    "last_output": "",
    "last_output_ts": 0,
    "exit_code": None,
}
PROGRESS_RE = re.compile(r"^\[PROGRESS\s+(\d+)%\]\s*(.*)$")
GEMINI_CHECK_CACHE: dict[tuple[tuple[str, ...], str], tuple[float, bool, str]] = {}
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi"}
OUT_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".mp3", ".wav", ".m4a"}


def slugify_name(name: str) -> str:
    stem = Path(name).stem
    norm = unicodedata.normalize("NFKD", stem).replace("đ", "d").replace("Đ", "D")
    ascii_str = norm.encode("ascii", "ignore").decode("ascii").lower()
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_str).strip("-")
    return slug or f"video-{int(time.time())}"


def check_gemini_cached(keys: list[str], model: str) -> tuple[bool, str]:
    now = time.time()
    ck = (tuple(keys), model)
    cached = GEMINI_CHECK_CACHE.get(ck)
    if cached and (now - cached[0]) < 300:
        return cached[1], cached[2]
    ok, msg, _ = check_gemini_keys(keys, model)
    if ok:
        GEMINI_CHECK_CACHE[ck] = (now, ok, msg)
    return ok, msg


def append_log(line: str) -> None:
    with STATE_LOCK:
        JOB_STATE["logs"].append(line.rstrip("\r\n"))
        if len(JOB_STATE["logs"]) > 400:
            JOB_STATE["logs"] = JOB_STATE["logs"][-400:]


def run_job(
    cmd: list[str],
    output_path: str = "",
    extra_env: dict[str, str] | None = None,
    job_name: str = "Đang xử lý",
) -> None:
    with STATE_LOCK:
        if JOB_STATE["running"]:
            return
        JOB_STATE["running"] = True
        JOB_STATE["state"] = "running"
        JOB_STATE["job_name"] = job_name
        JOB_STATE["progress"] = 2
        JOB_STATE["stage_text"] = "Đang khởi chạy..."
        JOB_STATE["started_at"] = time.time()
        JOB_STATE["elapsed_s"] = 0.0
        JOB_STATE["logs"] = [f"$ {' '.join(cmd)}"]
        JOB_STATE["exit_code"] = None

    def worker() -> None:
        code = -1
        try:
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            env["PYTHONIOENCODING"] = "utf-8"
            env["PYTHONUTF8"] = "1"
            if extra_env:
                env.update(extra_env)
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                stripped = line.strip()
                m = PROGRESS_RE.match(stripped)
                if m:
                    pct = max(0, min(100, int(m.group(1))))
                    txt = m.group(2).strip()
                    with STATE_LOCK:
                        JOB_STATE["progress"] = pct
                        if txt:
                            JOB_STATE["stage_text"] = txt
                    continue
                append_log(line)
            code = proc.wait()
        except Exception as exc:
            append_log(f"ERROR: {exc}")
        finally:
            with STATE_LOCK:
                JOB_STATE["running"] = False
                JOB_STATE["exit_code"] = code
                JOB_STATE["elapsed_s"] = round(max(0.0, time.time() - float(JOB_STATE["started_at"] or time.time())), 1)
                if code == 0:
                    JOB_STATE["state"] = "done"
                    JOB_STATE["progress"] = 100
                    JOB_STATE["stage_text"] = f"{job_name}: Hoàn thành ✓"
                    if output_path:
                        JOB_STATE["last_output"] = output_path
                        JOB_STATE["last_output_ts"] = time.time()
                else:
                    JOB_STATE["state"] = "error"
                    JOB_STATE["stage_text"] = f"{job_name}: Lỗi (code {code}) — Xem Nhật ký bên dưới ✗"

    threading.Thread(target=worker, daemon=True).start()


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Video Translate Studio — VietSub &amp; Lồng Tiếng</title>
<style>
  :root {
    --bg: #0b1120;
    --panel: #131c2e;
    --subpanel: #0f172a;
    --border: #243247;
    --border-soft: rgba(148, 163, 184, 0.14);
    --text: #e2e8f0;
    --muted: #94a3b8;
    --comment: #7dd3fc;
    --accent: #38bdf8;
    --primary: #0284c7;
    --primary-hover: #0ea5e9;
    --ok: #16a34a;
    --ok-hover: #22c55e;
    --purple: #7c3aed;
    --purple-hover: #8b5cf6;
  }
  * { box-sizing: border-box; font-family: 'Inter', system-ui, -apple-system, Segoe UI, Roboto, sans-serif; }
  body { margin: 0; background: radial-gradient(circle at top, #132038 0%, var(--bg) 55%); color: var(--text); padding: 16px 20px 24px; min-height: 100vh; }
  .app { max-width: 1440px; margin: 0 auto; display: flex; flex-direction: column; gap: 14px; }

  /* Header */
  .topbar { display: flex; justify-content: space-between; align-items: flex-end; gap: 14px; flex-wrap: wrap; padding: 2px 2px 4px; }
  .brand h1 { margin: 0; font-size: 20px; font-weight: 700; letter-spacing: -0.01em; color: #f8fafc; display: flex; align-items: center; gap: 10px; }
  .comment { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 11.5px; color: #7c93b0; line-height: 1.45; margin-top: 5px; }
  .comment strong, .comment code { color: #a5b4fc; font-weight: 500; }

  /* Progress */
  .progress-card { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 11px 16px; box-shadow: 0 6px 20px rgba(2, 6, 23, 0.35); }
  .progress-card.running { border-color: rgba(56, 189, 248, 0.55); }
  .progress-card.done { border-color: rgba(34, 197, 94, 0.55); }
  .progress-card.error { border-color: rgba(239, 68, 68, 0.7); background: rgba(127, 29, 29, 0.22); }
  .progress-head { display: flex; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 8px; font-size: 13px; font-weight: 600; flex-wrap: wrap; }
  .progress-left { display: flex; align-items: center; gap: 9px; }
  .status-dot { width: 9px; height: 9px; border-radius: 50%; background: #64748b; display: inline-block; flex-shrink: 0; }
  .progress-card.running .status-dot { background: #38bdf8; box-shadow: 0 0 0 4px rgba(56, 189, 248, 0.25); animation: pulse 1.2s infinite; }
  .progress-card.done .status-dot { background: #22c55e; }
  .progress-card.error .status-dot { background: #ef4444; }
  @keyframes pulse { 0% { opacity: 1; } 50% { opacity: 0.4; } 100% { opacity: 1; } }
  .progress-track { width: 100%; height: 8px; background: #020617; border: 1px solid var(--border); border-radius: 999px; overflow: hidden; }
  .progress-fill { height: 100%; width: 0%; background: linear-gradient(90deg, #0284c7, #38bdf8); transition: width 0.3s ease; border-radius: 999px; }
  .progress-card.done .progress-fill { background: linear-gradient(90deg, #16a34a, #4ade80); }
  .progress-card.error .progress-fill { background: #ef4444; }

  /* Symmetric 2-column workspace */
  .grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; align-items: stretch; }
  .col { display: flex; flex-direction: column; gap: 16px; min-width: 0; }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 15px 16px; box-shadow: 0 8px 24px rgba(2, 6, 23, 0.32); display: flex; flex-direction: column; gap: 11px; }
  .card.grow { flex: 1; }
  .card-head { display: flex; justify-content: space-between; align-items: center; gap: 10px; padding-bottom: 8px; border-bottom: 1px solid var(--border-soft); }
  .card-title { margin: 0; font-size: 14.5px; font-weight: 700; color: #f1f5f9; display: flex; align-items: center; gap: 8px; }
  .step-tag { font-family: ui-monospace, monospace; font-size: 11px; font-weight: 700; padding: 2px 7px; border-radius: 6px; background: rgba(56, 189, 248, 0.14); color: var(--accent); border: 1px solid rgba(56, 189, 248, 0.28); }
  .subbox { background: var(--subpanel); border: 1px solid var(--border-soft); border-radius: 9px; padding: 11px 12px; display: flex; flex-direction: column; gap: 9px; }
  .subbox-title { font-size: 12px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: var(--accent); }

  /* Form controls */
  .row { display: flex; gap: 8px; flex-wrap: wrap; align-items: flex-end; }
  .form-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 9px; align-items: end; }
  .form-3 { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 9px; align-items: end; }
  .form-4 { display: grid; grid-template-columns: 95px 1fr 1.15fr auto; gap: 8px; align-items: end; }
  label { font-size: 11.5px; font-weight: 500; color: var(--muted); display: flex; flex-direction: column; gap: 4px; min-width: 0; }
  label.inline-check { flex-direction: row; align-items: center; gap: 7px; font-size: 12.5px; color: var(--text); background: var(--subpanel); border: 1px solid var(--border); border-radius: 7px; padding: 0 11px; height: 35px; cursor: pointer; }
  label.inline-check input { width: auto; height: auto; margin: 0; accent-color: var(--accent); }
  input, select, textarea { width: 100%; background: #09101f; color: var(--text); border: 1px solid var(--border); border-radius: 7px; padding: 0 10px; font-size: 12.5px; outline: none; transition: border-color 0.15s ease; }
  input:not([type="checkbox"]):not([type="file"]), select { height: 35px; }
  input:focus, select:focus, textarea:focus { border-color: var(--accent); }
  textarea { padding: 8px 10px; resize: vertical; line-height: 1.45; min-height: 58px; }
  input[type="file"] { padding: 4px 8px; height: 35px; font-size: 12px; color: var(--muted); cursor: pointer; }
  input[type="file"]::file-selector-button { background: #263449; color: #e2e8f0; border: none; border-radius: 5px; padding: 4px 10px; margin-right: 10px; font-size: 12px; font-weight: 600; cursor: pointer; }
  input[type="file"]::file-selector-button:hover { background: #334155; }

  /* Buttons & Pills */
  button { height: 35px; background: var(--primary); color: #fff; border: none; border-radius: 7px; padding: 0 13px; font-size: 12.5px; font-weight: 600; cursor: pointer; white-space: nowrap; transition: background 0.15s ease, transform 0.05s ease; }
  button:hover { background: var(--primary-hover); }
  button:active { transform: translateY(1px); }
  button.secondary { background: #263449; color: #e2e8f0; }
  button.secondary:hover { background: #334155; }
  button.danger { background: #991b1b; }
  button.danger:hover { background: #b91c1c; }
  button.success { background: var(--ok); }
  button.success:hover { background: var(--ok-hover); }
  button.accent-purple { background: var(--purple); }
  button.accent-purple:hover { background: var(--purple-hover); }
  button:disabled { opacity: 0.5; cursor: not-allowed; }
  .pill { font-size: 11px; font-weight: 600; padding: 3px 9px; border-radius: 999px; background: #09101f; color: var(--muted); border: 1px solid var(--border); white-space: nowrap; max-width: 240px; overflow: hidden; text-overflow: ellipsis; }

  /* Canvas & Preview */
  .canvas-stage { background: #020617; border: 1px solid var(--border); border-radius: 9px; padding: 6px; display: flex; justify-content: center; align-items: center; min-height: 210px; }
  .canvas-wrap { position: relative; display: inline-block; max-width: 100%; border-radius: 6px; overflow: hidden; }
  #frameCanvas { display: block; max-width: 100%; max-height: 245px; cursor: crosshair; }
  video { width: 100%; max-height: 215px; border-radius: 8px; background: #020617; border: 1px solid var(--border); }

  /* Subtitle table */
  .srt-scroll { flex: 1; min-height: 255px; max-height: 365px; overflow-y: auto; border: 1px solid var(--border); border-radius: 8px; background: #09101f; }
  .srt-table { width: 100%; border-collapse: collapse; font-size: 12px; }
  .srt-table thead th { position: sticky; top: 0; background: #131c2e; z-index: 1; color: var(--muted); font-weight: 600; }
  .srt-table th, .srt-table td { border-bottom: 1px solid var(--border-soft); padding: 6px 8px; text-align: left; vertical-align: middle; }
  .srt-table td:first-child { font-family: ui-monospace, monospace; font-size: 11px; color: var(--muted); white-space: nowrap; }
  .srt-table input { width: 100%; height: 30px; font-size: 12px; padding: 0 8px; background: #0f172a; }

  /* Logs */
  pre#logs { background: #020617; color: #cbd5e1; border: 1px solid var(--border); padding: 10px 12px; border-radius: 8px; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 11.5px; line-height: 1.45; height: 145px; overflow-y: auto; margin: 0; white-space: pre-wrap; }

  /* Custom scrollbars */
  .srt-scroll::-webkit-scrollbar, pre#logs::-webkit-scrollbar { width: 7px; height: 7px; }
  .srt-scroll::-webkit-scrollbar-thumb, pre#logs::-webkit-scrollbar-thumb { background: #334155; border-radius: 999px; }

  @media (max-width: 1024px) {
    .grid { grid-template-columns: 1fr; }
    .form-4, .form-3, .form-2 { grid-template-columns: 1fr; }
  }
</style>
</head>
<body>
<div class="app">
  <div class="topbar">
    <div class="brand">
      <h1>Video Translate Studio <span class="pill" id="statusPill">Sẵn sàng</span></h1>
      <div class="comment">// Mỗi video được lưu trong một thư mục riêng — chuyển đổi qua lại thoải mái, không lo mất hay đè dữ liệu cũ.</div>
    </div>
    <div class="pill">01 Nguồn &amp; Che chữ → 02 Tách &amp; Dịch → 03 Sửa Sub → 04 Xuất Video/Audio</div>
  </div>

  <div id="progressCard" class="progress-card">
    <div class="progress-head">
      <div class="progress-left">
        <span class="status-dot"></span>
        <span id="progressTitle">Chưa có tác vụ nào đang chạy</span>
      </div>
      <div style="display:flex;align-items:center;gap:8px;">
        <span id="progressTimer" class="pill">00:00</span>
        <span id="progressPct" class="pill">0%</span>
      </div>
    </div>
    <div class="progress-track">
      <div id="progressFill" class="progress-fill"></div>
    </div>
  </div>

  <div class="grid">
    <!-- CỘT TRÁI: ĐẦU VÀO & DỊCH AI -->
    <div class="col">
      <div class="card">
        <div class="card-head">
          <h2 class="card-title"><span class="step-tag">01</span> Video nguồn &amp; Khoanh vùng che chữ gốc</h2>
          <span class="pill" id="videoPathPill">Chưa có video</span>
        </div>

        <div class="row">
          <label style="flex:1;min-width:190px;">Video đang chọn trong workspace
            <select id="projectSelect" onchange="switchProject()"></select>
          </label>
          <button class="danger" type="button" onclick="deleteCurrentProject()">Xóa thư mục</button>
        </div>

        <div class="row">
          <label style="flex:1;min-width:210px;">Tải lên video mới (.mp4, .mkv, .mov...)
            <input type="file" id="fileInput" accept="video/*" />
          </label>
          <button data-job-btn="1" onclick="uploadVideo()">Tải video lên</button>
        </div>

        <div class="canvas-stage">
          <div class="canvas-wrap">
            <canvas id="frameCanvas" width="640" height="360"></canvas>
          </div>
        </div>

        <div class="form-4">
          <label>Giây mẫu
            <input type="number" id="frameTime" value="2.0" step="0.5" min="0" />
          </label>
          <label>Kiểu che chữ gốc
            <select id="maskMode">
              <option value="none">Không che</option>
              <option value="blur" selected>Làm mờ nền (Blur)</option>
              <option value="box">Phủ hộp tối (Box)</option>
            </select>
          </label>
          <label>Vùng che (x, y, w, h)
            <input type="text" id="maskBox" value="0.05,0.75,0.90,0.14" />
          </label>
          <button class="secondary" onclick="loadFrame()">Lấy ảnh</button>
        </div>
        <div class="comment">// Mẹo: Kéo chuột trực tiếp lên khung hình ở trên để chọn đúng vị trí chữ gốc cần che trước khi xuất video.</div>
      </div>

      <div class="card grow">
        <div class="card-head">
          <h2 class="card-title"><span class="step-tag">02</span> Tách thoại &amp; Dịch sang tiếng Việt</h2>
        </div>

        <div class="subbox">
          <div class="subbox-title">A. Tách thoại từ âm thanh video (Whisper)</div>
          <div class="form-3">
            <label>Ngôn ngữ nói gốc
              <select id="srcLang">
                <option value="zh" selected>Tiếng Trung (zh)</option>
                <option value="en">Tiếng Anh (en)</option>
                <option value="ja">Tiếng Nhật (ja)</option>
                <option value="ko">Tiếng Hàn (ko)</option>
                <option value="">Tự nhận diện</option>
              </select>
            </label>
            <label>Độ chính xác model
              <select id="whisperModel">
                <option value="tiny">tiny · Rất nhanh</option>
                <option value="small" selected>small · Cân bằng</option>
                <option value="medium">medium · Chuẩn cao</option>
                <option value="large-v3">large-v3 · Cần GPU</option>
              </select>
            </label>
            <label>Phần cứng chạy
              <select id="device">
                <option value="auto" selected>Tự chọn (auto)</option>
                <option value="cpu">CPU</option>
                <option value="cuda">GPU NVIDIA (cuda)</option>
              </select>
            </label>
          </div>
          <div class="row" style="justify-content:space-between;align-items:center;">
            <div class="comment" style="margin-top:0;flex:1;">// Tách thoại chạy offline trên máy để tạo file gốc <code>source.srt</code>, hoàn toàn không tốn quota API.</div>
            <button data-job-btn="1" onclick="runTranscribe()">Tách thoại ngay</button>
          </div>
        </div>

        <div class="subbox" style="flex:1;">
          <div class="subbox-title">B. Dịch phụ đề sang tiếng Việt (AI theo ngữ cảnh)</div>
          <div class="form-2">
            <label>Công cụ dịch
              <select id="trBackend" onchange="toggleTranslateFields()">
                <option value="gemini" selected>Gemini AI · Hiểu ngữ cảnh tốt nhất</option>
                <option value="google">Google Dịch · Nhanh, miễn phí</option>
                <option value="ollama">Ollama Local · AI chạy offline</option>
              </select>
            </label>
            <label id="geminiModelWrap">Model Gemini
              <select id="geminiModel">
                <option value="gemini-3.5-flash-lite" selected>gemini-3.5-flash-lite · Nhanh, ổn định (Khuyên dùng)</option>
                <option value="gemini-3.5-flash">gemini-3.5-flash · Cân bằng</option>
                <option value="gemini-3.8-flash">gemini-3.8-flash · Thế hệ mới</option>
                <option value="gemini-3.1-flash-lite">gemini-3.1-flash-lite · Dự phòng nhẹ</option>
                <option value="gemini-pro-latest">gemini-pro-latest · Cần Key trả phí (tự hạ nếu Free lỗi)</option>
              </select>
            </label>
            <label id="ollamaModelWrap" style="display:none;">Tên model Ollama
              <input type="text" id="ollamaModel" value="qwen2.5:7b" />
            </label>
          </div>

          <div class="row">
            <label id="geminiKeyWrap" style="flex:1;min-width:190px;">Gemini API Key (hoặc nhiều key cách nhau dấu phẩy)
              <input type="password" id="geminiKey" placeholder="Dán AIza... hoặc bấm Nạp file .env" />
            </label>
            <input type="file" id="envFileInput" accept=".env,.txt,.json" style="display:none;" onchange="uploadEnvFile()" />
            <button id="uploadEnvBtn" class="secondary" type="button" onclick="document.getElementById('envFileInput').click()">Nạp file .env</button>
            <button id="checkGeminiBtn" class="secondary" type="button" onclick="checkGeminiApi()">Kiểm tra Key</button>
            <span id="apiCheckStatus" class="pill" style="display:none;margin-bottom:6px;"></span>
          </div>
          <div id="geminiHint" class="comment" style="margin-top:-2px;">// Hỗ trợ nạp file <code>.env</code> chứa nhiều key cùng lúc — key nào chạm giới hạn hệ thống sẽ tự xoay sang key tiếp theo.</div>

          <div class="row">
            <label id="genreWrap" style="flex:1;min-width:220px;">Văn phong gợi ý (tùy chọn thêm)
              <select id="trGenre">
                <option value="auto" selected>Tự động phân tích theo ngữ cảnh SRT gốc (Khuyên dùng)</option>
                <option value="đời thường / ngôn tình / drama tình cảm (xưng hô anh - em, tôi - cô tự nhiên)">Drama / Ngôn tình (anh - em)</option>
                <option value="tu tiên / cổ trang (huynh - muội, tại hạ - các hạ, sư phụ - đồ nhi)">Tu tiên / Cổ trang (huynh - muội)</option>
                <option value="công sở / đời thường hài hước, bắt trend TikTok tự nhiên">Hài hước / Đời thường</option>
                <option value="thú cưng nhân hóa hài hước (con sen - trẫm - tui)">Thú cưng nhân hóa</option>
                <option value="kinh dị / tâm linh, câu ngắn dứt khoát lạnh gáy">Kinh dị / Tâm linh</option>
                <option value="review / thuyết minh kiến thức mạch lạc, nhấn hook">Review / Thuyết minh kiến thức</option>
              </select>
            </label>
            <button class="secondary" type="button" onclick="loadSrts()">Tải lại SRT</button>
            <button data-job-btn="1" type="button" onclick="runTranslate()">Dịch phụ đề</button>
          </div>

          <div id="customPromptWrap">
            <label>Prompt ngữ cảnh / yêu cầu dịch riêng (ưu tiên cao nhất)
              <textarea id="customPrompt" rows="2" placeholder="VD: Video hướng dẫn luật cờ vây, xưng hô tôi/bạn, giữ thuật ngữ chuẩn (khí, mắt, cướp); hoặc nhân vật A gọi B là sư tỷ, văn phong tự nhiên..."></textarea>
            </label>
            <div class="comment">// AI luôn đọc toàn bộ <code>source.srt</code> trước để giữ đúng mạch truyện &amp; xưng hô. Để trống ô này nếu muốn AI tự chọn văn phong hoàn toàn.</div>
          </div>
        </div>
      </div>
    </div>

    <!-- CỘT PHẢI: SỬA PHỤ ĐỀ, XUẤT FILE & KẾT QUẢ -->
    <div class="col">
      <div class="card grow">
        <div class="card-head">
          <h2 class="card-title"><span class="step-tag">03</span> Biên tập phụ đề trực tiếp (vi.srt)</h2>
          <div style="display:flex;gap:8px;align-items:center;">
            <a id="srtDownload" href="#" style="display:none;font-size:12px;color:#38bdf8;font-weight:600;text-decoration:none;">⬇ Tải vi.srt</a>
            <button class="secondary" onclick="saveViSrt()">Lưu chỉnh sửa</button>
          </div>
        </div>
        <div class="comment" style="margin-top:-2px;">// Sửa trực tiếp câu tiếng Việt ở cột bên phải rồi bấm <strong>Lưu chỉnh sửa</strong> trước khi xuất Video hoặc Audio lồng tiếng.</div>
        <div class="srt-scroll">
          <table class="srt-table">
            <thead><tr><th style="width:128px">Mốc thời gian</th><th style="width:42%">Thoại gốc (source.srt)</th><th>Bản dịch tiếng Việt (vi.srt)</th></tr></thead>
            <tbody id="srtBody"></tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <div class="card-head">
          <h2 class="card-title"><span class="step-tag">04</span> Xuất thành phẩm &amp; Xem trước kết quả</h2>
        </div>

        <div class="subbox">
          <div class="form-2">
            <label>Giọng đọc AI (Edge-TTS)
              <select id="voice">
                <option value="vi-VN-NamMinhNeural" selected>Nam Minh · Giọng Nam rõ ràng</option>
                <option value="vi-VN-HoaiMyNeural">Hoài My · Giọng Nữ truyền cảm</option>
              </select>
            </label>
            <label>Tốc độ đọc cơ bản
              <input type="text" id="voiceRate" value="+5%" />
            </label>
          </div>
          <div class="row">
            <label class="inline-check" style="flex:1;"><input type="checkbox" id="sepVocals" /> Giữ nhạc nền gốc (tách lời bằng Demucs)</label>
            <label class="inline-check" style="flex:1;"><input type="checkbox" id="withSub" checked /> Gắn kèm phụ đề VietSub vào video</label>
          </div>
          <div class="form-3">
            <button class="success" data-job-btn="1" onclick="runRenderSub()">Xuất Video VietSub</button>
            <button class="success" data-job-btn="1" onclick="runDub()">Xuất Video Lồng Tiếng</button>
            <button class="accent-purple" data-job-btn="1" onclick="runDubAudio()">Chỉ Xuất Audio (.mp3)</button>
          </div>
          <div class="comment">// Mẹo hậu kỳ: Chọn <strong>Chỉ Xuất Audio (.mp3)</strong> nếu bạn muốn lấy file giọng đọc sạch về tự ghép nhạc &amp; chỉnh sửa trong CapCut.</div>
        </div>

        <video id="outVideo" controls></video>
        <audio id="outAudio" controls style="width:100%;display:none;"></audio>
        <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;">
          <span id="outLink" style="font-size:12px;color:var(--muted);"></span>
          <a id="outDownload" href="#" style="display:none;font-size:12.5px;color:#38bdf8;font-weight:700;text-decoration:none;">⬇ Tải file thành phẩm về máy</a>
        </div>
      </div>

      <div class="card">
        <div class="card-head">
          <h2 class="card-title"><span class="step-tag">LOG</span> Nhật ký xử lý trực tiếp</h2>
          <span class="comment" style="margin-top:0;">// Theo dõi tiến trình Whisper, xoay API key &amp; FFmpeg tại đây</span>
        </div>
        <pre id="logs">Chưa có tác vụ nào.</pre>
      </div>
    </div>
  </div>
</div>

<script>
let frameImg = new Image();
let dragging = false, startPt = null, curRect = null;
let activeProject = '';
const canvas = document.getElementById('frameCanvas');
const ctx = canvas.getContext('2d');

function parseBox() {
  const parts = document.getElementById('maskBox').value.split(',').map(Number);
  return parts.length === 4 && parts.every(n => !isNaN(n)) ? parts : [0.05, 0.75, 0.9, 0.14];
}

function redrawFrame() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (frameImg.complete && frameImg.naturalWidth) {
    ctx.drawImage(frameImg, 0, 0, canvas.width, canvas.height);
  }
  const [nx, ny, nw, nh] = curRect || parseBox();
  ctx.strokeStyle = '#38bdf8';
  ctx.lineWidth = 2;
  ctx.fillStyle = 'rgba(56,189,248,0.22)';
  ctx.fillRect(nx * canvas.width, ny * canvas.height, nw * canvas.width, nh * canvas.height);
  ctx.strokeRect(nx * canvas.width, ny * canvas.height, nw * canvas.width, nh * canvas.height);
}

canvas.addEventListener('mousedown', e => {
  const r = canvas.getBoundingClientRect();
  dragging = true;
  startPt = [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height];
});
canvas.addEventListener('mousemove', e => {
  if (!dragging) return;
  const r = canvas.getBoundingClientRect();
  const px = Math.max(0, Math.min(1, (e.clientX - r.left) / r.width));
  const py = Math.max(0, Math.min(1, (e.clientY - r.top) / r.height));
  curRect = [Math.min(startPt[0], px), Math.min(startPt[1], py), Math.abs(px - startPt[0]), Math.abs(py - startPt[1])];
  redrawFrame();
});
window.addEventListener('mouseup', () => {
  if (!dragging) return;
  dragging = false;
  if (curRect && curRect[2] > 0.02 && curRect[3] > 0.02) {
    document.getElementById('maskBox').value = curRect.map(v => v.toFixed(2)).join(',');
  }
  curRect = null;
  redrawFrame();
});

async function uploadVideo() {
  const f = document.getElementById('fileInput').files[0];
  if (!f) return alert('Hãy chọn file video trước.');
  const res = await fetch('/api/upload', { method: 'POST', headers: { 'X-Filename': encodeURIComponent(f.name) }, body: f });
  const data = await res.json();
  activeProject = data.project || '';
  document.getElementById('fileInput').value = '';
  syncProjectsDropdown(data.projects || [], activeProject);
  document.getElementById('videoPathPill').textContent = data.video || 'Chưa có video';
  loadFrame();
  loadSrts();
  clearOutputPlayer();
}

function syncProjectsDropdown(projects, cur) {
  const sel = document.getElementById('projectSelect');
  const prevSig = [...sel.options].map(o => o.value + ':' + o.textContent).join('|');
  const nextSig = projects.map(p => p.slug + ':' + p.label).join('|');
  if (prevSig !== nextSig) {
    sel.innerHTML = '';
    if (!projects.length) {
      const opt = document.createElement('option');
      opt.value = '';
      opt.textContent = '(Chưa có video)';
      sel.appendChild(opt);
    } else {
      for (const p of projects) {
        const opt = document.createElement('option');
        opt.value = p.slug;
        opt.textContent = p.label;
        sel.appendChild(opt);
      }
    }
  }
  if (cur && [...sel.options].some(o => o.value === cur)) {
    sel.value = cur;
  }
}

async function switchProject() {
  const slug = document.getElementById('projectSelect').value;
  if (!slug) return;
  const data = await postJson('/api/select_project', { project: slug });
  if (data.ok) {
    activeProject = data.project;
    document.getElementById('videoPathPill').textContent = data.video || 'Chưa có video';
    lastOut = '';
    clearOutputPlayer();
    loadFrame();
    loadSrts();
  }
}

async function deleteCurrentProject() {
  const slug = document.getElementById('projectSelect').value;
  if (!slug) return;
  if (!confirm('Xóa toàn bộ thư mục video "' + slug + '" và file đã xuất bên trong?')) return;
  const data = await postJson('/api/delete_project', { project: slug });
  if (data.ok) {
    activeProject = data.project || '';
    syncProjectsDropdown(data.projects || [], activeProject);
    document.getElementById('videoPathPill').textContent = data.video || 'Chưa có video';
    lastOut = '';
    clearOutputPlayer();
    if (activeProject) loadFrame(); else ctx.clearRect(0, 0, canvas.width, canvas.height);
    loadSrts();
  }
}

function clearOutputPlayer() {
  const vidEl = document.getElementById('outVideo');
  const audEl = document.getElementById('outAudio');
  vidEl.pause(); vidEl.removeAttribute('src'); vidEl.style.display = 'block';
  audEl.pause(); audEl.removeAttribute('src'); audEl.style.display = 'none';
  document.getElementById('outDownload').style.display = 'none';
  document.getElementById('outLink').textContent = '';
}

async function loadFrame() {
  if (!activeProject) return;
  const t = document.getElementById('frameTime').value || '2.0';
  frameImg.onload = () => {
    const scale = Math.min(1, 640 / frameImg.naturalWidth, 360 / frameImg.naturalHeight);
    canvas.width = Math.round(frameImg.naturalWidth * scale);
    canvas.height = Math.round(frameImg.naturalHeight * scale);
    redrawFrame();
  };
  frameImg.src = '/api/frame?t=' + encodeURIComponent(t) + '&p=' + encodeURIComponent(activeProject) + '&_=' + Date.now();
}

async function postJson(url, body) {
  const r = await fetch(url, { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(body) });
  const data = await r.json();
  if (!r.ok || data.error) {
    alert(data.error || ('Lỗi HTTP ' + r.status));
  }
  return data;
}

function runTranscribe() {
  postJson('/api/transcribe', {
    lang: document.getElementById('srcLang').value,
    model: document.getElementById('whisperModel').value,
    device: document.getElementById('device').value
  });
}

function toggleTranslateFields() {
  const b = document.getElementById('trBackend').value;
  document.getElementById('geminiModelWrap').style.display = b === 'gemini' ? '' : 'none';
  document.getElementById('geminiKeyWrap').style.display = b === 'gemini' ? '' : 'none';
  document.getElementById('uploadEnvBtn').style.display = b === 'gemini' ? '' : 'none';
  document.getElementById('checkGeminiBtn').style.display = b === 'gemini' ? '' : 'none';
  document.getElementById('geminiHint').style.display = b === 'gemini' ? '' : 'none';
  document.getElementById('ollamaModelWrap').style.display = b === 'ollama' ? '' : 'none';
  const showCtx = (b === 'gemini' || b === 'ollama');
  document.getElementById('genreWrap').style.display = showCtx ? '' : 'none';
  document.getElementById('customPromptWrap').style.display = showCtx ? '' : 'none';
}

async function uploadEnvFile() {
  const input = document.getElementById('envFileInput');
  const f = input.files[0];
  if (!f) return;
  const text = await f.text();
  const pill = document.getElementById('apiCheckStatus');
  pill.style.display = 'inline-block';
  pill.style.color = '';
  pill.textContent = 'Đang nạp ' + f.name + '...';
  try {
    const r = await fetch('/api/upload_env', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        filename: f.name,
        content: text,
        model: document.getElementById('geminiModel').value
      })
    });
    const data = await r.json();
    pill.textContent = data.ok ? (data.summary || (data.count + ' keys OK ✓')) : (data.error || 'Lỗi nạp file');
    pill.style.color = data.ok ? '#4ade80' : '#f87171';
    if (data.ok) {
      document.getElementById('geminiKey').value = '';
      document.getElementById('geminiKey').placeholder = 'Đã nạp ' + data.count + ' key từ ' + f.name;
    } else {
      alert(data.error || 'Không tìm thấy Gemini API key nào trong file.');
    }
  } finally {
    input.value = '';
  }
}

async function checkGeminiApi() {
  const pill = document.getElementById('apiCheckStatus');
  pill.style.display = 'inline-block';
  pill.textContent = 'Đang kiểm tra...';
  const r = await fetch('/api/check_gemini', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      model: document.getElementById('geminiModel').value,
      apiKey: document.getElementById('geminiKey').value.trim()
    })
  });
  const data = await r.json();
  pill.textContent = data.ok ? (data.short || 'API OK ✓') : 'Lỗi Key ✗';
  pill.style.color = data.ok ? '#4ade80' : '#f87171';
  if (!data.ok) alert(data.error || data.message || 'API Key không hợp lệ');
}

function runTranslate() {
  const b = document.getElementById('trBackend').value;
  const model = b === 'gemini'
    ? document.getElementById('geminiModel').value
    : document.getElementById('ollamaModel').value;
  postJson('/api/translate', {
    backend: b,
    model,
    genre: document.getElementById('trGenre').value,
    customPrompt: document.getElementById('customPrompt').value.trim(),
    apiKey: document.getElementById('geminiKey').value.trim(),
    src: document.getElementById('srcLang').value || 'auto'
  });
}

function runRenderSub() {
  postJson('/api/render_sub', {
    backend: document.getElementById('trBackend').value,
    model: document.getElementById('geminiModel').value,
    apiKey: document.getElementById('geminiKey').value.trim(),
    maskMode: document.getElementById('maskMode').value,
    maskBox: document.getElementById('maskBox').value
  });
}

function runDub() {
  postJson('/api/dub', {
    backend: document.getElementById('trBackend').value,
    model: document.getElementById('geminiModel').value,
    apiKey: document.getElementById('geminiKey').value.trim(),
    voice: document.getElementById('voice').value,
    rate: document.getElementById('voiceRate').value,
    separateVocals: document.getElementById('sepVocals').checked,
    withSub: document.getElementById('withSub').checked,
    maskMode: document.getElementById('maskMode').value,
    maskBox: document.getElementById('maskBox').value
  });
}

function runDubAudio() {
  postJson('/api/dub_audio', {
    backend: document.getElementById('trBackend').value,
    model: document.getElementById('geminiModel').value,
    apiKey: document.getElementById('geminiKey').value.trim(),
    voice: document.getElementById('voice').value,
    rate: document.getElementById('voiceRate').value
  });
}

async function loadSrts() {
  const res = await fetch('/api/srt');
  const data = await res.json();
  const tbody = document.getElementById('srtBody');
  tbody.innerHTML = '';
  const maxLen = Math.max(data.source.length, data.vi.length);
  for (let i = 0; i < maxLen; i++) {
    const s = data.source[i] || data.vi[i];
    const v = data.vi[i] || s;
    const tr = document.createElement('tr');
    tr.dataset.start = v.start_ms;
    tr.dataset.end = v.end_ms;
    tr.innerHTML = `<td>${v.time_label}</td><td>${(s.text||'').replace(/</g,'&lt;')}</td><td><input type="text" value="${(v.text||'').replace(/"/g,'&quot;')}" /></td>`;
    tbody.appendChild(tr);
  }
  const srtDl = document.getElementById('srtDownload');
  if (data.vi.length && activeProject) {
    srtDl.href = '/media/' + encodeURIComponent(activeProject + '/vi.srt') + '?download=1';
    srtDl.style.display = 'inline-block';
  } else {
    srtDl.style.display = 'none';
  }
}

async function saveViSrt() {
  const rows = [...document.querySelectorAll('#srtBody tr')].map((tr, i) => ({
    index: i + 1,
    start_ms: Number(tr.dataset.start),
    end_ms: Number(tr.dataset.end),
    text: tr.querySelector('input').value
  }));
  await postJson('/api/save_srt', { entries: rows });
  alert('Đã lưu vi.srt');
}

function fmtDuration(sec) {
  const s = Math.max(0, Math.floor(sec || 0));
  const mm = String(Math.floor(s / 60)).padStart(2, '0');
  const ss = String(s % 60).padStart(2, '0');
  return mm + ':' + ss;
}

let lastOut = '';
let wasRunning = false;
let keyInitialized = false;
setInterval(async () => {
  try {
    const res = await fetch('/api/status');
    const st = await res.json();
    const state = st.state || (st.running ? 'running' : 'idle');
    const card = document.getElementById('progressCard');
    card.className = 'progress-card ' + (state !== 'idle' ? state : '');

    const pill = document.getElementById('statusPill');
    if (state === 'running') {
      pill.textContent = 'Đang chạy... ' + (st.progress || 0) + '%';
      pill.style.color = '#38bdf8';
    } else if (state === 'done') {
      pill.textContent = 'Hoàn thành ✓';
      pill.style.color = '#4ade80';
    } else if (state === 'error') {
      pill.textContent = 'Lỗi ✗';
      pill.style.color = '#f87171';
    } else {
      pill.textContent = 'Sẵn sàng';
      pill.style.color = '';
    }

    const titleEl = document.getElementById('progressTitle');
    if (state === 'running') {
      titleEl.textContent = (st.job_name ? st.job_name + ' — ' : '') + (st.stage_text || 'Đang xử lý...');
    } else if (state === 'done' || state === 'error') {
      titleEl.textContent = st.stage_text || (state === 'done' ? 'Hoàn thành ✓' : 'Lỗi ✗');
    } else {
      titleEl.textContent = 'Sẵn sàng — chọn bước muốn chạy bên dưới';
    }

    const pct = Math.max(0, Math.min(100, Number(st.progress || 0)));
    document.getElementById('progressFill').style.width = pct + '%';
    document.getElementById('progressPct').textContent = pct + '%';
    document.getElementById('progressTimer').textContent = fmtDuration(st.elapsed_s || 0);

    document.querySelectorAll('button[data-job-btn]').forEach(btn => {
      btn.disabled = Boolean(st.running);
    });

    const logsEl = document.getElementById('logs');
    const prevLogs = logsEl.textContent;
    const nextLogs = st.logs.join('\n') || 'Chưa có tác vụ nào.';
    if (prevLogs !== nextLogs) {
      logsEl.textContent = nextLogs;
      logsEl.scrollTop = logsEl.scrollHeight;
    }

    if (!keyInitialized) {
      keyInitialized = true;
      if (st.gemini_key_count > 0) {
        document.getElementById('geminiKey').placeholder = 'Đã nạp ' + st.gemini_key_count + ' key (để trống = dùng lại)';
        const pillApi = document.getElementById('apiCheckStatus');
        pillApi.style.display = 'inline-block';
        pillApi.style.color = '#38bdf8';
        pillApi.textContent = st.gemini_key_count + ' key sẵn sàng';
      }
    }

    syncProjectsDropdown(st.projects || [], st.project || '');
    if (st.project && st.project !== activeProject) {
      activeProject = st.project;
      document.getElementById('videoPathPill').textContent = st.video || st.project;
      loadFrame();
      loadSrts();
    } else if (!st.project && activeProject) {
      activeProject = '';
      document.getElementById('videoPathPill').textContent = 'Chưa có video';
    }

    if (wasRunning && !st.running && st.exit_code === 0) {
      loadSrts();
    }
    wasRunning = Boolean(st.running);
    if (st.last_output && !st.running) {
      const outKey = st.last_output + '|' + (st.last_output_ts || 0);
      if (outKey !== lastOut) {
        lastOut = outKey;
        const mediaUrl = '/media/' + encodeURIComponent(st.last_output) + '?_=' + Date.now();
        const isAudio = /\.(mp3|wav|m4a)$/i.test(st.last_output);
        const vidEl = document.getElementById('outVideo');
        const audEl = document.getElementById('outAudio');
        const dlEl = document.getElementById('outDownload');
        if (isAudio) {
          vidEl.pause();
          vidEl.style.display = 'none';
          audEl.style.display = 'block';
          audEl.src = mediaUrl;
        } else {
          audEl.pause();
          audEl.style.display = 'none';
          vidEl.style.display = 'block';
          vidEl.src = mediaUrl;
        }
        dlEl.href = '/media/' + encodeURIComponent(st.last_output) + '?download=1';
        dlEl.style.display = 'inline-block';
        document.getElementById('outLink').textContent = 'File đã xuất: ' + st.last_output;
      }
    }
  } catch {}
}, 900);
try {
  const savedGenre = localStorage.getItem('vt_tr_genre');
  if (savedGenre && Array.from(document.getElementById('trGenre').options).some(o => o.value === savedGenre)) {
    document.getElementById('trGenre').value = savedGenre;
  }
  const savedPrompt = localStorage.getItem('vt_custom_prompt');
  if (savedPrompt !== null) document.getElementById('customPrompt').value = savedPrompt;
  document.getElementById('trGenre').addEventListener('change', e => localStorage.setItem('vt_tr_genre', e.target.value));
  document.getElementById('customPrompt').addEventListener('input', e => localStorage.setItem('vt_custom_prompt', e.target.value));
} catch {}
toggleTranslateFields();
</script>
</body>
</html>
"""


def make_handler(workdir: Path):
    workdir.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(tempfile.gettempdir()) / "video-translate-ui"
    temp_dir.mkdir(parents=True, exist_ok=True)

    def find_project_video(pdir: Path) -> Path | None:
        vids = [p for p in pdir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS and p.stem == "source"]
        if vids:
            return vids[0]
        vids = [
            p for p in pdir.iterdir()
            if p.is_file() and p.suffix.lower() in VIDEO_EXTS and p.stem not in ("vietsub", "dubbed")
        ]
        return max(vids, key=lambda p: p.stat().st_mtime) if vids else None

    def list_projects() -> list[dict]:
        items: list[tuple[float, dict]] = []
        for d in workdir.iterdir():
            if not d.is_dir() or d.name.startswith(".") or d.name in ("work", "output", "temp"):
                continue
            vid = find_project_video(d)
            if not vid and not (d / "vi.srt").exists() and not (d / "source.srt").exists():
                continue
            meta_p = d / ".project.json"
            label = d.name
            if meta_p.exists():
                try:
                    label = json.loads(meta_p.read_text(encoding="utf-8-sig")).get("name") or d.name
                except Exception:
                    pass
            mtime = vid.stat().st_mtime if vid else d.stat().st_mtime
            items.append((mtime, {"slug": d.name, "label": f"{label} ({d.name})" if label != d.name else d.name, "name": label}))
        items.sort(key=lambda it: it[0], reverse=True)
        return [it[1] for it in items]

    def find_project_output(pdir: Path) -> tuple[str, float]:
        outs = [
            p for p in pdir.iterdir()
            if p.is_file() and p.suffix.lower() in OUT_EXTS and not p.stem.startswith("source") and p.stat().st_size > 0
        ]
        if not outs:
            return "", 0
        newest = max(outs, key=lambda p: p.stat().st_mtime)
        return f"{pdir.name}/{newest.name}", newest.stat().st_mtime

    initial_projects = list_projects()
    current = {"slug": initial_projects[0]["slug"] if initial_projects else ""}
    if current["slug"]:
        rel_out, mtime_out = find_project_output(workdir / current["slug"])
        with STATE_LOCK:
            if rel_out:
                JOB_STATE["last_output"] = rel_out
                JOB_STATE["last_output_ts"] = mtime_out

    def active_dir() -> Path | None:
        slug = current["slug"]
        if not slug:
            return None
        d = workdir / slug
        return d if d.exists() else None

    def resolve_gemini_keys(supplied: str = "") -> list[str]:
        keys_file = workdir / ".gemini_keys.json"
        key_file = workdir / ".gemini_key"
        cleaned = (supplied or "").strip()
        if cleaned:
            parsed = parse_api_keys(cleaned)
            if parsed:
                keys_file.write_text(json.dumps(parsed, ensure_ascii=False, indent=2), encoding="utf-8")
                return parsed
        if keys_file.exists():
            try:
                saved = json.loads(keys_file.read_text(encoding="utf-8"))
                if isinstance(saved, list) and saved:
                    return [str(k).strip() for k in saved if str(k).strip()]
            except Exception:
                pass
        if key_file.exists():
            saved_one = parse_api_keys(key_file.read_text(encoding="utf-8"))
            if saved_one:
                return saved_one
        return collect_gemini_keys()

    def validate_before_render(body: dict, pdir: Path) -> tuple[bool, str, Path | None]:
        vi_srt = pdir / "vi.srt"
        src_srt = pdir / "source.srt"
        if not vi_srt.exists():
            return False, "Chưa có bản dịch tiếng Việt (vi.srt)! Hãy chạy 'Tách thoại' rồi 'Dịch sang tiếng Việt' trước khi render.", None
        if src_srt.exists() and src_srt.stat().st_mtime > vi_srt.stat().st_mtime + 1.0:
            return False, "Thoại gốc (source.srt) mới hơn bản dịch (vi.srt)! Hãy bấm 'Dịch sang tiếng Việt' lại trước khi render.", None

        backend = (body.get("backend") or "gemini").strip()
        if backend == "gemini":
            model = (body.get("model") or "gemini-3.5-flash-lite").strip()
            keys = resolve_gemini_keys(body.get("apiKey") or "")
            ok, msg = check_gemini_cached(keys, model)
            if not ok:
                return False, f"Kiểm tra API trước khi render thất bại: {msg}", None
            meta_file = pdir / ".srt_meta.json"
            if meta_file.exists():
                try:
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                    if meta.get("backend") == "google":
                        return False, "Phụ đề vi.srt hiện đang là bản dịch Google cũ (chưa dịch bằng Gemini API)! Hãy bấm 'Dịch sang tiếng Việt' bằng Gemini trước khi render.", None
                except Exception:
                    pass
        return True, "OK", vi_srt

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            pass

        def _send_json(self, obj: dict, status: int = 200) -> None:
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _read_json(self) -> dict:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/":
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/api/status":
                with STATE_LOCK:
                    payload = dict(JOB_STATE)
                if payload.get("running") and payload.get("started_at"):
                    payload["elapsed_s"] = round(max(0.0, time.time() - float(payload["started_at"])), 1)
                keys = resolve_gemini_keys()
                projects = list_projects()
                pdir = active_dir()
                vid = find_project_video(pdir) if pdir else None
                payload["has_gemini_key"] = bool(keys)
                payload["gemini_key_count"] = len(keys)
                payload["projects"] = projects
                payload["project"] = current["slug"]
                payload["video"] = ""
                if pdir and vid:
                    meta_p = pdir / ".project.json"
                    if meta_p.exists():
                        try:
                            payload["video"] = json.loads(meta_p.read_text(encoding="utf-8-sig")).get("name") or vid.name
                        except Exception:
                            payload["video"] = vid.name
                    else:
                        payload["video"] = vid.name
                self._send_json(payload)
                return

            if parsed.path == "/api/frame":
                pdir = active_dir()
                vid = find_project_video(pdir) if pdir else None
                if not pdir or not vid or not vid.exists():
                    self.send_error(404, "No video loaded")
                    return
                qs = urllib.parse.parse_qs(parsed.query)
                t = qs.get("t", ["2.0"])[0]
                frame_path = temp_dir / f"{pdir.name}_frame.jpg"
                subprocess.run(
                    [ffmpeg_exe(), "-y", "-loglevel", "error", "-ss", t, "-i", str(vid), "-frames:v", "1", "-q:v", "2", str(frame_path)],
                    check=False,
                )
                if not frame_path.exists():
                    self.send_error(500, "Could not extract frame")
                    return
                data = frame_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            if parsed.path == "/api/srt":
                pdir = active_dir()
                def load_list(p: Path) -> list[dict]:
                    if not p.exists():
                        return []
                    out = []
                    for e in parse_srt(p.read_text(encoding="utf-8")):
                        out.append({
                            "index": e.index,
                            "start_ms": e.start_ms,
                            "end_ms": e.end_ms,
                            "time_label": f"{e.start_ms/1000:.1f}s - {e.end_ms/1000:.1f}s",
                            "text": e.text,
                        })
                    return out

                if not pdir:
                    self._send_json({"source": [], "vi": []})
                else:
                    self._send_json({"source": load_list(pdir / "source.srt"), "vi": load_list(pdir / "vi.srt")})
                return

            if parsed.path.startswith("/media/"):
                rel = urllib.parse.unquote(parsed.path[len("/media/"):])
                target = (workdir / rel).resolve()
                if workdir.resolve() not in target.parents or not target.exists():
                    self.send_error(404)
                    return
                ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
                data = target.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                qs = urllib.parse.parse_qs(parsed.query)
                if qs.get("download", ["0"])[0] == "1":
                    self.send_header("Content-Disposition", f'attachment; filename="{target.name}"')
                self.end_headers()
                self.wfile.write(data)
                return

            self.send_error(404)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/api/upload":
                fname = urllib.parse.unquote(self.headers.get("X-Filename", "input.mp4"))
                orig_name = Path(fname).name or "input.mp4"
                ext = Path(orig_name).suffix.lower()
                if ext not in VIDEO_EXTS:
                    ext = ".mp4"
                slug = slugify_name(orig_name)
                pdir = workdir / slug
                pdir.mkdir(parents=True, exist_ok=True)
                dest = pdir / f"source{ext}"
                length = int(self.headers.get("Content-Length", "0"))
                with open(dest, "wb") as f:
                    rem = length
                    while rem > 0:
                        chunk = self.rfile.read(min(65536, rem))
                        if not chunk:
                            break
                        f.write(chunk)
                        rem -= len(chunk)
                (pdir / ".project.json").write_text(json.dumps({"name": orig_name}, ensure_ascii=False), encoding="utf-8")
                for stale in (pdir / "source.srt", pdir / "vi.srt", pdir / ".srt_meta.json"):
                    if stale.exists():
                        stale.unlink()
                current["slug"] = slug
                with STATE_LOCK:
                    JOB_STATE["last_output"] = ""
                    JOB_STATE["last_output_ts"] = 0
                self._send_json({"ok": True, "project": slug, "video": orig_name, "projects": list_projects()})
                return

            body = self._read_json()
            if parsed.path == "/api/select_project":
                slug = (body.get("project") or "").strip()
                pdir = workdir / slug
                if not slug or not pdir.is_dir():
                    self._send_json({"error": "Không tìm thấy thư mục video."}, status=404)
                    return
                current["slug"] = slug
                rel_out, mtime_out = find_project_output(pdir)
                with STATE_LOCK:
                    JOB_STATE["last_output"] = rel_out
                    JOB_STATE["last_output_ts"] = mtime_out
                vid = find_project_video(pdir)
                vname = vid.name if vid else slug
                meta_p = pdir / ".project.json"
                if meta_p.exists():
                    try:
                        vname = json.loads(meta_p.read_text(encoding="utf-8-sig")).get("name") or vname
                    except Exception:
                        pass
                self._send_json({"ok": True, "project": slug, "video": vname})
                return

            if parsed.path == "/api/delete_project":
                slug = (body.get("project") or "").strip()
                pdir = (workdir / slug).resolve()
                if slug and workdir.resolve() in pdir.parents and pdir.is_dir():
                    shutil.rmtree(pdir, ignore_errors=True)
                projects = list_projects()
                current["slug"] = projects[0]["slug"] if projects else ""
                with STATE_LOCK:
                    if current["slug"]:
                        rel_out, mtime_out = find_project_output(workdir / current["slug"])
                        JOB_STATE["last_output"] = rel_out
                        JOB_STATE["last_output_ts"] = mtime_out
                    else:
                        JOB_STATE["last_output"] = ""
                        JOB_STATE["last_output_ts"] = 0
                self._send_json({"ok": True, "project": current["slug"], "projects": projects, "video": projects[0]["name"] if projects else ""})
                return

            if parsed.path == "/api/upload_env":
                content = body.get("content") or ""
                model = (body.get("model") or "gemini-3.5-flash-lite").strip()
                parsed_keys = parse_api_keys(content)
                if not parsed_keys:
                    self._send_json({"ok": False, "error": "Không tìm thấy Gemini API key nào trong file."}, status=400)
                    return
                (workdir / ".gemini_keys.json").write_text(json.dumps(parsed_keys, ensure_ascii=False, indent=2), encoding="utf-8")
                ok, msg, valid_keys = check_gemini_keys(parsed_keys, model=model)
                if ok:
                    GEMINI_CHECK_CACHE[(tuple(parsed_keys), model)] = (time.time(), ok, msg)
                masked = ", ".join(mask_key(k) for k in parsed_keys[:4]) + ("..." if len(parsed_keys) > 4 else "")
                append_log(f"Đã nạp {len(parsed_keys)} key từ file {body.get('filename', '.env')} ({masked}) -> {msg}")
                self._send_json({
                    "ok": ok,
                    "count": len(parsed_keys),
                    "valid_count": len(valid_keys),
                    "summary": f"{len(valid_keys)}/{len(parsed_keys)} keys OK ✓" if ok else msg,
                    "error": "" if ok else msg,
                }, status=200 if ok else 400)
                return

            if parsed.path == "/api/check_gemini":
                model = (body.get("model") or "gemini-3.5-flash-lite").strip()
                keys = resolve_gemini_keys(body.get("apiKey") or "")
                ok, msg = check_gemini_cached(keys, model)
                short_msg = msg.replace("Gemini API OK: ", "") + " ✓" if ok else msg
                self._send_json({"ok": ok, "message": msg, "short": short_msg, "error": "" if ok else msg}, status=200 if ok else 400)
                return

            pdir = active_dir()
            if not pdir:
                self._send_json({"error": "Chưa chọn hoặc tải video nào lên."}, status=400)
                return

            if parsed.path == "/api/save_srt":
                entries = [SrtEntry(e["index"], e["start_ms"], e["end_ms"], e["text"]) for e in body.get("entries", [])]
                vi_path = pdir / "vi.srt"
                vi_path.write_text(format_srt(entries), encoding="utf-8")
                (pdir / ".srt_meta.json").write_text(
                    json.dumps({"backend": "manual", "vi_mtime": vi_path.stat().st_mtime}, ensure_ascii=False),
                    encoding="utf-8",
                )
                self._send_json({"ok": True})
                return

            vid = find_project_video(pdir)
            if parsed.path == "/api/dub_audio":
                ok, msg, srt_file = validate_before_render(body, pdir)
                if not ok or srt_file is None:
                    self._send_json({"error": msg}, status=400)
                    return
                out_file = pdir / "dubbed_voice.mp3"
                raw_rate = (body.get("rate") or "").strip() or "+0%"
                vid_arg = str(vid) if vid and vid.exists() else "-"
                cmd = [
                    sys.executable,
                    str(SCRIPTS_DIR / "dub.py"),
                    vid_arg,
                    str(srt_file),
                    "--audio-only",
                    "--output",
                    str(out_file),
                    "--voice",
                    body.get("voice", "vi-VN-NamMinhNeural"),
                    "--rate",
                    raw_rate,
                ]
                run_job(cmd, f"{pdir.name}/dubbed_voice.mp3", job_name="Xuất Audio Lồng Tiếng (.mp3)")
                self._send_json({"started": True})
                return

            if not vid or not vid.exists():
                self._send_json({"error": "Chưa có file video trong thư mục này."}, status=400)
                return

            if parsed.path == "/api/transcribe":
                cmd = [sys.executable, str(SCRIPTS_DIR / "transcribe.py"), str(vid), "--output", str(pdir / "source.srt"), "--model", body.get("model", "small"), "--device", body.get("device", "auto")]
                if body.get("lang"):
                    cmd += ["--lang", body["lang"]]
                run_job(cmd, job_name="Tách thoại (Whisper)")
            elif parsed.path == "/api/translate":
                src_srt = pdir / "source.srt"
                if not src_srt.exists():
                    self._send_json({"error": "Chưa có file thoại gốc (source.srt)! Hãy bấm 'Tách thoại (0 token)' trước."}, status=400)
                    return
                backend = body.get("backend", "gemini")
                model = body.get("model", "gemini-3.5-flash-lite" if backend == "gemini" else "qwen2.5:7b")
                genre = body.get("genre", "auto")
                custom_prompt = (body.get("customPrompt") or "").strip()
                cmd = [
                    sys.executable,
                    str(SCRIPTS_DIR / "translate_srt.py"),
                    str(src_srt),
                    "--output",
                    str(pdir / "vi.srt"),
                    "--backend",
                    backend,
                    "--model",
                    model,
                    "--genre",
                    genre,
                ]
                if custom_prompt:
                    cmd += ["--custom-prompt", custom_prompt]
                if body.get("src"):
                    cmd += ["--src", "zh-CN" if body["src"] == "zh" else body["src"]]
                extra_env = {}
                if backend == "gemini":
                    keys = resolve_gemini_keys(body.get("apiKey") or "")
                    ok, msg = check_gemini_cached(keys, model)
                    if not ok:
                        self._send_json({"error": msg}, status=400)
                        return
                    extra_env["GEMINI_API_KEYS"] = ",".join(keys)
                    extra_env["GEMINI_API_KEY"] = keys[0]
                run_job(cmd, extra_env=extra_env, job_name=f"Dịch phụ đề ({backend})")
            elif parsed.path == "/api/render_sub":
                ok, msg, srt_file = validate_before_render(body, pdir)
                if not ok or srt_file is None:
                    self._send_json({"error": msg}, status=400)
                    return
                out_file = pdir / "vietsub.mp4"
                cmd = [sys.executable, str(SCRIPTS_DIR / "render_sub.py"), str(vid), str(srt_file), "--output", str(out_file), "--mask-mode", body.get("maskMode", "none")]
                if body.get("maskBox"):
                    cmd += ["--mask-box", body["maskBox"]]
                run_job(cmd, f"{pdir.name}/vietsub.mp4", job_name="Xuất VietSub MP4")
            elif parsed.path == "/api/dub":
                ok, msg, srt_file = validate_before_render(body, pdir)
                if not ok or srt_file is None:
                    self._send_json({"error": msg}, status=400)
                    return
                out_file = pdir / "dubbed.mp4"
                raw_rate = (body.get("rate") or "").strip() or "+0%"
                cmd = [sys.executable, str(SCRIPTS_DIR / "dub.py"), str(vid), str(srt_file), "--output", str(out_file), "--voice", body.get("voice", "vi-VN-NamMinhNeural"), "--rate", raw_rate]
                if body.get("separateVocals"):
                    cmd += ["--separate-vocals"]
                if body.get("withSub"):
                    cmd += ["--with-sub", "--mask-mode", body.get("maskMode", "none")]
                    if body.get("maskBox"):
                        cmd += ["--mask-box", body["maskBox"]]
                run_job(cmd, f"{pdir.name}/dubbed.mp4", job_name="Xuất Lồng Tiếng MP4")
            self._send_json({"started": True})

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description="Launch local Web UI for video-translate")
    ap.add_argument("--workdir", default=".", help="Workspace folder containing per-video project folders")
    ap.add_argument("--port", type=int, default=8765, help="Local HTTP port")
    ap.add_argument("--no-open", action="store_true", help="Do not auto-open browser")
    args = ap.parse_args()

    workdir = Path(args.workdir).resolve()
    server = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(workdir))
    url = f"http://127.0.0.1:{args.port}"
    print(f"Video Translate UI running at {url} (workdir: {workdir})")
    if not args.no_open:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
