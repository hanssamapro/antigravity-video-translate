#!/usr/bin/env python3
"""Lightweight zero-dependency local Web UI for video-translate (Python stdlib + HTML5)."""
import argparse
import http.server
import json
import mimetypes
import os
import subprocess
import sys
import threading
import urllib.parse
import webbrowser
from pathlib import Path

from common import SrtEntry, ffmpeg_exe, format_srt, parse_srt

SCRIPTS_DIR = Path(__file__).resolve().parent
STATE_LOCK = threading.Lock()
JOB_STATE = {"running": False, "logs": [], "last_output": "", "exit_code": None}


def append_log(line: str) -> None:
    with STATE_LOCK:
        JOB_STATE["logs"].append(line.rstrip("\r\n"))
        if len(JOB_STATE["logs"]) > 400:
            JOB_STATE["logs"] = JOB_STATE["logs"][-400:]


def run_job(cmd: list[str], output_path: str = "") -> None:
    with STATE_LOCK:
        if JOB_STATE["running"]:
            return
        JOB_STATE["running"] = True
        JOB_STATE["logs"] = [f"$ {' '.join(cmd)}"]
        JOB_STATE["exit_code"] = None

    def worker() -> None:
        code = -1
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                append_log(line)
            code = proc.wait()
        except Exception as exc:
            append_log(f"ERROR: {exc}")
        finally:
            with STATE_LOCK:
                JOB_STATE["running"] = False
                JOB_STATE["exit_code"] = code
                if code == 0 and output_path:
                    JOB_STATE["last_output"] = output_path

    threading.Thread(target=worker, daemon=True).start()


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Video Translate UI — VietSub &amp; Dubbing</title>
<style>
  :root {
    --bg: #0f172a; --panel: #1e293b; --border: #334155; --text: #e2e8f0;
    --muted: #94a3b8; --accent: #38bdf8; --ok: #22c55e; --warn: #f59e0b;
  }
  * { box-sizing: border-box; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; }
  body { margin: 0; background: var(--bg); color: var(--text); padding: 18px; }
  h1 { margin: 0 0 6px; font-size: 20px; color: #f8fafc; }
  .sub { color: var(--muted); font-size: 13px; margin-bottom: 16px; }
  .grid { display: grid; grid-template-columns: 1.05fr 1fr; gap: 16px; max-width: 1400px; margin: 0 auto; }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px; margin-bottom: 14px; }
  .card h2 { margin: 0 0 10px; font-size: 15px; color: var(--accent); display: flex; justify-content: space-between; align-items: center; }
  .row { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; margin-bottom: 10px; }
  label { font-size: 12px; color: var(--muted); display: flex; flex-direction: column; gap: 4px; }
  input, select { background: #0f172a; color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 6px 8px; font-size: 13px; }
  button { background: #0284c7; color: #fff; border: none; border-radius: 6px; padding: 8px 12px; font-size: 13px; font-weight: 600; cursor: pointer; }
  button:hover { background: #0369a1; }
  button.secondary { background: #334155; }
  button.secondary:hover { background: #475569; }
  button.success { background: #16a34a; }
  button.success:hover { background: #15803d; }
  button:disabled { opacity: 0.5; cursor: not-allowed; }
  .canvas-wrap { position: relative; display: inline-block; max-width: 100%; border: 1px solid var(--border); border-radius: 8px; overflow: hidden; background: #020617; }
  #frameCanvas { display: block; max-width: 100%; max-height: 360px; cursor: crosshair; }
  .srt-table { width: 100%; border-collapse: collapse; font-size: 12px; }
  .srt-table th, .srt-table td { border-bottom: 1px solid var(--border); padding: 6px; text-align: left; vertical-align: top; }
  .srt-table input { width: 100%; font-size: 12px; padding: 4px 6px; }
  .srt-scroll { max-height: 290px; overflow-y: auto; border: 1px solid var(--border); border-radius: 6px; }
  pre#logs { background: #020617; color: #cbd5e1; padding: 10px; border-radius: 6px; font-size: 12px; height: 150px; overflow-y: auto; margin: 0; white-space: pre-wrap; }
  video { width: 100%; max-height: 280px; border-radius: 8px; background: #000; }
  .pill { font-size: 11px; padding: 2px 8px; border-radius: 999px; background: #0f172a; color: var(--muted); border: 1px solid var(--border); }
  @media (max-width: 960px) { .grid { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<div style="max-width:1400px;margin:0 auto;">
  <h1>Video Translate UI <span class="pill" id="statusPill">Sẵn sàng</span></h1>
  <div class="sub">Upload video → Kéo chuột khoanh vùng che chữ Trung gốc → Tách thoại / Dịch SRT → Xuất VietSub hoặc Lồng tiếng Việt</div>

  <div class="grid">
    <div>
      <div class="card">
        <h2>1. Video nguồn &amp; Khoanh vùng che Hardsub</h2>
        <div class="row">
          <input type="file" id="fileInput" accept="video/*" />
          <button onclick="uploadVideo()">Tải lên</button>
          <span class="pill" id="videoPathPill">Chưa có video</span>
        </div>
        <div class="row">
          <label>Giây lấy ảnh mẫu
            <input type="number" id="frameTime" value="2.0" step="0.5" min="0" style="width:90px" />
          </label>
          <button class="secondary" onclick="loadFrame()">Lấy khung hình</button>
          <label>Mask mode
            <select id="maskMode">
              <option value="none">Không che</option>
              <option value="blur" selected>Làm mờ (blur)</option>
              <option value="box">Hộp tối (box)</option>
            </select>
          </label>
          <label>Tọa độ x,y,w,h
            <input type="text" id="maskBox" value="0.05,0.75,0.90,0.14" style="width:165px" />
          </label>
        </div>
        <div class="canvas-wrap">
          <canvas id="frameCanvas" width="640" height="360"></canvas>
        </div>
        <div style="font-size:11px;color:var(--muted);margin-top:6px;">Mẹo: Kéo chuột trực tiếp lên khung hình để chọn vùng cần làm mờ chữ gốc.</div>
      </div>

      <div class="card">
        <h2>2. Tách thoại (Whisper) &amp; Dịch SRT</h2>
        <div class="row">
          <label>Ngôn ngữ gốc
            <select id="srcLang">
              <option value="zh" selected>Trung (zh)</option>
              <option value="en">Anh (en)</option>
              <option value="ja">Nhật (ja)</option>
              <option value="ko">Hàn (ko)</option>
              <option value="">Auto-detect</option>
            </select>
          </label>
          <label>Model Whisper
            <select id="whisperModel">
              <option value="tiny">tiny (nhanh)</option>
              <option value="small" selected>small</option>
              <option value="medium">medium (chuẩn)</option>
              <option value="large-v3">large-v3 (GPU)</option>
            </select>
          </label>
          <label>Device
            <select id="device">
              <option value="auto" selected>auto</option>
              <option value="cpu">cpu</option>
              <option value="cuda">cuda (GPU)</option>
            </select>
          </label>
          <button onclick="runTranscribe()">Tách thoại (0 token)</button>
        </div>
        <div class="row">
          <label>Backend dịch
            <select id="trBackend">
              <option value="google" selected>Google (0 token)</option>
              <option value="ollama">Ollama Local</option>
            </select>
          </label>
          <label>Ollama model
            <input type="text" id="ollamaModel" value="qwen2.5:7b" style="width:120px" />
          </label>
          <button onclick="runTranslate()">Dịch sang tiếng Việt</button>
          <button class="secondary" onclick="loadSrts()">Tải lại SRT</button>
        </div>
      </div>

      <div class="card">
        <h2>3. Xuất Video Thành Phẩm</h2>
        <div class="row">
          <label>Giọng đọc (Edge-TTS)
            <select id="voice">
              <option value="vi-VN-NamMinhNeural" selected>Nam Minh (Nam)</option>
              <option value="vi-VN-HoaiMyNeural">Hoài My (Nữ)</option>
            </select>
          </label>
          <label>Tốc độ gốc
            <input type="text" id="voiceRate" value="+5%" style="width:70px" />
          </label>
          <label style="flex-direction:row;align-items:center;gap:6px;margin-top:16px;">
            <input type="checkbox" id="sepVocals" /> Tách nhạc nền (demucs)
          </label>
          <label style="flex-direction:row;align-items:center;gap:6px;margin-top:16px;">
            <input type="checkbox" id="withSub" checked /> Kèm VietSub
          </label>
        </div>
        <div class="row">
          <button class="success" onclick="runRenderSub()">Xuất VietSub MP4</button>
          <button class="success" onclick="runDub()">Xuất Lồng Tiếng MP4</button>
        </div>
      </div>
    </div>

    <div>
      <div class="card">
        <h2>Sửa phụ đề trực tiếp (vi.srt) <button class="secondary" onclick="saveViSrt()">Lưu vi.srt</button></h2>
        <div class="srt-scroll">
          <table class="srt-table">
            <thead><tr><th style="width:125px">Thời gian</th><th>Gốc (source.srt)</th><th>Tiếng Việt (vi.srt)</th></tr></thead>
            <tbody id="srtBody"></tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <h2>Nhật ký chạy (Logs)</h2>
        <pre id="logs">Chưa có tác vụ nào.</pre>
      </div>

      <div class="card">
        <h2>Video kết quả</h2>
        <video id="outVideo" controls></video>
        <div id="outLink" style="margin-top:6px;font-size:12px;color:var(--muted);"></div>
      </div>
    </div>
  </div>
</div>

<script>
let frameImg = new Image();
let dragging = false, startPt = null, curRect = null;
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
  document.getElementById('videoPathPill').textContent = data.video;
  loadFrame();
}

async function loadFrame() {
  const t = document.getElementById('frameTime').value || '2.0';
  frameImg.onload = () => {
    const scale = Math.min(1, 640 / frameImg.naturalWidth, 360 / frameImg.naturalHeight);
    canvas.width = Math.round(frameImg.naturalWidth * scale);
    canvas.height = Math.round(frameImg.naturalHeight * scale);
    redrawFrame();
  };
  frameImg.src = '/api/frame?t=' + encodeURIComponent(t) + '&_=' + Date.now();
}

async function postJson(url, body) {
  const r = await fetch(url, { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(body) });
  return r.json();
}

function runTranscribe() {
  postJson('/api/transcribe', {
    lang: document.getElementById('srcLang').value,
    model: document.getElementById('whisperModel').value,
    device: document.getElementById('device').value
  });
}

function runTranslate() {
  postJson('/api/translate', {
    backend: document.getElementById('trBackend').value,
    model: document.getElementById('ollamaModel').value,
    src: document.getElementById('srcLang').value || 'auto'
  });
}

function runRenderSub() {
  postJson('/api/render_sub', {
    maskMode: document.getElementById('maskMode').value,
    maskBox: document.getElementById('maskBox').value
  });
}

function runDub() {
  postJson('/api/dub', {
    voice: document.getElementById('voice').value,
    rate: document.getElementById('voiceRate').value,
    separateVocals: document.getElementById('sepVocals').checked,
    withSub: document.getElementById('withSub').checked,
    maskMode: document.getElementById('maskMode').value,
    maskBox: document.getElementById('maskBox').value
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
}

async function saveViSrt() {
  const rows = [...document.querySelectorAll('#srtBody tr')].map((tr, i) => ({
    index: i + 1,
    start_ms: Number(tr.dataset.start),
    end_ms: Number(tr.dataset.end),
    text: tr.querySelector('input').value
  }));
  await postJson('/api/save_srt', { entries: rows });
  alert('Đã lưu work/vi.srt');
}

let lastOut = '';
setInterval(async () => {
  try {
    const res = await fetch('/api/status');
    const st = await res.json();
    document.getElementById('statusPill').textContent = st.running ? 'Đang xử lý...' : 'Sẵn sàng';
    document.getElementById('logs').textContent = st.logs.join('\n') || 'Chưa có tác vụ nào.';
    if (st.video && document.getElementById('videoPathPill').textContent === 'Chưa có video') {
      document.getElementById('videoPathPill').textContent = st.video;
      loadFrame();
      loadSrts();
    }
    if (st.last_output && st.last_output !== lastOut && !st.running) {
      lastOut = st.last_output;
      document.getElementById('outVideo').src = '/media/' + encodeURIComponent(lastOut) + '?_=' + Date.now();
      document.getElementById('outLink').textContent = 'File đã xuất: ' + lastOut;
    }
  } catch {}
}, 1200);
</script>
</body>
</html>
"""


def make_handler(workdir: Path):
    work = workdir / "work"
    out_dir = workdir / "output"
    work.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    current = {"video": work / "input.mp4" if (work / "input.mp4").exists() else None}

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
                payload["video"] = str(current["video"].name) if current["video"] and current["video"].exists() else ""
                self._send_json(payload)
                return

            if parsed.path == "/api/frame":
                vid = current["video"]
                if not vid or not vid.exists():
                    self.send_error(404, "No video loaded")
                    return
                qs = urllib.parse.parse_qs(parsed.query)
                t = qs.get("t", ["2.0"])[0]
                frame_path = work / "_ui_frame.jpg"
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

                self._send_json({"source": load_list(work / "source.srt"), "vi": load_list(work / "vi.srt")})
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
                self.end_headers()
                self.wfile.write(data)
                return

            self.send_error(404)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/api/upload":
                fname = urllib.parse.unquote(self.headers.get("X-Filename", "input.mp4"))
                safe_name = Path(fname).name or "input.mp4"
                dest = work / safe_name
                length = int(self.headers.get("Content-Length", "0"))
                with open(dest, "wb") as f:
                    rem = length
                    while rem > 0:
                        chunk = self.rfile.read(min(65536, rem))
                        if not chunk:
                            break
                        f.write(chunk)
                        rem -= len(chunk)
                current["video"] = dest
                self._send_json({"video": dest.name})
                return

            body = self._read_json()
            vid = current["video"]
            if parsed.path == "/api/save_srt":
                entries = [SrtEntry(e["index"], e["start_ms"], e["end_ms"], e["text"]) for e in body.get("entries", [])]
                (work / "vi.srt").write_text(format_srt(entries), encoding="utf-8")
                self._send_json({"ok": True})
                return

            if not vid or not vid.exists():
                self._send_json({"error": "No video uploaded"}, status=400)
                return

            if parsed.path == "/api/transcribe":
                cmd = [sys.executable, str(SCRIPTS_DIR / "transcribe.py"), str(vid), "--output", str(work / "source.srt"), "--model", body.get("model", "small"), "--device", body.get("device", "auto")]
                if body.get("lang"):
                    cmd += ["--lang", body["lang"]]
                run_job(cmd)
            elif parsed.path == "/api/translate":
                cmd = [sys.executable, str(SCRIPTS_DIR / "translate_srt.py"), str(work / "source.srt"), "--output", str(work / "vi.srt"), "--backend", body.get("backend", "google"), "--model", body.get("model", "qwen2.5:7b")]
                if body.get("src"):
                    cmd += ["--src", "zh-CN" if body["src"] == "zh" else body["src"]]
                run_job(cmd)
            elif parsed.path == "/api/render_sub":
                out_file = out_dir / "vietsub.mp4"
                srt_file = work / "vi.srt" if (work / "vi.srt").exists() else work / "source.srt"
                cmd = [sys.executable, str(SCRIPTS_DIR / "render_sub.py"), str(vid), str(srt_file), "--output", str(out_file), "--mask-mode", body.get("maskMode", "none")]
                if body.get("maskBox"):
                    cmd += ["--mask-box", body["maskBox"]]
                run_job(cmd, "output/vietsub.mp4")
            elif parsed.path == "/api/dub":
                out_file = out_dir / "dubbed.mp4"
                srt_file = work / "vi.srt" if (work / "vi.srt").exists() else work / "source.srt"
                cmd = [sys.executable, str(SCRIPTS_DIR / "dub.py"), str(vid), str(srt_file), "--output", str(out_file), "--voice", body.get("voice", "vi-VN-NamMinhNeural"), "--rate", body.get("rate", "+5%")]
                if body.get("separateVocals"):
                    cmd += ["--separate-vocals"]
                if body.get("withSub"):
                    cmd += ["--with-sub", "--mask-mode", body.get("maskMode", "none")]
                    if body.get("maskBox"):
                        cmd += ["--mask-box", body["maskBox"]]
                run_job(cmd, "output/dubbed.mp4")
            self._send_json({"started": True})

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description="Launch local Web UI for video-translate")
    ap.add_argument("--workdir", default=".", help="Workspace folder containing work/ and output/")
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
