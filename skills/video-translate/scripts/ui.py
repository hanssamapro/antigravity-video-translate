#!/usr/bin/env python3
"""Lightweight zero-dependency local Web UI for video-translate (Python stdlib + HTML5)."""
import argparse
import hashlib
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

from common import SrtEntry, cleanup_project_temp, ensure_demo_bumper, ffmpeg_exe, format_srt, parse_srt, probe_video
from dub import GEMINI_TTS_MODELS, create_or_get_gemini_voice, synth_cues_gemini
from translate_srt import check_gemini_keys, collect_gemini_keys, format_post_info_txt, generate_post_info, mask_key, parse_api_keys

SCRIPTS_DIR = Path(__file__).resolve().parent
STATE_LOCK = threading.Lock()
STEP_KEYS = ("transcribe", "translate", "export")


def empty_step() -> dict:
    return {
        "state": "idle",
        "progress": 0,
        "stage_text": "Chờ",
        "started_at": 0.0,
        "elapsed_s": 0.0,
        "logs": [],
    }


def empty_steps() -> dict[str, dict]:
    return {k: empty_step() for k in STEP_KEYS}


JOB_STATE = {
    "running": False,
    "state": "idle",
    "job_name": "",
    "active_step": "",
    "progress": 0,
    "stage_text": "Sẵn sàng",
    "started_at": 0.0,
    "elapsed_s": 0.0,
    "logs": [],
    "last_output": "",
    "last_output_ts": 0,
    "srt_ts": 0.0,
    "exit_code": None,
    "steps": empty_steps(),
}
BATCH_STATE: dict = {
    "running": False,
    "stop_requested": False,
    "total": 0,
    "done": 0,
    "failed": 0,
    "current_id": "",
    "items": [],
}
_BATCH_COUNTER = 0
PROGRESS_RE = re.compile(r"^\[PROGRESS\s+(\d+)%\]\s*(.*)$")
GEMINI_CHECK_CACHE: dict[tuple[tuple[str, ...], str], tuple[float, bool, str]] = {}
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi"}
AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
OUT_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".mp3", ".wav", ".m4a"}


def slugify_name(name: str) -> str:
    stem = Path(name).stem
    norm = unicodedata.normalize("NFKD", stem).replace("đ", "d").replace("Đ", "D")
    ascii_str = norm.encode("ascii", "ignore").decode("ascii").lower()
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_str).strip("-")
    return slug or f"video-{int(time.time())}"


def _measure_sub_band_in_frame(frame: bytes, scan_w: int, scan_h: int) -> list[tuple[int, int, int, int, int]]:
    """Return candidate subtitle bands (r0, r1, x0, x1, total_toggles) in a bottom-crop grayscale frame."""
    row_spans: list[tuple[int, int, int, int]] = []
    gap_thr = max(6, scan_w // 36)
    merge_thr = max(10, scan_w // 26)
    min_span = max(12, scan_w // 22)

    for r in range(1, scan_h - 1):
        off = r * scan_w
        xs: list[int] = []
        for c in range(2, scan_w - 2):
            v = frame[off + c]
            if v < 200:
                continue
            # Relative local contrast (works over dark boards, green grass, AND bright backgrounds with soft drop shadows)
            min_nb = min(
                frame[off + c - 2],
                frame[off + c + 2],
                frame[off - scan_w + c],
                frame[off + scan_w + c],
                frame[off + c - 1],
                frame[off + c + 1],
            )
            if (v - min_nb) >= 34:
                xs.append(c)
        if len(xs) < 6:
            continue
        xs.sort()
        runs: list[list[int]] = [[xs[0]]]
        for c in xs[1:]:
            if c - runs[-1][-1] <= gap_thr:
                runs[-1].append(c)
            else:
                runs.append([c])
        dense_runs = [rn for rn in runs if len(rn) >= 2 and (rn[-1] - rn[0]) >= max(3, scan_w // 120)]
        if not dense_runs:
            continue
        merged_runs: list[list[int]] = [list(dense_runs[0])]
        for rn in dense_runs[1:]:
            if rn[0] - merged_runs[-1][-1] <= merge_thr:
                merged_runs[-1].extend(rn)
            else:
                merged_runs.append(list(rn))

        best_run = None
        best_r_score = -1.0
        best_toggles = 0
        for rn in merged_runs:
            lo, hi = rn[0], rn[-1]
            span = hi - lo
            if not (min_span <= span <= int(scan_w * 0.85)):
                continue
            # Count horizontal bright<->dark glyph toggles across [lo..hi] to reject smooth fabrics/roofs/clouds
            toggles = 0
            prev_hi = frame[off + lo] >= 185
            for cc in range(lo + 1, hi + 1):
                cur_hi = frame[off + cc] >= 185
                if cur_hi != prev_hi:
                    toggles += 1
                    prev_hi = cur_hi
            if toggles < max(6, int(span * 0.14)):
                continue
            c_norm = (lo + hi) / (2.0 * scan_w)
            r_score = span * (1.25 if abs(c_norm - 0.5) <= 0.22 else 0.7) + toggles * 2.0
            if r_score > best_r_score:
                best_r_score = r_score
                best_run = rn
                best_toggles = toggles

        if best_run is not None:
            row_spans.append((r, best_run[0], best_run[-1], best_toggles))

    if not row_spans:
        return []

    bands: list[list[tuple[int, int, int, int]]] = [[row_spans[0]]]
    row_gap = max(2, scan_h // 45)
    for item in row_spans[1:]:
        if item[0] - bands[-1][-1][0] <= row_gap:
            bands[-1].append(item)
        else:
            bands.append([item])

    # Convert tightly grouped single lines, then merge stacked 2-3 line wrapped subtitles
    single_lines: list[tuple[int, int, int, int, int]] = []
    max_single_h = max(12, int(scan_h * 0.18))
    for band in bands:
        r0, r1 = band[0][0], band[-1][0]
        band_h = r1 - r0 + 1
        if band_h < 3 or band_h > max_single_h:
            continue
        x0 = min(b[1] for b in band)
        x1 = max(b[2] for b in band)
        tot_tog = sum(b[3] for b in band)
        if tot_tog / max(1, band_h * (x1 - x0)) < 0.06:
            continue
        single_lines.append((r0, r1, x0, x1, tot_tog))

    if not single_lines:
        return []

    # Merge vertically adjacent subtitle lines that share center alignment (wrapped 2-3 line captions)
    multi_gap = max(6, int(scan_h * 0.08))
    out: list[tuple[int, int, int, int, int]] = [single_lines[0]]
    for ln in single_lines[1:]:
        pr0, pr1, px0, px1, ptog = out[-1]
        r0, r1, x0, x1, tog = ln
        p_cx = (px0 + px1) / 2.0
        c_cx = (x0 + x1) / 2.0
        line_h = max(pr1 - pr0 + 1, r1 - r0 + 1)
        overlap = max(0, min(px1, x1) - max(px0, x0))
        min_w = max(1, min(px1 - px0, x1 - x0))
        centered_pair = abs(p_cx - c_cx) <= scan_w * 0.14
        left_aligned_pair = abs(px0 - x0) <= scan_w * 0.06 and overlap >= 0.35 * min_w
        if (
            (r0 - pr1) <= min(multi_gap, max(6, int(line_h * 1.15)))
            and (centered_pair or left_aligned_pair)
            and (r1 - pr0 + 1) <= int(scan_h * 0.42)
        ):
            out[-1] = (pr0, r1, min(px0, x0), max(px1, x1), ptog + tog)
        else:
            out.append(ln)

    return [
        b for b in out
        if (b[4] / max(1, (b[1] - b[0] + 1) * (b[3] - b[2]))) >= 0.06
    ]


def detect_longest_subtitle(video: Path, src_srt: Path | None = None) -> dict:
    """Find the longest subtitle frame using temporal Y-band consensus and wrap it with equal 4-side padding."""
    width, height, dur_s, _ = probe_video(video)
    if dur_s <= 0:
        return {"time_s": 2.0, "box": "0.05,0.75,0.90,0.14", "duration_s": 0.0, "detected": False}

    y_frac = 0.55
    h_frac = 0.43
    scan_w = 480
    scan_h = max(32, int(round((height * h_frac / max(1, width)) * scan_w)) & ~1)
    fps = max(0.35, min(1.5, 65.0 / max(1.0, dur_s)))

    vf = (
        f"fps={fps:.4f},"
        f"crop=w=iw:h=trunc(ih*{h_frac}/2)*2:x=0:y=trunc(ih*{y_frac}/2)*2,"
        f"scale={scan_w}:{scan_h},format=gray"
    )
    proc = subprocess.run(
        [ffmpeg_exe(), "-v", "error", "-i", str(video), "-vf", vf, "-f", "rawvideo", "pipe:1"],
        capture_output=True,
        check=False,
    )
    frame_bytes = scan_w * scan_h
    raw = proc.stdout or b""
    n_frames = len(raw) // frame_bytes if frame_bytes > 0 else 0

    srt_windows: list[tuple[float, float, int]] = []
    if src_srt and src_srt.exists():
        try:
            cues = parse_srt(src_srt.read_text(encoding="utf-8"))
            for e in cues:
                if (e.text or "").strip():
                    srt_windows.append((e.start_ms / 1000.0, e.end_ms / 1000.0, len(e.text.strip())))
        except Exception:
            pass
    max_cue_len = max((w[2] for w in srt_windows), default=0)

    def band_score(r0: int, r1: int, x0: int, x1: int, sw: int, sh: int, toggles: int, srt_bonus: float = 1.0) -> float:
        w_span = (x1 - x0) / max(1.0, sw)
        h_span = ((r1 - r0 + 1) / max(1.0, sh)) * h_frac * (height / max(1.0, width))
        center_x = (x0 + x1) / (2.0 * sw)
        center_y = y_frac + ((r0 + r1) / (2.0 * sh)) * h_frac
        center_bonus = 1.30 if 0.34 <= center_x <= 0.66 else (0.95 if 0.25 <= center_x <= 0.75 else 0.55)
        y_bonus = 1.25 if 0.66 <= center_y <= 0.93 else 0.70
        density = toggles / max(1, (r1 - r0 + 1) * (x1 - x0))
        density_bonus = min(1.35, max(0.65, 0.75 + density * 1.5))
        return (w_span + h_span * 1.45) * center_bonus * y_bonus * srt_bonus * density_bonus * 100.0 + min(20.0, toggles * 0.03)

    # Pass 1: collect all candidate subtitle detections across sampled frames
    p1_dets: list[dict] = []
    for fi in range(n_frames):
        t_s = (fi + 0.5) / fps
        if t_s > dur_s:
            break
        frame = raw[fi * frame_bytes : (fi + 1) * frame_bytes]
        srt_bonus = 1.0
        if max_cue_len > 0:
            for st_s, en_s, clen in srt_windows:
                if st_s <= t_s <= en_s:
                    srt_bonus = 1.0 + 0.35 * (clen / max_cue_len)
                    break
        clamped_t = round(min(max(0.0, t_s), max(0.0, dur_s - 0.1)), 2)
        for r0, r1, x0, x1, total_toggles in _measure_sub_band_in_frame(frame, scan_w, scan_h):
            nx0, nx1 = x0 / scan_w, x1 / scan_w
            ny0 = y_frac + (r0 / scan_h) * h_frac
            ny1 = y_frac + ((r1 + 1) / scan_h) * h_frac
            cx = (nx0 + nx1) / 2.0
            cy = (ny0 + ny1) / 2.0
            sc = band_score(r0, r1, x0, x1, scan_w, scan_h, total_toggles, srt_bonus)
            p1_dets.append({
                "t": clamped_t,
                "fi": fi,
                "nx0": nx0,
                "ny0": ny0,
                "nx1": nx1,
                "ny1": ny1,
                "cx": cx,
                "cy": cy,
                "w": nx1 - nx0,
                "h": ny1 - ny0,
                "tog": total_toggles,
                "score": sc,
            })

    # Cluster detections by vertical position (cy) so persistent subtitles beat transient clothing/background hits
    target_cy: float | None = None
    if p1_dets:
        clusters: list[dict] = []
        for d in sorted(p1_dets, key=lambda it: it["cy"]):
            placed = False
            for cl in clusters:
                if abs(d["cy"] - cl["mean_cy"]) <= 0.055:
                    cl["items"].append(d)
                    cl["frames"].add(d["fi"])
                    n = len(cl["items"])
                    cl["mean_cy"] = sum(it["cy"] for it in cl["items"]) / n
                    placed = True
                    break
            if not placed:
                clusters.append({"mean_cy": d["cy"], "items": [d], "frames": {d["fi"]}})

        best_cl_score = -1.0
        for cl in clusters:
            items = cl["items"]
            n_frames_cl = len(cl["frames"])
            centered_frames = len({it["fi"] for it in items if 0.34 <= it["cx"] <= 0.66})
            avg_tog = sum(it["tog"] for it in items) / len(items)
            cy_m = cl["mean_cy"]
            y_prior = 1.35 if 0.66 <= cy_m <= 0.93 else (0.85 if cy_m < 0.66 else 0.70)
            cl_score = (n_frames_cl + 0.6 * centered_frames) * y_prior * (max(1.0, avg_tog) ** 0.35)
            if cl_score > best_cl_score:
                best_cl_score = cl_score
                target_cy = cy_m

    in_band_dets = [
        d for d in p1_dets
        if target_cy is None or abs(d["cy"] - target_cy) <= 0.085
    ]

    best_score = -1.0
    best_t = min(2.0, dur_s * 0.5)
    widest_t = best_t
    tallest_t = best_t
    best_norm_glyphs: tuple[float, float, float, float] | None = None

    if in_band_dets:
        best_det = max(in_band_dets, key=lambda d: d["score"])
        widest_det = max(in_band_dets, key=lambda d: d["w"] * (1.25 if 0.34 <= d["cx"] <= 0.66 else 0.70))
        tallest_det = max(in_band_dets, key=lambda d: d["h"] * (1.25 if 0.34 <= d["cx"] <= 0.66 else 0.70) + d["w"] * 0.25)
        best_score = best_det["score"]
        best_t = best_det["t"]
        widest_t = widest_det["t"]
        tallest_t = tallest_det["t"]
        best_norm_glyphs = (best_det["nx0"], best_det["ny0"], best_det["nx1"], best_det["ny1"])
    elif srt_windows:
        longest_cue = max(srt_windows, key=lambda w: w[2])
        best_t = round((longest_cue[0] + longest_cue[1]) / 2.0, 2)

    # Pass 2: refine exact glyph bounds at 640px across best, widest, tallest, and top SRT cues
    probe_times: list[float] = []
    for cand_t in [best_t, widest_t, tallest_t]:
        if all(abs(cand_t - pt) > 0.3 for pt in probe_times):
            probe_times.append(cand_t)
    if srt_windows:
        for st_s, en_s, _ in sorted(srt_windows, key=lambda w: w[2], reverse=True)[:5]:
            mid_t = round((st_s + en_s) / 2.0, 2)
            if all(abs(mid_t - pt) > 0.3 for pt in probe_times):
                probe_times.append(mid_t)

    hi_w = min(width, 640)
    hi_h = max(48, int(round((height * h_frac / max(1, width)) * hi_w)) & ~1)
    vf_hi = f"crop=w=iw:h=trunc(ih*{h_frac}/2)*2:x=0:y=trunc(ih*{y_frac}/2)*2,scale={hi_w}:{hi_h},format=gray"
    best_p2_score = -1.0
    p2_boxes: list[tuple[float, tuple[float, float, float, float]]] = []
    for pt in probe_times:
        p2 = subprocess.run(
            [ffmpeg_exe(), "-v", "error", "-ss", f"{pt:.3f}", "-i", str(video), "-frames:v", "1", "-vf", vf_hi, "-f", "rawvideo", "pipe:1"],
            capture_output=True,
            check=False,
        )
        raw2 = p2.stdout or b""
        if len(raw2) < hi_w * hi_h:
            continue
        bands2 = _measure_sub_band_in_frame(raw2[: hi_w * hi_h], hi_w, hi_h)
        if target_cy is not None:
            in_band2 = [
                b for b in bands2
                if abs((y_frac + ((b[0] + b[1]) / (2.0 * hi_h)) * h_frac) - target_cy) <= 0.085
            ]
            if in_band2:
                bands2 = in_band2
            else:
                continue
        if not bands2:
            continue
        srt_bonus_p2 = 1.0
        if max_cue_len > 0:
            for st_s, en_s, clen in srt_windows:
                if st_s <= pt <= en_s:
                    srt_bonus_p2 = 1.0 + 0.35 * (clen / max_cue_len)
                    break
        cand = max(bands2, key=lambda b: band_score(b[0], b[1], b[2], b[3], hi_w, hi_h, b[4], srt_bonus_p2))
        r0, r1, x0, x1, tog2 = cand
        c_score = band_score(r0, r1, x0, x1, hi_w, hi_h, tog2, srt_bonus_p2)
        gbox = (x0 / hi_w, y_frac + (r0 / hi_h) * h_frac, x1 / hi_w, y_frac + ((r1 + 1) / hi_h) * h_frac)
        p2_boxes.append((c_score, gbox))
        if c_score > best_p2_score:
            best_p2_score = c_score
            best_t = pt
            best_score = max(best_score, c_score)
            best_norm_glyphs = gbox

    # Union high-confidence subtitle bounds in the same bottom subtitle zone so 1-line max width and 2-line max height are both covered
    if best_norm_glyphs is not None and len(p2_boxes) > 1:
        bx0, by0, bx1, by1 = best_norm_glyphs
        for sc, (gx0, gy0, gx1, gy1) in p2_boxes:
            if sc >= best_p2_score * 0.65 and gy1 >= by0 - 0.12 and gy0 <= by1 + 0.06:
                bx0 = min(bx0, gx0)
                by0 = min(by0, gy0)
                bx1 = max(bx1, gx1)
                by1 = max(by1, gy1)
        best_norm_glyphs = (bx0, by0, bx1, by1)

    if best_norm_glyphs is not None:
        gx0, gy0, gx1, gy1 = best_norm_glyphs
        # Equal pixel padding on all 4 sides (left == right == top == bottom)
        pad_px = max(14, round(min(width, height) * 0.020))
        px_x = pad_px / max(1, width)
        px_y = pad_px / max(1, height)
        bx = max(0.01, gx0 - px_x)
        bx2 = min(0.99, gx1 + px_x)
        by = max(0.45, gy0 - px_y)
        by2 = min(0.99, gy1 + px_y)
        best_box = (round(bx, 3), round(by, 3), round(bx2 - bx, 3), round(by2 - by, 3))
    else:
        best_box = (0.05, 0.75, 0.90, 0.14)

    return {
        "time_s": round(best_t, 2),
        "box": ",".join(f"{v:.3f}" for v in best_box),
        "duration_s": round(dur_s, 2),
        "detected": best_score >= 0,
    }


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


def append_log(line: str, step_key: str | None = None) -> None:
    clean = line.rstrip("\r\n")
    with STATE_LOCK:
        JOB_STATE["logs"].append(clean)
        if len(JOB_STATE["logs"]) > 400:
            JOB_STATE["logs"] = JOB_STATE["logs"][-400:]
        if step_key and step_key in JOB_STATE["steps"]:
            slogs = JOB_STATE["steps"][step_key]["logs"]
            slogs.append(clean)
            if len(slogs) > 120:
                JOB_STATE["steps"][step_key]["logs"] = slogs[-120:]


def _run_steps_sync(
    steps_spec: list[dict],
    overall_name: str,
    reset_all: bool = False,
) -> tuple[int, str]:
    """Run step commands synchronously updating JOB_STATE; caller owns JOB_STATE['running']."""
    total = len(steps_spec)
    first_name = steps_spec[0].get("job_name", "Đang xử lý")
    now = time.time()
    with STATE_LOCK:
        JOB_STATE["state"] = "running"
        JOB_STATE["job_name"] = overall_name
        JOB_STATE["active_step"] = steps_spec[0]["step_key"]
        JOB_STATE["progress"] = 1
        JOB_STATE["stage_text"] = f"Bước 1/{total}: {first_name}..." if total > 1 else "Đang khởi chạy..."
        JOB_STATE["started_at"] = now
        JOB_STATE["elapsed_s"] = 0.0
        JOB_STATE["logs"] = []
        JOB_STATE["exit_code"] = None
        if reset_all:
            JOB_STATE["steps"] = empty_steps()
        else:
            for sp in steps_spec:
                JOB_STATE["steps"][sp["step_key"]] = empty_step()

    final_code = 0
    last_out = ""
    for idx, sp in enumerate(steps_spec):
        step_key = sp["step_key"]
        step_name = sp.get("job_name", step_key)
        cmd = sp["cmd"]
        extra_env = sp.get("extra_env") or {}
        step_start = time.time()

        with STATE_LOCK:
            JOB_STATE["active_step"] = step_key
            st = JOB_STATE["steps"][step_key]
            st["state"] = "running"
            st["progress"] = 2
            st["stage_text"] = "Đang khởi chạy..."
            st["started_at"] = step_start
            st["elapsed_s"] = 0.0
            st["logs"] = [f"$ {' '.join(cmd)}"]
            JOB_STATE["logs"].append(f"\n=== [{idx + 1}/{total}] {step_name} ===" if total > 1 else f"$ {' '.join(cmd)}")
            if total > 1:
                JOB_STATE["logs"].append(f"$ {' '.join(cmd)}")
            JOB_STATE["stage_text"] = f"Bước {idx + 1}/{total}: {step_name}" if total > 1 else "Đang khởi chạy..."

        code = -1
        try:
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            env["PYTHONIOENCODING"] = "utf-8"
            env["PYTHONUTF8"] = "1"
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
                        st = JOB_STATE["steps"][step_key]
                        st["progress"] = pct
                        if txt:
                            st["stage_text"] = txt
                        overall_pct = int(((idx + (pct / 100.0)) / total) * 100)
                        JOB_STATE["progress"] = max(1, min(99, overall_pct))
                        if txt:
                            JOB_STATE["stage_text"] = f"Bước {idx + 1}/{total}: {txt}" if total > 1 else txt
                    continue
                append_log(line, step_key=step_key)
            code = proc.wait()
        except Exception as exc:
            append_log(f"ERROR: {exc}", step_key=step_key)

        step_elapsed = round(max(0.0, time.time() - step_start), 1)
        with STATE_LOCK:
            st = JOB_STATE["steps"][step_key]
            st["elapsed_s"] = step_elapsed
            if code == 0:
                st["state"] = "done"
                st["progress"] = 100
                st["stage_text"] = "Hoàn thành ✓"
                if step_key in ("transcribe", "translate"):
                    JOB_STATE["srt_ts"] = time.time()
                if sp.get("output_path"):
                    last_out = sp["output_path"]
            else:
                st["state"] = "error"
                st["stage_text"] = f"Lỗi (code {code}) ✗"
                final_code = code
                break

    with STATE_LOCK:
        JOB_STATE["active_step"] = ""
        JOB_STATE["exit_code"] = final_code
        JOB_STATE["elapsed_s"] = round(max(0.0, time.time() - float(JOB_STATE["started_at"] or time.time())), 1)
        if final_code == 0:
            JOB_STATE["state"] = "done"
            JOB_STATE["progress"] = 100
            JOB_STATE["stage_text"] = f"{overall_name}: Hoàn thành ✓"
            if last_out:
                JOB_STATE["last_output"] = last_out
                JOB_STATE["last_output_ts"] = time.time()
        else:
            JOB_STATE["state"] = "error"
            JOB_STATE["stage_text"] = f"{overall_name}: Lỗi (code {final_code}) ✗"
    return final_code, last_out


def run_pipeline(steps_spec: list[dict], reset_all: bool = False) -> bool:
    """Execute one or multiple pipeline steps sequentially while updating per-step and overall state."""
    if not steps_spec:
        return False
    total = len(steps_spec)
    first_name = steps_spec[0].get("job_name", "Đang xử lý")
    overall_name = f"Chạy tự động ({total} bước)" if total > 1 else first_name

    with STATE_LOCK:
        if JOB_STATE["running"]:
            return False
        JOB_STATE["running"] = True

    def worker() -> None:
        try:
            _run_steps_sync(steps_spec, overall_name, reset_all=reset_all)
        finally:
            with STATE_LOCK:
                JOB_STATE["running"] = False

    threading.Thread(target=worker, daemon=True).start()
    return True


def run_job(
    cmd: list[str],
    output_path: str = "",
    extra_env: dict[str, str] | None = None,
    job_name: str = "Đang xử lý",
    step_key: str = "export",
) -> None:
    run_pipeline(
        [{"step_key": step_key, "job_name": job_name, "cmd": cmd, "extra_env": extra_env, "output_path": output_path}],
        reset_all=False,
    )


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'%3E%3Cdefs%3E%3ClinearGradient id='g' x1='0' y1='0' x2='1' y2='1'%3E%3Cstop offset='0%25' stop-color='%2322d3ee'/%3E%3Cstop offset='100%25' stop-color='%233b82f6'/%3E%3C/linearGradient%3E%3C/defs%3E%3Crect x='2' y='2' width='60' height='60' rx='14' fill='%230b1120' stroke='%2322d3ee' stroke-width='2.5'/%3E%3Cpolygon points='23,16 47,29 23,42' fill='url(%23g)'/%3E%3Crect x='14' y='46' width='36' height='4' rx='2' fill='%23e2e8f0'/%3E%3Crect x='21' y='53' width='22' height='3.5' rx='1.75' fill='%2322d3ee'/%3E%3C/svg%3E" />
<title>Video Translate Studio</title>
<style>
  :root {
    --bg: #0b1120;
    --panel: #131c2e;
    --subpanel: #0f172a;
    --border: #243247;
    --border-soft: rgba(148, 163, 184, 0.14);
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --primary: #0284c7;
    --primary-hover: #0ea5e9;
    --ok: #16a34a;
    --ok-hover: #22c55e;
    --purple: #7c3aed;
    --purple-hover: #8b5cf6;
  }
  * { box-sizing: border-box; font-family: 'Inter', system-ui, -apple-system, Segoe UI, Roboto, sans-serif; }
  body { margin: 0; background: var(--bg); color: var(--text); padding: 14px 20px 24px; min-height: 100vh; }
  .app { max-width: 1480px; margin: 0 auto; display: flex; flex-direction: column; gap: 12px; }

  .topbar { display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; }
  .topbar h1 { margin: 0; font-size: 19px; font-weight: 700; color: #f8fafc; display: flex; align-items: center; gap: 10px; }
  .pipe-bar { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 7px 12px; }
  .pipe-step { font-size: 11.5px; font-weight: 600; color: var(--muted); display: inline-flex; align-items: center; gap: 6px; padding: 3px 9px; border-radius: 999px; background: var(--subpanel); border: 1px solid var(--border-soft); }
  .pipe-step.ok { color: #e2e8f0; border-color: rgba(56, 189, 248, 0.35); background: rgba(56, 189, 248, 0.08); }
  .pipe-step.done { color: #86efac; border-color: rgba(34, 197, 94, 0.38); background: rgba(34, 197, 94, 0.1); }
  .pipe-sep { color: #475569; font-size: 11px; user-select: none; }

  .studio-cols { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; align-items: stretch; }
  .studio-col { background: var(--subpanel); border: 1px solid var(--border-soft); border-radius: 9px; padding: 11px 12px; display: flex; flex-direction: column; gap: 8px; min-width: 0; transition: opacity 0.2s ease, border-color 0.2s ease; }
  .studio-col.dimmed { opacity: 0.45; }
  .col-note { font-size: 11px; font-weight: 600; color: #fbbf24; display: none; }
  .studio-col.dimmed .col-note { display: inline-block; }
  .mode-tabs { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 6px; }
  .mode-btn { height: 34px; padding: 0 8px; font-size: 12px; font-weight: 600; background: #09101f; color: var(--muted); border: 1px solid var(--border); border-radius: 7px; }
  .mode-btn:hover { background: #172338; color: #e2e8f0; }
  .mode-btn.active { background: rgba(22, 163, 74, 0.22); color: #86efac; border-color: rgba(34, 197, 94, 0.65); }
  .recipe-bar { background: #070d1b; border: 1px solid rgba(56, 189, 248, 0.28); border-radius: 7px; padding: 7px 10px; font-size: 11.5px; color: #bae6fd; line-height: 1.4; }

  .status-dot { width: 9px; height: 9px; border-radius: 50%; background: #64748b; display: inline-block; flex-shrink: 0; }
  @keyframes pulse { 0% { opacity: 1; } 50% { opacity: 0.4; } 100% { opacity: 1; } }

  /* Balanced 2-column grid where each left/right pair shares exact row height */
  .grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; align-items: stretch; }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; display: flex; flex-direction: column; gap: 10px; min-width: 0; height: 100%; }
  .card.full { grid-column: 1 / -1; height: auto; }
  .card-head { display: flex; justify-content: space-between; align-items: center; gap: 10px; padding-bottom: 8px; border-bottom: 1px solid var(--border-soft); }
  .card-title { margin: 0; font-size: 14px; font-weight: 700; color: #f1f5f9; display: flex; align-items: center; gap: 8px; }
  .step-tag { font-family: ui-monospace, monospace; font-size: 11px; font-weight: 700; padding: 2px 7px; border-radius: 5px; background: rgba(56, 189, 248, 0.14); color: var(--accent); border: 1px solid rgba(56, 189, 248, 0.28); }
  .subbox { background: var(--subpanel); border: 1px solid var(--border-soft); border-radius: 8px; padding: 10px 12px; display: flex; flex-direction: column; gap: 8px; }
  .subbox-title { font-size: 11.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: var(--accent); }

  .row { display: flex; gap: 8px; flex-wrap: wrap; align-items: flex-end; }
  .form-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; align-items: end; }
  .form-3 { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px; align-items: end; }
  .form-4 { display: grid; grid-template-columns: 82px 1fr 1.1fr auto; gap: 8px; align-items: end; }
  .form-whisper { display: grid; grid-template-columns: 1fr 1.35fr 1.1fr auto; gap: 8px; align-items: end; }
  label { font-size: 11.5px; font-weight: 500; color: var(--muted); display: flex; flex-direction: column; gap: 4px; min-width: 0; }
  label.inline-check { flex-direction: row; align-items: center; gap: 7px; font-size: 12px; color: var(--text); background: var(--subpanel); border: 1px solid var(--border); border-radius: 7px; padding: 5px 10px; min-height: 34px; cursor: pointer; line-height: 1.25; }
  label.inline-check input { width: auto; height: auto; margin: 0; accent-color: var(--accent); }
  input, select, textarea { width: 100%; background: #09101f; color: var(--text); border: 1px solid var(--border); border-radius: 7px; padding: 0 9px; font-size: 12.5px; outline: none; }
  input:not([type="checkbox"]):not([type="file"]), select { height: 34px; }
  input:focus, select:focus, textarea:focus { border-color: var(--accent); }
  textarea { padding: 7px 9px; resize: vertical; line-height: 1.4; min-height: 54px; }
  input[type="file"] { padding: 4px 8px; height: 34px; font-size: 12px; color: var(--muted); cursor: pointer; }
  input[type="file"]::file-selector-button { background: #263449; color: #e2e8f0; border: none; border-radius: 5px; padding: 4px 10px; margin-right: 10px; font-size: 12px; font-weight: 600; cursor: pointer; }
  input[type="file"]::file-selector-button:hover { background: #334155; }

  button { height: 34px; background: var(--primary); color: #fff; border: none; border-radius: 7px; padding: 0 12px; font-size: 12.5px; font-weight: 600; cursor: pointer; white-space: nowrap; }
  button:hover { background: var(--primary-hover); }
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

  .canvas-stage { flex: 1 1 0; background: #020617; border: 1px solid var(--border); border-radius: 8px; padding: 8px; display: flex; justify-content: center; align-items: center; min-height: 230px; }
  .canvas-wrap { position: relative; display: inline-flex; justify-content: center; align-items: center; max-width: 100%; max-height: 100%; border-radius: 6px; overflow: hidden; }
  #srcVideo { display: none; width: auto; height: auto; max-width: 100%; max-height: 330px; min-height: 0; flex: initial; border: none; border-radius: 0; background: #000; }
  #frameCanvas { display: block; max-width: 100%; max-height: 330px; width: auto; height: auto; cursor: crosshair; }
  #frameCanvas.overlay { position: absolute; inset: 0; width: 100%; height: 100%; max-height: none; }
  .seek-bar { display: flex; align-items: center; gap: 8px; }
  .seek-bar input[type="range"] { flex: 1; height: 6px; padding: 0; border: none; background: transparent; accent-color: var(--accent); cursor: pointer; }
  video { width: 100%; flex: 1 1 0; min-height: 210px; max-height: 290px; border-radius: 8px; background: #020617; border: 1px solid var(--border); }

  .srt-scroll { flex: 1 1 0; min-height: 280px; overflow-y: auto; border: 1px solid var(--border); border-radius: 8px; background: #09101f; }
  .srt-table { width: 100%; border-collapse: collapse; font-size: 12px; }
  .srt-table thead th { position: sticky; top: 0; background: #131c2e; z-index: 1; color: var(--muted); font-weight: 600; }
  .srt-table th, .srt-table td { border-bottom: 1px solid var(--border-soft); padding: 6px 8px; text-align: left; vertical-align: middle; }
  .srt-table td:first-child { font-family: ui-monospace, monospace; font-size: 11px; color: var(--muted); white-space: nowrap; }
  .srt-table input { width: 100%; height: 30px; font-size: 12px; padding: 0 8px; background: #0f172a; }

  .srt-scroll::-webkit-scrollbar, .step-log::-webkit-scrollbar { width: 7px; height: 7px; }
  .srt-scroll::-webkit-scrollbar-thumb, .step-log::-webkit-scrollbar-thumb { background: #334155; border-radius: 999px; }

  .run-all-bar { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .run-all-bar select { width: auto; min-width: 175px; }
  .run-all-btn { background: linear-gradient(135deg, #0ea5e9, #2563eb); padding: 0 15px; box-shadow: 0 4px 14px rgba(14, 165, 233, 0.28); }
  .run-all-btn:hover { background: linear-gradient(135deg, #38bdf8, #3b82f6); }

  .step-monitor { background: #070d1b; border: 1px solid var(--border); border-radius: 7px; padding: 7px 9px; display: flex; flex-direction: column; gap: 5px; margin-top: 2px; }
  .step-monitor.running { border-color: rgba(56, 189, 248, 0.55); }
  .step-monitor.done { border-color: rgba(34, 197, 94, 0.5); }
  .step-monitor.error { border-color: rgba(239, 68, 68, 0.65); }
  .step-monitor-head { display: flex; justify-content: space-between; align-items: center; gap: 8px; font-size: 11.5px; }
  .step-monitor-left { display: flex; align-items: center; gap: 6px; min-width: 0; flex: 1; }
  .step-stage { color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .step-monitor.running .status-dot { background: #38bdf8; box-shadow: 0 0 0 3px rgba(56, 189, 248, 0.22); animation: pulse 1.2s infinite; }
  .step-monitor.done .status-dot { background: #22c55e; }
  .step-monitor.error .status-dot { background: #ef4444; }
  .step-track { width: 100%; height: 5px; background: #020617; border-radius: 999px; overflow: hidden; }
  .step-fill { height: 100%; width: 0%; background: linear-gradient(90deg, #0284c7, #38bdf8); transition: width 0.25s ease; border-radius: 999px; }
  .step-monitor.done .step-fill { background: linear-gradient(90deg, #16a34a, #4ade80); }
  .step-monitor.error .step-fill { background: #ef4444; }
  .step-log { background: #030712; color: #cbd5e1; border: 1px solid rgba(51, 65, 85, 0.55); border-radius: 5px; padding: 5px 7px; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 11px; line-height: 1.38; height: 48px; overflow-y: auto; margin: 0; white-space: pre-wrap; }
  .batch-box { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 10px 14px; }
  .batch-scroll { max-height: 185px; overflow-y: auto; border: 1px solid var(--border); border-radius: 8px; background: var(--subpanel); margin-top: 8px; }
  .batch-table { width: 100%; border-collapse: collapse; font-size: 12px; }
  .batch-table th, .batch-table td { padding: 6px 8px; border-bottom: 1px solid rgba(51, 65, 85, 0.5); text-align: left; }
  .batch-table th { position: sticky; top: 0; background: #0f172a; color: var(--muted); font-size: 11px; }
  .b-badge { font-size: 11px; font-weight: 600; padding: 2px 7px; border-radius: 999px; display: inline-block; }
  .b-pending { background: rgba(148,163,184,0.14); color: #cbd5e1; }
  .b-running { background: rgba(56,189,248,0.18); color: #38bdf8; }
  .b-done { background: rgba(34,197,94,0.18); color: #4ade80; }
  .b-error { background: rgba(239,68,68,0.18); color: #f87171; }

  @media (max-width: 1120px) {
    .grid, .studio-cols { grid-template-columns: 1fr; }
    .form-4, .form-whisper, .form-3, .form-2 { grid-template-columns: 1fr; }
  }
</style>
</head>
<body>
<div class="app">
  <div class="topbar">
    <h1>Video Translate Studio <span class="pill" id="statusPill">Sẵn sàng</span></h1>
    <div class="run-all-bar">
      <select id="runAllMode" onchange="setOutputMode(this.value)">
        <option value="dub" selected>Đầu ra: Lồng tiếng MP4</option>
        <option value="sub">Đầu ra: VietSub MP4</option>
        <option value="audio">Đầu ra: Audio MP3</option>
      </select>
      <button class="secondary" data-job-btn="1" onclick="runAll('translate')">↻ Dịch lại &amp; Xuất</button>
      <button class="run-all-btn" data-job-btn="1" onclick="runAll('transcribe')">▶ Chạy tất cả</button>
    </div>
  </div>

  <div class="pipe-bar">
    <span id="pipeVid" class="pipe-step">1. Video: Chưa chọn</span>
    <span class="pipe-sep">→</span>
    <span id="pipeSrc" class="pipe-step">2. Thoại gốc: —</span>
    <span class="pipe-sep">→</span>
    <span id="pipeVi" class="pipe-step">3. Phụ đề Việt: —</span>
    <span class="pipe-sep">→</span>
    <span id="pipeOut" class="pipe-step">4. Thành phẩm: —</span>
    <button class="secondary" type="button" onclick="const bp=document.getElementById('batchPanel');bp.open=!bp.open;if(bp.open)bp.scrollIntoView({behavior:'smooth',block:'nearest'});" style="margin-left:auto;height:28px;padding:0 10px;font-size:11.5px;">📦 Hàng loạt</button>
  </div>

  <details id="batchPanel" class="batch-box">
    <summary style="cursor:pointer;display:flex;justify-content:space-between;align-items:center;gap:10px;font-size:13px;font-weight:700;color:#e2e8f0;user-select:none;">
      <span>📦 Hàng đợi làm hàng loạt (Batch Queue) <span id="batchCountPill" class="pill" style="margin-left:6px;">0 video</span></span>
      <span id="batchSummaryPill" class="pill">Chưa chạy</span>
    </summary>
    <div style="margin-top:10px;display:flex;flex-direction:column;gap:8px;">
      <div class="row" style="gap:6px;">
        <input type="file" id="batchFileInput" accept="video/*" multiple style="display:none" onchange="uploadBatchFiles(this.files)" />
        <button class="secondary" type="button" onclick="document.getElementById('batchFileInput').click()">Chọn nhiều file</button>
        <button class="secondary" type="button" onclick="addActiveToBatch()">+ Video đang mở</button>
        <button class="secondary" type="button" onclick="addAllWorkspaceToBatch()">+ Tất cả Workspace</button>
        <button class="secondary" type="button" onclick="toggleUrlPasteBox()">+ Dán link URL</button>
        <label class="inline-check" style="margin-left:4px;"><input type="checkbox" id="batchAutoMask" checked /> Tự khoanh sub từng video</label>
        <select id="batchFromStep" style="width:auto;min-width:140px;">
          <option value="transcribe" selected>Từ đầu (Tách → Dịch → Xuất)</option>
          <option value="translate">Dịch lại &amp; Xuất</option>
        </select>
        <button class="run-all-btn" data-job-btn="1" type="button" onclick="startBatch()">▶ Chạy hàng loạt</button>
        <button id="batchStopBtn" class="danger" type="button" onclick="stopBatch()" style="display:none;">⏹ Dừng sau video này</button>
        <button class="secondary" type="button" onclick="clearBatch(true)">Dọn đã xong</button>
        <button class="secondary" type="button" onclick="clearBatch(false)">Xóa hết</button>
      </div>
      <div id="batchUrlWrap" style="display:none;gap:6px;align-items:flex-end;" class="row">
        <label style="flex:1;">Danh sách link YouTube / TikTok / Douyin / Bilibili (mỗi link 1 dòng)
          <textarea id="batchUrlsInput" rows="2" placeholder="https://..." style="min-height:46px;"></textarea>
        </label>
        <button class="secondary" type="button" onclick="addBatchUrls()">Thêm link</button>
      </div>
      <div class="batch-scroll">
        <table class="batch-table">
          <thead><tr><th style="width:36px;">#</th><th style="width:34%;">Video / Link</th><th style="width:120px;">Trạng thái</th><th>Tiến trình / Kết quả</th><th style="width:110px;">Thao tác</th></tr></thead>
          <tbody id="batchBody"><tr><td colspan="5" style="color:var(--muted);text-align:center;">Chưa có video nào trong hàng đợi.</td></tr></tbody>
        </table>
      </div>
    </div>
  </details>

  <div class="grid">
    <!-- HÀNG 1 TRÁI: VIDEO & VÙNG CHE -->
    <div class="card">
      <div class="card-head">
        <h2 class="card-title"><span class="step-tag">01</span> Video nguồn &amp; Vùng che chữ</h2>
        <span class="pill" id="videoPathPill">Chưa có video</span>
      </div>

      <div class="row">
        <label style="flex:1;min-width:180px;">Video
          <select id="projectSelect" onchange="switchProject()"></select>
        </label>
        <button class="secondary" data-job-btn="1" type="button" onclick="cleanupProject()" title="Xóa cache Demucs và file tạm, giữ lại SRT, video nguồn và thành phẩm cuối">Dọn tạm</button>
        <button class="danger" type="button" onclick="deleteCurrentProject()">Xóa</button>
      </div>

      <div class="row">
        <label style="flex:1;min-width:200px;">Tải video mới (chọn 1 hoặc nhiều file)
          <input type="file" id="fileInput" accept="video/*" multiple />
        </label>
        <button data-job-btn="1" onclick="uploadVideo()">Tải lên</button>
      </div>

      <div class="canvas-stage">
        <div class="canvas-wrap">
          <video id="srcVideo" muted playsinline preload="metadata"></video>
          <canvas id="frameCanvas" width="640" height="360"></canvas>
        </div>
      </div>

      <div class="seek-bar">
        <button id="srcPlayBtn" class="secondary" type="button" onclick="toggleSrcPlay()" style="width:36px;padding:0;">▶</button>
        <input type="range" id="srcSeek" min="0" max="100" step="0.05" value="0" />
        <span id="srcTimeLabel" class="pill">00:00 / 00:00</span>
        <button id="detectLongestBtn" class="secondary" type="button" onclick="detectLongestSub()">Tìm &amp; khoanh sub</button>
      </div>

      <div class="form-4">
        <label>Giây mẫu
          <input type="number" id="frameTime" value="2.0" step="0.1" min="0" />
        </label>
        <label>Kiểu che vùng chọn
          <select id="maskMode" title="Chỉ che trong khung tọa độ đã khoanh">
            <option value="none">Không che</option>
            <option value="blur" selected>Làm mờ vùng chọn · Theo timeline sub</option>
            <option value="blur_always">Làm mờ vùng chọn · Cố định cả video (All-time)</option>
            <option value="box">Hộp tối vùng chọn · Theo timeline sub</option>
            <option value="box_always">Hộp tối vùng chọn · Cố định cả video (All-time)</option>
          </select>
        </label>
        <label>Tọa độ (x, y, w, h)
          <input type="text" id="maskBox" value="0.05,0.75,0.90,0.14" />
        </label>
        <button class="secondary" onclick="loadFrame()">Tới giây</button>
      </div>
    </div>

    <!-- HÀNG 1 PHẢI: TÁCH THOẠI & DỊCH -->
    <div class="card">
      <div class="card-head">
        <h2 class="card-title"><span class="step-tag">02</span> Tách thoại &amp; Dịch phụ đề</h2>
      </div>

      <div class="subbox">
        <div class="subbox-title">Whisper</div>
        <div class="form-whisper">
          <label>Ngôn ngữ
            <select id="srcLang">
              <option value="zh" selected>Trung (zh)</option>
              <option value="en">Anh (en)</option>
              <option value="ja">Nhật (ja)</option>
              <option value="ko">Hàn (ko)</option>
              <option value="">Tự động</option>
            </select>
          </label>
          <label>Model
            <select id="whisperModel">
              <option value="tiny">tiny (Rất nhanh, nhẹ)</option>
              <option value="small" selected>small (Cân bằng)</option>
              <option value="medium">medium (Chuẩn hơn)</option>
              <option value="large-v3">large-v3 (Nặng, cần GPU)</option>
            </select>
          </label>
          <label>Thiết bị
            <select id="device">
              <option value="auto" selected>auto (Tự chọn)</option>
              <option value="cpu">cpu (Máy thường)</option>
              <option value="cuda">cuda (GPU NVIDIA)</option>
            </select>
          </label>
          <button data-job-btn="1" onclick="runTranscribe()">Tách thoại</button>
        </div>
        <div class="row" style="margin-bottom:6px;gap:12px;">
          <label class="inline-check" title="Chạy Demucs 1 lần, dùng chung vocal sạch cho Whisper và nhạc nền cho Lồng tiếng"><input type="checkbox" id="sepVocalsTranscribe" onchange="syncSepVocals(this.checked)" /> Lọc nhạc nền (Demucs)</label>
          <label class="inline-check" title="Phân tích giọng nói gốc bằng CAM++ ONNX để tự tách Người 1 / Người 2 / Người 3... kể cả 2 người cùng giới"><input type="checkbox" id="diarizeAudio" checked /> Tách người nói (Audio)</label>
        </div>
        <div id="stepBox-transcribe" class="step-monitor">
          <div class="step-monitor-head">
            <div class="step-monitor-left">
              <span class="status-dot"></span>
              <span id="stepStage-transcribe" class="step-stage">Chờ</span>
            </div>
            <div style="display:flex;align-items:center;gap:6px;">
              <span id="stepTimer-transcribe" class="pill">00:00</span>
              <span id="stepPct-transcribe" class="pill">0%</span>
            </div>
          </div>
          <div class="step-track"><div id="stepFill-transcribe" class="step-fill"></div></div>
          <pre id="stepLog-transcribe" class="step-log"></pre>
        </div>
      </div>

      <div class="subbox" style="flex:1;">
        <div class="subbox-title">Dịch thuật</div>
        <div class="form-2">
          <label>Công cụ
            <select id="trBackend" onchange="toggleTranslateFields()">
              <option value="gemini" selected>Gemini API (Hiểu ngữ cảnh)</option>
              <option value="google">Google Dịch (Miễn phí)</option>
              <option value="ollama">Ollama (Local offline)</option>
            </select>
          </label>
          <label id="geminiModelWrap">Model
            <select id="geminiModel">
              <option value="gemini-3.5-flash-lite" selected>gemini-3.5-flash-lite (Nhanh, Free OK)</option>
              <option value="gemini-3.5-flash">gemini-3.5-flash (Cân bằng)</option>
              <option value="gemini-3.8-flash">gemini-3.8-flash (Thế hệ mới)</option>
              <option value="gemini-3.1-flash-lite">gemini-3.1-flash-lite (Dự phòng)</option>
              <option value="gemini-pro-latest">gemini-pro-latest (Pro, cần trả phí)</option>
            </select>
          </label>
          <label id="ollamaModelWrap" style="display:none;">Model
            <input type="text" id="ollamaModel" value="qwen2.5:7b" />
          </label>
        </div>

        <div class="row">
          <label id="geminiKeyWrap" style="flex:1;min-width:180px;">API Key
            <input type="password" id="geminiKey" placeholder="AIza..." />
          </label>
          <input type="file" id="envFileInput" accept=".env,.txt,.json" style="display:none;" onchange="uploadEnvFile()" />
          <button id="uploadEnvBtn" class="secondary" type="button" onclick="document.getElementById('envFileInput').click()">Nạp .env</button>
          <button id="checkGeminiBtn" class="secondary" type="button" onclick="checkGeminiApi()">Kiểm tra</button>
          <span id="apiCheckStatus" class="pill" style="display:none;margin-bottom:6px;"></span>
        </div>

        <div class="row">
          <label id="genreWrap" style="flex:1;min-width:200px;">Văn phong
            <select id="trGenre">
              <option value="auto" selected>Tự động (Theo ngữ cảnh SRT)</option>
              <option value="đời thường / ngôn tình / drama tình cảm (xưng hô anh - em, tôi - cô tự nhiên)">Drama / Ngôn tình (anh - em)</option>
              <option value="tu tiên / cổ trang (huynh - muội, tại hạ - các hạ, sư phụ - đồ nhi)">Tu tiên / Cổ trang (huynh - muội)</option>
              <option value="công sở / đời thường hài hước, bắt trend TikTok tự nhiên">Hài hước / Đời thường (tự nhiên)</option>
              <option value="thú cưng nhân hóa hài hước (con sen - trẫm - tui)">Thú cưng (con sen - trẫm)</option>
              <option value="kinh dị / tâm linh, câu ngắn dứt khoát lạnh gáy">Kinh dị / Tâm linh (ngắn, rợn)</option>
              <option value="review / thuyết minh kiến thức mạch lạc, nhấn hook">Review / Thuyết minh (mạch lạc)</option>
            </select>
          </label>
          <button class="secondary" type="button" onclick="loadSrts()">Tải lại SRT</button>
          <button data-job-btn="1" type="button" onclick="runTranslate()">Dịch phụ đề</button>
        </div>

        <div id="customPromptWrap">
          <label>Prompt riêng
            <textarea id="customPrompt" rows="2" placeholder="Nhập yêu cầu ngữ cảnh hoặc xưng hô riêng..."></textarea>
          </label>
        </div>
        <div class="row" style="margin:6px 0;">
          <label class="inline-check" style="flex:1;" title="Chỉ dùng khi không tách người nói bằng Audio ở trên (Gemini đoán Nam/Nữ từ chữ)"><input type="checkbox" id="detectRoles" /> Đoán Nam/Nữ từ chữ</label>
          <label class="inline-check" style="flex:1;" title="Tự viết 3 tiêu đề, mô tả và hashtag lưu thành post_info.txt"><input type="checkbox" id="genPostInfo" checked /> Tạo Title &amp; Hashtag</label>
        </div>
        <div id="stepBox-translate" class="step-monitor">
          <div class="step-monitor-head">
            <div class="step-monitor-left">
              <span class="status-dot"></span>
              <span id="stepStage-translate" class="step-stage">Chờ</span>
            </div>
            <div style="display:flex;align-items:center;gap:6px;">
              <span id="stepTimer-translate" class="pill">00:00</span>
              <span id="stepPct-translate" class="pill">0%</span>
            </div>
          </div>
          <div class="step-track"><div id="stepFill-translate" class="step-fill"></div></div>
          <pre id="stepLog-translate" class="step-log"></pre>
        </div>
      </div>
    </div>

    <!-- HÀNG 2 FULL WIDTH: BẢNG PHỤ ĐỀ -->
    <div class="card full">
      <div class="card-head">
        <h2 class="card-title"><span class="step-tag">03</span> Phụ đề (vi.srt) <span id="srtCountPill" class="pill" style="display:none;"></span> <span id="speakerSummaryPill" class="pill" style="display:none;color:#38bdf8;"></span></h2>
        <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;">
          <span id="srtStatusPill" class="pill" style="display:none;"></span>
          <a id="srtDownload" href="#" style="display:none;font-size:12px;color:#38bdf8;font-weight:600;text-decoration:none;">⬇ Tải vi.srt</a>
          <button class="secondary" data-job-btn="1" type="button" onclick="runDiarizeNow()" title="Quét âm thanh gốc bằng CAM++ ONNX để tách S1, S2, S3... kể cả 2 người cùng giới">🎙 Tách người nói</button>
          <button class="secondary" onclick="saveViSrt(false)">Cập nhật vi.srt</button>
        </div>
      </div>
      <div class="srt-scroll" style="max-height:360px;">
        <table class="srt-table">
          <thead><tr><th style="width:125px">Thời gian</th><th style="width:68px">Vai</th><th style="width:42%">Gốc</th><th>Tiếng Việt</th></tr></thead>
          <tbody id="srtBody"></tbody>
        </table>
      </div>
    </div>

    <!-- HÀNG 3 FULL WIDTH: CẤU HÌNH XUẤT CHUNG (TẤT CẢ MỤC BẬT SẼ GỘP VÀO 1 FILE XUẤT) -->
    <div class="card full" id="exportConfigBox">
      <div class="card-head">
        <h2 class="card-title"><span class="step-tag">04</span> Cấu hình Xuất thành phẩm <span class="pill" style="color:#7dd3fc;">Dùng chung toàn bộ tùy chọn đang bật bên dưới</span></h2>
      </div>

      <div class="studio-cols">
        <!-- CỘT 1: GIỌNG ĐỌC & ÂM THANH -->
        <div id="colVoiceWrap" class="studio-col">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
            <span class="subbox-title">🎙 Giọng đọc &amp; Âm thanh</span>
            <span id="voiceColNote" class="col-note">Đang giữ tiếng gốc Video</span>
          </div>
          <div id="voiceAiInner" style="display:flex;flex-direction:column;gap:8px;">
            <div class="form-3">
              <label>Engine giọng
                <select id="ttsEngine" onchange="toggleTtsFields()">
                  <option value="edge" selected>Edge-TTS (Miễn phí)</option>
                  <option value="gemini-lite">Gemini 3.8 Lite TTS</option>
                  <option value="gemini-flash">Gemini 3.8 Flash TTS</option>
                </select>
              </label>
              <label id="edgeVoiceWrap">Giọng Edge-TTS
                <select id="voice">
                  <option value="vi-VN-NamMinhNeural" selected>Nam Minh (Nam)</option>
                  <option value="vi-VN-HoaiMyNeural">Hoài My (Nữ)</option>
                </select>
              </label>
              <label id="geminiVoiceWrap" style="display:none;">Giọng Gemini TTS
                <select id="geminiVoice" onchange="toggleTtsFields()">
                  <option value="custom" selected>✨ Tự mô tả giọng</option>
                  <option value="Kore">Kore (Nữ ấm áp)</option>
                  <option value="Aoede">Aoede (Nữ sáng rõ)</option>
                  <option value="Zephyr">Zephyr (Nữ trẻ trung)</option>
                  <option value="Leda">Leda (Nữ nhẹ nhàng)</option>
                  <option value="Charon">Charon (Nam trầm)</option>
                  <option value="Puck">Puck (Nam năng động)</option>
                  <option value="Fenrir">Fenrir (Nam mạnh mẽ)</option>
                  <option value="Orus">Orus (Nam điềm đạm)</option>
                </select>
              </label>
              <label>Tốc độ
                <input type="text" id="voiceRate" value="+5%" />
              </label>
            </div>
            <div id="geminiVoiceDesignWrap" style="display:none;flex-direction:column;gap:6px;">
              <div class="row" style="align-items:flex-end;">
                <label id="voicePromptLabel" style="flex:2;min-width:150px;">Mô tả giọng (Voice Design)
                  <input type="text" id="voicePrompt" placeholder="VD: Giọng nam trầm ấm, rõ ràng" />
                </label>
                <label style="flex:1;min-width:100px;">Diễn cảm
                  <input type="text" id="voiceStyle" placeholder="VD: tự nhiên" />
                </label>
                <button class="secondary" type="button" onclick="previewGeminiVoice()">Nghe thử</button>
              </div>
            </div>
            <div class="row">
              <label class="inline-check" style="flex:1 1 155px;" title="Đọc đa giọng theo từng người nói S1/S2/S3 ở bảng phụ đề"><input type="checkbox" id="multiVoice" /> Đa giọng theo nhân vật</label>
              <label class="inline-check" style="flex:1 1 130px;"><input type="checkbox" id="sepVocals" onchange="syncSepVocals(this.checked)" /> Tách nhạc nền</label>
            </div>
            <details id="speakerVoiceBox" style="display:none;border:1px solid var(--border);border-radius:8px;padding:7px 10px;background:rgba(9,16,31,0.75);">
              <summary style="cursor:pointer;font-size:12px;font-weight:600;color:#38bdf8;user-select:none;">🎙 Gán giọng từng nhân vật (<span id="speakerCountBadge">0</span>)</summary>
              <div id="speakerVoiceRows" style="display:flex;flex-direction:column;gap:6px;margin-top:8px;"></div>
            </details>
          </div>
          <div style="border-top:1px solid var(--border-soft);padding-top:8px;display:flex;flex-direction:column;gap:8px;margin-top:auto;">
            <div class="form-2">
              <label>Thay nhạc nền (BGM)
                <div style="display:flex;gap:4px;">
                  <select id="bgmMode" style="flex:1;">
                    <option value="keep">Giữ nhạc gốc / Demucs</option>
                    <option id="optBgmCustom" value="custom">Thay file nhạc riêng</option>
                  </select>
                  <input type="file" id="bgmFileInput" accept="audio/*" style="display:none" onchange="uploadStudioAsset('bgm', this)" />
                  <button class="secondary" type="button" onclick="document.getElementById('bgmFileInput').click()" title="Tải file nhạc nền MP3/WAV/M4A">Chọn</button>
                </div>
              </label>
              <label>Âm lượng BGM + Âm chuẩn
                <div style="display:flex;gap:6px;align-items:center;">
                  <input type="number" id="bgmVolume" value="0.30" min="0.0" max="2.0" step="0.05" style="width:74px;" />
                  <label class="inline-check" style="flex:1;" title="Chuẩn hóa độ lớn âm thanh EBU R128 (-14 LUFS)"><input type="checkbox" id="loudnorm" /> -14 LUFS</label>
                </div>
              </label>
            </div>
          </div>
        </div>

        <!-- CỘT 2: HÌNH ẢNH, KHUNG & THƯƠNG HIỆU -->
        <div id="colVisualWrap" class="studio-col">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
            <span class="subbox-title">🎨 Hình ảnh · Khung · Thương hiệu</span>
            <span class="col-note">Chỉ áp dụng cho Video MP4</span>
          </div>
          <div class="form-3" style="align-items:end;">
            <label>Khung hình
              <select id="layoutMode">
                <option value="keep">Giữ tỉ lệ gốc</option>
                <option value="16x9">16:9 (1920×1080)</option>
                <option value="9x16">9:16 (1080×1920)</option>
                <option value="1x1">1:1 (1080×1080)</option>
              </select>
            </label>
            <label>Cắt viền (%)
              <input type="number" id="cropPct" value="0" min="0" max="15" step="1" />
            </label>
            <label class="inline-check"><input type="checkbox" id="autoCrop" /> Cắt viền đen</label>
          </div>
          <div class="form-2" style="align-items:end;">
            <label>Tiêu đề đầu video (tuỳ chọn)
              <input type="text" id="titleBanner" placeholder="VD: Tập 01 · Mở đầu..." />
            </label>
            <label>Hiện (giây, 0 = suốt video)
              <input type="number" id="titleSec" value="4.0" min="0" max="120" step="0.5" />
            </label>
          </div>
          <div class="form-2" style="align-items:end;">
            <label>Logo / Watermark
              <div style="display:flex;gap:4px;">
                <select id="watermarkMode" style="flex:1;">
                  <option value="none">Không gắn</option>
                  <option value="text">Chữ tên kênh</option>
                  <option id="optLogoCustom" value="custom">Ảnh PNG riêng</option>
                </select>
                <input type="file" id="logoFileInput" accept="image/*" style="display:none" onchange="uploadStudioAsset('logo', this)" />
                <button class="secondary" type="button" onclick="document.getElementById('logoFileInput').click()" title="Tải ảnh logo PNG/JPG">Chọn</button>
              </div>
            </label>
            <label>Chữ watermark
              <input type="text" id="watermarkText" placeholder="Tên kênh..." />
            </label>
          </div>
          <div class="form-3" style="align-items:end;">
            <label>Vị trí góc
              <select id="watermarkPos">
                <option value="top-right">Trên phải</option>
                <option value="top-left">Trên trái</option>
                <option value="bottom-right">Dưới phải</option>
                <option value="bottom-left">Dưới trái</option>
              </select>
            </label>
            <label>Độ mờ
              <input type="number" id="watermarkOpacity" value="0.75" min="0.1" max="1.0" step="0.05" />
            </label>
            <label>Bộ lọc màu
              <select id="colorPreset" onchange="applyColorPreset()">
                <option value="none">Gốc</option>
                <option value="vivid">Vivid</option>
                <option value="cinema">Cinema</option>
                <option value="crisp">Crisp</option>
                <option value="warm">Warm</option>
              </select>
            </label>
          </div>
          <div class="form-4">
            <label>Sáng
              <input type="number" id="colBrightness" value="0" min="-0.5" max="0.5" step="0.01" />
            </label>
            <label>Tương phản
              <input type="number" id="colContrast" value="1.0" min="0.5" max="2.0" step="0.02" />
            </label>
            <label>Bão hòa
              <input type="number" id="colSaturation" value="1.0" min="0.0" max="2.5" step="0.05" />
            </label>
            <label>Độ nét
              <input type="number" id="colSharpness" value="0.0" min="0.0" max="1.5" step="0.05" />
            </label>
          </div>
        </div>

        <!-- CỘT 3: INTRO / OUTRO / METADATA & XUẤT FILE -->
        <div id="colPackWrap" class="studio-col">
          <div class="subbox-title">🎬 Đóng gói &amp; Xuất file</div>
          <div class="form-2">
            <label>Intro · <a href="#" onclick="previewDemoBumper('intro');return false;" style="color:#38bdf8;text-decoration:none;">Xem demo</a>
              <div style="display:flex;gap:4px;">
                <select id="introMode" style="flex:1;">
                  <option value="none">Không ghép</option>
                  <option value="demo">Demo (2.2s)</option>
                  <option id="optIntroCustom" value="custom">File riêng</option>
                </select>
                <input type="file" id="introFileInput" accept="video/*" style="display:none" onchange="uploadStudioAsset('intro', this)" />
                <button class="secondary" type="button" onclick="document.getElementById('introFileInput').click()" title="Tải video Intro riêng">Chọn</button>
              </div>
            </label>
            <label>Outro · <a href="#" onclick="previewDemoBumper('outro');return false;" style="color:#38bdf8;text-decoration:none;">Xem demo</a>
              <div style="display:flex;gap:4px;">
                <select id="outroMode" style="flex:1;">
                  <option value="none">Không ghép</option>
                  <option value="demo">Demo (2.2s)</option>
                  <option id="optOutroCustom" value="custom">File riêng</option>
                </select>
                <input type="file" id="outroFileInput" accept="video/*" style="display:none" onchange="uploadStudioAsset('outro', this)" />
                <button class="secondary" type="button" onclick="document.getElementById('outroFileInput').click()" title="Tải video Outro riêng">Chọn</button>
              </div>
            </label>
          </div>
          <div class="form-3" style="align-items:end;">
            <label>Keyframe (GOP)
              <select id="keyframeSec">
                <option value="0">Mặc định</option>
                <option value="1">1 giây</option>
                <option value="2">2 giây (Web)</option>
                <option value="4">4 giây</option>
              </select>
            </label>
            <label>Fade (s)
              <input type="number" id="fadeSec" value="0" min="0" max="2.0" step="0.1" />
            </label>
            <label class="inline-check"><input type="checkbox" id="withSub" checked /> Kèm VietSub</label>
          </div>
          <div class="form-3" style="align-items:end;">
            <label class="inline-check"><input type="checkbox" id="cleanMetadata" checked /> Xóa meta gốc</label>
            <label>Title file
              <input type="text" id="metaTitle" placeholder="VD: Tập 01..." />
            </label>
            <label>Tác giả / Kênh
              <input type="text" id="metaAuthor" placeholder="Tên kênh..." />
            </label>
          </div>

          <div style="border-top:1px solid var(--border-soft);padding-top:8px;display:flex;flex-direction:column;gap:7px;margin-top:auto;">
            <div class="mode-tabs">
              <button type="button" class="mode-btn active" data-omode="dub" onclick="setOutputMode('dub')">🎬 Lồng tiếng MP4</button>
              <button type="button" class="mode-btn" data-omode="sub" onclick="setOutputMode('sub')">💬 VietSub MP4</button>
              <button type="button" class="mode-btn" data-omode="audio" onclick="setOutputMode('audio')">🎵 Audio MP3</button>
            </div>
            <div id="activeRecipeSummary" class="recipe-bar">Sẽ xuất Lồng tiếng MP4 gồm: Edge-TTS · Kèm VietSub · Giữ nguyên hình ảnh</div>
            <button id="exportMainBtn" class="success" data-job-btn="1" onclick="runSelectedExport()" style="height:38px;font-size:13px;">🚀 Xuất Thành phẩm ngay</button>
          </div>
        </div>
      </div>

      <div id="stepBox-export" class="step-monitor">
        <div class="step-monitor-head">
          <div class="step-monitor-left">
            <span class="status-dot"></span>
            <span id="stepStage-export" class="step-stage">Chờ</span>
          </div>
          <div style="display:flex;align-items:center;gap:6px;">
            <span id="stepTimer-export" class="pill">00:00</span>
            <span id="stepPct-export" class="pill">0%</span>
          </div>
        </div>
        <div class="step-track"><div id="stepFill-export" class="step-fill"></div></div>
        <pre id="stepLog-export" class="step-log"></pre>
      </div>
    </div>

    <!-- HÀNG 4 TRÁI: XEM TRƯỚC KẾT QUẢ -->
    <div class="card">
      <div class="card-head">
        <h2 class="card-title"><span class="step-tag">05</span> Xem trước &amp; Tải kết quả</h2>
        <a id="outDownload" href="#" style="display:none;font-size:12.5px;color:#38bdf8;font-weight:700;text-decoration:none;">⬇ Tải kết quả</a>
      </div>
      <video id="outVideo" controls></video>
      <audio id="outAudio" controls style="width:100%;display:none;"></audio>
      <span id="outLink" style="font-size:12px;color:var(--muted);">Chưa có file thành phẩm nào được xuất.</span>
    </div>

    <!-- HÀNG 4 PHẢI: BÀI ĐĂNG MXH -->
    <div class="card">
      <div class="card-head">
        <h2 class="card-title"><span class="step-tag">06</span> Bài đăng MXH (Title · Mô tả · Hashtag)</h2>
        <div style="display:flex;gap:6px;">
          <button class="secondary" type="button" onclick="generatePostInfoNow()">✨ Tạo ngay</button>
          <button class="secondary" type="button" onclick="copyPostInfo()">📋 Copy</button>
        </div>
      </div>
      <details id="postInfoBox" open style="flex:1;display:flex;flex-direction:column;">
        <summary style="cursor:pointer;font-size:12px;color:var(--muted);user-select:none;margin-bottom:6px;">Nội dung gợi ý tự động lưu vào <code>post_info.txt</code></summary>
        <textarea id="postInfoText" rows="9" readonly placeholder="Chưa có gợi ý bài đăng. Tích 'Tạo Title & Hashtag' khi dịch hoặc bấm '✨ Tạo ngay'." style="flex:1;min-height:190px;"></textarea>
      </details>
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

let activeVideoRel = '';
let srcVideoReady = false;
const srcVid = document.getElementById('srcVideo');

function redrawFrame() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!srcVideoReady && frameImg.complete && frameImg.naturalWidth) {
    ctx.drawImage(frameImg, 0, 0, canvas.width, canvas.height);
  }
  const [nx, ny, nw, nh] = curRect || parseBox();
  ctx.strokeStyle = '#38bdf8';
  ctx.lineWidth = Math.max(2, Math.round(canvas.width / 280));
  ctx.fillStyle = 'rgba(56,189,248,0.22)';
  ctx.fillRect(nx * canvas.width, ny * canvas.height, nw * canvas.width, nh * canvas.height);
  ctx.strokeRect(nx * canvas.width, ny * canvas.height, nw * canvas.width, nh * canvas.height);
}

function updateSeekUi(t, dur) {
  const safeDur = Math.max(0, Number(dur || 0));
  const safeT = Math.max(0, Math.min(safeDur || 99999, Number(t || 0)));
  const seekEl = document.getElementById('srcSeek');
  if (safeDur > 0) seekEl.max = safeDur.toFixed(2);
  seekEl.value = safeT.toFixed(2);
  document.getElementById('srcTimeLabel').textContent = fmtDuration(safeT) + ' / ' + fmtDuration(safeDur);
}

function setSourceVideo(videoRel) {
  activeVideoRel = videoRel || '';
  srcVideoReady = false;
  document.getElementById('srcPlayBtn').textContent = '▶';
  if (!activeVideoRel) {
    srcVid.pause();
    srcVid.removeAttribute('src');
    srcVid.style.display = 'none';
    canvas.classList.remove('overlay');
    updateSeekUi(0, 0);
    redrawFrame();
    return;
  }
  srcVid.src = '/media/' + encodeURIComponent(activeVideoRel) + '?_=' + Date.now();
  srcVid.load();
}

srcVid.addEventListener('loadedmetadata', () => {
  srcVideoReady = true;
  srcVid.style.display = 'block';
  canvas.classList.add('overlay');
  canvas.width = srcVid.videoWidth || 640;
  canvas.height = srcVid.videoHeight || 360;
  const initT = Math.min(Math.max(0, Number(document.getElementById('frameTime').value || 2)), Math.max(0, (srcVid.duration || 2) - 0.05));
  srcVid.currentTime = initT;
  updateSeekUi(initT, srcVid.duration);
  redrawFrame();
});
srcVid.addEventListener('error', () => {
  srcVideoReady = false;
  srcVid.style.display = 'none';
  canvas.classList.remove('overlay');
  loadFrameFallback();
});
srcVid.addEventListener('timeupdate', () => {
  if (!srcVideoReady) return;
  const t = srcVid.currentTime || 0;
  updateSeekUi(t, srcVid.duration || 0);
  document.getElementById('frameTime').value = t.toFixed(1);
});
srcVid.addEventListener('play', () => { document.getElementById('srcPlayBtn').textContent = '⏸'; });
srcVid.addEventListener('pause', () => { document.getElementById('srcPlayBtn').textContent = '▶'; });

document.getElementById('srcSeek').addEventListener('input', e => {
  const t = Number(e.target.value || 0);
  document.getElementById('frameTime').value = t.toFixed(1);
  if (srcVideoReady) {
    srcVid.pause();
    srcVid.currentTime = t;
    updateSeekUi(t, srcVid.duration || 0);
  }
});
document.getElementById('srcSeek').addEventListener('change', () => {
  if (!srcVideoReady) loadFrameFallback();
});
document.getElementById('maskBox').addEventListener('input', () => redrawFrame());

function toggleSrcPlay() {
  if (!srcVideoReady) return;
  if (srcVid.paused) srcVid.play(); else srcVid.pause();
}

async function detectLongestSub(silent = false) {
  if (!activeProject) {
    if (!silent) alert('Chưa có video nào.');
    return;
  }
  const btn = document.getElementById('detectLongestBtn');
  const prev = btn.textContent;
  btn.disabled = true;
  btn.textContent = 'Đang dò...';
  try {
    const r = await fetch('/api/detect_longest_sub', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: '{}'
    });
    const data = await r.json();
    if (r.ok && data && data.ok) {
      const t = Number(data.time_s || 0);
      document.getElementById('frameTime').value = t.toFixed(1);
      if (data.box && (data.detected || !silent)) {
        document.getElementById('maskBox').value = data.box;
      }
      if (srcVideoReady) {
        srcVid.pause();
        srcVid.currentTime = t;
        updateSeekUi(t, srcVid.duration || data.duration_s || 0);
      } else {
        loadFrameFallback();
      }
      redrawFrame();
    } else if (!silent && data && data.error) {
      alert(data.error);
    }
  } finally {
    btn.disabled = false;
    btn.textContent = prev;
  }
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

async function uploadOneVideoFile(f) {
  const res = await fetch('/api/upload', { method: 'POST', headers: { 'X-Filename': encodeURIComponent(f.name) }, body: f });
  return await res.json();
}

async function uploadVideo() {
  const input = document.getElementById('fileInput');
  const files = Array.from(input.files || []);
  if (!files.length) return alert('Hãy chọn file video trước.');
  if (files.length === 1) {
    const data = await uploadOneVideoFile(files[0]);
    activeProject = data.project || '';
    input.value = '';
    syncProjectsDropdown(data.projects || [], activeProject);
    document.getElementById('videoPathPill').textContent = data.video || 'Chưa có video';
    setSourceVideo(data.video_rel || '');
    loadSrts();
    clearOutputPlayer();
    detectLongestSub(true);
    return;
  }
  await uploadBatchFiles(files);
  input.value = '';
}

async function uploadBatchFiles(fileList) {
  const files = Array.from(fileList || []);
  if (!files.length) return;
  const pill = document.getElementById('batchSummaryPill');
  document.getElementById('batchPanel').open = true;
  const slugs = [];
  for (let i = 0; i < files.length; i++) {
    pill.textContent = 'Đang tải ' + (i + 1) + '/' + files.length + ': ' + files[i].name;
    const data = await uploadOneVideoFile(files[i]);
    if (data && data.project) {
      slugs.push(data.project);
      activeProject = data.project;
      syncProjectsDropdown(data.projects || [], activeProject);
      document.getElementById('videoPathPill').textContent = data.video || activeProject;
      setSourceVideo(data.video_rel || '');
    }
  }
  document.getElementById('batchFileInput').value = '';
  if (slugs.length) {
    await postJson('/api/batch/add', { projects: slugs });
    loadSrts();
  }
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
    setSourceVideo(data.video_rel || '');
    loadSrts();
  }
}

async function cleanupProject() {
  if (!activeProject) return;
  const preview = await postJson('/api/cleanup', { dry_run: true });
  if (!preview || !preview.ok) return;
  if (!preview.removed_files) {
    alert('Không có file tạm hay cache nào cần dọn.');
    return;
  }
  const ok = confirm('Dọn ' + preview.removed_files + ' file tạm (' + preview.freed_mb + ' MB)?\n(Giữ nguyên video nguồn, source.srt, vi.srt và file xuất cuối)');
  if (!ok) return;
  const res = await postJson('/api/cleanup', { dry_run: false });
  if (res && res.ok) {
    alert('Đã dọn ' + res.removed_files + ' file tạm (' + res.freed_mb + ' MB).');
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
    setSourceVideo(data.video_rel || '');
    if (!data.video_rel) ctx.clearRect(0, 0, canvas.width, canvas.height);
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

async function loadFrameFallback() {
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

async function loadFrame() {
  if (!activeProject) return;
  const t = Math.max(0, Number(document.getElementById('frameTime').value || 0));
  if (srcVideoReady) {
    srcVid.pause();
    srcVid.currentTime = Math.min(t, Math.max(0, (srcVid.duration || t) - 0.05));
    updateSeekUi(t, srcVid.duration || 0);
    redrawFrame();
  } else {
    loadFrameFallback();
  }
}

async function postJson(url, body) {
  const r = await fetch(url, { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(body) });
  const data = await r.json();
  if (!r.ok || data.error) {
    alert(data.error || ('Lỗi HTTP ' + r.status));
  }
  return data;
}

function syncSepVocals(val) {
  const a = document.getElementById('sepVocals');
  const b = document.getElementById('sepVocalsTranscribe');
  if (a) a.checked = !!val;
  if (b) b.checked = !!val;
}

function runTranscribe() {
  postJson('/api/transcribe', {
    lang: document.getElementById('srcLang').value,
    model: document.getElementById('whisperModel').value,
    device: document.getElementById('device').value,
    separateVocals: document.getElementById('sepVocals').checked,
    diarizeAudio: document.getElementById('diarizeAudio').checked
  });
}

function runDiarizeNow() {
  postJson('/api/diarize', {});
}

function toggleTranslateFields() {
  const b = document.getElementById('trBackend').value;
  document.getElementById('geminiModelWrap').style.display = b === 'gemini' ? '' : 'none';
  document.getElementById('geminiKeyWrap').style.display = b === 'gemini' ? '' : 'none';
  document.getElementById('uploadEnvBtn').style.display = b === 'gemini' ? '' : 'none';
  document.getElementById('checkGeminiBtn').style.display = b === 'gemini' ? '' : 'none';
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
    src: document.getElementById('srcLang').value || 'auto',
    rate: document.getElementById('voiceRate').value,
    detectRoles: document.getElementById('detectRoles').checked,
    postInfo: document.getElementById('genPostInfo').checked
  });
}

function toggleTtsFields() {
  const eng = document.getElementById('ttsEngine').value;
  const isGem = eng !== 'edge';
  document.getElementById('edgeVoiceWrap').style.display = isGem ? 'none' : '';
  document.getElementById('geminiVoiceWrap').style.display = isGem ? '' : 'none';
  document.getElementById('geminiVoiceDesignWrap').style.display = isGem ? 'flex' : 'none';
  const gv = document.getElementById('geminiVoice').value;
  document.getElementById('voicePromptLabel').style.opacity = gv === 'custom' ? '1' : '0.55';
}

async function previewGeminiVoice() {
  const eng = document.getElementById('ttsEngine').value;
  const data = await postJson('/api/preview_gemini_voice', {
    ttsEngine: eng === 'edge' ? 'gemini-lite' : eng,
    geminiVoice: document.getElementById('geminiVoice').value,
    voicePrompt: document.getElementById('voicePrompt').value.trim(),
    voiceStyle: document.getElementById('voiceStyle').value.trim(),
    apiKey: document.getElementById('geminiKey').value.trim()
  });
  if (data && data.ok && data.audio_b64) {
    const vidEl = document.getElementById('outVideo');
    const audEl = document.getElementById('outAudio');
    vidEl.pause();
    vidEl.style.display = 'none';
    audEl.style.display = 'block';
    audEl.src = 'data:audio/wav;base64,' + data.audio_b64;
    audEl.load();
    audEl.play().catch(() => {});
    document.getElementById('outLink').textContent = 'Đang phát giọng thử Gemini TTS (' + (data.voice_id || '') + ')';
  }
}

async function generatePostInfoNow() {
  const data = await postJson('/api/post_info', {
    model: document.getElementById('geminiModel').value,
    apiKey: document.getElementById('geminiKey').value.trim(),
    customPrompt: document.getElementById('customPrompt').value.trim()
  });
  if (data && data.ok) {
    document.getElementById('postInfoText').value = data.text || '';
    document.getElementById('postInfoBox').open = true;
  }
}

function copyPostInfo() {
  const txt = document.getElementById('postInfoText').value || '';
  if (!txt.trim()) return alert('Chưa có nội dung bài đăng để copy.');
  navigator.clipboard.writeText(txt).then(() => alert('Đã copy Title, Mô tả & Hashtags ✓'));
}

async function ensureViSrtSynced() {
  if (srtDirty || hasViSrt) {
    return await saveViSrt(true);
  }
  return true;
}

const COLOR_PRESET_VALS = {
  none: [0, 1.0, 1.0, 0.0],
  vivid: [0.03, 1.08, 1.15, 0.40],
  cinema: [-0.02, 1.12, 0.94, 0.30],
  crisp: [0.02, 1.05, 1.06, 0.65],
  warm: [0.02, 1.06, 1.10, 0.25]
};

function applyColorPreset() {
  const p = document.getElementById('colorPreset').value;
  const vals = COLOR_PRESET_VALS[p] || COLOR_PRESET_VALS.none;
  document.getElementById('colBrightness').value = vals[0];
  document.getElementById('colContrast').value = vals[1];
  document.getElementById('colSaturation').value = vals[2];
  document.getElementById('colSharpness').value = vals[3];
  try {
    localStorage.setItem('vt_color_preset', p);
    localStorage.setItem('vt_col_b', vals[0]);
    localStorage.setItem('vt_col_c', vals[1]);
    localStorage.setItem('vt_col_s', vals[2]);
    localStorage.setItem('vt_col_sh', vals[3]);
  } catch {}
}

function collectExportOpts() {
  return {
    introMode: document.getElementById('introMode').value,
    outroMode: document.getElementById('outroMode').value,
    bgmMode: document.getElementById('bgmMode').value,
    bgmVolume: parseFloat(document.getElementById('bgmVolume').value || '0.30'),
    cleanMetadata: document.getElementById('cleanMetadata').checked,
    metaTitle: document.getElementById('metaTitle').value.trim(),
    metaAuthor: document.getElementById('metaAuthor').value.trim(),
    layout: document.getElementById('layoutMode').value,
    cropPct: parseFloat(document.getElementById('cropPct').value || '0'),
    autoCrop: document.getElementById('autoCrop').checked,
    colorPreset: document.getElementById('colorPreset').value,
    brightness: parseFloat(document.getElementById('colBrightness').value || '0'),
    contrast: parseFloat(document.getElementById('colContrast').value || '1'),
    saturation: parseFloat(document.getElementById('colSaturation').value || '1'),
    sharpness: parseFloat(document.getElementById('colSharpness').value || '0'),
    keyframeSec: parseFloat(document.getElementById('keyframeSec').value || '0'),
    fadeSec: parseFloat(document.getElementById('fadeSec').value || '0'),
    titleBanner: document.getElementById('titleBanner').value.trim(),
    titleSec: parseFloat(document.getElementById('titleSec').value || '4.0'),
    watermarkMode: document.getElementById('watermarkMode').value,
    watermarkText: document.getElementById('watermarkText').value.trim(),
    watermarkPos: document.getElementById('watermarkPos').value,
    watermarkOpacity: parseFloat(document.getElementById('watermarkOpacity').value || '0.75'),
    loudnorm: document.getElementById('loudnorm').checked
  };
}

function previewDemoBumper(kind) {
  const vidEl = document.getElementById('outVideo');
  const audEl = document.getElementById('outAudio');
  const dlEl = document.getElementById('outDownload');
  const url = '/api/demo_asset?kind=' + encodeURIComponent(kind) + '&_=' + Date.now();
  audEl.pause();
  audEl.style.display = 'none';
  vidEl.style.display = 'block';
  vidEl.src = url;
  vidEl.load();
  vidEl.play().catch(() => {});
  dlEl.href = url + '&download=1';
  dlEl.style.display = 'inline-block';
  document.getElementById('outLink').textContent = 'Xem trước ' + kind.toUpperCase() + ' Demo (1280×720 · 2.2s)';
}

async function uploadStudioAsset(kind, inputEl) {
  const f = inputEl.files[0];
  if (!f) return;
  try {
    const r = await fetch('/api/upload_asset?kind=' + encodeURIComponent(kind), {
      method: 'POST',
      headers: { 'X-Filename': encodeURIComponent(f.name) },
      body: f
    });
    const data = await r.json();
    if (!data || !data.ok) {
      alert((data && data.error) || 'Không tải lên được file.');
      return;
    }
    if (kind === 'intro') {
      document.getElementById('introMode').value = 'custom';
      localStorage.setItem('vt_intro_mode', 'custom');
    } else if (kind === 'outro') {
      document.getElementById('outroMode').value = 'custom';
      localStorage.setItem('vt_outro_mode', 'custom');
    } else if (kind === 'bgm') {
      document.getElementById('bgmMode').value = 'custom';
      localStorage.setItem('vt_bgm_mode', 'custom');
    } else if (kind === 'logo') {
      document.getElementById('watermarkMode').value = 'custom';
      localStorage.setItem('vt_wm_mode', 'custom');
    }
    alert('Đã tải ' + kind.toUpperCase() + ': ' + data.filename);
  } finally {
    inputEl.value = '';
  }
}

async function runRenderSub() {
  if (!(await ensureViSrtSynced())) return;
  postJson('/api/render_sub', {
    backend: document.getElementById('trBackend').value,
    model: document.getElementById('geminiModel').value,
    apiKey: document.getElementById('geminiKey').value.trim(),
    maskMode: document.getElementById('maskMode').value,
    maskBox: document.getElementById('maskBox').value,
    separateVocals: document.getElementById('sepVocals').checked,
    ...collectExportOpts()
  });
}

async function runDub() {
  if (!(await ensureViSrtSynced())) return;
  const eng = document.getElementById('ttsEngine').value;
  postJson('/api/dub', {
    backend: document.getElementById('trBackend').value,
    model: document.getElementById('geminiModel').value,
    apiKey: document.getElementById('geminiKey').value.trim(),
    ttsEngine: eng,
    voice: eng === 'edge' ? document.getElementById('voice').value : document.getElementById('geminiVoice').value,
    voicePrompt: document.getElementById('voicePrompt').value.trim(),
    voiceStyle: document.getElementById('voiceStyle').value.trim(),
    multiVoice: document.getElementById('multiVoice').checked,
    speakerVoices: collectSpeakerVoices(),
    rate: document.getElementById('voiceRate').value,
    separateVocals: document.getElementById('sepVocals').checked,
    withSub: document.getElementById('withSub').checked,
    maskMode: document.getElementById('maskMode').value,
    maskBox: document.getElementById('maskBox').value,
    ...collectExportOpts()
  });
}

async function runDubAudio() {
  if (!(await ensureViSrtSynced())) return;
  const eng = document.getElementById('ttsEngine').value;
  postJson('/api/dub_audio', {
    backend: document.getElementById('trBackend').value,
    model: document.getElementById('geminiModel').value,
    apiKey: document.getElementById('geminiKey').value.trim(),
    ttsEngine: eng,
    voice: eng === 'edge' ? document.getElementById('voice').value : document.getElementById('geminiVoice').value,
    voicePrompt: document.getElementById('voicePrompt').value.trim(),
    voiceStyle: document.getElementById('voiceStyle').value.trim(),
    multiVoice: document.getElementById('multiVoice').checked,
    speakerVoices: collectSpeakerVoices(),
    rate: document.getElementById('voiceRate').value,
    ...collectExportOpts()
  });
}

function collectAllSettings() {
  const b = document.getElementById('trBackend').value;
  const model = b === 'gemini'
    ? document.getElementById('geminiModel').value
    : document.getElementById('ollamaModel').value;
  const eng = document.getElementById('ttsEngine').value;
  return {
    outputMode: document.getElementById('runAllMode').value,
    lang: document.getElementById('srcLang').value,
    whisperModel: document.getElementById('whisperModel').value,
    device: document.getElementById('device').value,
    diarizeAudio: document.getElementById('diarizeAudio').checked,
    backend: b,
    model,
    genre: document.getElementById('trGenre').value,
    customPrompt: document.getElementById('customPrompt').value.trim(),
    apiKey: document.getElementById('geminiKey').value.trim(),
    src: document.getElementById('srcLang').value || 'auto',
    detectRoles: document.getElementById('detectRoles').checked,
    postInfo: document.getElementById('genPostInfo').checked,
    ttsEngine: eng,
    voice: eng === 'edge' ? document.getElementById('voice').value : document.getElementById('geminiVoice').value,
    voicePrompt: document.getElementById('voicePrompt').value.trim(),
    voiceStyle: document.getElementById('voiceStyle').value.trim(),
    multiVoice: document.getElementById('multiVoice').checked,
    speakerVoices: collectSpeakerVoices(),
    rate: document.getElementById('voiceRate').value,
    separateVocals: document.getElementById('sepVocals').checked,
    withSub: document.getElementById('withSub').checked,
    maskMode: document.getElementById('maskMode').value,
    maskBox: document.getElementById('maskBox').value,
    ...collectExportOpts()
  };
}

function runAll(fromStep = 'transcribe') {
  postJson('/api/run_all', { fromStep, ...collectAllSettings() });
}

function toggleUrlPasteBox() {
  const el = document.getElementById('batchUrlWrap');
  el.style.display = el.style.display === 'none' ? 'flex' : 'none';
}

async function addActiveToBatch() {
  if (!activeProject) return alert('Chưa có video nào đang mở.');
  document.getElementById('batchPanel').open = true;
  await postJson('/api/batch/add', { projects: [activeProject] });
}

async function addAllWorkspaceToBatch() {
  document.getElementById('batchPanel').open = true;
  await postJson('/api/batch/add', { all_projects: true });
}

async function addBatchUrls() {
  const raw = document.getElementById('batchUrlsInput').value || '';
  const urls = raw.split(/\r?\n/).map(s => s.trim()).filter(Boolean);
  if (!urls.length) return alert('Hãy dán ít nhất 1 link video.');
  document.getElementById('batchPanel').open = true;
  await postJson('/api/batch/add', { urls });
  document.getElementById('batchUrlsInput').value = '';
}

async function removeBatchItem(id) {
  await postJson('/api/batch/remove', { id });
}

async function clearBatch(onlyDone) {
  await postJson('/api/batch/remove', onlyDone ? { clear_done: true } : { clear_all: true });
}

async function startBatch() {
  document.getElementById('batchPanel').open = true;
  await postJson('/api/batch/start', {
    ...collectAllSettings(),
    autoMask: document.getElementById('batchAutoMask').checked,
    fromStep: document.getElementById('batchFromStep').value
  });
}

async function stopBatch() {
  await postJson('/api/batch/stop', {});
}

async function openBatchProject(slug) {
  if (!slug) return;
  const sel = document.getElementById('projectSelect');
  if ([...sel.options].some(o => o.value === slug)) {
    sel.value = slug;
    await switchProject();
  }
}

let lastBatchSig = '';
function renderBatch(b) {
  if (!b) return;
  const items = b.items || [];
  document.getElementById('batchCountPill').textContent = items.length + ' video';
  const sum = document.getElementById('batchSummaryPill');
  const stopBtn = document.getElementById('batchStopBtn');
  if (b.running) {
    sum.textContent = b.stop_requested ? ('Đang dừng... (' + b.done + '/' + b.total + ')') : ('Đang chạy ' + (b.done + b.failed + 1) + '/' + b.total);
    sum.style.color = '#38bdf8';
    stopBtn.style.display = 'inline-block';
    document.getElementById('batchPanel').open = true;
  } else {
    stopBtn.style.display = 'none';
    if (b.total > 0) {
      sum.textContent = 'Xong ' + b.done + '/' + b.total + (b.failed ? (' · Lỗi ' + b.failed) : ' ✓');
      sum.style.color = b.failed ? '#f59e0b' : '#4ade80';
    } else {
      sum.textContent = 'Chưa chạy';
      sum.style.color = '';
    }
  }
  const sig = JSON.stringify(items);
  if (sig === lastBatchSig) return;
  lastBatchSig = sig;
  const tbody = document.getElementById('batchBody');
  tbody.innerHTML = '';
  if (!items.length) {
    tbody.innerHTML = '<tr><td colspan="5" style="color:var(--muted);text-align:center;">Chưa có video nào trong hàng đợi.</td></tr>';
    return;
  }
  const badgeMap = { pending: ['Chờ', 'b-pending'], running: ['Đang chạy', 'b-running'], done: ['Xong ✓', 'b-done'], error: ['Lỗi ✗', 'b-error'] };
  items.forEach((it, idx) => {
    const tr = document.createElement('tr');
    const [bTxt, bCls] = badgeMap[it.status] || ['Chờ', 'b-pending'];
    const nameHtml = (it.name || it.slug || it.url || '').replace(/</g, '&lt;');
    const stageHtml = ((it.stage || it.error || (it.output_path ? ('Xuất: ' + it.output_path) : '')) + (it.elapsed_s ? (' (' + fmtDuration(it.elapsed_s) + ')') : '')).replace(/</g, '&lt;');
    const openBtn = it.slug ? `<button class="secondary" type="button" onclick="openBatchProject('${it.slug.replace(/'/g, '')}')" style="padding:3px 7px;font-size:11px;">Mở</button>` : '';
    const rmBtn = it.status !== 'running' ? `<button class="secondary" type="button" onclick="removeBatchItem('${it.id}')" style="padding:3px 7px;font-size:11px;">✕</button>` : '';
    tr.innerHTML = `<td>${idx + 1}</td><td title="${nameHtml}" style="max-width:260px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${nameHtml}</td><td><span class="b-badge ${bCls}">${bTxt}</span></td><td style="color:var(--muted);">${stageHtml}</td><td style="display:flex;gap:4px;">${openBtn}${rmBtn}</td>`;
    tbody.appendChild(tr);
  });
}

function updateStepBox(key, s) {
  const box = document.getElementById('stepBox-' + key);
  if (!box || !s) return;
  const st = s.state || 'idle';
  box.className = 'step-monitor' + (st !== 'idle' ? ' ' + st : '');
  const pct = Math.max(0, Math.min(100, Number(s.progress || 0)));
  document.getElementById('stepStage-' + key).textContent = s.stage_text || 'Chờ';
  document.getElementById('stepPct-' + key).textContent = pct + '%';
  document.getElementById('stepTimer-' + key).textContent = fmtDuration(s.elapsed_s || 0);
  document.getElementById('stepFill-' + key).style.width = pct + '%';
  const logEl = document.getElementById('stepLog-' + key);
  const nextText = (s.logs || []).join('\n');
  if (logEl.textContent !== nextText) {
    logEl.textContent = nextText;
    logEl.scrollTop = logEl.scrollHeight;
  }
}

let hasViSrt = false;
let srtDirty = false;

function setSrtStatus(text, color) {
  const p = document.getElementById('srtStatusPill');
  if (!text) {
    p.style.display = 'none';
    return;
  }
  p.style.display = 'inline-block';
  p.textContent = text;
  p.style.color = color || '';
}

document.getElementById('srtBody').addEventListener('input', () => {
  srtDirty = true;
  setSrtStatus('Chưa lưu ●', '#f59e0b');
});
document.getElementById('srtBody').addEventListener('change', () => {
  if (srtDirty) saveViSrt(true);
});

let activeSpeakers = {};

function roleColor(r) {
  const palette = {
    S1: '#38bdf8', S2: '#f472b6', S3: '#34d399', S4: '#fbbf24', S5: '#a78bfa', S6: '#fb7185',
    M: '#38bdf8', F: '#f472b6'
  };
  return palette[r] || '#94a3b8';
}

function roleLabel(r) {
  if (!r) return '·';
  if (r === 'M') return '♂ Nam';
  if (r === 'F') return '♀ Nữ';
  const meta = activeSpeakers[r];
  if (meta && meta.gender === 'M') return r + '♂';
  if (meta && meta.gender === 'F') return r + '♀';
  return r;
}

function cycleRowRole(btn) {
  const cur = btn.dataset.role || '';
  const known = Object.keys(activeSpeakers);
  document.querySelectorAll('#srtBody button[data-role]').forEach(b => {
    const v = b.dataset.role;
    if (v && !known.includes(v)) known.push(v);
  });
  const opts = known.length ? ['', ...known, ...(known.includes('S1') ? [] : ['S1', 'S2'])] : ['', 'S1', 'S2', 'M', 'F'];
  const idx = opts.indexOf(cur);
  const next = opts[(idx + 1) % opts.length];
  btn.dataset.role = next;
  btn.textContent = roleLabel(next);
  btn.style.color = roleColor(next);
  btn.title = (activeSpeakers[next] && activeSpeakers[next].label) || '';
  srtDirty = true;
  setSrtStatus('Chưa lưu ●', '#f59e0b');
}

function collectSpeakerVoices() {
  const out = {};
  document.querySelectorAll('#speakerVoiceRows select[data-speaker-id]').forEach(sel => {
    if (sel.value) out[sel.dataset.speakerId] = sel.value;
  });
  return out;
}

function renderSpeakerVoiceRows(speakers, roles) {
  activeSpeakers = speakers || {};
  const box = document.getElementById('speakerVoiceBox');
  const rowsWrap = document.getElementById('speakerVoiceRows');
  const badge = document.getElementById('speakerCountBadge');
  const sids = Object.keys(activeSpeakers);
  Object.values(roles || {}).forEach(r => {
    if (r && r !== 'M' && r !== 'F' && !sids.includes(r)) sids.push(r);
  });
  if (!sids.length) {
    box.style.display = 'none';
    rowsWrap.innerHTML = '';
    return;
  }
  const prevVals = collectSpeakerVoices();
  box.style.display = 'block';
  badge.textContent = String(sids.length);
  if (sids.length >= 2) box.open = true;
  const optHtml = `
    <option value="">Tự động theo giới &amp; thứ tự</option>
    <optgroup label="Edge-TTS (Miễn phí)">
      <option value="vi-VN-NamMinhNeural|+0Hz">Nam Minh (Nam chuẩn)</option>
      <option value="vi-VN-NamMinhNeural|-12Hz">Nam Minh (Nam trầm -12Hz)</option>
      <option value="vi-VN-NamMinhNeural|+10Hz">Nam Minh (Nam sáng +10Hz)</option>
      <option value="vi-VN-HoaiMyNeural|+0Hz">Hoài My (Nữ chuẩn)</option>
      <option value="vi-VN-HoaiMyNeural|-12Hz">Hoài My (Nữ trầm -12Hz)</option>
      <option value="vi-VN-HoaiMyNeural|+10Hz">Hoài My (Nữ cao +10Hz)</option>
    </optgroup>
    <optgroup label="Gemini 3.8 TTS (Cần Engine Gemini)">
      <option value="Charon">Charon (Nam trầm)</option>
      <option value="Puck">Puck (Nam năng động)</option>
      <option value="Fenrir">Fenrir (Nam mạnh mẽ)</option>
      <option value="Orus">Orus (Nam điềm đạm)</option>
      <option value="Kore">Kore (Nữ ấm áp)</option>
      <option value="Aoede">Aoede (Nữ sáng rõ)</option>
      <option value="Zephyr">Zephyr (Nữ trẻ trung)</option>
      <option value="Leda">Leda (Nữ nhẹ nhàng)</option>
    </optgroup>`;
  rowsWrap.innerHTML = sids.map(sid => {
    const info = activeSpeakers[sid];
    const desc = (info && info.label) ? info.label : sid;
    const savedKey = 'vt_spk_v_' + (activeProject || 'default') + '_' + sid;
    const saved = prevVals[sid] || localStorage.getItem(savedKey) || '';
    return `<div class="row" style="align-items:center;"><span class="pill" style="min-width:150px;color:${roleColor(sid)};">${desc}</span><select data-speaker-id="${sid}" onchange="localStorage.setItem('vt_spk_v_'+(activeProject||'default')+'_${sid}', this.value)" style="flex:1;">${optHtml}</select></div>`;
  }).join('');
  sids.forEach(sid => {
    const sel = rowsWrap.querySelector(`select[data-speaker-id="${sid}"]`);
    const savedKey = 'vt_spk_v_' + (activeProject || 'default') + '_' + sid;
    const val = prevVals[sid] || localStorage.getItem(savedKey) || '';
    if (sel && val) sel.value = val;
  });
}

function setOutputMode(mode) {
  const m = ['dub', 'sub', 'audio'].includes(mode) ? mode : 'dub';
  const sel = document.getElementById('runAllMode');
  if (sel && sel.value !== m) sel.value = m;
  document.querySelectorAll('.mode-btn[data-omode]').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.omode === m);
  });
  const colVoice = document.getElementById('colVoiceWrap');
  const colVisual = document.getElementById('colVisualWrap');
  const aiInner = document.getElementById('voiceAiInner');
  const voiceNote = document.getElementById('voiceColNote');
  if (colVoice && aiInner && voiceNote) {
    const aiActive = (m === 'dub' || m === 'audio');
    aiInner.style.opacity = aiActive ? '1' : '0.4';
    voiceNote.style.display = aiActive ? 'none' : 'inline-block';
  }
  if (colVisual) {
    colVisual.classList.toggle('dimmed', m === 'audio');
  }
  const expBtn = document.getElementById('exportMainBtn');
  if (expBtn) {
    const labels = { dub: '🚀 Xuất Lồng tiếng MP4', sub: '🚀 Xuất VietSub MP4', audio: '🚀 Xuất Audio MP3' };
    expBtn.textContent = labels[m] || '🚀 Xuất Thành phẩm';
  }
  try { localStorage.setItem('vt_run_all_mode', m); } catch {}
  refreshExportBadges();
}

function runSelectedExport() {
  const m = document.getElementById('runAllMode').value || 'dub';
  if (m === 'sub') return runRenderSub();
  if (m === 'audio') return runDubAudio();
  return runDub();
}

function refreshExportBadges() {
  const m = document.getElementById('runAllMode').value || 'dub';
  const parts = [];
  if (m === 'dub' || m === 'audio') {
    const eng = document.getElementById('ttsEngine').value;
    parts.push(eng === 'edge' ? 'Edge-TTS' : (eng === 'gemini-flash' ? 'Gemini Flash TTS' : 'Gemini Lite TTS'));
    if (document.getElementById('multiVoice').checked) parts.push('Đa vai');
    if (m === 'dub' && document.getElementById('sepVocals').checked) parts.push('Tách nhạc gốc');
  } else {
    parts.push('Giữ tiếng gốc Video');
  }
  if (m === 'dub' && document.getElementById('withSub').checked) parts.push('Kèm VietSub');
  if (m === 'sub') parts.push('Chữ VietSub');
  if (document.getElementById('bgmMode').value === 'custom') parts.push('BGM riêng');
  if (document.getElementById('loudnorm').checked) parts.push('-14 LUFS');
  if (m !== 'audio') {
    const lay = document.getElementById('layoutMode').value;
    if (lay !== 'keep') parts.push('Khung ' + lay.replace('x', ':'));
    if (parseFloat(document.getElementById('cropPct').value || '0') > 0 || document.getElementById('autoCrop').checked) parts.push('Crop viền');
    if (document.getElementById('colorPreset').value !== 'none') parts.push('Màu ' + document.getElementById('colorPreset').value);
    if (document.getElementById('titleBanner').value.trim()) parts.push('Tiêu đề đầu');
    if (document.getElementById('watermarkMode').value !== 'none') parts.push('Watermark');
    if (document.getElementById('introMode').value !== 'none') parts.push('Intro');
    if (document.getElementById('outroMode').value !== 'none') parts.push('Outro');
    if (parseFloat(document.getElementById('keyframeSec').value || '0') > 0) parts.push('GOP ' + document.getElementById('keyframeSec').value + 's');
  }
  const modeTitle = m === 'dub' ? 'Lồng tiếng MP4' : (m === 'sub' ? 'VietSub MP4' : 'Audio MP3');
  const sumEl = document.getElementById('activeRecipeSummary');
  if (sumEl) sumEl.textContent = `Sẽ xuất ${modeTitle} gồm: ` + parts.join(' · ');
}

function setPipeStep(id, label, cls) {
  const el = document.getElementById(id);
  if (!el) return;
  el.textContent = label;
  el.className = 'pipe-step' + (cls ? ' ' + cls : '');
}

async function loadSrts() {
  const res = await fetch('/api/srt');
  const data = await res.json();
  const roles = data.roles || {};
  renderSpeakerVoiceRows(data.speakers || {}, roles);
  const tbody = document.getElementById('srtBody');
  tbody.innerHTML = '';
  const maxLen = Math.max(data.source.length, data.vi.length);
  for (let i = 0; i < maxLen; i++) {
    const s = data.source[i] || data.vi[i];
    const v = data.vi[i] || s;
    const role = roles[String(i + 1)] || '';
    const rCol = roleColor(role);
    const tip = (activeSpeakers[role] && activeSpeakers[role].label) || '';
    const tr = document.createElement('tr');
    tr.dataset.start = v.start_ms;
    tr.dataset.end = v.end_ms;
    tr.innerHTML = `<td>${v.time_label}</td><td><button type="button" class="secondary" data-role="${role}" title="${tip.replace(/"/g,'&quot;')}" onclick="cycleRowRole(this)" style="padding:2px 6px;font-size:11px;color:${rCol};">${roleLabel(role)}</button></td><td>${(s.text||'').replace(/</g,'&lt;')}</td><td><input type="text" value="${(v.text||'').replace(/"/g,'&quot;')}" /></td>`;
    tbody.appendChild(tr);
  }
  const spKeys = Object.keys(activeSpeakers);
  const sumEl = document.getElementById('speakerSummaryPill');
  const cntEl = document.getElementById('srtCountPill');
  if (maxLen > 0) {
    cntEl.textContent = maxLen + ' câu';
    cntEl.style.display = 'inline-block';
  } else {
    cntEl.style.display = 'none';
  }
  if (spKeys.length > 0) {
    sumEl.textContent = spKeys.length + ' người nói: ' + spKeys.map(k => roleLabel(k)).join(' · ');
    sumEl.style.display = 'inline-block';
  } else {
    sumEl.style.display = 'none';
  }
  setPipeStep('pipeSrc', data.source.length ? `2. Thoại: ${data.source.length} câu` + (spKeys.length ? ` · ${spKeys.length} vai` : '') : '2. Thoại gốc: Chưa tách', data.source.length ? 'done' : '');
  setPipeStep('pipeVi', data.vi.length ? `3. Dịch: ${data.vi.length} câu` + (data.post_info ? ' · +Bài đăng' : '') : '3. Phụ đề Việt: Chưa dịch', data.vi.length ? 'done' : '');
  refreshExportBadges();
  document.getElementById('postInfoText').value = data.post_info || '';
  if (data.post_info) document.getElementById('postInfoBox').open = true;
  hasViSrt = data.vi.length > 0;
  srtDirty = false;
  setSrtStatus(hasViSrt ? 'Đã đồng bộ vi.srt' : '', '#94a3b8');
  const srtDl = document.getElementById('srtDownload');
  if (data.vi.length && activeProject) {
    srtDl.href = '/media/' + encodeURIComponent(activeProject + '/vi.srt') + '?download=1&_=' + Date.now();
    srtDl.style.display = 'inline-block';
  } else {
    srtDl.style.display = 'none';
  }
}

async function saveViSrt(silent = false) {
  const roles = {};
  const rows = [...document.querySelectorAll('#srtBody tr')].map((tr, i) => {
    const rBtn = tr.querySelector('button[data-role]');
    if (rBtn && rBtn.dataset.role) roles[String(i + 1)] = rBtn.dataset.role;
    return {
      index: i + 1,
      start_ms: Number(tr.dataset.start),
      end_ms: Number(tr.dataset.end),
      text: tr.querySelector('input').value
    };
  });
  if (!rows.length) {
    if (!silent) alert('Chưa có dữ liệu phụ đề để lưu.');
    return false;
  }
  const data = await postJson('/api/save_srt', { entries: rows, roles });
  if (!data || data.error || !data.ok) return false;
  hasViSrt = true;
  srtDirty = false;
  setSrtStatus('Đã cập nhật vi.srt ✓', '#4ade80');
  const srtDl = document.getElementById('srtDownload');
  if (activeProject) {
    srtDl.href = '/media/' + encodeURIComponent(activeProject + '/vi.srt') + '?download=1&_=' + Date.now();
    srtDl.style.display = 'inline-block';
  }
  return true;
}

function fmtDuration(sec) {
  const s = Math.max(0, Math.floor(sec || 0));
  const mm = String(Math.floor(s / 60)).padStart(2, '0');
  const ss = String(s % 60).padStart(2, '0');
  return mm + ':' + ss;
}

let lastOut = '';
let lastSrtTs = 0;
let wasRunning = false;
let keyInitialized = false;
setInterval(async () => {
  try {
    const res = await fetch('/api/status');
    const st = await res.json();
    const state = st.state || (st.running ? 'running' : 'idle');

    if (st.steps) {
      updateStepBox('transcribe', st.steps.transcribe);
      updateStepBox('translate', st.steps.translate);
      updateStepBox('export', st.steps.export);
    }
    renderBatch(st.batch);

    const pill = document.getElementById('statusPill');
    if (state === 'running') {
      pill.textContent = (st.stage_text ? st.stage_text + ' · ' : 'Đang chạy... ') + (st.progress || 0) + '%';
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

    document.querySelectorAll('button[data-job-btn]').forEach(btn => {
      btn.disabled = Boolean(st.running);
    });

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

    if (st.custom_assets) {
      const ca = st.custom_assets;
      document.getElementById('optIntroCustom').textContent = ca.intro ? ('File riêng (' + ca.intro + ')') : 'File riêng (chưa tải)';
      document.getElementById('optOutroCustom').textContent = ca.outro ? ('File riêng (' + ca.outro + ')') : 'File riêng (chưa tải)';
      document.getElementById('optBgmCustom').textContent = ca.bgm ? ('File riêng (' + ca.bgm + ')') : 'File riêng (chưa tải)';
      document.getElementById('optLogoCustom').textContent = ca.logo ? ('Ảnh (' + ca.logo + ')') : 'Ảnh PNG (chưa tải)';
    }

    syncProjectsDropdown(st.projects || [], st.project || '');
    if (st.project && st.project !== activeProject) {
      activeProject = st.project;
      document.getElementById('videoPathPill').textContent = st.video || st.project;
      setPipeStep('pipeVid', '1. Video: ' + (st.video || st.project), 'ok');
      setSourceVideo(st.video_rel || '');
      loadSrts();
    } else if (!st.project && activeProject) {
      activeProject = '';
      document.getElementById('videoPathPill').textContent = 'Chưa có video';
      setPipeStep('pipeVid', '1. Video: Chưa chọn', '');
      setPipeStep('pipeSrc', '2. Thoại gốc: —', '');
      setPipeStep('pipeVi', '3. Phụ đề Việt: —', '');
      setPipeStep('pipeOut', '4. Thành phẩm: —', '');
      setSourceVideo('');
    } else if (st.project) {
      setPipeStep('pipeVid', '1. Video: ' + (st.video || st.project), 'ok');
    }
    if (st.last_output) {
      const fnOut = String(st.last_output).split('/').pop();
      setPipeStep('pipeOut', '4. Đã xuất: ' + fnOut, 'done');
    } else if (st.project) {
      setPipeStep('pipeOut', '4. Thành phẩm: Chưa xuất', '');
    }

    if (st.srt_ts && st.srt_ts !== lastSrtTs) {
      lastSrtTs = st.srt_ts;
      loadSrts();
    } else if (wasRunning && !st.running && st.exit_code === 0 && !srtDirty) {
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
          audEl.load();
        } else {
          audEl.pause();
          audEl.style.display = 'none';
          vidEl.style.display = 'block';
          vidEl.src = mediaUrl;
          vidEl.load();
        }
        dlEl.href = '/media/' + encodeURIComponent(st.last_output) + '?download=1&_=' + Date.now();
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
  const savedMode = localStorage.getItem('vt_run_all_mode');
  if (savedMode && Array.from(document.getElementById('runAllMode').options).some(o => o.value === savedMode)) {
    document.getElementById('runAllMode').value = savedMode;
  }
  const savedMaskMode = localStorage.getItem('vt_mask_mode');
  if (savedMaskMode && Array.from(document.getElementById('maskMode').options).some(o => o.value === savedMaskMode)) {
    document.getElementById('maskMode').value = savedMaskMode;
  }
  document.getElementById('trGenre').addEventListener('change', e => localStorage.setItem('vt_tr_genre', e.target.value));
  document.getElementById('customPrompt').addEventListener('input', e => localStorage.setItem('vt_custom_prompt', e.target.value));
  document.getElementById('runAllMode').addEventListener('change', e => localStorage.setItem('vt_run_all_mode', e.target.value));
  document.getElementById('maskMode').addEventListener('change', e => localStorage.setItem('vt_mask_mode', e.target.value));
  const restoreSel = (id, key) => {
    const v = localStorage.getItem(key);
    const el = document.getElementById(id);
    if (v && el && Array.from(el.options).some(o => o.value === v)) el.value = v;
    if (el) el.addEventListener('change', e => localStorage.setItem(key, e.target.value));
  };
  restoreSel('introMode', 'vt_intro_mode');
  restoreSel('outroMode', 'vt_outro_mode');
  restoreSel('bgmMode', 'vt_bgm_mode');
  restoreSel('layoutMode', 'vt_layout_mode');
  restoreSel('colorPreset', 'vt_color_preset');
  restoreSel('keyframeSec', 'vt_keyframe_sec');
  restoreSel('watermarkMode', 'vt_wm_mode');
  restoreSel('watermarkPos', 'vt_wm_pos');
  restoreSel('ttsEngine', 'vt_tts_engine');
  restoreSel('geminiVoice', 'vt_gem_voice');
  const bindVal = (id, key, isCheck = false) => {
    const el = document.getElementById(id);
    const saved = localStorage.getItem(key);
    if (saved !== null && el) {
      if (isCheck) el.checked = saved === '1';
      else el.value = saved;
    }
    if (el) el.addEventListener(isCheck ? 'change' : 'input', e => localStorage.setItem(key, isCheck ? (e.target.checked ? '1' : '0') : e.target.value));
  };
  bindVal('bgmVolume', 'vt_bgm_vol');
  bindVal('cleanMetadata', 'vt_clean_meta', true);
  bindVal('metaAuthor', 'vt_meta_author');
  bindVal('cropPct', 'vt_crop_pct');
  bindVal('autoCrop', 'vt_auto_crop', true);
  bindVal('fadeSec', 'vt_fade_sec');
  bindVal('titleSec', 'vt_title_sec');
  bindVal('watermarkText', 'vt_wm_text');
  bindVal('watermarkOpacity', 'vt_wm_opacity');
  bindVal('loudnorm', 'vt_loudnorm', true);
  bindVal('diarizeAudio', 'vt_diarize_audio', true);
  bindVal('detectRoles', 'vt_detect_roles', true);
  bindVal('genPostInfo', 'vt_gen_post_info', true);
  bindVal('multiVoice', 'vt_multi_voice', true);
  bindVal('voicePrompt', 'vt_voice_prompt');
  bindVal('voiceStyle', 'vt_voice_style');
  bindVal('colBrightness', 'vt_col_b');
  bindVal('colContrast', 'vt_col_c');
  bindVal('colSaturation', 'vt_col_s');
  bindVal('colSharpness', 'vt_col_sh');
} catch {}
toggleTranslateFields();
toggleTtsFields();
setOutputMode(document.getElementById('runAllMode').value || 'dub');
const expBox = document.getElementById('exportConfigBox');
if (expBox) {
  expBox.addEventListener('change', refreshExportBadges);
  expBox.addEventListener('input', refreshExportBadges);
}
refreshExportBadges();
</script>
</body>
</html>
"""


def make_handler(workdir: Path):
    workdir.mkdir(parents=True, exist_ok=True)
    studio_assets_dir = workdir / ".studio_assets"
    studio_assets_dir.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(tempfile.gettempdir()) / "video-translate-ui"
    temp_dir.mkdir(parents=True, exist_ok=True)

    def find_studio_asset(kind: str) -> Path | None:
        meta_f = studio_assets_dir / f"{kind}.json"
        if meta_f.is_file():
            try:
                stored = json.loads(meta_f.read_text(encoding="utf-8")).get("stored") or ""
                p = studio_assets_dir / stored
                if stored and p.is_file():
                    return p
            except Exception:
                pass
        hits = sorted(studio_assets_dir.glob(f"custom_{kind}.*"))
        return hits[0] if hits else None

    def get_studio_asset_names() -> dict[str, str]:
        out_names: dict[str, str] = {}
        for kind in ("intro", "outro", "bgm", "logo"):
            p = find_studio_asset(kind)
            label = ""
            if p:
                label = p.name
                meta_f = studio_assets_dir / f"{kind}.json"
                if meta_f.is_file():
                    try:
                        label = json.loads(meta_f.read_text(encoding="utf-8")).get("name") or label
                    except Exception:
                        pass
            out_names[kind] = label
        return out_names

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
                    if meta.get("backend") == "google" and not meta.get("edited"):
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
            self.send_header("Cache-Control", "no-store")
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
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/api/status":
                now = time.time()
                with STATE_LOCK:
                    payload = dict(JOB_STATE)
                    payload["logs"] = list(JOB_STATE["logs"])
                    steps_copy = {}
                    for sk, sv in JOB_STATE["steps"].items():
                        sc = dict(sv)
                        sc["logs"] = list(sv["logs"])
                        if sc.get("state") == "running" and sc.get("started_at"):
                            sc["elapsed_s"] = round(max(0.0, now - float(sc["started_at"])), 1)
                        steps_copy[sk] = sc
                    payload["steps"] = steps_copy
                if payload.get("running") and payload.get("started_at"):
                    payload["elapsed_s"] = round(max(0.0, now - float(payload["started_at"])), 1)
                keys = resolve_gemini_keys()
                projects = list_projects()
                pdir = active_dir()
                vid = find_project_video(pdir) if pdir else None
                payload["has_gemini_key"] = bool(keys)
                payload["gemini_key_count"] = len(keys)
                payload["custom_assets"] = get_studio_asset_names()
                with STATE_LOCK:
                    payload["batch"] = {
                        "running": BATCH_STATE["running"],
                        "stop_requested": BATCH_STATE["stop_requested"],
                        "total": BATCH_STATE["total"],
                        "done": BATCH_STATE["done"],
                        "failed": BATCH_STATE["failed"],
                        "current_id": BATCH_STATE["current_id"],
                        "items": [dict(it) for it in BATCH_STATE["items"]],
                    }
                payload["projects"] = projects
                payload["project"] = current["slug"]
                payload["video"] = ""
                payload["video_rel"] = ""
                if pdir and vid:
                    payload["video_rel"] = f"{pdir.name}/{vid.name}"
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
                    self._send_json({"source": [], "vi": [], "roles": {}, "speakers": {}, "post_info": ""})
                else:
                    speakers_p = pdir / "speakers.json"
                    speakers_obj = {}
                    roles_from_sp = {}
                    if speakers_p.is_file():
                        try:
                            sp_data = json.loads(speakers_p.read_text(encoding="utf-8"))
                            speakers_obj = sp_data.get("speakers") or {}
                            roles_from_sp = sp_data.get("roles") or {}
                        except Exception:
                            speakers_obj = {}
                    roles_p = pdir / "vi.roles.json"
                    roles_obj = dict(roles_from_sp)
                    if roles_p.is_file():
                        try:
                            roles_obj = json.loads(roles_p.read_text(encoding="utf-8"))
                        except Exception:
                            pass
                    post_p = pdir / "post_info.txt"
                    post_txt = post_p.read_text(encoding="utf-8") if post_p.is_file() else ""
                    self._send_json({"source": load_list(pdir / "source.srt"), "vi": load_list(pdir / "vi.srt"), "roles": roles_obj, "speakers": speakers_obj, "post_info": post_txt})
                return

            if parsed.path.startswith("/media/"):
                rel = urllib.parse.unquote(parsed.path[len("/media/"):])
                target = (workdir / rel).resolve()
                if workdir.resolve() not in target.parents or not target.exists():
                    self.send_error(404)
                    return
                ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
                fsize = target.stat().st_size
                qs = urllib.parse.parse_qs(parsed.query)
                range_hdr = self.headers.get("Range")
                start, end = 0, max(0, fsize - 1)
                status_code = 200
                if range_hdr and fsize > 0:
                    rm = re.match(r"bytes=(\d*)-(\d*)", range_hdr.strip())
                    if rm:
                        s_raw, e_raw = rm.group(1), rm.group(2)
                        if s_raw:
                            start = min(int(s_raw), fsize - 1)
                            end = min(int(e_raw), fsize - 1) if e_raw else fsize - 1
                        elif e_raw:
                            suffix = min(int(e_raw), fsize)
                            start = max(0, fsize - suffix)
                            end = fsize - 1
                        if end >= start:
                            status_code = 206

                send_len = (end - start + 1) if fsize > 0 else 0
                self.send_response(status_code)
                self.send_header("Content-Type", ctype)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(send_len))
                if status_code == 206:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{fsize}")
                if qs.get("download", ["0"])[0] == "1":
                    self.send_header("Content-Disposition", f'attachment; filename="{target.name}"')
                self.end_headers()
                if send_len > 0:
                    with open(target, "rb") as fp:
                        fp.seek(start)
                        rem = send_len
                        while rem > 0:
                            chunk = fp.read(min(65536, rem))
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            rem -= len(chunk)
                return

            if parsed.path == "/api/demo_asset":
                qs = urllib.parse.parse_qs(parsed.query)
                kind = qs.get("kind", ["intro"])[0]
                if kind not in ("intro", "outro"):
                    self.send_error(400, "Invalid kind")
                    return
                demo_p = ensure_demo_bumper(kind)
                fsize = demo_p.stat().st_size
                self.send_response(200)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(fsize))
                if qs.get("download", ["0"])[0] == "1":
                    self.send_header("Content-Disposition", f'attachment; filename="{demo_p.name}"')
                self.end_headers()
                self.wfile.write(demo_p.read_bytes())
                return

            self.send_error(404)

        def _stream_upload_to_file(self, dest: Path) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            with open(dest, "wb") as f:
                rem = length
                while rem > 0:
                    chunk = self.rfile.read(min(65536, rem))
                    if not chunk:
                        break
                    f.write(chunk)
                    rem -= len(chunk)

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
                self._stream_upload_to_file(dest)
                (pdir / ".project.json").write_text(json.dumps({"name": orig_name}, ensure_ascii=False), encoding="utf-8")
                for stale in (pdir / "source.srt", pdir / "vi.srt", pdir / ".srt_meta.json"):
                    if stale.exists():
                        stale.unlink()
                current["slug"] = slug
                with STATE_LOCK:
                    JOB_STATE["last_output"] = ""
                    JOB_STATE["last_output_ts"] = 0
                    if not JOB_STATE["running"]:
                        JOB_STATE["steps"] = empty_steps()
                self._send_json({"ok": True, "project": slug, "video": orig_name, "video_rel": f"{slug}/{dest.name}", "projects": list_projects()})
                return

            if parsed.path == "/api/upload_asset":
                qs = urllib.parse.parse_qs(parsed.query)
                kind = (qs.get("kind", [""])[0] or "").strip().lower()
                if kind not in ("intro", "outro", "bgm", "logo"):
                    self._send_json({"ok": False, "error": "Loại tài nguyên không hợp lệ."}, status=400)
                    return
                fname = urllib.parse.unquote(self.headers.get("X-Filename", f"{kind}.bin"))
                orig_name = Path(fname).name or f"{kind}.bin"
                ext = Path(orig_name).suffix.lower()
                allowed = AUDIO_EXTS if kind == "bgm" else (IMAGE_EXTS if kind == "logo" else VIDEO_EXTS)
                if ext not in allowed:
                    self._send_json({"ok": False, "error": f"Định dạng {ext or '(trống)'} không được hỗ trợ cho {kind}."}, status=400)
                    return
                for old in studio_assets_dir.glob(f"custom_{kind}.*"):
                    old.unlink(missing_ok=True)
                dest = studio_assets_dir / f"custom_{kind}{ext}"
                self._stream_upload_to_file(dest)
                (studio_assets_dir / f"{kind}.json").write_text(
                    json.dumps({"name": orig_name, "stored": dest.name}, ensure_ascii=False), encoding="utf-8"
                )
                self._send_json({"ok": True, "kind": kind, "filename": orig_name, "stored": dest.name})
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
                    if not JOB_STATE["running"]:
                        JOB_STATE["steps"] = empty_steps()
                vid = find_project_video(pdir)
                vname = vid.name if vid else slug
                vrel = f"{slug}/{vid.name}" if vid else ""
                meta_p = pdir / ".project.json"
                if meta_p.exists():
                    try:
                        vname = json.loads(meta_p.read_text(encoding="utf-8-sig")).get("name") or vname
                    except Exception:
                        pass
                self._send_json({"ok": True, "project": slug, "video": vname, "video_rel": vrel})
                return

            if parsed.path == "/api/delete_project":
                slug = (body.get("project") or "").strip()
                pdir = (workdir / slug).resolve()
                if slug and workdir.resolve() in pdir.parents and pdir.is_dir():
                    shutil.rmtree(pdir, ignore_errors=True)
                projects = list_projects()
                current["slug"] = projects[0]["slug"] if projects else ""
                with STATE_LOCK:
                    if not JOB_STATE["running"]:
                        JOB_STATE["steps"] = empty_steps()
                    if current["slug"]:
                        rel_out, mtime_out = find_project_output(workdir / current["slug"])
                        JOB_STATE["last_output"] = rel_out
                        JOB_STATE["last_output_ts"] = mtime_out
                    else:
                        JOB_STATE["last_output"] = ""
                        JOB_STATE["last_output_ts"] = 0
                next_vid = find_project_video(workdir / current["slug"]) if current["slug"] else None
                next_rel = f"{current['slug']}/{next_vid.name}" if (current["slug"] and next_vid) else ""
                self._send_json({"ok": True, "project": current["slug"], "projects": projects, "video": projects[0]["name"] if projects else "", "video_rel": next_rel})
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

            def make_step_builders():
                def b_transcribe(cfg: dict, proj_dir: Path, video_file: Path) -> dict:
                    t_cmd = [
                        sys.executable,
                        str(SCRIPTS_DIR / "transcribe.py"),
                        str(video_file),
                        "--output",
                        str(proj_dir / "source.srt"),
                        "--model",
                        cfg.get("whisperModel") or cfg.get("model", "small"),
                        "--device",
                        cfg.get("device", "auto"),
                    ]
                    lang = (cfg.get("lang") if "lang" in cfg else cfg.get("src")) or ""
                    if lang:
                        t_cmd += ["--lang", lang]
                    if cfg.get("separateVocals"):
                        t_cmd += ["--separate-vocals", "--stems-dir", str(proj_dir / "stems")]
                    if cfg.get("diarizeAudio"):
                        t_cmd.append("--diarize")
                    return {"step_key": "transcribe", "job_name": "Tách thoại (Whisper)", "cmd": t_cmd}

                def b_translate(cfg: dict, proj_dir: Path, skip_src_check: bool = False) -> tuple[bool, str, dict | None]:
                    src_srt = proj_dir / "source.srt"
                    if not skip_src_check and not src_srt.exists():
                        return False, "Chưa có file thoại gốc (source.srt)! Hãy bấm 'Tách thoại' trước.", None
                    backend = (cfg.get("backend") or "gemini").strip()
                    model = (cfg.get("model") or ("gemini-3.5-flash-lite" if backend == "gemini" else "qwen2.5:7b")).strip()
                    genre = cfg.get("genre", "auto")
                    custom_prompt = (cfg.get("customPrompt") or "").strip()
                    tr_cmd = [
                        sys.executable,
                        str(SCRIPTS_DIR / "translate_srt.py"),
                        str(src_srt),
                        "--output",
                        str(proj_dir / "vi.srt"),
                        "--backend",
                        backend,
                        "--model",
                        model,
                        "--genre",
                        genre,
                    ]
                    if custom_prompt:
                        tr_cmd += ["--custom-prompt", custom_prompt]
                    if cfg.get("src"):
                        tr_cmd += ["--src", "zh-CN" if cfg["src"] == "zh" else cfg["src"]]
                    rate_str = str(cfg.get("rate") or "").strip().rstrip("%")
                    if rate_str and re.fullmatch(r"[+-]?\d+", rate_str):
                        tr_cmd += ["--base-rate-pct", rate_str]
                    if cfg.get("detectRoles"):
                        tr_cmd.append("--detect-roles")
                    if cfg.get("postInfo"):
                        tr_cmd.append("--post-info")
                    extra_env: dict[str, str] = {}
                    if backend == "gemini":
                        keys = resolve_gemini_keys(cfg.get("apiKey") or "")
                        ok_k, msg_k = check_gemini_cached(keys, model)
                        if not ok_k:
                            return False, msg_k, None
                        extra_env["GEMINI_API_KEYS"] = ",".join(keys)
                        extra_env["GEMINI_API_KEY"] = keys[0]
                    return True, "OK", {"step_key": "translate", "job_name": f"Dịch phụ đề ({backend})", "cmd": tr_cmd, "extra_env": extra_env}

                def b_export(mode: str, cfg: dict, proj_dir: Path, video_file: Path | None, skip_srt_check: bool = False) -> tuple[bool, str, dict | None]:
                    if skip_srt_check:
                        srt_file = proj_dir / "vi.srt"
                    else:
                        ok_r, msg_r, srt_file = validate_before_render(cfg, proj_dir)
                        if not ok_r or srt_file is None:
                            return False, msg_r, None
                    raw_rate = (cfg.get("rate") or "").strip() or "+0%"

                    def resolve_post_flags(for_audio_only: bool = False) -> tuple[bool, str, list[str]]:
                        flags: list[str] = []
                        if not for_audio_only:
                            for kind, cli_flag in (("intro", "--intro"), ("outro", "--outro")):
                                mode_val = (cfg.get(f"{kind}Mode") or "none").strip().lower()
                                if mode_val == "demo":
                                    flags += [cli_flag, "demo"]
                                elif mode_val == "custom":
                                    apath = find_studio_asset(kind)
                                    if not apath:
                                        return False, f"Chưa tải file {kind.upper()} riêng! Hãy bấm nút 'Chọn' hoặc chuyển sang 'Demo Studio'.", []
                                    flags += [cli_flag, str(apath)]
                            if (cfg.get("bgmMode") or "keep").strip().lower() == "custom":
                                bgm_p = find_studio_asset("bgm")
                                if not bgm_p:
                                    return False, "Chưa tải file nhạc nền (BGM) riêng! Hãy bấm nút 'Chọn' để tải file MP3/WAV.", []
                                try:
                                    bvol = max(0.0, min(2.0, float(cfg.get("bgmVolume", 0.30))))
                                except (TypeError, ValueError):
                                    bvol = 0.30
                                flags += ["--bgm-file", str(bgm_p), "--bgm-volume", f"{bvol:.2f}"]
                            if cfg.get("autoCrop"):
                                flags.append("--auto-crop")
                            for cfg_k, cli_k in (
                                ("cropPct", "--crop-pct"),
                                ("brightness", "--brightness"),
                                ("contrast", "--contrast"),
                                ("saturation", "--saturation"),
                                ("sharpness", "--sharpness"),
                                ("fadeSec", "--fade-sec"),
                                ("keyframeSec", "--keyframe-sec"),
                            ):
                                val = cfg.get(cfg_k)
                                if val is not None and str(val).strip() != "":
                                    flags += [cli_k, str(val)]
                            if (cfg.get("layout") or "").strip():
                                flags += ["--layout", cfg["layout"].strip()]
                            if (cfg.get("colorPreset") or "").strip():
                                flags += ["--color-preset", cfg["colorPreset"].strip()]
                            if (cfg.get("titleBanner") or "").strip():
                                flags += ["--title-banner", cfg["titleBanner"].strip()]
                                if cfg.get("titleSec") is not None:
                                    flags += ["--title-sec", str(cfg["titleSec"])]
                            wm_mode = (cfg.get("watermarkMode") or "none").strip().lower()
                            if wm_mode == "custom":
                                logo_p = find_studio_asset("logo")
                                if not logo_p:
                                    return False, "Chưa tải ảnh Logo riêng! Hãy bấm 'Chọn' hoặc chọn 'Chữ tên kênh'.", []
                                flags += ["--watermark-file", str(logo_p)]
                            elif wm_mode == "text" and (cfg.get("watermarkText") or "").strip():
                                flags += ["--watermark-text", cfg["watermarkText"].strip()]
                            if wm_mode in ("custom", "text"):
                                if (cfg.get("watermarkPos") or "").strip():
                                    flags += ["--watermark-pos", cfg["watermarkPos"].strip()]
                                if cfg.get("watermarkOpacity") is not None:
                                    flags += ["--watermark-opacity", str(cfg["watermarkOpacity"])]
                        if cfg.get("loudnorm"):
                            flags.append("--loudnorm")
                        if cfg.get("cleanMetadata"):
                            flags.append("--clean-metadata")
                        if (cfg.get("metaTitle") or "").strip():
                            flags += ["--meta-title", cfg["metaTitle"].strip()]
                        if (cfg.get("metaAuthor") or "").strip():
                            flags += ["--meta-author", cfg["metaAuthor"].strip()]
                        return True, "OK", flags

                    def resolve_tts_flags_and_env() -> tuple[bool, str, list[str], dict[str, str]]:
                        eng = (cfg.get("ttsEngine") or "edge").strip()
                        tts_flags: list[str] = ["--tts-engine", eng]
                        tts_env: dict[str, str] = {}
                        if cfg.get("multiVoice"):
                            tts_flags.append("--multi-voice")
                            sp_voices = cfg.get("speakerVoices")
                            if isinstance(sp_voices, dict):
                                clean_sp = {str(k).strip().upper(): str(v).strip() for k, v in sp_voices.items() if str(v).strip()}
                                if clean_sp:
                                    tts_flags += ["--speaker-voices", json.dumps(clean_sp, ensure_ascii=False)]
                        if eng in GEMINI_TTS_MODELS:
                            keys = resolve_gemini_keys(cfg.get("apiKey") or "")
                            if not keys:
                                return False, "Chưa có GEMINI_API_KEY để chạy Gemini 3.8 TTS! Hãy nhập key hoặc nạp .env.", [], {}
                            tts_env["GEMINI_API_KEYS"] = ",".join(keys)
                            tts_env["GEMINI_API_KEY"] = keys[0]
                            tts_flags += ["--voice-cache-file", str(studio_assets_dir / "gemini_voices.json")]
                            v_sel = (cfg.get("voice") or "Kore").strip()
                            v_prompt = (cfg.get("voicePrompt") or "").strip()
                            if v_sel == "custom" or v_prompt:
                                if not v_prompt:
                                    return False, "Chưa nhập mô tả giọng đọc tự do (Voice Design)!", [], {}
                                tts_flags += ["--voice-prompt", v_prompt]
                            if (cfg.get("voiceStyle") or "").strip():
                                tts_flags += ["--voice-style", cfg["voiceStyle"].strip()]
                        return True, "OK", tts_flags, tts_env

                    if mode == "audio":
                        ok_f, msg_f, post_flags = resolve_post_flags(for_audio_only=True)
                        if not ok_f:
                            return False, msg_f, None
                        ok_t, msg_t, tts_flags, tts_env = resolve_tts_flags_and_env()
                        if not ok_t:
                            return False, msg_t, None
                        out_file = proj_dir / "dubbed_voice.mp3"
                        vid_arg = str(video_file) if video_file and video_file.exists() else "-"
                        e_cmd = [
                            sys.executable, str(SCRIPTS_DIR / "dub.py"), vid_arg, str(srt_file),
                            "--audio-only", "--output", str(out_file),
                            "--voice", cfg.get("voice", "vi-VN-NamMinhNeural"), "--rate", raw_rate,
                            *tts_flags, *post_flags,
                        ]
                        return True, "OK", {"step_key": "export", "job_name": "Xuất Audio MP3", "cmd": e_cmd, "extra_env": tts_env, "output_path": f"{proj_dir.name}/dubbed_voice.mp3"}
                    if not video_file or not video_file.exists():
                        return False, "Chưa có file video trong thư mục này.", None
                    ok_f, msg_f, post_flags = resolve_post_flags(for_audio_only=False)
                    if not ok_f:
                        return False, msg_f, None
                    if mode == "sub":
                        out_file = proj_dir / "vietsub.mp4"
                        e_cmd = [sys.executable, str(SCRIPTS_DIR / "render_sub.py"), str(video_file), str(srt_file), "--output", str(out_file), "--mask-mode", cfg.get("maskMode", "none")]
                        if cfg.get("maskBox"):
                            e_cmd += ["--mask-box", cfg["maskBox"]]
                        if cfg.get("separateVocals"):
                            e_cmd += ["--separate-vocals", "--stems-dir", str(proj_dir / "stems")]
                        e_cmd += post_flags
                        return True, "OK", {"step_key": "export", "job_name": "Xuất VietSub MP4", "cmd": e_cmd, "output_path": f"{proj_dir.name}/vietsub.mp4"}
                    ok_t, msg_t, tts_flags, tts_env = resolve_tts_flags_and_env()
                    if not ok_t:
                        return False, msg_t, None
                    out_file = proj_dir / "dubbed.mp4"
                    e_cmd = [sys.executable, str(SCRIPTS_DIR / "dub.py"), str(video_file), str(srt_file), "--output", str(out_file), "--voice", cfg.get("voice", "vi-VN-NamMinhNeural"), "--rate", raw_rate]
                    if cfg.get("separateVocals"):
                        e_cmd += ["--separate-vocals", "--stems-dir", str(proj_dir / "stems")]
                    if cfg.get("withSub"):
                        e_cmd += ["--with-sub", "--mask-mode", cfg.get("maskMode", "none")]
                        if cfg.get("maskBox"):
                            e_cmd += ["--mask-box", cfg["maskBox"]]
                    e_cmd += [*tts_flags, *post_flags]
                    return True, "OK", {"step_key": "export", "job_name": "Xuất Lồng Tiếng MP4", "cmd": e_cmd, "extra_env": tts_env, "output_path": f"{proj_dir.name}/dubbed.mp4"}

                return b_transcribe, b_translate, b_export

            if parsed.path == "/api/batch/add":
                global _BATCH_COUNTER
                proj_list = list_projects()
                proj_map = {p["slug"]: p for p in proj_list}
                slugs_req = list(body.get("projects") or [])
                if body.get("all_projects"):
                    slugs_req = [p["slug"] for p in proj_list]
                urls_req = [str(u).strip() for u in (body.get("urls") or []) if str(u).strip()]
                added = 0
                with STATE_LOCK:
                    existing_slugs = {it["slug"] for it in BATCH_STATE["items"] if it["status"] in ("pending", "running") and it.get("slug")}
                    existing_urls = {it["url"] for it in BATCH_STATE["items"] if it["status"] in ("pending", "running") and it.get("url")}
                    for sl in slugs_req:
                        sl = str(sl).strip()
                        if sl in proj_map and sl not in existing_slugs:
                            _BATCH_COUNTER += 1
                            BATCH_STATE["items"].append({
                                "id": f"b{_BATCH_COUNTER}",
                                "kind": "project",
                                "slug": sl,
                                "name": proj_map[sl]["name"],
                                "url": "",
                                "status": "pending",
                                "stage": "Chờ trong hàng đợi",
                                "output_path": "",
                                "elapsed_s": 0.0,
                                "error": "",
                            })
                            existing_slugs.add(sl)
                            added += 1
                    for u in urls_req:
                        if u not in existing_urls:
                            _BATCH_COUNTER += 1
                            BATCH_STATE["items"].append({
                                "id": f"b{_BATCH_COUNTER}",
                                "kind": "url",
                                "slug": "",
                                "name": u,
                                "url": u,
                                "status": "pending",
                                "stage": "Chờ tải từ URL",
                                "output_path": "",
                                "elapsed_s": 0.0,
                                "error": "",
                            })
                            existing_urls.add(u)
                            added += 1
                    BATCH_STATE["total"] = len(BATCH_STATE["items"])
                self._send_json({"ok": True, "added": added, "total": BATCH_STATE["total"]})
                return

            if parsed.path == "/api/batch/remove":
                with STATE_LOCK:
                    if body.get("clear_all"):
                        BATCH_STATE["items"] = [it for it in BATCH_STATE["items"] if it["status"] == "running"]
                    elif body.get("clear_done"):
                        BATCH_STATE["items"] = [it for it in BATCH_STATE["items"] if it["status"] in ("pending", "running")]
                    elif body.get("id"):
                        bid = str(body["id"])
                        BATCH_STATE["items"] = [it for it in BATCH_STATE["items"] if it["id"] != bid or it["status"] == "running"]
                    BATCH_STATE["done"] = sum(1 for it in BATCH_STATE["items"] if it["status"] == "done")
                    BATCH_STATE["failed"] = sum(1 for it in BATCH_STATE["items"] if it["status"] == "error")
                    BATCH_STATE["total"] = len(BATCH_STATE["items"])
                self._send_json({"ok": True})
                return

            if parsed.path == "/api/batch/stop":
                with STATE_LOCK:
                    if BATCH_STATE["running"]:
                        BATCH_STATE["stop_requested"] = True
                self._send_json({"ok": True})
                return

            if parsed.path == "/api/batch/start":
                b_transcribe, b_translate, b_export = make_step_builders()
                mode = (body.get("outputMode") or "dub").strip()
                if mode not in ("dub", "sub", "audio"):
                    mode = "dub"
                from_step = (body.get("fromStep") or "transcribe").strip()
                auto_mask = bool(body.get("autoMask", True))

                if (body.get("backend") or "gemini").strip() == "gemini":
                    g_model = (body.get("model") or "gemini-3.5-flash-lite").strip()
                    ok_k, msg_k = check_gemini_cached(resolve_gemini_keys(body.get("apiKey") or ""), g_model)
                    if not ok_k:
                        self._send_json({"error": msg_k}, status=400)
                        return

                with STATE_LOCK:
                    if JOB_STATE["running"] or BATCH_STATE["running"]:
                        self._send_json({"error": "Đang có tác vụ khác chạy, vui lòng đợi hoàn tất."}, status=409)
                        return
                    pending_ids = [it["id"] for it in BATCH_STATE["items"] if it["status"] in ("pending", "error")]
                    if not pending_ids:
                        self._send_json({"error": "Hàng đợi chưa có video nào cần chạy."}, status=400)
                        return
                    for it in BATCH_STATE["items"]:
                        if it["id"] in pending_ids:
                            it["status"] = "pending"
                            it["error"] = ""
                            it["stage"] = "Chờ trong hàng đợi"
                    JOB_STATE["running"] = True
                    BATCH_STATE["running"] = True
                    BATCH_STATE["stop_requested"] = False
                    BATCH_STATE["done"] = sum(1 for it in BATCH_STATE["items"] if it["status"] == "done")
                    BATCH_STATE["failed"] = 0
                    BATCH_STATE["total"] = len(BATCH_STATE["items"])

                cfg_snapshot = dict(body)

                def batch_worker() -> None:
                    try:
                        for bid in pending_ids:
                            with STATE_LOCK:
                                if BATCH_STATE["stop_requested"]:
                                    break
                                cur_it = next((x for x in BATCH_STATE["items"] if x["id"] == bid), None)
                                if not cur_it:
                                    continue
                                cur_it["status"] = "running"
                                cur_it["stage"] = "Đang chuẩn bị..."
                                BATCH_STATE["current_id"] = bid

                            t0 = time.time()
                            try:
                                if cur_it["kind"] == "url" and not cur_it["slug"]:
                                    u_hash = hashlib.sha1(cur_it["url"].encode("utf-8")).hexdigest()[:8]
                                    slug = f"url_{u_hash}"
                                    pdir = workdir / slug
                                    pdir.mkdir(parents=True, exist_ok=True)
                                    dl_path = pdir / "source.mp4"
                                    with STATE_LOCK:
                                        cur_it["stage"] = "Đang tải video từ URL..."
                                    subprocess.run(
                                        [sys.executable, str(SCRIPTS_DIR / "fetch.py"), cur_it["url"], "--output", str(dl_path)],
                                        check=True,
                                    )
                                    (pdir / ".project.json").write_text(json.dumps({"name": cur_it["url"]}, ensure_ascii=False), encoding="utf-8")
                                    with STATE_LOCK:
                                        cur_it["slug"] = slug
                                else:
                                    pdir = workdir / cur_it["slug"]

                                vid = find_project_video(pdir)
                                if not vid or not vid.exists():
                                    raise RuntimeError("Không tìm thấy file video trong thư mục project.")

                                current["slug"] = pdir.name
                                item_cfg = dict(cfg_snapshot)
                                if auto_mask and mode != "audio" and (item_cfg.get("maskMode") or "none") != "none":
                                    with STATE_LOCK:
                                        cur_it["stage"] = "Đang dò & khoanh sub..."
                                    det = detect_longest_subtitle(vid, pdir / "source.srt" if (pdir / "source.srt").exists() else None)
                                    if det.get("box"):
                                        item_cfg["maskBox"] = det["box"]

                                steps_to_run: list[dict] = []
                                if from_step == "translate":
                                    ok2, msg2, s2 = b_translate(item_cfg, pdir, skip_src_check=False)
                                    if not ok2 or not s2:
                                        raise RuntimeError(msg2)
                                    steps_to_run.append(s2)
                                    reset_all = False
                                else:
                                    s1 = b_transcribe(item_cfg, pdir, vid)
                                    ok2, msg2, s2 = b_translate(item_cfg, pdir, skip_src_check=True)
                                    if not ok2 or not s2:
                                        raise RuntimeError(msg2)
                                    steps_to_run.extend([s1, s2])
                                    reset_all = True

                                ok3, msg3, s3 = b_export(mode, item_cfg, pdir, vid, skip_srt_check=True)
                                if not ok3 or not s3:
                                    raise RuntimeError(msg3)
                                steps_to_run.append(s3)

                                with STATE_LOCK:
                                    cur_it["stage"] = f"Đang xử lý ({len(steps_to_run)} bước)..."
                                rc, out_rel = _run_steps_sync(steps_to_run, f"Hàng loạt · {cur_it['name']}", reset_all=reset_all)
                                elapsed = round(max(0.0, time.time() - t0), 1)
                                with STATE_LOCK:
                                    cur_it["elapsed_s"] = elapsed
                                    if rc == 0:
                                        cur_it["status"] = "done"
                                        cur_it["output_path"] = out_rel
                                        cur_it["stage"] = f"Hoàn thành ({out_rel})" if out_rel else "Hoàn thành ✓"
                                        BATCH_STATE["done"] += 1
                                    else:
                                        cur_it["status"] = "error"
                                        cur_it["error"] = f"Thất bại ở bước xử lý (code {rc})"
                                        cur_it["stage"] = cur_it["error"]
                                        BATCH_STATE["failed"] += 1
                            except Exception as exc:
                                elapsed = round(max(0.0, time.time() - t0), 1)
                                with STATE_LOCK:
                                    cur_it["elapsed_s"] = elapsed
                                    cur_it["status"] = "error"
                                    cur_it["error"] = str(exc)
                                    cur_it["stage"] = str(exc)[:140]
                                    BATCH_STATE["failed"] += 1
                    finally:
                        with STATE_LOCK:
                            BATCH_STATE["running"] = False
                            BATCH_STATE["stop_requested"] = False
                            BATCH_STATE["current_id"] = ""
                            JOB_STATE["running"] = False

                threading.Thread(target=batch_worker, daemon=True).start()
                self._send_json({"started": True, "queued": len(pending_ids)})
                return

            if parsed.path == "/api/preview_gemini_voice":
                import asyncio, base64

                eng = (body.get("ttsEngine") or "gemini-lite").strip()
                tts_model = GEMINI_TTS_MODELS.get(eng, "gemini-3.8-flash-lite-tts")
                keys = resolve_gemini_keys(body.get("apiKey") or "")
                if not keys:
                    self._send_json({"error": "Chưa có GEMINI_API_KEY để thử giọng Gemini TTS."}, status=400)
                    return
                v_sel = (body.get("geminiVoice") or "Kore").strip()
                v_prompt = (body.get("voicePrompt") or "").strip()
                v_style = (body.get("voiceStyle") or "").strip()
                try:
                    voice_id = v_sel
                    sample_bytes = None
                    if v_sel == "custom" or v_prompt:
                        if not v_prompt:
                            self._send_json({"error": "Hãy nhập mô tả giọng đọc ở ô Voice Design."}, status=400)
                            return
                        voice_id, sample_bytes = create_or_get_gemini_voice(
                            v_prompt, tts_model, keys, cache_path=studio_assets_dir / "gemini_voices.json"
                        )
                    if not sample_bytes:
                        with tempfile.TemporaryDirectory() as tmp_v:
                            wav_paths = asyncio.run(
                                synth_cues_gemini(
                                    [SrtEntry(1, 0, 3000, "Xin chào, đây là giọng đọc thử của Video Translate Studio.")],
                                    Path(tmp_v),
                                    [voice_id],
                                    tts_model,
                                    keys,
                                    style=v_style,
                                    concurrency=1,
                                )
                            )
                            sample_bytes = wav_paths[0].read_bytes()
                    self._send_json({"ok": True, "voice_id": voice_id, "audio_b64": base64.b64encode(sample_bytes).decode("ascii")})
                except Exception as exc:
                    self._send_json({"error": f"Lỗi tạo giọng thử Gemini: {exc}"}, status=400)
                return

            pdir = active_dir()
            if not pdir:
                self._send_json({"error": "Chưa chọn hoặc tải video nào lên."}, status=400)
                return

            if parsed.path == "/api/diarize":
                video_file = find_project_video(pdir)
                if not video_file or not video_file.exists():
                    self._send_json({"error": "Chưa có file video trong thư mục này để quét âm thanh."}, status=400)
                    return
                srt_cand = (pdir / "source.srt") if (pdir / "source.srt").is_file() else (pdir / "vi.srt")
                if not srt_cand.is_file():
                    self._send_json({"error": "Chưa có file source.srt hoặc vi.srt để đối chiếu thời gian thoại."}, status=400)
                    return
                d_cmd = [
                    sys.executable,
                    str(SCRIPTS_DIR / "diarize.py"),
                    str(video_file),
                    "--srt",
                    str(srt_cand),
                    "--output",
                    str(pdir / "speakers.json"),
                    "--roles-out",
                    str(pdir / "vi.roles.json"),
                ]
                ok = run_pipeline(
                    [{"step_key": "transcribe", "job_name": "Tách người nói từ Audio (CAM++ ONNX)", "cmd": d_cmd}],
                    reset_all=False,
                )
                self._send_json(
                    {"ok": ok, "started": ok, "error": "" if ok else "Đang có tác vụ khác chạy."},
                    status=200 if ok else 409,
                )
                return

            if parsed.path == "/api/post_info":
                vi_path = pdir / "vi.srt"
                srt_src = vi_path if vi_path.is_file() else (pdir / "source.srt")
                if not srt_src.is_file():
                    self._send_json({"error": "Chưa có file vi.srt hoặc source.srt trong project này."}, status=400)
                    return
                entries = parse_srt(srt_src.read_text(encoding="utf-8"))
                if not entries:
                    self._send_json({"error": "File phụ đề rỗng."}, status=400)
                    return
                try:
                    keys = resolve_gemini_keys(body.get("apiKey") or "")
                    info = generate_post_info(
                        entries,
                        model=(body.get("model") or "gemini-3.5-flash-lite").strip(),
                        api_key=",".join(keys) if keys else None,
                        custom_prompt=(body.get("customPrompt") or "").strip(),
                    )
                    (pdir / "post_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
                    txt = format_post_info_txt(info)
                    (pdir / "post_info.txt").write_text(txt, encoding="utf-8")
                    self._send_json({"ok": True, "info": info, "text": txt})
                except Exception as exc:
                    self._send_json({"error": f"Lỗi tạo bài đăng: {exc}"}, status=400)
                return

            if parsed.path == "/api/save_srt":
                raw_entries = body.get("entries", [])
                if not raw_entries:
                    self._send_json({"error": "Chưa có dòng phụ đề nào để cập nhật."}, status=400)
                    return
                entries = [SrtEntry(e["index"], e["start_ms"], e["end_ms"], e["text"]) for e in raw_entries]
                vi_path = pdir / "vi.srt"
                vi_path.write_text(format_srt(entries), encoding="utf-8")
                roles_in = body.get("roles")
                if isinstance(roles_in, dict):
                    clean_roles = {
                        str(k): str(v).strip().upper()
                        for k, v in roles_in.items()
                        if re.fullmatch(r"S\d+|M|F", str(v).strip().upper())
                    }
                    roles_p = pdir / "vi.roles.json"
                    if clean_roles:
                        roles_p.write_text(json.dumps(clean_roles, ensure_ascii=False, indent=2), encoding="utf-8")
                    elif roles_p.exists():
                        roles_p.unlink()
                meta_path = pdir / ".srt_meta.json"
                meta = {"backend": "manual"}
                if meta_path.exists():
                    try:
                        prev_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                        if isinstance(prev_meta, dict) and prev_meta.get("backend"):
                            meta["backend"] = prev_meta["backend"]
                    except Exception:
                        pass
                meta["edited"] = True
                meta["vi_mtime"] = vi_path.stat().st_mtime
                meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
                self._send_json({"ok": True})
                return

            build_transcribe_step, build_translate_step, build_export_step = make_step_builders()

            if parsed.path == "/api/cleanup":
                with STATE_LOCK:
                    if JOB_STATE["running"]:
                        self._send_json({"error": "Đang có tác vụ chạy, vui lòng đợi hoàn tất rồi mới dọn tạm."}, status=409)
                        return
                src_vid = find_project_video(pdir)
                stats = cleanup_project_temp(
                    pdir,
                    ui_temp_dir=temp_dir,
                    dry_run=bool(body.get("dry_run")),
                    protected_paths=[src_vid] if src_vid else None,
                )
                self._send_json({"ok": True, **stats})
                return

            vid = find_project_video(pdir)
            if parsed.path == "/api/detect_longest_sub":
                if not vid or not vid.exists():
                    self._send_json({"error": "Chưa có file video trong thư mục này."}, status=400)
                    return
                res = detect_longest_subtitle(vid, pdir / "source.srt")
                self._send_json({"ok": True, **res})
                return

            if parsed.path == "/api/dub_audio":
                ok, msg, step = build_export_step("audio", body, pdir, vid)
                if not ok or not step:
                    self._send_json({"error": msg}, status=400)
                    return
                run_job(step["cmd"], step["output_path"], extra_env=step.get("extra_env"), job_name=step["job_name"], step_key="export")
                self._send_json({"started": True})
                return

            if not vid or not vid.exists():
                self._send_json({"error": "Chưa có file video trong thư mục này."}, status=400)
                return

            if parsed.path == "/api/transcribe":
                step = build_transcribe_step(body, pdir, vid)
                run_job(step["cmd"], job_name=step["job_name"], step_key="transcribe")
            elif parsed.path == "/api/translate":
                ok, msg, step = build_translate_step(body, pdir)
                if not ok or not step:
                    self._send_json({"error": msg}, status=400)
                    return
                run_job(step["cmd"], extra_env=step.get("extra_env"), job_name=step["job_name"], step_key="translate")
            elif parsed.path == "/api/render_sub":
                ok, msg, step = build_export_step("sub", body, pdir, vid)
                if not ok or not step:
                    self._send_json({"error": msg}, status=400)
                    return
                run_job(step["cmd"], step["output_path"], job_name=step["job_name"], step_key="export")
            elif parsed.path == "/api/dub":
                ok, msg, step = build_export_step("dub", body, pdir, vid)
                if not ok or not step:
                    self._send_json({"error": msg}, status=400)
                    return
                run_job(step["cmd"], step["output_path"], extra_env=step.get("extra_env"), job_name=step["job_name"], step_key="export")
            elif parsed.path == "/api/run_all":
                mode = (body.get("outputMode") or "dub").strip()
                if mode not in ("dub", "sub", "audio"):
                    mode = "dub"
                from_step = (body.get("fromStep") or "transcribe").strip()
                steps_to_run: list[dict] = []
                if from_step == "translate":
                    ok2, msg2, s2 = build_translate_step(body, pdir, skip_src_check=False)
                    if not ok2 or not s2:
                        self._send_json({"error": msg2}, status=400)
                        return
                    steps_to_run.append(s2)
                    reset_all = False
                else:
                    s1 = build_transcribe_step(body, pdir, vid)
                    ok2, msg2, s2 = build_translate_step(body, pdir, skip_src_check=True)
                    if not ok2 or not s2:
                        self._send_json({"error": msg2}, status=400)
                        return
                    steps_to_run.extend([s1, s2])
                    reset_all = True
                ok3, msg3, s3 = build_export_step(mode, body, pdir, vid, skip_srt_check=True)
                if not ok3 or not s3:
                    self._send_json({"error": msg3}, status=400)
                    return
                steps_to_run.append(s3)
                if not run_pipeline(steps_to_run, reset_all=reset_all):
                    self._send_json({"error": "Đang có tác vụ khác chạy, vui lòng đợi hoàn tất."}, status=409)
                    return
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
