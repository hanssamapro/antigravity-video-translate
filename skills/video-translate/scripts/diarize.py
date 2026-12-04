#!/usr/bin/env python3
"""True acoustic speaker diarization using 3D-Speaker CAM++ ONNX + F0 pitch analysis."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import urllib.request
import wave
from pathlib import Path
from typing import Callable

import numpy as np

from common import SrtEntry, emit_progress, ffmpeg_exe, parse_srt

CAMPP_MODEL_NAME = "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
CAMPP_MODEL_URL = (
    "https://huggingface.co/csukuangfj/speaker-embedding-models/resolve/main/"
    "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
)
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "video-translate" / "diarization"


def ensure_diarization_model(
    cache_dir: Path | None = None,
    progress_cb: Callable[[str], None] | None = None,
) -> Path:
    """Download and cache the 27MB 3D-Speaker CAM++ ONNX model if not already present."""
    d = cache_dir or DEFAULT_CACHE_DIR
    d.mkdir(parents=True, exist_ok=True)
    target = d / CAMPP_MODEL_NAME
    if target.is_file() and target.stat().st_size > 1_000_000:
        return target
    if progress_cb:
        progress_cb("Đang tải model tách giọng nói gốc (CAM++ ONNX ~27MB, chỉ 1 lần)...")
    tmp = d / f".{CAMPP_MODEL_NAME}.part"
    try:
        urllib.request.urlretrieve(CAMPP_MODEL_URL, tmp)
        if not tmp.is_file() or tmp.stat().st_size < 1_000_000:
            raise RuntimeError("File model CAM++ ONNX tải về không hợp lệ.")
        os.replace(str(tmp), str(target))
        return target
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def extract_wav_16k(audio_src: Path, wav_out: Path) -> None:
    """Extract mono 16kHz PCM WAV from video or audio file via ffmpeg."""
    subprocess.run(
        [
            ffmpeg_exe(),
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(audio_src),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(wav_out),
        ],
        check=True,
    )


def load_wav_16k_f32(wav_path: Path) -> np.ndarray:
    """Read 16kHz mono PCM WAV into float32 numpy array normalized to [-1, 1]."""
    with wave.open(str(wav_path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def find_cached_vocals(video_path: Path, project_dir: Path | None = None) -> Path | None:
    """Return existing Demucs clean vocals.wav if cached in stems directory."""
    stem_name = video_path.stem
    candidates: list[Path] = []
    if project_dir is not None:
        candidates.append(project_dir / "stems" / stem_name / "vocals.wav")
    candidates.append(video_path.parent / "stems" / stem_name / "vocals.wav")
    for c in candidates:
        if c.is_file() and c.stat().st_size > 4096:
            return c
    return None


def extract_kaldi_fbank(wav_f32: np.ndarray, sr: int = 16000) -> np.ndarray:
    """Compute 80-dim global-mean normalized Kaldi log-Mel Fbank for 3D-Speaker CAM++."""
    x = wav_f32.astype(np.float64) * 32768.0
    frame_len = int(0.025 * sr)   # 400 samples
    frame_shift = int(0.010 * sr) # 160 samples
    n_fft = 512
    n_mels = 80
    if len(x) < frame_len:
        x = np.pad(x, (0, frame_len - len(x)))
    num_frames = 1 + (len(x) - frame_len) // frame_shift
    idx = np.arange(frame_len)[None, :] + np.arange(num_frames)[:, None] * frame_shift
    frames = x[idx].copy()
    frames -= frames.mean(axis=1, keepdims=True)

    pre = np.empty_like(frames)
    pre[:, 0] = frames[:, 0] * (1.0 - 0.97)
    pre[:, 1:] = frames[:, 1:] - 0.97 * frames[:, :-1]

    t = np.linspace(0.0, 2.0 * np.pi, frame_len, endpoint=False)
    povey = np.power(0.5 - 0.5 * np.cos(t), 0.85)
    spec = np.abs(np.fft.rfft(pre * povey[None, :], n=n_fft, axis=1)) ** 2

    def hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
        return 1127.0 * np.log(1.0 + np.asarray(hz) / 700.0)

    def mel_to_hz(mel: np.ndarray) -> np.ndarray:
        return 700.0 * (np.exp(mel / 1127.0) - 1.0)

    mels = np.linspace(float(hz_to_mel(20.0)), float(hz_to_mel(7600.0)), n_mels + 2)
    hzs = mel_to_hz(mels)
    fft_freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    fb = np.zeros((n_fft // 2 + 1, n_mels), dtype=np.float64)
    for m in range(1, n_mels + 1):
        f_l, f_c, f_r = hzs[m - 1], hzs[m], hzs[m + 1]
        up = (fft_freqs - f_l) / max(1e-12, f_c - f_l)
        dn = (f_r - fft_freqs) / max(1e-12, f_r - f_c)
        fb[:, m - 1] = np.maximum(0.0, np.minimum(up, dn))

    mel_e = np.maximum(spec @ fb, 1e-6)
    feat = np.log(mel_e).astype(np.float32)
    feat -= feat.mean(axis=0, keepdims=True)
    return feat


def estimate_f0_hz(wav_f32: np.ndarray, sr: int = 16000) -> float:
    """Estimate median fundamental frequency F0 (Hz) over voiced speech frames."""
    frame_len = int(0.040 * sr)
    hop = int(0.015 * sr)
    min_lag, max_lag = int(sr / 380), int(sr / 65)
    pitches: list[float] = []
    for start in range(0, max(0, len(wav_f32) - frame_len), hop):
        seg = wav_f32[start : start + frame_len]
        rms = float(np.sqrt(np.mean(seg * seg)))
        if rms < 0.015:
            continue
        seg = seg - float(np.mean(seg))
        acf = np.correlate(seg, seg, mode="full")[frame_len - 1 :]
        if acf[0] <= 1e-9:
            continue
        sub = (acf / acf[0])[min_lag : max_lag + 1]
        if len(sub) == 0:
            continue
        best = int(np.argmax(sub))
        if sub[best] > 0.45:
            pitches.append(sr / float(min_lag + best))
    return float(np.median(pitches)) if pitches else 0.0


def _gender_from_f0(f0_hz: float) -> str:
    if f0_hz <= 0.0:
        return ""
    return "M" if f0_hz < 165.0 else "F"


class OnnxSpeakerEmbedder:
    """Thin wrapper around onnxruntime for 192-dim speaker voiceprint embeddings."""

    def __init__(self, model_path: Path):
        import onnxruntime as ort

        self.sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name
        self.output_name = self.sess.get_outputs()[0].name

    def embed(self, wav_f32: np.ndarray, sr: int = 16000) -> np.ndarray:
        feat = extract_kaldi_fbank(wav_f32, sr=sr)[None, :, :]
        emb = self.sess.run([self.output_name], {self.input_name: feat})[0][0]
        norm = float(np.linalg.norm(emb))
        return (emb / norm).astype(np.float32) if norm > 1e-12 else np.zeros(192, dtype=np.float32)


def diarize_audio_array(
    wav_f32: np.ndarray,
    entries: list[SrtEntry],
    sr: int = 16000,
    max_speakers: int = 6,
    distance_threshold: float = 0.46,
    embedder: OnnxSpeakerEmbedder | None = None,
    model_cache_dir: Path | None = None,
) -> dict:
    """Cluster SRT cues by real speaker voiceprints and estimate per-speaker acoustic pitch."""
    if not entries:
        return {"method": "campplus-onnx", "speakers": {}, "roles": {}}

    if len(entries) == 1:
        s0 = max(0, int(entries[0].start_ms * sr / 1000))
        e0 = min(len(wav_f32), int(entries[0].end_ms * sr / 1000))
        f0 = estimate_f0_hz(wav_f32[s0:e0], sr=sr) if e0 > s0 else 0.0
        g = _gender_from_f0(f0)
        g_txt = f"Nam · {round(f0)}Hz" if g == "M" else (f"Nữ · {round(f0)}Hz" if g == "F" else "Độc thoại")
        sid = "S1"
        return {
            "method": "campplus-onnx",
            "speakers": {
                sid: {
                    "label": f"Người 1 ({g_txt})",
                    "gender": g,
                    "f0_hz": round(f0, 1),
                    "cues": 1,
                    "duration_s": round(max(0.1, (entries[0].end_ms - entries[0].start_ms) / 1000.0), 1),
                }
            },
            "roles": {str(entries[0].index): sid},
        }

    if embedder is None:
        mpath = ensure_diarization_model(cache_dir=model_cache_dir)
        embedder = OnnxSpeakerEmbedder(mpath)

    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import pdist

    total_samples = len(wav_f32)
    max_seg_samples = int(15.0 * sr)

    cue_embs: list[np.ndarray | None] = [None] * len(entries)
    cue_f0: list[float] = [0.0] * len(entries)
    reliable_indices: list[int] = []

    for i, ent in enumerate(entries):
        s_idx = max(0, int(ent.start_ms * sr / 1000))
        e_idx = min(total_samples, int(ent.end_ms * sr / 1000))
        if e_idx <= s_idx:
            continue
        seg = wav_f32[s_idx:e_idx]
        if len(seg) > max_seg_samples:
            mid = len(seg) // 2
            half = max_seg_samples // 2
            seg = seg[mid - half : mid + half]
        rms = float(np.sqrt(np.mean(seg * seg))) if len(seg) else 0.0
        dur_s = len(seg) / float(sr)
        if rms >= 0.008 and dur_s >= 0.25:
            emb = embedder.embed(seg, sr=sr)
            if float(np.linalg.norm(emb)) > 0.5:
                cue_embs[i] = emb
                cue_f0[i] = estimate_f0_hz(seg, sr=sr)
                if dur_s >= 0.45:
                    reliable_indices.append(i)

    # Fallback if almost all clips were shorter than 0.45s
    if len(reliable_indices) < 2:
        reliable_indices = [i for i, emb in enumerate(cue_embs) if emb is not None]

    if len(reliable_indices) <= 1:
        f0_vals = [f for f in cue_f0 if f > 0.0]
        med_f0 = float(np.median(f0_vals)) if f0_vals else 0.0
        g = _gender_from_f0(med_f0)
        g_txt = f"Nam · {round(med_f0)}Hz" if g == "M" else (f"Nữ · {round(med_f0)}Hz" if g == "F" else "Chung")
        total_dur = sum(max(0.1, (e.end_ms - e.start_ms) / 1000.0) for e in entries)
        return {
            "method": "campplus-onnx",
            "speakers": {
                "S1": {
                    "label": f"Người 1 ({g_txt})",
                    "gender": g,
                    "f0_hz": round(med_f0, 1),
                    "cues": len(entries),
                    "duration_s": round(total_dur, 1),
                }
            },
            "roles": {str(e.index): "S1" for e in entries},
        }

    rel_mat = np.stack([cue_embs[i] for i in reliable_indices if cue_embs[i] is not None])
    dists = np.clip(pdist(rel_mat, metric="cosine"), 0.0, 2.0)
    Z = linkage(dists, method="average")
    labels = fcluster(Z, t=distance_threshold, criterion="distance")
    if len(set(labels.tolist())) > max_speakers:
        labels = fcluster(Z, t=max_speakers, criterion="maxclust")

    # Map each reliable cue index to raw cluster label
    raw_assign: dict[int, int] = {idx: int(lbl) for idx, lbl in zip(reliable_indices, labels.tolist())}

    def compute_centroids(assign: dict[int, int]) -> dict[int, np.ndarray]:
        groups: dict[int, list[np.ndarray]] = {}
        for idx, cid in assign.items():
            emb = cue_embs[idx]
            if emb is not None:
                groups.setdefault(cid, []).append(emb)
        cents: dict[int, np.ndarray] = {}
        for cid, vecs in groups.items():
            c = np.mean(np.stack(vecs), axis=0)
            n = float(np.linalg.norm(c))
            cents[cid] = (c / n).astype(np.float32) if n > 1e-12 else vecs[0]
        return cents

    # Merge spurious tiny singleton cluster back into nearest close cluster
    counts: dict[int, int] = {}
    for cid in raw_assign.values():
        counts[cid] = counts.get(cid, 0) + 1
    if len(counts) >= 2 and len(reliable_indices) >= 5:
        cents = compute_centroids(raw_assign)
        major_cids = [c for c, n in counts.items() if n >= 2]
        if major_cids:
            for cid, n in list(counts.items()):
                if n == 1:
                    cvec = cents[cid]
                    best_target = max(major_cids, key=lambda mc: float(np.dot(cvec, cents[mc])))
                    sim = float(np.dot(cvec, cents[best_target]))
                    if sim >= 0.42:
                        for k, v in list(raw_assign.items()):
                            if v == cid:
                                raw_assign[k] = best_target

    centroids = compute_centroids(raw_assign)

    # Assign all remaining cues (short or quiet) to best centroid or nearest assigned neighbor
    cue_clusters: list[int] = [-1] * len(entries)
    for idx, cid in raw_assign.items():
        cue_clusters[idx] = cid

    for i in range(len(entries)):
        if cue_clusters[i] != -1:
            continue
        emb = cue_embs[i]
        if emb is not None and centroids:
            best_c = max(centroids.keys(), key=lambda cid: float(np.dot(emb, centroids[cid])))
            if float(np.dot(emb, centroids[best_c])) >= 0.30:
                cue_clusters[i] = best_c
                continue
        # Nearest neighbor fallback
        best_dist = 10**9
        nearest_c = next(iter(centroids.keys()))
        for j, cid in enumerate(cue_clusters):
            if cid != -1 and abs(j - i) < best_dist:
                best_dist = abs(j - i)
                nearest_c = cid
        cue_clusters[i] = nearest_c

    # Order clusters by total speaking duration DESC -> canonical S1, S2, S3...
    cluster_dur: dict[int, float] = {}
    cluster_first: dict[int, int] = {}
    cluster_cues: dict[int, list[int]] = {}
    for i, cid in enumerate(cue_clusters):
        dur = max(0.1, (entries[i].end_ms - entries[i].start_ms) / 1000.0)
        cluster_dur[cid] = cluster_dur.get(cid, 0.0) + dur
        cluster_first.setdefault(cid, i)
        cluster_cues.setdefault(cid, []).append(i)

    ordered_cids = sorted(cluster_dur.keys(), key=lambda c: (-cluster_dur[c], cluster_first[c]))
    cid_to_sid = {cid: f"S{rank}" for rank, cid in enumerate(ordered_cids, 1)}

    speakers_meta: dict[str, dict] = {}
    for rank, cid in enumerate(ordered_cids, 1):
        sid = f"S{rank}"
        idxs = cluster_cues[cid]
        f0_vals = [cue_f0[i] for i in idxs if cue_f0[i] > 0.0]
        if not f0_vals:
            # Try computing F0 over joined segments if individual cues were very brief
            slices = [
                wav_f32[max(0, int(entries[i].start_ms * sr / 1000)) : min(total_samples, int(entries[i].end_ms * sr / 1000))]
                for i in idxs[:8]
            ]
            joined = np.concatenate([s for s in slices if len(s) > 0]) if slices else np.array([], dtype=np.float32)
            med_f0 = estimate_f0_hz(joined, sr=sr) if len(joined) > int(0.05 * sr) else 0.0
        else:
            med_f0 = float(np.median(f0_vals))
        g = _gender_from_f0(med_f0)
        g_txt = f"Nam · {round(med_f0)}Hz" if g == "M" else (f"Nữ · {round(med_f0)}Hz" if g == "F" else "Chung")
        speakers_meta[sid] = {
            "label": f"Người {rank} ({g_txt})",
            "gender": g,
            "f0_hz": round(med_f0, 1),
            "cues": len(idxs),
            "duration_s": round(cluster_dur[cid], 1),
        }

    roles_map = {str(entries[i].index): cid_to_sid[cue_clusters[i]] for i in range(len(entries))}
    return {"method": "campplus-onnx", "speakers": speakers_meta, "roles": roles_map}


def diarize_media_file(
    media_path: Path,
    entries: list[SrtEntry],
    project_dir: Path | None = None,
    max_speakers: int = 6,
    distance_threshold: float = 0.46,
) -> dict:
    """Run acoustic speaker diarization on a video or audio file, reusing clean Demucs vocals if cached."""
    mpath = ensure_diarization_model(progress_cb=lambda msg: emit_progress(12, msg))
    embedder = OnnxSpeakerEmbedder(mpath)
    vocals = find_cached_vocals(media_path, project_dir=project_dir)
    audio_src = vocals if vocals else media_path
    with tempfile.TemporaryDirectory() as td:
        wav_16k = Path(td) / "diarize_16k.wav"
        emit_progress(28, "Đang tách âm thanh 16kHz để phân tích giọng nói gốc...")
        extract_wav_16k(audio_src, wav_16k)
        wav_f32 = load_wav_16k_f32(wav_16k)
    emit_progress(55, f"Đang quét voiceprint ({len(entries)} đoạn thoại)...")
    return diarize_audio_array(
        wav_f32,
        entries,
        sr=16000,
        max_speakers=max_speakers,
        distance_threshold=distance_threshold,
        embedder=embedder,
    )


def save_diarization_result(
    result: dict,
    speakers_path: Path,
    roles_path: Path | None = None,
) -> None:
    """Persist speaker metadata (`speakers.json`) and cue->speaker mapping (`vi.roles.json`)."""
    speakers_path.parent.mkdir(parents=True, exist_ok=True)
    speakers_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if roles_path is not None:
        roles = result.get("roles") or {}
        if roles:
            roles_path.write_text(json.dumps(roles, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Acoustic speaker diarization using 3D-Speaker CAM++ ONNX")
    ap.add_argument("media", help="Input video or audio file")
    ap.add_argument("--srt", required=True, help="Input SRT file (source.srt or vi.srt)")
    ap.add_argument("--output", default=None, help="Output speakers.json path (default: <srt_dir>/speakers.json)")
    ap.add_argument("--roles-out", default=None, help="Optional roles JSON output (default: <srt_dir>/vi.roles.json)")
    ap.add_argument("--max-speakers", type=int, default=6, help="Maximum distinct speaker clusters")
    ap.add_argument("--threshold", type=float, default=0.46, help="Cosine distance threshold (0.35..0.60)")
    args = ap.parse_args()

    media_p = Path(args.media).resolve()
    srt_p = Path(args.srt).resolve()
    if not media_p.is_file():
        sys.exit(f"Media file not found: {media_p}")
    if not srt_p.is_file():
        sys.exit(f"SRT file not found: {srt_p}")

    entries = parse_srt(srt_p.read_text(encoding="utf-8"))
    if not entries:
        sys.exit("SRT rỗng, không có câu thoại để phân tách người nói.")

    emit_progress(5, "Khởi tạo phân tách người nói từ âm thanh gốc...")
    res = diarize_media_file(
        media_p,
        entries,
        project_dir=srt_p.parent,
        max_speakers=max(1, args.max_speakers),
        distance_threshold=max(0.20, min(0.75, args.threshold)),
    )
    sp_out = Path(args.output) if args.output else (srt_p.parent / "speakers.json")
    roles_out = Path(args.roles_out) if args.roles_out else (srt_p.parent / "vi.roles.json")
    save_diarization_result(res, sp_out, roles_out)

    sp_count = len(res.get("speakers") or {})
    emit_progress(100, f"Đã phân tách {sp_count} người nói từ âm thanh gốc")
    print(f"Detected {sp_count} speaker(s) -> {sp_out}", flush=True)


if __name__ == "__main__":
    main()
