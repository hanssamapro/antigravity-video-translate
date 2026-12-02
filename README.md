# Antigravity Skill: Video Translate & Dubbing (`video-translate`)

Plugin cho **Google Antigravity** giúp dịch phim / video ngắn (đặc biệt là phim AI Trung Quốc, Douyin, TikTok, YouTube Shorts) sang tiếng Việt theo **cả 3 hướng** với mức tốn token cực thấp (mọi khâu xử lý âm thanh, Whisper, TTS và FFmpeg đều chạy local trên máy của bạn).

---

## Các chế độ hỗ trợ

1. **Hướng 1 — VietSub (Phụ đề tiếng Việt đẹp):**
   - Dùng `faster-whisper` chạy local (CPU hoặc GPU CUDA) tách lời thoại gốc thành `.srt` (**0 token**).
   - Dịch `.srt` sang tiếng Việt (do Antigravity dịch mượt theo văn phong phim — chỉ tốn vài nghìn token cho toàn bộ thoại — hoặc chạy chế độ **0 token** qua `translate_srt.py`).
   - Burn phụ đề `.ass` sắc nét (hỗ trợ cả video dọc 9:16 và ngang 16:9).
2. **Hướng 2 — Che/làm mờ phụ đề cứng gốc (Hardsub Masking):**
   - `preview_mask.py` xuất 1 ảnh khung hình có lưới tọa độ `%` để căn chính xác dải chữ Trung trên màn hình.
   - `render_sub.py` hỗ trợ làm mờ (`--mask-mode blur`) hoặc phủ nền (`--mask-mode box`) trước khi chèn VietSub mới lên trên.
3. **Hướng 3 — Thuyết minh / Lồng tiếng Việt (`dub.py`):**
   - Tạo giọng đọc tiếng Việt miễn phí bằng `edge-tts` (`vi-VN-NamMinhNeural`, `vi-VN-HoaiMyNeural`).
   - Tự điều chỉnh tốc độ (`atempo`) từng câu khớp khít với timestamp `.srt`.
   - Giữ lại âm thanh nền/SFX gốc (chế độ nhẹ bằng **auto-ducking**, hoặc tách hẳn vocal/BGM bằng **`demucs`** nếu máy khỏe có GPU), tùy chọn gắn kèm VietSub (`--with-sub`).

---

## Cài đặt trên máy ở nhà (Windows)

```powershell
git clone https://github.com/hanssamapro/antigravity-video-translate.git "$env:USERPROFILE\.gemini\config\plugins\video-translate"
python "$env:USERPROFILE\.gemini\config\plugins\video-translate\skills\video-translate\scripts\doctor.py"
```

### Mở giao diện Web UI cục bộ (kéo chuột khoanh vùng che chữ & sửa SRT trực tiếp)
```powershell
python "$env:USERPROFILE\.gemini\config\plugins\video-translate\skills\video-translate\scripts\ui.py" --workdir .
```

Nếu máy ở nhà có **card NVIDIA (GPU)** muốn chạy `faster-whisper` siêu nhanh và tách nhạc nền bằng `demucs`:
```powershell
python "$env:USERPROFILE\.gemini\config\plugins\video-translate\skills\video-translate\scripts\doctor.py" --full
```

---

## Tham khảo thêm app GUI mạnh hơn nếu cần chạy hàng loạt
- **[`jianchang512/pyvideotrans`](https://github.com/jianchang512/pyvideotrans)** — Phần mềm Windows GUI chuyên dịch & lồng tiếng đa vai.
- **[`krillinai/OpenCreator`](https://github.com/krillinai/OpenCreator)** — Công cụ dịch/lồng tiếng hỗ trợ tốt video dọc & ngang.
