# Checklist Nâng Cấp Thực Chiến — Video Translate Studio

Danh sách các nâng cấp chạy **local** (ưu tiên những thứ giải quyết trực tiếp nỗi đau khi làm video hàng ngày, không làm màu).  
Khi về nhà mở repo lên, chỉ cần chọn từng mục `[ ]` bên dưới để làm tiếp.

---

## P0 · Chất lượng Audio & Voice Tự Do (Ưu tiên cao nhất)

- [x] **Dịch khớp ngân sách thời gian (`Duration-aware Rewrite`)**
  - Tính ngân sách độ dài chữ cho từng câu dựa trên `slot_ms` (`next_start - start_ms`) ngay trong `translate_srt.py` hoặc trước bước `dub.py`.
  - Câu tiếng Việt nào vượt ngưỡng đọc tự nhiên (~`> 1.25x` tốc độ chuẩn) thì tự gọi Gemini viết gọn lại trước khi tạo giọng, tránh bị `atempo` tua nhanh giật cục lúc nhanh lúc chậm.
- [ ] **Thêm Voice Tự Do & Clone Giọng Local bằng `OmniVoice` (engine của VoiceStudio)**
  - Model chuẩn là **`OmniVoice`** (`k2-fsa/OmniVoice` hoặc bản fine-tune tiếng Việt như `splendor1811/omnivoice-vietnamese`) — chạy **100% local** trên GPU NVIDIA (khoảng 4–8GB VRAM), license Apache 2.0, không lo giới hạn API.
  - Mở khóa 2 tính năng ăn tiền cho lồng tiếng:
    1. **Voice Design tự do**: mô tả giọng bằng thuộc tính (giới tính, độ tuổi, ngữ điệu) để tạo giọng đọc riêng không đụng hàng với Edge-TTS.
    2. **Zero-shot Voice Cloning xuyên ngôn ngữ**: trích 5–10s giọng gốc của nhân vật trong video (hoặc nạp file mẫu) → cho đọc tiếng Việt bằng chính chất giọng đó.
  - Tích hợp làm engine tùy chọn trong `dub.py` + dropdown chọn Engine trên Web UI: `Edge-TTS (Nhanh/Nhẹ)` · `OmniVoice (Local AI / Clone giọng)` · `Gemini 3.8 TTS (Cloud Voice Design)`.
- [ ] **Tùy chọn Cloud Voice Design nhẹ cho máy yếu (`gemini-3.8-flash-tts` / `gemini-3.8-flash-lite-tts`)**
  - Dành cho trường hợp máy không có GPU/VRAM để chạy `OmniVoice`: tận dụng luôn `GEMINI_API_KEY` hiện có gọi `POST /v1beta/voices` (`type="prompted"`) + `speech_metadata` để tạo giọng tiếng Việt tự do theo prompt.
- [x] **Tách Vocal 1 lần dùng chung cho cả `transcribe.py` và `dub.py`**
  - Khi bật chế độ video nhạc nền to, chạy `demucs` 1 lần để cache `vocals.wav` + `no_vocals.wav` trong thư mục project.
  - `transcribe.py` nghe trên `vocals.wav` (giảm rớt thoại/nghe nhầm chữ do BGM), sau đó `dub.py` tái sử dụng thẳng `no_vocals.wav` khỏi tách lại lần 2.
- [ ] **Tổng hợp giọng song song + Phân vai Nam/Nữ** *(đã xong `Semaphore(4)` song song trong `dub.py`; còn phần Phân vai Nam/Nữ)*
  - Nâng `dub.py` gọi TTS song song có giới hạn (`Semaphore(3..4)`) thay vì đợi tuần tự từng câu.
  - Cho phép Gemini gắn nhãn người nói `[Nam]` / `[Nữ]` khi dịch hội thoại để tự đổi 2 giọng khi lồng tiếng.

---

## P1 · Tốc Độ & Năng Suất Local

- [x] **Bật GPU Encode (`h264_nvenc`) trong `render_sub.py` và `dub.py`**
  - Tự kiểm tra máy có NVIDIA NVENC không; nếu có thì encode bằng `h264_nvenc` (fallback `libx264` nếu lỗi/không có GPU) để giảm thời gian render video gấp 3–6 lần.
- [x] **Hàng đợi xử lý hàng loạt (`Batch Queue`)**
  - Cho phép thêm nhiều video (hoặc nhiều link `yt-dlp`) vào danh sách chờ trên Web UI.
  - Tự chạy tuần tự xuyên đêm: `Tách thoại → Tự khoanh sub 4 cạnh → Dịch → Xuất thành phẩm` cho từng video trong folder riêng biệt.
- [x] **Dọn file tạm thông minh trong `workspace/`**
  - Thêm nút dọn cache/file trung gian (`audio`, frame tạm, bản cũ) nhưng giữ lại `vi.srt`, `source.srt` và file xuất cuối để đỡ phình ổ cứng.

---

## P2 · Hình Ảnh Chuẩn Đăng Nền Tảng (Bỏ hẳn CapCut)

- [x] **Làm mềm 4 viền vùng Blur (`Feathered Mask`)**
  - Thay viền cắt hình chữ nhật sắc cạnh của `boxblur` bằng alpha gradient mờ dần 4 cạnh trong FFmpeg để che chữ gốc tự nhiên hơn trên nền cảnh đẹp.
- [x] **Đóng khung đa tỉ lệ (`16:9` / `9:16` / `1:1` / Gốc) + Tiêu đề mở đầu + Logo/Watermark + `loudnorm`**
  - Tùy chọn giữ nguyên tỉ lệ gốc hoặc đóng khung chuẩn `16:9` (`1920×1080`), `9:16` (`1080×1920`), `1:1` (`1080×1080`), chèn tiêu đề đầu video (ẩn sau N giây hoặc suốt video), gắn Logo PNG / chữ tên kênh ở 4 góc, ghép Intro/Outro demo, thay BGM, xóa metadata và chuẩn hóa `-14 LUFS`.

---

## P3 · Bước Tiến Lên Agent / Tự Động Hóa (Làm sau khi P0–P2 ổn)

- [ ] **Bọc script thành MCP Server (`video-translate-mcp`)**
  - Lộ ra các tool chuẩn (`detect_sub_box`, `transcribe_video`, `translate_srt`, `dub_video`, `render_vietsub`) để kết nối trực tiếp với Antigravity hoặc các MCP khác (Google Drive, Telegram, YouTube).
- [ ] **Telegram Bot nhận link từ xa + Semi-Agent duyệt đăng**
  - Gửi link từ điện thoại → máy ở nhà xử lý xong → gửi clip preview kèm 3 gợi ý Title/Hashtag về Telegram để bấm duyệt hoặc đẩy **Draft / Unlisted** lên YouTube Shorts.
