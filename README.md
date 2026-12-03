# Video Translate Studio (`antigravity-video-translate`)

Bộ công cụ **tách thoại, dịch phụ đề theo ngữ cảnh AI, làm mờ phụ đề gốc và lồng tiếng Việt / xuất audio cho CapCut**, chạy hoàn toàn trên máy của bạn với giao diện **Web UI 2×2** trực quan và hỗ trợ tích hợp làm plugin cho **Google Antigravity**.

---

## Tính năng nổi bật

- **Giao diện Web UI trực quan (`VideoTranslate.bat`)**
  - Bố cục lưới **2×2 cân đối**: phát & tua trực tiếp video nguồn (HTTP Range streaming), kéo chuột khoanh vùng che chữ gốc ngay trên video overlay hoặc bấm **Tìm & khoanh sub** để tự động dò khung hình có phụ đề dài/cao nhất (gồm cả sub xuống 2 dòng) và tự khoanh vùng với padding đều 4 hướng.
  - Sửa phụ đề `vi.srt` inline (tự đồng bộ hoặc bấm **Cập nhật vi.srt** trước khi render), xem trước video/audio thành phẩm và theo dõi tiến trình + log riêng cho từng bước.
  - **Workspace độc lập theo từng video & hỗ trợ xuất đè**: mỗi video tự tạo thư mục riêng trong `workspace/`, dễ chuyển đổi hoặc render lại đè lên file cũ (`vi.srt`, `vietsub.mp4`, `dubbed.mp4`) mà không sinh rác hay cache trình duyệt cũ.
- **Tách thoại offline bằng `faster-whisper`**
  - Hỗ trợ CPU hoặc GPU NVIDIA (`cuda`), chọn linh hoạt model (`tiny`, `small`, `medium`, `large-v3`) và ngôn ngữ nguồn (`zh`, `en`, `ja`, `ko`, tự động).
  - Xử lý giải mã âm thanh 16kHz WAV trực tiếp qua FFmpeg để tương thích ổn định trên Windows và các bản PyAV mới.
- **Dịch phụ đề AI đọc hiểu toàn bộ ngữ cảnh**
  - Hỗ trợ **Gemini API**, **Google Dịch**, **Ollama (Local)** (và OpenAI-compatible qua CLI).
  - Chế độ mặc định **Tự động theo ngữ cảnh SRT gốc (`--genre auto`)**: đọc trước toàn bộ mạch thoại để xác định thể loại, thuật ngữ và cách xưng hô thống nhất từ đầu đến cuối, kết hợp **Prompt riêng (`--custom-prompt`)** ưu tiên cao nhất hoặc chọn preset nhanh.
  - **Xoay vòng nhiều Gemini API Key (`.env` / `.txt` / `.json`)**: nạp file `.env` chứa nhiều key trực tiếp trên Web UI, tự chuyển key khi gặp `HTTP 429`/nghẽn mạng và tự hạ sang `gemini-3.5-flash-lite` khi model Pro bị `limit: 0` trên key miễn phí hoặc `503` quá tải.
- **3 chế độ xuất thành phẩm**
  1. **VietSub MP4**: làm mờ/che phụ đề cứng gốc (`blur` / `box` — mặc định chỉ bật mask đúng theo mốc thời gian các câu `.srt`) và burn phụ đề `.ass` sắc nét (hỗ trợ cả video dọc 9:16 và ngang 16:9).
  2. **Lồng tiếng MP4**: tạo giọng đọc tiếng Việt bằng `edge-tts` (`vi-VN-NamMinhNeural`, `vi-VN-HoaiMyNeural`), cắt khoảng lặng dư, tự điều chỉnh tốc độ khớp từng mốc thời gian `.srt`, giữ nhạc nền (auto-ducking hoặc tách lời bằng `demucs`) và tùy chọn gắn kèm VietSub.
  3. **Chỉ xuất Audio MP3 (`--audio-only`)**: xuất riêng track giọng lồng tiếng `.mp3` khớp sẵn timeline để tự ghép nhạc và dựng hậu kỳ trong **CapCut / Premiere**.

---

## Cài đặt & Chạy nhanh (Windows)

### 1. Clone repo & cài thư viện

```powershell
git clone https://github.com/hanssamapro/antigravity-video-translate.git
cd antigravity-video-translate
python skills\video-translate\scripts\doctor.py
```

Nếu muốn cài thêm **`yt-dlp`** (tải video từ URL) và **`demucs`** (tách giọng khỏi nhạc nền):

```powershell
python skills\video-translate\scripts\doctor.py --full
```

> **Lưu ý:** Cần cài sẵn **Python 3.10+** và **`ffmpeg`** trong `PATH`. Nếu dùng làm plugin cho Antigravity, clone trực tiếp vào `"$env:USERPROFILE\.gemini\config\plugins\video-translate"`.

### 2. Mở Web UI

Nhấp đúp **`VideoTranslate.bat`** (hoặc tạo shortcut có icon đẹp bằng **`Create_Shortcut.bat`** rồi mở `Video Translate.lnk`):

```powershell
python skills\video-translate\scripts\ui.py --workdir workspace --port 8765
```

Trình duyệt sẽ tự mở tại `http://127.0.0.1:8765`.

### 3. Tạo file `.env` (1 hoặc nhiều Gemini API Key)

Lấy key miễn phí tại [Google AI Studio](https://aistudio.google.com/apikey), sau đó tạo file `.env` (có thể copy từ [`.env.example`](.env.example)) theo **1 trong các cách sau**:

```env
# Cách 1 (Khuyên dùng): nhiều key cách nhau dấu phẩy để tự động xoay vòng khi gặp 429 / hết quota
GEMINI_API_KEYS=AIzaSy_key_1,AIzaSy_key_2,AIzaSy_key_3

# Cách 2: khai báo 1 key hoặc nhiều dòng đánh số
GEMINI_API_KEY_1=AIzaSy_key_1
GEMINI_API_KEY_2=AIzaSy_key_2
```

- **Hỗ trợ thêm**: file `.txt` (mỗi dòng 1 key `AIza...`) hoặc `.json` (`["AIza...", ...]`).
- **Cách nạp vào Web UI**: ở khung **02 · Tách thoại & Dịch phụ đề**, bấm nút **`Nạp .env`** rồi chọn file `.env` vừa tạo (key sẽ được lưu riêng trong `workspace/.gemini_keys.json`, không bị đẩy lên Git).
- **Cách dùng qua CLI**: truyền `--env-file .env` cho `translate_srt.py`.

---

## Quy trình sử dụng nhanh trên Web UI

> **Chế độ 1 chạm (`▶ Chạy tất cả`):** Chọn đầu ra mong muốn ở góc trên bên phải (`Lồng tiếng MP4` / `VietSub MP4` / `Audio MP3`) rồi bấm **`▶ Chạy tất cả`** để tự động chạy nối tiếp từ **Tách thoại → Dịch phụ đề → Xuất thành phẩm**. Mỗi box bước đều có thanh tiến trình và khung log riêng để theo dõi trực tiếp.

1. **01 · Video nguồn & Vùng che chữ**: Tải video lên (hệ thống tự dò & khoanh sẵn vùng sub) hoặc tua trực tiếp trên trình phát video, bấm **Tìm & khoanh sub** hay kéo chuột trên overlay để chỉnh khung (`Làm mờ (Blur)` / `Hộp tối (Box)`).
2. **02 · Tách thoại & Dịch phụ đề**:
   - Chọn ngôn ngữ gốc + model Whisper → **Tách thoại** để sinh `source.srt`.
   - Chọn **Gemini API** (dán key hoặc bấm **Nạp `.env`** nếu có nhiều key), chọn **Văn phong** (`Tự động` hoặc preset) / nhập **Prompt riêng** → **Dịch phụ đề** (hoặc **↻ Dịch lại & Xuất** ở thanh trên cùng để chạy đè bản dịch và thành phẩm cũ).
3. **03 · Phụ đề (`vi.srt`)**: Chỉnh sửa trực tiếp câu tiếng Việt nếu cần rồi bấm **Cập nhật vi.srt** (Web UI cũng tự đồng bộ bản sửa trước khi render).
4. **04 · Xuất thành phẩm & Kết quả**: Chọn giọng đọc, tốc độ, tùy chọn tách nhạc nền / kèm VietSub rồi bấm **VietSub MP4**, **Lồng tiếng MP4**, hoặc **Audio MP3** (tự động ghi đè thành phẩm mới nhất của project).

---

## Dùng qua CLI (Tự động hóa / Script)

```powershell
# 1. Tách thoại từ video
python skills/video-translate/scripts/transcribe.py input.mp4 --output work/source.srt --model small --lang zh

# 2. Dịch SRT theo ngữ cảnh tự động + prompt riêng (hỗ trợ file .env nhiều key)
python skills/video-translate/scripts/translate_srt.py work/source.srt --output work/vi.srt --backend gemini --model gemini-3.5-flash-lite --env-file keys.env --genre auto --custom-prompt "Giữ thuật ngữ chuẩn, xưng hô tự nhiên"

# 3A. Xuất video VietSub có làm mờ phụ đề gốc
python skills/video-translate/scripts/render_sub.py input.mp4 work/vi.srt --output work/vietsub.mp4 --mask-mode blur --mask-box 0.05,0.75,0.90,0.14

# 3B. Xuất video lồng tiếng (kèm VietSub + giữ nhạc nền)
python skills/video-translate/scripts/dub.py input.mp4 work/vi.srt --output work/dubbed.mp4 --voice vi-VN-NamMinhNeural --with-sub

# 3C. Chỉ xuất file audio lồng tiếng (.mp3) để hậu kỳ CapCut
python skills/video-translate/scripts/dub.py - work/vi.srt --audio-only --output work/dubbed_voice.mp3 --voice vi-VN-NamMinhNeural
```

---

## Cấu trúc dự án

```text
├── VideoTranslate.bat            # Khởi động nhanh Web UI trên Windows (port 8765)
├── Create_Shortcut.bat           # Tạo shortcut "Video Translate.lnk" gắn icon assets/app.ico
├── assets/app.ico                # Icon studio cho shortcut và trình khởi chạy
├── .env.example                  # File mẫu hướng dẫn khai báo 1 hoặc nhiều Gemini API Key
├── CHECKLIST.md                  # Checklist lộ trình nâng cấp local (Audio/TTS, NVENC, Batch, Agent)
├── plugin.json                   # Metadata plugin cho Google Antigravity
├── .gitignore                    # Chặn workspace/, *.mp4, *.srt, *.lnk, .env, .gemini_keys.json
└── skills/video-translate/
    ├── SKILL.md                  # Hướng dẫn pipeline cho Antigravity Agent
    ├── references/               # Tài liệu tham khảo styling ASS & prompt dịch
    └── scripts/
        ├── ui.py                 # Web UI Server (HTTP + giao diện 2×2)
        ├── doctor.py             # Kiểm tra & cài dependencies
        ├── fetch.py              # Tải video từ link (yt-dlp)
        ├── transcribe.py         # Tách thoại local (faster-whisper)
        ├── translate_srt.py      # Dịch SRT (Gemini multi-key, Google, Ollama, OpenAI)
        ├── preview_mask.py       # Xuất ảnh khung hình kiểm tra vùng che hardsub
        ├── render_sub.py         # Làm mờ hardsub + burn VietSub (.ass)
        ├── dub.py                # Lồng tiếng Edge-TTS + FFmpeg / xuất MP3 audio-only
        └── common.py             # Tiện ích SRT, ASS, FFmpeg, UTF-8 stdio
```

> **Bảo mật khi chia sẻ:** Thư mục `workspace/`, các file `.env`, `.gemini_key`, `.gemini_keys.json`, video và phụ đề đều đã được loại trừ trong `.gitignore` để không bao giờ lộ API key cá nhân khi đẩy code lên Git.
