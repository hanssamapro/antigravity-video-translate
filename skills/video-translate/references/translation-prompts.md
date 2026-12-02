# Vietnamese Subtitle & Dubbing Translation Guidelines

When translating `source.srt` into `vi.srt`, keep the **exact** SRT numbering and timestamps untouched, and adapt tone to the video genre.

## General Rules
- Keep lines **short and punchy** (ideally <= 12 words per subtitle cue for vertical 9:16 videos; split into 2 lines with `\n` only when needed).
- For **dubbing (`dub.py`)**, aim for spoken length roughly matching the cue's duration (`~3–4 Vietnamese syllables per second`). Over-long translations force `atempo` speedup and sound rushed.
- Never translate literally word-by-word from Chinese idioms or internet slang; translate meaning and comedic rhythm.

## Genre Tone Presets

| Genre | Pronouns & Tone | Example Adaptation |
|---|---|---|
| **Tu tiên / Cổ trang** | Huynh/đệ, sư phụ/đồ nhi, tại hạ/các hạ, bần đạo, lão tổ | "这丹药废了" -> "Lò đan này toang rồi!" |
| **Đời thường / Công sở hài** | Tôi/ông/bà, sếp/nhân viên, mình/cậu; khẩu ngữ tự nhiên | "又要加班" -> "Lại phải tăng ca nữa à!" |
| **Thú cưng nhân hóa** | Sen/boss, trẫm/ngươi, tui/mấy bà | "铲屎的还不喂饭" -> "Con sen kia, chưa dọn cơm cho trẫm à?" |
| **Kinh dị / Tâm linh** | Câu ngắn, dứt khoát, tạo cảm giác lạnh gáy | "千万别回头" -> "Tuyệt đối đừng quay đầu lại." |
| **Review / Kiến thức** | Mạch lạc, dứt khoát, nhấn hook 3s đầu | "你知道为什么吗" -> "Bạn có biết tại sao không?" |
