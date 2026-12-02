# Hardcoded Subtitle Masking & ASS Styling Guide

## Choosing `--mask-box x,y,w,h`

1. Run `preview_mask.py` on a frame that shows typical Chinese hardcoded captions.
2. Read the coordinate grid (`0.0` to `1.0` normalized across width and height):
   - `x`: left edge (`0.0` = far left)
   - `y`: top edge (`0.0` = top, `1.0` = bottom)
   - `w`: box width fraction
   - `h`: box height fraction
3. Common Chinese Shorts / Douyin caption positions:
   - Vertical 9:16 bottom third: `0.05,0.74,0.90,0.14`
   - Vertical 9:16 middle-lower: `0.06,0.68,0.88,0.12`
   - Landscape 16:9 bottom bar: `0.08,0.82,0.84,0.13`

## Mask Modes
- `blur`: Gaussian-blurs the region inside the box (`boxblur=18:2`). Best when captions sit over textured scenes.
- `box`: Fills the region with semi-transparent dark bar (`black@0.82`). Best when original captions have heavy white/yellow glow that blur alone cannot hide, and gives clean contrast for Vietnamese subtitles right over it.
- `none`: No masking (when source video has clean frames without burned-in text).
