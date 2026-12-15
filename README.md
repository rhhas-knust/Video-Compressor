# Ketewa

Video and audio tools that run on your device. *Ketewa* means "small" in Twi.
Formerly called ClipShrink.

A command-line tool that shrinks video files while keeping them looking the same.
It wraps [ffmpeg](https://ffmpeg.org) and uses constant-quality (CRF) encoding, so
bits are spent where the picture needs them instead of on a fixed bitrate.

## Requirements
- Python 3.8+
- `ffmpeg` and `ffprobe` on your PATH

## Usage
```bash
python3 videocompressor.py movie.mov                  # -> movie_compressed.mp4
python3 videocompressor.py clips/ -r -o out/          # whole folder, recursive
python3 videocompressor.py movie.mp4 -p high --verify # near-lossless + SSIM score
python3 videocompressor.py movie.mp4 --target-size 25 # aim for ~25 MB (two-pass)
python3 videocompressor.py movie.mp4 --max-height 1080
python3 videocompressor.py movie.mp4 -c h264          # max device compatibility
```

| Option | Meaning |
|---|---|
| `-p high\|balanced\|small` | quality preset (default `balanced`) |
| `-c h265\|h264` | codec; H.265 is ~30-50% smaller at equal quality |
| `--crf N` | manual quality (lower = better) |
| `--speed` | encoder effort; `slow` gives smaller files |
| `--max-height` | downscale only if taller than this |
| `--target-size MB` | two-pass encode to a target size |
| `--verify` | print SSIM (>=0.98 excellent, >=0.95 good) |
| `--dry-run` | show the ffmpeg command only |

Notes: audio is copied untouched when already AAC/MP3/Opus/Vorbis, otherwise
re-encoded to AAC 128k. Outputs that aren't smaller than the original are
discarded (override with `--keep-larger`). The original is never modified.

## Training the Twi (Akan) models (Kaggle or Colab)
Use `training/train_twi_model_kaggle.ipynb` on Kaggle (recommended: a committed
run keeps going for up to 12 hours with the browser closed; setup steps are at
the top of the notebook) or `training/train_twi_model.ipynb` on Colab. Both
fine-tune Whisper base on public Twi/Akan
speech and Helsinki-NLP's many-to-English translator on Twi–English sentence
pairs, reports word error rate and BLEU before and after, exports both to int8
ONNX for transformers.js (`training/twi_model.py`, packages pinned in
`training/requirements-twi.txt`), and pushes them to a `twi-models` branch.
Once merged, Transcribe & notes offers **Twi (Akan)** with an optional English
line under each Twi line; the important points are then picked from the English.

## Installing as an app / Microsoft Store
The web version is an installable PWA (manifest, icons and a network-first
service worker in `web/`). In Edge or Chrome use **Install app**; for the
Microsoft Store, see `store/README.md` (PWABuilder + Partner Center).

## Training the notes model (Google Colab)
The important points can come from a small trained model instead of the built-in
rules. Open `training/train_notes_model.ipynb` in Colab
(https://colab.research.google.com/github/rhhas-knust/Video-Compressor/blob/main/training/train_notes_model.ipynb),
pick a T4 GPU and run all cells (about 30–60 minutes). It fine-tunes ELECTRA-small
on public meeting and news summaries, compares it with the rules, and exports a
~14 MB int8 ONNX model. Upload the resulting `notes-model` folder to `web/models/`
and the page uses it; see `web/models/README.md`.

## Tests
```bash
pip install pytest && python3 -m pytest tests
# the training test also runs when torch, transformers and onnxruntime are installed
```

## Web version (no install, works on Chromebook)
`web/index.html` is a browser app (open it in Chrome). Pick a video, choose
High / Balanced / Smallest and save the result. Nothing is uploaded.

- **Fast mode** (MP4/MOV): reads the file directly with WebCodecs and re-encodes
  the picture with the device's encoder, usually several times faster than
  playback. Audio is copied unchanged. The default format, "Every phone",
  uses H.264 so the result opens on any phone, including in this app on a
  phone. "Smaller (newer devices)" uses H.265 or AV1 when available; AV1
  shrinks already-compressed videos that H.264 cannot, but some phones can't
  open those files. If the output is on course to be no smaller than the
  original, it stops early and says so.
- **Audio**: when compressing, keep the original audio or re-encode it smaller
  (96 or 64 kbps). AAC is used where Chrome can encode it, Opus otherwise.
- **Extract audio**: save the soundtrack as `.m4a`. "Original" copies the AAC
  stream unchanged, instantly; the smaller options re-encode it.
- **Split for Shorts & TikTok**: cut a long video into parts of 30 s to 10 min.
  "Keep original" cuts at keyframes without re-encoding (instant, no quality loss,
  parts never exceed the chosen length). The vertical 9:16 options re-encode each
  part as an H.264 MP4, cropping the middle or fitting over a blurred background,
  with an optional "Part 1/N" label.
- **Transcribe & notes**: turns speech into a timestamped transcript with the
  Whisper model (transformers.js), run on the device. The model (about 40 MB, or
  80 MB for "More accurate") downloads once from Hugging Face and is cached;
  transformers.js itself loads from jsDelivr. The
  page then picks out the important sentences (by repeated topic words and cue
  phrases such as "important" or "remember") and lists the main topics. Save as
  .txt, subtitles (.srt) or notes; a From/To range lets long videos be done in
  pieces. Needs the GitHub Pages version (the claude.ai view blocks the model
  download).
- **Camcorder MTS/M2TS (AVCHD)**: converted to MP4 or M4V first. The H.264
  picture is copied exactly (`web/mts.js` reads the transport stream and joins
  interlaced field pairs), and the Dolby AC-3/MPEG/PCM sound is converted to
  stereo AAC with ffmpeg.wasm (about 32 MB, loaded once). The converted file then
  works with every tool; Compress can also remove interlacing lines.
- **Audio files** (MP3, WAV, M4A, FLAC, OGG, WMA…): made smaller as MP3 or
  M4A/AAC at 192, 128, 64 (mono, voice) or 32 kbps, with ffmpeg.wasm.
- **Real-time mode** (other formats, e.g. MKV): plays the video through once
  with MediaRecorder, so it takes as long as the video. Only compression is
  available in this mode.

Hosted with GitHub Pages (Settings → Pages → Deploy from branch `main`, `/ (root)`):
https://rhhas-knust.github.io/Video-Compressor/ redirects to the app in `web/`.

`web/vendor/` holds the two libraries it uses (mp4box.js, mp4-muxer); serve the
`web/` folder over HTTPS or localhost, since WebCodecs needs a secure context.
