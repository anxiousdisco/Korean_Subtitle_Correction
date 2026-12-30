# Korean Subtitle Correction

[Open the OpenCV notebook in Colab](https://colab.research.google.com/github/anxiousdisco/Korean_Subtitle_Correction/blob/opencv/Korean_Subtitle_Correction.ipynb)

The notebook streams video frames with PyAV, detects on-screen captions with OpenCV, and sends representative caption crops to Gemini for OCR. It corrects Korean SRT cues using the corresponding audio and nearby OCR references. It checks high-risk changes against a separate audio-only transcription and preserves the input text when verification is inconclusive.

## Start with a pilot

1. Put the matching video and SRT in `My Drive/SubProject`. Add `GEMINI_API_KEY` in Colab Secrets, or one `API_KEY_0` through `API_KEY_19` secret per authorized Google project.
2. Run a 60-second pilot on a dense part of the episode. Start with a CPU runtime, `OCR_DETECTION_HEIGHT = 480`, `OCR_MIN_FRAMES = 2`, and `GEMINI_PER_PROJECT = 1`.
3. Compare `captions.srt` against visible overlays. Narrow `OCR_REGIONS` if logos or scene text dominate. Try `OCR_MIN_FRAMES = 1` for very brief captions or increase `OCR_DETECTION_HEIGHT` for small text. Recheck false positives after either change.
4. Check the corrected SRT and `review.csv` against the audio, then turn on `RUN_FULL_EPISODE`. Set `GEMINI_QUOTAS` to the limits for each project and model in [Google AI Studio](https://aistudio.google.com/usage).

The default `all` stage detects and recognizes captions before correcting dialogue. `render` saves the local detection and crop checkpoint, and `gemini` can resume from it. Validated OCR and STT items are cached individually. Retryable failures and review items are listed in `ocr_failed_chunks.json`, `stt_decisions.json`, and `diagnostics.json`. An interrupted detection scan restarts that range. API counts in diagnostics are scoped to the current run. The sampled media fingerprint is the default. Enable `CACHE_FULL_MEDIA_HASH` for byte-for-byte content identification.

## Offline tests

Install the notebook dependencies, plus `nbformat` and `jsonschema`, then run `python -B -m unittest -v`. FFmpeg and ffprobe enable the mocked end-to-end test and the compressed-video test.

The synthetic CFR and VFR fixtures each contain four ground-truth caption events, including simultaneous overlays, a replacement, and a repeat. Both detected 4/4 events with a maximum boundary error of 0 ms on those fixtures. The mocked end-to-end test verifies that a completed pilot reuses its results without a second model call. Real-episode detection recall, OCR character error rate, STT accuracy, and live Gemini consumption require an annotated episode and authorized Gemini access.

[Gemini structured output](https://ai.google.dev/gemini-api/docs/structured-output) · [Gemini audio input](https://ai.google.dev/gemini-api/docs/audio) · [Gemini rate limits](https://ai.google.dev/gemini-api/docs/rate-limits)
