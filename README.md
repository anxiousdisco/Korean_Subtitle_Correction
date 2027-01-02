# Korean Subtitle Correction

[Open the Gemini OCR notebook in Colab](https://colab.research.google.com/github/anxiousdisco/Korean_Subtitle_Correction/blob/gemini-ocr/Korean_Subtitle_Correction.ipynb)

Gemini reads Korean captions and their timestamps from overlapping muted videos with a burned-in playback clock. It uses prepared audio to correct dialogue, with validated captions as optional context. High-risk dialogue changes require independent audio verification. The corrected SRT preserves the source cue order, indices, and timestamps.

## Run the full episode

1. Put the matching video and SRT in **My Drive/SubProject**. If the folder holds several episodes, set `VIDEO_FILE` and `STT_FILE`.
2. To prepare media separately, select a GPU runtime and run `PROCESSING_STAGE = "render"`. The defaults are 180-second clips, 8-second overlap, 4 FPS, and a maximum height of 1080p. Move `CLOCK_CORNER` if the overlay covers captions. FFmpeg tries NVIDIA decoding and encoding first and falls back automatically.
3. In Colab Secrets, enable `GEMINI_API_KEY` or one of `API_KEY_0` through `API_KEY_19` per authorized Google project. Set `PROCESSING_STAGE = "gemini"` and run with the same inputs and preparation settings. You can use a CPU runtime for this stage. To run both stages sequentially, use `"all"`.
4. Compare `captions.srt` and `caption_reference.json` against the visible overlays, and check the corrected SRT and `review.csv` against the audio. Set `GEMINI_QUOTAS` to the RPM, TPM, and RPD limits shown for your projects and models in [Google AI Studio](https://aistudio.google.com/usage).

At 4 FPS, clock samples are nominally 250 ms apart. Brief overlays can fall between samples, and Gemini can misread clocks or miss text. The caption reference preserves simultaneous captions separately. `captions.srt` combines them when their intervals overlap. The estimated exclusive end is up to one sample after the last visible timestamp.

## Correct STT from audio only

Put the audio file and its matching SRT in **My Drive/SubProject**, then set `AUDIO_FILE` and `STT_FILE` to their filenames. Common formats include MP3, M4A, WAV, and FLAC. The audio and SRT should use the same playback timeline.

Run `PROCESSING_STAGE = "all"` to prepare the audio and correct the SRT, or run `"render"` followed by `"gemini"` with the same settings. Audio-only runs skip video OCR and still independently verify risky edits. The corrected Korean SRT, `review.csv`, and diagnostics are saved under `subtitle_outputs/<SRT name>/audio_only`. Keep `AUDIO_FILE` set if you later run `PROCESSING_STAGE = "translate"` with `TRANSLATE_SRT = "corrected"` to translate that result.

## Resume and review

`prepared_assets.json` records the render settings and checksums for the muted MP4 clips and FLAC audio windows. The Gemini stage verifies those assets before API work and can run while the original video is offline. If a checksum fails or render inputs change, run `"render"` again. The source uses a sampled fingerprint by default. Set `CACHE_FULL_MEDIA_HASH = True` for byte-for-byte source identification.

Validated OCR clips and usable correction and verification responses are cached. `ocr_failed_chunks.json` lists clips that require a retry. STT requests begin once OCR has complete clip coverage. Readable fragments from partial captions can help when the audio supports them. To retry Unresponded cues, rerun with the same settings and `CACHE_BYPASS = ()`. The final log breaks down Unresponded cues by stage. `diagnostics.json` reports processing time, prepared asset sizes, cache hits, validation issues, generation and file calls, and token usage when Gemini reports it. These counters are scoped to the current run.

To reclaim space after switching branches, use Drive to move the legacy episode's `_cache/crops/` directory and matching `_cache/detection_*.json` files to an archive folder. Keep the archive if you plan to rerun the old OpenCV notebook. The new notebook leaves existing files in place.

## Offline tests

Install the notebook dependencies plus `nbformat` and `jsonschema`, then run `python -B -m unittest -v`. With FFmpeg and ffprobe available, the full-episode test renders a short synthetic video at 4 FPS and checks cache reuse, staged execution, and export with mocked Gemini responses. Caption recall, character error rate, live timing error, and Gemini token consumption require an annotated episode and authorized Gemini access.

[Gemini video input and sampling](https://ai.google.dev/gemini-api/docs/video-understanding) · [Gemini structured output](https://ai.google.dev/gemini-api/docs/structured-output) · [Gemini rate limits](https://ai.google.dev/gemini-api/docs/rate-limits)
