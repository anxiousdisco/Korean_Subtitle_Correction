"""Offline tests for the actual Colab notebook cells."""
import csv
import json
import shutil
import subprocess
import tempfile
import time
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import nbformat
import srt
from jsonschema import validate as validate_json
from google import genai
from google.genai import errors, types as genai_types


NOTEBOOK = Path(__file__).with_name("Korean_Subtitle_Correction.ipynb")


def load_notebook():
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(notebook)
    module = types.ModuleType("caption_notebook")
    import sys
    sys.modules[module.__name__] = module
    for cell in notebook.cells:
        tags = cell.metadata.get("tags", [])
        if tags and tags[0] in {"config", "runtime", "prepared", "recognition", "correction", "outputs"}:
            exec(compile(cell.source, f"{NOTEBOOK.name}:{tags[0]}", "exec"), module.__dict__)
    return module, notebook


def ocr_row(first, last, text="자막", partial=False, confidence=.95):
    return {"first_seen": first, "last_seen": last, "text": text,
            "partial": partial, "confidence": confidence}


def clip_fixture(number, first, last):
    return {"id": number, "start": first, "end": last, "path": Path("clip.mp4"),
            "file": f"clip_{number}.mp4", "fingerprint": ["full", 1, str(number)]}


def correction_row(item, text, kind="number", action="replace"):
    return {"id": item, "action": action, "text": text, "correction_type": kind,
            "original_english": "", "proposed_english": "", "confidence": .95,
            "reason": "Clearly audible", "audio_support": "clear", "ocr_ids": []}


class MockScheduler:
    def __init__(self, models, responder):
        self.models = models
        self.responder = responder
        self.calls = []

    def request(self, stage, media, prompt, schema, estimate, used, deadline, avoid_model, *, work, response_timeout):
        self.calls.append((stage, prompt, media))
        return self.responder(stage, prompt, media)


class NotebookTests(unittest.TestCase):
    def setUp(self):
        self.n, self.notebook = load_notebook()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.n.GEMINI_BACKOFF_SECONDS = 0
        self.n.GEMINI_RETRIES = 2
        self.n.GEMINI_GLOBAL_WORKERS = 2
        self.n.STT_VERIFICATION_PASSES = 1
        self.stats = self.n.Diagnostics()
        self.cache = self.n.ResultCache(self.root / "cache", ["video", "subtitle"], self.stats)

    def test_clip_windows_and_observation_validation(self):
        n = self.n
        self.assertEqual(list(n.caption_windows(10, 400)), [(10, 190), (182, 362), (354, 400)])
        self.assertEqual(list(n.caption_windows(10, 125)), [(10, 125)])
        clip = clip_fixture(2, 62, 242)
        first = ocr_row("00:01:02.000", "00:01:02.250", "안녕!\n반가워요.")
        invalid = ocr_row("00:01:05.000", "00:01:05.000", "")
        partial = ocr_row("00:01:06.000", "00:01:06.000", "[?]", partial=True)
        rows, issues, quality = n.check_clip_response({"coverage": "complete", "captions": [
            first, first, invalid, partial,
        ]}, clip)
        self.assertEqual(issues, [])
        self.assertEqual(quality, {"duplicate_observations_removed": 1,
                                   "invalid_caption_text_rows_dropped": 1, "partial_observations": 1})
        self.assertEqual([row["text"] for row in rows], ["안녕!\n반가워요.", "[?]"])
        self.assertEqual(rows[1]["end"], 66.25)
        self.assertTrue(rows[1]["partial"])
        bad_timing = [ocr_row("1:02.00", "00:01:02.500"),
                      ocr_row("00:01:04.000", "00:01:03.000"),
                      ocr_row("00:01:01.000", "00:01:03.000")]
        self.assertEqual(n.check_clip_response({"coverage": "complete", "captions": [first, *bad_timing]}, clip)[1],
                         ["invalid_clip_timing", "invalid_fields_or_clock"])
        self.assertEqual(n.check_clip_response({"coverage": "complete", "captions": [invalid, partial]}, clip)[1],
                         ["invalid_caption_text"])
        self.assertEqual(n.check_clip_response({"coverage": "complete", "captions": []}, clip)[1],
                         ["inconsistent_coverage"])

    def test_overlap_merges_duplicates_and_preserves_simultaneous_and_repeated_captions(self):
        n = self.n
        first, _, _ = n.check_clip_response({"coverage": "complete", "captions": [
            ocr_row("00:00:53.000", "00:00:59.750", "안녕!"),
            ocr_row("00:00:55.000", "00:00:56.000", "수고했어."),
        ]}, clip_fixture(1, 0, 60))
        second, _, _ = n.check_clip_response({"coverage": "complete", "captions": [
            ocr_row("00:00:53.000", "00:01:01.000", "안녕!"),
            ocr_row("00:01:08.000", "00:01:09.000", "안녕!"),
        ]}, clip_fixture(2, 52, 112))
        merged = n.merge_caption_sightings(first + second)
        self.assertEqual([(row["text"], row["clips"]) for row in merged],
                         [("안녕!", [1, 2]), ("수고했어.", [1]), ("안녕!", [2])])
        self.assertEqual(merged[0]["end"], 61.25)
        self.assertEqual(len({row["id"] for row in merged}), 3)

    def test_retry_suspicious_clips_and_resume_validated_clips(self):
        n = self.n
        n.stt_cues = [srt.Subtitle(1, n.timedelta(seconds=75), n.timedelta(seconds=76), "대화")]
        good = {"coverage": "complete", "captions": [ocr_row("00:00:01.000", "00:00:02.000")]}
        blank = {"coverage": "no_captions", "captions": []}
        answers = {1: [good], 2: [blank, blank], 3: [None, None, None], 4: [blank]}
        scheduler = MockScheduler({"ocr": ["first", "second"]}, lambda *_: None)

        def respond(stage, media, prompt, schema, estimate, used, deadline, avoid_model, *, work, response_timeout):
            self.assertEqual(stage, "ocr")
            self.assertTrue(callable(media))
            number = int(work.partition(",")[0].split()[1])
            value = answers[number].pop(0)
            scheduler.calls.append((number, avoid_model))
            model = "second" if avoid_model == "first" else "first"
            return (json.dumps(value), model, None) if value else (None, model, "response_timeout")

        scheduler.request = respond
        clips = [clip_fixture(i, (i - 1) * 52, (i - 1) * 52 + 60) for i in range(1, 5)]
        rows, issues, details = n.recognize_captions(clips, scheduler, self.cache)
        self.assertEqual([row["text"] for row in rows], ["자막"])
        self.assertEqual([row["id"] for row in issues], [3])
        self.assertEqual([call for call in scheduler.calls if call[0] == 2], [(2, None), (2, "first")])
        self.assertEqual([call for call in scheduler.calls if call[0] == 4], [(4, None)])
        self.assertEqual(details[1]["attempts"][0]["issues"], ["empty_response_with_stt_overlap"])
        scheduler.calls.clear()
        answers[3] = [{"coverage": "complete", "captions": [ocr_row("00:01:46.000", "00:01:47.000")]}]
        rows, issues, _ = n.recognize_captions(clips, scheduler, self.cache)
        self.assertEqual(len(rows), 2)
        self.assertEqual(issues, [])
        self.assertEqual(scheduler.calls, [(3, None)])

    def test_validation_schema_and_invalid_ids(self):
        n = self.n
        schema = n.structured_schema("decisions", n.CorrectionRow)
        validate_json({"decisions": [correction_row(1, "세 명")]}, schema)
        n.check_rows("{", "decisions", n.CorrectionRow, {1: {}}, self.stats, "correction")
        n.check_rows('{"decisions":[]}', "decisions", n.CorrectionRow, {1: {}}, self.stats, "correction")
        rows = [correction_row(1, "세 명")] * 2 + [
            correction_row(2, "두 명") | {"confidence": "95"}, correction_row(3, "모름"),
            correction_row(4, "네 명")]
        accepted = n.check_rows(json.dumps({"decisions": rows}), "decisions", n.CorrectionRow,
                                {1: {}, 2: {}, 4: {}, 5: {}}, self.stats, "correction")
        self.assertEqual(list(accepted), [4])
        for issue in ("malformed_json", "empty_response", "missing_id", "unknown_id", "duplicate_id", "invalid_fields"):
            self.assertGreater(self.stats.counts[f"correction.{issue}"], 0)
        invalid = correction_row(1, "세 명") | {"ocr_ids": ["editorial"]}
        self.assertEqual(n.correction_validation_errors(n.CorrectionRow.model_validate(invalid), {"references": {}}),
                         [("ocr_ids", "IDs must be supplied for this cue")])
        invalid["action"] = "add"
        with self.assertRaises(n.ValidationError):
            n.CorrectionRow.model_validate(invalid)

    def test_partial_batch_interruption_and_resume(self):
        n = self.n
        n.GEMINI_RETRIES = 0
        jobs = {item: {"references": {}} for item in (1, 2, 3)}

        def run(scheduler):
            return n.run_batches(
                "correction", "decisions", n.CorrectionRow, jobs, scheduler, self.cache,
                lambda subset: ([], json.dumps(list(subset)), 10, 0, 10, 10),
                n.correction_validation_errors, lambda row, job: row.action != "review", 5,
            )

        first = MockScheduler({"correction": ["mock"]}, lambda *_: (json.dumps({"decisions": [
            correction_row(1, "세 명"), correction_row(2, "", "uncertain", action="review"),
        ]}), "mock", None))
        self.assertEqual(list(run(first)), [1, 2])
        self.assertEqual(self.stats.counts["correction.missing_id"], 1)
        after_restart = MockScheduler({"correction": ["mock"]}, lambda stage, prompt, media: (
            json.dumps({"decisions": [correction_row(item, "세 명") for item in json.loads(prompt)]}), "mock", None,
        ))
        self.cache = n.ResultCache(self.cache.directory, self.cache.context, self.stats)
        resumed = run(after_restart)
        self.assertEqual(list(resumed), [1, 2, 3])
        self.assertEqual(resumed[2][0].action, "review")
        self.assertEqual([json.loads(call[1]) for call in after_restart.calls], [[3]])
        self.assertEqual(self.stats.counts["cache.correction.hit"], 2)
        after_restart.calls.clear()
        self.assertEqual(list(run(after_restart)), [1, 2, 3])
        self.assertEqual(after_restart.calls, [])

    def test_concurrent_atomic_cache_and_integrity(self):
        key = self.cache.key("ocr", ["same"])
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda i: self.cache.write("ocr", key, "validated", {"i": i}), range(32)))
        self.assertIn(self.cache.read("ocr", key)["payload"]["i"], range(32))
        self.cache.path("ocr", key).write_text("{}", encoding="utf-8")
        self.assertIsNone(self.cache.read("ocr", key))
        self.assertEqual(self.stats.counts["cache.ocr.corrupt"], 1)

    def test_scheduler_rate_limits_failover_and_quota(self):
        n = self.n
        n.available_project_models = lambda project: {"first", "second"}
        requests = []

        def create(**kwargs):
            requests.append(kwargs["model"])
            if kwargs["model"] == "first":
                raise errors.APIError(429, {"error": {"message": "rate"}})
            return types.SimpleNamespace(status="completed", output_text="{}", usage=None)

        made = types.SimpleNamespace(interactions=types.SimpleNamespace(create=create))
        project = n.GeminiProject("test", made)
        n.GEMINI_QUOTAS = {("test", "second"): {"rpd": 1}}
        scheduler = n.GeminiScheduler(lambda: [project], {"ocr": ["first", "second"]}, self.stats)
        schema = n.structured_schema("captions", n.OCRRow)
        used = set()
        self.assertEqual(scheduler.request("ocr", [], "x", schema, 10, used,
                                           time.monotonic() + 1, None, work="clip 1")[2], "http_429")
        self.assertEqual(scheduler.request("ocr", [], "x", schema, 10, used,
                                           time.monotonic() + 1, None, work="clip 1")[:2], ("{}", "second"))
        self.assertEqual(scheduler.request("ocr", [], "x", schema, 10, set(),
                                           time.monotonic() + 1, None, work="clip 2")[2],
                         "no_available_project_or_model")
        self.assertEqual(requests, ["first", "second"])
        self.assertEqual(self.stats.calls["test"]["first"]["http_429"], 1)

    def test_installed_sdk_serializes_clocked_video_and_cleans_up(self):
        n = self.n
        n.stt_cues = []
        file_uri = "https://generativelanguage.googleapis.com/v1beta/files/mock"
        payload = json.dumps({"coverage": "complete", "captions": [
            ocr_row("00:00:00.000", "00:00:00.250")]})
        events = []

        def handle(request):
            self.assertEqual(request.url.path, "/v1/interactions")
            body = json.loads(request.content)
            self.assertFalse(body["store"])
            self.assertEqual(body["response_format"]["mime_type"], "application/json")
            parts = body["input"][0]["content"]
            self.assertEqual([part["type"] for part in parts], ["video", "text"])
            self.assertEqual(parts[0]["uri"], file_uri)
            self.assertEqual(parts[0]["processing"], {"type": "static", "fps": 4})
            return httpx.Response(200, json={"id": "mock", "status": "completed", "model": "mock",
                                            "steps": [{"type": "model_output", "content": [
                                                {"type": "text", "text": payload}]}]})

        def upload(*, file, config):
            self.assertEqual(config.mime_type, "video/mp4")
            events.append("upload")
            return types.SimpleNamespace(state=genai_types.FileState.ACTIVE, uri=file_uri, name="files/mock")

        def delete(*, name, config):
            self.assertEqual(name, "files/mock")
            events.append("delete")

        with httpx.Client(transport=httpx.MockTransport(handle)) as http:
            client = genai.Client(api_key="test-only", http_options=genai_types.HttpOptions(httpx_client=http))
            api = types.SimpleNamespace(interactions=client.interactions,
                                        files=types.SimpleNamespace(upload=upload, delete=delete))
            n.available_project_models = lambda project: {"mock"}
            scheduler = n.GeminiScheduler(lambda: [n.GeminiProject("test", api)], {"ocr": ["mock"]}, self.stats)
            rows, issues, _ = n.recognize_captions([clip_fixture(1, 0, 1)], scheduler, self.cache)
        self.assertEqual(issues, [])
        self.assertEqual([row["text"] for row in rows], ["자막"])
        self.assertEqual(events, ["upload", "delete"])
        self.assertEqual(self.stats.calls["test"]["mock"]["requests"], 1)


    def test_stt_independent_verification_and_timestamp_preservation(self):
        n = self.n
        n.media_duration = 8
        n.STT_VERIFICATION_RETRIES = 0
        n.stt_path = self.root / "source.srt"
        n.stt_cues = list(srt.parse("11\n00:00:00,121 --> 00:00:01,555\n두 명 왔어요\n\n"
                                   "4\n00:00:02,145 --> 00:00:03,742\n안 가요\n\n"
                                   "12\n00:00:04,100 --> 00:00:05,100\n두 개예요\n"))
        path = self.root / "test.flac"
        n.sf.write(path, [0.0] * (16_000 * 6), 16_000)
        audio = {0: {"path": path, "start": 0, "end": 6, "fingerprint": n.asset_fingerprint(path)}}
        transcripts = {
            1: {"id": 1, "transcript": "세 명 왔어요", "confidence": .94, "audible": True, "reason": "Clear"},
            2: {"id": 2, "transcript": "안 가요", "confidence": .95, "audible": True, "reason": "Clear"},
        }

        def respond(stage, prompt, media):
            self.assertEqual(media[0]["mime_type"], "audio/flac")
            if stage == "correction":
                return json.dumps({"decisions": [correction_row(1, "세 명 왔어요"),
                                                 correction_row(2, "가요", "negation"),
                                                 correction_row(3, "세 개예요")]}), "mock", None
            payload = json.loads(prompt.rsplit("\n", 1)[1])
            self.assertEqual(set(payload), {"cues"})
            for cue in payload["cues"]:
                self.assertEqual(set(cue), {"id", "audio_start", "audio_end"})
            rows = [transcripts[cue["id"]] for cue in payload["cues"] if cue["id"] in transcripts]
            return json.dumps({"transcripts": rows}), "mock2", None

        scheduler = MockScheduler({"correction": ["mock"], "verification": ["mock2"]}, respond)
        decisions = n.correct_cues(0, 8, [], scheduler, self.cache, audio)
        self.assertEqual([row["action"] for row in decisions.values()], ["replace", "review", "review"])
        self.assertEqual([row["verification"] for row in decisions.values()],
                         ["confirmed", "inconclusive", "unresponded"])
        path = n.export_srt_and_review(self.root, decisions)
        output = list(srt.parse(path.read_text(encoding="utf-8")))
        self.assertEqual([(cue.index, cue.start, cue.end) for cue in output],
                         [(cue.index, cue.start, cue.end) for cue in n.stt_cues])
        self.assertEqual([cue.content for cue in output], ["세 명 왔어요", "안 가요", "두 개예요"])
        with (self.root / "review.csv").open(encoding="utf-8-sig", newline="") as report:
            self.assertEqual({row["cue"]: row["status"] for row in csv.DictReader(report)},
                             {"11": "validated", "4": "review_required", "12": "unresponded"})

        transcripts[3] = transcripts[1] | {"id": 3, "transcript": "세 개예요"}
        scheduler.calls.clear()
        decisions = n.correct_cues(0, 8, [], scheduler, self.cache, audio)
        self.assertEqual([row["verification"] for row in decisions.values()],
                         ["confirmed", "inconclusive", "confirmed"])
        self.assertEqual([(stage, [cue["id"] for cue in json.loads(prompt.rsplit("\n", 1)[1])["cues"]])
                          for stage, prompt, _ in scheduler.calls], [("verification", [3])])
        self.assertEqual(n.assess_risk("안녕하세요", "안녕 하세요!", "formatting")[0], "low")

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "Requires FFmpeg and ffprobe")
    def test_full_episode_uses_prepared_video_audio_and_cache(self):
        n = self.n
        output = self.root / "episode.mkv"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=navy:s=320x180:r=12",
                        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000", "-t", "12",
                        "-c:v", "libx264", "-threads", "2", "-c:a", "flac", str(output)], check=True)
        n.PROJECT_DIR = self.root
        n.VIDEO_FILE = output.name
        n.STT_FILE = "episode.srt"
        (self.root / n.STT_FILE).write_text("7\n00:00:02,010 --> 00:00:03,700\n안녕하세요\n\n", encoding="utf-8")
        n.USE_GPU_FOR_VIDEO = False
        cells = {cell.id: cell.source for cell in self.notebook.cells}

        def unexpected(*args, **kwargs):
            self.fail("Unexpected API or preprocessing during this stage")

        n.GeminiScheduler = unexpected
        n.load_gemini_projects = unexpected
        n.discover_free_models = unexpected
        n.PROCESSING_STAGE = "render"
        exec(cells["setup"], n.__dict__)
        exec(cells["cell-17"], n.__dict__)
        out = n.episode_dir / "full_episode"
        manifest = n.read_checked(out / "prepared_assets.json")
        self.assertEqual(len(manifest["files"]), 2)
        self.assertFalse(list(n.episode_dir.rglob("*.jpg")))
        clip = next(n.cache_dir.rglob("*.mp4"))
        probe = json.loads(n.run_command(["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(clip)]))
        self.assertEqual(len(probe["streams"]), 1)
        self.assertEqual(probe["streams"][0]["avg_frame_rate"], "4/1")
        self.assertEqual(probe["streams"][0]["nb_frames"], "48")
        render_report = json.loads((out / "diagnostics.json").read_text(encoding="utf-8"))
        self.assertEqual(render_report["api"], {})
        self.assertEqual(render_report["counts"]["assets.video.bytes"], clip.stat().st_size)
        self.assertEqual(render_report["counts"]["assets.audio.bytes"], next(n.cache_dir.rglob("*.flac")).stat().st_size)

        output.rename(self.root / "offline.mkv")
        n.run_command = n.render_video = n.render_audio = unexpected
        n.PROCESSING_STAGE = "gemini"
        exec(cells["setup"], n.__dict__)

        def respond(stage, prompt, media):
            if stage == "ocr":
                self.assertIn("00:00:00.000 to 00:00:12.000", prompt)
                self.assertTrue(callable(media))
                return json.dumps({"coverage": "complete", "captions": [
                    ocr_row("00:00:02.000", "00:00:03.750", "안녕하세요!")]}), "mock", None
            self.assertEqual(media[0]["mime_type"], "audio/flac")
            return json.dumps({"decisions": [correction_row(1, "", "none", action="keep")]}), "mock", None

        scheduler = MockScheduler({"ocr": ["mock"], "correction": ["mock"], "verification": ["mock"]}, respond)
        n.GeminiScheduler = lambda *_: scheduler
        n.discover_free_models = lambda: ["mock"]
        exec(cells["cell-17"], n.__dict__)
        self.assertEqual([call[0] for call in scheduler.calls], ["ocr", "correction"])
        corrected = list(srt.parse((out / "episode.corrected.srt").read_text(encoding="utf-8")))
        self.assertEqual([(cue.index, cue.start.total_seconds(), cue.end.total_seconds()) for cue in corrected],
                         [(7, 2.01, 3.7)])
        cues = list(srt.parse((out / "captions.srt").read_text(encoding="utf-8")))
        self.assertEqual((cues[0].start.total_seconds(), cues[0].end.total_seconds()), (2, 4))
        exec(cells["cell-17"], n.__dict__)
        self.assertEqual(len(scheduler.calls), 2)
        report = json.loads((out / "diagnostics.json").read_text(encoding="utf-8"))
        self.assertEqual(report["cache_hit_rate"], 1.0)
        self.assertEqual(report["unresolved_ocr"], [])
        self.assertEqual(report["unresponded_stt"], {"correction": [], "verification": []})

        n.CACHE_BYPASS = ("ocr",)
        scheduler.calls.clear()
        scheduler.responder = lambda *_: ("{}", "mock", None)
        with self.assertRaisesRegex(RuntimeError, "OCR coverage"):
            exec(cells["cell-17"], n.__dict__)
        self.assertEqual([call[0] for call in scheduler.calls], ["ocr"] * (n.GEMINI_RETRIES + 1))
        report = json.loads((out / "diagnostics.json").read_text(encoding="utf-8"))
        self.assertEqual(report["stt_status"], "blocked_pending_ocr")

        clip.write_bytes(b"corrupt")
        n.GeminiScheduler = unexpected
        with self.assertRaisesRegex(RuntimeError, "missing or corrupt"):
            exec(cells["cell-17"], n.__dict__)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "Requires FFmpeg and ffprobe")
    def test_audio_only_correction_verification_and_export(self):
        n = self.n
        n.PROJECT_DIR = self.root
        n.AUDIO_FILE = "episode.flac"
        n.VIDEO_FILE = "unused.mkv"
        n.STT_FILE = "episode.srt"
        n.OCR_CHUNK_SECONDS = 0
        media = self.root / n.AUDIO_FILE
        n.sf.write(media, [0.0] * (16_000 * 8), 16_000)
        (self.root / n.STT_FILE).write_text(
            "7\n00:00:01,000 --> 00:00:02,000\n두 명 왔어요\n\n"
            "12\n00:00:03,000 --> 00:00:04,000\n안 가요\n", encoding="utf-8",
        )
        cells = {cell.id: cell.source for cell in self.notebook.cells}

        def unexpected(*args, **kwargs):
            self.fail("Unexpected OCR, video render, or live API call in the audio-only workflow")

        n.render_video = n.recognize_captions = n.load_gemini_projects = unexpected
        n.discover_free_models = unexpected
        n.PROCESSING_STAGE = "render"
        exec(cells["setup"], n.__dict__)
        video_results = n.episode_dir / "full_episode"
        video_results.mkdir()
        prior_caption = video_results / "captions.srt"
        prior_caption.write_text("prior video caption", encoding="utf-8")
        (video_results / "caption_reference.json").write_text("prior OCR reference", encoding="utf-8")
        exec(cells["cell-17"], n.__dict__)
        results = n.episode_dir / "audio_only"
        manifest = n.read_checked(results / "prepared_assets.json")
        self.assertEqual([spec["kind"] for spec in manifest["context"]["specs"]], ["audio"])
        self.assertEqual(len(manifest["files"]), 1)
        self.assertFalse(list(n.cache_dir.rglob("*.mp4")))

        original_render_audio, original_run_command = n.render_audio, n.run_command
        offline_source = media.with_name("offline.flac")
        media.rename(offline_source)
        n.render_audio = n.run_command = unexpected
        n.PROCESSING_STAGE = "gemini"
        exec(cells["setup"], n.__dict__)

        def respond(stage, prompt, media):
            self.assertEqual(media[0]["mime_type"], "audio/flac")
            payload = json.loads(prompt.rsplit("\n", 1)[1])
            if stage == "correction":
                self.assertEqual(payload["caption_references"], {})
                self.assertTrue(all(cue["ocr_ids"] == [] for cue in payload["cues"]))
                return json.dumps({"decisions": [correction_row(1, "세 명 왔어요"),
                                                 correction_row(2, "가요", "negation")]}), "mock", None
            self.assertEqual(stage, "verification")
            self.assertEqual(set(payload), {"cues"})
            self.assertEqual([cue["id"] for cue in payload["cues"]], [1, 2])
            return json.dumps({"transcripts": [
                {"id": 1, "transcript": "세 명 왔어요", "confidence": .95, "audible": True, "reason": "Clear"},
                {"id": 2, "transcript": "안 가요", "confidence": .95, "audible": True, "reason": "Clear"},
            ]}), "mock", None

        def scheduler_for_run(load_projects, models, diagnostics):
            self.assertEqual(models, {"ocr": (), "correction": ["mock"], "verification": ["mock"]})
            return scheduler

        scheduler = MockScheduler({"ocr": (), "correction": ["mock"], "verification": ["mock"]}, respond)
        n.discover_free_models = lambda: ["mock"]
        n.GeminiScheduler = scheduler_for_run
        exec(cells["cell-17"], n.__dict__)
        self.assertEqual([stage for stage, _, _ in scheduler.calls], ["correction", "verification"])
        corrected_path = results / "episode.corrected.srt"
        corrected = list(srt.parse(corrected_path.read_text(encoding="utf-8")))
        self.assertEqual([(cue.index, cue.start, cue.end) for cue in corrected],
                         [(cue.index, cue.start, cue.end) for cue in n.stt_cues])
        self.assertEqual([cue.content for cue in corrected], ["세 명 왔어요", "안 가요"])
        with (results / "review.csv").open(encoding="utf-8-sig", newline="") as report:
            self.assertEqual({row["cue"]: row["verification"] for row in csv.DictReader(report)},
                             {"7": "confirmed", "12": "inconclusive"})
        self.assertFalse((results / "captions.srt").exists())
        self.assertFalse((results / "caption_reference.json").exists())
        self.assertFalse((results / "ocr_failed_chunks.json").exists())
        self.assertEqual(prior_caption.read_text(encoding="utf-8"), "prior video caption")

        offline_source.rename(media)
        n.run_command, n.render_audio = original_run_command, original_render_audio
        n.PROCESSING_STAGE = "all"
        exec(cells["setup"], n.__dict__)
        exec(cells["cell-17"], n.__dict__)
        self.assertEqual(len(scheduler.calls), 2)
        diagnostics = json.loads((results / "diagnostics.json").read_text(encoding="utf-8"))
        self.assertEqual(diagnostics["counts"]["assets.audio.hit"], 1)
        self.assertEqual(diagnostics["counts"]["assets.video.count"], 0)
        self.assertEqual(diagnostics["counts"]["ocr.skipped"], 1)

        n.PROCESSING_STAGE, n.TRANSLATE_SRT = "translate", "both"
        exec(cells["setup"], n.__dict__)
        exec(cells["translation"], n.__dict__)
        self.assertEqual(n.existing_srt_outputs(), {"corrected": corrected_path})


if __name__ == "__main__":
    unittest.main()
