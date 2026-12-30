
"""Offline tests for the actual Colab notebook cells."""
import json
import shutil
import subprocess
import tempfile
import time
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

import av
import cv2
import httpx
import nbformat
import numpy as np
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
        if tags and tags[0] in {"config", "runtime", "detector", "recognition", "correction", "outputs"}:
            exec(compile(cell.source, f"{NOTEBOOK.name}:{tags[0]}", "exec"), module.__dict__)
    return module, notebook


def make_video(path, vfr=False):
    milliseconds = [40 * i for i in range(24)]
    if vfr:
        milliseconds = [0]
        for i in range(1, 24):
            milliseconds.append(milliseconds[-1] + (20, 50, 80)[i % 3])
    with av.open(str(path), "w") as file:
        stream = file.add_stream("ffv1", rate=25)
        codec = stream.codec_context
        codec.width, codec.height, codec.pix_fmt = 640, 360, "yuv420p"
        stream.codec_context.time_base = Fraction(1, 1000)
        for i, pts in enumerate(milliseconds):
            pixels = np.empty((360, 640, 3), dtype=np.uint8)
            pixels[:] = (32 + i % 8 * 7, 55, 63)
            cv2.circle(pixels, (65 + i*19, 178), 42, (111, 130, 105), -1)
            labels = []
            if 3 <= i < 8 or 13 <= i < 18:
                labels.append(("FIRST SHOW", (153, 304)))
            if 8 <= i < 11:
                labels.append(("NEW WORDS", (153, 304)))
            if 5 <= i < 16:
                labels.append(("SIDE NOTE", (343, 102)))
            for label, point in labels:
                cv2.putText(pixels, label, point, cv2.FONT_HERSHEY_SIMPLEX, .93, (5, 5, 5), 6, cv2.LINE_AA)
                cv2.putText(pixels, label, point, cv2.FONT_HERSHEY_SIMPLEX, .93, (235, 235, 235), 2, cv2.LINE_AA)
            frame = av.VideoFrame.from_ndarray(pixels, format="bgr24")
            frame.pts, frame.time_base = pts, Fraction(1, 1000)
            file.mux(stream.encode(frame))
        file.mux(stream.encode())
    return [value/1000 for value in milliseconds]


def ocr_row(item, text="자막", confidence=.95):
    return {"id": item, "text": text, "classification": "caption",
            "confidence": confidence, "reason": "Readable caption"}


def correction_row(item, text, kind="number", action="replace"):
    return {"id": item, "action": action, "text": text, "correction_type": kind,
            "confidence": .95, "reason": "Clearly audible", "audio_support": "clear", "ocr_ids": []}


class MockScheduler:
    def __init__(self, models, responder):
        self.models = models
        self.responder = responder
        self.calls = []

    def request(self, stage, number, media, prompt, schema, estimate, used, deadline, avoid_model):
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
        self.n.GEMINI_BATCH_TIMEOUT_SECONDS = 3
        self.n.GEMINI_GLOBAL_WORKERS = 2
        self.n.STT_VERIFICATION_PASSES = 1
        self.stats = self.n.Diagnostics()
        self.cache = self.n.ResultCache(self.root / "cache", ["video", "subtitle"], self.stats)
        cv2.setNumThreads(1)

    def test_cfr_and_vfr_appearance_disappearance_replacement_and_repeat(self):
        settings = self.n.CaptionDetection({"screen": (.01, .02, .99, .98)}, max_height=360)
        for vfr in (False, True):
            with self.subTest(vfr=vfr):
                path = self.root / f"{vfr}.mkv"
                pts = make_video(path, vfr)
                started = time.perf_counter()
                found = self.n.scan_caption_events(path, 0, pts[-1]+.04, self.root / "crop", settings)
                elapsed = time.perf_counter() - started
                expected = {(3, 7), (8, 10), (5, 15), (13, 17)}
                events = {(row["start_frame"], row["end_frame"]): row for row in found["events"]}
                self.assertEqual(set(events), expected, list(events))
                self.assertEqual(len({row["id"] for row in events.values()}), 4)
                error = []
                for first, last in expected:
                    event = events[first, last]
                    error += [abs(event["start"] - pts[first]), abs(event["end"] - pts[last+1])]
                    self.assertTrue(event["samples"])
                self.assertLess(max(error), .000001)
                rate = "VFR" if vfr else "CFR"
                print(f"{rate}: 4/4 caption events, {max(error)*1000:.3f} ms max boundary error, {elapsed:.3f}s")
                pilot = self.n.scan_caption_events(path, pts[6]+.001, pts[9]+.001, self.root / "crop", settings)
                self.assertTrue(any(abs(row["start"] - (pts[6]+.001)) < 1e-6 for row in pilot["events"]))
                self.assertTrue(any(abs(row["end"] - (pts[9]+.001)) < 1e-6 for row in pilot["events"]))

    @unittest.skipUnless(shutil.which("ffmpeg"), "Requires FFmpeg")
    def test_lossy_video_with_moving_background(self):
        source, lossy = self.root / "source.mkv", self.root / "lossy.mp4"
        pts = make_video(source, vfr=True)
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(source), "-fps_mode", "vfr",
                        "-c:v", "libx264", "-crf", "31", str(lossy)], check=True)
        n = self.n
        settings = n.CaptionDetection(n.OCR_REGIONS)
        results = n.scan_caption_events(lossy, 0, pts[-1]+.04, self.root / "lossy", settings)
        boundaries = [(row["start_frame"], row["end_frame"]) for row in results["events"]]
        self.assertCountEqual(boundaries, [(3, 7), (8, 10), (5, 15), (13, 17)])

    def test_uncertain_ocr_uses_another_crop_and_model(self):
        n = self.n
        source = self.root / "source.mkv"
        make_video(source)
        settings = n.CaptionDetection(n.OCR_REGIONS)
        detected = n.scan_caption_events(source, 0, .96, self.root / "crop", settings)
        event = next(row for row in detected["events"] if row["start_frame"] == 5)
        self.assertGreaterEqual(len(event["samples"]), 2)

        def respond(stage, prompt, media):
            if len(scheduler.calls) == 1:
                rows = [ocr_row(event["id"], "편집", confidence=.55)]
                return json.dumps({"captions": rows}), "first", None
            rows = [ocr_row(event["id"], "편집")]
            return json.dumps({"captions": rows}), "second", None

        scheduler = MockScheduler({"ocr": ["first", "second"]}, respond)
        captions, issues, _ = n.recognize_captions([event], self.root / "crop", scheduler, self.cache)
        self.assertEqual([row["text"] for row in captions], ["편집"])
        self.assertFalse(issues)
        self.assertNotEqual(scheduler.calls[0][2][1]["data"], scheduler.calls[1][2][1]["data"])

    def test_ocr_merging_keeps_simultaneous_and_repeated_text(self):
        def caption(item, start, end, box):
            return {"id": item, "event_ids": [item], "start": start, "end": end, "last": end-.04,
                    "start_frame": round(start*25), "end_frame": round(end*25)-1, "box": box,
                    "text": "같은 자막", "confidence": .9}
        lower, upper = [0, .7, .5, .9], [.5, .1, .9, .3]
        rows = [caption("a", 0, 1, lower), caption("b", .04, 1, lower),
                caption("c", 0, 1, upper), caption("d", 1.04, 2, lower)]
        merged = self.n.merge_caption_events(rows)
        self.assertEqual(len(merged), 3)
        self.assertIn(["a", "b"], [row["event_ids"] for row in merged])

    def test_detection_checkpoints_and_crop_corruption(self):
        self.n.video_path = self.root / "test.mkv"
        make_video(self.n.video_path)
        settings = self.n.CaptionDetection({"all": (.01, .02, .99, .98)}, max_height=360)
        first, crop_dir = self.n.detect_captions(0, .96, self.cache, settings)
        again, _ = self.n.detect_captions(0, .96, self.cache, settings)
        self.assertEqual(first, again)
        self.assertEqual(self.stats.counts["cache.detection.hit"], 1)
        (crop_dir / first["events"][0]["samples"][0]["file"]).write_bytes(b"incomplete")
        recovered, _ = self.n.detect_captions(0, .96, self.cache, settings)
        self.assertEqual(first, recovered)
        self.assertEqual(self.stats.counts["cache.detection.corrupt"], 1)
        self.n.detect_captions(0, .96, self.cache, settings)
        self.assertEqual(self.stats.counts["cache.detection.hit"], 2)

    def test_validation_schema_and_invalid_ids(self):
        n = self.n
        schema = n.structured_schema("captions", n.OCRRow)
        validate_json({"captions": [ocr_row("x")]}, schema)
        n.check_rows("{", "captions", n.OCRRow, {"a": {}}, self.stats, "ocr")
        n.check_rows('{"captions":[]}', "captions", n.OCRRow, {"a": {}}, self.stats, "ocr")
        rows = [ocr_row("a"), ocr_row("a"), ocr_row("b") | {"confidence": "95"}, ocr_row("unknown"), ocr_row("ok")]
        accepted = n.check_rows(json.dumps({"captions": rows}), "captions", n.OCRRow,
                                {"a": {}, "b": {}, "missing": {}, "ok": {}}, self.stats, "ocr")
        self.assertEqual(list(accepted), ["ok"])
        for issue in ("malformed_json", "empty_response", "missing_id", "unknown_id", "duplicate_id", "invalid_fields"):
            self.assertGreater(self.stats.counts[f"ocr.{issue}"], 0)
        self.assertFalse(n.valid_ocr(n.OCRRow.model_validate(ocr_row("x", "")), {}))
        invalid = correction_row(1, "세 명") | {"ocr_ids": ["editorial"]}
        self.assertFalse(n.valid_correction(n.CorrectionRow.model_validate(invalid), {"references": {}}))
        invalid["action"] = "add"
        with self.assertRaises(n.ValidationError):
            n.CorrectionRow.model_validate(invalid)

    def test_partial_batch_interruption_and_resume(self):
        n = self.n
        n.GEMINI_RETRIES = 0

        def run(scheduler):
            return n.run_batches("ocr", "captions", n.OCRRow, {"A": {}, "B": {}}, scheduler, self.cache,
                                 lambda subset: ([], ",".join(subset), 10), n.valid_ocr,
                                 lambda row, job: True, 5)

        first = MockScheduler({"ocr": ["mock"]}, lambda *_:
                              (json.dumps({"captions": [ocr_row("A")]}), "mock", None))
        self.assertEqual(list(run(first)), ["A"])
        self.assertEqual(self.stats.counts["ocr.missing_id"], 1)
        after_restart = MockScheduler({"ocr": ["mock"]}, lambda stage, prompt, media:
                                      (json.dumps({"captions": [ocr_row(prompt)]}), "mock", None))
        self.cache = n.ResultCache(self.cache.directory, self.cache.context, self.stats)
        self.assertEqual(list(run(after_restart)), ["A", "B"])
        self.assertEqual([call[1] for call in after_restart.calls], ["B"])
        self.assertEqual(self.stats.counts["cache.ocr.hit"], 1)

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
        self.assertEqual(scheduler.request("ocr", 1, [], "x", schema, 10, used,
                                           time.monotonic()+1, None)[2], "http_429")
        self.assertEqual(scheduler.request("ocr", 1, [], "x", schema, 10, used,
                                           time.monotonic()+1, None)[:2], ("{}", "second"))
        self.assertEqual(scheduler.request("ocr", 2, [], "x", schema, 10, set(),
                                           time.monotonic()+1, None)[2], "no_available_project_or_model")
        self.assertEqual(requests, ["first", "second"])
        self.assertEqual(self.stats.calls["test"]["first"]["http_429"], 1)

    def test_installed_sdk_serializes_structured_inline_media(self):
        n = self.n

        def handle(request):
            self.assertEqual(request.url.path, "/v1/interactions")
            body = json.loads(request.content)
            self.assertFalse(body["store"])
            self.assertEqual(body["response_format"]["mime_type"], "application/json")
            self.assertEqual(body["input"][0]["type"], "user_input")
            parts = body["input"][0]["content"]
            self.assertEqual([part["type"] for part in parts], ["image", "audio", "text"])
            self.assertEqual([part["data"] for part in parts[:2]], ["YQ==", "YQ=="])
            payload = json.dumps({"captions": [ocr_row("a")]})
            return httpx.Response(200, json={"id": "mock", "status": "completed", "model": "mock",
                                            "steps": [{"type": "model_output", "content": [
                                                {"type": "text", "text": payload}]}]})

        with httpx.Client(transport=httpx.MockTransport(handle)) as http:
            client = genai.Client(api_key="test-only", http_options=genai_types.HttpOptions(httpx_client=http))
            n.available_project_models = lambda project: {"mock"}
            scheduler = n.GeminiScheduler(lambda: [n.GeminiProject("test", client)], {"ocr": ["mock"]}, self.stats)
            media = [{"type": "image", "mime_type": "image/jpeg", "data": "YQ=="},
                     {"type": "audio", "mime_type": "audio/flac", "data": "YQ=="}]
            schema = n.structured_schema("captions", n.OCRRow)
            raw, model, error = scheduler.request("ocr", 1, media, "test", schema, 10, set(),
                                                  time.monotonic()+2, None)
        self.assertIsNone(error)
        self.assertEqual(model, "mock")
        self.assertEqual(set(n.check_rows(raw, "captions", n.OCRRow, {"a": {}}, self.stats, "ocr")), {"a"})

    def test_stt_independent_verification_and_timestamp_preservation(self):
        n = self.n
        n.media_duration = 8
        n.stt_path = self.root / "source.srt"
        n.stt_cues = list(srt.parse("11\n00:00:00,121 --> 00:00:01,555\n두 명 왔어요\n\n"
                                   "4\n00:00:02,145 --> 00:00:03,742\n안 가요\n\n"))
        n.render_audio = lambda start, end, path: path.write_bytes(b"mock audio")

        def respond(stage, prompt, media):
            if stage == "correction":
                return json.dumps({"decisions": [correction_row(1, "세 명 왔어요"),
                                                 correction_row(2, "가요", "negation")]}), "mock", None
            self.assertNotIn("세 명 왔어요", prompt)
            self.assertNotIn("안 가요", prompt)
            rows = [{"id": 1, "transcript": "세 명 왔어요", "confidence": .94, "audible": True, "reason": "Clear"},
                    {"id": 2, "transcript": "안 가요", "confidence": .95, "audible": True, "reason": "Clear"}]
            return json.dumps({"transcripts": rows}), "mock2", None

        scheduler = MockScheduler({"correction": ["mock"], "verification": ["mock2"]}, respond)
        decisions = n.correct_cues(0, 8, [], scheduler, self.cache)
        self.assertEqual([row["action"] for row in decisions.values()], ["replace", "review"])
        self.assertEqual(decisions[0]["verification"], "confirmed")
        self.assertEqual(decisions[1]["verification"], "inconclusive")
        path = n.export_srt_and_review(self.root, decisions, True)
        output = list(srt.parse(path.read_text(encoding="utf-8")))
        self.assertEqual([(cue.index, cue.start, cue.end) for cue in output],
                         [(cue.index, cue.start, cue.end) for cue in n.stt_cues])
        self.assertEqual([cue.content for cue in output], ["세 명 왔어요", "안 가요"])
        self.assertEqual(n.assess_risk("안녕하세요", "안녕 하세요!", "formatting")[0], "low")

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "Requires FFmpeg and ffprobe")
    def test_mocked_end_to_end_from_notebook_setup(self):
        n = self.n
        source = self.root / "video.mkv"
        make_video(source)
        output = self.root / "episode.mkv"
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(source), "-f", "lavfi",
                        "-i", "sine=frequency=440:sample_rate=16000", "-shortest", "-map", "0:v:0",
                        "-map", "1:a:0", "-c:v", "copy", "-c:a", "flac", str(output)], check=True)
        n.PROJECT_DIR = self.root
        n.VIDEO_FILE = output.name
        n.STT_FILE = "episode.srt"
        (self.root / n.STT_FILE).write_text("7\n00:00:00,010 --> 00:00:00,700\n안녕하세요\n\n", encoding="utf-8")
        n.KEEP_PILOT_CLOCKED_CLIPS = False
        n.GEMINI_FREE_TIER_ONLY = False
        cell = next(cell for cell in self.notebook.cells if "setup" in cell.metadata.get("tags", []))
        exec(cell.source, n.__dict__)
        n.PROCESSING_STAGE = "render"
        out = self.root / "pilot"
        n.process_range(0, n.video_duration, out)
        event_ids = [row["id"] for row in json.loads((out / "caption_events.json").read_text())["events"]]
        self.assertEqual(len(event_ids), 4)

        def respond(stage, prompt, media):
            if stage == "ocr":
                ids = [part["text"].split(": ", 1)[1] for part in media if part["type"] == "text"]
                self.assertTrue(all(part["data"] for part in media if part["type"] == "image"))
                return json.dumps({"captions": [ocr_row(item) for item in ids]}), n.OCR_MODEL, None
            self.assertEqual(media[0]["mime_type"], "audio/flac")
            return json.dumps({"decisions": [correction_row(1, "", "none", action="keep")]}), n.CORRECTION_MODEL, None

        scheduler = MockScheduler(
            {"ocr": [n.OCR_MODEL], "correction": [n.CORRECTION_MODEL], "verification": [n.CORRECTION_MODEL]}, respond)
        n.GeminiScheduler = lambda *_: scheduler
        n.PROCESSING_STAGE = "gemini"
        n.process_range(0, n.video_duration, out)
        self.assertEqual(len(scheduler.calls), 2)
        self.assertEqual((out / "episode.pilot.srt").read_text(encoding="utf-8").splitlines()[0], "7")
        self.assertTrue((out / "captions.srt").stat().st_size)
        n.process_range(0, n.video_duration, out)
        self.assertEqual(len(scheduler.calls), 2)
        report = json.loads((out / "diagnostics.json").read_text())
        self.assertEqual(report["cache_hit_rate"], 1.0)
        self.assertEqual(report["unresolved_ocr"], [])


if __name__ == "__main__":
    unittest.main()
