"""Sanity checks and interactive corrections without video, OCR, or GUI."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np
import pandas as pd

import ExtractTelemetry as extract


def sample(speed=1000, altitude=10, acceleration=1, time="T+00:00:00"):
    return {origin: extract.parse_telemetry_text(str(value), origin)
            for origin, value in (("speed", speed), ("altitude", altitude),
                                  ("acceleration", acceleration), ("time", time))}


class SanityTests(unittest.TestCase):
    def issue(self, origin, value, time, history, data=None):
        return extract._sanity_issue(origin, value, time, history, data or {})

    def test_speed_acceleration_uses_units_elapsed_time_and_strict_limit(self):
        history = {"speed": [(0, 0)]}
        threshold = 10 * 9.80665 * 3.6
        self.assertIsNone(self.issue("speed", threshold - 1, 1, history))
        self.assertIn("10.00g", self.issue("speed", threshold, 1, history))
        self.assertIsNone(self.issue("speed", threshold, 2, history))
        self.assertIsNotNone(self.issue("speed", threshold / 2, .5, history))
        self.assertIsNotNone(self.issue("velocity2", 1000, 1,
                                       {"velocity2": [(0, 2000)]}))

    def test_altitude_checks_first_change_against_vehicle_speed(self):
        history = {"altitude": [(0, 10)]}
        data = sample(speed=3600)
        self.assertIsNone(self.issue("altitude", 11, 1, history, data))
        self.assertIn("vehicle speed", self.issue("altitude", 20, 1, history, data))
        self.assertIsNone(self.issue("altitude", 12, 2, history, data))

    def test_altitude_allows_fast_steady_ascent_but_rejects_acceleration_spike(self):
        history = {"altitude": [(0, 10), (1, 11)]}
        self.assertIsNone(self.issue("altitude", 12, 2, history))
        spike = 12 + 2 * extract.ALTITUDE_RESOLUTION_KM + 1
        self.assertIn("altitude trend", self.issue("altitude", spike, 2, history))
        # Three unequally spaced samples on a 5g vertical trajectory.
        altitude = lambda t: 10 + .5 * 5 * 9.80665 * t**2 / 1000
        history = {"altitude": [(0, altitude(0)), (2, altitude(2))]}
        self.assertIsNone(self.issue("altitude", altitude(5), 5, history))
        self.assertIsNotNone(self.issue("altitude", altitude(5) + 5, 5, history))

    def test_altitude_rounding_does_not_trigger_false_alarm(self):
        history = {"altitude": [(0, 10), (1, 10.1)]}
        self.assertIsNone(self.issue("altitude", 10.1, 2, history, sample(speed=400)))
        self.assertIsNotNone(self.issue("altitude", 10.1 + extract.ALTITUDE_RESOLUTION_KM + 1,
                                       2, history, sample(speed=400)))

    def test_stage2_uses_its_own_history_and_speed(self):
        data = sample(speed=0)
        data["velocity2"] = {"velocity": 3600}
        history = {"altitude": [(0, 0), (1, 0)], "altitude2": [(1, 10)]}
        self.assertIsNone(self.issue("altitude2", 11, 2, history, data))
        self.assertIsNone(self.issue("velocity2", 20000, 2, {"speed": [(1, 0)]}))

    def test_acceleration_range_and_slew_limit(self):
        history = {"acceleration": [(0, -1)]}
        self.assertIsNone(self.issue("acceleration", 1, 1, history))
        self.assertIsNotNone(self.issue("acceleration", 9, 1, history))
        self.assertIsNone(self.issue("acceleration", 9, 2, history))
        self.assertIsNotNone(self.issue("acceleration", extract.ACC_G_MAX + 1, 2, {}))

    def test_timer_follows_video_and_handles_countdown_crossing(self):
        history = {"time": [(0, "T-00:00:01")]}
        self.assertIsNone(self.issue("time", "T+00:00:00", 1, history))
        history = {"time": [(1, "T+00:00:00")]}
        self.assertIsNone(self.issue("time", "T+00:00:01", 2.01, history))
        self.assertIsNotNone(self.issue("time", "T+00:00:10", 2, history))
        self.assertIsNotNone(self.issue("time", "T-00:00:01", 2, history))

    def test_missing_nonfinite_and_out_of_range_values_are_rejected(self):
        for origin in extract.SANITY_FIELDS:
            self.assertIsNotNone(self.issue(origin, None, 0, {}))
        for origin, value in (("speed", -1), ("speed", 30001),
                              ("altitude", extract.ALT_KM_MAX + 1), ("altitude2", -1),
                              ("acceleration", np.inf), ("speed", np.nan)):
            with self.subTest(origin=origin, value=value):
                self.assertIsNotNone(self.issue(origin, value, 0, {}))

    def test_manual_correction_retries_bad_input_and_updates_reference(self):
        history = {"speed": [(0, 1000)]}
        data = {"speed": extract.parse_telemetry_text("5000", "speed")}
        with patch("builtins.input", side_effect=["bad", "nan", "inf", "30001", "1050 km/h"]) as prompt, \
             contextlib.redirect_stdout(io.StringIO()) as output:
            extract.validate_telemetry_sample(data, {"speed": "5000"}, 1, 30, history)
            self.assertEqual(prompt.call_count, 5)
            data = {"speed": extract.parse_telemetry_text("1100", "speed")}
            extract.validate_telemetry_sample(data, {"speed": "1100"}, 2, 60, history)
            self.assertEqual(prompt.call_count, 5)
        self.assertEqual(history["speed"], [(1, 1050), (2, 1100)])
        self.assertIn("frame 30", output.getvalue())
        self.assertIn("Last valid: 1000", output.getvalue())

    def test_manual_confirmation_can_override_continuity_warning(self):
        data = {"speed": extract.parse_telemetry_text("5000", "speed")}
        history = {"speed": [(0, 1000)]}
        with patch("builtins.input", return_value="5000"), contextlib.redirect_stdout(io.StringIO()):
            extract.validate_telemetry_sample(data, {}, 1, 1, history)
        self.assertEqual(history["speed"][-1], (1, 5000))

    def test_each_failed_active_value_gets_its_own_prompt(self):
        data = sample(speed="bad", altitude="bad", acceleration="bad", time="bad")
        history = {}
        with patch("builtins.input", side_effect=["100", "0.1", "1.5", "bad", "T-00:00:02"]) as prompt, \
             contextlib.redirect_stdout(io.StringIO()):
            extract.validate_telemetry_sample(data, {}, 0, 0, history)
        self.assertEqual(prompt.call_count, 5)
        self.assertEqual(history["time"], [(0, "T-00:00:02")])
        self.assertNotIn("altitude2", history)
        self.assertNotIn("velocity2", history)


class MainWorkflowTestCase(unittest.TestCase):
    def setUp(self):
        picker = patch.object(extract, 'choose_zero_frame', return_value=7)
        self.picker = picker.start()
        self.addCleanup(picker.stop)


class RecoveryModeTests(MainWorkflowTestCase):
    def test_exp_disables_booster_gauges_exactly_at_separation(self):
        shape = (720, 1280, 3)
        before = extract.rois_at_time(shape, .9, 1, "EXP")
        after = extract.rois_at_time(shape, 1, 1, "EXP")
        self.assertEqual(set(before), {"speed", "altitude", "acceleration", "time"})
        self.assertEqual(set(after), {"velocity2", "altitude2", "time"})
        self.assertEqual(after["velocity2"], extract.rois_at_time(shape, 1, 1, "ASDS")["velocity2"])
        self.assertEqual(extract.rois_at_time(shape, 2, None, "EXP"), before)

    def test_recovery_modes_keep_booster_gauges(self):
        for mode in ("ASDS", "RTLS"):
            with self.subTest(mode=mode):
                rois = extract.rois_at_time((720, 1280, 3), 1, 1, mode)
                self.assertEqual(set(rois), {"speed", "altitude", "velocity2", "altitude2", "time"})

    def test_mode_validation_and_configured_default(self):
        self.assertEqual(extract.normalize_recovery_mode(" exp "), "EXP")
        with patch.object(extract, "RECOVERY_MODE", "EXP"):
            self.assertEqual(set(extract.rois_at_time((720, 1280, 3), 1, 1)),
                             {"velocity2", "altitude2", "time"})
        with patch.object(extract.cv2, "VideoCapture") as capture:
            for mode in ("unknown", "", 1):
                with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "recovery mode"):
                    extract.extract_telemetry_to_csv(recovery_mode=mode)
            capture.assert_not_called()

    def test_cli_passes_mode_to_extraction_and_preview(self):
        with patch.object(extract, "extract_telemetry_to_csv") as run:
            extract.main(["--video", "local.mp4", "--recovery-mode", "exp"])
            self.assertEqual(run.call_args.kwargs["recovery_mode"], "EXP")
        with patch.object(extract, "show_sample_frame") as preview, \
             patch.object(extract, "extract_telemetry_to_csv") as run:
            extract.main(["--video", "local.mp4", "--recovery", "EXP", "--preview"])
            self.assertEqual(preview.call_args.kwargs["recovery_mode"], "EXP")
            run.assert_not_called()


class Phase3Tests(MainWorkflowTestCase):
    def test_switches_to_stage2_only_layout_exactly_at_landing(self):
        shape = (720, 1280, 3)
        for mode in extract.RECOVERY_MODES:
            with self.subTest(mode=mode):
                before = extract.rois_at_time(shape, 1.9, 1, mode, landing_sec=2)
                after = extract.rois_at_time(shape, 2, 1, mode, landing_sec=2)
                self.assertEqual(after, extract.scaled_rois(shape, extract.TELEMETRY_ROI_PHASE3))
                self.assertEqual(set(after), {'velocity2', 'altitude2', 'time'})
                self.assertNotEqual(before['velocity2'], after['velocity2'])
                if mode != 'EXP':
                    self.assertIn('speed', before)
                    self.assertIn('altitude', before)
                self.assertEqual(set(extract.rois_at_time(shape, .9, 1, mode, landing_sec=2)),
                                 {'speed', 'altitude', 'acceleration', 'time'})

    def test_unconfigured_phase3_preserves_existing_return_layout(self):
        rois = extract.rois_at_time((720, 1280, 3), 1000, 1, 'ASDS', landing_sec=None)
        self.assertEqual(set(rois), {'speed', 'altitude', 'velocity2', 'altitude2', 'time'})

    def test_phase3_measurements_stay_in_stage2_columns(self):
        parsed = sample()
        parsed.update(velocity2={'velocity': 20000}, altitude2={'altitude': 200})
        values = extract.phase_metrics(parsed, 2, 1, 'ASDS', landing_sec=2)
        self.assertEqual(values['velocity2_kmh'], 20000)
        self.assertEqual(values['altitude2_km'], 200)
        for column in (*extract.PHASE_COLUMNS['stage1'], *extract.PHASE_COLUMNS['booster']):
            self.assertIsNone(values[column])

    def test_invalid_landing_times_fail_before_opening_video_or_downloading(self):
        with patch.object(extract.cv2, 'VideoCapture') as capture, \
             patch.object(extract, 'download_video') as download:
            for landing in (-1, .5, np.nan, np.inf):
                with self.subTest(landing=landing):
                    with self.assertRaisesRegex(ValueError, 'Phase 3'):
                        extract.extract_telemetry_to_csv(separation_sec=1, landing_sec=landing)
                    with self.assertRaisesRegex(ValueError, 'Phase 3'):
                        extract.show_sample_frame(separation_sec=1, landing_sec=landing)
                    with self.assertRaisesRegex(ValueError, 'Phase 3'):
                        extract.main(['--separation', '1', '--landing', str(landing)])
            capture.assert_not_called()
            download.assert_not_called()

    def test_cli_passes_landing_time_to_extraction_and_preview(self):
        with patch.object(extract, 'extract_telemetry_to_csv') as run:
            extract.main(['--video', 'local.mp4', '--separation', '600', '--landing', '900'])
            self.assertEqual(run.call_args.kwargs['landing_sec'], 900.)
        with patch.object(extract, 'show_sample_frame') as preview:
            extract.main(['--video', 'local.mp4', '--separation', '600', '--phase3-start', '900', '--preview'])
            self.assertEqual(preview.call_args.kwargs['landing_sec'], 900.)


class DownloadTests(MainWorkflowTestCase):
    def setUp(self):
        super().setUp()
        # Download tests use a fixed URL independent of user settings.
        url = patch.object(extract, 'VIDEO_URL', 'https://example.com/broadcast', create=True)
        url.start()
        self.addCleanup(url.stop)

    def test_downloads_only_requested_interval_and_records_original_clock(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'broadcast.mp4'
            with patch.object(extract, 'VIDEO_FILENAME', path), \
                 patch.object(extract, 'run_cmd', side_effect=lambda command: path.write_bytes(b'clip')) as run, \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(extract.download_video(604, 1130), 604.)
                command = run.call_args.args[0]
                self.assertEqual(command[command.index('--download-sections')+1], '*604-1130')
                self.assertIn('--force-keyframes-at-cuts', command)
                self.assertEqual(command[command.index('-o')+1], str(path))
                self.assertEqual(extract.video_clip_info(path),
                                 {'url': extract.VIDEO_URL, 'start': 604., 'end': 1130.})
                # A subset of a cached clip must keep the clip's original offset.
                self.assertEqual(extract.download_video(610, 1120), 604.)
                run.assert_called_once()
                for start, end in ((600, 1130), (604, 1131), (604, None)):
                    with self.subTest(start=start, end=end), self.assertRaisesRegex(ValueError, 'another VIDEO_FILENAME'):
                        extract.download_video(start, end)
                self.assertEqual(path.read_bytes(), b'clip')

    def test_unbounded_and_whole_video_ranges(self):
        for start, end, section in ((None, 10, '*0-10'), (10, None, '*10-inf'), (None, None, None)):
            with self.subTest(start=start, end=end), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'broadcast.mp4'
                with patch.object(extract, 'VIDEO_FILENAME', path), \
                     patch.object(extract, 'run_cmd', side_effect=lambda command: path.write_bytes(b'clip')) as run, \
                     contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(extract.download_video(start, end), start or 0.)
                    command = run.call_args.args[0]
                    if section is None:
                        self.assertNotIn('--download-sections', command)
                    else:
                        self.assertEqual(command[command.index('--download-sections')+1], section)

    def test_existing_full_video_is_reused_without_changing_its_clock(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'full.mp4'
            path.write_bytes(b'original video')
            with patch.object(extract, 'VIDEO_FILENAME', path), patch.object(extract, 'run_cmd') as run, \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(extract.download_video(604, 1130), 0.)
                run.assert_not_called()
                self.assertEqual(path.read_bytes(), b'original video')

    def test_cli_uses_configured_existing_file_without_downloading(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'cached.mp4'
            path.write_bytes(b'original video')
            path.with_suffix('.mp4.clip.json').write_text(json.dumps({
                'url': 'previous broadcast', 'start': 604., 'end': 1130.}))
            with patch.object(extract, 'VIDEO_FILENAME', path), \
                 patch.object(extract, 'download_video') as download, \
                 patch.object(extract, 'extract_telemetry_to_csv') as run, \
                 contextlib.redirect_stdout(io.StringIO()):
                extract.main(['--start', '610', '--end', '1120'])
                download.assert_not_called()
                self.assertEqual(run.call_args.kwargs['video_path'], path)
                self.assertEqual(run.call_args.args, (6., 516.))
                self.assertEqual(run.call_args.kwargs['video_time_offset'], 604.)
                self.assertEqual(path.read_bytes(), b'original video')
                self.picker.assert_called_once_with(path, 6., video_time_offset=604.)
                self.assertEqual(run.call_args.kwargs['first_frame'], 7)

    def test_invalid_intervals_fail_before_downloading(self):
        with patch.object(extract, 'run_cmd') as run:
            for start, end in ((-1, 10), (np.nan, 10), (np.inf, 10),
                               (10, 9), (10, 10), (10, np.nan), (10, np.inf)):
                with self.subTest(start=start, end=end), self.assertRaisesRegex(ValueError, 'Download'):
                    extract.download_video(start, end)
            run.assert_not_called()

    def test_cli_download_range_and_preview_use_local_seek_and_original_phase_clock(self):
        missing_file = patch.object(Path, 'is_file', return_value=False)
        missing_file.start()
        self.addCleanup(missing_file.stop)
        with patch.object(extract, 'download_video', return_value=604.) as download, \
             patch.object(extract, 'extract_telemetry_to_csv') as run:
            extract.main(['--t1', '604', '--t2', '1130', '--separation', '755'])
            download.assert_called_once_with(603.5, 1130.)
            self.assertEqual(run.call_args.args, (0., 526.))
            self.assertEqual(run.call_args.kwargs['video_time_offset'], 604.)
            self.assertEqual(run.call_args.kwargs['separation_sec'], 755.)
        with patch.object(extract, 'download_video', return_value=604.), \
             patch.object(extract, 'show_sample_frame') as preview:
            extract.main(['--t1', '604', '--t2', '1130', '--separation', '755', '--preview'])
            self.assertEqual(preview.call_args.args, (0.,))
            self.assertEqual(preview.call_args.kwargs['video_time_offset'], 604.)
            self.assertEqual(preview.call_args.kwargs['separation_sec'], 755.)

    def test_cli_reopens_cached_clip_with_original_broadcast_times(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'clip.mp4'
            path.with_suffix('.mp4.clip.json').write_text(json.dumps({'start': 604., 'end': 1130.}))
            with patch.object(extract, 'download_video') as download, \
                 patch.object(extract, 'extract_telemetry_to_csv') as run:
                extract.main(['--video', str(path), '--start', '610', '--end', '1120'])
                download.assert_not_called()
                self.assertEqual(run.call_args.args, (6., 516.))
                self.assertEqual(run.call_args.kwargs['video_time_offset'], 604.)


class FakeCapture:
    def __init__(self, count):
        self.count, self.position = count, 0
        self.released = False

    def isOpened(self):
        return True

    def get(self, key):
        return {extract.cv2.CAP_PROP_FPS: 1,
                extract.cv2.CAP_PROP_FRAME_COUNT: self.count}[key]

    def grab(self):
        self.position += 1
        return self.position <= self.count

    def set(self, key, value):
        if key == extract.cv2.CAP_PROP_POS_FRAMES:
            self.position = int(value)
            return True
        return False

    def retrieve(self):
        return True, np.zeros((720, 1280, 3), dtype=np.uint8)

    def read(self):
        return self.retrieve() if self.grab() else (False, None)

    def release(self):
        self.released = True


class WindowTestCase(unittest.TestCase):
    def setUp(self):
        # Exercise fallback routing without downloading models or running OCR.
        fallback = patch.object(extract, "PaddleOCRFallback")
        self.fallback = fallback.start().return_value
        self.fallback.return_value = ""
        self.addCleanup(fallback.stop)
        self.gui = {}
        for name in ("namedWindow", "imshow", "setWindowProperty", "waitKey", "destroyWindow"):
            mock = patch.object(extract.cv2, name, return_value=-1 if name == "waitKey" else None)
            self.gui[name] = mock.start()
            self.addCleanup(mock.stop)


class ZeroFramePickerTests(WindowTestCase):
    def test_steps_one_frame_at_a_time_from_half_second_before_start(self):
        cap = FakeCapture(30)
        with patch.object(extract.cv2, 'VideoCapture', return_value=cap), \
             patch.object(cap, 'get', return_value=10.), \
             patch.object(extract.cv2, 'getWindowProperty', return_value=1), \
             contextlib.redirect_stdout(io.StringIO()):
            self.gui['waitKey'].side_effect = [ord('n'), ord(' '), 13]
            selected = extract.choose_zero_frame('clip.mp4', 1., video_time_offset=600.)
        self.assertEqual(selected, 7)  # Start at frame 5, then advance twice.
        self.assertEqual(cap.position, 8)
        self.assertEqual(self.gui['imshow'].call_count, 3)
        self.assertTrue(cap.released)
        self.gui['destroyWindow'].assert_called_once()

    def test_short_lead_in_clamps_to_first_frame(self):
        cap = FakeCapture(2)
        with patch.object(extract.cv2, 'VideoCapture', return_value=cap), \
             contextlib.redirect_stdout(io.StringIO()):
            self.gui['waitKey'].return_value = 13
            self.assertEqual(extract.choose_zero_frame('clip.mp4', .2), 0)
        self.assertTrue(cap.released)

    def test_cancel_and_end_of_video_release_capture(self):
        for key in (ord('q'), 27, ord('n')):
            cap = FakeCapture(1)
            with self.subTest(key=key), \
                 patch.object(extract.cv2, 'VideoCapture', return_value=cap), \
                 patch.object(extract.cv2, 'getWindowProperty', return_value=1), \
                 contextlib.redirect_stdout(io.StringIO()):
                self.gui['waitKey'].return_value = key
                if key == ord('n'):
                    with self.assertRaisesRegex(RuntimeError, 'end of the video'):
                        extract.choose_zero_frame('clip.mp4', 0.)
                else:
                    self.assertIsNone(extract.choose_zero_frame('clip.mp4', 0.))
                self.assertTrue(cap.released)


class PaddleFallbackTests(unittest.TestCase):
    def test_tesseract_errors_allow_secondary_reader_to_run(self):
        crop = np.zeros((24, 80, 3), dtype=np.uint8)
        for error in (extract.pytesseract.TesseractError(1, "OCR failed"),
                      extract.pytesseract.TesseractNotFoundError(), RuntimeError("timeout")):
            with self.subTest(error=error), \
                 patch.object(extract.pytesseract, "image_to_string", side_effect=error), \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(extract.ocr_gauge_robust(crop), "")

    def test_loads_on_first_use_and_reuses_model_with_original_crop(self):
        model = Mock()
        model.predict.return_value = [{"rec_text": "  1050\n", "rec_score": .98}]
        factory = Mock(return_value=model)
        crop = np.full((24, 80, 3), 100, dtype=np.uint8)
        with patch.dict(sys.modules, {"paddleocr": Mock(TextRecognition=factory)}), \
             contextlib.redirect_stdout(io.StringIO()):
            fallback = extract.PaddleOCRFallback()
            factory.assert_not_called()
            self.assertEqual(fallback(crop), "1050")
            self.assertEqual(fallback(crop), "1050")
        factory.assert_called_once_with(model_name="en_PP-OCRv5_mobile_rec", device="cpu")
        self.assertEqual(model.predict.call_count, 2)
        self.assertIs(model.predict.call_args.kwargs["input"], crop)

    def test_low_or_nonfinite_confidence_is_rejected(self):
        model = Mock()
        fallback = extract.PaddleOCRFallback()
        fallback.model = model
        for score in (.2, np.nan, np.inf, 2):
            with self.subTest(score=score), contextlib.redirect_stdout(io.StringIO()):
                model.predict.return_value = [{"rec_text": "1050", "rec_score": score}]
                self.assertEqual(fallback(np.zeros((24, 80, 3), dtype=np.uint8)), "")

    def test_model_load_failure_is_reported_once_and_not_retried(self):
        factory = Mock(side_effect=RuntimeError("model unavailable"))
        crop = np.zeros((24, 80, 3), dtype=np.uint8)
        with patch.dict(sys.modules, {"paddleocr": Mock(TextRecognition=factory)}), \
             contextlib.redirect_stdout(io.StringIO()) as output:
            fallback = extract.PaddleOCRFallback()
            self.assertEqual(fallback(crop), "")
            self.assertEqual(fallback(crop), "")
        factory.assert_called_once()
        self.assertIn("model unavailable", output.getvalue())

    def test_inference_failure_allows_next_crop_to_retry(self):
        model = Mock()
        model.predict.side_effect = [RuntimeError("bad crop"),
                                     [{"rec_text": "1050", "rec_score": .98}]]
        fallback = extract.PaddleOCRFallback()
        fallback.model = model
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(fallback(np.zeros((24, 80, 3), dtype=np.uint8)), "")
            self.assertEqual(fallback(np.zeros((24, 80, 3), dtype=np.uint8)), "1050")


class FallbackValidationTests(WindowTestCase):
    def test_valid_primary_readings_do_not_call_fallback_or_prompt(self):
        crops = {origin: np.zeros((24, 80, 3), dtype=np.uint8) for origin in sample()}
        with patch("builtins.input", side_effect=AssertionError("unexpected prompt")):
            extract.validate_telemetry_sample(sample(), {}, 0, 0, {}, roi_images=crops,
                                              fallback_ocr=self.fallback)
        self.fallback.assert_not_called()
        self.gui["imshow"].assert_not_called()

    def test_missing_active_gauges_and_timer_use_fallback_without_prompt(self):
        for origin, text in (("speed", "100"), ("velocity2", "20000"),
                             ("altitude", "10"), ("altitude2", "200"),
                             ("acceleration", "1.5"), ("time", "T-00:00:02")):
            with self.subTest(origin=origin):
                data = {origin: extract.parse_telemetry_text("bad", origin)}
                history, fallback_texts = {}, {}
                self.fallback.return_value = text
                with patch("builtins.input", side_effect=AssertionError("unexpected prompt")), \
                     contextlib.redirect_stdout(io.StringIO()):
                    extract.validate_telemetry_sample(
                        data, {origin: "bad"}, 0, 0, history,
                        roi_images={origin: np.zeros((24, 80, 3), dtype=np.uint8)},
                        fallback_ocr=self.fallback, fallback_texts=fallback_texts)
                key = extract.SANITY_FIELDS[origin][0]
                self.assertEqual(data[origin], extract.parse_telemetry_text(text, origin))
                self.assertEqual(history[origin], [(0, data[origin][key])])
                self.assertEqual(fallback_texts, {origin: text})
        self.gui["imshow"].assert_not_called()

    def test_continuity_failure_tries_fallback_before_manual_input(self):
        data = {"speed": extract.parse_telemetry_text("5000", "speed")}
        history = {"speed": [(0, 1000)]}
        self.fallback.return_value = "1050"
        with patch("builtins.input", side_effect=AssertionError("unexpected prompt")), \
             contextlib.redirect_stdout(io.StringIO()):
            extract.validate_telemetry_sample(
                data, {"speed": "5000"}, 1, 30, history,
                roi_images={"speed": np.zeros((24, 80, 3), dtype=np.uint8)},
                fallback_ocr=self.fallback)
        self.assertEqual(history["speed"][-1], (1, 1050))

    def test_corrected_speed_is_used_to_check_altitude(self):
        data = {origin: extract.parse_telemetry_text(text, origin)
                for origin, text in (("speed", "bad"), ("altitude", "11"))}
        history = {"speed": [(0, 3600)], "altitude": [(0, 10)]}
        self.fallback.return_value = "3600"
        with patch("builtins.input", side_effect=AssertionError("unexpected prompt")), \
             contextlib.redirect_stdout(io.StringIO()):
            extract.validate_telemetry_sample(
                data, {}, 1, 30, history,
                roi_images={origin: np.zeros((24, 80, 3), dtype=np.uint8) for origin in data},
                fallback_ocr=self.fallback)
        self.fallback.assert_called_once()
        self.assertEqual(history["altitude"][-1], (1, 11))

    def test_manual_input_only_after_fallback_also_fails_continuity(self):
        data = {"speed": extract.parse_telemetry_text("5000", "speed")}
        history = {"speed": [(0, 1000)]}
        self.fallback.return_value = "6000"

        def enter_value(prompt):
            self.fallback.assert_called_once()
            self.assertIn("speed", prompt)
            return "1050"

        with patch("builtins.input", side_effect=enter_value) as prompt, \
             contextlib.redirect_stdout(io.StringIO()) as output:
            extract.validate_telemetry_sample(
                data, {"speed": "5000"}, 1, 30, history,
                roi_images={"speed": np.zeros((24, 80, 3), dtype=np.uint8)},
                fallback_ocr=self.fallback)
        prompt.assert_called_once()
        self.assertEqual(history["speed"][-1], (1, 1050))
        self.assertIn("PaddleOCR speed: '6000'", output.getvalue())
        self.gui["imshow"].assert_called_once()


class CorrectionPreviewTests(WindowTestCase):
    def test_post_landing_preview_uses_original_clock_and_only_stage2_crops(self):
        cap = Mock()
        cap.isOpened.return_value = True
        cap.read.return_value = (True, np.zeros((720, 1280, 3), dtype=np.uint8))
        with patch.object(extract.cv2, 'VideoCapture', return_value=cap), \
             patch.object(extract.cv2, 'putText') as labels, \
             patch.object(extract.cv2, 'destroyAllWindows'), \
             contextlib.redirect_stdout(io.StringIO()):
            extract.show_sample_frame(2, video_path='clip.mp4', separation_sec=601,
                                      landing_sec=602, video_time_offset=600)
            self.assertEqual([call.args[1] for call in labels.call_args_list],
                             ['velocity2', 'altitude2', 'time'])
            cap.set.assert_called_once_with(extract.cv2.CAP_PROP_POS_MSEC, 2000)
            cap.release.assert_called_once()

    def test_shows_matching_crop_before_each_prompt_and_keeps_it_for_retries(self):
        data = {origin: extract.parse_telemetry_text("bad", origin)
                for origin in ("speed", "altitude")}
        crops = {"speed": np.full((24, 80, 3), 50, dtype=np.uint8),
                 "altitude": np.full((24, 80, 3), 100, dtype=np.uint8)}
        responses = iter([("speed", "bad"), ("speed", "100"), ("altitude", "0.1")])

        def enter_value(prompt):
            origin, response = next(responses)
            self.assertIn(origin, prompt)
            window, preview = self.gui["imshow"].call_args.args
            self.assertEqual(window, f"Manual correction - {origin}")
            self.assertTrue((preview[60:280, 10:743] == crops[origin][0, 0]).all())
            self.assertEqual(self.gui["waitKey"].call_args.args, (100,))
            self.assertEqual(self.gui["destroyWindow"].call_count, 0 if origin == "speed" else 1)
            return response

        with patch("builtins.input", side_effect=enter_value), contextlib.redirect_stdout(io.StringIO()):
            extract.validate_telemetry_sample(data, {"speed": "bad", "altitude": "bad"},
                                              12, 360, {}, roi_images=crops)
        self.assertEqual(self.gui["imshow"].call_count, 2)
        self.assertEqual([call.args[0] for call in self.gui["destroyWindow"].call_args_list],
                         ["Manual correction - speed", "Manual correction - altitude"])

    def test_valid_values_do_not_open_correction_window(self):
        with patch("builtins.input", side_effect=AssertionError("unexpected prompt")):
            extract.validate_telemetry_sample(sample(), {}, 0, 0, {},
                                              roi_images={"speed": np.zeros((24, 80, 3), dtype=np.uint8)})
        self.gui["imshow"].assert_not_called()

    def test_window_closes_when_input_is_interrupted(self):
        data = {"time": extract.parse_telemetry_text("bad", "time")}
        with patch("builtins.input", side_effect=KeyboardInterrupt), \
             contextlib.redirect_stdout(io.StringIO()), self.assertRaises(KeyboardInterrupt):
            extract.validate_telemetry_sample(data, {}, 0, 0, {},
                                              roi_images={"time": np.zeros((24, 80, 3), dtype=np.uint8)})
        self.gui["destroyWindow"].assert_called_once_with("Manual correction - time")


class ExtractionTests(WindowTestCase):
    def test_cli_passes_first_frame_and_overrides_start_for_a_cached_clip(self):
        with patch.object(extract, "video_clip_info", return_value={"start": 5000}), \
             patch.object(extract, "extract_telemetry_to_csv") as run:
            extract.main(["--video", "clip.mp4", "--first-frame", "42", "--end", "5100"])
        self.assertEqual(run.call_args.kwargs["first_frame"], 42)
        self.assertEqual(run.call_args.args, (0., 100.))
        self.assertEqual(run.call_args.kwargs["video_time_offset"], 5000.)

    def test_selected_frame_sets_zero_and_timetags_increment_without_timer_ocr(self):
        cap = FakeCapture(165)
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(extract.cv2, "VideoCapture", return_value=cap), \
             patch.object(cap, "get", side_effect=lambda key: {
                 extract.cv2.CAP_PROP_FPS: 2.5,
                 extract.cv2.CAP_PROP_FRAME_COUNT: 165}[key]), \
             patch.object(extract, "ocr_gauge_robust", return_value="1"), \
             patch.object(extract, "ocr_time_robust", side_effect=AssertionError("timer OCR used")), \
             patch("builtins.input", side_effect=AssertionError("unexpected prompt")), \
             contextlib.redirect_stdout(io.StringIO()):
            result = extract.extract_telemetry_to_csv(
                1000, first_frame=4, video_path=Path(directory) / "clip.mp4",
                output_dir=directory, debug=False, separation_sec=None,
                video_time_offset=600, save_raw=True)
            self.assertEqual(result["time_str_primary"].iloc[:3].tolist(),
                             ["00:00:00", "00:00:01", "00:00:02"])
            self.assertEqual(result["time_str_primary"].iloc[59:62].tolist(),
                             ["00:00:59", "00:01:00", "00:01:01"])
            self.assertEqual(result["t_video_sec"].iloc[0], 601.6)
            raw = pd.read_csv(Path(directory) / "clip_raw.csv")
            self.assertEqual(raw["frame_idx"].iloc[:3].tolist(), [4, 6, 9])
            self.assertEqual(raw["time_str_primary"].tolist(), result["time_str_primary"].tolist())
        self.assertTrue(cap.released)

    def test_invalid_first_frame_is_rejected(self):
        for index in (-1, 1.5, True):
            with self.subTest(index=index), self.assertRaisesRegex(ValueError, "First frame"):
                extract.extract_telemetry_to_csv(first_frame=index)

    def test_fallback_stage2_reading_is_saved_without_manual_input(self):
        cap = FakeCapture(2)
        self.fallback.return_value = "20000"
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(extract.cv2, "VideoCapture", return_value=cap), \
             patch.object(extract, "ocr_gauge_robust",
                          side_effect=lambda _image, origin: "bad" if origin == "velocity2" else "1"), \
             patch.object(extract, "ocr_time_robust", side_effect=["00:00:00", "00:00:01"]), \
             patch("builtins.input", side_effect=AssertionError("unexpected prompt")), \
             contextlib.redirect_stdout(io.StringIO()) as output:
            result = extract.extract_telemetry_to_csv(
                video_path=Path(directory) / "clip.mp4", output_dir=directory, debug=False,
                separation_sec=1, recovery_mode="EXP", save_raw=True)
            self.assertEqual(result.loc[1, "velocity2_kmh"], 20000)
            self.assertTrue(pd.isna(result.loc[1, "velocity3_kmh"]))
            raw = pd.read_csv(Path(directory) / "clip_raw.csv")
            self.assertEqual(raw.loc[1, "raw_velocity2"], "bad")
            self.assertEqual(raw.loc[1, "paddle_velocity2"], 20000)
            self.assertIn("Frame 1 | video 1.000s", output.getvalue())
            self.assertIn("velocity2_kmh=20000", output.getvalue())
        self.fallback.assert_called_once()
        self.assertTrue(cap.released)

    def test_post_landing_clip_continues_upper_stage_without_booster_ocr_or_prompts(self):
        for mode in extract.RECOVERY_MODES:
            with self.subTest(mode=mode):
                cap = FakeCapture(4)
                def gauge(_image, origin):
                    if cap.position >= 3 and origin in ('speed', 'altitude', 'acceleration'):
                        self.fail('Attempted OCR of a gauge absent after booster landing')
                    return str(1000+10*cap.position) if origin == 'velocity2' else '1'
                with tempfile.TemporaryDirectory() as directory, \
                     patch.object(extract.cv2, 'VideoCapture', return_value=cap), \
                     patch.object(extract, 'ocr_gauge_robust', side_effect=gauge), \
                     patch.object(extract, 'ocr_time_robust', side_effect=[f'00:00:0{i}' for i in range(4)]), \
                     patch('builtins.input', side_effect=AssertionError('unexpected prompt')), \
                     contextlib.redirect_stdout(io.StringIO()):
                    result = extract.extract_telemetry_to_csv(
                        0, 3, video_path=Path(directory)/'clip.mp4', output_dir=directory, debug=False,
                        separation_sec=601, landing_sec=602, video_time_offset=600, recovery_mode=mode)
                    self.assertEqual(result['t_video_sec'].tolist(), [600., 601., 602., 603.])
                    np.testing.assert_allclose(result['velocity2_kmh'], [np.nan, 1020, 1030, 1040], equal_nan=True)
                    self.assertTrue(result.loc[2:, list(extract.PHASE_COLUMNS['booster'])].isna().all().all())
                    self.assertTrue(result.loc[1:, list(extract.PHASE_COLUMNS['stage1'])].isna().all().all())
                    if mode != 'EXP':
                        self.assertEqual(result.loc[1, 'velocity3_kmh'], 1.)
                    else:
                        self.assertTrue(result[list(extract.PHASE_COLUMNS['booster'])].isna().all().all())
                self.assertTrue(cap.released)

    def test_downloaded_clip_preserves_csv_timestamps_and_stage_separation(self):
        cap = FakeCapture(4)
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(extract.cv2, 'VideoCapture', return_value=cap), \
             patch.object(extract, 'ocr_gauge_robust', return_value='1'), \
             patch.object(extract, 'ocr_time_robust', side_effect=[f'00:00:0{i}' for i in range(4)]), \
             patch('builtins.input', side_effect=AssertionError('unexpected prompt')), \
             contextlib.redirect_stdout(io.StringIO()):
            video = Path(directory) / 'clip.mp4'
            result = extract.extract_telemetry_to_csv(0, 3, video_path=video, output_dir=directory,
                                                       debug=False, separation_sec=606, video_time_offset=604)
            self.assertEqual(result['t_video_sec'].tolist(), [604., 605., 606., 607.])
            np.testing.assert_allclose(result['velocity1_kmh'], [1, 1, np.nan, np.nan], equal_nan=True)
            np.testing.assert_allclose(result['velocity3_kmh'], [np.nan, np.nan, 1, 1], equal_nan=True)
            self.assertTrue((Path(directory) / 'clip.csv').exists())
            self.assertEqual(cap.position, 4)
        self.assertTrue(cap.released)

    def test_three_phase_csv_routes_at_separation_and_round_trips_to_loader(self):
        from TelemetryCSV import load_telemetry_csv
        for mode in ('ASDS', 'RTLS'):
            with self.subTest(mode=mode):
                cap = FakeCapture(4)
                def gauge(_image, origin):
                    if cap.position <= 2:
                        return '1'
                    return {'speed': '180', 'altitude': '2',
                            'velocity2': '360', 'altitude2': '20'}[origin]
                with tempfile.TemporaryDirectory() as directory, \
                     patch.object(extract.cv2, 'VideoCapture', return_value=cap), \
                     patch.object(extract, 'ocr_gauge_robust', side_effect=gauge), \
                     patch.object(extract, 'ocr_time_robust', side_effect=[f'00:00:0{i}' for i in range(4)]), \
                     patch('builtins.input', side_effect=AssertionError('unexpected prompt')), \
                     contextlib.redirect_stdout(io.StringIO()):
                    result = extract.extract_telemetry_to_csv(output_dir=directory, debug=False,
                                                              separation_sec=2, recovery_mode=mode)
                    self.assertEqual(list(result.columns), ['t_video_sec', 'time_str_primary',
                        'velocity1_kmh', 'altitude1_km', 'acceleration1_g',
                        'velocity2_kmh', 'altitude2_km', 'velocity3_kmh', 'altitude3_km'])
                    np.testing.assert_allclose(result['velocity1_kmh'], [1, 1, np.nan, np.nan], equal_nan=True)
                    np.testing.assert_allclose(result['velocity2_kmh'], [np.nan, np.nan, 360, 360], equal_nan=True)
                    np.testing.assert_allclose(result['velocity3_kmh'], [np.nan, np.nan, 180, 180], equal_nan=True)
                    data = load_telemetry_csv(next(Path(directory).glob('*.csv')))
                    self.assertEqual(data.groups['primary'], {})
                    self.assertEqual(data.groups['stage2']['speed'][2], 100.)
                    self.assertEqual(data.groups['booster']['speed'][2], 50.)
                    self.assertTrue(np.isnan(data.groups['stage1']['acceleration'][2:]).all())
                    # The generated file also drives all three extraction plots.
                    subplots = extract.plt.subplots
                    figures = []
                    def create_figure(*args, **kwargs):
                        figure, axes = subplots(*args, **kwargs)
                        figures.append(figure)
                        return figure, axes
                    with patch.object(extract.plt, 'subplots', side_effect=create_figure):
                        extract.plot_extracted_data(result, output_dir=directory, show=False)
                    self.assertEqual([len(axis.lines) for axis in figures[0].axes], [3, 3, 1])
                    self.assertTrue(list(Path(directory).glob('*.png')))
                self.assertTrue(cap.released)

    def test_exp_skips_booster_ocr_but_still_checks_stage2_values(self):
        cap = FakeCapture(3)

        def gauge(_image, origin):
            if cap.position > 1 and origin in ("speed", "altitude", "acceleration"):
                self.fail("EXP attempted to read absent booster telemetry")
            if origin == "velocity2":
                return "bad" if cap.position == 2 else "20000"
            return "100" if origin == "altitude2" else "1"

        with tempfile.TemporaryDirectory() as directory, \
             patch.object(extract, "VIDEO_FILENAME", Path(directory) / "test.mp4"), \
             patch.object(extract.cv2, "VideoCapture", return_value=cap), \
             patch.object(extract, "ocr_gauge_robust", side_effect=gauge), \
             patch.object(extract, "ocr_time_robust", side_effect=[f"00:00:0{i}" for i in range(3)]), \
             patch("builtins.input", return_value="20000") as prompt, \
             contextlib.redirect_stdout(io.StringIO()):
            result = extract.extract_telemetry_to_csv(output_dir=directory, debug=False,
                                                       separation_sec=1, recovery_mode="EXP")
            prompt.assert_called_once()
            self.assertIn("velocity2", prompt.call_args.args[0])
            self.assertEqual(self.gui["imshow"].call_args.args[0], "Manual correction - velocity2")
            self.assertEqual(result.loc[0, "velocity1_kmh"], 1)
            self.assertEqual(result.loc[0, "altitude1_km"], 1)
            self.assertTrue(result.loc[1:, list(extract.PHASE_COLUMNS['stage1'])].isna().all().all())
            self.assertTrue(result[list(extract.PHASE_COLUMNS['booster'])].isna().all().all())
            self.assertEqual(result.loc[1:, "velocity2_kmh"].tolist(), [20000, 20000])
            self.assertEqual(result.loc[1:, "altitude2_km"].tolist(), [100, 100])
            csv_path = next(path for path in Path(directory).glob("*.csv")
                            if not path.stem.endswith("_raw"))
            saved = pd.read_csv(csv_path)
            self.assertEqual(list(saved.columns), extract.CSV_COLUMNS)
            self.assertTrue(saved.loc[1:, "velocity1_kmh"].isna().all())
        self.assertTrue(cap.released)

    def test_pauses_resumes_and_saves_corrected_values_without_median_filter(self):
        cap = FakeCapture(7)
        speeds = iter([10, 10, 10, 1500, 10, 10, 10])

        def gauge(_image, origin):
            return str(next(speeds)) if origin == "speed" else "1"

        with tempfile.TemporaryDirectory() as directory, \
             patch.object(extract, "VIDEO_FILENAME", Path(directory) / "test.mp4"), \
             patch.object(extract.cv2, "VideoCapture", return_value=cap), \
             patch.object(extract, "ocr_gauge_robust", side_effect=gauge), \
             patch.object(extract, "ocr_time_robust", side_effect=[f"00:00:0{i}" for i in range(7)]), \
             patch("builtins.input", side_effect=["999", "10"]) as prompt, \
             contextlib.redirect_stdout(io.StringIO()):
            result = extract.extract_telemetry_to_csv(output_dir=directory, debug=False,
                                                       separation_sec=None, save_raw=True)
            self.assertEqual(prompt.call_count, 2)
            self.assertEqual(len(result), 7)
            self.assertEqual(result.loc[3, "velocity1_kmh"], 999)
            csv_path = next(path for path in Path(directory).glob("*.csv")
                            if not path.stem.endswith("_raw"))
            saved = pd.read_csv(csv_path)
            self.assertEqual(saved.loc[3, "velocity1_kmh"], 999)
            raw = pd.read_csv(next(Path(directory).glob("*_raw.csv")))
            self.assertEqual(raw.loc[3, "raw_speed"], 1500)
            self.assertEqual(raw.loc[3, "velocity1_kmh"], 999)
        self.assertTrue(cap.released)

    def test_stage_separation_checks_new_gauges_without_prompting_for_absent_ones(self):
        cap = FakeCapture(3)
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(extract, "VIDEO_FILENAME", Path(directory) / "test.mp4"), \
             patch.object(extract.cv2, "VideoCapture", return_value=cap), \
             patch.object(extract, "ocr_gauge_robust", return_value="1"), \
             patch.object(extract, "ocr_time_robust", side_effect=[f"00:00:0{i}" for i in range(3)]), \
             patch("builtins.input", side_effect=AssertionError("unexpected prompt")), \
             contextlib.redirect_stdout(io.StringIO()):
            result = extract.extract_telemetry_to_csv(output_dir=directory, debug=False,
                                                       separation_sec=1)
        self.assertTrue(np.isnan(result.loc[0, "velocity2_kmh"]))
        self.assertEqual(result.loc[1, "velocity2_kmh"], 1)
        self.assertTrue(result.loc[1:, list(extract.PHASE_COLUMNS['stage1'])].isna().all().all())
        self.assertEqual(result.loc[1, 'velocity3_kmh'], 1)
        self.assertEqual(result.loc[1, 'altitude3_km'], 1)
        self.assertTrue(cap.released)

    def test_missing_terminal_input_releases_capture_without_overwriting_csv(self):
        cap = FakeCapture(1)
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(extract, "VIDEO_FILENAME", Path(directory) / "test.mp4"), \
             patch.object(extract.cv2, "VideoCapture", return_value=cap), \
             patch.object(extract, "ocr_gauge_robust", return_value="bad"), \
             patch.object(extract, "ocr_time_robust", return_value="00:00:00"), \
             patch("builtins.input", side_effect=EOFError), \
             contextlib.redirect_stdout(io.StringIO()):
            path = Path(directory) / "test.csv"
            path.write_text("existing results")
            with self.assertRaisesRegex(RuntimeError, "interactive terminal"):
                extract.extract_telemetry_to_csv(output_dir=directory, debug=False)
            self.assertEqual(path.read_text(), "existing results")
        self.assertTrue(cap.released)
        self.gui["destroyWindow"].assert_called_once_with("Manual correction - speed")


if __name__ == "__main__":
    unittest.main()
