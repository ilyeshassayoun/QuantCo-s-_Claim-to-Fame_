"""Timing instrumentation must localise a stall without changing the round.

Game 65 landed insurance at 49.0s and the log could not say why. A poll-gap
warning alone would still not say *where* the loop stalled, so every component of
an idle poll is measured separately: descheduling, oversleep and a blocked
heartbeat write are all distinguishable after the fact.
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import claim_runner as cr


class _Stop(Exception):
    """Ends the otherwise infinite watch loop at a controlled iteration."""


def schedule(*offsets: float) -> list[dict]:
    now = datetime.now(timezone.utc)
    return [{"id": i + 1, "start_time": (now + timedelta(seconds=o)).isoformat()}
            for i, o in enumerate(offsets)]


class _TimeShim:
    """Replaces only ``claim_runner.time``.

    The real clock still serves subprocess, logging and the rest of the
    interpreter, so a scripted clock cannot starve them.
    """

    def __init__(self, values, sleep):
        self._values = list(values)
        self._sleep = sleep
        self._last = 0.0

    def monotonic(self) -> float:
        if self._values:
            self._last = self._values.pop(0)
        else:
            self._last += 0.001
        return self._last

    def sleep(self, seconds):
        return self._sleep(seconds)

    def __getattr__(self, name):
        return getattr(time, name)


class PollTimingArithmeticTests(unittest.TestCase):
    def test_a_descheduled_loop_shows_up_as_unaccounted_time(self) -> None:
        poll = cr.PollTiming(poll_gap_ms=48_600.0, poll_work_ms=1.0,
                             heartbeat_write_ms=2.0, loop_sleep_requested_ms=2000.0,
                             loop_sleep_actual_ms=2001.0)
        self.assertAlmostEqual(poll.sleep_overshoot_ms, 1.0)
        self.assertAlmostEqual(poll.unaccounted_ms, 46_596.0)

    def test_an_oversleeping_loop_is_not_blamed_on_anything_else(self) -> None:
        poll = cr.PollTiming(poll_gap_ms=48_600.0, poll_work_ms=1.0,
                             heartbeat_write_ms=2.0, loop_sleep_requested_ms=2000.0,
                             loop_sleep_actual_ms=48_597.0)
        self.assertAlmostEqual(poll.sleep_overshoot_ms, 46_597.0)
        self.assertAlmostEqual(poll.unaccounted_ms, 0.0)

    def test_a_blocked_heartbeat_write_is_attributable(self) -> None:
        poll = cr.PollTiming(poll_gap_ms=48_600.0, poll_work_ms=1.0,
                             heartbeat_write_ms=46_598.0, loop_sleep_requested_ms=2000.0,
                             loop_sleep_actual_ms=2001.0)
        self.assertAlmostEqual(poll.unaccounted_ms, 0.0)
        self.assertLess(poll.sleep_overshoot_ms, 10.0)

    def test_the_description_names_every_component(self) -> None:
        text = cr.PollTiming(poll_gap_ms=1.0, poll_work_ms=2.0, heartbeat_write_ms=3.0,
                             loop_sleep_requested_ms=4.0, loop_sleep_actual_ms=5.0).describe()
        for token in ("gap=", "work=", "heartbeat=", "sleep=", "overshoot", "unaccounted="):
            self.assertIn(token, text)


class RoundTimingRecordTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        patch = mock.patch.object(cr, "ARTIFACTS", Path(self.dir.name))
        patch.start(); self.addCleanup(patch.stop)

    def test_every_requested_field_is_present(self) -> None:
        recorded = cr.RoundTiming(game_id=65).__dict__
        for field in ("detect_latency_ms", "key_fetch_ms", "extract_ms",
                      "invoice_parse_ms", "insurance_build_ms", "submit_ms",
                      "prelim_start_elapsed", "prelim_end_elapsed",
                      "poll_gap_ms", "heartbeat_write_ms",
                      "loop_sleep_requested_ms", "loop_sleep_actual_ms",
                      "poll_unaccounted_ms"):
            self.assertIn(field, recorded, field)

    def test_recording_writes_one_artifact_and_one_log_line(self) -> None:
        timing = cr.RoundTiming(game_id=65, detect_latency_ms=48_600.0, key_fetch_ms=68.0,
                                extract_ms=37.0, invoice_parse_ms=3.5,
                                insurance_build_ms=207.0, submit_ms=140.0,
                                prelim_start_elapsed=49.2, lines=16)
        with self.assertLogs(level="INFO") as logs:
            timing.record()
        self.assertTrue(any("TIMING game 65" in line for line in logs.output))
        written = json.loads((Path(self.dir.name) / "game_65_timing.json").read_text())
        self.assertEqual(written["detect_latency_ms"], 48_600.0)
        self.assertEqual(written["lines"], 16)

    def test_it_adopts_the_poll_that_preceded_it(self) -> None:
        timing = cr.RoundTiming(game_id=65)
        timing.adopt(cr.PollTiming(poll_gap_ms=48_600.0, poll_work_ms=1.0,
                                   heartbeat_write_ms=2.0,
                                   loop_sleep_requested_ms=2000.0,
                                   loop_sleep_actual_ms=2001.0))
        self.assertEqual(timing.poll_gap_ms, 48_600.0)
        self.assertEqual(timing.heartbeat_write_ms, 2.0)
        self.assertEqual(timing.loop_sleep_actual_ms, 2001.0)
        self.assertAlmostEqual(timing.poll_unaccounted_ms, 46_596.0)

    def test_adopting_nothing_is_harmless(self) -> None:
        timing = cr.RoundTiming(game_id=1)
        timing.adopt(None)
        self.assertEqual(timing.poll_gap_ms, 0.0)

    def test_a_log_failure_never_propagates(self) -> None:
        with mock.patch.object(cr.logging, "info", side_effect=OSError("logging is gone")):
            cr.RoundTiming(game_id=1).record()      # must not raise

    def test_an_artifact_write_failure_never_propagates(self) -> None:
        with mock.patch.object(Path, "write_text", side_effect=OSError("read-only")):
            cr.RoundTiming(game_id=1).record()      # must not raise

    def test_recording_twice_keeps_the_latest_values(self) -> None:
        timing = cr.RoundTiming(game_id=7, insurance_build_ms=1.0)
        timing.record()
        timing.prelim_end_elapsed = 20.0
        timing.record()
        written = json.loads((Path(self.dir.name) / "game_07_timing.json").read_text())
        self.assertEqual(written["prelim_end_elapsed"], 20.0)


class LoopInstrumentationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory(); self.addCleanup(self.dir.cleanup)
        self.lock = Path(self.dir.name) / "watcher.lock"
        patch = mock.patch.object(cr, "WATCHER_LOCK", self.lock)
        patch.start(); self.addCleanup(patch.stop)
        self.previous = cr._LEASE_STATE
        cr._LEASE_STATE = {}
        self.addCleanup(lambda: setattr(cr, "_LEASE_STATE", self.previous))

    def drive(self, games, run_game, polls=2):
        remaining = {"n": polls}

        def sleep(_seconds):
            remaining["n"] -= 1
            if remaining["n"] <= 0:
                raise _Stop

        with mock.patch.object(cr, "list_games", return_value=games), \
                mock.patch.object(cr, "run_game", run_game), \
                mock.patch.object(cr, "code_revision", return_value="test"), \
                mock.patch.object(cr, "warm_model_connection", return_value=True), \
                mock.patch.object(cr, "warm_api_connection", return_value=True), \
                mock.patch.object(cr.time, "sleep", sleep):
            with self.assertRaises(_Stop):
                cr.watch(do_submit=False, poll_seconds=0.0)

    def run_with_clock(self, values, poll_seconds, polls=3):
        remaining = {"n": polls}

        def sleep(_seconds):
            remaining["n"] -= 1
            if remaining["n"] <= 0:
                raise _Stop

        shim = _TimeShim(values, sleep)
        with mock.patch.object(cr, "list_games", return_value=schedule(600.0)), \
                mock.patch.object(cr, "run_game"), \
                mock.patch.object(cr, "code_revision", return_value="test"), \
                mock.patch.object(cr, "warm_model_connection", return_value=True), \
                mock.patch.object(cr, "warm_api_connection", return_value=True), \
                mock.patch.object(cr, "time", shim):
            with self.assertLogs(level="INFO") as logs:
                with self.assertRaises(_Stop):
                    cr.watch(do_submit=False, poll_seconds=poll_seconds)
        return logs.output

    def test_detect_latency_is_handed_to_the_round(self) -> None:
        seen = {}

        def run_game(game_id, do_submit, started=None, landed=None, timing=None):
            seen["timing"] = timing

        self.drive(schedule(-30.0), run_game)

        self.assertIsNotNone(seen["timing"])
        self.assertAlmostEqual(seen["timing"].detect_latency_ms / 1000.0, 30.0, delta=2.0)
        self.assertEqual(seen["timing"].game_id, 1)

    def test_a_late_detection_is_warned_about_with_the_prior_poll(self) -> None:
        def run_game(game_id, do_submit, started=None, landed=None, timing=None):
            pass

        with self.assertLogs(level="WARNING") as logs:
            self.drive(schedule(-48.6), run_game, polls=3)
        self.assertTrue(any("detected 48." in line for line in logs.output), logs.output)

    def test_a_prompt_detection_is_not_warned_about(self) -> None:
        def run_game(game_id, do_submit, started=None, landed=None, timing=None):
            pass

        with self.assertLogs(level="INFO") as logs:
            self.drive(schedule(-0.5), run_game)
        self.assertFalse(any("detected" in line and "after it opened" in line
                             for line in logs.output))

    def test_a_stalled_loop_reports_where_it_stalled(self) -> None:
        # Six monotonic() calls per iteration (gap, work start/end, heartbeat
        # start/end, sleep start/end) plus one before the loop. Iteration two
        # jumps 100s with a normal sleep, so the time is unaccounted for.
        clock = [0.0,
                 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0,      # iteration 1
                 102.0, 102.0, 102.0, 102.0, 102.0, 102.0, 104.0,   # iteration 2
                 204.0, 204.0, 204.0, 204.0, 204.0, 204.0, 206.0]   # iteration 3
        output = self.run_with_clock(clock, poll_seconds=2.0)
        stalls = [line for line in output if "poll stalled" in line]
        self.assertTrue(stalls, output)
        self.assertIn("unaccounted=", stalls[0])
        self.assertIn("heartbeat=", stalls[0])
        self.assertIn("sleep=", stalls[0])

    def test_a_healthy_loop_is_never_warned_about(self) -> None:
        clock = [0.0,
                 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0,
                 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 4.0,
                 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 6.0]
        output = self.run_with_clock(clock, poll_seconds=2.0)
        self.assertFalse(any("poll stalled" in line for line in output), output)


class InstrumentationIsInertTests(unittest.TestCase):
    def test_no_pricing_or_budget_constant_moved(self) -> None:
        self.assertEqual(cr.CHARGE_FRACTION, 0.90)
        self.assertEqual(cr.LIMIT_FRACTION, 1.00)
        self.assertEqual(cr.MIN_CHARGE, 50.0)
        self.assertEqual(cr.REVIEW_RESCUE_CONFIDENCE, 0.60)
        self.assertEqual(cr.REVIEW_RESCUE_MIN_CONFIDENCE, 0.40)
        self.assertEqual(cr.REVIEW_IMPLIED_THRESHOLD, 200.0)
        self.assertEqual(cr.COVERAGE_REVIEW_MIN_REMAINING, 16.0)
        self.assertEqual(cr.COVERAGE_REVIEW_CAP, 20.0)
        self.assertEqual(cr.SUBMIT_RESERVE, 6.0)
        self.assertEqual(cr.PRELIM_CAP, 50.0)
        self.assertEqual(cr.WINDOW_SECONDS, 60.0)

    def test_timing_is_optional_so_every_existing_caller_is_unaffected(self) -> None:
        import inspect
        self.assertIs(inspect.signature(cr.run_game).parameters["timing"].default, None)


if __name__ == "__main__":
    unittest.main()
