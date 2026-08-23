"""The watcher must outlive every ordinary fault, and never run twice.

Games 49-58 were lost because the watch loop stopped and nothing noticed, so
these tests are about survival and about the one thing that is worse than a dead
watcher: two live ones. Nothing here touches the real lease, the real logs
directory, or any network.
"""

from __future__ import annotations

import json
import os
import socket
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import claim_runner as cr


_REAL_CONNECT = socket.socket.connect
_REAL_GETADDRINFO = socket.getaddrinfo


def _no_network(*args, **kwargs):
    raise AssertionError("a watcher-reliability test attempted real network I/O")


def setUpModule() -> None:
    socket.socket.connect = _no_network
    socket.getaddrinfo = _no_network


def tearDownModule() -> None:
    socket.socket.connect = _REAL_CONNECT
    socket.getaddrinfo = _REAL_GETADDRINFO


class _StopWatch(Exception):
    """Ends the otherwise infinite watch loop at a controlled iteration."""


def schedule(*offsets: float) -> list[dict]:
    """A schedule whose game N starts ``offsets[N]`` seconds from now."""
    now = datetime.now(timezone.utc)
    return [
        {"id": index + 1, "start_time": (now + timedelta(seconds=offset)).isoformat()}
        for index, offset in enumerate(offsets)
    ]


class LeaseIsolationMixin:
    """Every lease test runs against its own throwaway lock file."""

    def setUp(self) -> None:
        super().setUp()
        self._directory = tempfile.TemporaryDirectory()
        self.lock = Path(self._directory.name) / "watcher.lock"
        self._lock_patch = mock.patch.object(cr, "WATCHER_LOCK", self.lock)
        self._lock_patch.start()
        self._previous_state = cr._LEASE_STATE
        cr._LEASE_STATE = {}
        self.addCleanup(self._restore)

    def _restore(self) -> None:
        cr._LEASE_STATE = self._previous_state
        self._lock_patch.stop()
        self._directory.cleanup()

    def write_lock(self, **fields) -> None:
        self.lock.write_text(json.dumps(fields, indent=2), encoding="utf-8")

    def read_lock(self) -> dict:
        return json.loads(self.lock.read_text(encoding="utf-8"))


class NoLiveWatcherIsTouchedTests(LeaseIsolationMixin, unittest.TestCase):
    """The suite must be incapable of disturbing a watcher that is running."""

    def test_the_repository_lease_path_is_never_written(self) -> None:
        repository_lock = cr.LOGS / "watcher.lock"
        self.assertNotEqual(self.lock, repository_lock)

        replaced: list[tuple[str, str]] = []
        unlinked: list[str] = []
        real_replace, real_unlink = os.replace, Path.unlink

        def record_replace(source, target, *args, **kwargs):
            replaced.append((str(source), str(target)))
            return real_replace(source, target, *args, **kwargs)

        def record_unlink(self_path, *args, **kwargs):
            unlinked.append(str(self_path))
            return real_unlink(self_path, *args, **kwargs)

        with mock.patch.object(os, "replace", record_replace), \
                mock.patch.object(Path, "unlink", record_unlink):
            cr.acquire_watcher_lease()
            cr.touch_watcher_lease(current_game=7)
            cr.touch_watcher_lease(current_game=None)
            cr.release_watcher_lease()

        self.assertTrue(replaced, "the lease was never published")
        for source, target in replaced:
            self.assertTrue(target.startswith(self._directory.name), target)
            self.assertTrue(source.startswith(self._directory.name), source)
        for path in unlinked:
            self.assertTrue(path.startswith(self._directory.name), path)
        self.assertNotIn(str(repository_lock), [t for _, t in replaced])
        self.assertNotIn(str(repository_lock), unlinked)

    def test_no_real_api_is_reachable_from_this_module(self) -> None:
        with self.assertRaises(AssertionError):
            socket.getaddrinfo("c2f.public.quantco.cloud", 443)
        with self.assertRaises(AssertionError):
            socket.socket().connect(("api.openai.com", 443))


class LeaseSafetyTests(LeaseIsolationMixin, unittest.TestCase):
    def test_a_dead_owner_lease_is_taken_over(self) -> None:
        # Existing behaviour, and the reason the 01:02 restart worked at all.
        self.write_lock(pid=self._dead_pid(), revision="old", started="2026-08-22T21:22:16+00:00")

        cr.acquire_watcher_lease()

        self.assertEqual(self.read_lock()["pid"], os.getpid())

    def test_a_live_owner_with_a_fresh_heartbeat_is_never_displaced(self) -> None:
        fresh = datetime.now(timezone.utc).isoformat()
        self.write_lock(pid=os.getppid(), revision="r", started=fresh, heartbeat=fresh,
                        current_game=None)

        with self.assertRaises(RuntimeError) as caught:
            cr.acquire_watcher_lease()

        self.assertIn("already running", str(caught.exception))
        self.assertEqual(self.read_lock()["pid"], os.getppid())

    def test_a_live_owner_with_a_stale_heartbeat_is_reported_but_never_displaced(self) -> None:
        stale = (datetime.now(timezone.utc)
                 - timedelta(seconds=cr.STALE_HEARTBEAT_SECONDS + 60)).isoformat()
        self.write_lock(pid=os.getppid(), revision="r", started=stale, heartbeat=stale,
                        current_game=3)

        with self.assertRaises(RuntimeError) as caught:
            cr.acquire_watcher_lease()

        message = str(caught.exception)
        self.assertIn("UNHEALTHY", message)
        self.assertIn("already running", message)
        # No automatic takeover: terminating another process is not a capability
        # this version has, so the seat stays with its live owner.
        self.assertEqual(self.read_lock()["pid"], os.getppid())

    def test_a_live_owner_from_a_pre_heartbeat_build_is_never_displaced(self) -> None:
        self.write_lock(pid=os.getppid(), revision="67ebe80+dirty",
                        started="2026-08-22T21:22:16+00:00")

        with self.assertRaises(RuntimeError) as caught:
            cr.acquire_watcher_lease()

        self.assertIn("no heartbeat recorded", str(caught.exception))

    def test_an_unreadable_lease_cannot_authorise_a_second_watcher(self) -> None:
        for corruption in ('{"pid": 4213, "revi', "", "not json at all", "[]",
                           '{"pid": 0}', '{"pid": "many"}', '{"revision": "x"}'):
            with self.subTest(corruption=corruption[:20]):
                self.lock.write_text(corruption, encoding="utf-8")

                with self.assertRaises(RuntimeError) as caught:
                    cr.acquire_watcher_lease()

                self.assertIn("no readable owner", str(caught.exception))
                # The refusal must not have overwritten the evidence.
                self.assertEqual(self.lock.read_text(encoding="utf-8"), corruption)

    def test_a_truncated_write_can_never_be_observed(self) -> None:
        cr.acquire_watcher_lease()
        original = self.lock.read_text(encoding="utf-8")

        def fail_midway(state):
            temporary = self.lock.with_name(f"{self.lock.name}.{os.getpid()}.tmp")
            temporary.write_text('{"pid": 1, "rev', encoding="utf-8")
            raise OSError("disk full")

        with mock.patch.object(cr, "_write_lease", fail_midway):
            self.assertFalse(cr.touch_watcher_lease(current_game=1))

        # A reader still sees the last complete lease, never a partial one.
        self.assertEqual(self.lock.read_text(encoding="utf-8"), original)
        self.assertEqual(cr.read_lease()[0], "held")

    def test_the_temporary_file_is_removed_when_publishing_fails(self) -> None:
        cr._LEASE_STATE = {"pid": os.getpid(), "revision": "r", "started": "s",
                           "heartbeat": "s", "current_game": None}
        with mock.patch.object(os, "replace", side_effect=OSError("boom")):
            self.assertFalse(cr.touch_watcher_lease())
        leftovers = list(Path(self._directory.name).glob("*.tmp"))
        self.assertEqual(leftovers, [])

    def test_only_our_own_lease_is_released(self) -> None:
        self.write_lock(pid=os.getppid(), revision="r", started="s", heartbeat="s",
                        current_game=None)
        cr._LEASE_STATE = {"pid": os.getpid()}

        cr.release_watcher_lease()

        self.assertTrue(self.lock.exists())

    @staticmethod
    def _dead_pid() -> int:
        for candidate in range(400000, 401000):
            if not cr._process_alive(candidate):
                return candidate
        raise unittest.SkipTest("could not find an unused pid")


class HeartbeatTests(LeaseIsolationMixin, unittest.TestCase):
    def test_the_heartbeat_preserves_pid_revision_and_the_original_start(self) -> None:
        cr.acquire_watcher_lease()
        acquired = self.read_lock()

        cr.touch_watcher_lease(current_game=12)
        first = self.read_lock()
        cr.touch_watcher_lease(current_game=None)
        second = self.read_lock()

        for record in (first, second):
            self.assertEqual(record["pid"], acquired["pid"])
            self.assertEqual(record["revision"], acquired["revision"])
            self.assertEqual(record["started"], acquired["started"],
                             "the heartbeat must never rewrite the start time")
        self.assertGreaterEqual(second["heartbeat"], first["heartbeat"])
        self.assertEqual(set(second), {"pid", "revision", "started", "heartbeat", "current_game"})

    def test_current_game_is_set_while_processing_and_cleared_afterwards(self) -> None:
        cr.acquire_watcher_lease()
        self.assertIsNone(self.read_lock()["current_game"])

        cr.touch_watcher_lease(current_game=41)
        self.assertEqual(self.read_lock()["current_game"], 41)

        cr.touch_watcher_lease(current_game=None)
        self.assertIsNone(self.read_lock()["current_game"])

    def test_a_heartbeat_without_a_lease_invents_no_owner(self) -> None:
        self.assertFalse(cr.touch_watcher_lease(current_game=1))
        self.assertFalse(self.lock.exists())

    def test_heartbeat_age_reads_missing_and_malformed_stamps_safely(self) -> None:
        self.assertIsNone(cr.heartbeat_age({}))
        self.assertIsNone(cr.heartbeat_age({"heartbeat": None}))
        self.assertIsNone(cr.heartbeat_age({"heartbeat": "yesterday"}))
        recent = datetime.now(timezone.utc).isoformat()
        self.assertLess(cr.heartbeat_age({"heartbeat": recent}), 5.0)


class LeaseReportTests(LeaseIsolationMixin, unittest.TestCase):
    def test_an_absent_lease_reports_not_running(self) -> None:
        healthy, lines = cr.lease_report()
        self.assertFalse(healthy)
        self.assertIn("NOT RUNNING", "\n".join(lines))

    def test_a_fresh_lease_reports_healthy(self) -> None:
        cr.acquire_watcher_lease()
        healthy, lines = cr.lease_report()
        self.assertTrue(healthy)
        self.assertIn("HEALTHY", "\n".join(lines))

    def test_a_stale_but_live_lease_reports_unhealthy_without_acting(self) -> None:
        stale = (datetime.now(timezone.utc)
                 - timedelta(seconds=cr.STALE_HEARTBEAT_SECONDS + 1)).isoformat()
        self.write_lock(pid=os.getpid(), revision="r", started=stale, heartbeat=stale,
                        current_game=9)

        healthy, lines = cr.lease_report()

        self.assertFalse(healthy)
        report = "\n".join(lines)
        self.assertIn("UNHEALTHY", report)
        self.assertIn("No automatic takeover", report)

    def test_an_unreadable_lease_reports_unknown(self) -> None:
        self.lock.write_text("{oops", encoding="utf-8")
        healthy, lines = cr.lease_report()
        self.assertFalse(healthy)
        self.assertIn("UNKNOWN", "\n".join(lines))

    def test_the_status_command_exits_nonzero_when_unhealthy(self) -> None:
        with mock.patch.object(cr, "setup_logging"), \
                mock.patch.object(cr, "lease_report", return_value=(False, ["x"])), \
                mock.patch.object(sys, "argv", ["claim_runner.py", "watch", "--status"]):
            with self.assertRaises(SystemExit) as caught:
                cr.main()
        self.assertEqual(caught.exception.code, 1)

    def test_the_status_command_never_starts_a_watcher(self) -> None:
        with mock.patch.object(cr, "setup_logging"), \
                mock.patch.object(cr, "watch") as started, \
                mock.patch.object(cr, "lease_report", return_value=(True, ["ok"])), \
                mock.patch.object(sys, "argv", ["claim_runner.py", "watch", "--status"]):
            with self.assertRaises(SystemExit) as caught:
                cr.main()
        self.assertEqual(caught.exception.code, 0)
        started.assert_not_called()


class RevisionTests(unittest.TestCase):
    def test_a_failing_git_still_identifies_the_pricing_code(self) -> None:
        with mock.patch("subprocess.run", side_effect=OSError("no git here")):
            revision = cr.code_revision()

        self.assertNotEqual(revision, "unknown")
        self.assertTrue(revision.startswith("sha256:"), revision)

    def test_the_fingerprint_is_stable_and_covers_the_pricing_modules(self) -> None:
        self.assertEqual(cr._source_fingerprint(), cr._source_fingerprint())
        self.assertIn("live_pricing.py", cr.REVISION_FILES)
        self.assertIn("optimizer.py", cr.REVISION_FILES)


class KeyFetchTests(unittest.TestCase):
    """Game 44 forfeited a whole round to a resolver outage in 1.5 seconds."""

    def _session(self, failures: int, recorder: list | None = None):
        calls = {"n": 0}

        class Response:
            ok = True

            @staticmethod
            def json():
                return {"decryption_key": "k"}

        class Session:
            def __enter__(self_inner):
                return self_inner

            def __exit__(self_inner, *exc):
                return False

            def get(self_inner, url, timeout=None):
                calls["n"] += 1
                if recorder is not None:
                    recorder.append(timeout)
                if calls["n"] <= failures:
                    raise OSError("nodename nor servname provided, or not known")
                return Response()

        return Session, calls

    def test_a_resolver_outage_is_survived_across_the_expanded_budget(self) -> None:
        Session, calls = self._session(failures=5)
        with mock.patch.object(cr, "api_session", Session), \
                mock.patch.object(cr.time, "sleep"):
            key = cr.get_key(44, deadline=lambda: 40.0)
        self.assertEqual(key, "k")
        self.assertEqual(calls["n"], 6)

    def test_the_old_three_attempt_budget_would_not_have_recovered_it(self) -> None:
        self.assertGreater(cr.KEY_FETCH_ATTEMPTS, 3)

    def test_attempts_stop_as_soon_as_the_round_deadline_is_gone(self) -> None:
        Session, calls = self._session(failures=99)
        with mock.patch.object(cr, "api_session", Session), \
                mock.patch.object(cr.time, "sleep"):
            # No attempt ever ran, so there is no transport error to re-raise.
            with self.assertRaises(RuntimeError):
                cr.get_key(44, deadline=lambda: 0.0)
        self.assertEqual(calls["n"], 0, "no attempt may start after the window closes")

    def test_the_socket_timeout_is_clamped_by_the_remaining_window(self) -> None:
        timeouts: list = []
        Session, _ = self._session(failures=0, recorder=timeouts)
        with mock.patch.object(cr, "api_session", Session):
            cr.get_key(44, deadline=lambda: 2.0)
        self.assertEqual(timeouts, [2.0])

    def test_backoff_is_capped_and_never_sleeps_past_the_deadline(self) -> None:
        slept: list[float] = []
        attempts = {"n": 0}

        def failing():
            attempts["n"] += 1
            raise OSError("connection refused")

        with mock.patch.object(cr.time, "sleep", slept.append):
            with self.assertRaises(OSError):
                cr.with_retries(failing, attempts=8, delay=0.4, max_delay=1.5,
                                deadline=lambda: 30.0, description="test")
        self.assertEqual(attempts["n"], 8)
        self.assertTrue(all(pause <= 1.5 for pause in slept), slept)

        slept.clear()
        with mock.patch.object(cr.time, "sleep", slept.append):
            with self.assertRaises(OSError):
                cr.with_retries(failing, attempts=3, delay=5.0,
                                deadline=lambda: 0.25, description="test")
        self.assertTrue(all(pause <= 0.25 for pause in slept), slept)


class RoundRetryTests(unittest.TestCase):
    def test_a_round_is_retried_while_the_window_can_still_carry_one(self) -> None:
        self.assertTrue(cr.should_retry_round(1.0, None))
        self.assertTrue(cr.should_retry_round(45.0, None))
        self.assertTrue(cr.should_retry_round(45.0, "insurance"))

    def test_a_round_is_abandoned_once_the_window_cannot_carry_one(self) -> None:
        self.assertFalse(cr.should_retry_round(56.0, None))
        self.assertFalse(cr.should_retry_round(cr.WINDOW_SECONDS, None))

    def test_a_landed_preliminary_is_never_risked_by_another_attempt(self) -> None:
        for stage in ("prelim", "coverage_review", "valuation_review", "refined"):
            with self.subTest(stage=stage):
                self.assertFalse(cr.should_retry_round(5.0, stage))

    def test_a_retry_submitter_refuses_to_downgrade_what_already_landed(self) -> None:
        landed = {7: "prelim"}
        submitter = cr.RoundSubmitter(7, [1], do_submit=True, elapsed=lambda: 1.0,
                                      landed=landed)

        self.assertEqual(submitter.best_stage, "prelim")
        self.assertTrue(submitter.landed)
        with mock.patch.object(cr, "submit") as sent:
            published = submitter.publish(
                "insurance", [{"index": 1, "charge_price": 50.0, "acceptance_limit": 0.0}]
            )
        self.assertFalse(published)
        sent.assert_not_called()

    def test_a_submitter_without_a_registry_behaves_exactly_as_before(self) -> None:
        submitter = cr.RoundSubmitter(7, [1], do_submit=True, elapsed=lambda: 1.0)
        self.assertIsNone(submitter.best_stage)
        self.assertFalse(submitter.landed)


class WatchLoopSurvivalTests(LeaseIsolationMixin, unittest.TestCase):
    """No ordinary fault may end the season; deliberate signals still must."""

    def drive(self, games, run_game, polls=3):
        """Run the watch loop for ``polls`` iterations against a fake schedule."""
        remaining = {"n": polls}

        def sleep(_seconds):
            remaining["n"] -= 1
            if remaining["n"] <= 0:
                raise _StopWatch

        with mock.patch.object(cr, "list_games", return_value=games), \
                mock.patch.object(cr, "run_game", run_game), \
                mock.patch.object(cr, "warm_model_connection", return_value=True), \
                mock.patch.object(cr, "warm_api_connection", return_value=True), \
                mock.patch.object(cr.time, "sleep", sleep):
            with self.assertRaises(_StopWatch):
                cr.watch(do_submit=False, poll_seconds=0.0)

    def test_an_ordinary_round_failure_does_not_end_the_loop(self) -> None:
        calls: list[int] = []

        def run_game(game_id, do_submit, started=None, landed=None, **_):
            calls.append(game_id)
            raise ValueError("something went wrong inside the round")

        self.drive(schedule(-1.0), run_game, polls=3)

        # Re-queued each poll because the window is still open and nothing landed.
        self.assertGreaterEqual(len(calls), 2)

    def test_a_data_fault_in_one_row_does_not_hide_the_other_games(self) -> None:
        calls: list[int] = []

        def run_game(game_id, do_submit, started=None, landed=None, **_):
            calls.append(game_id)

        games = schedule(-1.0, -1.0)
        games[0]["start_time"] = "not-a-timestamp"

        self.drive(games, run_game, polls=2)

        self.assertEqual(calls, [2])

    def test_a_missing_start_time_is_skipped_rather_than_fatal(self) -> None:
        calls: list[int] = []

        def run_game(game_id, do_submit, started=None, landed=None, **_):
            calls.append(game_id)

        games = schedule(-1.0, -1.0)
        del games[0]["start_time"]

        self.drive(games, run_game, polls=2)

        self.assertEqual(calls, [2])

    def test_a_schedule_fetch_failure_is_retried_rather_than_fatal(self) -> None:
        attempts = {"n": 0}

        def list_games():
            attempts["n"] += 1
            raise OSError("resolver down")

        remaining = {"n": 3}

        def sleep(_seconds):
            remaining["n"] -= 1
            if remaining["n"] <= 0:
                raise _StopWatch

        with mock.patch.object(cr, "list_games", list_games), \
                mock.patch.object(cr, "warm_model_connection", return_value=True), \
                mock.patch.object(cr, "warm_api_connection", return_value=True), \
                mock.patch.object(cr.time, "sleep", sleep):
            with self.assertRaises(_StopWatch):
                cr.watch(do_submit=False, poll_seconds=0.0)

        self.assertGreaterEqual(attempts["n"], 2)

    def test_memory_and_recursion_errors_are_ordinary_faults(self) -> None:
        for failure in (MemoryError, RecursionError, RuntimeError, KeyError):
            with self.subTest(failure=failure.__name__):
                calls: list[int] = []

                def run_game(game_id, do_submit, started=None, landed=None, exc=failure, **_):
                    calls.append(game_id)
                    raise exc("fault")

                self.drive(schedule(-1.0), run_game, polls=2)
                self.assertTrue(calls)

    def test_keyboard_interrupt_still_stops_the_watcher(self) -> None:
        def run_game(game_id, do_submit, started=None, landed=None, **_):
            raise KeyboardInterrupt

        with mock.patch.object(cr, "list_games", return_value=schedule(-1.0)), \
                mock.patch.object(cr, "run_game", run_game), \
                mock.patch.object(cr, "warm_model_connection", return_value=True), \
                mock.patch.object(cr, "warm_api_connection", return_value=True), \
                mock.patch.object(cr.time, "sleep"):
            with self.assertRaises(KeyboardInterrupt):
                cr.watch(do_submit=False, poll_seconds=0.0)

    def test_system_exit_still_stops_the_watcher(self) -> None:
        def run_game(game_id, do_submit, started=None, landed=None, **_):
            raise SystemExit(3)

        with mock.patch.object(cr, "list_games", return_value=schedule(-1.0)), \
                mock.patch.object(cr, "run_game", run_game), \
                mock.patch.object(cr, "warm_model_connection", return_value=True), \
                mock.patch.object(cr, "warm_api_connection", return_value=True), \
                mock.patch.object(cr.time, "sleep"):
            with self.assertRaises(SystemExit):
                cr.watch(do_submit=False, poll_seconds=0.0)

    def test_a_landed_preliminary_is_not_re_entered_after_a_later_failure(self) -> None:
        calls: list[int] = []

        def run_game(game_id, do_submit, started=None, landed=None, **_):
            calls.append(game_id)
            landed[game_id] = "prelim"          # the payload really did land
            raise RuntimeError("the exclusion plan blew up afterwards")

        self.drive(schedule(-1.0), run_game, polls=4)

        self.assertEqual(calls, [1], "a landed preliminary must never be re-attempted")

    def test_the_loop_heartbeats_and_leaves_no_game_pinned(self) -> None:
        def run_game(game_id, do_submit, started=None, landed=None, **_):
            self.assertEqual(self.read_lock()["current_game"], game_id)

        self.drive(schedule(-1.0), run_game, polls=2)

        record = self.read_lock()
        self.assertEqual(record["pid"], os.getpid())
        self.assertIsNone(record["current_game"])
        self.assertLess(cr.heartbeat_age(record), 30.0)

    def test_the_heartbeat_advances_across_polls(self) -> None:
        stamps: list[str] = []

        def run_game(game_id, do_submit, started=None, landed=None, **_):
            pass

        remaining = {"n": 4}

        def sleep(_seconds):
            stamps.append(self.read_lock()["heartbeat"])
            remaining["n"] -= 1
            if remaining["n"] <= 0:
                raise _StopWatch

        with mock.patch.object(cr, "list_games", return_value=schedule(600.0)), \
                mock.patch.object(cr, "run_game", run_game), \
                mock.patch.object(cr, "warm_model_connection", return_value=True), \
                mock.patch.object(cr, "warm_api_connection", return_value=True), \
                mock.patch.object(cr.time, "sleep", sleep):
            with self.assertRaises(_StopWatch):
                cr.watch(do_submit=False, poll_seconds=0.0)

        self.assertGreaterEqual(len(stamps), 3)
        self.assertEqual(stamps, sorted(stamps))
        self.assertGreater(len(set(stamps)), 1, "the heartbeat never advanced")

    def test_the_quantco_host_is_warmed_before_the_window_opens(self) -> None:
        warmed: list[str] = []

        with mock.patch.object(cr, "list_games", return_value=schedule(40.0)), \
                mock.patch.object(cr, "run_game"), \
                mock.patch.object(cr, "warm_api_connection",
                                  side_effect=lambda: warmed.append("api") or True), \
                mock.patch.object(cr, "warm_model_connection",
                                  side_effect=lambda: warmed.append("model") or True), \
                mock.patch.object(cr.time, "sleep", side_effect=_StopWatch):
            with self.assertRaises(_StopWatch):
                cr.watch(do_submit=False, poll_seconds=0.0)

        self.assertEqual(warmed, ["api", "model"])

    def test_pricing_constants_are_untouched_by_this_patch(self) -> None:
        self.assertEqual(cr.CHARGE_FRACTION, 0.90)
        self.assertEqual(cr.LIMIT_FRACTION, 1.00)
        self.assertEqual(cr.MIN_CHARGE, 50.0)
        self.assertEqual(cr.REVIEW_RESCUE_CONFIDENCE, 0.60)


if __name__ == "__main__":
    unittest.main()
