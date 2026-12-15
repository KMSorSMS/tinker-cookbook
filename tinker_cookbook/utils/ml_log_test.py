import logging
import shlex
import sys
import threading
import time
from unittest.mock import patch

import pytest

from .ml_log import _AsyncFileHandler, configure_logging_module


@pytest.fixture(autouse=True)
def _restore_root_handlers():
    root = logging.getLogger()
    orig_handlers = list(root.handlers)
    orig_level = root.level
    try:
        yield
    finally:
        for handler in root.handlers[:]:
            root.removeHandler(handler)
            if handler not in orig_handlers:
                handler.close()
        for handler in orig_handlers:
            if handler not in root.handlers:
                root.addHandler(handler)
        root.setLevel(orig_level)


def _flush_root_handlers() -> None:
    for handler in logging.getLogger().handlers:
        handler.flush()


def _get_async_handler() -> _AsyncFileHandler:
    handlers = [h for h in logging.getLogger().handlers if isinstance(h, _AsyncFileHandler)]
    assert len(handlers) == 1
    return handlers[0]


def test_configure_logging_module_logs_invocation_and_appends(tmp_path):
    log_path = tmp_path / "logs.log"

    argv_first = ["python", "train.py", "--log-path", str(tmp_path), "--run-name", "first run"]
    with patch.object(sys, "argv", argv_first):
        root_logger = configure_logging_module(str(log_path))
        root_logger.info("first message")
        _flush_root_handlers()

    first_contents = log_path.read_text()
    first_invocation = shlex.join(argv_first)
    assert f"Command line invocation: {first_invocation}" in first_contents
    assert "first message" in first_contents
    assert first_contents.index(first_invocation) < first_contents.index("first message")

    argv_second = ["python", "train.py", "--resume", "--run-name", "second run"]
    with patch.object(sys, "argv", argv_second):
        root_logger = configure_logging_module(str(log_path))
        root_logger.info("second message")
        _flush_root_handlers()

    final_contents = log_path.read_text()
    second_invocation = shlex.join(argv_second)
    assert "first message" in final_contents
    assert "second message" in final_contents
    assert f"Command line invocation: {second_invocation}" in final_contents
    assert final_contents.count("Command line invocation:") == 2
    assert final_contents.index("first message") < final_contents.index(second_invocation)
    assert final_contents.index(second_invocation) < final_contents.index("second message")


def test_async_file_handler_nonblocking_close_drains_and_stops_thread(tmp_path):
    log_path = tmp_path / "logs.log"
    orig_emit = logging.FileHandler.emit

    def slow_emit(self, record):
        time.sleep(0.15)
        return orig_emit(self, record)

    with patch.object(logging.FileHandler, "emit", slow_emit):
        root_logger = configure_logging_module(str(log_path))
        ah = _get_async_handler()
        worker = ah._thread
        assert worker is not None and worker.is_alive()

        t0 = time.monotonic()
        root_logger.info("fast %s", "caller")
        try:
            raise ValueError("sample-boom")
        except ValueError:
            root_logger.exception("caught error")
        emit_elapsed = time.monotonic() - t0
        assert emit_elapsed < 0.1, f"logger.info blocked caller thread for {emit_elapsed:.3f}s"

        # close() without a preceding flush() must still drain all queued records and stop the thread.
        ah.close()
        assert not worker.is_alive()

    # Idempotent close, plus emit/flush after close must be silent no-ops without deadlocking.
    ah.close()
    root_logger.info("after close")
    ah.flush()

    contents = log_path.read_text()
    assert "[INFO] fast caller" in contents
    assert "[ERROR] caught error" in contents
    assert "ValueError: sample-boom" in contents
    assert "after close" not in contents
    assert contents.count("fast caller") == 1


def test_async_file_handler_concurrent_close_waits_for_drain(tmp_path):
    log_path = tmp_path / "logs.log"
    entered = threading.Event()
    gate = threading.Event()
    orig_emit = logging.FileHandler.emit

    def gated_emit(self, record):
        if "slow-last" in record.getMessage():
            entered.set()
            gate.wait(timeout=5.0)
        return orig_emit(self, record)

    with patch.object(logging.FileHandler, "emit", gated_emit):
        root_logger = configure_logging_module(str(log_path))
        ah = _get_async_handler()
        root_logger.info("slow-last")
        assert entered.wait(timeout=2.0)

        errors: list[BaseException] = []
        done_times: list[float] = []
        barrier = threading.Barrier(4)

        def closer():
            try:
                barrier.wait(timeout=2.0)
                ah.close()
                # Every concurrent closer must see the worker fully finished before returning.
                assert ah._thread is not None and not ah._thread.is_alive()
                done_times.append(time.monotonic())
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=closer) for _ in range(4)]
        for t in threads:
            t.start()
        time.sleep(0.05)
        release_t = time.monotonic()
        gate.set()
        for t in threads:
            t.join(timeout=5.0)
        assert errors == []
        assert len(done_times) == 4
        assert all(t >= release_t for t in done_times)


def test_async_file_handler_bounded_saturation_preserves_drop_warning_on_close(tmp_path, capsys):
    log_path = tmp_path / "logs.log"
    entered = threading.Event()
    gate = threading.Event()
    orig_emit = logging.FileHandler.emit

    def blocked_emit(self, record):
        entered.set()
        gate.wait(timeout=5.0)
        return orig_emit(self, record)

    fh = logging.FileHandler(str(log_path), mode="a", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(name)s:%(lineno)d [%(levelname)s] %(message)s"))
    with patch.object(logging.FileHandler, "emit", blocked_emit):
        ah = _AsyncFileHandler(fh, maxsize=3)
        ah.handle(logging.LogRecord("sat", logging.INFO, __file__, 1, "msg-0", (), None))
        assert entered.wait(timeout=2.0)
        # Synchronously fill the queue to maxsize=3 and drop the remaining 11 records.
        for i in range(1, 15):
            ah.handle(logging.LogRecord("sat", logging.INFO, __file__, 1, "msg-%d", (i,), None))
        assert capsys.readouterr().err == ""
        assert ah._dropped == 11
        threading.Timer(0.05, gate.set).start()
        ah.close()

    contents = log_path.read_text()
    assert "msg-0" in contents
    assert "Dropped 11 log records" in contents


def test_async_file_handler_stalled_flush_and_close_never_deadlock(tmp_path):
    """Regression for Repro 1: maxsize=1 stalled >0.5s with concurrent flush() + close()."""
    log_path = tmp_path / "logs.log"
    entered = threading.Event()
    gate = threading.Event()
    orig_emit = logging.FileHandler.emit

    def stalled_emit(self, record):
        entered.set()
        gate.wait(timeout=5.0)
        return orig_emit(self, record)

    fh = logging.FileHandler(str(log_path), mode="a", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(message)s"))
    with patch.object(logging.FileHandler, "emit", stalled_emit):
        ah = _AsyncFileHandler(fh, maxsize=1)
        ah.handle(logging.LogRecord("r1", logging.INFO, __file__, 1, "in-flight", (), None))
        assert entered.wait(timeout=2.0)

        flush_t = threading.Thread(target=ah.flush)
        close_t = threading.Thread(target=ah.close)
        flush_t.start()
        time.sleep(0.05)
        close_t.start()
        # Hold stall longer than 0.6s, then release.
        time.sleep(0.65)
        gate.set()
        flush_t.join(timeout=3.0)
        close_t.join(timeout=3.0)
        assert not flush_t.is_alive()
        assert not close_t.is_alive()
        assert ah._thread is not None and not ah._thread.is_alive()


def test_async_file_handler_set_formatter_delegates_without_double_prefix(tmp_path):
    log_path = tmp_path / "logs.log"
    root_logger = configure_logging_module(str(log_path))
    ah = _get_async_handler()
    ah.setFormatter(logging.Formatter("CUSTOM [%(levelname)s] %(message)s"))
    root_logger.info("hello-fmt")
    _flush_root_handlers()
    lines = [line for line in log_path.read_text().splitlines() if "hello-fmt" in line]
    assert lines == ["CUSTOM [INFO] hello-fmt"]


def test_async_file_handler_survives_emit_oserror_and_flush_does_not_hang(tmp_path):
    log_path = tmp_path / "logs.log"
    orig_emit = logging.FileHandler.emit
    calls = {"n": 0}

    def flaky_emit(self, record):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("transient NFS EIO")
        return orig_emit(self, record)

    with patch.object(logging.FileHandler, "emit", flaky_emit):
        root_logger = configure_logging_module(str(log_path))
        root_logger.info("will-fail")
        root_logger.info("after-error")
        _flush_root_handlers()
        ah = _get_async_handler()
        assert ah._thread is not None and ah._thread.is_alive()

    contents = log_path.read_text()
    assert "after-error" in contents
