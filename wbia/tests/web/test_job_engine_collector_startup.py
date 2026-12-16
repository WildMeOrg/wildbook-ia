# -*- coding: utf-8 -*-
"""The collector must survive a locked jobs.db at startup, and a dead or
not-yet-ready collector must not be reported as alive.

Regression tests for a production outage.  At container start the collector
subprocess died with::

    collector_loop -> JobStore(...) -> PRAGMA journal_mode=WAL
    sqlite3.OperationalError: database is locked

because startup recovery in the main process was working on the same
database.  Nothing restarts the collector, so for ten days every submitted
job was acknowledged and then never recorded, while the process status
endpoint kept reporting ``collector: True`` for the dead (zombie) process.
"""
import multiprocessing
import os
import sqlite3
import threading
import time

import pytest

from wbia.web import job_engine, job_store
from wbia.web.job_store import JobStore


def _rollback_mode_db(tmp_path):
    """A populated database that is NOT yet in WAL mode.

    Switching such a file to WAL while another connection holds a write
    lock fails immediately: SQLite does not wait for the busy timeout.
    """
    db_path = str(tmp_path / 'jobs.db')
    conn = sqlite3.connect(db_path)
    conn.execute('CREATE TABLE seed (x INTEGER)')
    conn.execute('INSERT INTO seed VALUES (1)')
    conn.commit()
    conn.close()
    return db_path


def _hold_write_lock(db_path):
    holder = sqlite3.connect(db_path, check_same_thread=False, isolation_level=None)
    holder.execute('BEGIN IMMEDIATE')
    return holder


def test_locked_database_fails_without_waiting(tmp_path):
    """Pin down the SQLite behaviour the retry exists for."""
    db_path = _rollback_mode_db(tmp_path)
    holder = _hold_write_lock(db_path)
    try:
        conn = sqlite3.connect(db_path, timeout=5)
        start = time.monotonic()
        with pytest.raises(sqlite3.OperationalError) as excinfo:
            conn.execute('PRAGMA journal_mode=WAL')
        conn.close()
        assert time.monotonic() - start < 2.0
        assert job_store._is_contention_error(excinfo.value)
    finally:
        holder.execute('ROLLBACK')
        holder.close()


def test_open_retries_until_lock_is_released(tmp_path):
    db_path = _rollback_mode_db(tmp_path)
    holder = _hold_write_lock(db_path)
    release = threading.Timer(0.5, lambda: holder.execute('COMMIT'))
    release.start()
    try:
        start = time.monotonic()
        store = JobStore(db_path, open_timeout=30)
        elapsed = time.monotonic() - start
    finally:
        release.join()
        holder.close()
    try:
        # It had to wait for the lock, and it ended up fully initialised
        assert elapsed >= 0.4
        assert store._conn.execute('PRAGMA journal_mode').fetchone()[0] == 'wal'
        store.ensure_job('job-1', 'received')
        assert store.get_status('job-1') == 'received'
    finally:
        store.close()


def test_open_gives_up_after_open_timeout(tmp_path):
    db_path = _rollback_mode_db(tmp_path)
    holder = _hold_write_lock(db_path)
    try:
        start = time.monotonic()
        with pytest.raises(sqlite3.OperationalError):
            JobStore(db_path, open_timeout=0.5)
        elapsed = time.monotonic() - start
        assert 0.4 <= elapsed < 5.0
    finally:
        holder.execute('ROLLBACK')
        holder.close()


def test_open_without_timeout_outlasts_the_default(tmp_path, monkeypatch):
    """open_timeout=None (the collector) keeps going where the default stops."""
    monkeypatch.setattr(job_store, 'DEFAULT_OPEN_TIMEOUT', 0.2)
    db_path = _rollback_mode_db(tmp_path)
    holder = _hold_write_lock(db_path)
    release = threading.Timer(1.0, lambda: holder.execute('COMMIT'))
    release.start()
    try:
        with pytest.raises(sqlite3.OperationalError):
            JobStore(db_path, open_timeout=job_store.DEFAULT_OPEN_TIMEOUT)
        store = JobStore(db_path, open_timeout=None)
        store.close()
    finally:
        release.join()
        holder.close()


def test_open_does_not_retry_other_errors(tmp_path, monkeypatch):
    def _no_sleep(seconds):
        raise AssertionError('retried an error that is not lock contention')

    monkeypatch.setattr(job_store.time, 'sleep', _no_sleep)
    missing_dir = str(tmp_path / 'does-not-exist' / 'jobs.db')
    with pytest.raises(sqlite3.OperationalError) as excinfo:
        JobStore(missing_dir, open_timeout=None)
    assert not job_store._is_contention_error(excinfo.value)


# ------------------------------------------------------------------
# Process liveness
# ------------------------------------------------------------------


def _sleep_forever():
    time.sleep(3600)


def _exit_now():
    pass


def _wait_until_exited_without_reaping(pid):
    os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT)


def _alive_as_seen_by_a_forked_non_parent(proc):
    """Evaluate _process_alive in a forked process, like a Gunicorn worker."""
    read_fd, write_fd = os.pipe()
    pid = os.fork()
    if pid == 0:
        try:
            os.write(write_fd, b'1' if job_engine._process_alive(proc) else b'0')
        finally:
            os._exit(0)
    os.close(write_fd)
    try:
        answer = os.read(read_fd, 1)
    finally:
        os.close(read_fd)
        os.waitpid(pid, 0)
    return answer == b'1'


def test_process_alive_for_running_process():
    proc = multiprocessing.Process(target=_sleep_forever)
    proc.start()
    try:
        assert job_engine._process_alive(proc) is True
        assert _alive_as_seen_by_a_forked_non_parent(proc) is True
    finally:
        proc.terminate()
        proc.join()


def test_process_alive_is_false_for_unreaped_dead_process():
    """A zombie still answers os.kill(pid, 0); it must be reported dead."""
    proc = multiprocessing.Process(target=_exit_now)
    proc.start()
    try:
        _wait_until_exited_without_reaping(proc.pid)
        # The old check: still "alive" because the pid has not been reaped
        os.kill(proc.pid, 0)
        assert job_engine._process_alive(proc) is False
        assert _alive_as_seen_by_a_forked_non_parent(proc) is False
    finally:
        proc.join()


def test_process_alive_for_missing_or_unstarted_process():
    assert job_engine._process_alive(None) is False
    assert job_engine._process_alive(multiprocessing.Process(target=_exit_now)) is False


def test_collector_not_reported_alive_until_ready():
    backend = object.__new__(job_engine.JobBackend)
    backend.spawn_queue = False
    backend.spawn_engine = False
    backend.engine_procs = None
    backend.engine_queue_proc = None
    backend.collect_queue_proc = None
    backend.spawn_collector = True
    backend.collect_ready = multiprocessing.Event()
    backend.collect_proc = multiprocessing.Process(target=_sleep_forever)
    backend.collect_proc.start()
    try:
        assert backend.get_process_alive_status() == {'collector': False}
        backend.collect_ready.set()
        assert backend.get_process_alive_status() == {'collector': True}
    finally:
        backend.collect_proc.terminate()
        backend.collect_proc.join()
    # Ready but dead is still dead
    assert backend.get_process_alive_status() == {'collector': False}
