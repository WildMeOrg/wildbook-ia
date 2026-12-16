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
import select
import signal
import sqlite3
import time

import pytest

from wbia.web import job_engine, job_store
from wbia.web.job_store import JobStore

WAIT = 60  # generous bound so a broken test fails instead of hanging CI


class _FakeClock(object):
    """Stands in for the ``time`` module inside job_store: no real waiting."""

    def __init__(self):
        self.now = 1000.0
        self.sleeps = []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        assert len(self.sleeps) < 10000, 'retry loop is not terminating'
        self.now += seconds


def _locked():
    return sqlite3.OperationalError('database is locked')


# ------------------------------------------------------------------
# JobStore: opening a locked database
# ------------------------------------------------------------------


def test_contention_errors_are_recognised():
    assert job_store._is_contention_error(_locked())
    assert job_store._is_contention_error(
        sqlite3.OperationalError('database table is locked: jobs')
    )
    assert job_store._is_contention_error(
        sqlite3.OperationalError('database schema is locked: main')
    )
    # Mentions the words, but is not lock contention: must never be retried
    assert not job_store._is_contention_error(
        sqlite3.OperationalError('no such collation sequence: busy')
    )
    assert not job_store._is_contention_error(
        sqlite3.OperationalError('no such table: locked')
    )
    assert not job_store._is_contention_error(
        sqlite3.OperationalError('unable to open database file')
    )
    assert not job_store._is_contention_error(ValueError('database is locked'))


def test_open_waits_for_a_real_lock_to_be_released(tmp_path, monkeypatch):
    """Real SQLite: a populated file that is not yet in WAL mode, with a
    writer active, cannot be switched to WAL.  The lock is released from the
    retry's own sleep, i.e. only after a first failed attempt was seen."""
    db_path = str(tmp_path / 'jobs.db')
    seed = sqlite3.connect(db_path)
    seed.execute('CREATE TABLE seed (x INTEGER)')
    seed.execute('INSERT INTO seed VALUES (1)')
    seed.commit()
    seed.close()

    holder = sqlite3.connect(db_path, isolation_level=None)
    holder.execute('BEGIN IMMEDIATE')
    released = []

    class _ReleasingClock(object):
        monotonic = staticmethod(time.monotonic)

        @staticmethod
        def sleep(seconds):
            if not released:
                holder.execute('COMMIT')
            released.append(seconds)

    monkeypatch.setattr(job_store, 'time', _ReleasingClock)
    try:
        store = JobStore(db_path, open_timeout=WAIT)
    finally:
        holder.close()
    try:
        assert len(released) == 1, 'expected exactly one failed attempt'
        assert store._conn.execute('PRAGMA journal_mode').fetchone()[0] == 'wal'
        assert store._conn.execute('PRAGMA busy_timeout').fetchone()[0] == 5000
        store.ensure_job('job-1', 'received')
        assert store.get_status('job-1') == 'received'
    finally:
        store.close()


def test_open_gives_up_when_open_timeout_runs_out(tmp_path, monkeypatch):
    clock = _FakeClock()
    attempts = []

    def _always_locked(db_path):
        attempts.append(clock.now)
        raise _locked()

    monkeypatch.setattr(job_store, 'time', clock)
    monkeypatch.setattr(JobStore, '_open', staticmethod(_always_locked))
    with pytest.raises(sqlite3.OperationalError):
        JobStore(str(tmp_path / 'jobs.db'), open_timeout=3.0)
    # Stops at the deadline: never sleeps past it, one last attempt on it
    assert clock.now == pytest.approx(1003.0)
    assert attempts[-1] == pytest.approx(1003.0)
    assert len(attempts) > 2


def test_default_gives_up_but_unlimited_keeps_waiting(tmp_path, monkeypatch):
    """The lock outlasts the default several times over: the default raises,
    open_timeout=None (what the collector uses) gets through."""
    locked_for = job_store.DEFAULT_OPEN_TIMEOUT * 20

    def _run(**kwargs):
        clock = _FakeClock()
        free_at = clock.now + locked_for
        opened = []

        def _open(db_path):
            if clock.now < free_at:
                raise _locked()
            opened.append(clock.now)
            return sqlite3.connect(':memory:')

        monkeypatch.setattr(job_store, 'time', clock)
        monkeypatch.setattr(JobStore, '_open', staticmethod(_open))
        store = JobStore(str(tmp_path / 'jobs.db'), **kwargs)
        store.close()
        return opened

    with pytest.raises(sqlite3.OperationalError):
        _run()
    assert len(_run(open_timeout=None)) == 1


def test_open_does_not_retry_other_errors(tmp_path, monkeypatch):
    class _NoRetryClock(object):
        monotonic = staticmethod(time.monotonic)

        @staticmethod
        def sleep(seconds):
            pytest.fail('retried an error that is not lock contention')

    monkeypatch.setattr(job_store, 'time', _NoRetryClock)
    missing_dir = str(tmp_path / 'does-not-exist' / 'jobs.db')
    with pytest.raises(sqlite3.OperationalError) as excinfo:
        JobStore(missing_dir, open_timeout=None)
    assert not job_store._is_contention_error(excinfo.value)


# ------------------------------------------------------------------
# collector_loop: waits for the store without limit, then reports ready
# ------------------------------------------------------------------


class _FakeSocket(object):
    def setsockopt_string(self, *args):
        pass

    def connect(self, *args):
        pass

    def disconnect(self, *args):
        pass

    def close(self):
        pass


class _FakeZmqContext(object):
    def socket(self, kind):
        return _FakeSocket()


class _FakeIBS(object):
    dbname = 'testdb'

    def __init__(self, shelve_path):
        self._shelve_path = shelve_path

    def get_shelves_path(self):
        return self._shelve_path


def test_collector_opens_store_without_limit_then_signals_ready(tmp_path, monkeypatch):
    import wbia

    ready = multiprocessing.Event()
    events = []

    class _RecordingStore(object):
        def __init__(self, db_path, **kwargs):
            events.append(('open', kwargs, ready.is_set()))

        def close(self):
            events.append(('close',))

    def _first_receive(sock, print=None):
        events.append(('receive', ready.is_set()))
        raise KeyboardInterrupt

    monkeypatch.setattr(job_engine, '_get_global_zmq_ctx', lambda: _FakeZmqContext())
    monkeypatch.setattr(job_engine, 'update_proctitle', lambda *a, **k: None)
    monkeypatch.setattr(job_engine, 'rcv_multipart_json', _first_receive)
    monkeypatch.setattr(wbia, 'opendb', lambda **kwargs: _FakeIBS(str(tmp_path)))
    monkeypatch.setattr(job_store, 'JobStore', _RecordingStore)

    job_engine.collector_loop(
        {'collect_push_url': 'tcp://127.0.0.1:1'}, str(tmp_path), False, ready_event=ready
    )

    assert events == [
        # not ready while the store is still being opened, and no deadline
        ('open', {'open_timeout': None}, False),
        # ready by the time it starts consuming messages
        ('receive', True),
        ('close',),
    ]


def _collector_only_backend():
    """A real JobBackend that would start nothing but the collector."""
    backend = job_engine.JobBackend(use_static_ports=True)
    backend.spawn_queue = False
    backend.spawn_engine = False
    backend.spawn_collector = True
    return backend


def test_backend_hands_its_ready_event_to_the_collector(monkeypatch):
    spawned = []

    class _Proc(object):
        def is_alive(self):
            return True

        def terminate(self):
            pass

    def _spawn(func, *args, **kwargs):
        spawned.append((func, args, kwargs))
        return _Proc()

    monkeypatch.setattr(job_engine, 'spawn_background_process', _spawn)
    backend = _collector_only_backend()
    backend.initialize_background_processes(dbdir='/some/db', containerized=True)

    assert len(spawned) == 1
    func, args, kwargs = spawned[0]
    assert func is job_engine.collector_loop
    assert args == (backend.port_dict, '/some/db', True)
    assert kwargs == {'ready_event': backend.collect_ready}


# ------------------------------------------------------------------
# Process liveness
# ------------------------------------------------------------------


def _stop(proc):
    if proc.is_alive():
        proc.terminate()
        proc.join(WAIT)
    if proc.is_alive():
        proc.kill()
    proc.join(WAIT)


def _wait_until_exited_without_reaping(pid):
    """Block (bounded) until *pid* is a zombie, leaving it unreaped."""
    deadline = time.monotonic() + WAIT
    while time.monotonic() < deadline:
        info = os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT | os.WNOHANG)
        if info is not None:
            return
        time.sleep(0.01)
    raise AssertionError('process %d did not exit within %ds' % (pid, WAIT))


def _alive_as_seen_by_a_forked_non_parent(proc):
    return _in_a_forked_non_parent(lambda: job_engine._process_alive(proc))


def _in_a_forked_non_parent(check):
    """Evaluate *check* in a forked process, like a Gunicorn worker."""
    read_fd, write_fd = os.pipe()
    pid = os.fork()
    if pid == 0:
        answer = b'E'
        try:
            answer = b'1' if check() else b'0'
        finally:
            os.write(write_fd, answer)
            os._exit(0)
    os.close(write_fd)
    try:
        readable, _, _ = select.select([read_fd], [], [], WAIT)
        if not readable:
            os.kill(pid, signal.SIGKILL)
        answer = os.read(read_fd, 1) if readable else b''
    finally:
        os.close(read_fd)
        _, status = os.waitpid(pid, 0)
    assert readable, 'forked observer did not answer'
    assert status == 0, 'forked observer exited with status %r' % (status,)
    assert answer in (b'0', b'1'), 'forked observer failed: %r' % (answer,)
    return answer == b'1'


@pytest.mark.parametrize('method', ['fork', 'spawn'])
def test_process_alive_for_running_process(method):
    proc = multiprocessing.get_context(method).Process(target=time.sleep, args=(3600,))
    proc.start()
    try:
        assert job_engine._process_alive(proc) is True
        assert _alive_as_seen_by_a_forked_non_parent(proc) is True
    finally:
        _stop(proc)


@pytest.mark.parametrize('method', ['fork', 'spawn'])
def test_process_alive_is_false_for_unreaped_dead_process(method):
    """A zombie still answers os.kill(pid, 0); it must be reported dead."""
    proc = multiprocessing.get_context(method).Process(target=time.sleep, args=(0,))
    proc.start()
    try:
        _wait_until_exited_without_reaping(proc.pid)
        # The old check: still "alive" because the pid has not been reaped
        os.kill(proc.pid, 0)
        assert job_engine._process_alive(proc) is False
        assert _alive_as_seen_by_a_forked_non_parent(proc) is False
    finally:
        _stop(proc)
    # It ran and exited normally, rather than failing to start
    assert proc.exitcode == 0


def test_process_alive_for_missing_or_unstarted_process():
    assert job_engine._process_alive(None) is False
    assert job_engine._process_alive(multiprocessing.Process(target=time.sleep)) is False


def _signal_ready_then_wait(ready_event, stop_event):
    ready_event.set()
    stop_event.wait(WAIT)


def test_collector_reported_alive_only_when_running_and_ready():
    """A real JobBackend: its own readiness event, set by a child process."""
    backend = _collector_only_backend()
    # fork: os.waitid() below needs this process to be the child's parent
    ctx = multiprocessing.get_context('fork')
    stop = multiprocessing.Event()

    def _status_from_non_parent(expected):
        return _in_a_forked_non_parent(
            lambda: backend.get_process_alive_status() == {'collector': expected}
        )

    # Running, but it has not signalled readiness
    backend.collect_proc = ctx.Process(target=time.sleep, args=(3600,))
    backend.collect_proc.start()
    try:
        assert backend.get_process_alive_status() == {'collector': False}
    finally:
        _stop(backend.collect_proc)

    backend.collect_proc = ctx.Process(
        target=_signal_ready_then_wait, args=(backend.collect_ready, stop)
    )
    backend.collect_proc.start()
    try:
        # Running and ready: the event set in the child is seen here
        assert backend.collect_ready.wait(WAIT)
        assert backend.get_process_alive_status() == {'collector': True}
        assert _status_from_non_parent(True)
        # Ready, then died without being reaped (the production state)
        stop.set()
        _wait_until_exited_without_reaping(backend.collect_proc.pid)
        os.kill(backend.collect_proc.pid, 0)
        assert _status_from_non_parent(False)
        assert backend.get_process_alive_status() == {'collector': False}
    finally:
        _stop(backend.collect_proc)
    assert backend.get_process_alive_status() == {'collector': False}
