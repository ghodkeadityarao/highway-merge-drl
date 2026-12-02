"""RenderWorker must never show results that belong to an earlier, interrupted run."""
import queue
import threading

from merge_rl import live


class _FakeProc:
    def is_alive(self):
        return True


def _worker_with_fake_process():
    w = live.RenderWorker()
    w._proc, w._in, w._out = _FakeProc(), queue.Queue(), queue.Queue()
    return w


def _answer_in_background(w, label):
    """Plays the helper process: reads one job and answers it with the job's own id."""
    def go():
        job = w._in.get(timeout=5)
        w._out.put({"progress": 1, "_job": job["id"]})
        w._out.put({"clip": label, "_job": job["id"]})
        w._out.put({live._DONE: True, "_job": job["id"]})
    threading.Thread(target=go, daemon=True).start()


def test_stale_results_from_an_interrupted_run_are_skipped():
    w = _worker_with_fake_process()
    # what an interrupted run leaves behind: its clip and its end marker
    w._out.put({"clip": "OLD CLIP", "_job": "old"})
    w._out.put({live._DONE: True, "_job": "old"})
    _answer_in_background(w, "NEW CLIP")
    items = list(w.run({"method": "dqn_low"}, timeout=5))
    assert [i["clip"] for i in items if "clip" in i] == ["NEW CLIP"]


def test_two_runs_in_a_row_each_get_their_own_clip():
    w = _worker_with_fake_process()
    for label in ("FIRST", "SECOND"):
        _answer_in_background(w, label)
        got = [i["clip"] for i in w.run({"method": "x"}, timeout=5) if "clip" in i]
        assert got == [label]


def test_a_cut_short_run_does_not_shift_the_next_one():
    w = _worker_with_fake_process()
    _answer_in_background(w, "FIRST")
    gen = w.run({"method": "x"}, timeout=5)
    next(gen), next(gen)          # progress, then the clip ...
    gen.close()                   # ... and the page goes away before the end marker is read
    _answer_in_background(w, "SECOND")
    got = [i["clip"] for i in w.run({"method": "x"}, timeout=5) if "clip" in i]
    assert got == ["SECOND"]
