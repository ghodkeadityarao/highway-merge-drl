"""Helpers for the live simulator: play an episode and render it as one smooth clip."""

from .rollout import iter_episode
from .shield import ACTION_NAMES


class FrameCollector:
    """Pretends to be gymnasium's RecordVideo wrapper so that HighwayEnv hands us
    a frame on every simulation sub-step (about 15 per env step) instead of one
    frame per env step. If the installed highway-env does not support this, the
    code falls back to one frame per step (see rollout.grab_frames)."""

    def __init__(self, env):
        self.env = env
        self.frames = []
        self.recording = True
        self.video_recorder = self
        self.frames_per_sec = 15

    def capture_frame(self):
        self.frames.append(self.env.render())

    _capture_frame = capture_frame

    def pop(self):
        out, self.frames = self.frames, []
        return out


def attach_collector(env):
    """Attach a FrameCollector to an env made with render_mode='rgb_array'."""
    collector = FrameCollector(env)
    try:
        env.unwrapped.set_record_video_wrapper(collector)
    except Exception:
        return None
    env.unwrapped._frame_collector = collector
    return collector


def describe_step(ev):
    prop, act = ACTION_NAMES[ev["proposed"]], ACTION_NAMES[ev["action"]]
    move = prop if not ev["shield_changed"] else f"{prop} -> {act}  (shield stepped in)"
    return f"step {ev['step']:2d} | speed {ev['speed']:4.1f} m/s | {move}"


def render_episode(env, policy, episode_seed, shield=None, title="", speed=1.0, out_dir=".", name="episode"):
    """Play one episode and render it as a single smooth clip.

    Vehicle poses are recorded on every simulation sub-step, the episode is played to the end
    first, and the clip is drawn from the recorded poses (see visual.py). Returns
    (clip_path, log_lines, EpisodeResult, reveal) where reveal holds the
    video time (seconds) at which each step starts and at which the motion ends.
    """
    from pathlib import Path

    from . import visual as V

    rec, log, result = V.Recorder(env), [], None
    for ev in iter_episode(env, policy, episode_seed, shield=shield):
        if ev["event"] == "reset":
            rec.attach()
        elif ev["event"] == "step":
            rec.mark(ev)
            log.append(describe_step(ev))
        else:
            result = ev["result"]
    scene = V.get_scene(rec.geometry, title)
    if result.crashed:
        kind = result.collision_type.replace("_", " ") or "collision"
        banner = (f"COLLISION  -  {kind}", (186, 38, 44))
    elif result.reached_end:
        banner = ("MERGED SAFELY  -  reached the end of the road", (28, 138, 84))
    else:
        banner = ("TIME LIMIT", (90, 98, 110))
    frames, durations = V.render_clip(scene, rec.frames, rec.marks, rec.sim_hz(), speed, banner)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = V.save_clip(frames, durations, out / f"{name}.webp")
    hz = rec.sim_hz() * float(speed)
    starts = [0] + [m[0] for m in rec.marks[:-1]]
    reveal = {"step_times": [i / hz for i in starts], "end": (len(rec.frames) - 1) / hz}
    return path, log, result, reveal


# --------------------------------------------------------------------------------------
# Worker process. Episodes are simulated and rendered in a helper process so the web app stays
# responsive and a crash in the simulator cannot take the app down.
# --------------------------------------------------------------------------------------
import multiprocessing as mp
import threading

_DONE = "__done__"


def _clean(folder, keep=25):
    files = sorted((f for f in folder.glob("*.*") if f.suffix in (".webp", ".gif", ".mp4")), key=lambda f: f.stat().st_mtime)
    for f in files[:-keep]:
        try:
            f.unlink()
        except OSError:
            pass


def _play_job(job, cache):
    import uuid
    from pathlib import Path

    from . import config as C
    from .envs import make_env
    from .registry import load_policy
    from .shield import TTCShield

    import time

    ckey = (job["method"], job["seed"], job["density"], job["tau"], job["scenario_seed"], job.get("speed", 1.0))
    clips = cache.setdefault("clips", {})
    hit = clips.get(ckey)
    if hit is not None and Path(hit["clip"]).exists():     # same run as before: reuse the finished clip
        print("[sim] reused an earlier clip", flush=True)
        yield dict(hit)
        return
    t0 = time.time()
    yield {"status": "Simulating the episode..."}
    env = make_env(C.load_levels()[job["density"]])
    try:
        key = (job["method"], job["seed"])
        if key not in cache:
            cache[key] = load_policy(*key)
        shield = TTCShield(job["tau"]) if job["tau"] else None
        yield {"status": "Rendering the video..."}
        path, log, result, reveal = render_episode(env, cache[key], job["scenario_seed"], shield, title=job.get("title", ""),
                                           speed=job.get("speed", 1.0), out_dir=job["out_dir"],
                                           name=f"run_{uuid.uuid4().hex[:10]}")
        _clean(Path(job["out_dir"]))
        print(f"[sim] {job['method']} on {job['density']}: simulated and rendered in {time.time() - t0:.1f} s", flush=True)
        clips[ckey] = {"clip": path, "log": log, "result": result, "reveal": reveal}
        yield dict(clips[ckey])
    finally:
        env.close()


def _warm_job(cache):
    """Do the slow one-time work before anyone clicks: import the libraries, load every model
    (seed 0), build the road background and play one short throwaway episode."""
    import shutil
    import tempfile
    from pathlib import Path

    from . import config as C
    from .envs import make_env
    from .registry import available_models, load_policy

    for method, seeds in available_models().items():
        key = (method, 0 if 0 in seeds else seeds[0])
        try:
            cache.setdefault(key, load_policy(*key))
        except Exception:
            pass
    tmp = tempfile.mkdtemp(prefix="merge_warm_")
    env = make_env(C.load_levels()["medium"])
    try:
        render_episode(env, load_policy("idm_mobil"), 0, None, speed=3.0, out_dir=tmp, name="warm")
    finally:
        env.close()
        shutil.rmtree(tmp, ignore_errors=True)
    yield {"status": "ready"}


def _worker_main(in_q, out_q):
    cache = {}
    while True:
        job = in_q.get()
        if job is None:
            return
        try:
            for item in (_warm_job(cache) if job.get("warmup") else _play_job(job, cache)):
                out_q.put(item)
        except Exception as exc:  # report to the app instead of dying silently
            out_q.put({"error": repr(exc)})
        out_q.put(_DONE)


class RenderWorker:
    """One helper process, started on first use; episodes run one at a time."""

    def __init__(self):
        self._lock = threading.Lock()
        self._proc = None

    def _start(self):
        ctx = mp.get_context("spawn")
        self._in, self._out = ctx.Queue(), ctx.Queue()
        self._proc = ctx.Process(target=_worker_main, args=(self._in, self._out), daemon=True)
        self._proc.start()

    def warm_up(self):
        """Start the helper process and do the one-time loading in the background."""
        def go():
            try:
                for _ in self.run({"warmup": True}, timeout=600):
                    pass
            except Exception:
                pass          # a failed warm-up only means the first click is slower
        threading.Thread(target=go, daemon=True).start()

    def run(self, job, timeout=240):
        """Yields dicts: {"status": text}, then {"clip", "log", "result"}. Raises RuntimeError on failure."""
        with self._lock:
            if self._proc is None or not self._proc.is_alive():
                self._start()
            self._in.put(job)
            while True:
                try:
                    item = self._out.get(timeout=timeout)
                except Exception:
                    self._proc.terminate()
                    self._proc = None
                    raise RuntimeError("the simulation process stopped responding")
                if isinstance(item, str):  # the _DONE marker
                    return
                if "error" in item:
                    raise RuntimeError(item["error"])
                yield item
