"""Helpers for the live simulator: play an episode and render it as one smooth clip."""
import threading
import time
import uuid

from .rollout import iter_episode
from .shield import ACTION_NAMES

# --------------------------------------------------------------------------------------
# Progress and time-left estimate while a clip is made
# --------------------------------------------------------------------------------------
# The merge road ends after at most 17 decisions (every v2 evaluation episode took 1-17 steps), so
# until the episode is over we plan for 17. A crash ends it sooner and the estimate drops.
STEPS_EXPECTED = 17
# Seconds per unit before anything has been measured: "setup" per clip, "step" per decision,
# "draw" per video frame, "mp4"/"webp" per frame written. The launch warm-up replaces these with
# values measured on the machine the app runs on.
DEFAULT_RATES = {"setup": 0.5, "step": 0.15, "draw": 0.012, "mp4": 0.004, "webp": 0.022}


class ClipProgress:
    """Tracks the stages of making one clip (setup, simulate, scene, draw, encode) and estimates
    the time left. Estimates use rates measured on earlier clips and, within a stage, that
    stage's own pace so far. Each update is sent as {"progress": {"label", "left", "elapsed"}}
    to emit(), at most every `every` seconds (always on a stage change)."""

    def __init__(self, rates=None, speed=1.0, fps=25, encoder="mp4", emit=None, clock=time.monotonic, every=0.2):
        self.rates = dict(DEFAULT_RATES, **(rates or {}))
        self.speed, self.fps, self.encoder = max(float(speed), 1e-3), fps, encoder
        self.emit, self.clock, self.every = emit, clock, every
        self.t0 = self.since = clock()
        self.name, self.steps, self.done, self.total = None, 0, 0, None
        self.measured = {}            # rates measured on this clip, same keys as DEFAULT_RATES
        self._last = None
        self._lock = threading.Lock()  # frames are reported from several drawing threads

    # -- events ------------------------------------------------------------------------
    def stage(self, name, total=None):
        with self._lock:
            now = self.clock()
            self._close(now)
            self.name, self.since, self.done, self.total = name, now, 0, total
            self._send(now, force=True)

    def step(self, n):
        """n decisions simulated so far."""
        with self._lock:
            self.steps = n
            self._send(self.clock())

    def frame(self, done, total):
        """done of total frames drawn (or written) in the current stage."""
        with self._lock:
            self.done, self.total = done, total
            self._send(self.clock())

    def finish(self):
        """End the last stage; returns the rates measured on this clip."""
        with self._lock:
            self._close(self.clock())
            self.name = None
        return self.measured

    # -- estimate ----------------------------------------------------------------------
    def frames_for(self, steps):
        """Video frames for an episode of `steps` decisions (one decision per simulated second)."""
        return int(steps * self.fps / self.speed) + 2

    def left(self, now=None):
        """Estimated seconds until the clip is saved."""
        now = self.clock() if now is None else now
        r, spent, name = self.rates, now - self.since, self.name
        enc = r[self.encoder]
        if name in (None, "setup", "simulate"):
            steps = max(STEPS_EXPECTED, self.steps + 1)
            after = self.frames_for(steps) * (r["draw"] + enc)
            if name == "simulate":
                return (steps - self.steps) * r["step"] + after
            return max(r["setup"] - spent, 0.0) + steps * r["step"] + after
        n = self.total or self.frames_for(self.steps)
        if name == "scene":
            return n * (r["draw"] + enc)
        pace = spent / self.done if self.done >= 20 else None
        if name == "draw":
            return (n - self.done) * (pace or r["draw"]) + n * enc
        if name == "encode":
            return (n - self.done) * pace if pace else max(n * enc - spent, 0.0)
        return 0.0

    def label(self):
        name = self.name
        if name == "setup":
            return "Loading the driver and the traffic"
        if name == "simulate":
            return f"Simulating the episode: decision {self.steps}" if self.steps else "Simulating the episode"
        if name == "scene":
            return "Preparing the road"
        if name == "draw":
            return f"Drawing the video: frame {self.done} of {self.total}" if self.total else "Drawing the video"
        if name == "encode":
            return "Saving the video"
        return "Finishing"

    # -- internals -----------------------------------------------------------------------
    def _close(self, now):
        spent = now - self.since
        if self.name == "setup":
            self.measured["setup"] = spent
        elif self.name == "simulate" and self.steps:
            self.measured["step"] = spent / self.steps
        elif self.name == "draw" and self.total:
            self.measured["draw"] = spent / self.total
        elif self.name == "encode" and self.total:
            self.measured[self.encoder] = spent / self.total

    def _send(self, now, force=False):
        if self.emit is None or (not force and self._last is not None and now - self._last < self.every):
            return
        self._last = now
        self.emit({"progress": {"label": self.label(), "left": self.left(now), "elapsed": now - self.t0}})


def learn_rates(old, measured, weight=0.5):
    """Blend rates measured on the latest clip into the running estimate."""
    out = dict(old or {})
    for key, value in measured.items():
        out[key] = value if key not in out else (1 - weight) * out[key] + weight * value
    return out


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


def render_episode(env, policy, episode_seed, shield=None, title="", speed=1.0, out_dir=".", name="episode",
                   progress=None):
    """Play one episode and render it as a single smooth clip.

    Vehicle poses are recorded on every simulation sub-step, the episode is played to the end
    first, and the clip is drawn from the recorded poses (see visual.py). Returns
    (clip_path, log_lines, EpisodeResult, reveal) where reveal holds the
    video time (seconds) at which each step starts and at which the motion ends.
    progress: an optional ClipProgress that is told about every stage, step and frame.
    """
    from pathlib import Path

    from . import visual as V

    prog = progress or ClipProgress(speed=speed)
    prog.stage("simulate")
    rec, log, result = V.Recorder(env), [], None
    for ev in iter_episode(env, policy, episode_seed, shield=shield):
        if ev["event"] == "reset":
            rec.attach()
        elif ev["event"] == "step":
            rec.mark(ev)
            log.append(describe_step(ev))
            prog.step(ev["step"])
        else:
            result = ev["result"]
    prog.stage("scene")
    scene = V.get_scene(rec.geometry, title)
    if result.crashed:
        kind = result.collision_type.replace("_", " ") or "collision"
        banner = (f"COLLISION  -  {kind}", (186, 38, 44))
    elif result.reached_end:
        banner = ("MERGED SAFELY  -  reached the end of the road", (28, 138, 84))
    else:
        banner = ("TIME LIMIT", (90, 98, 110))
    prog.stage("draw")
    frames, durations = V.render_clip(scene, rec.frames, rec.marks, rec.sim_hz(), speed, banner, on_frame=prog.frame)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    prog.stage("encode", total=len(frames))
    path = V.save_clip(frames, durations, out / f"{name}.webp", on_frame=prog.frame)
    prog.finish()
    hz = rec.sim_hz() * float(speed)
    starts = [0] + [m[0] for m in rec.marks[:-1]]
    reveal = {"step_times": [i / hz for i in starts], "end": (len(rec.frames) - 1) / hz}
    return path, log, result, reveal


# --------------------------------------------------------------------------------------
# Worker process. Episodes are simulated and rendered in a helper process so the web app stays
# responsive and a crash in the simulator cannot take the app down.
# --------------------------------------------------------------------------------------
import multiprocessing as mp

_DONE = "__done__"


def _clean(folder, keep=25):
    files = sorted((f for f in folder.glob("*.*") if f.suffix in (".webp", ".gif", ".mp4")), key=lambda f: f.stat().st_mtime)
    for f in files[:-keep]:
        try:
            f.unlink()
        except OSError:
            pass


def _new_progress(cache, speed, emit=None):
    from . import visual as V
    return ClipProgress(cache.get("rates"), speed=speed, fps=V.FPS, encoder=V.clip_format(), emit=emit)


def _play_job(job, cache, emit=None):
    """Make one clip. Progress updates go straight to emit() while the clip is being made."""
    import uuid
    from pathlib import Path

    from . import config as C
    from .envs import make_env
    from .registry import load_policy
    from .shield import TTCShield

    ckey = (job["method"], job["seed"], job["density"], job["tau"], job["scenario_seed"], job.get("speed", 1.0))
    clips = cache.setdefault("clips", {})
    hit = clips.get(ckey)
    if hit is not None and Path(hit["clip"]).exists():     # same run as before: reuse the finished clip
        print("[sim] reused an earlier clip", flush=True)
        yield dict(hit)
        return
    t0 = time.time()
    prog = _new_progress(cache, job.get("speed", 1.0), emit)
    prog.stage("setup")
    env = make_env(C.load_levels()[job["density"]])
    try:
        key = (job["method"], job["seed"])
        if key not in cache:
            cache[key] = load_policy(*key)
        shield = TTCShield(job["tau"]) if job["tau"] else None
        path, log, result, reveal = render_episode(env, cache[key], job["scenario_seed"], shield, title=job.get("title", ""),
                                           speed=job.get("speed", 1.0), out_dir=job["out_dir"],
                                           name=f"run_{uuid.uuid4().hex[:10]}", progress=prog)
        cache["rates"] = learn_rates(cache.get("rates"), prog.measured)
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
        # the throwaway clip also measures this machine's speed for the first time-left estimate
        prog = _new_progress(cache, 3.0)
        render_episode(env, load_policy("idm_mobil"), 0, None, speed=3.0, out_dir=tmp, name="warm", progress=prog)
        cache["rates"] = learn_rates(cache.get("rates"), prog.measured, weight=1.0)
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
        jid = job.get("id")

        def put(item, jid=jid):          # every message says which job it belongs to
            out_q.put({**item, "_job": jid})

        try:
            for item in (_warm_job(cache) if job.get("warmup") else _play_job(job, cache, emit=put)):
                put(item)
        except Exception as exc:  # report to the app instead of dying silently
            put({"error": repr(exc)})
        put({_DONE: True})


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

    def run(self, job, timeout=240, tick=None):
        """Yields dicts: {"progress": {...}} while the clip is made, then {"clip", "log", "result", "reveal"}.
        With tick=seconds it also yields {"tick": True} at that interval while it waits (with
        "waiting": True while another job, such as the launch warm-up, still has the process), so
        the caller can keep a progress display moving. Raises RuntimeError on failure."""
        while not self._lock.acquire(timeout=tick if tick else -1):
            yield {"tick": True, "waiting": True}
        try:
            if self._proc is None or not self._proc.is_alive():
                self._start()
            job = {**job, "id": uuid.uuid4().hex}
            self._in.put(job)
            last = time.monotonic()
            while True:
                try:
                    item = self._out.get(timeout=tick or timeout)
                except Exception:
                    if tick and time.monotonic() - last < timeout:
                        yield {"tick": True}
                        continue
                    self._proc.terminate()
                    self._proc = None
                    raise RuntimeError("the simulation process stopped responding")
                last = time.monotonic()
                if item.get("_job") != job["id"]:
                    continue          # left over from an earlier run that was cut short: never show it
                if _DONE in item:
                    return
                if "error" in item:
                    raise RuntimeError(item["error"])
                yield item
        finally:
            self._lock.release()
