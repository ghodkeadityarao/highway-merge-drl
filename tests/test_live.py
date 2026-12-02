"""The live simulator pieces that do not need HighwayEnv: clip rendering and the app helpers."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fake_world import FVeh, make_road  # noqa: E402

from merge_rl import visual as V  # noqa: E402
from merge_rl.live import attach_collector, render_episode  # noqa: E402
from merge_rl.shield import TTCShield  # noqa: E402


class SimEnv:
    """Ego drives down the highway; every env step calls road.step 15 times, like HighwayEnv."""

    def __init__(self, crash_at=None):
        self.unwrapped = self
        self.config = {"policy_frequency": 1, "simulation_frequency": 15}
        self.crash_at = crash_at

    def reset(self, seed=None, options=None):
        self.road = make_road()
        self.vehicle = FVeh(100.0, 4.0, 25.0)
        self.vehicle.lane_index = ("a", "b", 1)
        self.road.vehicles = [self.vehicle, FVeh(140.0, 0.0, 20.0), FVeh(60.0, 8.5, 18.0)]
        self.t = 0
        return np.zeros(1), {}

    def step(self, action):
        for _ in range(15):
            for v in self.road.vehicles:
                v.position[0] += v.speed / 15.0
            self.road.step(1 / 15.0)
        self.t += 1
        crashed = self.crash_at is not None and self.t >= self.crash_at
        self.vehicle.crashed = crashed
        return np.zeros(1), 1.0, crashed or self.t >= 6, False, {"crashed": crashed}

    def close(self):
        pass


def policy_idle(env, obs):
    return 1


def test_recorder_captures_every_substep():
    env = SimEnv()
    rec = V.Recorder(env)
    env.reset()
    rec.attach()
    env.step(1)
    assert len(rec.frames) == 1 + 15
    assert rec.geometry["lanes"] and rec.geometry["objects"]


def test_render_episode_writes_a_clip(tmp_path, monkeypatch):
    monkeypatch.setenv("MERGE_RL_VIDEO", "webp")
    path, log, result, reveal = render_episode(SimEnv(), policy_idle, 1, None, title="test", speed=2.0,
                                       out_dir=tmp_path, name="clip")
    assert Path(path).exists() and Path(path).stat().st_size > 1000
    assert result.reached_end and not result.crashed
    assert len(log) == result.length == 6
    assert len(reveal["step_times"]) == 6 and reveal["step_times"][0] == 0 and reveal["end"] > reveal["step_times"][-1]
    from PIL import Image
    with Image.open(path) as im:
        assert im.size == (V.W, V.H) and getattr(im, "n_frames", 1) > 20


def test_clip_has_more_frames_when_slower(tmp_path, monkeypatch):
    monkeypatch.setenv("MERGE_RL_VIDEO", "webp")
    n = {}
    for speed in (1.0, 0.5):
        path, _, _, _ = render_episode(SimEnv(), policy_idle, 1, None, speed=speed, out_dir=tmp_path, name=f"s{speed}")
        from PIL import Image
        with Image.open(path) as im:
            n[speed] = im.n_frames
    assert n[0.5] > 1.8 * n[1.0]


def test_crash_episode_gets_a_banner(tmp_path):
    env = SimEnv(crash_at=3)
    env.reset()
    # the fake env cannot describe a collision, so give the result a simple type
    import merge_rl.rollout as R
    R.describe_collision = lambda env_, since: "front_end"
    path, log, result, _ = render_episode(env, policy_idle, 1, None, out_dir=tmp_path, name="crash")
    assert result.crashed and len(log) == 3


def test_collector_fallback_without_support():
    assert attach_collector(SimEnv()) is None


def test_hud_marks_shield_override(tmp_path):
    scene = V.Scene(V.road_geometry(make_road()), "t")
    ego = FVeh(100, 4, 25)
    poses = V.snapshot(SimpleNamespace(vehicles=[ego]), ego)
    marks = [(1, {"proposed": 0, "action": 1, "shield_changed": True})]
    frames, durations = V.render_clip(scene, [poses, poses], marks, 15.0, 1.0, None)
    assert len(frames) == len(durations) >= 2


def test_app_helpers():
    pytest.importorskip("gradio")
    import app
    assert app.parse_tau("off") is None and app.parse_tau("1.5 s") == 1.5
    from merge_rl.metrics import EpisodeResult
    md = app.summary_md(EpisodeResult(1, 5.0, 12, True, False, False, 24.0, 1, 2, "front_end"))
    assert "Crashed" in md and "front end" in md


def test_mp4_clip_has_the_right_length(tmp_path):
    if V.ffmpeg_exe() is None:
        pytest.skip("no ffmpeg")
    path, _, result, reveal = render_episode(SimEnv(), policy_idle, 1, None, out_dir=tmp_path, name="v")
    assert str(path).endswith(".mp4") and Path(path).stat().st_size > 1000
    imageio_ffmpeg = pytest.importorskip("imageio_ffmpeg")   # only used to read the clip length
    n, secs = imageio_ffmpeg.count_frames_and_secs(str(path))
    # motion (reveal["end"] seconds) plus the banner frame held for 2.2 s
    assert abs(secs - (reveal["end"] + 2.2)) < 0.3


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_progress_estimate_counts_down_and_learns_rates():
    from merge_rl.live import STEPS_EXPECTED, ClipProgress, learn_rates
    clock, sent = FakeClock(), []
    rates = {"setup": 1.0, "step": 0.1, "draw": 0.01, "mp4": 0.005}
    p = ClipProgress(rates, speed=1.0, fps=25, encoder="mp4", emit=sent.append, clock=clock, every=0)
    assert p.frames_for(STEPS_EXPECTED) == 17 * 25 + 2
    p.stage("setup")
    planned = 1.0 + 17 * 0.1 + 427 * 0.015      # setup + 17 decisions + 427 frames drawn and written
    assert sent[-1]["progress"]["left"] == pytest.approx(planned)
    clock.t = 1.0
    p.stage("simulate")
    for s in range(1, 7):                        # the episode ends (a crash) after 6 decisions
        clock.t += 0.2
        p.step(s)
    assert "decision 6" in sent[-1]["progress"]["label"]
    p.stage("scene")
    n = p.frames_for(6)
    assert sent[-1]["progress"]["left"] == pytest.approx(n * 0.015)   # the early end shortens the estimate
    p.stage("draw")
    lefts = []
    for i in range(1, n + 1):                    # drawing runs at 0.02 s/frame, twice the expected pace
        clock.t += 0.02
        p.frame(i, n)
        lefts.append(sent[-1]["progress"]["left"])
    assert lefts[20] == pytest.approx((n - 21) * 0.02 + n * 0.005)   # own pace once 20 frames are done
    assert all(a >= b - 1e-9 for a, b in zip(lefts[20:], lefts[21:]))
    p.stage("encode", total=n)
    for i in range(1, n + 1):
        clock.t += 0.005
        p.frame(i, n)
    assert sent[-1]["progress"]["left"] == pytest.approx(0.0)
    m = p.finish()
    assert m["setup"] == pytest.approx(1.0) and m["step"] == pytest.approx(0.2)
    assert m["draw"] == pytest.approx(0.02) and m["mp4"] == pytest.approx(0.005)
    assert learn_rates({"step": 0.1}, {"step": 0.2, "draw": 0.02}) == pytest.approx({"step": 0.15, "draw": 0.02})


def test_progress_updates_are_throttled():
    from merge_rl.live import ClipProgress
    clock, sent = FakeClock(), []
    p = ClipProgress(emit=sent.append, clock=clock, every=0.2)
    p.stage("draw")                               # a stage change is always sent
    for i in range(1, 101):                       # 100 frames in 0.5 s
        clock.t += 0.005
        p.frame(i, 100)
    assert 2 <= len(sent) <= 4


def test_render_episode_reports_every_stage(tmp_path):
    from merge_rl.live import ClipProgress
    sent = []
    prog = ClipProgress(speed=2.0, fps=V.FPS, encoder=V.clip_format(), emit=sent.append, every=0)
    path, log, result, _ = render_episode(SimEnv(), policy_idle, 1, None, speed=2.0, out_dir=tmp_path,
                                          name="p", progress=prog)
    labels = [s["progress"]["label"] for s in sent]
    stages = []
    for label in labels:
        stage = label.split(":")[0]
        if not stages or stages[-1] != stage:
            stages.append(stage)
    assert stages == ["Simulating the episode", "Preparing the road", "Drawing the video", "Saving the video"]
    assert any(label.endswith("decision 6") for label in labels)
    last_draw = [label for label in labels if label.startswith("Drawing the video: frame")][-1]
    done, total = last_draw.split("frame ")[1].split(" of ")
    assert done == total and int(total) > 20                  # every frame was counted
    assert {"step", "draw", prog.encoder} <= set(prog.measured)
