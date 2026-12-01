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
    import imageio_ffmpeg
    n, secs = imageio_ffmpeg.count_frames_and_secs(str(path))
    # motion (reveal["end"] seconds) plus the banner frame held for 2.2 s
    assert abs(secs - (reveal["end"] + 2.2)) < 0.3
