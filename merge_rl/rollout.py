"""Run episodes and collect metrics."""
import numpy as np

from .metrics import EpisodeResult, describe_collision
from .shield import snapshot_from_env


def iter_episode(env, policy, episode_seed, shield=None):
    """Play one episode and yield what happens, one event at a time.

    Events (dicts):
      {"event": "reset"}
      {"event": "step", "step", "proposed", "action", "shield_changed", "speed",
       "reward", "crashed"}               after every env step
      {"event": "end", "result": EpisodeResult}

    Using the same episode_seed for every method gives every method the same
    starting traffic, so results are directly comparable.
    """
    obs, _ = env.reset(seed=int(episode_seed))
    if hasattr(policy, "reset"):
        policy.reset(seed=int(episode_seed))
    ego = env.unwrapped.vehicle
    total, steps, interventions, lane_changes = 0.0, 0, 0, 0
    speeds = []
    last_lane = ego.lane_index
    since_change = 10 ** 6
    terminated = truncated = False
    info = {}
    yield {"event": "reset"}
    while not (terminated or truncated):
        proposed = int(policy(env, obs))
        action, changed = proposed, False
        if shield is not None:
            action, changed = shield.filter(snapshot_from_env(env), proposed)
            interventions += int(changed)
        obs, reward, terminated, truncated, info = env.step(action)
        total += float(reward)
        steps += 1
        ego = env.unwrapped.vehicle
        speeds.append(float(ego.speed))
        cur = ego.lane_index
        # Only a change of lane inside the same road segment is a lane change.
        # Passing from one segment to the next (a->b->c->d) is not.
        if tuple(cur[:2]) == tuple(last_lane[:2]) and cur[2] != last_lane[2]:
            lane_changes += 1
            since_change = 0
        else:
            since_change += 1
        last_lane = cur
        yield {"event": "step", "step": steps, "proposed": proposed, "action": int(action),
               "shield_changed": bool(changed), "speed": float(ego.speed),
               "reward": float(reward), "crashed": bool(info.get("crashed", ego.crashed))}
    crashed = bool(info.get("crashed", env.unwrapped.vehicle.crashed))
    yield {"event": "end", "result": EpisodeResult(
        episode_seed=int(episode_seed),
        ret=total,
        length=steps,
        crashed=crashed,
        reached_end=bool(terminated and not crashed),
        timed_out=bool(truncated and not terminated),
        mean_speed=float(np.mean(speeds)) if speeds else 0.0,
        lane_changes=lane_changes,
        interventions=interventions,
        collision_type=describe_collision(env, since_change) if crashed else "",
    )}


def grab_frames(env):
    """Frames produced since the last call.

    If a FrameCollector is attached (see live.py) there is one frame per simulation
    sub-step, which is smooth. Otherwise render once (one frame per env step).
    """
    collector = getattr(env.unwrapped, "_frame_collector", None)
    new = collector.pop() if collector is not None else []
    if not new:
        new = [env.render()]
    return new


def run_episode(env, policy, episode_seed, shield=None, frames=None):
    """Play one episode and return its EpisodeResult.

    frames: optional list; if given, rendered frames are appended (needs
            render_mode='rgb_array').
    """
    result = None
    for ev in iter_episode(env, policy, episode_seed, shield=shield):
        if frames is not None and ev["event"] in ("reset", "step"):
            frames.extend(grab_frames(env))
        if ev["event"] == "end":
            result = ev["result"]
    return result
