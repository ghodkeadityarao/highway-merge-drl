"""Live simulator for the highway-merging project (Gradio).

  python app.py                 # opens http://127.0.0.1:7860
  python app.py --share         # also creates a temporary public link (about 72 h)

Runs the real HighwayEnv merge-generic-v1 with the trained models. Choose a
method, traffic density and TTC shield threshold, then watch the episode.
To host it permanently see README.md ("Hosting the app").
"""
import argparse
import os
import sys
import threading
import time
from pathlib import Path

# Headless Linux servers (e.g. Hugging Face) need the dummy driver. On a Mac or a Linux desktop it
# makes frames come out black, so only use it when there is no display.
if sys.platform.startswith("linux") and not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
# The app's text and story scenarios describe the v2 study, so show v2 results by default. Without
# this, a fresh clone (no runs/v2, which is gitignored) would fall back to the original study's results.
os.environ.setdefault("MERGE_RL_RUN", "v2")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gradio as gr  # noqa: E402

from merge_rl import appdata  # noqa: E402
from merge_rl import config as C  # noqa: E402
from merge_rl.registry import BASELINES, RUN_NAME, available_models, load_policy  # noqa: E402

# Hugging Face's free Gradio hardware is ZeroGPU, which refuses to start an app that has no
# @spaces.GPU function. This app runs on the CPU only and never calls it; the package exists
# only on Hugging Face, so elsewhere this block does nothing.
try:
    import spaces  # noqa: E402

    @spaces.GPU
    def _zerogpu_placeholder():
        return 0
except Exception:
    pass

IMG_HEIGHT = 420  # same height for every result figure
LIVE_DIR = C.ROOT / "live_cache"   # rendered clips are written here
SHIELD_CHOICES = ["off"] + [f"{t:g} s" for t in C.SHIELD_TAUS]
LEVEL_NAMES = C.level_names()
LABELS = {
    "random": "random policy",
    "idm_mobil": "IDM/MOBIL rule-based driver",
    "dqn_random": "DQN trained on randomized traffic (4-13 cars)",
    "dqn_randomwide": "DQN trained on randomized traffic (4-18 cars)",
    "dqn_randomheavy": "DQN trained on randomized traffic (4-13 cars, biased to heavy)",
    "dqn_medium_efficiency": "DQN, medium traffic, efficiency reward",
    "dqn_medium_safety": "DQN, medium traffic, safety reward",
}
for _name, _n in C.load_levels().items():
    LABELS[f"dqn_{_name}"] = f"DQN trained on {_name} traffic ({_n} cars)"
SUMMARY = appdata.find_summary(RUN_NAME)
_policies = {}


def method_choices():
    models = available_models()
    keys = list(BASELINES) + [m for m in LABELS if m in models]
    keys += [m for m in models if m not in keys]
    return [(LABELS.get(k, k), k) for k in keys]


def seeds_for(method):
    return available_models().get(method, [0])


def get_policy(method, seed):
    key = (method, seed if method not in BASELINES else 0)
    if key not in _policies:
        _policies[key] = load_policy(*key)
    return _policies[key]


def parse_tau(choice):
    return None if choice == "off" else float(choice.split()[0])


def update_seed_choices(method):
    seeds = seeds_for(method) if method not in BASELINES else [0]
    return gr.update(choices=seeds, value=seeds[0], interactive=method not in BASELINES)


def summary_md(res):
    if res is None:
        return ""
    outcome = (f"**Crashed** ({res.collision_type.replace('_', ' ')})" if res.crashed
               else "**Reached the end of the road without a collision**" if res.reached_end
               else "**Time limit reached**")
    return (f"{outcome}\n\n"
            f"| steps | return | mean speed | lane changes | shield interventions |\n|---|---|---|---|---|\n"
            f"| {res.length} | {res.ret:.1f} | {res.mean_speed:.1f} m/s | {res.lane_changes} | {res.interventions} |")


USE_VIDEO = None            # set in build_app(): True = <video> player (mp4), False = image viewer


def clip_html(path):
    """The player for a finished clip. It plays once and stays on the last frame."""
    import urllib.parse
    stamp = int(time.time() * 1000)             # a new URL each time, so a replay always restarts
    base = "/gradio_api/file=" if int(gr.__version__.split(".")[0]) >= 5 else "/file="
    url = f"{base}{urllib.parse.quote(str(Path(path).resolve()))}?t={stamp}"
    if str(path).endswith(".mp4"):
        tag = f'<video src="{url}" autoplay muted playsinline style="width:100%;display:block"></video>'
    else:
        tag = f'<img src="{url}" style="width:100%;display:block">'
    return f'<div style="border-radius:8px;overflow:hidden;background:#111">{tag}</div>'


def shown(path):
    """What goes into the view component for a clip path (or for 'nothing' when path is None)."""
    if not USE_VIDEO:
        return path
    return clip_html(path) if path else ""


_worker = None


def get_worker():
    global _worker
    from merge_rl.live import RenderWorker
    if _worker is None:
        _worker = RenderWorker()
    return _worker


_run_token = 0              # every click starts a new run and thereby ends the one still playing
_token_lock = threading.Lock()


def _new_run():
    global _run_token
    with _token_lock:
        _run_token += 1
        return _run_token


def stop_run():
    """The Stop button: ends the running episode and clears the view."""
    _new_run()
    return shown(None), "", "*Stopped.*"


def simulate(method, seed, density, shield_choice, scenario_seed, speed):
    worker = get_worker()
    tau = parse_tau(shield_choice)
    title = (f"{LABELS.get(method, method)}  |  {density} traffic ({C.vehicles_for(density)} cars)  |  "
             f"shield {'off' if tau is None else shield_choice}")
    job = {"method": method, "seed": int(seed) if method not in BASELINES else 0, "density": density,
           "tau": tau, "scenario_seed": int(scenario_seed), "speed": float(speed), "title": title,
           "out_dir": str(LIVE_DIR)}
    context = appdata.eval_context(SUMMARY, method, density, tau)
    bar = appdata.ProgressView()
    mine = _new_run()

    def alive():
        return _run_token == mine

    def wait_until(t):
        """Sleep until time t, but give up at once if a newer click or Stop replaced this run."""
        while alive() and time.time() < t:
            time.sleep(min(0.1, max(0.0, t - time.time())))
        return alive()

    def progress():
        # the bar takes the place of the video; without ffmpeg (image viewer) it is text under it
        return (bar.html(), "", "") if USE_VIDEO else (None, "", bar.markdown())

    yield progress()
    last = time.time()
    try:
        clip_item = None
        runner = worker.run(job, tick=0.25)
        try:
            for item in runner:
                if not alive():
                    return
                if "clip" not in item:
                    bar.update(item)
                    if time.time() - last >= 0.2:       # about five refreshes a second is enough
                        last = time.time()
                        yield progress()
                else:
                    clip_item = item                    # keep reading: the worker is free only after its last message
        finally:
            runner.close()
        if clip_item is not None and alive():
            # Start the video, then reveal each decision when its step starts in the video and
            # the outcome when the motion ends, so nothing is spoiled before it happens.
            text = summary_md(clip_item["result"])
            yield shown(clip_item["clip"]), "", "*Playing...*"
            t0, log, reveal = time.time() + 0.4, clip_item["log"], clip_item["reveal"]
            for i, t in enumerate(reveal["step_times"]):
                if not wait_until(t0 + t):
                    return
                yield gr.update(), "\n".join(log[:i + 1]), gr.update()
            if not wait_until(t0 + reveal["end"]):
                return
            yield gr.update(), "\n".join(log), (text + "\n\n" + context) if context else text
    except RuntimeError as exc:
        raise gr.Error(f"Simulation failed: {exc}")


def results_dir():
    for d in (C.ROOT / "results" / f"analysis_{RUN_NAME}", C.ROOT / "app_results"):
        if (d / "summary.csv").exists():
            return d
    return None


def build_app():
    global USE_VIDEO
    from merge_rl import visual as V
    USE_VIDEO = V.ffmpeg_exe() is not None
    methods = method_choices()
    keys = [k for _, k in methods]
    default_method = next((m for m in ("dqn_extreme", "dqn_heavy", "dqn_medium") if m in keys), keys[0])
    default_seeds = seeds_for(default_method) if default_method not in BASELINES else [0]
    with gr.Blocks(title="Highway merging with DQN") as demo:
        gr.Markdown("# Robust and safety-aware highway merging with DQN\n"
                    "Real HighwayEnv `merge-generic-v1` simulation. Our car is the green one. "
                    "A car merges from the on-ramp and the agent must make room for it. "
                    "Start with the story buttons below, or pick your own driver, traffic and shield.")
        with gr.Tab("Simulator"):
            gr.Markdown("**Story scenarios** (click one to set it up and run it; every one is a real evaluation episode)")
            story = gr.Markdown()
            with gr.Row():
                buttons = [gr.Button(ex["label"], size="sm") for ex in appdata.EXAMPLES]
            with gr.Row():
                with gr.Column(scale=1, min_width=260):
                    method = gr.Dropdown(methods, value=default_method, label="Driver")
                    seed = gr.Dropdown(default_seeds, value=default_seeds[0], label="Model seed",
                                       interactive=default_method not in BASELINES)
                    density = gr.Radio(LEVEL_NAMES, value="heavy", label="Traffic density")
                    shield = gr.Radio(SHIELD_CHOICES, value="off", label="TTC shield threshold")
                    scenario = gr.Number(value=C.EVAL_SEED_BASE, precision=0, label="Scenario seed (same seed = same traffic)")
                    speed = gr.Slider(0.25, 3.0, value=1.0, step=0.25, label="Playback speed (1x = real time)")
                    with gr.Row():
                        run = gr.Button("Run episode", variant="primary", scale=3)
                        stop = gr.Button("Stop", variant="stop", scale=1)
                with gr.Column(scale=4):
                    if USE_VIDEO:
                        view = gr.HTML(value="", label="Simulation")
                    else:
                        view = gr.Image(label="Simulation", type="filepath", interactive=False)
                    summary = gr.Markdown()
                    log = gr.Textbox(label="Decisions (every step)", lines=8, interactive=False)
            stop.click(stop_run, None, [view, log, summary])
            method.change(update_seed_choices, method, seed)
            run.click(simulate, [method, seed, density, shield, scenario, speed], [view, log, summary],
                      concurrency_limit=None)   # a new click must start at once, so it can end the old run

            def load_example(ex):
                return (ex["method"], ex["seed"], ex["density"], ex["shield"], ex["scenario"], ex["note"])

            for btn, ex in zip(buttons, appdata.EXAMPLES):
                btn.click(lambda ex=ex: load_example(ex), None, [method, seed, density, shield, scenario, story]) \
                   .then(simulate, [method, seed, density, shield, scenario, speed], [view, log, summary],
                         concurrency_limit=None)
        with gr.Tab("Results"):
            d = results_dir()
            if d is None:
                gr.Markdown("No results found yet. Run `bash run_all.sh v2` first.")
            else:
                folders = [d, C.ROOT / "results" / f"analysis_{RUN_NAME}_sweep", C.ROOT / "app_results"]

                def fig(name, title, note=""):  # every figure gets the same height
                    path = next((f / name for f in folders if (f / name).exists()), None)
                    if note:
                        gr.Markdown(note)
                    if path:
                        gr.Image(str(path), label=title, height=IMG_HEIGHT, show_label=True)

                with gr.Tabs():
                    with gr.Tab("Overview"):
                        gr.HTML(appdata.overview_html())
                    with gr.Tab("Training vs test density"):
                        fig("fig_robustness_collision.png", "Collision rate: training vs test density",
                            "Each line is an agent trained at one density (or randomized), tested at every density. "
                            "This is the evidence for H1 and H2.")
                        gr.Markdown(appdata.TABLE_MD)
                    with gr.Tab("Density curve"):
                        sweep = appdata.find_sweep(RUN_NAME)
                        if sweep is None:
                            gr.Markdown("No sweep results found. Run `bash run_all.sh v2 sweep` first.")
                        else:
                            gr.Markdown("Collision rate for every traffic count from 3 to 18 vehicles, shield off. "
                                        "The shaded area is heavier than the 4-13 cars most agents trained on.")
                            names = appdata.sweep_methods(sweep)
                            checks = gr.CheckboxGroup(names, value=[m for m in appdata.DEFAULT_CURVES if m in names],
                                                      label="Drivers to show")
                            curve = gr.Image(label="Collision rate vs traffic", type="numpy", height=IMG_HEIGHT)
                            checks.change(lambda ms: appdata.sweep_image(sweep, ms), checks, curve)
                            demo.load(lambda ms: appdata.sweep_image(sweep, ms), checks, curve)
                    with gr.Tab("Shield"):
                        fig("fig_shield_tradeoff.png", "TTC shield: collision rate vs speed",
                            "Higher threshold = the shield steps in earlier. Collisions fall, speed barely changes. "
                            "This is the evidence for H3.")
                    with gr.Tab("Reward and crash types"):
                        with gr.Row():
                            with gr.Column():
                                fig("fig_reward_study.png", "Reward study",
                                    "Same medium-traffic agent trained with three reward weightings.")
                            with gr.Column():
                                fig("fig_collision_types.png", "Collision types", "How the crashes happen.")
                    with gr.Tab("Full table"):
                        import pandas as pd
                        gr.Dataframe(pd.read_csv(d / "summary.csv").round(3), label="Every driver, test level and shield setting")
    return demo


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--share", action="store_true", help="create a temporary public link")
    p.add_argument("--host", default=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(os.environ.get("GRADIO_SERVER_PORT", 7860)))
    args = p.parse_args()
    if not available_models():
        print(f"Warning: no trained models found (runs/{RUN_NAME}/models or app_models). "
              "Only the random and IDM/MOBIL drivers will work.")
    LIVE_DIR.mkdir(exist_ok=True)
    get_worker().warm_up()      # load models and build the road now, so the first click is quick
    build_app().queue().launch(server_name=args.host, server_port=args.port, share=args.share,
                               allowed_paths=[str(LIVE_DIR)])


if __name__ == "__main__":
    main()
