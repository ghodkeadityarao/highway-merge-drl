import pandas as pd

from merge_rl import appdata, config as C


def test_examples_reference_valid_settings():
    levels = C.load_levels()
    shields = ["off"] + [f"{t:g} s" for t in C.SHIELD_TAUS]
    for ex in appdata.EXAMPLES:
        assert ex["density"] in levels and ex["shield"] in shields
        assert ex["method"] in ("idm_mobil",) or ex["method"].startswith("dqn_")


def test_eval_context_and_sweep(tmp_path):
    s = pd.DataFrame([dict(method="dqn_low", test_density="heavy", tau=0.0, n_seeds=3, n_episodes=300,
                           collision_rate=0.4, ci_lo=0.3, ci_hi=0.5, mean_speed=25.0)])
    assert "40.0%" in appdata.eval_context(s, "dqn_low", "heavy", None)
    assert appdata.eval_context(s, "dqn_low", "low", None) == ""
    assert appdata.eval_context(None, "x", "low", None) == ""
    f = tmp_path / "sweep_collision.csv"
    pd.DataFrame([dict(method="idm_mobil", vehicles_count=n, mean=n / 40, lo=0, hi=1) for n in (3, 10, 18)]).to_csv(f, index=False)
    assert appdata.sweep_image(f, ["idm_mobil"]).shape[2] == 3


def test_overview_html_has_all_cards():
    html = appdata.overview_html()
    assert html.count('class="rs-card"') == len(appdata.HYPOTHESES)
    assert html.count('class="rs-item"') == len(appdata.FINDINGS)
    assert html.count('class="rs-stat"') == len(appdata.STATS)
    assert "Half supported" in html and "<style>" in html


def test_progress_view_counts_down_between_updates():
    clock = [100.0]
    v = appdata.ProgressView(clock=lambda: clock[0])
    assert "estimating" in v.html() and "width:0%" in v.html()
    clock[0] = 102.0
    v.update({"progress": {"label": "Drawing the video: frame 10 of 400", "left": 8.0, "elapsed": 1.5}})
    clock[0] = 104.0                      # no news for 2 s: 6 s left, 4 of 10 s done
    elapsed, left, frac = v.state()
    assert (elapsed, left) == (4.0, 6.0) and abs(frac - 0.4) < 1e-9
    page = v.html()
    assert "about 6 s left" in page and "width:40%" in page and "frame 10 of 400" in page
    v.update({"progress": {"label": "Saving the video", "left": 30.0, "elapsed": 4.0}})
    assert v.state()[2] == frac           # a larger estimate never moves the bar backwards
    clock[0] = 140.0
    assert v.state()[1] == 0.0 and "almost done" in v.html() and v.state()[2] <= 0.99
    v.update({"tick": True, "waiting": True})
    assert "Waiting" in v.markdown() and "█" in v.markdown()
    assert appdata.ProgressView.eta_text(75) == "about 1 min 15 s left"
