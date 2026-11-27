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
    assert html.count('class="rs-card"') == len(appdata.HYPOTHESES) + len(appdata.FINDINGS)
    assert "Half supported" in html and "<style>" in html
