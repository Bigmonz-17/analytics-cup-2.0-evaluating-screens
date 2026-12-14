"""Step 2 — the results of the project, from output/picks.csv.

    python analysis.py

Prints:
  1. the screen does not free the ball handler (pick vs isolation, nearest defender)
  2. who gets the space: screener role (pop/roll) x coverage (show/soft)
  3. the pre-registered test: total space -> points against the show, with controls
  4. how many picks are needed to tell screeners apart (mixed model + split-half)
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")   # statsmodels convergence chatter
OUT = Path("output")
MAIN = "g_tot_c"      # main measure: window closed at the first ball event (max 2 s)


def analysis_sample(picks):
    """Show/soft picks (the two coverages with enough cases) with the measure available."""
    return picks[picks["screener_coverage"].isin(["show", "soft"]) & picks[MAIN].notna()].copy()


def load():
    picks = pd.read_csv(OUT / "picks.csv")
    isos = pd.read_csv(OUT / "isolations.csv")
    shots = pd.read_csv(OUT / "shots.csv")
    return picks, isos, shots


def screener_roles(shots, min_shots=5):
    """pop = took at least one three in the 10 games, roll = never (>= min_shots shots)."""
    s = shots.groupby("shooter_id")["three"].agg(["size", "sum"])
    s = s[s["size"] >= min_shots]
    return np.where(s["sum"] > 0, "pop", "roll"), s.index


def slope3(df, y, x, controls=""):
    """OLS slope of y on x, per 3 feet, with 95% CI."""
    m = smf.ols(f"{y} ~ {x}{controls}", df).fit()
    lo, hi = m.conf_int().loc[x]
    return 3 * m.params[x], 3 * lo, 3 * hi


def variance_split(df, measure):
    """Mixed model: measure ~ coverage + zone + (1 | screener). Returns sigma_b, sigma_w, picks for 0.7."""
    m = smf.mixedlm(f"{measure} ~ C(screener_coverage) + C(location_type)", df,
                    groups=df["screener_id"]).fit(reml=True, method="lbfgs")
    s2b, s2w = float(m.cov_re.iloc[0, 0]), m.scale
    return m, np.sqrt(s2b), np.sqrt(s2w), s2w / s2b * 0.7 / 0.3


def split_half(df, measure, min_picks=20):
    """Correlation between odd and even picks of the same screener (residual vs coverage median)."""
    med = df.groupby("screener_coverage")[measure].transform("median")
    d = df.assign(res=df[measure] - med).sort_values(["game_id", "pick_idx"])
    pairs = [(g["res"].iloc[0::2].mean(), g["res"].iloc[1::2].mean())
             for _, g in d.groupby("screener_id") if len(g) >= min_picks]
    a, b = zip(*pairs)
    r = np.corrcoef(a, b)[0, 1]
    n_half = min_picks / 2
    sb = r / (2 - r) if r > 0 else float("nan")          # Spearman-Brown to full length
    picks_07 = (0.7 / 0.3) / (r / (1 - r)) * n_half if r > 0 else float("nan")
    return len(pairs), r, picks_07


def main():
    picks, isos, shots = load()
    # analysis sample: show/soft picks with all measures available
    ps = analysis_sample(picks)
    show = ps[ps["screener_coverage"] == "show"]

    print("=" * 72)
    print("1. THE SCREEN DOES NOT FREE THE BALL HANDLER (nearest defender, 0/+25)")
    for name, v in (("picks", picks["g_bh"]), ("isolations", isos["g_bh"])):
        v = v.dropna()
        print(f"   {name:<11} n={len(v):>5}  median gain {v.median():4.1f} ft  share > 3 ft {np.mean(v > 3):4.0%}")
    for name, v in (("picks", picks["g_bh_assigned"]), ("isolations", isos["g_bh_assigned"])):
        v = v.dropna()
        print(f"   (assigned defender) {name:<11} median {v.median():4.1f}  share > 3 ft {np.mean(v > 3):4.0%}")

    print("\n2. WHO GETS THE SPACE — screener role x coverage (mean gain, ft, ±95%)")
    roles, ids = screener_roles(shots)
    ps["role"] = ps["screener_id"].map(dict(zip(ids, roles)))
    print(f"   {'coverage':<9}{'role':<6}{'n':>5}{'screener':>15}{'ball handler':>15}{'best teammate':>15}{'total':>15}")
    for cov in ("show", "soft"):
        for role in ("roll", "pop"):
            g = ps[(ps["screener_coverage"] == cov) & (ps["role"] == role)]
            cells = []
            for col in ("g_scr_c", "g_bh", "g_mates_c", MAIN):
                v = g[col].dropna()
                cells.append(f"{v.mean():6.2f} ±{1.96 * v.std() / np.sqrt(len(v)):.2f}")
            print(f"   {cov:<9}{role:<6}{len(g):>5}" + "".join(f"{c:>15}" for c in cells))

    print("\n3. PRE-REGISTERED TEST — total space -> points per chance, per 3 ft (95% CI)")
    ctrl = " + g_bh + C(location_type) + C(game_id)"
    for label, df, x, c in (
        ("show, fixed 2 s window, no controls", show, "g_tot", ""),
        ("show, fixed 2 s window, controls", show, "g_tot", ctrl),
        ("show, MAIN (closed window), no controls", show, MAIN, ""),
        ("show, MAIN (closed window), controls", show, MAIN, ctrl),
        ("soft, MAIN (closed window), controls", ps[ps["screener_coverage"] == "soft"], MAIN, ctrl),
    ):
        b, lo, hi = slope3(df.dropna(subset=["g_bh"]), "points", x, c)
        star = " *" if lo > 0 or hi < 0 else ""
        print(f"   {label:<42} n={len(df):>4}  {b:+.3f} [{lo:+.3f}, {hi:+.3f}]{star}")

    b, _, _ = slope3(show.dropna(subset=["g_bh"]), "points", MAIN, ctrl)
    q1, q3 = show[MAIN].quantile([0.25, 0.75])
    print(f"   in practice (show): bottom vs top quarter of {MAIN} = {q1:.1f} vs {q3:.1f} ft"
          f" -> {b / 3 * (q3 - q1):+.2f} points per chance (mean points per chance {show['points'].mean():.2f})")
    m = smf.ols(f"points ~ {MAIN} * C(screener_coverage){ctrl}", ps.dropna(subset=["g_bh"])).fit()
    k = f"{MAIN}:C(screener_coverage)[T.soft]"
    lo, hi = m.conf_int().loc[k]
    print(f"   difference drop - show (interaction)        {3 * m.params[k]:+.3f} [{3 * lo:+.3f}, {3 * hi:+.3f}]"
          f"  p={m.pvalues[k]:.2f}")

    print("\n3b. ROBUSTNESS of the main result (controls as above, per 3 ft)")
    d0 = ps.dropna(subset=["g_bh"]).assign(
        lost=lambda d: d["chance_outcome"].isin(["TO", "Out of Bounds"]).astype(int),
        later_points=lambda d: d["points"] - d["first_shot_points"])
    print(f"   corr(window length, {MAIN}) = {d0[['window_c', MAIN]].corr().iloc[0, 1]:.2f}; "
          f"corr(window length, points) = {d0[['window_c', 'points']].corr().iloc[0, 1]:.2f}")
    for cov in ("show", "soft"):
        d = d0[d0["screener_coverage"] == cov]
        shots_ = d.dropna(subset=["first_shot_points"])
        rows = [("+ window length as control", d, "points", MAIN, " + window_c" + ctrl),
                ("same-instant total (g_tot_sync_c)", d, "points", "g_tot_sync_c", ctrl),
                ("P(turnover)", d, "lost", MAIN, ctrl),
                ("points of the first shot", shots_, "first_shot_points", MAIN, ctrl),
                ("later points (FT, putbacks)", shots_, "later_points", MAIN, ctrl),
                ("shot quality of the first shot", shots_, "shot_quality", MAIN, ctrl)]
        for label, df, y, x, c in rows:
            b, lo, hi = slope3(df, y, x, c)
            star = " *" if lo > 0 or hi < 0 else ""
            print(f"   {cov:<5}{label:<38} n={len(df):>4}  {b:+.3f} [{lo:+.3f}, {hi:+.3f}]{star}")

    print("\n4. TELLING SCREENERS APART — mixed model: measure ~ coverage + zone + (1 | screener)")
    m = smf.mixedlm(f"{MAIN} ~ C(screener_coverage) + C(location_type) + C(game_id)", ps,
                    groups=ps["screener_id"]).fit(reml=True, method="powell")
    s2b, s2w = float(m.cov_re.iloc[0, 0]), m.scale
    print(f"   {MAIN} with game fixed effects: sigma_b={np.sqrt(s2b):.2f} sigma_w={np.sqrt(s2w):.2f}"
          f" -> picks for reliability 0.7: {s2w / s2b * 0.7 / 0.3:.0f}")
    for meas in ("g_tot", MAIN):
        m, sb, sw, n07 = variance_split(ps, meas)
        n, r, n07_split = split_half(ps, meas)
        print(f"   {meas:<8} screeners={ps['screener_id'].nunique()}  sigma_b={sb:.2f}  sigma_w={sw:.2f}"
              f"  -> picks for reliability 0.7: {n07:.0f}  | split-half ({n} players >= 20 picks): r={r:.2f}"
              f" -> ~{n07_split:.0f} picks")
    m, *_ = variance_split(ps, MAIN)
    ci = m.conf_int()
    print(f"   fixed effects for {MAIN} (ft):")
    for k in m.fe_params.index:
        print(f"      {k:<34}{m.fe_params[k]:6.2f} [{ci.loc[k, 0]:6.2f}, {ci.loc[k, 1]:6.2f}]")


def contact_section(picks):
    """Descriptive only (no test on points): did the screen hit the ball handler's defender?"""
    order = ["contact", "grazed", "empty"]
    print("\n5. CONTACT — min distance screener vs ball handler's defender, frames -10/+10 "
          "(contact < 3 ft, grazed 3-6, empty > 6)")
    t = pd.crosstab(picks["ball_handler_coverage"], picks["contact"], normalize="index")[order]
    for cov in ("over", "under", "switch"):
        print(f"   {cov:<7} n={int((picks['ball_handler_coverage'] == cov).sum()):>5}  "
              + "  ".join(f"{c} {t.loc[cov, c]:4.0%}" for c in order))
    d = analysis_sample(picks)
    d = d[d["ball_handler_coverage"] == "over"]
    print(f"   space created ({MAIN}) by class, over only:")
    for c in order:
        v = d.loc[d["contact"] == c, MAIN]
        print(f"      {c:<8} n={len(v):>4}  {v.mean():5.2f} ±{1.96 * v.std() / np.sqrt(len(v)):.2f} ft")


if __name__ == "__main__":
    main()
    contact_section(load()[0])
