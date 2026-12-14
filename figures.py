"""Step 3 — the two README figures, from output/picks.csv.

    python figures.py --data path/to/opendata-basketball/data

figures/fig1_space_to_points.png   total space created -> points per chance (show vs drop)
figures/fig2_screener_ranking.png  screeners ranked by the measure, with shrinkage and 90% intervals
"""
import argparse
import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from analysis import MAIN, OUT, analysis_sample, load, screener_roles

warnings.filterwarnings("ignore")
FIG = Path("figures")
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
BLUE, ORANGE = "#257de0", "#f47230"          # show / drop ; roll / pop
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})


def player_names(data_root):
    names = {}
    for f in Path(data_root, "matches").glob("*/*_game_data.json"):
        g = json.loads(f.read_text(encoding="utf-8"))
        for team in ("homeTeam", "awayTeam"):
            for p in g[team]["players"]:
                names[p["playerId"]] = f"{p['firstName'][0]}. {p['lastName'].title()}"
    return names


def fig_space_to_points(ps):
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    ctrl = " + g_bh + C(location_type) + C(game_id)"
    for cov, color, label in (("show", BLUE, "Show (hedge)"), ("soft", ORANGE, "Drop (soft)")):
        d = ps[ps["screener_coverage"] == cov].dropna(subset=["g_bh"])
        d = d.assign(bin=pd.qcut(d[MAIN], 5, labels=False))
        b = d.groupby("bin").agg(x=(MAIN, "mean"), y=("points", "mean"),
                                 se=("points", lambda v: v.std() / np.sqrt(len(v))))
        ax.errorbar(b["x"], b["y"], yerr=1.96 * b["se"], fmt="o", ms=7, color=color,
                    ecolor=color, elinewidth=1.2, capsize=0, mec="white", mew=1.5, zorder=3)
        m = smf.ols(f"points ~ {MAIN}", d).fit()
        xs = np.linspace(d[MAIN].quantile(0.02), d[MAIN].quantile(0.98), 50)
        ax.plot(xs, m.params["Intercept"] + m.params[MAIN] * xs, color=color, lw=2, zorder=2)
        mc = smf.ols(f"points ~ {MAIN}{ctrl}", d).fit()
        lo, hi = mc.conf_int().loc[MAIN]
        ax.annotate(f"{label}: +{3 * mc.params[MAIN]:.2f} pts per 3 ft\n[{3 * lo:.2f}, {3 * hi:.2f}], n={len(d)}",
                    xy=(xs[-1], m.params["Intercept"] + m.params[MAIN] * xs[-1]),
                    xytext=(8, 0), textcoords="offset points", va="center", fontsize=8.5, color=INK)
    ax.set_xlabel("Space created by the screener (for himself + the most open teammate), ft")
    ax.set_ylabel("Points per chance")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_xlim(right=ax.get_xlim()[1] + 7)
    ax.set_title("More space created on the pick, more points on the possession",
                 loc="left", fontsize=11, color=INK, pad=12)
    fig.text(0.01, 0.005, "Dots: mean of each fifth of picks ±95% CI. Slopes in the labels control for game, court zone\n"
             "and the ball handler's own space. Space measured until the ball moves (max 2 s). 10 ACB games, SkillCorner data.",
             fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(FIG / "fig1_space_to_points.png")
    plt.close(fig)


def fig_screener_ranking(ps, names, roles, min_picks=15):
    m = smf.mixedlm(f"{MAIN} ~ C(screener_coverage) + C(location_type)", ps,
                    groups=ps["screener_id"]).fit(reml=True, method="lbfgs")
    s2b, s2w = float(m.cov_re.iloc[0, 0]), m.scale
    n = ps.groupby("screener_id").size()
    re = pd.Series({k: float(v.iloc[0]) for k, v in m.random_effects.items()})
    sd = np.sqrt(1 / (n / s2w + 1 / s2b))                       # posterior sd of each player effect
    t = pd.DataFrame({"effect": re, "sd": sd, "n": n}).loc[lambda d: d["n"] >= min_picks]
    t = t.sort_values("effect")
    t["role"] = t.index.map(roles).fillna("n/a")
    t["name"] = [f"{names.get(k, k)} ({int(c)})" for k, c in zip(t.index, t["n"])]

    fig, ax = plt.subplots(figsize=(7.2, 0.24 * len(t) + 1.6), dpi=150)
    y = np.arange(len(t))
    labels = {"roll": "Rolls (no threes in the 10 games)", "pop": "Pops (took threes)", "n/a": "Fewer than 5 shots"}
    for role, color in (("roll", BLUE), ("pop", ORANGE), ("n/a", INK2)):
        if not (t["role"] == role).any():
            continue
        s = t["role"] == role
        ax.hlines(y[s], t["effect"][s] - 1.645 * t["sd"][s], t["effect"][s] + 1.645 * t["sd"][s],
                  color=color, lw=2, alpha=0.45)
        ax.plot(t["effect"][s], y[s], "o", ms=7, color=color, mec="white", mew=1.5,
                label=labels[role])
    ax.axvline(0, color=INK2, lw=1, ls=(0, (3, 3)))
    ax.set_yticks(y, t["name"], fontsize=8)
    ax.set_xlabel("Space created vs. an average screener, ft per pick\n(same coverage and court zone)")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.legend(loc="lower right", frameon=False, fontsize=8.5)
    ax.set_title(f"Screeners with at least {min_picks} picks: estimate and 90% interval",
                 loc="left", fontsize=11, color=INK, pad=12)
    fig.text(0.01, 0.005, "Mixed model with the screener as a random effect: estimates are shrunk toward "
             "the average. In brackets: picks observed.", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(FIG / "fig2_screener_ranking.png")
    plt.close(fig)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="opendata-basketball/data")
    args = ap.parse_args()
    FIG.mkdir(exist_ok=True)
    picks, _, shots = load()
    ps = analysis_sample(picks)
    r, ids = screener_roles(shots)
    roles = dict(zip(ids, r))
    fig_space_to_points(ps)
    t = fig_screener_ranking(ps, player_names(args.data), roles)
    t.to_csv(OUT / "screener_estimates.csv")
    print(f"figures written to {FIG}/ ({len(t)} screeners in the ranking)")


if __name__ == "__main__":
    main()
