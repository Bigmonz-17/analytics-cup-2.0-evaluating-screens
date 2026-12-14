"""Animate one pick-and-roll from the tracking data (for visual checks and the video).

    python animate_pick.py --data opendata-basketball/data/matches --game 114086 --pick 5 --out pick.mp4

Attackers in blue, defenders in red; S = screener, BH = ball handler, D = their assigned defenders.
The title shows the time relative to the pick frame; the frame of the first ball event after the pick
(when the measure stops) is marked.
"""
import argparse
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation
from matplotlib.patches import Arc, Circle, Rectangle

BLUE, RED, BALL, INK2 = "#257de0", "#ec4647", "#f2a600", "#666666"
HOOP_X = 41.75   # hoop centre, ft from mid-court (FIBA 28 x 15 m court = 94 x 49 ft)


def load_pick_frames(root, gid, idx, k0, k1):
    with open(Path(root) / str(gid) / f"{gid}_dynamic_events.json", encoding="utf-8") as fh:
        ev = json.load(fh)
    p = ev["picks"][idx]
    need = set(range(p["frame"] + k0, p["frame"] + k1 + 1))
    frames = {}
    with gzip.open(Path(root) / str(gid) / f"{gid}_tracking_data.jsonl.gz", "rt") as fh:
        for line in fh:
            i = int(line[13:line.index(",")])
            if i in need:
                frames[i] = json.loads(line)
            elif i > p["frame"] + k1:
                break
    fams = ("passes", "shots", "turnovers", "fouls")
    after = [e.get("startFrame", e.get("frame")) - p["frame"] for f in fams for e in ev[f]
             if e.get("startFrame", e.get("frame")) is not None and e.get("startFrame", e.get("frame")) > p["frame"]]
    return p, frames, (min(after) if after else None)


def draw_half_court(ax, side):
    """Half court on the attacking side (side = +1 right, -1 left)."""
    ax.add_patch(Rectangle((0 if side > 0 else -47, -24.6), 47, 49.2, fill=False, ec=INK2, lw=1))
    hx = side * HOOP_X
    ax.add_patch(Circle((hx, 0), 0.75, fill=False, ec=INK2, lw=1))
    ax.add_patch(Rectangle((28 if side > 0 else -47, -8), 19, 16, fill=False, ec=INK2, lw=1))   # paint
    ax.add_patch(Arc((hx, 0), 2 * 22.15, 2 * 22.15, theta1=90 if side > 0 else -90,
                     theta2=270 if side > 0 else 90, ec=INK2, lw=1))


def animate(root, gid, idx, out, k0=-40, k1=60, title_extra=""):
    p, frames, k_ev = load_pick_frames(root, gid, idx, k0, k1)
    f0 = frames[p["frame"]]
    sx = next(g["xyz"][0] for g in f0["homePlayers"] + f0["awayPlayers"] if g["playerId"] == p["screenerId"])
    side = 1 if sx > 0 else -1
    team_att = "homePlayers" if any(g["playerId"] == p["ballhandlerId"] for g in f0["homePlayers"]) else "awayPlayers"
    tags = {p["screenerId"]: "S", p["ballhandlerId"]: "BH", p["screenerDefId"]: "D(S)", p["ballhandlerDefId"]: "D(BH)"}

    fig, ax = plt.subplots(figsize=(6.4, 6.4), dpi=110)

    def draw(k):
        ax.clear()
        ax.set_aspect("equal"); ax.axis("off")
        ax.set_xlim((0, 48) if side > 0 else (-48, 0)); ax.set_ylim(-26, 26)
        draw_half_court(ax, side)
        fr = frames.get(p["frame"] + k)
        if fr:
            for team in ("homePlayers", "awayPlayers"):
                col = BLUE if team == team_att else RED
                for g in fr[team]:
                    x, y = g["xyz"][0], g["xyz"][1]
                    big = g["playerId"] in tags
                    ax.scatter(x, y, s=170 if big else 90, c=col, edgecolors="white", linewidths=1.5, zorder=3)
                    if big:
                        ax.annotate(tags[g["playerId"]], (x, y), xytext=(6, 6), textcoords="offset points",
                                    fontsize=9, weight="bold", color=col)
            if fr.get("ball"):
                ax.scatter(fr["ball"]["xyz"][0], fr["ball"]["xyz"][1], s=40, c=BALL, edgecolors="black",
                           linewidths=0.5, zorder=4)
        state = "pick" if k == 0 else ("palla si muove" if (k_ev is not None and k >= k_ev) else "")
        ax.set_title(f"{title_extra}  t = {k / 25:+.1f} s  {state}", fontsize=10, loc="left")

    anim = FuncAnimation(fig, draw, frames=range(k0, k1 + 1), interval=40)
    anim.save(out, writer=FFMpegWriter(fps=12))   # ~half speed: easier to read
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="opendata-basketball/data/matches")
    ap.add_argument("--game", type=int, required=True)
    ap.add_argument("--pick", type=int, required=True)
    ap.add_argument("--out", default="pick.mp4")
    a = ap.parse_args()
    animate(a.data, a.game, a.pick, a.out)
