"""Step 1 — build one row per pick (and per isolation) with all space measures.

Reads the 10 games of the SkillCorner open data (tracking + Dynamic Events) and writes
    output/picks.csv        one row per pick-and-roll (1,520 rows)
    output/isolations.csv   one row per isolation (180 rows), used as a baseline

Usage:
    python build_measures.py --data path/to/opendata-basketball/data/matches

Runtime: a few minutes (each tracking file is decompressed once).
"""
import argparse
import csv
import gzip
import json
from pathlib import Path

from screen_space.measures import (END_BH, END_LONG, REF, assigned_distance, gain,
                                   nearest_defender_distance, teammates)

GAMES = [114086, 114099, 114169, 114234, 114243, 178442, 179612, 184439, 188630, 191313]
BALL_EVENT_FAMILIES = ("passes", "shots", "turnovers", "fouls")
CONTACT_WINDOW = (-10, 10)      # frames around the pick where the ball handler's defender meets the screen
CONTACT_THRESHOLDS = (3, 6)     # ft between centres: < 3 contact, 3-6 grazed, > 6 empty ("screening air")


def load_frames(path, needed):
    """Read only the tracking frames whose frameIdx is in `needed`."""
    frames = {}
    with gzip.open(path, "rt") as fh:
        for line in fh:
            # each line starts with {"frameIdx": N, ... -> cheap pre-filter before json.loads
            idx = int(line[13:line.index(",")])
            if idx in needed:
                frames[idx] = json.loads(line)
    return frames


def first_ball_event(event_frames, pick_frame):
    """Frames from the pick to the first pass/shot/turnover/foul after it (None if none)."""
    after = [f - pick_frame for f in event_frames if f > pick_frame]
    return min(after) if after else None


def sync_total(frames, p0, scr, mates, end):
    """max over k in [0, end] of [screener gain at k + max over teammates of their gain at k]."""
    f = frames.get(p0 + REF)
    if not f:
        return None
    base = {pid: nearest_defender_distance(f, pid) for pid in [scr] + mates}
    if base[scr] is None:
        return None
    best = None
    for k in range(0, end + 1):
        f = frames.get(p0 + k)
        if not f:
            continue
        s = nearest_defender_distance(f, scr)
        m = [nearest_defender_distance(f, pid) - base[pid] for pid in mates
             if base[pid] is not None and nearest_defender_distance(f, pid) is not None]
        if s is None or not m:
            continue
        v = (s - base[scr]) + max(m)
        best = v if best is None else max(best, v)
    return best


def process_game(root, gid):
    with open(root / str(gid) / f"{gid}_dynamic_events.json", encoding="utf-8") as fh:
        ev = json.load(fh)
    picks, isos = ev["picks"], ev["isolations"]

    chances = {c["id"]: c for c in ev["chances"]}
    first_shot = {}
    for s in sorted(ev["shots"], key=lambda s: s["startFrame"]):
        first_shot.setdefault(s["chanceId"], s)
    event_frames = sorted(e.get("startFrame", e.get("frame"))
                          for fam in BALL_EVENT_FAMILIES for e in ev[fam]
                          if e.get("startFrame", e.get("frame")) is not None)

    needed = {p["frame"] + k for p in picks for k in range(min(REF, CONTACT_WINDOW[0]), END_LONG + 1)} | \
             {i["startFrame"] + k for i in isos for k in range(REF, END_BH + 1)}
    frames = load_frames(root / str(gid) / f"{gid}_tracking_data.jsonl.gz", needed)

    pick_rows = []
    for idx, p in enumerate(picks):
        p0, bh, scr = p["frame"], p["ballhandlerId"], p["screenerId"]
        near = lambda pid: (lambda f: nearest_defender_distance(f, pid))

        # ball handler (window 0/+25) — nearest and assigned defender
        g_bh, _ = gain(frames, p0, near(bh), END_BH)
        g_bh_assigned, _ = gain(frames, p0, lambda f: assigned_distance(f, bh, p["ballhandlerDefId"]), END_BH)

        f0 = frames.get(p0)
        mates = teammates(f0, bh, scr) if f0 else []
        k_ev = first_ball_event(event_frames, p0)
        end_c = END_LONG if k_ev is None else max(0, min(END_LONG, k_ev - 1))

        out = {}
        for tag, end in (("", END_LONG), ("_c", end_c)):
            g_scr, _ = gain(frames, p0, near(scr), end)
            g_m = [gain(frames, p0, near(m), end)[0] for m in mates]
            g_m = [x for x in g_m if x is not None]
            g_mates = max(g_m) if g_m else None
            out["g_scr" + tag] = g_scr
            out["g_mates" + tag] = g_mates
            out["g_tot" + tag] = (g_scr + g_mates) if (g_scr is not None and g_mates is not None) else None

        # did the screen hit the ball handler's defender? min centre distance around the pick
        dmin = [assigned_distance(frames[p0 + k], scr, p["ballhandlerDefId"])
                for k in range(CONTACT_WINDOW[0], CONTACT_WINDOW[1] + 1) if (p0 + k) in frames]
        dmin = [x for x in dmin if x is not None]
        out["screen_min_dist"] = min(dmin) if dmin else None
        out["contact"] = (None if not dmin else "contact" if min(dmin) < CONTACT_THRESHOLDS[0]
                          else "grazed" if min(dmin) <= CONTACT_THRESHOLDS[1] else "empty")

        # robustness: same-instant version (screener + best teammate gains taken at the SAME frame)
        out["g_tot_sync_c"] = sync_total(frames, p0, scr, mates, end_c)

        chance = chances.get(p["chanceId"], {})
        shot = first_shot.get(p["chanceId"])
        pick_rows.append({
            "game_id": gid, "pick_idx": idx, "frame": p0, "chance_id": p["chanceId"],
            "screener_id": scr, "ball_handler_id": bh,
            "screener_coverage": p["scrDefType"], "ball_handler_coverage": p["bhrDefType"],
            "location_type": p["locationType"],
            "g_bh": g_bh, "g_bh_assigned": g_bh_assigned,
            **out,
            "frames_to_ball_event": k_ev, "window_c": end_c, "n_mates": len(mates),
            "chance_outcome": chance.get("outcome"), "points": chance.get("ptsScored"),
            "shot_quality": shot["shotQuality"] if shot else None,
            "first_shot_points": ((3 if shot["three"] else 2) * int(bool(shot["outcome"]))) if shot else None,
        })

    iso_rows = []
    for idx, i in enumerate(isos):
        g, _ = gain(frames, i["startFrame"], lambda f, b=i["ballhandlerId"]: nearest_defender_distance(f, b), END_BH)
        g_a, _ = gain(frames, i["startFrame"],
                      lambda f, b=i["ballhandlerId"], d=i["ballhandlerDefId"]: assigned_distance(f, b, d), END_BH)
        iso_rows.append({"game_id": gid, "iso_idx": idx, "ball_handler_id": i["ballhandlerId"],
                         "g_bh": g, "g_bh_assigned": g_a})

    shots = [{"game_id": gid, "shooter_id": s["shooterId"], "three": bool(s["three"])} for s in ev["shots"]]
    return pick_rows, iso_rows, shots


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="opendata-basketball/data/matches",
                    help="folder with one sub-folder per game (default: %(default)s)")
    ap.add_argument("--out", default="output")
    args = ap.parse_args()
    root, out = Path(args.data), Path(args.out)
    out.mkdir(exist_ok=True)

    all_picks, all_isos, all_shots = [], [], []
    for gid in GAMES:
        p, i, s = process_game(root, gid)
        all_picks += p; all_isos += i; all_shots += s
        print(f"{gid}: {len(p)} picks, {len(i)} isolations")
    write_csv(out / "picks.csv", all_picks)
    write_csv(out / "isolations.csv", all_isos)
    write_csv(out / "shots.csv", all_shots)
    print(f"done: {len(all_picks)} picks, {len(all_isos)} isolations -> {out}/")


if __name__ == "__main__":
    main()
