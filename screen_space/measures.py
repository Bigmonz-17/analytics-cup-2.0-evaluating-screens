"""Space measures for pick-and-roll actions, computed from SkillCorner broadcast tracking.

All distances are in feet. A "gain" is the largest separation reached in the window
[0, end] after the pick frame, minus the separation at the reference frame (-5).
Separation is always measured from the NEAREST opposing defender, frame by frame
(not from the assigned defender): after a switch or a hard hedge the assigned
defender may be far away while another one is on top of the player.
"""
import math

REF = -5          # reference frame relative to the pick frame (~0.2 s before)
END_BH = 25       # window for the ball handler (1 s)
END_LONG = 50     # max window for screener and teammates (2 s)


def position(frame, player_id):
    """(x, y) of a player in a tracking frame, or None if absent."""
    for p in frame["homePlayers"] + frame["awayPlayers"]:
        if p["playerId"] == player_id:
            return p["xyz"][0], p["xyz"][1]
    return None


def nearest_defender_distance(frame, player_id):
    """Distance from player_id to the closest player of the other team, or None."""
    for own, other in (("homePlayers", "awayPlayers"), ("awayPlayers", "homePlayers")):
        if any(p["playerId"] == player_id for p in frame[own]):
            here = position(frame, player_id)
            d = [math.dist(here, (p["xyz"][0], p["xyz"][1])) for p in frame[other]]
            return min(d) if d else None
    return None


def assigned_distance(frame, attacker, defender):
    """Distance between an attacker and a specific defender, or None."""
    a, d = position(frame, attacker), position(frame, defender)
    return math.dist(a, d) if (a and d) else None


def gain(frames, pick_frame, dist_fn, end, ref=REF):
    """Max of dist_fn over frames [0, end] minus its value at `ref`.

    frames: dict frameIdx -> tracking frame; dist_fn: frame -> distance or None.
    Returns (gain, frame offset of the max) or (None, None).
    """
    f = frames.get(pick_frame + ref)
    before = dist_fn(f) if f else None
    if before is None:
        return None, None
    after = {}
    for k in range(0, end + 1):
        f = frames.get(pick_frame + k)
        s = dist_fn(f) if f else None
        if s is not None:
            after[k] = s
    if not after:
        return None, None
    kmax = max(after, key=after.get)
    return after[kmax] - before, kmax


def teammates(frame, ball_handler, screener):
    """Ids of the three other attackers (same team as the ball handler)."""
    for side in ("homePlayers", "awayPlayers"):
        if any(p["playerId"] == ball_handler for p in frame[side]):
            return [p["playerId"] for p in frame[side]
                    if p["playerId"] not in (ball_handler, screener)]
    return []
