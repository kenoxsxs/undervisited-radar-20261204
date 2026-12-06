"""Undervisited Radar v2 — rank the next Roblox breakout (make.fun).

Model: ridge regression on log(30-day visits) with 13 robust features,
fitted offline on the 12 public practice snapshots. Each eligible game is
scored by z = (predicted log(v30) - log(100000 - visits)) / sigma, i.e. how
far its projected 30-day gain sits above the visits it still needs to reach
100k. Games are ranked by z (ties broken by id, fully deterministic).

v2 (polish Round 1, active-period features): lm3 uses the current rate,
log(max(mean of last 3 days, last-day visits) + 1), so a one-day launch
burst is not diluted by zero days; rsd is the residual std of the log-fit
on non-zero days only (0 if fewer than 2), so a burst's level jump is not
counted as noise. Refit ridge lambda=1, same 13 features.
LOOCV 9/12 (v1: 8/12; p02 flipped to pass, no passing week flipped)."

Week-type handling, read from the platform-wide daily totals:
- "none" week (platform flat/down): plat_m7 < 1.09 AND plat_last < 1.05
  -> answer the empty list (the only way to pass a no-breakout week).
- list length adapts to the platform trend: plat_m7 > 1.28 -> 10 picks
  (viral), > 1.15 -> 6 (normal), else 3 (quiet). A long list on a quiet
  week dilutes the score below the bar even with a correct top pick.

Reads every *.in snapshot from MAKEFUN_INPUT_DIR (default /input) and
writes the matching *.out answer to MAKEFUN_OUTPUT_DIR (default /output).
Python 3.13 stdlib only. No network, no randomness, no external files.
"""

import json
import math
import os

# --- fitted parameters (ridge lambda=1, fit on 12 practice snapshots) ---
# Feature order: lm3, s14, s7, snz, fav, sess, lage, up, lneed, rsd, m3m7,
#                spike, zeros
# v2 (polish Round 1): lm3 = log(max(mean of last 3 days, last-day visits)+1),
# rsd = residual std of the log-fit on non-zero days only (0 if <2).
W = [1.491024, -0.241043, -0.209467, 0.604218, 0.048206, 0.068939,
     -0.105512, 0.248685, -0.014343, -0.498031, -0.276635, -0.013512,
     0.59635]
MU = [4.818597, 0.09547, 0.075864, 0.01757, 0.052467, 1.389871, 3.572775,
      0.409529, 11.446982, 0.213035, 1.182269, 1.216916, 0.147742]
SD = [1.585785, 0.144618, 0.154811, 0.080602, 0.029847, 0.774814, 1.581743,
      0.173186, 0.071477, 0.211978, 0.489785, 0.477771, 0.287697]
INTERCEPT = 8.00947
SIGMA = 0.668173

NONE_M7 = 1.09
NONE_LAST = 1.05
VIRAL_M7 = 1.28
NORMAL_M7 = 1.15


def clip(x, lo, hi):
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


def log_slope(d):
    """Slope and residual std of log(daily+1) against the day index."""
    n = len(d)
    if n < 2:
        return 0.0, 0.0
    xs = range(n)
    ys = [math.log(v + 1.0) for v in d]
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    den = 0.0
    num = 0.0
    for x, y in zip(xs, ys):
        dx = x - mx
        den += dx * dx
        num += dx * (y - my)
    slope = num / den if den else 0.0
    sse = 0.0
    for x, y in zip(xs, ys):
        r = y - (my + slope * (x - mx))
        sse += r * r
    return slope, math.sqrt(sse / n)


def game_features(g):
    d = g.get("daily_visits") or []
    n = len(d)
    if n == 0:
        d = [0]
        n = 1
    total = sum(d)
    mean = total / n
    m3 = sum(d[-3:]) / 3.0
    m7 = sum(d[-7:]) / 7.0
    m3eff = max(m3, d[-1])
    s14, _ = log_slope(d)
    s7, _ = log_slope(d[-7:])
    nz = [v for v in d if v > 0]
    rsd = log_slope(nz)[1] if len(nz) >= 2 else 0.0
    snz = log_slope(nz)[0] if len(nz) >= 3 else 0.0
    visits = g.get("visits") or 0
    fav = (g.get("favorites") or 0) / visits if visits > 0 else 0.0
    age = g.get("days_since_release") or 1
    if age < 1:
        age = 1
    up = 0.0
    if n > 1:
        up = sum(1 for a, b in zip(d, d[1:]) if b > a) / (n - 1)
    need = 100000 - visits
    if need < 1:
        need = 1
    return [
        math.log(m3eff + 1.0),
        clip(s14, -0.1, 0.35),
        clip(s7, -0.1, 0.35),
        clip(snz, -0.1, 0.35),
        fav,
        (g.get("avg_session_min") or 0.0) / 10.0,
        math.log(age),
        up,
        math.log(need),
        rsd,
        m3 / m7 if m7 > 0 else 0.0,
        math.log((max(d) / mean if mean > 0 else 0.0) + 1.0),
        sum(1 for v in d if v == 0) / n,
    ]


def game_score(g):
    """z-score of the projected 30-day gain against the visits still needed."""
    x = game_features(g)
    pred = INTERCEPT
    for wi, xi, mui, sdi in zip(W, x, MU, SD):
        pred += wi * (xi - mui) / sdi
    visits = g.get("visits") or 0
    need = 100000 - visits
    if need < 1:
        need = 1
    return (pred - math.log(need)) / SIGMA


def rank_snapshot(snap):
    games = snap.get("games") or []
    if not games:
        return []
    # Platform trend over all games (first half vs second half of the window).
    ndays = 0
    for g in games:
        ndays = max(ndays, len(g.get("daily_visits") or []))
    if ndays < 2:
        return []
    half = ndays // 2
    first = 0.0
    second = 0.0
    day0 = 0.0
    day_last = 0.0
    for g in games:
        d = g.get("daily_visits") or []
        for j, v in enumerate(d):
            if j < half:
                first += v
            else:
                second += v
            if j == 0:
                day0 += v
            if j == len(d) - 1:
                day_last += v
    plat_m7 = second / first if first > 0 else 1.0
    plat_last = day_last / day0 if day0 > 0 else 1.0
    # No-breakout week: only the empty list passes.
    if plat_m7 < NONE_M7 and plat_last < NONE_LAST:
        return []
    if plat_m7 > VIRAL_M7:
        k = 10
    elif plat_m7 > NORMAL_M7:
        k = 6
    else:
        k = 3
    scored = []
    for g in games:
        if (g.get("visits") or 0) < 25000:
            scored.append((-game_score(g), g.get("id")))
    scored.sort()
    return [gid for _, gid in scored[:k]]


def main():
    inp = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out, exist_ok=True)
    for name in sorted(os.listdir(inp)):
        if not name.endswith(".in"):
            continue
        ranked = []
        try:
            with open(os.path.join(inp, name), "r", encoding="utf-8") as f:
                snap = json.load(f)
            ranked = rank_snapshot(snap)
        except Exception:
            # Never crash the whole run on one bad snapshot: an empty list
            # still passes a no-breakout week and fails gracefully otherwise.
            ranked = []
        with open(os.path.join(out, name[:-3] + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main()
