"""Corridor centring diagnosis from logs already on disk (no new simulation).

Pools every loop_corridor_*.csv in the folder (or the given labels) and prints, for candidate
steering neurons:
  1. tuning to the offset from the centre line: mean R, L, R-L and (R-L)/(R+L) spikes/s in 2 cm bins
     (t > 2 s, walking runs only) - is the signal monotonic all the way to the wall?
  2. the first 3 s of every run in 250 ms bins - the start transient
Usage (any environment with numpy):
    python ~/flyduck/bridge/corridor_report.py [--groups DNb05,LC4,LPLC4] [--labels cprobe,dnb05_b5]
"""
import argparse
import csv
import glob
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--groups", default="DNb05,LPLC4,LC4,DNp02,LT51")
ap.add_argument("--labels", default=None, help="comma list of run labels (default: all corridor logs)")
ap.add_argument("--dir", default=HERE)
ap.add_argument("--t-min", type=float, default=2.0)
args = ap.parse_args()
G = args.groups.split(",")

files = sorted(glob.glob(os.path.join(args.dir, "loop_corridor_*.csv")))
if args.labels:
    labs = args.labels.split(",")
    files = [f for f in files if any(os.path.basename(f).startswith(f"loop_corridor_{l}_") for l in labs)]
runs = {}
for f in files:
    name = os.path.basename(f)[len("loop_corridor_"):-4]
    rows = list(csv.DictReader(open(f)))
    if rows and "wiggle" not in name and float(rows[-1]["x"]) != float(rows[0]["x"]):
        runs[name] = rows
if not runs:
    raise SystemExit("no corridor walking logs found")
step = float(next(iter(runs.values()))[0]["t"])
print(f"{len(runs)} walking runs: {', '.join(runs)}\n")

# 1. offset tuning
edges = np.arange(-16, 18, 2)
print(f"1. tuning to offset (cm, + = right of centre; rows with t > {args.t_min} s; spikes/s)")
for g in G:
    if g + ":right" not in next(iter(runs.values()))[0]:
        print(f"   {g}: not in the logs")
        continue
    off, r, l = [], [], []
    for rows in runs.values():
        for row in rows:
            if float(row["t"]) > args.t_min:
                off.append(float(row["obs_a"]) * 100)
                r.append(int(row[g + ":right"]))
                l.append(int(row[g + ":left"]))
    off, r, l = np.array(off), np.array(r) / step, np.array(l) / step
    print(f"\n   {g}\n   {'offset':>9}{'n':>6}{'R':>8}{'L':>8}{'R-L':>8}{'(R-L)/(R+L)':>13}")
    for a, b in zip(edges[:-1], edges[1:]):
        m = (off >= a) & (off < b)
        if m.sum() < 25:                       # < 0.5 s of data
            continue
        R, Lm = r[m].mean(), l[m].mean()
        print(f"   {a:+3d}..{b:+3d}{m.sum():>6}{R:>8.1f}{Lm:>8.1f}{R - Lm:>+8.1f}"
              f"{(R - Lm) / max(R + Lm, 1e-9):>+13.2f}")

# 2. start transient
print(f"\n2. first 3 s, R-L spikes/s per 250 ms ({G[0]}), with the offset (cm) at the end of each bin")
nb = 12
print(f"   {'run':<22}" + "".join(f"{(k + 1) * 0.25:>7.2f}" for k in range(nb)))
for name, rows in runs.items():
    vals, offs = [], []
    for k in range(nb):
        sl = [x for x in rows if k * 0.25 < float(x["t"]) <= (k + 1) * 0.25]
        if not sl or G[0] + ":right" not in sl[0]:
            continue
        vals.append(sum(int(x[G[0] + ":right"]) - int(x[G[0] + ":left"]) for x in sl) / (len(sl) * step))
        offs.append(float(sl[-1]["obs_a"]) * 100)
    print(f"   {name:<22}" + "".join(f"{v:>+7.0f}" for v in vals))
    print(f"   {'  offset':<22}" + "".join(f"{o:>+7.1f}" for o in offs))
