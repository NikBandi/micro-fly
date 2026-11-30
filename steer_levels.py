"""Resting left-right level of a steering readout in different scenes (no new simulation).

The steering command uses (R - L - bias); bias should be the readout's level when nothing needs
avoiding. This prints, per run log, the mean R-L (spikes/s) after the first second, also with the
own-turning share removed (--rot-comp), so the levels of open walking and the corridor centre can
be compared and one bias chosen for both.

Usage (plain python3 is fine):
    python3 ~/flyduck/bridge/steer_levels.py [--group LC4] [--rot-comp 13.4] [CSV ...]
Default CSVs: open walks of the LC4 walk trials and the corridor centre runs.
"""
import argparse
import csv
import glob
import math
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--group", default="LC4")
ap.add_argument("--rot-comp", type=float, default=13.4)
ap.add_argument("--t-min", type=float, default=1.0)
ap.add_argument("csvs", nargs="*")
args = ap.parse_args()

files = args.csvs or (sorted(glob.glob(os.path.join(HERE, "loop_none_m2*lc4*_open*.csv")))
                      + sorted(glob.glob(os.path.join(HERE, "loop_corridor_cprobe2_centre.csv")))
                      + sorted(glob.glob(os.path.join(HERE, "loop_corridor_lc4c_g*_centre.csv"))))
if not files:
    raise SystemExit("no run logs found - pass CSV paths")

G = args.group
print(f"{'run':<34}{'R-L':>8}{'turning':>9}{'R-L minus':>11}{'R+L':>8}{'off cm':>8}")
print(f"{'':<34}{'/s':>8}{'deg/s':>9}{'own turn':>11}{'/s':>8}{'':>8}")
levels = {}
for f in files:
    rows = list(csv.DictReader(open(f)))
    if not rows or G + ":right" not in rows[0]:
        print(f"{os.path.basename(f):<34}no {G} columns")
        continue
    step = float(rows[0]["t"])
    rows = [r for r in rows if float(r["t"]) > args.t_min]
    rl = [(int(r[G + ":right"]) - int(r[G + ":left"])) / step for r in rows]
    tot = [(int(r[G + ":right"]) + int(r[G + ":left"])) / step for r in rows]
    yaw = [math.radians(float(r["yaw_deg"])) for r in rows]
    unw = [0.0]
    for a, b in zip(yaw, yaw[1:]):
        unw.append(unw[-1] + (b - a + math.pi) % (2 * math.pi) - math.pi)
    rate = math.degrees(unw[-1]) / (float(rows[-1]["t"]) - float(rows[0]["t"]))
    m = statistics.mean(rl)
    comp = m - args.rot_comp * rate
    off = statistics.mean(float(r["obs_a"]) for r in rows) * 100 if "corridor" in f else float("nan")
    name = os.path.basename(f)[5:-4]
    kind = "open" if "_none_" in f else "corridor"
    levels.setdefault(kind, []).append(comp)
    print(f"{name:<34}{m:>+8.1f}{rate:>+9.2f}{comp:>+11.1f}{statistics.mean(tot):>8.0f}"
          f"{'' if off != off else f'{off:+.1f}':>8}")

print(f"\n(turning = mean own turning rate; 'minus own turn' = R-L - {args.rot_comp} x turning, the level "
      f"the steering sees; off = mean offset from the corridor centre)")
if "open" in levels and "corridor" in levels:
    o, c = statistics.mean(levels["open"]), statistics.mean(levels["corridor"])
    print(f"open walking level {o:+.1f}, corridor centre level {c:+.1f} -> one bias for both: "
          f"{(o + c) / 2:.1f} (current 11.6)")
