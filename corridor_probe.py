"""Corridor centring: which fly-brain neurons tell the duck how close each wall is?

Walking forward, the nearer wall slides past faster (front-to-back optic flow), so a neuron type that
sums front-to-back motion on each side (the HS cells, and what they feed) should fire more on the
near-wall side. Turning away from that side centres the duck - like bees and flies balancing the
flow on their two eyes.

Catch: the duck's OWN turning also makes front-to-back flow on one eye (turning left -> the right
eye sees the world slide backwards), and with the "turn away" rule that pushes it to keep turning.
Flies cancel this with an efference copy / haltere signal. The spin runs measure the effect so it
can be subtracted (--rot-comp).

Runs (default, no steering; duck walks with heading hold, escapes only logged):
  left start / centre / right start   walk 8 s, starting --offset m left of / on / right of centre
  wiggle                               stand in the corridor centre turning left/right (+-0.6 rad/s,
                                       2 s period, 6 s) - how much does its own turning move R-L?
With --steer ... (passed through to fly_loop.py) the wiggle is skipped and the table shows whether
the duck comes back to the centre.

Usage (duck environment, from ~/flyduck/microduck_rl):
    uv run python ~/flyduck/bridge/corridor_probe.py                    # 5 runs, probe
    uv run python ~/flyduck/bridge/corridor_probe.py --label hs --steer HSE,HSN,HSS \\
        --steer-gain G --steer-bias B --rot-comp C                       # 3 runs, steering
    uv run python ~/flyduck/bridge/corridor_probe.py --summary-only [--label ...]
Output: corridor_<label>.csv (per group sensitivities) + table; per-run loop_corridor_<label>_*.mp4/.csv
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--duration", type=float, default=8.0)
ap.add_argument("--walk", type=float, default=0.3)
ap.add_argument("--offset", type=float, default=0.06, help="start offset (m) for the left/right runs")
ap.add_argument("--spin", type=float, default=0.6, help="yaw command amplitude (rad/s) of the wiggle run")
ap.add_argument("--spin-period", type=float, default=2.0)
ap.add_argument("--spin-duration", type=float, default=6.0)
ap.add_argument("--no-spins", action="store_true", help="skip the wiggle run (default when steering)")
ap.add_argument("--target-yaw", type=float, default=0.4,
                help="for the suggested gain: rad/s of steering at the start offset")
ap.add_argument("--label", default="cprobe", help="names the runs (loop_corridor_<label>_*)")
ap.add_argument("--summary-only", action="store_true")
ap.add_argument("--out", default=HERE)
args, passthrough = ap.parse_known_args()
steering = any(a.startswith("--steer") for a in passthrough)

L = args.label
COMMON = ["--scenario", "corridor", "--eye-gain", "2", "--step-ms", "20", "--threshold", "2",
          "--no-escape", "--out", args.out]
o = args.offset
runs = [("left start", f"{L}_left", ["--corridor-offset", f"{-o}"]),
        ("centre", f"{L}_centre", ["--corridor-offset", "0"]),
        ("right start", f"{L}_right", ["--corridor-offset", f"{o}"])]
runs = [(n, tag, ex + ["--walk", str(args.walk), "--duration", str(args.duration)] + passthrough)
        for n, tag, ex in runs]
if not (steering or args.no_spins):
    runs += [("wiggle", f"{L}_wiggle", ["--corridor-offset", "0", "--walk", "0", "--turn", str(args.spin),
                                        "--turn-period", str(args.spin_period),
                                        "--duration", str(args.spin_duration)] + passthrough)]

if not args.summary_only:
    t_all = time.time()
    for k, (name, tag, extra) in enumerate(runs, 1):
        cmd = [sys.executable, os.path.join(HERE, "fly_loop.py"), "--tag", tag] + COMMON + extra
        print(f"\n##### run {k}/{len(runs)}: {name}   [{(time.time() - t_all) / 60:.0f} min so far]",
              flush=True)
        r = subprocess.run(cmd, stdout=subprocess.DEVNULL)
        if r.returncode != 0:
            print(f"   run failed (exit {r.returncode}); continuing", flush=True)

res, logs = {}, {}
for name, tag, _ in runs:
    pj = os.path.join(args.out, f"result_corridor_{tag}.json")
    pc = os.path.join(args.out, f"loop_corridor_{tag}.csv")
    if os.path.exists(pj) and os.path.exists(pc):
        res[name] = json.load(open(pj))
        logs[name] = list(csv.DictReader(open(pc)))

print(f"\n=== corridor {L} ({' '.join(passthrough) or 'no steering'}) ===")
print(f"{'run':<13}{'outcome':<16}{'wall gap':>9}{'start off':>10}{'end off':>9}{'last 2 s':>9}"
      f"{'forward':>9}{'turned':>8}  fell")
for name, tag, _ in runs:
    d = res.get(name)
    if d is None:
        print(f"{name:<13}MISSING (run failed?)")
        continue
    print(f"{name:<13}{d['outcome']:<16}{d['obstacle_gap_cm']:>+8.1f} {d['start_off_cm']:>+9.1f}"
          f"{d['end_off_cm']:>+9.1f}{d['last2s_off_cm']:>+9.1f}{d['end_x_cm']:>9.0f}"
          f"{d['turned_deg']:>+8.0f}  {d['fell']}")
print("  (cm; off = eyes' distance from the centre line, + = right; wall gap = closest the duck's body "
      "came to a wall)")

# offset per second for the walking runs (does it come back to the centre?)
walk_names = [n for n in ("left start", "centre", "right start") if n in logs]
if walk_names:
    print("\noff-centre (cm) at the end of each second:")
    print(f"{'run':<13}" + "".join(f"{s + 1:>6}s" for s in range(int(args.duration))))
    for n in walk_names:
        lg = logs[n]
        vals = []
        for s in range(int(args.duration)):
            sl = [r for r in lg if s < float(r["t"]) <= s + 1]
            vals.append(f"{float(sl[-1]['obs_a']) * 100:>+7.1f}" if sl else "      -")
        print(f"{n:<13}" + "".join(vals))
if steering:
    print("\nsteering signal (R-L spikes/s after bias + rotation compensation) mean per second:")
    for n in walk_names:
        lg = logs[n]
        vals = []
        for s in range(int(args.duration)):
            sl = [float(r["steer_sig"]) for r in lg if s < float(r["t"]) <= s + 1]
            vals.append(f"{np.mean(sl):>+7.0f}" if sl else "      -")
        print(f"{n:<13}" + "".join(vals))
    raise SystemExit

# --- sensitivities per readout group --------------------------------------------------------
if not logs:
    raise SystemExit("no runs found")
first = next(iter(logs.values()))[0]
base = sorted({k.split(":")[0] for k in first if k.endswith(":right") and not k.startswith("eye_")})
combos = {"HS (HSE+HSN+HSS)": ["HSE", "HSN", "HSS"], "HSE+HSN": ["HSE", "HSN"]}
cands = {g: [g] for g in base}
cands.update({k: v for k, v in combos.items() if all(x in base for x in v)})
step = float(first["t"])                       # seconds per row (step-ms)


def rl_series(lg, members, t_min):
    rows = [r for r in lg if float(r["t"]) > t_min]
    v = np.array([sum(int(r[m + ":right"]) - int(r[m + ":left"]) for m in members) for r in rows], float)
    return rows, v / step                       # spikes/s per row


def mean_rate(lg, members, t_min):
    rows = [r for r in lg if float(r["t"]) > t_min]
    return np.mean([sum(int(r[m + ":right"]) + int(r[m + ":left"]) for m in members) for r in rows]) / step


def yaw_rate(lg, t_min):
    rows = [r for r in lg if float(r["t"]) > t_min]
    y = np.unwrap(np.radians([float(r["yaw_deg"]) for r in rows]))
    return np.degrees(y[-1] - y[0]) / (float(rows[-1]["t"]) - float(rows[0]["t"]))


win = max(1, int(round(0.3 / step)))           # 300 ms steering window
out_rows = []
have = lambda *ns: all(n in logs for n in ns)
off_cm = {}
for n in walk_names:
    off_cm[n] = np.mean([float(r["obs_a"]) for r in logs[n] if float(r["t"]) > 1.0]) * 100
wig = None
if "wiggle" in logs:
    wrows = [r for r in logs["wiggle"] if float(r["t"]) > 0.5]
    wy = np.array([float(r["yaw_rate"]) for r in wrows])          # same 300 ms window as steering
    woff = np.array([float(r["obs_a"]) * 100 for r in wrows])
    wig = (wrows, wy, woff)
    print(f"\nwiggle: own turning rate (300 ms window) ranged {wy.min():+.0f} .. {wy.max():+.0f} deg/s, "
          f"head stayed {woff.min():+.1f} .. {woff.max():+.1f} cm off centre")
print(f"mean offsets {', '.join(f'{k} {v:+.1f} cm' for k, v in off_cm.items())}")

print(f"\n{'group':<18}{'centre R-L':>11}{'per cm':>9}{'per deg/s':>11}{'noise':>8}{'SNR':>7}"
      f"{'R+L/s':>8}   (spikes/s; walking runs from 1 s)")
for gname, mem in cands.items():
    row = {"group": gname}
    if "centre" in logs:
        _, v = rl_series(logs["centre"], mem, 1.0)
        row["centre_RL"] = float(v.mean())
        # noise of the 300 ms steering average around its mean
        k = len(v) // win
        row["noise"] = float(v[:k * win].reshape(k, win).mean(1).std()) if k > 2 else float("nan")
        row["rate"] = float(mean_rate(logs["centre"], mem, 1.0))
    if have("left start", "right start"):
        a = rl_series(logs["right start"], mem, 1.0)[1].mean()
        b = rl_series(logs["left start"], mem, 1.0)[1].mean()
        row["per_cm"] = float((a - b) / (off_cm["right start"] - off_cm["left start"]))
    if wig is not None:
        # R-L averaged over the same trailing window as the logged turning rate, regressed on both
        # the turning rate and the head's offset (it wobbles a little while turning in place)
        wrows, wy, woff = wig
        _, v = rl_series(logs["wiggle"], mem, 0.0)
        vw = np.convolve(v, np.ones(win) / win)[:len(v)][-len(wrows):]
        X = np.column_stack([np.ones_like(wy), wy, woff])
        coef = np.linalg.lstsq(X, vw, rcond=None)[0]
        row["per_degps"] = float(coef[1])
    if "per_cm" in row and row.get("noise", 0) > 0:
        row["snr"] = abs(row["per_cm"]) * args.offset * 100 / row["noise"]
    out_rows.append(row)
    f = lambda key, fmt: (format(row[key], fmt) if key in row and row[key] == row[key] else "-")
    if row.get("rate", 1) < 1 and abs(row.get("per_cm", 0)) < 0.5:
        continue                                # silent group
    print(f"{gname:<18}{f('centre_RL', '+.1f'):>11}{f('per_cm', '+.2f'):>9}{f('per_degps', '+.3f'):>11}"
          f"{f('noise', '.1f'):>8}{f('snr', '.1f'):>7}{f('rate', '.0f'):>8}")
print(f"  per cm: change of R-L per cm the duck is right of centre (+ = fires more on the NEAR-wall side "
      f"= what centring needs)\n  per deg/s: change of R-L per deg/s of own turning (+ = left turn raises "
      f"R - the flow that fights the steering)\n  noise: std of the {win * step * 1000:.0f} ms average "
      f"in the centre run; SNR = |per cm| x {args.offset * 100:.0f} cm / noise")

MIN_RATE = 10.0          # spikes/s (R+L): below this the noise estimate is meaningless
good = [r for r in out_rows if r.get("per_cm", 0) > 0 and "snr" in r and r["snr"] == r["snr"]
        and r.get("rate", 0) >= MIN_RATE]
if good:
    best = max(good, key=lambda r: r["snr"])
    mem = cands[best["group"]]
    gain = args.target_yaw / (best["per_cm"] * args.offset * 100)
    rc = best.get("per_degps", 0.0)
    loop = gain * rc * 57.3                     # rad/s of extra turning per rad/s of turning
    print(f"\nbest centring signal (of groups firing >= {MIN_RATE:.0f} spikes/s): {best['group']}  "
          f"(SNR {best['snr']:.1f})")
    print(f"suggested: --steer {','.join(mem)} --steer-gain {gain:.4f} --steer-bias {best['centre_RL']:.1f} "
          f"--rot-comp {rc:.3f}")
    print(f"  (gain gives {args.target_yaw} rad/s of turning at {args.offset * 100:.0f} cm off centre; "
          f"without --rot-comp the own-turning feedback would be {loop:+.2f} x "
          f"({'runaway' if loop >= 1 else 'reinforcing' if loop > 0 else 'damping'}))")

with open(os.path.join(args.out, f"corridor_{L}.csv"), "w", newline="") as fh:
    keys = ["group", "centre_RL", "per_cm", "per_degps", "noise", "snr", "rate"]
    w = csv.DictWriter(fh, fieldnames=keys)
    w.writeheader()
    for r in out_rows:
        w.writerow({k: r.get(k, "") for k in keys})
print(f"\ntable: {os.path.join(args.out, f'corridor_{L}.csv')}")
