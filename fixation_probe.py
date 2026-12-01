"""Stripe fixation probe: does a dark stripe make the steering descending neurons ask for a turn
TOWARD it (fixation, as flies do) or AWAY from it? Uses an arena recording (no new simulation).

For each recorded type with left and right cells (default DNa01, DNa02, DNa03): mean right-minus-left
firing rate as a function of where the stripe is (30 deg bins, + = stripe on the left), plus the
fixation index = correlation between R-L and sin(stripe azimuth).
Reading: in flies DNa01/DNa02 drive turns toward their own side (Rayshubskiy et al. 2020), so a
stripe on the LEFT that raises LEFT activity (R-L < 0 when azimuth > 0) means "turn toward it".
With two recordings whose stripes went opposite ways (--landmark-speed 45 and -45), it also splits the
response into a POSITION part (average of the two directions) and a MOTION part (half their difference).
Usage (duck environment): uv run python ~/flyduck/bridge/fixation_probe.py rec_a.npz [rec_b.npz] [--types ...]
"""
import argparse
import glob
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("rec", nargs="*")
ap.add_argument("--types", default="DNa01,DNa02,DNa03")
ap.add_argument("--settle", type=float, default=1.0)
ap.add_argument("--lag", type=float, default=0.1, help="neural delay (s) to shift the stripe angle by")
args = ap.parse_args()
paths = args.rec or [max(glob.glob(os.path.join(HERE, "rec_arena*.npz")), key=os.path.getmtime)]
edges = np.arange(-180, 181, 30)
TYPES = args.types.split(",")


def profile(path):
    """R-L (spikes/s) per stripe-azimuth bin for each type, and the stripe's turning direction"""
    z = np.load(path, allow_pickle=False)
    C, t = z["counts"].astype(float), z["t"]
    step = float(z["step_s"])
    az_all = z["landmark_deg"]
    direction = "counterclockwise (moves left)" if np.unwrap(np.radians(az_all))[-1] > np.unwrap(np.radians(az_all))[0] \
        else "clockwise (moves right)"
    az = np.roll(az_all, int(round(args.lag / step)))
    keep = t > args.settle + args.lag
    C, az = C[keep], az[keep]
    types, sides = z["cell_type"].astype(str), z["side"].astype(str)
    b = np.digitize(az, edges) - 1
    out = {}
    for ty in TYPES:
        r, l = (types == ty) & (sides == "right"), (types == ty) & (sides == "left")
        if r.any() and l.any():
            rl = (C[:, r].sum(1) - C[:, l].sum(1)) / step
            out[ty] = np.array([rl[b == k].mean() if (b == k).any() else np.nan for k in range(len(edges) - 1)])
    return direction, out


def show(title, prof):
    print(f"\n{title}")
    print(f"{'stripe at':<9}" + "".join(f"{e + 15:>+7d}" for e in edges[:-1]) + "   fixation index")
    s = np.sin(np.radians(edges[:-1] + 15))
    for ty, row in prof.items():
        ok = np.isfinite(row)
        fi = np.corrcoef(row[ok], s[ok])[0, 1] if ok.sum() > 2 else np.nan
        print(f"{ty:<9}" + "".join(f"{v:>+7.0f}" for v in row) + f"   {fi:+.2f}")


profs = []
for p in paths:
    d, pr = profile(p)
    profs.append((d, pr))
    show(f"{os.path.basename(p)}: stripe {d}; R-L spikes/s, stripe azimuth + = left", pr)
dirs = {d for d, _ in profs}
if len(profs) == 2 and len(dirs) == 2:
    (d1, a), (d2, b) = profs
    show("POSITION part (average of both directions)", {ty: (a[ty] + b[ty]) / 2 for ty in a if ty in b})
    ccw, cw = (a, b) if d1.startswith("counter") else (b, a)
    show("MOTION part (counterclockwise minus clockwise, halved)", {ty: (ccw[ty] - cw[ty]) / 2 for ty in ccw if ty in cw})
print("\nfixation index (position part is the one that matters): correlation of R-L with sin(azimuth) across\n"
      "the bins. Negative = more LEFT activity when the stripe is on the left = 'turn toward' if the type turns\n"
      "toward its own side (DNa01/DNa02 in flies); positive = 'turn away'.")
