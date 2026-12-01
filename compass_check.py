"""Does the fly's compass work in the duck? Analyses a per-neuron recording from the arena scene.

The arena (fly_loop.py --scenario arena) moves a dark stripe around the standing duck. In a fly, the
compass neurons (EPG) carry a bump of activity whose position follows the landmark. This script asks,
per cell type of the recording (visual route MeTu -> TuBu -> ER ring neurons -> EPG, then PEN, Delta7,
PFL3, FC2 ...):
  - how many cells fire at all, and how many are TUNED to the stripe's direction (vector strength
    above 99% of time-shifted shuffles)
  - whether the tuned cells' preferred directions cover the whole circle (a compass) or only part
  - for EPG: train preferred directions on the first revolution, decode the stripe's direction from
    the EPG population on the second (median error; ~90 deg = chance)
Usage (duck environment):
    uv run python ~/flyduck/bridge/compass_check.py [rec_arena_<tag>.npz] [--types EPG,PEN_a(PEN1),...]
Writes compass_<tag>.png (EPG activity sorted by preferred direction vs time) if matplotlib exists.
"""
import argparse
import glob
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("rec", nargs="?", default=None, help="rec_arena_*.npz (default: newest)")
ap.add_argument("--settle", type=float, default=1.0, help="ignore the first seconds")
ap.add_argument("--min-spikes", type=int, default=20)
ap.add_argument("--shuffles", type=int, default=200)
ap.add_argument("--compass", default="EPG", help="cell type to decode from")
args = ap.parse_args()

path = args.rec or max(glob.glob(os.path.join(HERE, "rec_arena*.npz")), key=os.path.getmtime)
z = np.load(path, allow_pickle=False)
C, t, th = z["counts"].astype(float), z["t"], np.radians(z["landmark_deg"])
types, sides = z["cell_type"].astype(str), z["side"].astype(str)
keep = t > args.settle
C, t, th = C[keep], t[keep], th[keep]
step = float(z["step_s"])
dur = t[-1] - t[0]
unw = np.unwrap(th)
revs = abs(unw[-1] - unw[0]) / (2 * np.pi)
print(f"{os.path.basename(path)}: {C.shape[1]} neurons, {dur:.1f} s analysed, stripe went round "
      f"{revs:.2f} times")

rng = np.random.default_rng(0)
E = np.exp(1j * th)
tot = C.sum(0)
vs = np.abs(C.T @ E) / np.maximum(tot, 1)                  # vector strength per neuron
pref = np.degrees(np.angle(C.T @ E))                        # preferred stripe direction (+ = left)
# shuffle: cut the spike trains into 0.5 s blocks and put the blocks in random order (keeps each
# cell's burstiness, breaks its relation to the stripe; a plain time shift would not, because the
# stripe repeats every revolution)
blk = max(1, int(0.5 / step))
nb = len(t) // blk
Cb = C[:nb * blk].reshape(nb, blk, -1)
Eb = E[:nb * blk]
totb = np.maximum(Cb.sum((0, 1)), 1)
null = np.zeros((args.shuffles, C.shape[1]))
for k in range(args.shuffles):
    null[k] = np.abs(Cb[rng.permutation(nb)].reshape(nb * blk, -1).T @ Eb) / totb
thr = np.quantile(null, 0.99, axis=0)
active = tot >= args.min_spikes
tuned = active & (vs > thr)

order = []
for ty in types:
    if ty not in order:
        order.append(ty)
print(f"\n{'type':<16}{'cells':>6}{'active':>8}{'tuned':>7}{'median VS':>11}{'pref. directions covered':>27}")
for ty in order:
    m = types == ty
    a, tu = m & active, m & tuned
    if not a.any():
        print(f"{ty:<16}{m.sum():>6}{0:>8}{'-':>7}")
        continue
    sectors = sorted({int(((p + 180) % 360) // 45) for p in pref[tu]})
    cover = f"{len(sectors)}/8 sectors" if tu.any() else "-"
    print(f"{ty:<16}{m.sum():>6}{a.sum():>8}{tu.sum():>7}{np.median(vs[a]):>11.2f}{cover:>27}")
print("  active: >= {} spikes; tuned: vector strength above the 99th percentile of block shuffles; sectors: "
      "which 45-deg slices of the circle the tuned cells prefer (8/8 = full compass)".format(args.min_spikes))

# --- decode the stripe from the compass population (train rev 1, test rev 2) ---------------
m = (types == args.compass) & active
if m.sum() >= 4 and revs >= 1.6:
    half = np.abs(unw - unw[0]) < 2 * np.pi
    p_train = np.angle(C[half][:, m].T @ E[half])
    p_test = np.angle(C[~half][:, m].T @ E[~half])
    stable = np.degrees(np.abs(np.angle(np.exp(1j * (p_train - p_test)))))
    win = max(1, int(0.2 / step))                              # 200 ms bins
    Ct = C[~half][:, m]
    k = len(Ct) // win
    pv = Ct[:k * win].reshape(k, win, -1).sum(1) @ np.exp(1j * p_train)
    truth = np.angle(E[~half][:k * win].reshape(k, win).mean(1))
    ok = np.abs(pv) > 0
    err = np.degrees(np.abs(np.angle(np.exp(1j * (np.angle(pv[ok]) - truth[ok])))))
    print(f"\n{args.compass} compass test ({m.sum()} active cells):")
    print(f"  preferred directions, revolution 1 vs 2: median difference {np.median(stable):.0f} deg "
          f"(stable compass: small; noise: ~90)")
    print(f"  decoding the stripe in revolution 2 from revolution-1 preferences (200 ms bins): median error "
          f"{np.median(err):.0f} deg over {ok.sum()} bins with spikes (chance ~90)")
else:
    print(f"\n{args.compass}: too few active cells ({m.sum()}) or < 1.6 revolutions for the decode test")

# --- picture ---------------------------------------------------------------------------------
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    m = (types == args.compass) & active
    if m.any():
        idx = np.flatnonzero(m)[np.argsort(pref[m])]
        win = max(1, int(0.1 / step))
        k = len(t) // win
        R = C[:k * win, idx].reshape(k, win, -1).sum(1) / (win * step)
        fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
        ax[0].imshow(R.T, aspect="auto", origin="lower", cmap="magma",
                     extent=[t[0], t[k * win - 1], 0, len(idx)])
        ax[0].set_ylabel(f"{args.compass} cells, sorted by\npreferred stripe direction")
        ax[1].plot(t, np.degrees(th), ".", ms=2)
        ax[1].set_ylabel("stripe (deg, + left)")
        ax[1].set_xlabel("time (s)")
        out = os.path.join(os.path.dirname(path), os.path.basename(path).replace("rec_", "compass_").replace(".npz", ".png"))
        fig.tight_layout()
        fig.savefig(out, dpi=110)
        print(f"\npicture: {out}  (a compass shows a diagonal band repeating once per revolution)")
except ImportError:
    pass
