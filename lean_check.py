"""Where does a readout's left/right lean come from: the fly's wiring, our eye->brain bridge, or the eyes?

No simulation. Three checks for one brain cell type (default LC4), left vs right:
  1. wiring   - cells, excitatory input synapses from eye-type neurons, central inhibition
  2. bridge   - share of those eye-input synapses that come from bridged (eye-driven) neurons;
                an unbridged eye neuron gets no eye input, so a gap on one side starves that side
  3. eyes     - summed eye drive per side (eye_T2/Tm4/TmY3/... columns) in run logs, e.g. open
                walking vs the corridor centre
Usage (brain environment: needs pandas + pyarrow):
    ~/flyduck/Drosophila_brain_model/.venv/bin/python ~/flyduck/bridge/lean_check.py [--type LC4]
"""
import argparse
import glob
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--type", default="LC4")
ap.add_argument("--brain", default=os.path.expanduser("~/flyduck/Drosophila_brain_model"))
ap.add_argument("--annotations", default=os.path.join(HERE, "data/Supplemental_file1_neuron_annotations.tsv"))
ap.add_argument("--bridge", default=os.path.join(HERE, "bridge_map.csv"))
ap.add_argument("--logs", default="loop_none_m2*lc4*_open*.csv,loop_corridor_cprobe2_centre.csv,"
                                  "loop_corridor_lc4c_g15_centre.csv",
                help="comma list of run-log globs for check 3")
args = ap.parse_args()

FLYVIS = set("""L1 L2 L3 L4 L5 Lawf1 Lawf2 Am C2 C3 CT1 Mi1 Mi2 Mi3 Mi4 Mi9 Mi10 Mi11 Mi12 Mi13 Mi14 Mi15
T1 T2 T2a T3 T4a T4b T4c T4d T5a T5b T5c T5d Tm1 Tm2 Tm3 Tm4 Tm5a Tm5b Tm5c Tm5Y Tm9 Tm16 Tm20 Tm28 Tm30
TmY3 TmY4 TmY5a TmY9 TmY10 TmY13 TmY14 TmY15 TmY18""".split())

ann = pd.read_csv(args.annotations, sep="\t", low_memory=False, usecols=["root_id", "cell_type", "side"])
con = pd.read_parquet(os.path.join(args.brain, "Connectivity_783.parquet"))
br = pd.read_csv(args.bridge)
driven = set(br.flywire_root_id[br.flyvis_index != -1])       # -1 = in the map but not driven
typ = dict(zip(ann.root_id, ann.cell_type))
T = args.type

print(f"=== 1+2. {T}: wiring and bridge coverage (synapse counts summed over all {T} cells of a side)")
print(f"{'side':<7}{'cells':>6}{'eye exc':>9}{'from bridged':>14}{'share':>7}{'brain exc':>11}{'brain inh':>11}")
per_type = {}
for s in ["left", "right"]:
    ids = set(ann.root_id[(ann.cell_type == T) & (ann.side == s)])
    sub = con[con.Postsynaptic_ID.isin(ids)].copy()
    sub["pt"] = sub.Presynaptic_ID.map(typ)
    sub["eye"] = sub.pt.isin(FLYVIS)
    sub["bridged"] = sub.Presynaptic_ID.isin(driven)
    w = sub["Excitatory x Connectivity"]
    e = (w > 0) & sub.eye
    eb = e & sub.bridged
    print(f"{s:<7}{len(ids):>6}{w[e].sum():>9.0f}{w[eb].sum():>14.0f}{w[eb].sum() / max(w[e].sum(), 1):>7.0%}"
          f"{w[(w > 0) & ~sub.eye].sum():>11.0f}{-w[(w < 0) & ~sub.eye].sum():>11.0f}")
    g = sub[e].groupby("pt")[["Excitatory x Connectivity", "bridged"]].apply(lambda d: pd.Series({
        "syn": d["Excitatory x Connectivity"].sum(),
        "bridged": d["Excitatory x Connectivity"][d.bridged].sum()}))
    per_type[s] = g
top = (per_type["left"].syn + per_type["right"].syn).sort_values(ascending=False).head(8).index
print(f"\nby eye input type: excitatory synapses onto {T} (share from bridged neurons)")
print(f"{'type':<8}{'left':>16}{'right':>16}")
for t in top:
    cell = lambda s: (f"{per_type[s].syn.get(t, 0):>8.0f} ({per_type[s].bridged.get(t, 0) / max(per_type[s].syn.get(t, 1), 1):>4.0%})")
    print(f"{t:<8}{cell('left'):>16}{cell('right'):>16}")

print("\n=== 3. eye drive per side in run logs (summed Hz of the eye cells in each group, after 1 s)")
files = [f for pat in args.logs.split(",") for f in sorted(glob.glob(os.path.join(HERE, pat)))]
if not files:
    print("no run logs found (--logs)")
for f in files:
    d = pd.read_csv(f)
    d = d[d.t > 1.0]
    cols = sorted({c.split(":")[0] for c in d.columns if c.startswith("eye_")})
    parts = []
    for c in cols:
        L, R = d[c + ":left"].mean(), d[c + ":right"].mean()
        parts.append(f"{c[4:]} L {L:,.0f} R {R:,.0f} ({(R - L) / max(R + L, 1e-9):+.0%})")
    step = d.t.diff().median()
    rl = (f"   {T} R-L {(d[T + ':right'] - d[T + ':left']).mean() / step:+.0f}/s, "
          f"R+L {(d[T + ':right'] + d[T + ':left']).mean() / step:.0f}/s") if T + ":right" in d.columns else ""
    print(f"{os.path.basename(f)[5:-4]}{rl}\n   " + "\n   ".join(parts))
print("\n(+% = right eye drives more.) If wiring and bridge shares match left vs right but the eye drive\n"
      "differs, the lean comes from what the two cameras see / the eye model; if the bridged share differs,\n"
      "it's our bridge; if all three match, it arises inside the brain.")
