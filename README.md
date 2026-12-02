# Micro-Fly: a real fly brain drives a walking robot duck

A simulated two-legged robot (Pollen Robotics' **Microduck**, in MuJoCo) sees the world through
**simulated fly eyes**, and the **wiring diagram of a real fruit fly brain** (FlyWire, ~139,000
neurons) decides what it does. Nothing in the brain is trained: every decision comes from the
connectome's own wiring.

![The walking duck sees a ball coming and escapes](media/m2_walking_ball_dodge.gif)

*The duck walks forward; a ball is thrown at it from the right. The fly brain's looming detectors
fire, the escape pathway triggers on the right side, and the duck backs off to the left. Top: the
simulation. Bottom: what the two fly eyes see.*

**So far:**
- **Milestone 1 - looming escape.** A ball flies at the standing duck; the fly's escape circuit
  triggers on the correct side and the duck steps out of the way (6/6 dodged, 0 false alarms).
- **Milestone 2 - walking, steering and escaping with one brain.** The duck walks; the fly's
  looming-sensitive LC4 neurons (left vs right) steer it around pillars, and the escape circuit still
  dodges thrown balls, without being set off by the duck's own walking (18/18 runs as intended).
- **Corridor centring.** The same LC4 steering keeps the walking duck near the middle of a striped
  corridor: started 6 cm off centre, it comes back to within 0-3 cm. The fly's own optic-flow cells
  (HS) turned out to point the wrong way here - a finding in itself (Stage 11).
- **Milestone 3 attempt - the fly's compass stays silent.** The central complex (the fly's
  navigation centre: compass, goal and steering neurons) never fires in this model: a landmark
  stops one synapse after the eye, and the circuit has no background activity of its own. Stripe
  fixation is absent too; the stripe is treated more like an obstacle (Stage 12).

## How it works

```
 MuJoCo Microduck ──► two 150° head cameras ──► flyvis (connectome-constrained fly eye, 45,669 cells)
        ▲                                                   │  voltages -> firing rates
        │                                                   ▼
 Pollen walking policy ◄── (vx, vy, yaw) ◄── FlyWire LIF brain (Shiu et al.), 32,811 eye-driven
 (stands in for the          command        "puppet" neurons -> optic lobe -> central brain:
  fly's nerve cord)                           escape:   DNp01 / DNp02 / DNp11, confirmed by LPLC2
                                              steering: LC4 left vs right
```

1. **Eyes.** Each 150° camera image is resampled to equal-angle pixels, rotated to match the fly
   eye's lattice, and fed to the pretrained [flyvis](https://github.com/TuragaLab/flyvis) network.
2. **Bridge** (`build_bridge.py`). 32,811 FlyWire optic-lobe neurons are matched to the flyvis cell
   of the same type in the same eye column. Each becomes a *puppet*: its brain inputs are cut and
   it fires at the rate its flyvis twin dictates.
3. **Brain** ([Shiu et al. leaky integrate-and-fire model](https://github.com/philshiu/Drosophila_brain_model),
   FlyWire v783, Brian2, compiled with Cython). Runs in 20 ms steps alongside the simulation.
   FlyWire (FAFB) is the brain of one adult female fly, without the ventral nerve cord; the
   descending neurons read out here are the brain's outputs to that nerve cord.
4. **Readout.** Spikes of a few brain neuron types, left vs right, become walking commands
   (details in the stages below). Pollen's walking policy turns those commands into leg movements.

Everything runs headless: physics, offscreen rendering of the eyes, the brain, and the videos
(`loop_*.mp4`) that the GIFs here are cut from.

---

## The stages

### Stage 1 - Fly eyes on a duck
The duck gets two 150° cameras on its head (10° overlap in front), roughly matching a fly's field
of view. Their images are resampled so that each pixel covers the same angle, then fed to flyvis.
Early versions used one narrow camera split in half, which magnified everything about 4×; another
bug used the first frame as the "nothing happening" baseline, so a receding ball looked like a
permanent change. Both were fixed (baseline = empty scene).

![fly_eye.py check plot for the looming-ball scene](media/eye_check_duck_loom.png)

### Stage 2 - Wiring the eye into the brain
`build_bridge.py` maps flyvis cells to FlyWire neurons by cell type and eye column (column
assignment from Matsliah et al. 2024). The two hexagonal lattices are aligned using the anatomy of
the motion detectors (T4/T5 preferred directions); a moving-grating test then confirmed the
directions. A sign error in the alignment (flyvis edge offsets are target − source) once rotated
the whole eye by 180° and was caught by that test.

### Stage 3 - Making the brain behave like a fly's
With real eye input, the giant fiber (DNp01, the escape command neuron) fired most for *sideways*
motion, not for looming. `explain_neuron.py` traced it to a mutual-excitation loop between DNp70 and
the giant fiber, kicked off by central neurons. Silencing DNp70 (and Li33) restored looming
selectivity. A Brian2 detail also mattered: assigning synapse weights with a boolean mask was
silently ignored, so the "silencing" and the puppets' input cut had never been applied; integer
indices fixed it.

### Stage 4 - Closing the loop: the brain escapes, but the body doesn't get out of the way
Eyes, brain and duck now run together (`fly_loop.py`; three Python environments over pipes).
Escape spikes (DNp01 + DNp02 + DNp11) per side in the last 100 ms trigger an escape command. The
escape triggered on the correct side, before contact, and never for a passing ball or an empty
scene, but backing up and turning did not move the duck out of the ball's path.

![The brain escapes in time but the duck stays in the ball's path](media/m1_escape_not_enough.gif)

### Stage 5 - Timing
`loom_sweep.py` measured when each neuron type responds as a function of approach speed (r/v).
LC4 responds early (~10-15°), LPLC2 later (~25-30°), as in flies. Two changes made the escape early
enough: doubling the eye-to-brain gain (LPLC2 receives ~390 excitatory but ~310 inhibitory synapses
from the eye, `inputs_of.py`) and deciding every 20 ms instead of every 100 ms.

![First spike angle and escape timing vs approach speed](media/m1_loom_sweep.png)

### Stage 6 - Milestone 1: the dodge
`fly_loop.py --motion-sweep` showed that Pollen's walking policy barely moves when told to walk
straight back or sideways; it only walks properly when turning. The escape became *back + sidestep
+ turn away*, and the duck started dodging.

![The duck dodges a ball that the fly brain saw coming](media/dodge_rv500.gif)
![A ball passing by: no escape](media/m1_pass_no_escape.gif)

*Left: ball at r/v 500 ms from 60° right; escape at 44°, 1.3 s before impact; misses by 7 cm.
Right: a ball passing by at 60 cm triggers nothing.*

Statistics (`dodge_trials.py`: 3 independent trials per side, r/v 160 ms ≈ 0.3 m/s, from 60°):

| | Result |
|---|---|
| Looming balls dodged | **6 / 6** (3 from the right, 3 from the left) |
| Escape on the threatened side | **6 / 6** |
| False alarms (ball passing by on each side, empty scene) | **0 / 3** |
| Ball's angular size when the escape triggered | 27 - 45° |
| Warning before impact | 0.40 - 0.66 s |
| Closest gap between ball and duck | +1.2 to +4.3 cm (mean +2.3 cm) |

<details><summary>Per-trial table</summary>

| run | outcome | gap cm | escape side | deg | warning ms | moved cm |
|---|---|---|---|---|---|---|
| right 1 | missed | +2.3 | right | 43 | +423 | 22 |
| right 2 | missed | +2.4 | right | 41 | +443 | 22 |
| right 3 | missed | +4.3 | right | 27 | +663 | 25 |
| left 1 | missed | +2.1 | left | 39 | +463 | 24 |
| left 2 | missed | +1.4 | left | 42 | +423 | 23 |
| left 3 | missed | +1.2 | left | 45 | +403 | 23 |
| pass right | no escape | - | - | - | - | 0 |
| pass left | no escape | - | - | - | - | 0 |
| empty scene | no escape | - | - | - | - | 0 |

</details>

### Stage 7 - Walking, and finding the neurons that see obstacles
The duck walks at its policy's top forward command (about 9 cm/s in practice). Left alone it curved
26° to the right in 7 s, so a *heading hold* (a stand-in for the fly's haltere/vestibular course
control) turns it gently back to its start heading. `steer_probe.py` then walks it straight past a
pillar on either side and compares every readout neuron type left vs right:

| Neuron type | Fires more on the pillar's side? |
|---|---|
| LC4, LPLC4, LPLC2, HS cells (visual projection neurons) | yes, strongly |
| **DNb05** (descending neuron, brain → body) | **yes**, clean, from ~13-20 cm away |
| DNa01 / DNa02 (classic turning neurons) | slightly, toward the pillar (cf. flies turning toward dark stripes) |

The wiring agrees: DNb05's largest inputs are LPLC4 (+2,053 synapses) and LLPC2 from the same-side
eye.

### Stage 8 - Steering with the fly's own descending neuron
Steering command: `yaw = heading hold + 0.04 × (DNb05 right − left, spikes/s over 300 ms − 5)`,
i.e. the side where DNb05 fires more is turned away from. Without steering the duck walked into the
pillar on both sides; with it, **6/6 runs cleared** the pillar (gaps +3.8 to +11.0 cm), each
time moving away from it.

![Left: walking straight into the pillar. Right: DNb05 steering around it](media/m2_pillar_no_steer_vs_steer.gif)

*Left: no steering, walks into the pillar. Right: DNb05 steering, the duck turns away and passes it.*

*(Stage 11 replaced DNb05 with LC4: once an eye-calibration bug was fixed, DNb05 still cleared the
pillars but responded lopsidedly in the corridor, and a ball from the left hit the walking duck.)*

### Stage 9 - Milestone 2: one brain that walks, steers and escapes
With walking on, the duck's own movement made the escape neurons fire constantly (DNp01 about 13
spikes/s), so every walk ended in a false escape. LPLC2, the fly's dedicated looming detector,
stays almost silent during plain walking (0-5 spikes in 7 s), so an escape now also needs **≥ 3
LPLC2 spikes on the same side within 100 ms**, and LPLC2 decides the side. The ball thrown at the
walking duck re-aims at it until it looks 15° wide and then flies straight, so the duck cannot
dodge it by accident.

![Walking past a pillar with steering and escape both active](media/m2_walk_steer_escape_pillar.gif)

Results (`walk_trials.py`, every scene with the same settings; steering by LC4 as in Stage 11:
`yaw = heading hold + 0.0015 × (LC4 right − left − 11.6 − 13.4 × own turning rate)`):

<!-- M2_RESULTS_START -->
| Scene | Should | Result (2 runs each) |
|---|---|---|
| Walking, nothing around | no escape | **2/2** without a false escape |
| Pillar 6 cm right of the path | get around it | **cleared 2/2** (closest gap +22.4, +29.5 cm); every escape on the pillar's side |
| Pillar 6 cm left of the path | get around it | **cleared 2/2** (+28.7, +28.2 cm); every escape on the pillar's side |
| Ball thrown at the walking duck from the right | escape away, ball misses | **missed 2/2** (+2.1, +3.4 cm); escape on the ball's side 2/2, ball 58-61° wide, 277 ms before impact |
| Ball thrown at the walking duck from the left | escape away, ball misses | **missed 2/2** (+6.0, +1.0 cm); escape on the ball's side 2/2, ball 44-49° wide, 337-417 ms before impact |
| Standing duck, ball from the right (Milestone 1 check) | escape away, ball misses | **missed 2/2** (+2.4 cm both); ball 41° wide, 443 ms before impact |


<details><summary>Every run</summary>

| run | outcome | gap cm | escapes (time s, side) | drift cm | turned |
|---|---|---|---|---|---|
| open #1 | no escape | - | - | +1.8 | -6° |
| pillar R #1 | CLEAR | +22.4 | 3, first 3.72 right | +8.3 | +71° |
| pillar L #1 | CLEAR | +28.7 | 2, first 3.22 left | +1.2 | -54° |
| ball R #1 | MISSED | +2.1 | 4.78 right | -1.1 | +23° |
| ball L #1 | MISSED | +6.0 | 4.64 left | -4.6 | -26° |
| stand ball #1 | MISSED | +2.4 | 6.38 right | +2.0 | +60° |
| open #2 | no escape | - | - | +4.1 | -5° |
| pillar R #2 | CLEAR | +29.5 | 3, first 3.06 right | +19.6 | +125° |
| pillar L #2 | CLEAR | +28.2 | 2, first 3.50 left | -6.3 | -87° |
| ball R #2 | MISSED | +3.4 | 4.78 right | -0.7 | +26° |
| ball L #2 | MISSED | +1.0 | 4.72 left | -4.8 | -35° |
| stand ball #2 | MISSED | +2.4 | 6.38 right | +2.0 | +60° |

</details>
<!-- M2_RESULTS_END -->

Near a pillar the duck usually escapes 2-3 times (backing off and turning 75-110°), so the escape,
not only the steering, keeps it clear. Weak spots: balls from the right miss by only 0.1-0.5 cm, the
first escape near the right pillar went to the wrong side in 2 of 3 runs, and in the open the duck
drifts 7-8 cm to the right. The drift is the brain's own doing: in the open, LC4 fires more on the
left because the left eye sees more of the floor's grid lines (with the world mirrored, the eye-input
lean swaps eyes; `fly_loop.py --mirror-eyes`, `lean_check.py`), plus a small built-in left tilt (left LC4 has 54 cells
and gets ~10% less central inhibition than right LC4's 50). Changing the steering bias halves the drift
but did not improve the ball margins. `walk_trials.py --repeats N`
reruns this table.

### Stage 10 - Speed
A run is about 30× slower than real time. Profiling showed most of the brain's time went into
Brian2's set-up on every 20 ms `run()` call, not into the simulation. The brain worker now starts
one long run and exchanges data with the loop from inside it, and Brian2 compiles the model with
Cython. A run went from ~4 to ~1.5-2 minutes, with identical spike results.

### Stage 11 - Corridor centring, and what the fly's motion detectors make of stripes
Flies and bees stay in the middle of a corridor by balancing the image motion on their two eyes;
the nearer wall slides past faster. The duck walks down a corridor with 4 cm black/white stripes,
36 cm wide, starting on the centre line or 6 cm to either side. Without steering it simply keeps
its line. `corridor_probe.py` then measures, for every readout type, how much the left/right
difference changes per cm off centre, per deg/s of the duck's own turning (a left/right wiggle in
place), and how noisy it is.

- **The HS cells (the fly's large-field motion neurons) fire more on the *far*-wall side** (−7 spikes/s
  per cm), and swing far more with the duck's gait sway and its own turning than with wall distance.
  A likely reason: a striped wall flickers at the same rate (walking speed ÷ stripe period) at any
  distance, and the fly's motion detectors respond to that flicker rate rather than to true speed.
  Untested; walls with random texture would test it.
- **DNb05** responds lopsidedly between the walls, so the pillar-steering rule failed in the corridor.
- **LC4** (looming-sensitive visual projection neurons that feed the escape neurons) tracks the wall
  cleanly: R−L goes from −208 to +251 spikes/s between 5 cm left and 7 cm right. But the duck's own
  turning drives it too (+13 spikes/s per deg/s), enough to make "turn away" feed on itself and
  run into a wall. Subtracting that share using the duck's measured turning rate (a stand-in for
  the fly's halteres and the efference copy flies send to their visual neurons) fixes it.

Two bugs found on the way: the duck first walked in through the corridor entrance, so the wall
ends sweeping past its eyes swamped LC4 for the first seconds; and the eyes' zero point (their
"resting" view) was the duck's real start view, obstacles included, instead of an empty scene, so
the brain was told how the view had changed since the start rather than how near each wall was.
With both fixed (all results on this page are from after the fix):

| Start | No steering (last 2 s) | LC4 steering (last 2 s) | Closest wall |
|---|---|---|---|
| 6 cm left | −5.5 cm | **−0.1 cm** | 4.2 cm |
| centre | +0.5 cm | **+0.4 cm** | 8.3 cm |
| 6 cm right | +6.5 cm | **+3.3 cm** | 4.7 cm |

Single runs, 8 s each (offset = the eyes' distance from the centre line, + = right). A stronger
gain (0.0025) also stayed clear but centred less well (+1.8 / +2.3 / +4.5 cm).

![Left: no steering, the duck keeps its line. Right: LC4 steering brings it back to the middle](media/m3_corridor_no_steer_vs_lc4.gif)

*Both start 6 cm left of centre. Left: no steering. Right: LC4 steering.*

### Stage 12 - Milestone 3 attempt: the compass that never switched on
Flies keep a course with a compass in the central complex: a bump of activity on a ring of EPG
neurons that follows landmarks and the fly's own turns, a stored goal (FC2 neurons), and PFL3
neurons that compare the two and drive the steering neuron DNa02. The plan was to let that circuit
steer the duck toward a goal (and maybe replace the heading hold).

The connectome has all of it: 47 EPG, 42 PEN, 42 Delta7, 85 FC2, 24 PFL3 neurons, the landmark route
eye -> MeTu -> TuBu -> ring neurons (ER) -> EPG, and PFL3 -> DNa02 (crossing the midline only, ~3% of
DNa02's input). To test it, the duck stands in an arena while a dark 15° stripe circles it twice
(`fly_loop.py --scenario arena`), and 2,286 neurons of this circuit are recorded one by one
(`--record`, analysed by `compass_check.py`).

| Stage of the route | Normal eye gain (2) | Eye gain 6 |
|---|---|---|
| MeTu (904 cells) | 3 fire, all tuned to the stripe | 53 fire, all sharply tuned |
| TuBu, ER ring neurons, EPG, PEN, Delta7 | silent | silent |
| FC2, PFL3, PFN, hΔ | silent | silent |
| DNa01/02/03 | fire, weakly tuned | fire, weakly tuned |

Why it stays off: a TuBu neuron gets only ~5 synapses from each of ~15 MeTu cells, and a narrow
stripe excites a few MeTu at a time - far below what a spiking neuron of this model needs (Dm2,
MeTu's largest input, is not in the eye model either). The compass also gets no self-motion input,
and unlike a real fly's compass, which keeps its bump even in darkness, the model's neurons have no
background activity. So the fly's navigation circuit does not come alive from wiring and eyes alone.

Stripe fixation (flies turn toward a dark vertical stripe) was checked as a simpler goal behaviour,
with the stripe circling both ways so that position and motion effects separate
(`fixation_probe.py`). Only DNa03 depends on where the stripe is - consistently in both directions,
but weakly (2-8 spikes/s) and with more activity on the side away from the stripe, i.e. "turn
away" if DNa03 turns toward its own side, like the pillar avoidance - not fly-like fixation.
DNa01/02 mostly react to which way the stripe moves.

---

## Setup (WSL2 Ubuntu or Linux; tested on an RTX A2000 laptop)

The scripts expect this layout, so clone this repository into `~/flyduck/bridge`:
```
~/flyduck/
  bridge/                    <- this repository (git clone https://github.com/NikBandi/micro-fly ~/flyduck/bridge)
  microduck_rl/              <- github.com/pollen-robotics/microduck_rl  (uv sync)
  Drosophila_brain_model/    <- github.com/philshiu/Drosophila_brain_model (+ .venv)
  .venv-vision/              <- Python venv with flyvis
```

1. **Duck environment.** Clone `microduck_rl` and run `uv sync`. Download `alpha_walking.onnx` from the
   Hugging Face repo `pollen-robotics/microduck-policies` into `microduck_rl/policies/`. Install `ffmpeg`.
2. **Vision environment.** `python -m venv ~/flyduck/.venv-vision`, then
   `pip install -r requirements-vision.txt`, then `flyvis download-pretrained`.
3. **Brain environment.** Clone `Drosophila_brain_model`, create its venv, install its requirements,
   then `pip install -r requirements-brain.txt` (includes `cython<3` for the compiled brain).

### Data (downloaded, not redistributed here)

Put these in `bridge/data/`:

| File | Source |
|---|---|
| `Supplemental_file1_neuron_annotations.tsv` | [flyconnectome/flywire_annotations](https://github.com/flyconnectome/flywire_annotations) (`supplemental_files/`) |
| `column_assignment.csv.gz` | FlyWire Codex download, v783 (Matsliah et al. 2024) |
| `Connectivity_783.parquet` | copy from `Drosophila_brain_model/` |
| `flyvis_nodes.csv`, `fib25-fib19_v2.2.json` | `python tools/export_flyvis_inputs.py` (vision env) |

### Build and run

```bash
cd ~/flyduck/bridge
python build_bridge.py && python validate_bridge.py                 # any env with pandas+pyarrow
~/flyduck/.venv-vision/bin/python fly_eye.py --stimulus looming      # first run calibrates the eyes

cd ~/flyduck/microduck_rl
uv run python ~/flyduck/bridge/fly_loop.py --motion-test             # duck stands, escape moves it
uv run python ~/flyduck/bridge/dodge_trials.py                       # Milestone 1 statistics
LC4="--steer LC4 --steer-gain 0.0015 --steer-bias 11.6 --rot-comp 13.4"
uv run python ~/flyduck/bridge/walk_trials.py --repeats 3 $LC4       # Milestone 2 statistics
uv run python ~/flyduck/bridge/corridor_probe.py                     # corridor: which neurons see the walls
uv run python ~/flyduck/bridge/corridor_probe.py --label lc4 $LC4    # corridor centring with LC4
# Milestone 3 attempt: stripe circling the standing duck, central complex recorded neuron by neuron
uv run python ~/flyduck/bridge/fly_loop.py --scenario arena --observe --eye-gain 2 --step-ms 20 --tag ccw
uv run python ~/flyduck/bridge/fly_loop.py --scenario arena --observe --eye-gain 2 --step-ms 20 \
    --landmark-speed -45 --tag cw
uv run python ~/flyduck/bridge/compass_check.py ~/flyduck/bridge/rec_arena_ccw.npz
uv run python ~/flyduck/bridge/fixation_probe.py ~/flyduck/bridge/rec_arena_ccw.npz ~/flyduck/bridge/rec_arena_cw.npz
# one walking run with everything on (writes loop_pillar_demo.mp4):
uv run python ~/flyduck/bridge/fly_loop.py --scenario pillar --side right --walk 0.3 $LC4 \
    --escape-gate LPLC2:3 --eye-gain 2 --step-ms 20 --threshold 2 --escape-cmd -0.3 0.2 1.5 --tag demo
```

## Files

| File | What it does |
|---|---|
| `build_bridge.py`, `validate_bridge.py` | FlyWire to flyvis neuron mapping and lattice alignment |
| `fly_eye.py` | offline: movies to flyvis to firing rates (+ calibration, direction check) |
| `brain_bridge.py`, `make_test_rates.py`, `explain_neuron.py`, `inputs_of.py` | offline brain runs and circuit analysis |
| `duck_eyes.py` | renders the duck's two fly-eye cameras |
| `fly_loop.py`, `eye_worker.py`, `brain_worker.py`, `ipc.py` | the closed loop (three Python environments talking over pipes) |
| `loom_sweep.py`, `dodge_trials.py` | Milestone 1 experiments: loom-speed sweep and dodge statistics |
| `steer_probe.py`, `walk_trials.py`, `escape_report.py` | Milestone 2: steering neuron search, walk/steer/escape statistics, escape diagnostics |
| `corridor_probe.py`, `corridor_report.py` | corridor: wall/turning sensitivity of every readout, centring runs, tuning by offset |
| `steer_levels.py`, `lean_check.py` | resting left/right level of a readout per scene; where a left/right lean comes from (wiring, bridge, eyes) |
| `compass_check.py`, `fixation_probe.py` | Milestone 3: compass tuning per cell type from an arena recording; stripe fixation (position vs motion) |
| `tools/make_media.py`, `tools/fill_readme.py` | GIFs for this README, results table from `walk_trials` |
| `docs/development_log.md` | the full lab notebook: every result, bug and decision |

## Limitations

- Pollen's walking policy stands in for the ventral nerve cord, and the escape and steering
  commands are fixed, hand-chosen mappings from neuron spikes to (vx, vy, yaw). The steering
  neuron (LC4) was picked by measuring which readout tracks the walls; it is a looming detector,
  not a known steering neuron.
- The heading hold and the own-turning correction are not from the fly brain; they stand in for
  the fly's own course control (halteres, efference copy).
- Close to a pillar, the escape (not only the steering) does much of the avoiding.
- The eye-to-brain rate conversion (gain, calibration) is a modelling choice, not measured biology.
- Dodge margins are small (1-6 cm) and tested at one ball speed (r/v 160 ms). Faster balls
  (r/v 40-80 ms) are detected but the duck cannot get out of the way in time.
- Corridor centring is tested with single runs and one stripe pattern; the duck comes back more
  slowly from the right than from the left. The fly's own optic-flow route (HS cells) does not
  work in this setup.
- Balls from the right miss the walking duck by only 0.1-0.5 cm, and in the open the duck drifts
  7-8 cm to the right over 7 s (LC4 reacting to the floor pattern, see Stage 9).
- The central complex (compass, goals) is silent in this model, so there is no goal-directed
  navigation (Stage 12); the brain model has no background activity and no self-motion input.
- About 490 of flyvis's 721 columns per eye map onto FlyWire neurons. Seven flyvis cell types have
  no FlyWire match.

## Credits

This project builds on:
- **FlyWire connectome:** Dorkenwald et al. 2024, Schlegel et al. 2024 (Nature); column assignment
  Matsliah et al. 2024 (Nature).
- **flyvis:** Lappalainen et al. 2024 (Nature), TuragaLab.
- **Whole-brain LIF model:** Shiu et al. 2024 (Nature), philshiu/Drosophila_brain_model.
- **Microduck robot, simulation and walking policies:** Pollen Robotics (microduck_rl).

Please cite the original works if you use this. Code in this repository: MIT (see `LICENSE`).
