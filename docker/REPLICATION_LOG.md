---
venue: ICRA
year: 2025
repo: mit-acl__tcaff
url: https://github.com/mit-acl/tcaff
commit: ff4ceab
paper: "TCAFF: Temporal Consistency for Robot Frame Alignment"
languages: Python (CLIPPER in C++ through pybind11)
ros: none (reads ROS 1 bags with the rosbags package)
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/run_demo.sh, docker/make_dataset.py, docker/simulate.py, docker/common.py, docker/compare_sim.py, docker/check_demo.py, docker/fetch_kimera_subset.sh, docker/kimera_detect.py, docker/kimera_align.py, docker/run_kimera.sh
base_image: ubuntu:22.04
gpu_required: "no"
data: "synthetic (own simulator, a stand-in) plus downloaded open Kimera-Multi subset of the same group (4.35 GB) and FastSAM-x weights (145 MB); the authors' data set needs a Google Form and was not requested"
demo: released demo.py unmodified on a simulated four-robot data set; TCAFF against single CLIPPER solutions, a robot that leaves and returns, and the released tracker on simulated pedestrians; separate script for two real robots of the Kimera-Multi subset
run_command: docker build -t tcaff:demo . && docker run --rm tcaff:demo
result: partial
result_detail: "authors' data only by Google Form, so the paper's 0.43 m / 2.3 deg / MOTA 0.761 not checked; 1 of 5 preset criteria met: unmodified demo.py on simulated robots aligns 12/12 pairs (0.08 m, 0.66 deg); simulated: TCAFF correct 87.9 % of the time with 0 % wrong, best single CLIPPER 92.1 % with 2.9 % wrong; MOTA 0.578 (CLIPPER 0.631, true frames 0.725); real open Kimera-Multi subset: no alignment with released parameters (paper, other recording: 1.63 m, 1.11 deg)"
fixes: "git+ssh dependencies of setup.py installed over https at the same commits; NumPy pinned to 1.26 (the pinned PyTorch 2.1.2 needs NumPy 1); BLAS/LAPACK for CLIPPER; own simulator, evaluation and Kimera-Multi scripts because the data set is not open; upstream files unchanged"
image_size: 2.33 GB
build_minutes: 6
work_minutes: 205
date: "2026-12-25"
---

## Summary

TCAFF aligns the coordinate frames of two robots that exchange sparse object maps, with no initial
frame: CLIPPER proposes up to four alignments each second and a multiple-hypothesis Kalman filter keeps the
sequence that is consistent over time. The released code installs (after small packaging repairs) and runs.
The authors' data set (four robots, six pedestrians) is only given after a Google Form, so **none of the
paper's numbers for it (0.43 m, 2.3 deg, MOTA 0.761) could be checked**.

What was run instead:

- **Simulated robots** (a stand-in). The unmodified `demo.py` with the released parameters aligns all 12
  robot pairs (0.08 m, 0.66 deg). In the easy case TCAFF gives no wrong alignment at all, but it starts later than
  a single CLIPPER solution, so it is right for a smaller share of the time. In rooms with a regular
  block of equal boxes it sometimes locks on to a wrong frame and keeps it.
- **Real data**: the open Kimera-Multi subset that the same group publishes for ROMAN, with two robots in opposite
  directions, as in the second row of the paper's Table I (but not the same recording: the two halves are three
  days apart). With the released parameters TCAFF gave no alignment; at a higher segmentation resolution it
  accepted one that is 10-12 m and 10 deg wrong. The paper reports 1.63 m and 1.11 deg.

One of five criteria fixed before the first run was met. Result: partial.

## Repository

- `tcaff/tcaff` (filter), `tcaff/realign` (CLIPPER, several near-optimal solutions, weighted Arun, ICP), `tcaff/mot`
  (tracker, used both for object maps and pedestrians), `tcaff/fastsam3D` (RGB-D segments).
- `demo/demo.py` with `demo/params/tcaff_mot_dataset.yaml`: frame alignment of four robots from ROS bags (odometry,
  ground truth) and stored FastSAM detections. It does not run the pedestrian tracker and computes no MOTA.
- CLIPPER (`mit-acl/clipper`) is built from the same commit e514dc2.
- No tests, no sample data, no numeric simulation study in the paper that could be repeated.

## Steps

1. **Data.** README: Google Form only. Checked for an open copy: releases (none), branches (`main`, `puma`), the three issues
   (issue 2: data shared by e-mail after the form; issue 3: request to publish on Hugging Face, no answer), git
   history, paper, Hugging Face, `acl.mit.edu/tcaff` and `/motlee` (404). Nothing found; the form was not filled in. The full
   Kimera-Multi data also needs a form. The README of `mit-acl/roman` links an open Google Drive folder with
   100 s of two Kimera-Multi robots (`sparkal1`, `sparkal2`; colour, depth, Kimera-VIO odometry, ground truth): used.
2. **Criteria** (written before the first run, not changed): C1 `demo.py` on simulated data <= 0.65 m and 3.5 deg (1.5 x the
   paper), all pairs aligned. C2 share of time with a correct estimate (1 m, 5 deg) at least that of the best single-CLIPPER
   setting, and no more wrong estimates than CLIPPER with 6 objects (10 seeds). C3 a robot leaves for another room: no wrong new
   alignment in 9 of 10 seeds, correct at the end in 8 of 10. C4 real data within the paper's mean + 2 std (2.97 m, 2.07 deg).
   C5 MOTA: true frames >= TCAFF > CLIPPER (10 objects), TCAFF within 0.15 of the true frames.
3. **Install.** `pip install .` stops: `setup.py` names FastSAM, robotdatapy and plot_utils with `git+ssh://git@github.com`, which
   needs ssh and a key registered at GitHub (`git clone ... 'ssh://****@github.com/CASIA-IVA-Lab/FastSAM' ... exit code: 128`).
   Checked again in a clean Ubuntu 22.04 container without a key: with `git+https://github.com/` in these three lines, and
   nothing else changed, `pip install .` works and brings all dependencies, also `clip` (but see "Later checks": with the newest NumPy
   and SciPy, `demo.py` stops). The image installs the packages
   one by one with `--no-deps`, and therefore names CLIP itself. NumPy is pinned because PyTorch 2.1.2 (our choice) was built
   for NumPy 1 (`_ARRAY_API not found` with NumPy 2). FastSAM and YOLOv7 are imported even when stored
   detections are used. All modules import except `tcaff.fastsam3D.fastsam3D_batch` (needs `cv_bridge`, and still has the old
   names `FastSAM.fastsam`, `robot_utils`, `fastsam3D`).
4. **Simulated data set** (`docker/simulate.py`): 10 x 10 m room, 21 random boxes and a regular 3 x 3 block of equal boxes, robots
   on random paths, 70 deg camera, 80 % detection, 8 cm noise plus a fixed 8 cm offset per robot and object, 10 false
   objects per robot, one-frame clutter, drifting odometry from an unknown start. `make_dataset.py` writes it as the bags and JSON
   files that `demo.py` expects. These values were chosen once and not tuned. Released parameters without any change.
5. **Real data.** The authors' `FastSAM3D` ran on the CPU (FastSAM-x, 10 Hz, image size 256 as in the group's ROMAN demo; the paper
   and the repository do not give the size), then their mapper and TCAFF with kappa = 15 s and W = 5, the two changes the paper
   states. Both clips were shifted to a common start (the robots then pass each other after about 45 s).
   Two errors of our evaluation script were corrected after the first run, which had also failed with no estimate: the ground truth is a
   body pose (x ahead) and must not be turned like the camera pose of the odometry; and the odometry frames were
   re-started at the start of the clip (their origin was 203 m and 230 m away). The criterion was not touched.
6. **C3 has a true ambiguity that we built in by mistake**: the simulator put the same 3 x 3 block in both rooms. C3 stays FAIL as run;
   the extra run C3b without the twin block is listed beside it.

## Result

Full demo (now `FULL=1`), `--cpus=2`, 40 min on a busy computer. One of the four simulated criteria is met; real data `FAIL`.

| Criterion | Ours | Paper (other data) | |
| --- | --- | --- | --- |
| C1 `demo.py`, simulated, 12 pairs, 120 s | 0.082 m, 0.66 deg | 0.43 m, 2.3 deg (their data set) | PASS |
| C2 TCAFF correct / wrong among given | 87.9 % / 0.0 % | - | FAIL |
| C2 best single CLIPPER (6 objects) | 92.1 % / 2.9 % | - | |
| C3 no wrong alignment while apart / correct at the end | 4 of 10 / 4 of 10 | Fig. 3: rejected | FAIL |
| C3b (extra) without the twin block | 9 of 10 / 7 of 10 | | (below 8 of 10) |
| C4 Kimera-Multi, opposite directions, real | no estimate in 101 s | 1.63 +- 0.67 m, 1.11 +- 0.48 deg | FAIL |
| C5 MOTA true frames / TCAFF / CLIPPER 10 | 0.725 / 0.578 / 0.631 | 0.827 / 0.761 / about 0.67 (Fig. 5) | FAIL |

Two short runs (1 seed, 60 s) for comparison: first C1, C3, C5 pass and C2 fails; last, with the final image, C1 and C5 pass and C2, C3
fail (MOTA true/TCAFF/CLIPPER10 0.771/0.664/0.656 and 0.771/0.678/0.644). The table above is the full run and decides.

C2, all methods (10 seeds, both directions, 120 s; the single CLIPPER solution is held until the next accepted one):

```
  TCAFF      correct  87.9 %  none  12.1 %  wrong of given   0.0 %  mean error 0.09 m 0.97 deg
  CLIPPER6   correct  92.1 %  none   5.1 %  wrong of given   2.9 %  mean error 0.18 m 1.87 deg
  CLIPPER8   correct  90.7 %  none   8.6 %  wrong of given   0.8 %  mean error 0.12 m 1.11 deg
  CLIPPER10  correct  83.4 %  none  16.5 %  wrong of given   0.1 %  mean error 0.11 m 1.08 deg
  CLIPPER12  correct  77.0 %  none  21.7 %  wrong of given   1.6 %  mean error 0.12 m 1.47 deg
  CLIPPER14  correct  44.9 %  none  51.2 %  wrong of given   8.0 %  mean error 0.17 m 2.22 deg
```

- **C2:** the paper's idea shows (no wrong estimate, smallest error, no threshold on the number of objects to choose), but the filter
  needs 8 s of consistent measurements before its first estimate, and that costs more time than it gains here.
- **C3 / C3b:** TCAFF drops the old alignment 105-120 s into most runs, that is 55-70 s after the robot left (40 steps without a measurement
  plus the window and the map memory). In C3b it accepted a wrong alignment while apart in 1 of 10 seeds, and was wrong at
  the end in 3 of 10. Single CLIPPER with 6 objects is wrong in 43 % of its estimates there; with 10 objects in 6.7 % (TCAFF 13.1 %).
- **C5:** per seed, TCAFF/CLIPPER10 0.641/0.639, 0.431/0.620, 0.663/0.634. In seed 1 one robot pair locked on to a wrong frame. The
  tracker's own settings are not released: class defaults and a constant-velocity model were used. Without any exchange of
  frames MOTA is 0.393. A 10-object threshold is favoured by this simulator, because the ambiguous block has 9 boxes.

Real data, other settings (not criterion runs):

| Setting | TCAFF | Seconds with a near-true CLIPPER measurement (3 m, 5 deg) |
| --- | --- | --- |
| released, size 256 (C4) | none | 0 of 101 |
| threshold 8.0 (paper text) instead of 9 | none | 0 |
| `h_diff` 1, `wh_scale_diff` 4 (commented-out values of the released file) | 5 s at the end, wrong (> 100 m) | 3-4 |
| the same with epsilon 0.5, sigma 0.2 | none | 2 |
| released, size 1024 (class default), 5 Hz, 50 s around the crossing | 21 of 50 s, 12.1 m / 10.4 deg and 10.1 m / 10.2 deg wrong | 1-2 |

The loosened size filter at size 1024 was stopped after about 5 min without a result (very large association matrices).
The ground truth was checked by fitting the odometry paths to it: both give the same alignment within 3 m and 1.5 deg, so
the 10-12 m are a wrong alignment. At size 256, about 25 mapped objects of one robot lie within 0.5 m of one of the other at the
crossing, but the size filter leaves only 0-2 of these pairs. Is the difference to the paper due to the three days between the
recordings (parked cars change), to the segmentation settings, or to size limits other than the released indoor ones? Not confirmed.

### Observations on the code

- `tree.py:59-80`: the measurement list is cut inside the loop over the leaves and the cut list is used for the next leaf. A
  measurement that is far from the first leaf is lost for all others. Test: leaves at x = 0 and 3 m, measurement at 3.1 m: no leaf
  takes it; in the other order the leaf at 3 m does.
- `node.py:47`: `mahalanobis_diff` already returns the squared distance and is squared again, so the cost grows with the fourth power
  (2 sigma: 8.0 instead of 2.0 as in eq. (4); the cost of "no measurement" is 6.9). It makes the gate narrower, about 1.9
  instead of 3.7 sigma; the released threshold 9 was presumably tuned with it.
- `tree.py:74`: the heading limit `DIFF_TOL[2]` = 0.7 rad is never used; the 2.0 of the position is applied to the angle.
- Do the first two matter? No effect was visible here. With the list kept per leaf, or with the cost of eq. (4), the results on the same seeds stay the
  same: C2 84.8 % correct and no wrong estimate in all three versions (3 seeds); C3b (5 seeds) correct at the end in 3 of 5 in all
  three, wrong alignment while apart in 0, 0 and 1 seeds (released, per leaf, eq. (4)).
- Runs differ on identical data: CLIPPER starts from an unseeded random vector (`clipper/src/utils.cpp:22-28`, `clipper.cpp:73`) and TCAFF
  passes no start. C3 seed 0 ended correct (0.04 m) in two runs and wrong in a third (3.92 m, a wrong alignment while
  apart). The counts of C3, C3b and C5 can therefore change by a seed or so, and small differences between versions mean nothing.
- `max_obj_width` in the parameter file has no effect (`TCAFFManager` never reads it).
- `demo/robot.py:62` calls `get_vals`, which robotdatapy does not have (`get_val`); the bare `except` hides it and the pose at the
  current time is used instead of the pose at the detection time.
- `TCAFFDataProcessor(perform_mot=True)` cannot run: `Robot` has no `mot_info`, and `update_mot_global_info` is called without its
  argument (`tcaff_data_processory.py:67-72`). For C5 the tracker was called directly.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/mit-acl__tcaff.git
cd mit-acl__tcaff
docker build -t tcaff:demo .
```

With the files next to this log, the commands are:

```bash
docker run --rm tcaff:demo                         # short: C1, and C2 with 2 seeds, about 7 min
docker run --rm -e FULL=1 tcaff:demo               # C1, C2, C3, C3b and C5, about 1 h
mkdir -p out && chmod 777 out
bash docker/fetch_kimera_subset.sh <data>          # 4.5 GB
docker run --rm -v <data>:/data:ro -v "$PWD/out:/out" tcaff:demo docker/run_kimera.sh          # C4
# other settings: docker/run_kimera.sh --set tcaff.h_diff=1 tcaff.wh_scale_diff=4
```

The first version of the demo ran all simulated criteria by default and ended with `FAIL`. The demo now prints each
criterion with the same limits, and its exit code only covers the working parts: the installation, C1, and a comparison that
runs to its end (`STRICT=1`: every criterion that was run).

With the authors' data set, mounted read-only (tested only with the simulated data set in the same layout,
`data/kimera_odom/<robot>.bag` and `fastsam_data/<robot>.json`):

```bash
docker run --rm -v <data set>:/data:ro -v "$PWD/out:/out" -e TCAFF_MOT_DATASET=/data tcaff:demo \
    python3 demo/demo.py --params demo/params/tcaff_mot_dataset.yaml --output /out/tcaff_mot_dataset.png
```

## Later checks for the pull request

**Installation with today's packages**, in a clean Ubuntu 22.04 container (Python 3.10, CLIPPER built as in the README, `demo.py` on
the simulated data set):

| NumPy | SciPy | `demo.py` |
| --- | --- | --- |
| 2.2.6 | 1.15.3 (what pip chooses) | `LinAlgError: SVD did not converge` |
| 2.2.6 | 1.14.1 | segmentation fault in the first call of CLIPPER (`score_pairwise_consistency`) |
| 1.26.4 | 1.15.3 | `LinAlgError: SVD did not converge` |
| 1.26.4 | 1.14.1 | runs, 0.082 m, 0.66 deg |

- SciPy: while there is no alignment, `alignment_results.py:33` gives a matrix of NaN to `Rotation.from_matrix`. SciPy up to 1.15.1
  returns NaN, 1.15.2 and 1.15.3 raise an error. With the check for NaN moved before this call, the error is gone (the run then
  reaches the segmentation fault of NumPy 2).
- NumPy: CLIPPER fetches pybind11 2.9.2, and pybind11 supports NumPy 2 only since version 2.12.
- The last row is a new installation with only `setup.py` changed: https in the three addresses, `numpy<2` and `scipy<1.15`.
  With it, the README steps and `demo.py` work.

Simulated robots as in C2 (seeds 0 to 4, both directions, 120 s), with a fixed start vector for CLIPPER, so that two versions can
be compared directly:

- **Random start:** `clipper.solve(u0)` accepts a start vector. With a fixed one, three runs of seed 0 were identical in all digits;
  without it they differ by less than 1 mm and 0.01 deg in this simple case, and more in the ambiguous cases (C3).
- **List kept per leaf (`tree.py`):** the unit test takes the measurement in both orders of the leaves. In the simulated runs, 0 to
  0.4 % of the pairs of leaf and measurement inside the gate are lost (0, 8, 31, 58 and 151 of 37 000 to 63 000), and the results
  of all five seeds are identical with and without the change.
- **`get_val` instead of `get_vals` (`robot.py:62`):** no difference when a detection and the mapping step have the same time. With the
  mapping 0.04 s after each detection:

| Seed | Released | With `get_val` |
| --- | --- | --- |
| 0 | 0.092 m, 0.49 deg | 0.074 m, 0.52 deg |
| 1 | 0.109 m, 1.78 deg | 0.067 m, 1.00 deg |
| 2 | 0.128 m, 2.03 deg | 0.091 m, 1.68 deg |
| 3 | 0.128 m, 0.67 deg | 0.090 m, 0.54 deg |
| 4 | 0.096 m, 0.58 deg | 0.080 m, 0.38 deg |

- **`node.py:47`:** the line is the same since the first commit of the filter (January 2024), without a comment, so it is open
  whether the extra power is on purpose.

## Limitations / notes

- The paper's data set was not available, so Fig. 3, Fig. 5, Fig. 6 and Table II are not reproduced. Table I was only tried
  on a different recording; "same direction" has no open data.
- All simulated numbers depend on our simulator, which is easier than reality in noise and harder in the regular block of boxes.
- The ICP baseline (needs Open3D), the YOLOv7 person detector and the timing table were left out.
- The errors of `demo.py` are means of pair means over the time with an estimate, like the paper's.
- The container had two CPU cores (`--cpus=2`) on a computer that was busy with other work.
- CLIPPER is compiled with `-march=native`, so the image is tied to the CPU family of the build host.

## Reviewer note (2026-12-25)

- Compared with the raw results of the full run (`compare_sim_C2_C3_C5.json`, logs): C1 0.0816 m and 0.656 deg; C2 87.9 % and 0.0 % against 92.1 % and 2.9 %; C3 4 of 10 and 4 of 10 (counted again per seed); C5 0.725 / 0.578 / 0.631. All as in the table.
- Confirmed in the source: the measurement list is cut inside the loop over the leaves and used again for the next leaf (`tree.py:59-80`); `nlml` squares a value that is already the squared distance (`node.py:47`); the heading is compared with the limit of the position (`tree.py:74`); `robot.py:62` calls a method that does not exist, inside a bare `except`.
- The criteria C2, C3 and C5 compare methods in a simulator of our own, C2 with the best of seven CLIPPER settings, which nobody knows beforehand. Their failure is no evidence against the paper. C4 uses two recordings made three days apart, which the paper did not use.
- `partial`: the released demo runs unchanged on simulated robots, but no number of the paper could be checked without the data set.
