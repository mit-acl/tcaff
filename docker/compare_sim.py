"""TCAFF against single CLIPPER solutions on simulated robots (criteria C2, C3 and C5)."""
import argparse
import json
import os

import motmetrics as mm
import numpy as np

import common as cm
from tcaff.mot.motion_model import MotionModel
from tcaff.mot.multi_object_tracker import MultiObjectTracker

sim = cm.sim


def report(name, s):
    """One table line."""
    print(f"  {name:10s} correct {100 * s['correct']:5.1f} %  none {100 * s['none']:5.1f} %  wrong of "
          f"given {100 * s['wrong_of_given']:5.1f} %  mean error {s['trans']:.2f} m {s['rot']:.2f} deg",
          flush=True)


def experiment_overlap(params, seeds, duration):
    """C2: two robots in one room."""
    records = []
    for seed in range(seeds):
        times, raw = sim.scenario(100 + seed, 2, duration)
        robots, gt = cm.simulated_robots(times, raw, params)
        out = cm.run_alignment(robots, gt, times[0], times[-1], params)
        records += list(out.values())
        s = cm.summarise(out.values(), "TCAFF")
        c = cm.summarise(out.values(), "CLIPPER10")
        maps = np.array([m for r in out.values() for m in r["map"]])
        print(f"  seed {seed}: TCAFF correct {100 * s['correct']:.0f} % ({s['trans']:.2f} m, "
              f"{s['rot']:.2f} deg), CLIPPER10 correct {100 * c['correct']:.0f} % "
              f"({c['trans']:.2f} m, {c['rot']:.2f} deg), map size {maps.mean():.0f}", flush=True)
    res = {m: cm.summarise(records, m) for m in records[0]["est"]}
    print(f"[C2] {seeds} seeds, {duration:.0f} s, both directions")
    for m, s in res.items():
        report(m, s)
    best = max((m for m in res if m != "TCAFF"), key=lambda m: res[m]["correct"])
    ok = (res["TCAFF"]["correct"] >= res[best]["correct"]
          and res["TCAFF"]["wrong_of_given"] <= res["CLIPPER6"]["wrong_of_given"])
    print(f"[C2] best single CLIPPER: {best}; {'PASS' if ok else 'FAIL'}", flush=True)
    return ok, res


def experiment_leave(params, seeds, leave=(50.0, 160.0), duration=220.0, twin_block=True):
    """C3: one robot leaves the room and returns. C3b (not a criterion): no twin block."""
    label = "[C3]" if twin_block else "[extra C3b, second room without the twin block]"
    clean, back, rows = 0, 0, []
    kappa_s = params["mapping"]["kappa"] * params["mapping"]["ts"]
    records = []
    for seed in range(seeds):
        times, raw = sim.scenario(200 + seed, 2, duration, leave, twin_block)
        robots, gt = cm.simulated_robots(times, raw, params)
        rec = cm.run_alignment(robots, gt, times[0], times[-1], params, pairs=[("R0", "R1")])
        rec = rec["R0", "R1"]
        records.append(rec)
        t = np.array(rec["t"]) - rec["t"][0]
        err = np.array([cm.error(g, e) for g, e in zip(rec["gt"], rec["est"]["TCAFF"])])
        bad_new, dropped = 0, None
        for k in range(1, len(t)):
            new = rec["tree"][k] is not None and rec["tree"][k] is not rec["tree"][k - 1]
            if rec["tree"][k] is None and rec["tree"][k - 1] is not None and dropped is None:
                dropped = float(t[k])
            apart = leave[0] + kappa_s <= t[k] <= leave[1]
            if new and apart and not (err[k, 0] <= cm.OK_M and err[k, 1] <= cm.OK_DEG):
                bad_new += 1
        last = err[t >= duration - 20]
        good_end = bool(np.all(~np.isnan(last)) and last[:, 0].mean() <= cm.OK_M
                        and last[:, 1].mean() <= cm.OK_DEG)
        clean += bad_new == 0
        back += good_end
        end = (f"{last[:, 0].mean():.2f} m {last[:, 1].mean():.2f} deg" if good_end or
               not np.any(np.isnan(last)) else "no estimate all the time")
        rows.append((seed, bad_new, dropped, good_end))
        print(f"  seed {seed}: wrong new alignments while apart {bad_new}, first dropped at "
              f"{dropped} s, last 20 s: {end}", flush=True)
    for m in ("TCAFF", "CLIPPER6", "CLIPPER10"):
        report(m, cm.summarise(records, m))
    ok = clean >= np.ceil(0.9 * seeds) and back >= np.ceil(0.8 * seeds)
    print(f"{label} no wrong new alignment in {clean}/{seeds}, correct at the end in {back}/{seeds}: "
          f"{'PASS' if ok else 'FAIL'}", flush=True)
    return ok, rows


def tracker(name, others):
    """Released tracker with its default gates and a constant-velocity model."""
    dt = sim.DT
    A = np.eye(4)
    A[0, 2] = A[1, 3] = dt
    q = np.array([[dt**4 / 4, dt**3 / 2], [dt**3 / 2, dt**2]])
    Q = np.kron(q, np.eye(2))
    model = MotionModel(A=A, H=np.eye(2, 4), Q=Q, R=np.eye(2) * 0.1**2,
                        P0=np.diag([0.01, 0.01, 1.0, 1.0]))
    mot = MultiObjectTracker(camera_id=name, connected_cams=others, track_motion_model=model)
    nan = np.full((4, 4), np.nan)
    mot.neighbor_frame_align = {o: nan for o in others}
    mot.neighbor_frame_align_cov = {o: np.zeros((3, 3)) for o in others}
    return mot


def run_mot(times, raw, people, dets, align):
    """Collaborative tracking; align(ego, other, k) gives T_ego_other and its covariance."""
    names = [f"R{i}" for i in range(len(raw))]
    mots = {n: tracker(n, [o for o in names if o != n]) for n in names}
    acc = {n: mm.MOTAccumulator(auto_id=True) for n in names}
    for k in range(len(times)):
        for n, rob in zip(names, raw):
            for o in mots[n].connected_cams:
                mots[n].neighbor_frame_align[o], mots[n].neighbor_frame_align_cov[o] = align(n, o, k)
            T = rob["est"][k]
            d = dets[n][k]
            z = (d @ T[:3, :3].T + T[:3, 3])[:, :2] if len(d) else np.zeros((0, 2))
            zs = [p.reshape(2, 1) for p in z]
            mots[n].local_data_association(zs, np.arange(len(zs)), [np.eye(2) * 0.1**2] * len(zs))
        obs = [o for n in names for o in mots[n].get_observations()]
        for n, rob in zip(names, raw):
            mots[n].add_observations([o for o in obs if o.destination == n])
            mots[n].dkf()
            mots[n].track_manager()
            mots[n].groups_by_id = []
            T = rob["gt"][k] @ np.linalg.inv(rob["est"][k])
            tr = mots[n].get_tracks(format="dict")
            pts = np.array([T[:2, :2] @ p[:2] + T[:2, 3] for p in tr.values()]).reshape(-1, 2)
            dist = mm.distances.norm2squared_matrix(people[k][:, :2], pts, max_d2=1.0)
            acc[n].update(list(range(people.shape[1])), [i[1] for i in tr], dist)
    mh = mm.metrics.create()
    tab = mh.compute_many(list(acc.values()), names=names, generate_overall=True, metrics=[
        "mota", "motp", "num_misses", "num_false_positives", "num_switches", "num_objects"])
    return tab.loc["OVERALL"].to_dict()


def experiment_mot(params, seeds, duration):
    """C5: four robots, six pedestrians, three sources of frame alignment."""
    acc = {"truth": [], "TCAFF": [], "CLIPPER10": [], "none": []}
    fixed_P = np.diag([0.21**2, 0.21**2, np.deg2rad(1.5)**2])
    errs = []
    for seed in range(seeds):
        times, raw = sim.scenario(300 + seed, 4, duration)
        rng = np.random.default_rng(900 + seed)
        people = sim.pedestrians(rng, times)
        names = [f"R{i}" for i in range(4)]
        dets = {n: sim.person_detections(rng, r["poses"], people) for n, r in zip(names, raw)}
        robots, gt = cm.simulated_robots(times, raw, params)
        out = cm.run_alignment(robots, gt, times[0], times[-1], params)
        errs += list(out.values())
        idx = {n: i for i, n in enumerate(names)}
        step = int(round(params["tcaff"]["ts"] / sim.DT))

        def truth(a, b, k, raw=raw, idx=idx):
            Ta = raw[idx[a]]["gt"][k] @ np.linalg.inv(raw[idx[a]]["est"][k])
            Tb = raw[idx[b]]["gt"][k] @ np.linalg.inv(raw[idx[b]]["est"][k])
            return np.linalg.inv(Ta) @ Tb, np.zeros((3, 3))

        def stored(method, out=out, step=step):
            return lambda a, b, k: (out[a, b]["est"][method][k // step], fixed_P)

        methods = {"truth": truth, "TCAFF": stored("TCAFF"), "CLIPPER10": stored("CLIPPER10"),
                   "none": lambda a, b, k: (np.full((4, 4), np.nan), fixed_P)}
        for m, f in methods.items():
            acc[m].append(run_mot(times, raw, people, dets, f))
        print(f"  seed {seed}: MOTA " + ", ".join(f"{m} {acc[m][-1]['mota']:.3f}" for m in acc),
              flush=True)
    for m in ("TCAFF", "CLIPPER10"):
        report(m, cm.summarise(errs, m))
    mota = {m: 1 - sum(r["num_misses"] + r["num_false_positives"] + r["num_switches"] for r in v)
            / sum(r["num_objects"] for r in v) for m, v in acc.items()}
    ok = (mota["truth"] >= mota["TCAFF"] > mota["CLIPPER10"]
          and mota["truth"] - mota["TCAFF"] <= 0.15)
    print("[C5] MOTA over all seeds: " + ", ".join(f"{m} {v:.3f}" for m, v in mota.items())
          + f" (paper, real data: truth 0.827, TCAFF 0.761): {'PASS' if ok else 'FAIL'}", flush=True)
    return ok, mota


def main():
    """Run the chosen experiments and store a JSON summary."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", default="C2,C3,C3b,C5")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--mot-seeds", type=int, default=3)
    ap.add_argument("--duration", type=float, default=120.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    params = cm.load_params()
    todo, res = args.which.split(","), {}
    if "C2" in todo:
        res["C2"] = experiment_overlap(params, args.seeds, args.duration)
    if "C3" in todo:
        res["C3"] = experiment_leave(params, args.seeds)
    if "C3b" in todo:
        res["C3b"] = experiment_leave(params, args.seeds, twin_block=False)
    if "C5" in todo:
        res["C5"] = experiment_mot(params, args.mot_seeds, args.duration)
    name = os.path.join(args.out, f"compare_sim_{'_'.join(todo)}.json")
    with open(name, "w", encoding="utf-8") as fh:
        json.dump({k: {"pass": bool(v[0]), "data": v[1]} for k, v in res.items()}, fh, indent=1)


if __name__ == "__main__":
    main()
