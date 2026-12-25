"""TCAFF on two real robots of the open Kimera-Multi subset (criterion C4)."""
import argparse
import json
import os

import numpy as np

import common as cm
from robotdatapy.transform import T_RDFFLU

KAPPA_S, WINDOW = 15.0, 5       # the paper's changes for its Kimera-Multi experiment
MAX_M, MAX_DEG = 2.97, 2.07     # paper Table I, opposite directions: mean + 2 std


def shift(data, t0):
    """Shift a robotdatapy object so that its clock starts at t0."""
    data.set_times(np.array(data.times) - t0)
    return data


def main():
    """Shift both recordings to a common start, run mapping and TCAFF, compare with truth."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--offset", type=float, default=0.0, help="extra delay of sparkal2 (s)")
    ap.add_argument("--set", nargs="*", default=[], metavar="group.key=value",
                    help="change a parameter, e.g. tcaff.h_diff=1.0 (not the criterion run)")
    args = ap.parse_args()
    params = cm.load_params()
    params["mapping"]["kappa"] = int(round(KAPPA_S / params["mapping"]["ts"]))
    params["tcaff"]["window_len"] = WINDOW
    for item in args.set:
        key, value = item.split("=")
        group, key = key.split(".")
        params[group][key] = type(params[group][key])(float(value))
    names = ["sparkal1", "sparkal2"]
    robots, gt, ends = [], {}, []
    for name in names:
        est = cm.PoseData.from_bag(os.path.join(args.data, f"{name}_vio.bag"),
                                   f"/{name}/kimera_vio_ros/odometry", interp=True, time_tol=10.0,
                                   T_postmultiply=T_RDFFLU)
        # the odometry is a camera pose (x right, z ahead), the ground truth a body pose (x ahead)
        true = cm.PoseData.from_kmd_gt_csv(os.path.join(args.data, f"{name}_gt.csv"),
                                           interp=True, time_tol=10.0)
        det = os.path.join(args.out, f"{name}.json")
        rob = cm.make_robot(name, [n for n in names if n != name], est, det, params)
        t0 = rob.fastsam3d_detections.times[0] - (args.offset if name == names[1] else 0.0)
        for d in (est, true, rob.fastsam3d_detections):
            shift(d, t0)
        # The 100 s are cut from a long run: the odometry origin is hundreds of metres away, where
        # 1 deg of heading moves the frame by metres. Start the odometry frame at the clip start.
        x, y, psi = cm.transform_2_xypsi(est.T_WB(max(0.0, est.times[0])))
        print(f"[kimera] {name}: odometry origin moved by {np.hypot(x, y):.0f} m to the clip start")
        est.T_premultiply = np.linalg.inv(cm.xypsi_2_transform(x, y, psi))
        ends.append(rob.fastsam3d_detections.times[-1])
        for lab, p in (("odometry", est), ("ground truth", true)):
            a, b = p.T_WB(20.0), p.T_WB(22.0)
            step = np.linalg.inv(a)[:3, :3] @ (b[:3, 3] - a[:3, 3])
            print(f"[kimera] {name} {lab}: motion in the body frame, 20-22 s: {np.round(step, 2)}; "
                  f"body z axis in world {np.round(a[:3, 2], 2)}")
        robots.append(rob)
        gt[name] = true
    rec = cm.run_alignment(robots, gt, 0.0, float(min(ends)), params)
    t = np.arange(0, min(ends), 5.0)
    d = [np.linalg.norm(gt[names[0]].T_WB(x)[:2, 3] - gt[names[1]].T_WB(x)[:2, 3]) for x in t]
    print("[kimera] true distance between the robots every 5 s:", np.round(d, 0).tolist())
    ok, res = True, {}
    for (a, b), r in rec.items():
        given = [k for k, T in enumerate(r["est"]["TCAFF"]) if not np.any(np.isnan(T))]
        err = [cm.error(g, e) for g, e in zip(r["gt"], r["est"]["TCAFF"])]
        res[f"{a}->{b}"] = {"t": r["t"], "err": err,
                            "meas_err": [[cm.error(g, cm.xypsi_2_transform(*z)) for z in zs]
                                         for g, zs in zip(r["gt"], r["zs"])],
                            "map": r["map"]}
        near = sum(any(m[0] < 3 and m[1] < 5 for m in ms) for ms in res[f"{a}->{b}"]["meas_err"])
        print(f"[kimera] {a}<-{b}: estimate in {len(given)}/{len(err)} s"
              + (f", first at {r['t'][given[0]]:.0f} s" if given else "")
              + f"; map sizes up to {max(m[0] for m in r['map'])}; seconds with a measurement "
                f"within 3 m and 5 deg: {near}")
        for m in r["est"]:
            s = cm.summarise([r], m)
            print(f"    {m:10s} estimate {100 * (1 - s['none']):5.1f} % of the time, error "
                  f"{s['trans']:.2f} +- {s['trans_std']:.2f} m, {s['rot']:.2f} +- {s['rot_std']:.2f} deg")
        s = cm.summarise([r], "TCAFF")
        ok = ok and bool(given) and s["trans"] <= MAX_M and s["rot"] <= MAX_DEG
    tag = "_".join([f"off{args.offset:g}"] + args.set)
    with open(os.path.join(args.out, f"kimera_{tag}.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh)
    print(f"[C4] bounds {MAX_M} m, {MAX_DEG} deg (paper 1.63 +- 0.67 m, 1.11 +- 0.48 deg): "
          f"{'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
