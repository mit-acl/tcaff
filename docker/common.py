"""Shared helpers: build the authors' Robot objects, run them, and the single-CLIPPER baseline."""
import os
import sys
import tempfile
import time

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "demo"))

from alignment_results import AlignmentResults  # noqa: E402
from detections import DetectionData  # noqa: E402
from robot import Robot  # noqa: E402
from robotdatapy.data import PoseData  # noqa: E402
from robotdatapy.transform import T_FLURDF  # noqa: E402
from tcaff.mot.motion_model import MotionModel  # noqa: E402
from tcaff.mot.multi_object_tracker import MultiObjectTracker  # noqa: E402
from tcaff.realign.frame_aligner import AssocMethod, FrameAligner  # noqa: E402
from tcaff.tcaff.tcaff_manager import TCAFFManager  # noqa: E402
from tcaff.utils.transform import transform_2_xypsi, xypsi_2_transform  # noqa: E402
from tcaff_data_processory import TCAFFDataProcessor  # noqa: E402

import simulate as sim  # noqa: E402

PARAMS = os.path.join(os.path.dirname(HERE), "demo", "params", "tcaff_mot_dataset.yaml")
CLIPPER_SWEEP = (6, 8, 10, 12, 14, 16, 18)
OK_M, OK_DEG = 1.0, 5.0


def load_params(path=PARAMS):
    """The released parameter file."""
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def make_manager(tc):
    """TCAFFManager with the arguments that demo.py passes."""
    keys = ("prob_no_match", "exploring_branching_factor", "window_len", "max_branch_exp",
            "max_branch_main", "rho", "clipper_epsilon", "clipper_sigma", "clipper_mult_repeats",
            "max_obj_width", "h_diff", "wh_scale_diff", "num_objs_req", "max_opt_fraction",
            "steps_before_main_tree_deletion", "main_tree_obj_req")
    return TCAFFManager(**{k: tc[k] for k in keys})


def make_robot(name, others, pose_est, det_file, params, T_BC=T_FLURDF):
    """Robot with mapper and frame alignment filters, set up as in demo.py."""
    mp = params["mapping"]
    dim = mp["dim"]
    Q = np.diag([mp["Q_el"]] * (dim - 2) + [mp["Q_el_w"], mp["Q_el_h"]])
    P0 = np.diag([mp["P0_el"]] * (dim - 2) + [mp["P0_el_w"], mp["P0_el_h"]])
    R = np.diag([mp["R_el"]] * dim)
    model = MotionModel(A=np.eye(dim), H=np.eye(dim), Q=Q, R=np.array([]), P0=P0)
    mapper = MultiObjectTracker(
        camera_id=name, connected_cams=others, track_motion_model=model, tau_global=0.0,
        tau_local=mp["tau"], alpha=2000, kappa=mp["kappa"], nu=mp["nu"], track_storage_size=1,
        dim_association=dim)
    dets = DetectionData(data_file=det_file, file_type="json", time_tol=0.1, T_BC=T_BC,
                         zmin=mp["zmin"], zmax=mp["zmax"], R=R, dim=dim)
    return Robot(name=name, neighbors=others, pose_est_data=pose_est, mapper=mapper,
                 frame_align_filters={o: make_manager(params["tcaff"]) for o in others}, mot=None,
                 fastsam3d_detections=dets, person_detector_3d_detections=None)


class SingleClipper:
    """The paper's benchmark: one CLIPPER solution, accepted with at least N associations."""

    def __init__(self, tc):
        self.fa = FrameAligner(method=AssocMethod.CLIPPER, num_objs_req=2,
                               clipper_epsilon=tc["clipper_epsilon"],
                               clipper_sigma=tc["clipper_sigma"])
        self.held = {n: np.full((4, 4), np.nan) for n in CLIPPER_SWEEP}
        self.accepted = {n: 0 for n in CLIPPER_SWEEP}

    def update(self, manager, ego, other):
        """Align two maps with the putative associations that TCAFF uses."""
        if len(ego) == 0 or len(other) == 0:
            return
        put = manager.get_putative_assoc(ego, other)
        if put.shape[0] == 0:
            return
        sol = self.fa.align_objects(static_objects=[ego.centroids[:, :2], other.centroids[:, :2]],
                                    static_ages=[ego.ages, other.ages], static_put_assoc=put)
        if not sol.success or not np.allclose(sol.transform[0, 0], sol.transform[1, 1]):
            return
        for n in CLIPPER_SWEEP:
            if sol.num_objs_associated >= n:
                self.held[n] = sol.transform
                self.accepted[n] += 1


def error(T_gt, T_est):
    """Translation (m) and rotation (deg) error as in alignment_results.py; nan if no estimate."""
    if np.any(np.isnan(T_est)) or np.any(np.isnan(T_gt)):
        return np.nan, np.nan
    x, y, a = transform_2_xypsi(np.linalg.inv(T_gt) @ T_est)
    return float(np.hypot(x, y)), float(abs(np.rad2deg(a)))


def run_alignment(robots, pose_gt, t0, tf, params, pairs=None):
    """Replay the data through the authors' processor.

    Returns {(ego, other): dict(t, gt, methods{name: [T]}, tree ids, measurements)}.
    """
    names = [r.name for r in robots]
    by_name = {r.name: r for r in robots}
    pairs = pairs or [(a, b) for a in names for b in names if a != b]
    proc = TCAFFDataProcessor(robots=robots, mapping_ts=params["mapping"]["ts"],
                              frame_align_ts=params["tcaff"]["ts"], perform_mot=False)
    base = {p: SingleClipper(params["tcaff"]) for p in pairs}
    out = {p: {"t": [], "gt": [], "zs": [], "tree": [], "map": [], "sec": [],
               "est": {"TCAFF": [], **{f"CLIPPER{n}": [] for n in CLIPPER_SWEEP}}} for p in pairs}
    helper = AlignmentResults()
    n_steps = int(round((tf - t0) / params["mapping"]["ts"]))
    for k in range(n_steps + 1):
        t = t0 + k * params["mapping"]["ts"]
        tic = time.perf_counter()
        proc.update(t)
        sec = time.perf_counter() - tic
        if not proc.fa_updated:
            continue
        for a, b in pairs:
            ra, rb, rec = by_name[a], by_name[b], out[a, b]
            filt = ra.frame_align_filters[b]
            base[a, b].update(filt, ra.get_map(), ra.neighbor_maps[b])
            rec["t"].append(t)
            rec["gt"].append(helper.get_Tij_gt(t, pose_gt[a], pose_gt[b], ra.pose_est_data,
                                               rb.pose_est_data, xytheta=False))
            rec["zs"].append([z.reshape(-1) for z in filt.latest_zs])
            rec["tree"].append(filt.faf.main_tree)
            rec["map"].append((len(ra.get_map()), len(ra.neighbor_maps[b])))
            rec["sec"].append(sec / len(pairs))
            rec["est"]["TCAFF"].append(filt.T.copy())
            for n in CLIPPER_SWEEP:
                rec["est"][f"CLIPPER{n}"].append(base[a, b].held[n].copy())
    return out


def summarise(records, method, window=None):
    """Shares of time (correct, wrong, none) and mean errors over all records."""
    et, er = [], []
    for rec in records:
        for t, gt, est in zip(rec["t"], rec["gt"], rec["est"][method]):
            if window is None or window[0] <= t - rec["t"][0] <= window[1]:
                e = error(gt, est)
                et.append(e[0])
                er.append(e[1])
    et, er = np.array(et), np.array(er)
    given = ~np.isnan(et)
    good = given & (np.nan_to_num(et, nan=9e9) <= OK_M) & (np.nan_to_num(er, nan=9e9) <= OK_DEG)
    return {"correct": float(good.mean()), "none": float((~given).mean()),
            "wrong_of_given": float((given & ~good).sum() / max(1, given.sum())),
            "trans": float(et[given].mean()) if given.any() else np.nan,
            "rot": float(er[given].mean()) if given.any() else np.nan,
            "trans_std": float(et[given].std()) if given.any() else np.nan,
            "rot_std": float(er[given].std()) if given.any() else np.nan}


def simulated_robots(times, raw, params, names=None):
    """Wrap simulated data in the authors' classes."""
    names = names or [f"R{i}" for i in range(len(raw))]
    robots, gt = [], {}
    with tempfile.TemporaryDirectory() as tmp:
        for name, rob in zip(names, raw):
            path = os.path.join(tmp, f"{name}.json")
            sim.write_detections(path, times, rob["det"], T_FLURDF)
            est = PoseData.from_times_and_poses(times, rob["est"], time_tol=10.0)
            gt[name] = PoseData.from_times_and_poses(times, rob["gt"], time_tol=10.0)
            robots.append(make_robot(name, [o for o in names if o != name], est, path, params))
    return robots, gt


__all__ = ["AlignmentResults", "PoseData", "xypsi_2_transform", "transform_2_xypsi", "sim"]
