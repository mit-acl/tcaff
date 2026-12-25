"""Simulated robots, sparse object maps and pedestrians: a stand-in for the TCAFF MOT data set.

Robots drive in a 10 x 10 m room with boxes and look forward with an RGB-D camera. Each robot has
odometry that starts at identity and drifts, sees objects with noise, misses some, measures a
view-dependent offset per object, and has false objects that no other robot sees.
All random numbers come from the given seed. SI units, angles in rad.
"""
import json
import os

import numpy as np
from scipy.spatial.transform import Rotation as Rot

DT = 0.1
ROOM = 10.0
HALF_FOV = np.deg2rad(35.0)      # RealSense L515 colour camera, 70 deg horizontal
RANGE = (0.5, 9.0)
BOX_SIZES = np.array([[0.40, 0.30], [0.60, 0.40], [0.30, 0.50], [0.50, 0.50]])


def se2(x, y, yaw, z=0.0):
    """4x4 transform of a planar pose."""
    T = np.eye(4)
    T[:3, :3] = Rot.from_euler("z", yaw).as_matrix()
    T[:3, 3] = [x, y, z]
    return T


def make_objects(rng, n_random=21, centre=(0.0, 0.0), block=True):
    """Boxes (x, y, z, width, height): a regular 3 x 3 block of equal boxes plus random ones.

    block=False puts the nine equal boxes at random places instead.
    """
    grid = np.array([[i * 1.5, j * 1.5] for i in range(3) for j in range(3)]) - [4.0, 4.0]
    pts = list(grid) if block else []
    while len(pts) < 9 + n_random:
        p = rng.uniform(-ROOM / 2, ROOM / 2, 2)
        if min((np.linalg.norm(p - q) for q in pts), default=9.0) > 0.7:
            pts.append(p)
    size = BOX_SIZES[np.r_[np.ones(9, int), rng.integers(0, 4, n_random)]]
    pts = np.array(pts) + np.asarray(centre)
    return np.column_stack([pts, size[:, 1] / 2, size])


def drive(rng, duration, areas, speed=0.6):
    """Unicycle through random waypoints. areas: list of (start time, centre) in time order."""
    n = int(round(duration / DT)) + 1
    c0 = np.asarray(areas[0][1])
    pose = np.array([*(c0 + rng.uniform(-3.5, 3.5, 2)), rng.uniform(-np.pi, np.pi)])
    poses = np.zeros((n, 3))
    goal, active = None, -1
    for k in range(n):
        now = max(i for i, a in enumerate(areas) if a[0] <= k * DT)
        centre = np.asarray(areas[now][1])
        if now != active or goal is None or np.linalg.norm(goal - pose[:2]) < 0.4:
            goal, active = centre + rng.uniform(-3.8, 3.8, 2), now
        poses[k] = pose
        far = np.linalg.norm(pose[:2] - centre) > 7.0
        err = np.arctan2(goal[1] - pose[1], goal[0] - pose[0]) - pose[2]
        err = (err + np.pi) % (2 * np.pi) - np.pi
        v = (2.5 if far else 1.0) * speed * max(0.0, np.cos(err)) ** 2
        w = np.clip(1.5 * err, -0.8, 0.8)
        pose = pose + DT * np.array([v * np.cos(pose[2]), v * np.sin(pose[2]), w])
    return poses


def odometry(rng, poses, yaw_bias_std=np.deg2rad(0.03), scale_std=0.01):
    """Drifting odometry of a true path; starts at identity (unknown initial frame)."""
    bias, scale = rng.normal(0, yaw_bias_std), 1 + rng.normal(0, scale_std)
    est = [np.eye(4)]
    for a, b in zip(poses[:-1], poses[1:]):
        step = np.linalg.inv(se2(*a)) @ se2(*b)
        moved = np.linalg.norm(step[:2, 3])
        noise = se2(*rng.normal(0, 0.02 * np.sqrt(moved * DT + 1e-9), 2),
                    bias * DT + rng.normal(0, np.deg2rad(0.02)))
        step[:2, 3] *= scale
        est.append(est[-1] @ step @ noise)
    return np.array(est)


def visible(points, pose, half_fov=HALF_FOV, rear=False):
    """Mask of points in the field of view, and the points in the robot frame."""
    T = np.linalg.inv(se2(*pose))
    body = points @ T[:3, :3].T + T[:3, 3]
    ahead = -body[:, :2] if rear else body[:, :2]
    dist = np.linalg.norm(ahead, axis=1)
    ang = np.abs(np.arctan2(ahead[:, 1], ahead[:, 0]))
    return (dist > RANGE[0]) & (dist < RANGE[1]) & (ang < half_fov), body


def object_detections(rng, poses, objects, false_centres, p_detect=0.8, n_false=10):
    """Per-frame lists of [x, y, z, w, h] in the robot frame (x forward, y left, z up)."""
    ghosts = []
    for c in false_centres:
        xy = np.asarray(c) + rng.uniform(-ROOM / 2, ROOM / 2, (n_false, 2))
        size = BOX_SIZES[rng.integers(0, 4, n_false)]
        ghosts.append(np.column_stack([xy, size[:, 1] / 2, size]))
    # view-dependent centre and size offsets, constant for this robot and object
    seen = objects.copy()
    seen[:, :2] += rng.normal(0, 0.08, (len(seen), 2))
    seen[:, 3:] += rng.normal(0, 0.03, (len(seen), 2))
    seen = np.vstack([seen] + ghosts)
    frames = []
    for pose in poses:
        mask, body = visible(seen[:, :3], pose)
        mask &= rng.random(len(seen)) < p_detect
        det = np.column_stack([body[mask], seen[mask, 3:]])
        det += rng.normal(0, 1, det.shape) * [0.08, 0.08, 0.04, 0.03, 0.03]
        # one-frame clutter
        k = rng.poisson(1.0)
        r, a = rng.uniform(1, 9, k), rng.uniform(-HALF_FOV, HALF_FOV, k)
        clutter = np.column_stack([r * np.cos(a), r * np.sin(a), rng.uniform(0, 0.5, k),
                                   rng.uniform(0.2, 0.8, k), rng.uniform(0.2, 0.8, k)])
        frames.append(np.vstack([det, clutter]))
    return frames


def write_detections(path, times, frames, T_BC):
    """Store detections as the released demo reads them (camera frame, JSON)."""
    T = np.linalg.inv(np.asarray(T_BC))
    items = []
    for t, f in zip(times, frames):
        cam = f[:, :3] @ T[:3, :3].T + T[:3, 3]
        items.append({"time": float(t), "detections": cam.tolist(),
                      "widths": np.clip(f[:, 3], 0.05, None).tolist(),
                      "heights": np.clip(f[:, 4], 0.05, None).tolist()})
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(items, fh)


def world_poses(poses):
    """(n, 4, 4) transforms of planar poses."""
    return np.array([se2(*p) for p in poses])


def scenario(seed, n_robots, duration, leave=None, twin_block=True):
    """Simulate n_robots; leave = (t0, t1) sends the last robot to a second room meanwhile.

    twin_block: the second room has the same regular block of boxes as the first one, a true
    ambiguity that no method can resolve from the maps alone.
    """
    rng = np.random.default_rng(seed)
    objects = make_objects(rng)
    centres = [(0.0, 0.0)]
    if leave is not None:
        centres.append((20.0, 0.0))
        objects = np.vstack([objects, make_objects(rng, centre=centres[1], block=twin_block)])
    robots = []
    for r in range(n_robots):
        areas = [(0.0, centres[0])]
        if leave is not None and r == n_robots - 1:
            areas += [(leave[0], centres[1]), (leave[1], centres[0])]
        poses = drive(rng, duration, areas)
        robots.append({"gt": world_poses(poses), "poses": poses, "est": odometry(rng, poses),
                       "det": object_detections(rng, poses, objects, centres)})
    times = np.arange(len(robots[0]["poses"])) * DT + 1000.0
    return times, robots


def pedestrians(rng, times, n=6):
    """Random walkers in the room at about 1 m/s: (n_times, n, 3)."""
    tracks = [drive(rng, times[-1] - times[0], [(0.0, (0.0, 0.0))], speed=1.0) for _ in range(n)]
    return np.stack([np.column_stack([t[:, :2], np.full(len(t), 0.9)]) for t in tracks], axis=1)


def person_detections(rng, poses, people, p_detect=0.9):
    """Pedestrians seen by the forward and the rear camera of a robot, robot frame."""
    out = []
    for pose, ppl in zip(poses, people):
        front, body = visible(ppl, pose)
        rear, _ = visible(ppl, pose, half_fov=np.deg2rad(43.0), rear=True)
        mask = (front | rear) & (rng.random(len(ppl)) < p_detect)
        out.append(body[mask] + rng.normal(0, 0.1, (int(mask.sum()), 3)) * [1, 1, 0])
    return out


def ensure_dir(path):
    """Create a folder and return its name."""
    os.makedirs(path, exist_ok=True)
    return path
