"""Write a simulated data set in the layout that demo/demo.py reads (ROS 1 bags and JSON files)."""
import argparse
import os

import numpy as np
import yaml
from rosbags.rosbag1 import Writer
from rosbags.typesys import Stores, get_typestore
from scipy.spatial.transform import Rotation as Rot

import simulate as sim


def main():
    """Create <out>/data/kimera_odom/<robot>.bag and <out>/fastsam_data/<robot>.json."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--duration", type=float, default=120.0)
    args = ap.parse_args()
    with open(args.params, encoding="utf-8") as fh:
        params = yaml.safe_load(fh)
    names = params["robots"]
    times, robots = sim.scenario(args.seed, len(names), args.duration)
    bags = sim.ensure_dir(os.path.join(args.out, "data", "kimera_odom"))
    dets = sim.ensure_dir(os.path.join(args.out, "fastsam_data"))

    store = get_typestore(Stores.ROS1_NOETIC)
    ty = store.types
    header, stamp = ty["std_msgs/msg/Header"], ty["builtin_interfaces/msg/Time"]
    pose_t, point = ty["geometry_msgs/msg/Pose"], ty["geometry_msgs/msg/Point"]
    quat = ty["geometry_msgs/msg/Quaternion"]
    vec = ty["geometry_msgs/msg/Vector3"]

    def pose_msg(T):
        return pose_t(point(*map(float, T[:3, 3])),
                      quat(*map(float, Rot.from_matrix(T[:3, :3]).as_quat())))

    for name, rob in zip(names, robots):
        # demo.py multiplies the recorded odometry by the inverse of this matrix
        T_post = np.array(params["pose_estimate"]["T_postmultiply"][name]).reshape(4, 4)
        path = os.path.join(bags, f"{name}.bag")
        if os.path.exists(path):
            os.remove(path)
        with Writer(path) as bag:
            odom_t, gt_t = "nav_msgs/msg/Odometry", "geometry_msgs/msg/PoseStamped"
            c_odo = bag.add_connection(f"/{name}/{params['pose_estimate']['topic']}", odom_t,
                                       typestore=store)
            c_gt = bag.add_connection(f"/{name}/{params['pose_gt']['topic']}", gt_t,
                                      typestore=store)
            zero = ty["geometry_msgs/msg/TwistWithCovariance"](
                ty["geometry_msgs/msg/Twist"](vec(0.0, 0.0, 0.0), vec(0.0, 0.0, 0.0)),
                np.zeros(36))
            for k, t in enumerate(times):
                ns = int(round(t * 1e9))
                hd = header(k, stamp(ns // 10**9, ns % 10**9), "world")
                odo = ty[odom_t](hd, "base", ty["geometry_msgs/msg/PoseWithCovariance"](
                    pose_msg(rob["est"][k] @ T_post), np.zeros(36)), zero)
                bag.write(c_odo, ns, store.serialize_ros1(odo, odom_t))
                gt = ty[gt_t](hd, pose_msg(rob["gt"][k]))
                bag.write(c_gt, ns, store.serialize_ros1(gt, gt_t))
        sim.write_detections(os.path.join(dets, f"{name}.json"), times, rob["det"],
                             np.array(params[name]["T_BC"]).reshape(4, 4))
    print(f"[data] simulated {len(names)} robots, {len(times)} frames, "
          f"{np.mean([len(f) for r in robots for f in r['det']]):.1f} detections per frame")


if __name__ == "__main__":
    main()
