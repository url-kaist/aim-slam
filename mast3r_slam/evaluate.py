import pathlib
import cv2
import numpy as np
from mast3r_slam.frame import SharedKeyframes
from mast3r_slam.lietorch_utils import as_SE3
from plyfile import PlyData, PlyElement
import csv

def prepare_savedir(args, dataset):
    save_dir = pathlib.Path("logs")
    if args.save_as != "default":
        save_dir = save_dir / args.save_as
    save_dir.mkdir(exist_ok=True, parents=True)
    seq_name = dataset.dataset_path.stem
    return save_dir, seq_name


def save_traj(
    logdir,
    logfile,
    timestamps,
    frames: SharedKeyframes,
):
    # log
    logdir = pathlib.Path(logdir)
    logdir.mkdir(exist_ok=True, parents=True)
    logfile = logdir / logfile
    with open(logfile, "w") as f:
        # for keyframe_id in frames.keyframe_ids:
        for i in range(len(frames)):
            keyframe = frames[i]
            t = timestamps[keyframe.frame_id]
            T_WC = as_SE3(keyframe.T_WC)
            x, y, z, qx, qy, qz, qw = T_WC.data.numpy().reshape(-1)
            f.write(f"{t} {x} {y} {z} {qx} {qy} {qz} {qw}\n")


def save_reconstruction(savedir, filename, keyframes):
    """Save all keyframe points (no confidence filtering) as one PLY with (x,y,z, r,g,b, confidence)."""
    savedir = pathlib.Path(savedir)
    savedir.mkdir(exist_ok=True, parents=True)
    pointclouds = []
    confidences = []
    colors = []
    for i in range(len(keyframes)):
        keyframe = keyframes[i]
        pW = keyframe.T_WC.act(keyframe.X_canon).cpu().numpy().reshape(-1, 3)
        color = (keyframe.img.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8).reshape(-1, 3)
        conf = keyframe.get_average_conf().cpu().numpy().astype(np.float32).reshape(-1)
        pointclouds.append(pW)
        confidences.append(conf)
        colors.append(color)
    pointclouds = np.concatenate(pointclouds, axis=0)
    confidences = np.concatenate(confidences, axis=0)
    colors = np.concatenate(colors, axis=0)

    save_ply(savedir / filename, pointclouds, colors, confidences)



def save_keyframes(savedir, timestamps, keyframes: SharedKeyframes):
    savedir = pathlib.Path(savedir)
    savedir.mkdir(exist_ok=True, parents=True)
    for i in range(len(keyframes)):
        keyframe = keyframes[i]
        t = timestamps[keyframe.frame_id]
        filename = savedir / f"{t}.png"
        cv2.imwrite(
            str(filename),
            cv2.cvtColor(
                (keyframe.img.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR
            ),
        )





def save_stats(tracker, save_dir, gpu_stats):

    ## time
    savedir_time = save_dir / f"stat_time.csv"
    
    stats = tracker.get_time_stats()
    keys = list(stats.keys())
    max_len = max(len(v) for v in stats.values())
    with open(savedir_time, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(keys)
        for i in range(max_len):
            row = [stats[k][i] if i < len(stats[k]) else "" for k in keys]
            writer.writerow(row)

    ## gpu
    savedir_gpu = save_dir / f"stat_gpu.csv"
    headers = ["alloc_MB", "reserved_MB", "max_alloc_MB", "max_reserved_MB",
                "util_gpu(%)", "proc_mem_MB"]
    with open(savedir_gpu, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(gpu_stats)




def save_ply(filename, points, colors, confidences):
    colors = colors.astype(np.uint8)
    # combine XYZ and RGB into a structured array
    pcd = np.empty(
        len(points),
        dtype=[
            ("x", "f4"),
            ("y", "f4"),
            ("z", "f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
            ("confidence", "f4"),
        ],
    )
    pcd["x"], pcd["y"], pcd["z"] = points.T
    pcd["red"], pcd["green"], pcd["blue"] = colors.T
    pcd["confidence"] = confidences
    vertex_element = PlyElement.describe(pcd, "vertex")
    ply_data = PlyData([vertex_element], text=False)
    ply_data.write(filename)
