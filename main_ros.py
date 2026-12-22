#!/usr/bin/env python3

import argparse
import array
import collections
import os
import pathlib
import signal
import sys
import threading
import time
import traceback
from multiprocessing import parent_process
from multiprocessing.managers import SyncManager
from typing import Dict, Tuple

import cv2
import lietorch
import numpy as np
import torch
import torch.multiprocessing as mp

import rclpy
from rclpy.node import Node
from rclpy.qos import (QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy,
                       qos_policy_name_from_kind, qos_profile_sensor_data)
from rclpy.qos_event import SubscriptionEventCallbacks
from rclpy.signals import SignalHandlerOptions
from rclpy.task import Future
from rclpy.utilities import remove_ros_args
from geometry_msgs.msg import Point
from sensor_msgs.msg import Image, PointCloud2, PointField
from std_msgs.msg import Header, ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray

import mast3r_slam.evaluate as eval
from mast3r_slam.config import load_config, config, set_global_config
from mast3r_slam.dataloader import load_rosdataset
from mast3r_slam.frame import Mode, SharedKeyframes, SharedStates, create_frame
from mast3r_slam.global_opt import FactorGraph
from mast3r_slam.lietorch_utils import as_SE3, as_SE3_matrix, as_Sim3
from mast3r_slam.multiprocess_utils import new_queue, try_get_msg
from mast3r_slam.tracker import FrameTracker
from mast3r_slam.utils import TicToc, printc, get_gpu_usage
from mast3r_slam.visualization import WindowMsg, run_visualization
from mast3r_slam.visualization_utils import depth2rgb

from vggt_model.model import VGGTInference
from vggt_model.preprocess import preprocess_single_image


# visualization topics
VIZ_QOS = QoSProfile(
    depth=5,
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.VOLATILE,
    history=HistoryPolicy.KEEP_LAST,
)
# image subscription with --no-drop
LOSSLESS_QOS = QoSProfile(
    depth=1,
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.VOLATILE,
    history=HistoryPolicy.KEEP_ALL,
)


def apply_runtime_optimizations(model):

    channels_last = True
    torch_compile = True


    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False

    if torch.cuda.is_available():
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass

        try:
            from torch.backends.cuda import sdp_kernel
            sdp_kernel.enable_flash(True)
            sdp_kernel.enable_mem_efficient(True)
            sdp_kernel.enable_math(False)
        except Exception:
            pass

    if channels_last:
        try:
            model.to(memory_format=torch.channels_last)
        except Exception:
            pass

    if torch_compile:
        try:
            if hasattr(model, "model") and isinstance(model.model, torch.nn.Module):
                model.model = torch.compile(model.model, mode="max-autotune", fullgraph=False)
        except Exception:
            pass
    return model


def _child_init():
    """Child processes: ignore Ctrl-C and exit when the node dies."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    parent = parent_process()
    if parent is None:
        return

    def watch():
        while parent.is_alive():
            time.sleep(1.0)
        os._exit(1)

    threading.Thread(target=watch, daemon=True).start()


def run_backend(cfg, factor_graph, states):
    _child_init()
    set_global_config(cfg)
    torch.backends.cuda.matmul.allow_tf32 = True


    mode = states.get_mode()
    while mode is not Mode.TERMINATED:

        mode = states.get_mode()

        if mode == Mode.INIT or states.is_paused():
            time.sleep(0.01)
            continue


        ## 0) get the index of the keyframe for loop closure
        idx = -1
        feat_cand = []
        with states.lock:
            if len(states.global_optimizer_tasks) > 0:
                idx  = states.global_optimizer_tasks[0]
                feat_cand  = states.global_optimizer_tasks_feat_cand[0]
        if idx == -1:
            time.sleep(0.01)
            continue


        ## 1) graph construction: smooth edge

        n = min(1, idx)
        kf_idx = [idx - 1 - j for j in range(n)]


        ## 2) graph construction: loop edge
        if len(feat_cand) > 0:
            k = 2
            retrieval_inds = [
                factor_graph.frames.get_storage_index_from_frame_id(fid)
                for fid in feat_cand[:k]
            ]

            kf_idx += retrieval_inds


        ## 3) add edges
        kf_idx = set(kf_idx)
        kf_idx.discard(idx)
        kf_idx = list(kf_idx)
        frame_idx = [idx] * len(kf_idx)
        if kf_idx:
            factor_graph.add_factors(
                frame_idx, kf_idx, config["local_opt"]["min_match_frac"]
            )

        with states.lock:
            states.edges_ii[:] = factor_graph.ii.cpu().tolist()
            states.edges_jj[:] = factor_graph.jj.cpu().tolist()

        ## 4) optimize
        factor_graph.solve_GN_calib()

        with states.lock:
            if len(states.global_optimizer_tasks) > 0:
                idx = states.global_optimizer_tasks.pop(0)
                _ = states.global_optimizer_tasks_feat_cand.pop(0)
                _ = states.global_optimizer_tasks_vox_cand.pop(0)

            if config['tracking']['use_mvs']:
                ## 0) update the existing voxel map
                #   - apply the optimized 3D points
                for idx in kf_idx:
                    factor_graph.voxel.change_voxel(factor_graph.frames[idx])
                factor_graph.refresh_Qreproj_full()


def _run_visualization(cfg, states, keyframes, main2viz, viz2main):
    _child_init()
    run_visualization(cfg, states, keyframes, main2viz, viz2main)


# sensor_msgs/Image encodings accepted as input: channels, conversion to BGR
_ENCODINGS = {
    "mono8": (1, cv2.COLOR_GRAY2BGR),
    "bgr8": (3, None),
    "rgb8": (3, cv2.COLOR_RGB2BGR),
    "bgra8": (4, cv2.COLOR_BGRA2BGR),
    "rgba8": (4, cv2.COLOR_RGBA2BGR),
}


def imgmsg_to_bgr(msg: Image) -> np.ndarray:
    """sensor_msgs/Image -> uint8 BGR image, as returned by the dataset loaders."""
    enc = msg.encoding.lower()
    if enc not in _ENCODINGS:
        raise ValueError(f"unsupported image encoding '{msg.encoding}' (supported: {', '.join(_ENCODINGS)})")
    ch, code = _ENCODINGS[enc]
    rows = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
    img = np.ascontiguousarray(rows[:, :msg.width * ch]).reshape(msg.height, msg.width, ch)
    if ch == 1:
        img = img[..., 0]
    return img if code is None else cv2.cvtColor(img, code)


class SLAMRunner:
    """The per-frame processing of main.py, fed one image at a time."""

    N_INIT = 3

    def __init__(self, model, manager, calib=None, use_viz=False, device="cuda:0"):
        self.model = model
        self.manager = manager
        self.calib = calib
        self.use_viz = use_viz
        self.device = device

        self.main2viz = new_queue(manager, not use_viz)
        self.viz2main = new_queue(manager, not use_viz)
        self.last_msg = WindowMsg()
        self.viewer_closed = False
        self._viz_lock = threading.Lock()

        self.keyframes = None
        self.states = None
        self.factor_graph = None
        self.tracker = None
        self.backend = None
        self.viz = None

        self.timestamps = []
        self.pending = []
        self.n_queued = 0
        self.backend_failed = False
        self.state_lost = False
        self._ready = False

        self.gpu_stats = []
        self.dyn_prev_fps = None
        self.frames_after_kf = 0

    @property
    def ready(self):
        return self._ready

    @property
    def tracking(self):
        return self._ready and self.states.get_mode() == Mode.TRACKING

    def full(self):
        need = 1 if self.tracking else self.N_INIT
        return self._ready and len(self.keyframes) + need > self.keyframes.dataset_idx.shape[0]

    def poll_viewer(self):
        """Handle viewer messages: returns 'terminate', 'pause' or 'run'."""
        self._read_viewer()
        if self.viewer_closed:
            return "terminate"
        if self.last_msg.is_paused and not self.last_msg.next:
            if self._ready:
                self.states.pause()
            return "pause"
        if not self.last_msg.is_paused and self._ready:
            self.states.unpause()
        return "run"

    def _setup(self, img):
        if self.calib is not None:
            h, w = self.calib.get_dummy_img_shape()[0]
        else:
            h, w = preprocess_single_image(img).shape[1:]
        feat_dim = 1024
        # patch tokens + camera token + 4 register tokens
        num_patches = (h // 14) * (w // 14) + 5
        printc(f"[ROS] model input size: {h}x{w}, tokens per image: {num_patches}")

        self.keyframes = SharedKeyframes(self.manager, h, w, feat_dim=feat_dim, num_patches=num_patches)
        self.states = SharedStates(self.manager, h, w, feat_dim=feat_dim, num_patches=num_patches)

        if self.use_viz:
            self.viz = mp.Process(
                target=_run_visualization,
                args=(config, self.states, self.keyframes, self.main2viz, self.viz2main),
            )
            self.viz.start()

        # create the factor graph
        #   - used for mvs and loop closure
        self.factor_graph = FactorGraph(self.model, self.keyframes, self.device)
        printc('backend) FactorGraph created!')

        self.tracker = FrameTracker(self.model, self.keyframes, self.device)

        if config['local_opt']['do_loop_closure']:
            printc("main) Loop closure enabled, initializing backend process...")
            self.backend = mp.Process(target=run_backend, args=(config, self.factor_graph, self.states))
            self.backend.start()
            printc("main) backend process launched!")
        self._ready = True

    def backend_completed(self):
        return self.n_queued - len(self.states.global_optimizer_tasks)

    def process(self, timestamp, img):
        """Process one BGR image; returns True when a keyframe was added."""
        if not self._ready:
            self._setup(img)

        frame_id = len(self.timestamps)
        self.timestamps.append(timestamp)

        if self.states.get_mode() == Mode.INIT:
            self.pending.append((frame_id, img))
            if len(self.pending) < self.N_INIT:
                return False
            self._initialize()
            later, self.pending = self.pending[1:], []
            new_kf = False
            for fid, im in later:
                new_kf |= bool(self._track(fid, im))
            return new_kf

        return bool(self._track(frame_id, img))

    def _initialize(self):
        (i, img), *look_ahead = self.pending[:self.N_INIT]

        T_WC = lietorch.Sim3.Identity(1, device=self.device)
        frame = create_frame(i, img, T_WC)

        # inference

        # look ahead N views for a stable start
        frame_tmp = [frame]
        for fid, im in look_ahead:
            frame_tmp.append(create_frame(fid, im, T_WC))

        out, feat = self.model(frame_tmp)
        out = out[0]

        frame.feat = feat

        # output parsing
        # depth confidence
        C_i = out.depth_conf
        C_i = C_i.reshape(-1, 1)

        # 3D point
        X_ii = torch.as_tensor(out.point_map_by_unprojection, device=self.device)
        X_ii = X_ii.reshape(-1, 3)

        # pose (extrinsic)
        T_WCi  = np.eye(4)
        if out.extrinsic is not None:
            T_WCi[:3, :4] = out.extrinsic.cpu().numpy()
        # get Sim(3) pose
        T_WCi = as_Sim3(T_WCi, device=self.device)

        # camera intrinsics (estimated by VGGT)
        frame.K = out.intrinsic.type(torch.float32)

        # assign
        frame.update_pointmap(X_ii, C_i)

        frame.T_WC = T_WCi

        self.keyframes.append(frame)


        if config['tracking']['use_mvs']:
            self.tracker.sliding_window.append(frame)
            self.factor_graph.update_Qreproj(frame)
        self.states.queue_global_optimization(len(self.keyframes) - 1, [], [])
        self.n_queued += 1
        self.states.set_mode(Mode.TRACKING)
        self.states.set_frame(frame)

    def _track(self, i, img):
        states, keyframes, tracker, factor_graph = self.states, self.keyframes, self.tracker, self.factor_graph

        # get frames last camera pose
        T_WC = states.get_frame().T_WC
        frame = create_frame(i, img, T_WC)

        # 2-ii) tracking
        #   - the common case
        add_new_kf = tracker.track(states, frame, factor_graph)

        # store the current state
        states.set_frame(frame)


        ## 3) whether to add the current frame as a keyframe
        #   - decided by tracking
        if add_new_kf:

            tracker.sub_window = []
            tracker.sub_window_cand = []

            with states.lock_mvs:
                states.mvs_cand_ids[:] = []
                states.mvs_cand_sim3[:] = []

            keyframes.append(frame)



            if config['tracking']['use_mvs']:

                tt_dynamic_view = TicToc()

                ## 0) update the existing voxel map
                #   - apply the optimized 3D points
                for keyframe in tracker.sliding_window:
                    factor_graph.voxel.change_voxel(keyframe)
                dirty_fids = {kf.frame_id for kf in tracker.sliding_window}
                factor_graph.refresh_Qreproj_rows(dirty_fids)

                tracker.sliding_window = []

                ## 1) update Qreproj & find the old keyframes with the most view overlap with the new keyframe, assign them to the sub window
                mvs_kf_cand_all, AND_cand, \
                    feat_kf_cand, feat_kf_score, \
                    vox_kf_cand, vox_kf_score = factor_graph.update_Qreproj(frame)

                if len(mvs_kf_cand_all) > 0:

                    opp_thr = 100.0

                    cur_dir = as_SE3_matrix(frame.T_WC)[:3,:3]


                    def so3_min_angle_deg(Ra: torch.Tensor, Rb: torch.Tensor) -> torch.Tensor:
                        Rrel = Rb @ Ra.transpose(-1, -2)
                        tr = torch.diagonal(Rrel, dim1=-2, dim2=-1).sum(-1)
                        cos_theta = (tr - 1.0) * 0.5
                        cos_theta = torch.clamp(cos_theta, -1.0, 1.0)
                        theta = torch.acos(cos_theta)
                        return torch.rad2deg(theta)

                    def _keep_by_dir(fid: int) -> float:
                        kidx = keyframes.get_storage_index_from_frame_id(fid)
                        kf   = keyframes[kidx]
                        dirK = as_SE3_matrix(kf.T_WC)[:3,:3]
                        ang = so3_min_angle_deg(cur_dir, dirK).item()
                        return ang


                    mvs_kf_cand_all = [fid for fid in mvs_kf_cand_all if _keep_by_dir(fid) < opp_thr]

                    for j,mvs_kf_cand in enumerate(mvs_kf_cand_all):
                        mvs_kf_idx = keyframes.get_storage_index_from_frame_id(mvs_kf_cand)
                        mvs_kf = keyframes[mvs_kf_idx]
                        if j == 0:
                            tracker.sliding_window.append(mvs_kf)
                        else:
                            tracker.sub_window_cand.append(mvs_kf)

                    # [VIZ] publish current candidates to states (yellow frustums)
                    if len(tracker.sub_window_cand) > 0:
                        with states.lock_mvs:
                            # ids
                            states.mvs_cand_ids[:] = [kf.frame_id for kf in tracker.sub_window_cand]
                            # poses as Sim3 7D tensors (CPU)
                            cand_tensors = [
                                (kf.T_WC.data[0] if isinstance(kf.T_WC, lietorch.Sim3) else kf.T_WC.tensor[0]).cpu()
                                for kf in tracker.sub_window_cand
                            ]
                            states.mvs_cand_sim3[:] = [torch.stack(cand_tensors, dim=0)]

                # the new keyframe is always assigned to the sliding window
                tracker.sliding_window.append(frame)


                fps_kf = float(tt_dynamic_view.toc('dynamic view'))


                if tracker.save_stat:
                    tracker.time_fps.setdefault('dynamic_view', [])

                    if self.dyn_prev_fps is not None and self.frames_after_kf > 0:
                        fill_val = self.dyn_prev_fps * self.frames_after_kf
                        tracker.time_fps['dynamic_view'].extend([fill_val] * self.frames_after_kf)

                    self.dyn_prev_fps = fps_kf
                    self.frames_after_kf = 0





            # for non-mvs loop closure
            if not config['tracking']['use_mvs']:
                feat_kf_cand, feat_kf_score = factor_graph.update_feat_db_only(frame)
                vox_kf_cand = []

            states.queue_global_optimization(len(keyframes) - 1, feat_kf_cand, vox_kf_cand)
            self.n_queued += 1

            # in single threaded mode, wait for the backend to finish
            if config['local_opt']['do_loop_closure']:
                while config["single_thread"]:
                    with states.lock:
                        if len(states.global_optimizer_tasks) == 0:
                            break
                    if not self.backend.is_alive():
                        raise RuntimeError(f"the backend process exited (code {self.backend.exitcode})")
                    time.sleep(0.01)

        if tracker.save_stat:
            get_gpu_usage(self.gpu_stats)

        self.frames_after_kf += 1

        return add_new_kf

    def close(self):
        """Stop the remaining child processes."""
        for proc in (self.viz, self.backend):
            if proc is not None and proc.is_alive():
                proc.terminate()
                proc.join()

    def child_killed(self):
        """Whether a child process was killed by a signal."""
        backend_killed = self.backend is not None and self.backend.exitcode is not None and self.backend.exitcode < 0
        return backend_killed or self._viewer_killed()

    def child_failure(self):
        """None while processing can go on, otherwise the reason: the backend exited, or the viewer was killed."""
        if self.backend is not None and self.backend.exitcode is not None:
            return f"the backend process exited (code {self.backend.exitcode})"
        if self._viewer_killed():
            return f"the viewer process was killed (code {self.viz.exitcode})"
        return None

    def _viewer_killed(self):
        if self.viz is None or self.viz.exitcode is None or self.viz.exitcode >= 0:
            return False
        self._read_viewer(drain=True)
        return not self.viewer_closed

    def _read_viewer(self, drain=False):
        with self._viz_lock:
            while True:
                try:
                    msg = try_get_msg(self.viz2main)
                except Exception:
                    if not drain:
                        raise
                    return
                if msg is None:
                    return
                self.last_msg = msg
                if msg.is_terminated:
                    self.viewer_closed = True
                if not drain:
                    return

    def _state_lost(self):
        if not self.state_lost and self.child_killed():
            self.state_lost = True
            printc("[ROS] a child process was killed (it may have held a shared lock): the results are not saved",
                   color='red')
        return self.state_lost

    def finish(self, save_dir=None, seq_name="ros", save_ply=True, drain_timeout=300.0, join_timeout=60.0):
        """Wait for the queued backend tasks, stop the backend and save the results."""
        if self._state_lost() or not self._ready:
            return
        self.states.unpause()
        if self.backend is not None:
            t0 = time.time()
            while self.backend.is_alive() and len(self.states.global_optimizer_tasks) > 0 and not self.child_killed():
                if time.time() - t0 > drain_timeout:
                    printc(f"[ROS] backend still has {len(self.states.global_optimizer_tasks)} tasks after "
                           f"{drain_timeout:.0f} s; stopping it anyway", color='red')
                    self.backend_failed = True
                    break
                time.sleep(0.01)
            if self._state_lost():
                return
        self.states.set_mode(Mode.TERMINATED)
        if self.backend is not None:
            self.backend.join(join_timeout)
            if self.backend.is_alive():
                printc(f"[ROS] backend did not stop within {join_timeout:.0f} s; terminating it", color='red')
                self.backend.terminate()
                self.backend.join()
                self.backend_failed = True
            elif self.backend.exitcode != 0:
                printc(f"[ROS] backend process failed (exit code {self.backend.exitcode})", color='red')
                self.backend_failed = True
            if self._state_lost():
                return

        # after the loop, handle the remaining interval
        tracker = self.tracker
        if tracker.save_stat and self.dyn_prev_fps is not None and self.frames_after_kf > 0:
            tracker.time_fps.setdefault('dynamic_view', [])
            fill_val = self.dyn_prev_fps * self.frames_after_kf
            tracker.time_fps['dynamic_view'].extend([fill_val] * self.frames_after_kf)

        if save_dir is not None and len(self.keyframes) == 0:
            printc("[ROS] no keyframe yet (stopped before the initialisation): nothing to save", color='yellow')
        elif save_dir is not None:
            save_dir = pathlib.Path(save_dir)
            save_dir.mkdir(exist_ok=True, parents=True)
            printc(f"main) saving results to {save_dir} ({seq_name})")
            eval.save_traj(save_dir, f"{seq_name}.txt", self.timestamps, self.keyframes)
            if save_ply:
                eval.save_reconstruction(
                    save_dir,
                    f"{seq_name}.ply",
                    self.keyframes,
                )
            eval.save_keyframes(
                save_dir / "keyframes" / seq_name, self.timestamps, self.keyframes
            )
            if tracker.save_stat:
                eval.save_stats(
                    tracker,
                    save_dir,
                    self.gpu_stats
                )
                printc("main) time & GPU statistics saved!")


KF_CLOUD_PERIOD = 1.0
RESAMPLE_PER_CLOUD = 4


def _voxel_first_indices(pts: np.ndarray, cell: float) -> np.ndarray:
    """Index of the first point in every occupied voxel of size cell (display downsampling)."""
    if pts.shape[0] == 0:
        return np.zeros(0, dtype=np.int64)
    with np.errstate(over="ignore"):
        q = np.floor(pts.astype(np.float64) / cell) + 0.0
    if not np.isfinite(q).all():
        return np.unique(pts.astype(np.float64) + 0.0, axis=0, return_index=True)[1]
    lo = q.min(axis=0)
    if (q.max(axis=0) - lo >= 2.0 ** 52).any():
        return np.unique(q, axis=0, return_index=True)[1]
    k = (q - lo).astype(np.int64)
    d0, d1, d2 = (int(d) + 1 for d in k.max(axis=0))
    if d0 * d1 * d2 >= 2 ** 63:
        return np.unique(k, axis=0, return_index=True)[1]
    lin = (k[:, 0] * d1 + k[:, 1]) * d2 + k[:, 2]
    return np.unique(lin, return_index=True)[1]


class ROSImageRunner(Node):
    """ROS 2 front end around a SLAMRunner: image subscription, frame queue and RViz publishing."""

    def __init__(self, runner: SLAMRunner, calib, args, subsample):
        super().__init__("aim_slam_ros_runner")
        self.runner = runner
        self.calib = calib
        self.subsample = subsample
        self.no_drop = args.no_drop
        self.c_conf_threshold = args.c_conf_threshold
        self.viz_upscale = args.viz_scale
        self.voxel_size = 0.1 / self.viz_upscale

        self.frame_id = "map"
        self.pub_markers = self.create_publisher(MarkerArray, "/viz/kf_markers", qos_profile=VIZ_QOS)
        self.pub_cloud_kf = self.create_publisher(PointCloud2, "/viz/kf_points", qos_profile=VIZ_QOS)
        self.pub_cloud_curr = self.create_publisher(PointCloud2, "/viz/curr_points", qos_profile=VIZ_QOS)

        self.kf_pose: Dict[int, np.ndarray] = {}
        self.kf_meta = {}
        self.kf_cache: Dict[int, Tuple[np.ndarray, np.ndarray, float]] = {}
        self.kf_dirty = set()
        self.kf_rescale_pending = False
        self.kf_active = set()
        self.n_kf_seen = 0
        self.n_backend_seen = 0
        self.kf_cloud_due = 0.0
        self.curr_marker = None

        # frames waiting for the worker
        self.frames = collections.deque()
        self.realtime = False
        self.cond = threading.Condition()
        self.stopping = False
        self.n_received = 0
        self.n_dropped = 0
        self.n_processed = 0
        self.done = Future()
        self.error = None

        self.sub_image = self.create_subscription(
            Image, args.image_topic, self.image_callback,
            LOSSLESS_QOS if self.no_drop else qos_profile_sensor_data,
            event_callbacks=SubscriptionEventCallbacks(incompatible_qos=self._incompatible_qos))

        self.worker = threading.Thread(target=self._worker_loop, daemon=True)
        self.worker.start()
        self.get_logger().info(
            f"subscribed to {args.image_topic} (every {subsample}-th image, "
            f"{'all images processed' if self.no_drop else 'newest pending image only'})")

    def _incompatible_qos(self, event):
        self.get_logger().error(
            f"the image publisher's QoS is incompatible with this subscription "
            f"({qos_policy_name_from_kind(event.last_policy_kind)})"
            + (" (--no-drop subscribes reliably; a best-effort publisher needs the default mode)" if self.no_drop
               else ""))

    def image_callback(self, msg: Image):
        k = self.n_received
        self.n_received += 1
        if k % self.subsample != 0:
            return
        timestamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        with self.cond:
            if self.stopping:
                return
            if self.realtime and self.frames:
                self.n_dropped += len(self.frames)
                self.frames.clear()
            self.frames.append((timestamp, msg))
            self.cond.notify()

    def _worker_loop(self):
        torch.set_grad_enabled(False)
        try:
            while True:
                failure = self.runner.child_failure()
                if failure is not None:
                    self.error = RuntimeError(failure)
                    self.get_logger().error(failure + "; stopping")
                    break
                if self.stopping:
                    status = "run"
                    if self.runner.ready:
                        self.runner.states.unpause()
                else:
                    status = self.runner.poll_viewer()
                if status == "terminate":
                    self.get_logger().info("viewer closed; stopping")
                    break
                item = None
                with self.cond:
                    if not self.frames:
                        if self.stopping:
                            break
                        self.cond.wait(timeout=0.1)
                    elif self.stopping and not self.no_drop:
                        break
                    elif status == "pause" and not self.stopping:
                        if self.realtime:
                            self.frames.popleft()
                            self.n_dropped += 1
                    else:
                        item = self.frames.popleft()
                        pending = len(self.frames)
                if item is None:
                    if status == "pause":
                        time.sleep(0.01)
                    if not self.stopping and self.runner.tracking:
                        self.publish_idle()
                    continue

                if self.runner.full():
                    self.error = RuntimeError("keyframe buffer is full")
                    self.get_logger().error("keyframe buffer is full; stopping (restart the node for a new map)")
                    break
                if self.stopping and self.runner.ready:
                    self.runner.states.unpause()
                timestamp, msg = item
                img = imgmsg_to_bgr(msg)
                if self.calib is not None:
                    if (img.shape[1], img.shape[0]) != (self.calib.W, self.calib.H):
                        raise ValueError(f"image size {img.shape[1]}x{img.shape[0]} differs from the calibration "
                                         f"resolution {self.calib.W}x{self.calib.H} (--yaml_path)")
                    img = self.calib.camera_intrinsics.remap(img)
                self.runner.process(timestamp, img)
                self.n_processed += 1
                if self.n_processed % 100 == 0:
                    self.get_logger().info(f"processed {self.n_processed} images, dropped {self.n_dropped}, "
                                           f"pending {pending}")
                if self.runner.tracking:
                    if not self.no_drop and not self.realtime:
                        with self.cond:
                            self.realtime = True
                            while len(self.frames) > 1:
                                self.frames.popleft()
                                self.n_dropped += 1
                    if not self.stopping:
                        self.publish_frame(msg.header.stamp)
        except Exception as e:
            self.error = e
            self.get_logger().error("processing failed:\n" + traceback.format_exc())
        finally:
            if not self.done.done():
                self.done.set_result(True)

    def stop(self):
        """Stop the worker: with --no-drop the queued images are processed first."""
        with self.cond:
            self.stopping = True
            if not self.no_drop:
                self.n_dropped += len(self.frames)
                self.frames.clear()
            self.cond.notify_all()
        deadline = None
        while self.worker.is_alive():
            self.worker.join(timeout=1.0)
            if deadline is None and self.runner.child_killed():
                deadline = time.monotonic() + 10.0
            if deadline is not None and self.worker.is_alive() and time.monotonic() > deadline:
                self.get_logger().error("the processing thread does not stop (blocked on a lock of a killed child "
                                        "process); leaving it")
                break
        with self.cond:
            self.n_dropped += len(self.frames)
            self.frames.clear()
        self.get_logger().info(f"processed {self.n_processed} images, dropped {self.n_dropped}")

    def publish_frame(self, stamp):
        """After each tracked image: current cloud and frustums; the keyframe cloud when due."""
        keyframes = self.runner.keyframes
        with self.runner.states.lock_mvs:
            active = {int(fid) for fid in self.runner.states.mvs_edges_jj}
        n = len(keyframes)
        for kidx in range(max(self.n_kf_seen - 1, 0), n):
            active.add(int(keyframes[kidx].frame_id))
        self.n_kf_seen = n
        self.kf_active = active
        self.kf_dirty |= active
        backend = self._backend_updated()
        self._refresh_poses(set(self.kf_meta) | active if backend else active)
        self._publish_current(stamp)
        self._publish_frustums()
        if backend or time.monotonic() >= self.kf_cloud_due:
            self._publish_kf_cloud()

    def publish_idle(self):
        if self._backend_updated():
            self._refresh_poses(set(self.kf_meta))
            self._publish_frustums()
            self._publish_kf_cloud()
        elif (self.kf_dirty or self.kf_rescale_pending) and time.monotonic() >= self.kf_cloud_due:
            self._publish_kf_cloud()

    def publish_final(self):
        """After the backend stopped: the final map (all keyframes re-read)."""
        if not self.runner.ready or self.runner.state_lost or len(self.runner.keyframes) == 0:
            return
        keyframes = self.runner.keyframes
        ids = {int(keyframes[i].frame_id) for i in range(len(keyframes))}
        self.kf_active = set()
        self.kf_dirty |= ids
        self._refresh_poses(ids)
        self._publish_frustums()
        self._publish_kf_cloud()
        time.sleep(1.0)

    def _backend_updated(self):
        # the backend finished new optimizations
        completed = self.runner.backend_completed()
        if completed <= self.n_backend_seen:
            return False
        self.n_backend_seen = completed
        return True

    def _refresh_poses(self, ids):
        keyframes = self.runner.keyframes
        for fid in ids:
            kidx = keyframes.get_storage_index_from_frame_id(int(fid))
            if kidx is None:
                continue
            kf = keyframes[kidx]
            self.kf_pose[fid] = kf.T_WC.matrix().cpu().numpy().reshape(4, 4)
            H, W = kf.img_shape.flatten()[:2]
            self.kf_meta[fid] = (self._scaled_pose(kf.T_WC), kf.K.cpu().numpy().astype(np.float32), (int(H), int(W)))

    def _publish_kf_cloud(self):
        keyframes = self.runner.keyframes
        change = {fid: abs(self._scale(fid) / s_cached - 1.0) for fid, (_, _, s_cached) in self.kf_cache.items()
                  if fid not in self.kf_dirty}
        rescaled = sorted((fid for fid, c in change.items() if c > 0.1), key=change.get, reverse=True)
        self.kf_dirty.update(rescaled[:RESAMPLE_PER_CLOUD])
        self.kf_rescale_pending = len(rescaled) > RESAMPLE_PER_CLOUD
        for fid in list(self.kf_dirty):
            kidx = keyframes.get_storage_index_from_frame_id(int(fid))
            if kidx is None or fid not in self.kf_pose:
                continue
            kf = keyframes[kidx]
            X = kf.X_canon.cpu().numpy().reshape(-1, 3)
            color = (kf.img.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8).reshape(-1, 3)
            conf = kf.get_average_conf().cpu().numpy().astype(np.float32).reshape(-1)
            valid = (conf > self.c_conf_threshold) & np.isfinite(X).all(axis=1)
            X, color = X[valid], color[valid]
            s = self._scale(fid)
            idx = _voxel_first_indices(X, self.voxel_size / s)
            self.kf_cache[fid] = (X[idx].astype(np.float32), color[idx], s)
        self.kf_dirty.clear()

        xyz, rgb = [], []
        for fid, (X, color, _) in self.kf_cache.items():
            T = self.kf_pose[fid]
            xyz.append((X @ T[:3, :3].T + T[:3, 3]) * self.viz_upscale)
            rgb.append(color)
        if xyz:
            xyz = np.concatenate(xyz, axis=0).astype(np.float32)
            rgb = np.concatenate(rgb, axis=0)
            ok = np.isfinite(xyz).all(axis=1)
            xyz, rgb = xyz[ok], rgb[ok]
        else:
            xyz, rgb = np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8)
        self.pub_cloud_kf.publish(self.make_pointcloud2(xyz, rgb))
        self.kf_cloud_due = time.monotonic() + KF_CLOUD_PERIOD

    def _scale(self, fid):
        # Sim(3) scale of a keyframe pose: det(sR) = s^3
        return max(float(np.cbrt(abs(np.linalg.det(self.kf_pose[fid][:3, :3])))), 1e-12)

    def _publish_frustums(self):
        # keyframes refined by the last image in cyan, the others in red, the current camera in green
        arr = MarkerArray()
        reset = Marker()
        reset.header.frame_id = self.frame_id
        reset.ns = "kf"
        reset.id = -2
        reset.action = Marker.DELETEALL
        arr.markers.append(reset)
        for fid, (T_wc, K, im_hw) in self.kf_meta.items():
            rgba = (0.1, 0.9, 1.0, 1.0) if fid in self.kf_active else (1.0, 0.0, 0.0, 0.8)
            arr.markers.append(self.make_frustum_marker(fid, T_wc, K, im_hw, depth=0.5, rgba=rgba))
        if self.curr_marker is not None:
            arr.markers.append(self.curr_marker)
        self.pub_markers.publish(arr)

    def _publish_current(self, stamp):
        curr_frame = self.runner.states.get_frame()

        H, W = curr_frame.img_shape.flatten()[:2]
        H, W = int(H), int(W)
        if H == 0 or W == 0:
            return

        pW = curr_frame.T_WC.act(curr_frame.X_canon).cpu().numpy().reshape(-1, 3)

        # depth (turbo colormap)
        X_canon_np = curr_frame.X_canon[..., 2].cpu().numpy().reshape(H, W)
        finite = np.isfinite(X_canon_np)
        if not finite.any():
            return
        X_canon_np = np.where(finite, X_canon_np, X_canon_np[finite].min())
        depth_rgb = depth2rgb(X_canon_np, colormap="turbo").reshape(-1, 3)
        depth_rgb = (np.clip(depth_rgb, 0.0, 1.0) * 255.0).astype(np.uint8)

        conf = curr_frame.C.cpu().numpy().astype(np.float32).reshape(-1)
        valid = (conf > self.c_conf_threshold) & np.isfinite(pW).all(axis=1)
        pW, depth_rgb = pW[valid], depth_rgb[valid]
        idx = _voxel_first_indices(pW, self.voxel_size)
        xyz = (pW[idx] * self.viz_upscale).astype(np.float32)
        ok = np.isfinite(xyz).all(axis=1)
        self.pub_cloud_curr.publish(self.make_pointcloud2(xyz[ok], depth_rgb[idx][ok], stamp=stamp))

        K_curr = self.runner.keyframes.last_keyframe().K.cpu().numpy().astype(np.float32)
        self.curr_marker = self.make_frustum_marker(-1, self._scaled_pose(curr_frame.T_WC), K_curr, (H, W),
                                                    depth=0.5, rgba=(0.0, 1.0, 0.0, 1.0), stamp=stamp)

    def _scaled_pose(self, T_WC):
        T = as_SE3(T_WC).cpu().matrix().numpy()
        if T.ndim == 3 and T.shape[0] == 1:
            T = T[0]
        T[:3, 3] *= float(self.viz_upscale)
        return T.astype(np.float32)

    def _pack_rgb_float(self, rgb_uint8: np.ndarray) -> np.ndarray:
        rgb_uint32 = (rgb_uint8[:, 0].astype(np.uint32) << 16) | \
                     (rgb_uint8[:, 1].astype(np.uint32) << 8)  | \
                     (rgb_uint8[:, 2].astype(np.uint32))
        return rgb_uint32.view(np.float32)

    def make_pointcloud2(self, xyz: np.ndarray, rgb_uint8: np.ndarray, stamp=None) -> PointCloud2:
        assert xyz.ndim == 2 and xyz.shape[1] == 3
        assert rgb_uint8.ndim == 2 and rgb_uint8.shape[1] == 3

        header = Header()
        header.stamp = stamp if stamp is not None else self.get_clock().now().to_msg()
        header.frame_id = self.frame_id

        fields = [
            PointField(name="x",   offset=0,  datatype=PointField.FLOAT32, count=1),
            PointField(name="y",   offset=4,  datatype=PointField.FLOAT32, count=1),
            PointField(name="z",   offset=8,  datatype=PointField.FLOAT32, count=1),
            PointField(name="rgb", offset=12, datatype=PointField.FLOAT32, count=1),
        ]

        data = np.empty(xyz.shape[0], dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<f4")])
        data["x"], data["y"], data["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        data["rgb"] = self._pack_rgb_float(rgb_uint8)

        msg = PointCloud2()
        msg.header = header
        msg.height = 1
        msg.width  = xyz.shape[0]
        msg.fields = fields
        msg.is_bigendian = False
        msg.point_step = 16
        msg.row_step   = msg.point_step * msg.width
        msg.is_dense   = True
        msg.data       = array.array("B", data.tobytes())
        return msg

    def _transform_points(self, T_wc: np.ndarray, pts: np.ndarray) -> np.ndarray:
        pts_h = np.concatenate([pts, np.ones((pts.shape[0], 1), dtype=np.float32)], axis=1)
        out = (T_wc @ pts_h.T).T
        return out[:, :3]

    def make_frustum_marker(
        self,
        kf_id: int,
        T_wc: np.ndarray,
        K: np.ndarray,
        im_hw: Tuple[int, int],
        depth: float = 0.5,
        rgba: Tuple[float, float, float, float] = (0.1, 0.9, 1.0, 1.0),
        thickness: float = 0.02,
        stamp=None,
    ) -> Marker:
        H, W = im_hw
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]

        # four image corners at z=depth in camera coordinates
        uv = np.array([[0, 0], [W, 0], [W, H], [0, H]], dtype=np.float32)
        z = depth
        corners_cam = np.stack([
            (uv[:, 0] - cx) / fx * z,
            (uv[:, 1] - cy) / fy * z,
            np.full(4, z, dtype=np.float32)
        ], axis=1)
        origin_cam = np.array([[0, 0, 0]], dtype=np.float32)

        origin_w  = self._transform_points(T_wc, origin_cam)
        corners_w = self._transform_points(T_wc, corners_cam)

        # LINE_LIST: origin -> each corner (4) + corner rectangle (4)
        pts = []
        for i in range(4):
            pts.append(origin_w[0]); pts.append(corners_w[i])
        for i in range(4):
            pts.append(corners_w[i]); pts.append(corners_w[(i + 1) % 4])

        m = Marker()
        m.header.frame_id = self.frame_id
        m.header.stamp = stamp if stamp is not None else self.get_clock().now().to_msg()
        m.ns = "kf"
        m.id = int(kf_id)
        m.type = Marker.LINE_LIST
        m.action = Marker.ADD
        m.scale.x = thickness
        col = ColorRGBA()
        col.r, col.g, col.b, col.a = map(float, rgba)
        m.color = col

        m.points = []
        for p in pts:
            gp = Point()
            gp.x, gp.y, gp.z = float(p[0]), float(p[1]), float(p[2])
            m.points.append(gp)
        return m


def _raise_keyboard_interrupt(signum, frame):
    raise KeyboardInterrupt


_shutdown_signals = 0


def _shutdown_notice(signum, frame):
    global _shutdown_signals
    _shutdown_signals += 1
    if _shutdown_signals >= 3:
        for child in mp.active_children():
            child.kill()
        os._exit(130)
    os.write(2, f"[ROS] shutting down, please wait ({3 - _shutdown_signals} more signal(s) force the exit and "
                f"discard the results)\n".encode())


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="config/ros.yaml")
    parser.add_argument('--noise_var_scale', default=None, type=float)
    parser.add_argument('--match_thresh', default=-1., type=float)
    parser.add_argument('--image_topic', default="/cam0/image_raw", type=str)
    parser.add_argument("--yaml_path", default=None)
    parser.add_argument('--subsample', default=None, type=int)
    parser.add_argument("--no-drop", action="store_true")
    parser.add_argument('--c_conf_threshold', default=1.0, type=float)
    parser.add_argument('--viz_scale', default=10.0, type=float)
    parser.add_argument("--no-viz", action="store_true")
    parser.add_argument("--save-as", default=None)
    parser.add_argument("--seq_name", default="ros")
    parser.add_argument("--no-ply", action="store_true")
    args = parser.parse_args(remove_ros_args(sys.argv)[1:])

    printc("-" * 30)
    printc("[ROS] Running AIM-SLAM ...")
    printc("-" * 30)

    mp.set_start_method("spawn")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_grad_enabled(False)
    device = "cuda:0"
    assert torch.cuda.is_available()

    load_config(args.config)
    printc("main) config loaded!")

    if args.noise_var_scale is not None:
        config['tracking']['noise_var_scale'] = args.noise_var_scale

    if args.match_thresh > 0:
        config['tracking']['match_frac_thresh'] = args.match_thresh

    subsample = args.subsample if args.subsample is not None else config["dataset"]["subsample"]
    if subsample < 1:
        parser.error("--subsample must be >= 1")
    if not (np.isfinite(args.viz_scale) and args.viz_scale > 0):
        parser.error("--viz_scale must be a positive number")

    calib = load_rosdataset(args.yaml_path) if args.yaml_path else None

    # shared-state server
    manager = SyncManager(ctx=mp.get_context())
    manager.start(_child_init)

    # prepare model
    model = VGGTInference()
    model.share_memory()
    printc("main) model loaded!")

    if config['fast_mode']['model_compile']:
        model = apply_runtime_optimizations(model)

    runner = SLAMRunner(model, manager, calib=calib, use_viz=not args.no_viz, device=device)

    # Ctrl-C / SIGTERM: stop processing, let the backend finish and save, then shut ROS down
    rclpy.init(args=sys.argv, signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, _raise_keyboard_interrupt)
    node = None
    try:
        node = ROSImageRunner(runner, calib, args, subsample)
        while rclpy.ok() and not node.done.done() and not runner.child_killed():
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGINT, _shutdown_notice)
        signal.signal(signal.SIGTERM, _shutdown_notice)
        printc(f"[ROS] stopping: finishing the queued work{', then saving' if args.save_as else ''} "
               "(repeat the signal 3 times to force the exit)", color='yellow')
        try:
            if node is not None:
                node.stop()
            runner.finish(
                save_dir=pathlib.Path("logs") / args.save_as if args.save_as else None,
                seq_name=args.seq_name,
                save_ply=not args.no_ply,
            )
            if node is not None:
                node.publish_final()
        finally:
            runner.close()
            manager.shutdown()
            if node is not None:
                node.worker.join(timeout=5.0)
                node.destroy_node()
            rclpy.try_shutdown()
            printc("main) done")
    if (node is not None and node.error is not None) or runner.backend_failed or runner.state_lost:
        sys.exit(1)


if __name__ == "__main__":
    main()
