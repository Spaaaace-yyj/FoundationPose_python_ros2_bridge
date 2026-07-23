#!/usr/bin/env python3
"""受 ROS 2 C++ Bridge 控制的 FoundationPose + YOLO Python Worker。"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import trimesh
from ultralytics import YOLO

SCRIPT_DIR = Path(__file__).resolve().parent
FOUNDATIONPOSE_DIR = SCRIPT_DIR.parent
if str(FOUNDATIONPOSE_DIR) not in sys.path:
    sys.path.insert(0, str(FOUNDATIONPOSE_DIR))

from estimater import *  # noqa: F401,F403,E402
from datareader import *  # noqa: F401,F403,E402

from control_shm import ControlShmReader, ControlSnapshot
from result_shm_writer import (
    ResultShmWriter,
    STATE_DISABLED,
    STATE_ERROR,
    STATE_REGISTERING,
    STATE_SHUTDOWN,
    STATE_TRACKING,
    STATE_WAITING_FRAME,
    STATE_WAITING_MASK,
)
from shared_rgbd_reader import RgbdFrame, SharedRgbdReader


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--weights",
        default=str(SCRIPT_DIR / "weiget" / "best.pt"),
    )
    parser.add_argument(
        "--mesh-file",
        default=str(SCRIPT_DIR / "obj_model" / "real_color_obj.obj"),
    )
    parser.add_argument("--mesh-scale", type=float, default=0.001)
    parser.add_argument("--device", default="0")
    parser.add_argument("--half", type=int, choices=(0, 1), default=1)
    parser.add_argument("--debug", type=int, default=1)
    parser.add_argument(
        "--debug-dir",
        default=str(SCRIPT_DIR / "debug_ros_worker"),
    )
    parser.add_argument("--axis-scale", type=float, default=0.1)
    parser.add_argument("--show-window", type=int, choices=(0, 1), default=0)
    parser.add_argument("--poll-sleep-ms", type=float, default=1.0)
    parser.add_argument("--stream-timeout-sec", type=float, default=1.0)
    parser.add_argument("--rgbd-shm-name", default="/foundationpose_rgbd")
    parser.add_argument("--control-shm-name", default="/foundationpose_control")
    parser.add_argument("--result-shm-name", default="/foundationpose_result")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    args.weights = str(Path(args.weights).expanduser().resolve())
    args.mesh_file = str(Path(args.mesh_file).expanduser().resolve())
    args.debug_dir = str(Path(args.debug_dir).expanduser().resolve())
    if not Path(args.weights).is_file():
        raise FileNotFoundError(args.weights)
    if not Path(args.mesh_file).is_file():
        raise FileNotFoundError(args.mesh_file)
    if args.mesh_scale <= 0 or args.axis_scale <= 0:
        raise ValueError("mesh_scale and axis_scale must be positive")
    if args.half and str(args.device).lower() == "cpu":
        raise ValueError("FP16 cannot be used on CPU")


def load_mesh(mesh_file: str, mesh_scale: float) -> trimesh.Trimesh:
    mesh = trimesh.load(mesh_file, force="mesh")
    if not isinstance(mesh, trimesh.Trimesh):
        raise RuntimeError(f"Expected Trimesh, got {type(mesh).__name__}")
    if mesh_scale != 1.0:
        mesh.apply_scale(mesh_scale)
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise RuntimeError("Mesh is empty")
    logging.info("mesh vertices=%d faces=%d", len(mesh.vertices), len(mesh.faces))
    logging.info("mesh extents(m)=%s", mesh.extents)
    return mesh


def create_estimator(mesh: trimesh.Trimesh, debug: int, debug_dir: str) -> FoundationPose:
    scorer = ScorePredictor()
    refiner = PoseRefinePredictor()
    glctx = dr.RasterizeCudaContext()
    return FoundationPose(
        model_pts=mesh.vertices,
        model_normals=mesh.vertex_normals,
        mesh=mesh,
        scorer=scorer,
        refiner=refiner,
        debug_dir=debug_dir,
        debug=debug,
        glctx=glctx,
    )


def sanitize_depth(depth_m: np.ndarray, cfg: ControlSnapshot) -> np.ndarray:
    depth = np.asarray(depth_m, dtype=np.float32).copy(order="C")
    invalid = (
        ~np.isfinite(depth)
        | (depth < cfg.min_depth_m)
        | (depth > cfg.max_depth_m)
    )
    depth[invalid] = 0.0
    return depth


def run_yolo(
    model: YOLO,
    rgb: np.ndarray,
    cfg: ControlSnapshot,
    device: str,
    half: bool,
) -> tuple[np.ndarray, Optional[float], int]:
    height, width = rgb.shape[:2]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    result = model.predict(
        source=bgr,
        imgsz=cfg.yolo_imgsz,
        conf=cfg.yolo_conf,
        classes=[0],
        device=device,
        half=half,
        retina_masks=True,
        verbose=False,
    )[0]

    if result.masks is None or result.masks.data is None or len(result.masks.data) == 0:
        return np.zeros((height, width), dtype=bool), None, 0

    masks = result.masks.data
    instance_count = int(masks.shape[0])
    if result.boxes is not None and result.boxes.conf is not None:
        best_index = int(torch.argmax(result.boxes.conf).item())
        confidence = float(result.boxes.conf[best_index].item())
    else:
        best_index = int(torch.argmax(masks.flatten(1).sum(dim=1)).item())
        confidence = None

    mask_u8 = (
        (masks[best_index] > cfg.mask_threshold)
        .to(torch.uint8)
        .mul_(255)
        .cpu()
        .numpy()
    )
    if mask_u8.shape != (height, width):
        mask_u8 = cv2.resize(mask_u8, (width, height), interpolation=cv2.INTER_NEAREST)

    if cfg.mask_close_kernel > 0:
        kernel_size = cfg.mask_close_kernel
        if kernel_size % 2 == 0:
            kernel_size += 1
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (kernel_size, kernel_size),
        )
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel)

    return np.ascontiguousarray(mask_u8 > 0), confidence, instance_count


def draw_debug(
    rgb: np.ndarray,
    K: np.ndarray,
    pose: Optional[np.ndarray],
    to_origin: np.ndarray,
    bbox: np.ndarray,
    axis_scale: float,
    status: str,
    fps: float,
) -> np.ndarray:
    if pose is not None:
        center_pose = pose @ np.linalg.inv(to_origin)
        vis_rgb = draw_posed_3d_box(
            K,
            img=rgb.copy(),
            ob_in_cam=center_pose,
            bbox=bbox,
        )
        vis_rgb = draw_xyz_axis(
            vis_rgb,
            ob_in_cam=center_pose,
            scale=axis_scale,
            K=K,
            thickness=3,
            transparency=0,
            is_input_rgb=True,
        )
        vis_bgr = cv2.cvtColor(vis_rgb, cv2.COLOR_RGB2BGR)
        t = pose[:3, 3]
        cv2.putText(
            vis_bgr,
            f"t_cam=[{t[0]:+.3f},{t[1]:+.3f},{t[2]:+.3f}]m",
            (15, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
    else:
        vis_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    cv2.putText(
        vis_bgr,
        f"{status} FPS={fps:.1f}",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return vis_bgr


def state_result(
    writer: ResultShmWriter,
    frame: RgbdFrame,
    state: int,
    status: str,
    cfg: ControlSnapshot,
    pose: Optional[np.ndarray] = None,
    inference_ms: float = 0.0,
    fps: float = 0.0,
    confidence: Optional[float] = None,
    debug_bgr: Optional[np.ndarray] = None,
    mask: Optional[np.ndarray] = None,
) -> None:
    writer.write(
        frame_index=frame.frame_index,
        source_timestamp_ns=frame.rgb_timestamp_ns,
        state=state,
        pose=pose,
        status=status,
        inference_ms=inference_ms,
        fps=fps,
        yolo_confidence=confidence,
        debug_bgr=debug_bgr if cfg.publish_debug_image else None,
        mask_mono8=(mask.astype(np.uint8) * 255)
        if cfg.publish_mask and mask is not None
        else None,
    )


def main() -> None:
    args = parse_args()
    validate_args(args)
    set_logging_format()
    set_seed(0)
    os.makedirs(args.debug_dir, exist_ok=True)

    logging.info("Loading mesh: %s", args.mesh_file)
    mesh = load_mesh(args.mesh_file, args.mesh_scale)
    to_origin, extents = trimesh.bounds.oriented_bounds(mesh)
    bbox = np.stack([-extents / 2.0, extents / 2.0], axis=0).reshape(2, 3)

    logging.info("Loading YOLO: %s", args.weights)
    yolo_model = YOLO(args.weights)
    if getattr(yolo_model, "task", None) not in (None, "segment"):
        raise RuntimeError("The supplied YOLO model is not a segmentation model")

    logging.info("Loading FoundationPose models")
    estimator = create_estimator(mesh, args.debug, args.debug_dir)

    control_reader = ControlShmReader(args.control_shm_name)
    rgbd_reader = SharedRgbdReader(args.rgbd_shm_name)
    result_writer = ResultShmWriter(
        rgbd_reader.width,
        rgbd_reader.height,
        args.result_shm_name,
        unlink_on_exit=False,
    )

    last_control_sequence = 0
    last_reinitialize_counter = 0
    last_shutdown_counter = 0
    cfg = control_reader.read_latest(0)
    if cfg is None:
        raise RuntimeError("No initial control snapshot")
    last_control_sequence = cfg.sequence
    last_reinitialize_counter = cfg.reinitialize_counter
    last_shutdown_counter = cfg.shutdown_counter

    initialized = False
    pose: Optional[np.ndarray] = None
    last_mask: Optional[np.ndarray] = None
    last_confidence: Optional[float] = None
    last_rgbd_sequence = 0
    last_frame_time = time.monotonic()
    last_heartbeat_time = 0.0
    smoothed_fps = 0.0
    previous_loop_time = time.perf_counter()

    logging.info("Worker ready; controlled by ROS services and parameters")

    try:
        while True:
            control_replaced = control_reader.refresh_if_replaced()
            if control_replaced:
                # Bridge 重启后控制块 sequence 会从头开始，不能沿用旧 sequence/counter。
                remapped_cfg = control_reader.read_latest(0)
                if remapped_cfg is not None:
                    cfg = remapped_cfg
                    last_control_sequence = cfg.sequence
                    last_reinitialize_counter = cfg.reinitialize_counter
                    last_shutdown_counter = cfg.shutdown_counter
                    initialized = False
                    pose = None
                    logging.warning("Control shared memory was recreated; configuration reloaded")
                new_cfg = None
            else:
                new_cfg = control_reader.read_latest(last_control_sequence)

            if new_cfg is not None:
                if new_cfg.shutdown_counter != last_shutdown_counter:
                    cfg = new_cfg
                    logging.info("Shutdown command received")
                    break

                if new_cfg.reinitialize_counter != last_reinitialize_counter:
                    initialized = False
                    pose = None
                    logging.info("Reinitialize command received")

                if new_cfg.enabled != cfg.enabled:
                    initialized = False
                    pose = None
                    logging.info("enabled changed to %s", new_cfg.enabled)

                cfg = new_cfg
                last_control_sequence = cfg.sequence
                last_reinitialize_counter = cfg.reinitialize_counter
                last_shutdown_counter = cfg.shutdown_counter

            if rgbd_reader.refresh_if_replaced():
                logging.warning("RGB-D shared memory was recreated; remapping")
                last_rgbd_sequence = 0
                initialized = False
                pose = None
                if (
                    result_writer.width != rgbd_reader.width
                    or result_writer.height != rgbd_reader.height
                ):
                    result_writer.close()
                    result_writer = ResultShmWriter(
                        rgbd_reader.width,
                        rgbd_reader.height,
                        args.result_shm_name,
                    )

            frame = rgbd_reader.read_latest(last_sequence=last_rgbd_sequence)
            if frame is None:
                stalled = time.monotonic() - last_frame_time
                if stalled > args.stream_timeout_sec:
                    initialized = False
                    pose = None
                    if time.monotonic() - last_heartbeat_time > 0.5:
                        # 没有新帧时沿用空白帧只发布状态。
                        blank = np.zeros(
                            (rgbd_reader.height, rgbd_reader.width, 3),
                            dtype=np.uint8,
                        )
                        synthetic = RgbdFrame(
                            sequence=0,
                            frame_index=0,
                            rgb_timestamp_ns=0,
                            depth_timestamp_ns=0,
                            rgb=blank,
                            depth_m=np.zeros(blank.shape[:2], dtype=np.float32),
                            K=np.eye(3),
                        )
                        debug = draw_debug(
                            blank,
                            synthetic.K,
                            None,
                            to_origin,
                            bbox,
                            args.axis_scale,
                            "WAITING_FOR_FRAME",
                            0.0,
                        )
                        state_result(
                            result_writer,
                            synthetic,
                            STATE_WAITING_FRAME,
                            "WAITING_FOR_FRAME",
                            cfg,
                            debug_bgr=debug,
                        )
                        last_heartbeat_time = time.monotonic()

                time.sleep(max(args.poll_sleep_ms, 0.0) / 1000.0)
                continue

            last_rgbd_sequence = frame.sequence
            last_frame_time = time.monotonic()
            rgb = np.ascontiguousarray(frame.rgb, dtype=np.uint8)
            K = np.ascontiguousarray(frame.K, dtype=np.float64)
            depth = sanitize_depth(frame.depth_m, cfg)

            now = time.perf_counter()
            dt = now - previous_loop_time
            previous_loop_time = now
            if dt > 0:
                instant_fps = 1.0 / dt
                smoothed_fps = instant_fps if smoothed_fps == 0 else 0.9 * smoothed_fps + 0.1 * instant_fps

            if not cfg.enabled:
                debug = draw_debug(
                    rgb, K, None, to_origin, bbox, args.axis_scale, "DISABLED", smoothed_fps
                )
                state_result(
                    result_writer,
                    frame,
                    STATE_DISABLED,
                    "DISABLED",
                    cfg,
                    debug_bgr=debug,
                    mask=last_mask,
                )
                if args.show_window:
                    cv2.imshow("FoundationPose worker", debug)
                    cv2.waitKey(1)
                continue

            try:
                if not initialized:
                    yolo_start = time.perf_counter()
                    mask, confidence, instance_count = run_yolo(
                        yolo_model,
                        rgb,
                        cfg,
                        args.device,
                        bool(args.half),
                    )
                    yolo_ms = (time.perf_counter() - yolo_start) * 1000.0
                    last_mask = mask
                    last_confidence = confidence

                    mask_pixels = int(np.count_nonzero(mask))
                    valid_depth_ratio = (
                        float(np.count_nonzero((depth > 0) & mask)) / mask_pixels
                        if mask_pixels > 0
                        else 0.0
                    )

                    if instance_count == 0:
                        status = "NO_YOLO_TARGET"
                    elif mask_pixels < cfg.min_mask_pixels:
                        status = "MASK_TOO_SMALL"
                    elif valid_depth_ratio < cfg.min_valid_depth_ratio:
                        status = "INSUFFICIENT_DEPTH"
                    else:
                        status = "REGISTERING"
                        debug = draw_debug(
                            rgb, K, None, to_origin, bbox, args.axis_scale, status, smoothed_fps
                        )
                        state_result(
                            result_writer,
                            frame,
                            STATE_REGISTERING,
                            status,
                            cfg,
                            inference_ms=yolo_ms,
                            fps=smoothed_fps,
                            confidence=confidence,
                            debug_bgr=debug,
                            mask=mask,
                        )

                        register_start = time.perf_counter()
                        pose = estimator.register(
                            K=K,
                            rgb=rgb,
                            depth=depth,
                            ob_mask=mask,
                            iteration=cfg.est_refine_iter,
                        )
                        inference_ms = (time.perf_counter() - register_start) * 1000.0
                        pose = np.asarray(pose, dtype=np.float64).reshape(4, 4)
                        initialized = True
                        status = "TRACKING_REGISTERED"
                        logging.info("register succeeded in %.1f ms", inference_ms)

                    if not initialized:
                        debug = draw_debug(
                            rgb, K, None, to_origin, bbox, args.axis_scale, status, smoothed_fps
                        )
                        state_result(
                            result_writer,
                            frame,
                            STATE_WAITING_MASK,
                            status,
                            cfg,
                            inference_ms=yolo_ms,
                            fps=smoothed_fps,
                            confidence=confidence,
                            debug_bgr=debug,
                            mask=mask,
                        )
                        if args.show_window:
                            cv2.imshow("FoundationPose worker", debug)
                            cv2.waitKey(1)
                        continue
                else:
                    track_start = time.perf_counter()
                    pose = estimator.track_one(
                        rgb=rgb,
                        depth=depth,
                        K=K,
                        iteration=cfg.track_refine_iter,
                    )
                    inference_ms = (time.perf_counter() - track_start) * 1000.0
                    pose = np.asarray(pose, dtype=np.float64).reshape(4, 4)
                    status = "TRACKING"

                debug = (
                    draw_debug(
                        rgb,
                        K,
                        pose,
                        to_origin,
                        bbox,
                        args.axis_scale,
                        status,
                        smoothed_fps,
                    )
                    if cfg.publish_debug_image or args.show_window
                    else None
                )

                state_result(
                    result_writer,
                    frame,
                    STATE_TRACKING,
                    status,
                    cfg,
                    pose=pose,
                    inference_ms=inference_ms,
                    fps=smoothed_fps,
                    confidence=last_confidence,
                    debug_bgr=debug,
                    mask=last_mask,
                )

                if args.show_window and debug is not None:
                    cv2.imshow("FoundationPose worker", debug)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), ord("Q"), 27):
                        break
                    if key in (ord("r"), ord("R")):
                        initialized = False
                        pose = None

            except Exception as error:
                logging.exception("FoundationPose processing error")
                initialized = False
                pose = None
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                debug = draw_debug(
                    rgb,
                    K,
                    None,
                    to_origin,
                    bbox,
                    args.axis_scale,
                    "ERROR",
                    smoothed_fps,
                )
                state_result(
                    result_writer,
                    frame,
                    STATE_ERROR,
                    f"ERROR:{type(error).__name__}",
                    cfg,
                    fps=smoothed_fps,
                    debug_bgr=debug,
                    mask=last_mask,
                )

    finally:
        try:
            blank = np.zeros((result_writer.height, result_writer.width, 3), dtype=np.uint8)
            synthetic = RgbdFrame(
                sequence=0,
                frame_index=0,
                rgb_timestamp_ns=0,
                depth_timestamp_ns=0,
                rgb=blank,
                depth_m=np.zeros(blank.shape[:2], dtype=np.float32),
                K=np.eye(3),
            )
            state_result(
                result_writer,
                synthetic,
                STATE_SHUTDOWN,
                "SHUTDOWN",
                cfg,
                debug_bgr=blank,
            )
        except Exception:
            pass
        time.sleep(0.05)
        result_writer.close()
        rgbd_reader.close()
        control_reader.close()
        cv2.destroyAllWindows()
        logging.info("Worker stopped")


if __name__ == "__main__":
    main()
