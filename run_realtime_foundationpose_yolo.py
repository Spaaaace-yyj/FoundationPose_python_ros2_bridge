#!/usr/bin/env python3
"""
实时 FoundationPose + YOLO 单类别实例分割。

数据流：
    C++ ROS 2 Bridge
        -> POSIX 共享内存
        -> SharedRgbdReader
        -> YOLO 生成目标 Mask（只在初始化/重新初始化时运行）
        -> FoundationPose.register()
        -> FoundationPose.track_one()
        -> OpenCV 可视化 3D 包围盒和坐标轴

按键：
    R：重新运行 YOLO，并在下一帧重新初始化 FoundationPose
    Q / Esc：退出

重要约定：
    1. 共享内存中的 RGB 是 HxWx3 uint8、RGB 顺序。
    2. 深度是 HxW float32，单位是米。
    3. K 是 3x3 相机内参。
    4. YOLO 模型只有一个类别，默认选择置信度最高的实例。
"""

from __future__ import annotations

import argparse
import logging
import os
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import trimesh
from ultralytics import YOLO

from pathlib import Path
import sys

# 当前脚本所在目录：
# ~/Code/FoundationPose/foundationpose_realtime_yolo
SCRIPT_DIR = Path(__file__).resolve().parent

# 当前脚本的上一级目录：
# ~/Code/FoundationPose
FOUNDATIONPOSE_DIR = SCRIPT_DIR.parent

# 将 FoundationPose 根目录加入 Python 模块搜索路径。
# insert(0, ...) 表示优先从该目录搜索模块。
if str(FOUNDATIONPOSE_DIR) not in sys.path:
    sys.path.insert(0, str(FOUNDATIONPOSE_DIR))

# FoundationPose 官方 demo 也从这两个模块导入估计器、绘图函数和 dr。
from estimater import *
from datareader import *

from shared_rgbd_reader import RgbdFrame, SharedRgbdReader


def parse_args() -> argparse.Namespace:
    code_dir = Path(__file__).resolve().parent

    parser = argparse.ArgumentParser(
        description="Realtime YOLO segmentation + FoundationPose tracking."
    )

    parser.add_argument(
        "--weights",
        required=True,
        help="Ultralytics 分割模型 best.pt 路径。",
    )
    parser.add_argument(
        "--mesh-file",
        default=str(
            code_dir
            / "demo_data"
            / "my_object"
            / "mesh"
            / "energy_object.obj"
        ),
        help="FoundationPose 使用的 OBJ/PLY mesh。",
    )
    parser.add_argument(
        "--mesh-scale",
        type=float,
        default=0.001,
        help=(
            "加载 mesh 后乘的尺度。你的 OBJ 当前以毫米保存，默认 0.001 转为米；"
            "如果 mesh 本身已经是米，设置为 1.0。"
        ),
    )
    parser.add_argument(
        "--shm-name",
        default="/foundationpose_rgbd",
        help="C++ Bridge 创建的 POSIX 共享内存名称。",
    )

    # YOLO 参数
    parser.add_argument("--device", default="0", help="YOLO device，例如 0 或 cpu。")
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO 推理尺寸。")
    parser.add_argument("--conf", type=float, default=0.5, help="YOLO 目标置信度阈值。")
    parser.add_argument(
        "--mask-threshold",
        type=float,
        default=0.5,
        help="YOLO 浮点 Mask 二值化阈值。",
    )
    parser.add_argument(
        "--half",
        action="store_true",
        help="YOLO 使用 FP16；只适用于 CUDA。",
    )
    parser.add_argument(
        "--min-mask-pixels",
        type=int,
        default=500,
        help="Mask 前景像素少于此值时不执行 register。",
    )
    parser.add_argument(
        "--mask-close-kernel",
        type=int,
        default=0,
        help="可选闭运算核大小；0 表示关闭，建议测试 3 或 5。",
    )

    # FoundationPose 参数
    parser.add_argument(
        "--est-refine-iter",
        type=int,
        default=5,
        help="首次 register 的 refinement 迭代次数。",
    )
    parser.add_argument(
        "--track-refine-iter",
        type=int,
        default=2,
        help="后续 track_one 的 refinement 迭代次数。",
    )
    parser.add_argument(
        "--min-depth-m",
        type=float,
        default=0.05,
        help="小于该值的深度设为 0。",
    )
    parser.add_argument(
        "--max-depth-m",
        type=float,
        default=5.0,
        help="大于该值的深度设为 0。",
    )
    parser.add_argument(
        "--min-valid-depth-ratio",
        type=float,
        default=0.05,
        help="Mask 内有效深度比例低于该值时不执行 register。",
    )

    # 调试与显示
    parser.add_argument(
        "--debug",
        type=int,
        default=1,
        help="传给 FoundationPose 的 debug 等级。",
    )
    parser.add_argument(
        "--debug-dir",
        default=str(code_dir / "debug_realtime_yolo"),
        help="保存位姿文本的目录。",
    )
    parser.add_argument(
        "--display-scale",
        type=float,
        default=1.0,
        help="只影响 OpenCV 显示大小。",
    )
    parser.add_argument(
        "--axis-scale",
        type=float,
        default=0.1,
        help="显示坐标轴长度，单位米。",
    )
    parser.add_argument(
        "--save-pose",
        action="store_true",
        help="将每帧 4x4 ob_in_cam 保存到 debug_dir/ob_in_cam。",
    )
    parser.add_argument(
        "--poll-sleep-ms",
        type=float,
        default=1.0,
        help="共享内存没有新帧时的短暂睡眠时间。",
    )

    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    args.weights = str(Path(args.weights).expanduser().resolve())
    args.mesh_file = str(Path(args.mesh_file).expanduser().resolve())
    args.debug_dir = str(Path(args.debug_dir).expanduser().resolve())

    if not Path(args.weights).is_file():
        raise FileNotFoundError(f"YOLO weights not found: {args.weights}")
    if not Path(args.mesh_file).is_file():
        raise FileNotFoundError(f"Mesh not found: {args.mesh_file}")

    if args.mesh_scale <= 0:
        raise ValueError("--mesh-scale must be positive")
    if args.imgsz <= 0:
        raise ValueError("--imgsz must be positive")
    if not 0.0 <= args.conf <= 1.0:
        raise ValueError("--conf must be in [0, 1]")
    if not 0.0 <= args.mask_threshold <= 1.0:
        raise ValueError("--mask-threshold must be in [0, 1]")
    if args.min_mask_pixels <= 0:
        raise ValueError("--min-mask-pixels must be positive")
    if args.min_depth_m < 0 or args.max_depth_m <= args.min_depth_m:
        raise ValueError("Invalid depth range")
    if not 0.0 <= args.min_valid_depth_ratio <= 1.0:
        raise ValueError("--min-valid-depth-ratio must be in [0, 1]")
    if args.display_scale <= 0:
        raise ValueError("--display-scale must be positive")
    if args.axis_scale <= 0:
        raise ValueError("--axis-scale must be positive")
    if args.half and str(args.device).lower() == "cpu":
        raise ValueError("--half cannot be used with CPU")


def load_mesh(mesh_file: str, mesh_scale: float) -> trimesh.Trimesh:
    """加载 mesh，并统一到 FoundationPose 使用的米单位。"""
    mesh = trimesh.load(mesh_file, force="mesh")

    if not isinstance(mesh, trimesh.Trimesh):
        raise RuntimeError(
            f"Expected Trimesh, got {type(mesh).__name__}: {mesh_file}"
        )

    if mesh_scale != 1.0:
        mesh.apply_scale(mesh_scale)

    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise RuntimeError("Mesh is empty")

    logging.info("mesh vertices: %d", len(mesh.vertices))
    logging.info("mesh faces: %d", len(mesh.faces))
    logging.info("mesh extents in meters: %s", mesh.extents)
    logging.info("mesh diameter in meters: %.6f", float(np.linalg.norm(mesh.extents)))

    return mesh


def create_foundationpose(
    mesh: trimesh.Trimesh,
    debug: int,
    debug_dir: str,
) -> FoundationPose:
    """按照官方 run_demo.py 的方式创建 FoundationPose。"""
    scorer = ScorePredictor()
    refiner = PoseRefinePredictor()
    glctx = dr.RasterizeCudaContext()

    estimator = FoundationPose(
        model_pts=mesh.vertices,
        model_normals=mesh.vertex_normals,
        mesh=mesh,
        scorer=scorer,
        refiner=refiner,
        debug_dir=debug_dir,
        debug=debug,
        glctx=glctx,
    )

    logging.info("FoundationPose estimator initialized")
    return estimator


def sanitize_depth(
    depth_m: np.ndarray,
    min_depth_m: float,
    max_depth_m: float,
) -> np.ndarray:
    """
    FoundationPose 使用米单位深度。

    ZED 深度中可能有 NaN、Inf 或越界数据，这里统一设置为 0。
    返回连续的 float32 数组，避免后续 CUDA/NumPy 接口遇到步长问题。
    """
    depth = np.asarray(depth_m, dtype=np.float32).copy()

    invalid = (
        ~np.isfinite(depth)
        | (depth < min_depth_m)
        | (depth > max_depth_m)
    )
    depth[invalid] = 0.0

    return np.ascontiguousarray(depth)


def run_yolo_segmentation(
    model: YOLO,
    rgb: np.ndarray,
    args: argparse.Namespace,
) -> tuple[np.ndarray, Optional[float], int]:
    """
    对 RGB 图像运行 YOLO 分割。

    返回：
        mask_bool: HxW bool，目标为 True
        confidence: 被选实例的置信度；无目标时为 None
        instance_count: 当前检测到的实例数量
    """
    height, width = rgb.shape[:2]

    # 共享内存是 RGB；Ultralytics 对 NumPy/OpenCV 输入使用 BGR。
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    results = model.predict(
        source=bgr,
        imgsz=args.imgsz,
        conf=args.conf,
        classes=[0],
        device=args.device,
        half=args.half,
        retina_masks=True,
        verbose=False,
    )

    result = results[0]

    if (
        result.masks is None
        or result.masks.data is None
        or len(result.masks.data) == 0
    ):
        return np.zeros((height, width), dtype=bool), None, 0

    masks = result.masks.data
    instance_count = int(masks.shape[0])

    # FoundationPose 一次只估计一个物体实例。
    # 模型只有一个类别，因此选择置信度最高的实例。
    if (
        result.boxes is not None
        and result.boxes.conf is not None
        and len(result.boxes.conf) == instance_count
    ):
        best_index = int(torch.argmax(result.boxes.conf).item())
        confidence = float(result.boxes.conf[best_index].item())
    else:
        # 后端没有返回置信度时，退化为选择面积最大的实例。
        areas = masks.flatten(1).sum(dim=1)
        best_index = int(torch.argmax(areas).item())
        confidence = None

    selected = masks[best_index]
    mask_u8 = (
        (selected > args.mask_threshold)
        .to(torch.uint8)
        .mul_(255)
        .cpu()
        .numpy()
    )

    # retina_masks=True 正常会返回原图尺寸；这里做兼容兜底。
    if mask_u8.shape != (height, width):
        mask_u8 = cv2.resize(
            mask_u8,
            (width, height),
            interpolation=cv2.INTER_NEAREST,
        )

    if args.mask_close_kernel > 0:
        kernel_size = args.mask_close_kernel
        if kernel_size % 2 == 0:
            kernel_size += 1

        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (kernel_size, kernel_size),
        )
        mask_u8 = cv2.morphologyEx(
            mask_u8,
            cv2.MORPH_CLOSE,
            kernel,
        )

    return np.ascontiguousarray(mask_u8 > 0), confidence, instance_count


def make_mask_display(
    mask_bool: np.ndarray,
    confidence: Optional[float],
    instance_count: int,
    status: str,
) -> np.ndarray:
    mask_display = mask_bool.astype(np.uint8) * 255

    confidence_text = "none" if confidence is None else f"{confidence:.3f}"
    cv2.putText(
        mask_display,
        f"{status} instances={instance_count} conf={confidence_text}",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        255,
        2,
        cv2.LINE_AA,
    )
    return mask_display


def resize_for_display(
    image: np.ndarray,
    scale: float,
    interpolation: int,
) -> np.ndarray:
    if scale == 1.0:
        return image

    return cv2.resize(
        image,
        None,
        fx=scale,
        fy=scale,
        interpolation=interpolation,
    )


def draw_pose_visualization(
    rgb: np.ndarray,
    K: np.ndarray,
    pose: np.ndarray,
    to_origin: np.ndarray,
    bbox: np.ndarray,
    axis_scale: float,
    state_text: str,
    loop_fps: float,
) -> np.ndarray:
    """
    FoundationPose 返回 ob_in_cam。

    官方 demo 使用：
        center_pose = pose @ inv(to_origin)

    这是为了让绘制的 oriented bounding box 以物体包围盒中心为原点。
    """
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

    # OpenCV imshow 使用 BGR。
    vis_bgr = cv2.cvtColor(vis_rgb, cv2.COLOR_RGB2BGR)

    translation = pose[:3, 3]
    cv2.putText(
        vis_bgr,
        f"{state_text} FPS={loop_fps:.1f}",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        vis_bgr,
        (
            f"t_cam=[{translation[0]:+.3f}, "
            f"{translation[1]:+.3f}, {translation[2]:+.3f}] m"
        ),
        (15, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        vis_bgr,
        "R: reinitialize   Q/Esc: quit",
        (15, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )

    return vis_bgr


def main() -> None:
    args = parse_args()
    validate_args(args)

    set_logging_format()
    set_seed(0)

    os.makedirs(args.debug_dir, exist_ok=True)
    pose_dir = Path(args.debug_dir) / "ob_in_cam"
    if args.save_pose:
        pose_dir.mkdir(parents=True, exist_ok=True)

    logging.info("Loading mesh: %s", args.mesh_file)
    mesh = load_mesh(args.mesh_file, args.mesh_scale)

    # 与官方 demo 一致：计算 oriented bounding box，用于可视化。
    to_origin, extents = trimesh.bounds.oriented_bounds(mesh)
    bbox = np.stack(
        [-extents / 2.0, extents / 2.0],
        axis=0,
    ).reshape(2, 3)

    logging.info("Loading YOLO segmentation model: %s", args.weights)
    yolo_model = YOLO(args.weights)

    model_task = getattr(yolo_model, "task", None)
    if model_task is not None and model_task != "segment":
        raise RuntimeError(
            f"YOLO model task is {model_task!r}; expected 'segment'"
        )

    # FoundationPose 模型初始化时间相对较长，只创建一次。
    estimator = create_foundationpose(
        mesh=mesh,
        debug=args.debug,
        debug_dir=args.debug_dir,
    )

    logging.info("Waiting for shared memory: %s", args.shm_name)
    logging.info("Press R to reinitialize; Q or Esc to quit")

    initialized = False
    pose: Optional[np.ndarray] = None
    last_mask = None
    last_mask_confidence: Optional[float] = None
    last_instance_count = 0
    last_sequence = 0
    frame_counter = 0

    smoothed_fps = 0.0
    previous_loop_time = time.perf_counter()

    with SharedRgbdReader(args.shm_name) as reader:
        logging.info(
            "Mapped RGB-D shared memory: %dx%d",
            reader.width,
            reader.height,
        )

        while True:
            frame: Optional[RgbdFrame] = reader.read_latest(
                last_sequence=last_sequence
            )

            if frame is None:
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                if key in (ord("r"), ord("R")):
                    initialized = False
                    pose = None
                    logging.info("Manual reinitialization requested")

                time.sleep(max(args.poll_sleep_ms, 0.0) / 1000.0)
                continue

            last_sequence = frame.sequence
            frame_counter += 1

            # 必须立即做深拷贝。
            # 不再让后续推理和可视化持有共享内存中的数组视图。
            rgb_snapshot = np.array(
                frame.rgb,
                dtype=np.uint8,
                copy=True,
                order="C",
            )

            depth_snapshot = np.array(
                frame.depth_m,
                dtype=np.float32,
                copy=True,
                order="C",
            )

            K = np.array(
                frame.K,
                dtype=np.float64,
                copy=True,
                order="C",
            )

            # FoundationPose输入和可视化再各自持有一份。
            # 即使FoundationPose内部修改了数组，也不会影响显示图像。
            rgb_for_pose = rgb_snapshot.copy(order="C")
            rgb_for_vis = rgb_snapshot.copy(order="C")

            depth = sanitize_depth(
                depth_snapshot,
                args.min_depth_m,
                args.max_depth_m,
            )

            raw_bgr = cv2.cvtColor(
                rgb_snapshot,
                cv2.COLOR_RGB2BGR,
            )
            
            raw_display = resize_for_display(
                raw_bgr,
                args.display_scale,
                cv2.INTER_AREA,
            )
            
            cv2.imshow(
                "Raw RGB snapshot",
                raw_display,
            )

            state_text = "WAITING_FOR_MASK"

            try:
                if not initialized:
                    yolo_start = time.perf_counter()
                    (
                        current_mask,
                        current_confidence,
                        current_instance_count,
                    ) = run_yolo_segmentation(
                        yolo_model,
                        rgb_snapshot,
                        args,
                    )
                    yolo_ms = (time.perf_counter() - yolo_start) * 1000.0

                    last_mask = current_mask
                    last_mask_confidence = current_confidence
                    last_instance_count = current_instance_count

                    mask_pixels = int(np.count_nonzero(current_mask))

                    valid_depth = depth > 0
                    valid_depth_in_mask = int(
                        np.count_nonzero(valid_depth & current_mask)
                    )
                    valid_depth_ratio = (
                        valid_depth_in_mask / mask_pixels
                        if mask_pixels > 0
                        else 0.0
                    )

                    logging.info(
                        (
                            "YOLO: %.1f ms, instances=%d, "
                            "mask_pixels=%d, valid_depth_ratio=%.3f"
                        ),
                        yolo_ms,
                        current_instance_count,
                        mask_pixels,
                        valid_depth_ratio,
                    )

                    if current_instance_count == 0:
                        state_text = "NO_YOLO_TARGET"
                    elif mask_pixels < args.min_mask_pixels:
                        state_text = "MASK_TOO_SMALL"
                    elif valid_depth_ratio < args.min_valid_depth_ratio:
                        state_text = "INSUFFICIENT_DEPTH"
                    else:
                        register_start = time.perf_counter()

                        # register() 需要 bool Mask。
                        pose = estimator.register(
                            K=K,
                            rgb=rgb_snapshot,
                            depth=depth,
                            ob_mask=current_mask,
                            iteration=args.est_refine_iter,
                        )

                        register_ms = (
                            time.perf_counter() - register_start
                        ) * 1000.0

                        pose = np.asarray(pose, dtype=np.float64).reshape(4, 4)
                        initialized = True
                        state_text = f"REGISTERED {register_ms:.1f}ms"

                        logging.info(
                            "FoundationPose register succeeded in %.1f ms",
                            register_ms,
                        )
                        logging.info(
                            "Initial ob_in_cam:\n%s",
                            np.array2string(
                                pose,
                                precision=5,
                                suppress_small=True,
                            ),
                        )
                else:
                    track_start = time.perf_counter()

                    pose = estimator.track_one(
                        rgb=rgb_snapshot,
                        depth=depth,
                        K=K,
                        iteration=args.track_refine_iter,
                    )

                    track_ms = (
                        time.perf_counter() - track_start
                    ) * 1000.0

                    pose = np.asarray(pose, dtype=np.float64).reshape(4, 4)
                    state_text = f"TRACKING {track_ms:.1f}ms"

            except Exception:
                # 跟踪或注册出错时不让整个程序退出，转回初始化状态。
                logging.exception(
                    "FoundationPose processing failed; returning to initialization"
                )
                initialized = False
                pose = None
                state_text = "POSE_ERROR_REINIT"

                # CUDA 异常后清理未引用缓存，避免重复初始化时占用继续增长。
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            now = time.perf_counter()
            dt = now - previous_loop_time
            previous_loop_time = now

            if dt > 0:
                instant_fps = 1.0 / dt
                smoothed_fps = (
                    instant_fps
                    if smoothed_fps == 0.0
                    else 0.9 * smoothed_fps + 0.1 * instant_fps
                )

            if pose is not None:
                vis_bgr = draw_pose_visualization(
                    rgb=rgb_snapshot,
                    K=K,
                    pose=pose,
                    to_origin=to_origin,
                    bbox=bbox,
                    axis_scale=args.axis_scale,
                    state_text=state_text,
                    loop_fps=smoothed_fps,
                )

                if args.save_pose:
                    np.savetxt(
                        pose_dir / f"{frame.frame_index:08d}.txt",
                        pose,
                        fmt="%.9f",
                    )
            else:
                vis_bgr = cv2.cvtColor(rgb_snapshot, cv2.COLOR_RGB2BGR)
                cv2.putText(
                    vis_bgr,
                    state_text,
                    (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    vis_bgr,
                    "R: retry initialization   Q/Esc: quit",
                    (15, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

            vis_display = resize_for_display(
                vis_bgr,
                args.display_scale,
                cv2.INTER_AREA,
            )
            cv2.imshow("FoundationPose realtime", vis_display)

            if last_mask is not None:
                mask_display = make_mask_display(
                    last_mask,
                    last_mask_confidence,
                    last_instance_count,
                    (
                        "INIT_MASK"
                        if initialized
                        else state_text
                    ),
                )
                mask_display = resize_for_display(
                    mask_display,
                    args.display_scale,
                    cv2.INTER_NEAREST,
                )
                cv2.imshow("YOLO initialization mask", mask_display)

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                break

            if key in (ord("r"), ord("R")):
                initialized = False
                pose = None
                logging.info(
                    "Manual reinitialization requested; "
                    "YOLO will run on the next frame"
                )

    cv2.destroyAllWindows()
    logging.info("Stopped")


if __name__ == "__main__":
    main()
