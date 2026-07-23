#!/usr/bin/env python3
"""从 FoundationPose RGB-D 共享内存读取 RGB，并运行 Ultralytics YOLO 分割模型。

输出：
1. 原始 RGB 可视化；
2. 黑白二值 Mask（目标=255，背景=0）；
3. 可选的 Mask 叠加图。

该脚本只使用 RGB 做 YOLO 分割。Depth 和 K 仍随帧读取，后续可直接传给 FoundationPose。
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Literal, Optional

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from shared_rgbd_reader import RgbdFrame, SharedRgbdReader


MaskMode = Literal["best", "union"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a YOLO segmentation model on RGB frames from shared memory."
    )
    parser.add_argument(
        "--weights",
        required=True,

        help="Path to the trained Ultralytics segmentation .pt model.",
    )
    parser.add_argument(
        "--shm-name",
        default="/foundationpose_rgbd",
        help="POSIX shared-memory name created by the C++ bridge.",
    )
    parser.add_argument(
        "--device",
        default="0",
        help="Ultralytics device, e.g. 0, 1 or cpu.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="YOLO inference image size.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.7,
        help="Detection confidence threshold.",
    )
    parser.add_argument(
        "--mask-threshold",
        type=float,
        default=0.5,
        help="Threshold applied to the predicted float mask.",
    )
    parser.add_argument(
        "--mask-mode",
        choices=("best", "union"),
        default="best",
        help=(
            "best: use the highest-confidence instance; "
            "union: merge all class-0 instances."
        ),
    )
    parser.add_argument(
        "--half",
        action="store_true",
        help="Use FP16 inference on CUDA.",
    )
    parser.add_argument(
        "--display-scale",
        type=float,
        default=0.5,
        help="Scale used only for imshow; inference uses the original frame.",
    )
    parser.add_argument(
        "--poll-sleep-ms",
        type=float,
        default=1.0,
        help="Sleep while waiting for a new shared-memory frame.",
    )
    parser.add_argument(
        "--show-overlay",
        action="store_true",
        help="Also display an RGB image with the selected mask overlaid.",
    )
    parser.add_argument(
        "--save-last-mask",
        default="",
        help="When exiting, save the last binary mask to this PNG path.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    weights = Path(args.weights).expanduser()
    if not weights.is_file():
        raise FileNotFoundError(f"Weights file not found: {weights}")

    if not 0.0 <= args.conf <= 1.0:
        raise ValueError("--conf must be in [0, 1]")
    if not 0.0 <= args.mask_threshold <= 1.0:
        raise ValueError("--mask-threshold must be in [0, 1]")
    if args.imgsz <= 0:
        raise ValueError("--imgsz must be positive")
    if args.display_scale <= 0.0:
        raise ValueError("--display-scale must be positive")
    if args.half and str(args.device).lower() == "cpu":
        raise ValueError("--half requires a CUDA device")

    args.weights = str(weights.resolve())


def resize_for_display(image: np.ndarray, scale: float, interpolation: int) -> np.ndarray:
    if scale == 1.0:
        return image
    return cv2.resize(
        image,
        None,
        fx=scale,
        fy=scale,
        interpolation=interpolation,
    )


def extract_binary_mask(
    result,
    output_shape: tuple[int, int],
    mask_threshold: float,
    mask_mode: MaskMode,
) -> tuple[np.ndarray, int, Optional[float]]:
    """从一个 Ultralytics Results 对象生成 HxW uint8 黑白 Mask。"""
    height, width = output_shape
    empty_mask = np.zeros((height, width), dtype=np.uint8)

    if result.masks is None or result.masks.data is None:
        return empty_mask, 0, None

    masks = result.masks.data
    if len(masks) == 0:
        return empty_mask, 0, None

    instance_count = int(masks.shape[0])
    best_confidence: Optional[float] = None

    if mask_mode == "union":
        selected = torch.amax(masks, dim=0)
        if result.boxes is not None and result.boxes.conf is not None:
            confidences = result.boxes.conf
            if len(confidences) > 0:
                best_confidence = float(torch.amax(confidences).item())
    else:
        # FoundationPose 通常需要“一个目标实例”的 Mask。
        # 因此默认选择置信度最高的检测，而不是把多个同类别目标合并。
        if (
            result.boxes is not None
            and result.boxes.conf is not None
            and len(result.boxes.conf) == instance_count
        ):
            best_index = int(torch.argmax(result.boxes.conf).item())
            best_confidence = float(result.boxes.conf[best_index].item())
        else:
            # 极少数后端可能没有 boxes.conf，此时使用面积最大的实例。
            areas = masks.flatten(1).sum(dim=1)
            best_index = int(torch.argmax(areas).item())

        selected = masks[best_index]

    binary = (selected > mask_threshold).to(torch.uint8).mul_(255)
    mask = binary.cpu().numpy()

    # retina_masks=True 时通常已经是原图尺寸；这里保留尺寸兜底。
    if mask.shape != (height, width):
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
        mask = np.where(mask > 127, 255, 0).astype(np.uint8)

    return mask, instance_count, best_confidence


def make_overlay(bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """仅用于显示：把目标区域以半透明方式覆盖到原图。"""
    overlay = bgr.copy()
    tint = np.zeros_like(bgr)
    tint[..., 1] = 255

    foreground = mask > 0
    overlay[foreground] = cv2.addWeighted(
        bgr[foreground],
        0.45,
        tint[foreground],
        0.55,
        0.0,
    )
    return overlay


def run_inference(
    model: YOLO,
    frame: RgbdFrame,
    args: argparse.Namespace,
):
    # C++共享内存保存的是 RGB；Ultralytics 对 np.ndarray 输入约定为 BGR。
    bgr = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)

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
    mask, instance_count, confidence = extract_binary_mask(
        result=result,
        output_shape=frame.rgb.shape[:2],
        mask_threshold=args.mask_threshold,
        mask_mode=args.mask_mode,
    )
    return bgr, mask, instance_count, confidence


def main() -> None:
    args = parse_args()
    validate_args(args)

    print(f"Loading YOLO segmentation weights: {args.weights}")
    model = YOLO(args.weights)

    model_task = getattr(model, "task", None)
    if model_task is not None and model_task != "segment":
        raise RuntimeError(
            f"The loaded model task is {model_task!r}, expected 'segment'. "
            "Please use the segmentation best.pt weight."
        )

    print(f"Waiting for shared memory: {args.shm_name}")
    print("Press Q or Esc to exit")

    last_mask: Optional[np.ndarray] = None

    with SharedRgbdReader(args.shm_name) as reader:
        print(
            f"Mapped RGB-D: {reader.width}x{reader.height}, "
            f"{reader._mapped_size / 1024.0 / 1024.0:.2f} MiB"
        )

        last_sequence = 0
        smoothed_fps = 0.0
        previous_time = time.perf_counter()

        while True:
            frame = reader.read_latest(last_sequence=last_sequence)
            if frame is None:
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                time.sleep(max(args.poll_sleep_ms, 0.0) / 1000.0)
                continue

            last_sequence = frame.sequence

            inference_start = time.perf_counter()
            bgr, mask, count, confidence = run_inference(model, frame, args)
            inference_ms = (time.perf_counter() - inference_start) * 1000.0
            last_mask = mask

            now = time.perf_counter()
            dt = now - previous_time
            previous_time = now
            if dt > 0.0:
                instant_fps = 1.0 / dt
                smoothed_fps = (
                    instant_fps
                    if smoothed_fps == 0.0
                    else 0.9 * smoothed_fps + 0.1 * instant_fps
                )

            foreground_ratio = float(np.count_nonzero(mask)) / float(mask.size)
            confidence_text = "none" if confidence is None else f"{confidence:.3f}"

            bgr_display = resize_for_display(
                bgr,
                args.display_scale,
                cv2.INTER_AREA,
            )
            mask_display = resize_for_display(
                mask,
                args.display_scale,
                cv2.INTER_NEAREST,
            )

            cv2.putText(
                bgr_display,
                f"instances={count} conf={confidence_text}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                bgr_display,
                f"infer={inference_ms:.1f} ms loop={smoothed_fps:.1f} FPS",
                (15, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                mask_display,
                f"foreground={foreground_ratio * 100.0:.2f}%",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                255,
                2,
                cv2.LINE_AA,
            )

            cv2.imshow("Shared-memory RGB", bgr_display)
            cv2.imshow("YOLO binary mask: white=target, black=background", mask_display)

            if args.show_overlay:
                overlay = make_overlay(bgr, mask)
                overlay_display = resize_for_display(
                    overlay,
                    args.display_scale,
                    cv2.INTER_AREA,
                )
                cv2.imshow("YOLO mask overlay", overlay_display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break

    if args.save_last_mask and last_mask is not None:
        output_path = Path(args.save_last_mask).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(output_path), last_mask):
            raise RuntimeError(f"Failed to save mask: {output_path}")
        print(f"Saved last binary mask to: {output_path}")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
