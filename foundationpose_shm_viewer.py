#!/usr/bin/env python3
"""FoundationPose Python 3.11 环境下的共享内存 RGB-D 显示测试。"""

from __future__ import annotations

import argparse
import time

import cv2
import numpy as np

from shared_rgbd_reader import SharedRgbdReader


def colorize_depth(
    depth_m: np.ndarray,
    min_depth_m: float,
    max_depth_m: float,
) -> tuple[np.ndarray, float]:
    valid = (
        np.isfinite(depth_m)
        & (depth_m >= min_depth_m)
        & (depth_m <= max_depth_m)
    )

    normalized = np.zeros(depth_m.shape, dtype=np.uint8)
    if np.any(valid):
        clipped = np.clip(depth_m, min_depth_m, max_depth_m)
        scaled = (clipped - min_depth_m) / (max_depth_m - min_depth_m)
        normalized[valid] = np.rint((1.0 - scaled[valid]) * 255.0).astype(
            np.uint8
        )

    visualization = cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)
    visualization[~valid] = 0
    valid_ratio = float(np.count_nonzero(valid)) / float(valid.size)
    return visualization, valid_ratio


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shm-name", default="/foundationpose_rgbd")
    parser.add_argument("--min-depth-m", type=float, default=0.2)
    parser.add_argument("--max-depth-m", type=float, default=3.0)
    parser.add_argument(
        "--display-scale",
        type=float,
        default=0.5,
        help="Only affects imshow, not the arrays passed to FoundationPose.",
    )
    parser.add_argument(
        "--rgb-only",
        action="store_true",
        help="Skip depth colorization to measure pure shared-memory speed.",
    )
    parser.add_argument("--poll-sleep-ms", type=float, default=1.0)
    args = parser.parse_args()

    if args.max_depth_m <= args.min_depth_m:
        raise ValueError("max depth must be greater than min depth")
    if args.display_scale <= 0.0:
        raise ValueError("display scale must be positive")

    print(f"Waiting for POSIX shared memory: {args.shm_name}")

    with SharedRgbdReader(args.shm_name) as reader:
        print(
            f"Mapped {reader.width}x{reader.height} RGB-D, "
            f"{reader._mapped_size / 1024 / 1024:.2f} MiB"
        )
        print("Press Q or Esc to exit")

        last_sequence = 0
        last_frame_time = time.monotonic()
        smoothed_fps = 0.0
        printed_first_frame = False

        while True:
            frame = reader.read_latest(last_sequence=last_sequence)
            if frame is None:
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                time.sleep(max(args.poll_sleep_ms, 0.0) / 1000.0)
                continue

            last_sequence = frame.sequence

            now = time.monotonic()
            dt = now - last_frame_time
            last_frame_time = now
            if dt > 0.0:
                fps = 1.0 / dt
                smoothed_fps = fps if smoothed_fps == 0.0 else (
                    0.9 * smoothed_fps + 0.1 * fps
                )

            # 共享内存协议中 RGB 已经是 FoundationPose 需要的 RGB 顺序。
            # OpenCV imshow 需要 BGR，因此这里只为显示做一次转换。
            bgr = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)

            if args.display_scale != 1.0:
                bgr_display = cv2.resize(
                    bgr,
                    None,
                    fx=args.display_scale,
                    fy=args.display_scale,
                    interpolation=cv2.INTER_AREA,
                )
            else:
                bgr_display = bgr

            cv2.putText(
                bgr_display,
                f"frame {frame.frame_index} | {smoothed_fps:.1f} FPS",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            if args.rgb_only:
                display = bgr_display
            else:
                # 为了减少测试显示的计算量，先缩放深度，再做伪彩色。
                if args.display_scale != 1.0:
                    depth_display = cv2.resize(
                        frame.depth_m,
                        (bgr_display.shape[1], bgr_display.shape[0]),
                        interpolation=cv2.INTER_NEAREST,
                    )
                else:
                    depth_display = frame.depth_m

                depth_vis, valid_ratio = colorize_depth(
                    depth_display,
                    args.min_depth_m,
                    args.max_depth_m,
                )
                cv2.putText(
                    depth_vis,
                    f"valid depth {valid_ratio * 100.0:.1f}%",
                    (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                display = np.hstack((bgr_display, depth_vis))

            cv2.imshow("FoundationPose SHM: RGB | Registered Depth", display)

            if not printed_first_frame:
                printed_first_frame = True
                print("First complete frame received")
                print(f"  RGB:   {frame.rgb.shape}, {frame.rgb.dtype}, RGB order")
                print(
                    f"  Depth: {frame.depth_m.shape}, "
                    f"{frame.depth_m.dtype}, meters"
                )
                print("  K:")
                print(frame.K)
                print(
                    "  timestamp delta: "
                    f"{abs(frame.rgb_timestamp_ns - frame.depth_timestamp_ns) / 1e6:.3f} ms"
                )

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
