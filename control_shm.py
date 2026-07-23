#!/usr/bin/env python3
"""读取 ROS 2 C++ Bridge 写入的 FoundationPose 控制共享内存。"""

from __future__ import annotations

import mmap
import os
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

CONTROL_MAGIC = 0x46504354524C3031
CONTROL_VERSION = 1
CONTROL_SIZE = 256
CONTROL_STRUCT = struct.Struct("<QIIQQQQIIIIIIIIddddd136x")


@dataclass(frozen=True)
class ControlSnapshot:
    sequence: int
    command_counter: int
    reinitialize_counter: int
    shutdown_counter: int
    enabled: bool
    yolo_imgsz: int
    est_refine_iter: int
    track_refine_iter: int
    min_mask_pixels: int
    mask_close_kernel: int
    publish_debug_image: bool
    publish_mask: bool
    yolo_conf: float
    mask_threshold: float
    min_depth_m: float
    max_depth_m: float
    min_valid_depth_ratio: float


class ControlShmReader:
    """用 seqlock 快照方式读取 C++ 写入的控制块。"""

    def __init__(
        self,
        shm_name: str = "/foundationpose_control",
        wait_timeout_sec: Optional[float] = None,
    ) -> None:
        if not shm_name.startswith("/") or "/" in shm_name[1:]:
            raise ValueError("invalid POSIX shared-memory name")

        self.shm_name = shm_name
        self.path = Path("/dev/shm") / shm_name.lstrip("/")
        self.wait_timeout_sec = wait_timeout_sec
        self._mmap: Optional[mmap.mmap] = None
        self._inode: Optional[int] = None
        self._open_when_available()

    def _open_when_available(self) -> None:
        start = time.monotonic()
        while not self.path.exists():
            if (
                self.wait_timeout_sec is not None
                and time.monotonic() - start > self.wait_timeout_sec
            ):
                raise TimeoutError(f"Timed out waiting for {self.path}")
            time.sleep(0.05)
        self._open_current()

    def _open_current(self) -> None:
        self.close()
        fd = os.open(self.path, os.O_RDONLY)
        try:
            info = os.fstat(fd)
            if info.st_size != CONTROL_SIZE:
                raise RuntimeError(
                    f"Control SHM size mismatch: {info.st_size} != {CONTROL_SIZE}"
                )
            self._mmap = mmap.mmap(fd, CONTROL_SIZE, access=mmap.ACCESS_READ)
            self._inode = info.st_ino
        finally:
            os.close(fd)

        magic, version, block_size = struct.unpack_from("<QII", self._mmap, 0)
        if magic != CONTROL_MAGIC or version != CONTROL_VERSION or block_size != CONTROL_SIZE:
            self.close()
            raise RuntimeError("Control shared-memory protocol mismatch")

    def refresh_if_replaced(self) -> bool:
        """Bridge 重启会重建 SHM；inode 变化时自动重新映射。"""
        try:
            info = self.path.stat()
        except FileNotFoundError:
            return False

        if self._mmap is None or self._inode != info.st_ino:
            self._open_current()
            return True
        return False

    def read_latest(
        self,
        last_sequence: int = 0,
        max_retries: int = 5,
    ) -> Optional[ControlSnapshot]:
        if self._mmap is None:
            return None

        for _ in range(max_retries):
            sequence_before = struct.unpack_from("<Q", self._mmap, 16)[0]
            if sequence_before == 0 or sequence_before & 1:
                continue
            if sequence_before == last_sequence:
                return None

            values = CONTROL_STRUCT.unpack_from(self._mmap, 0)
            sequence_after = struct.unpack_from("<Q", self._mmap, 16)[0]
            if sequence_before != sequence_after or sequence_after & 1:
                continue

            (
                magic,
                version,
                block_size,
                sequence,
                command_counter,
                reinitialize_counter,
                shutdown_counter,
                enabled,
                yolo_imgsz,
                est_refine_iter,
                track_refine_iter,
                min_mask_pixels,
                mask_close_kernel,
                publish_debug_image,
                publish_mask,
                yolo_conf,
                mask_threshold,
                min_depth_m,
                max_depth_m,
                min_valid_depth_ratio,
            ) = values

            if (
                magic != CONTROL_MAGIC
                or version != CONTROL_VERSION
                or block_size != CONTROL_SIZE
            ):
                raise RuntimeError("Control protocol changed while reading")

            return ControlSnapshot(
                sequence=sequence,
                command_counter=command_counter,
                reinitialize_counter=reinitialize_counter,
                shutdown_counter=shutdown_counter,
                enabled=bool(enabled),
                yolo_imgsz=int(yolo_imgsz),
                est_refine_iter=int(est_refine_iter),
                track_refine_iter=int(track_refine_iter),
                min_mask_pixels=int(min_mask_pixels),
                mask_close_kernel=int(mask_close_kernel),
                publish_debug_image=bool(publish_debug_image),
                publish_mask=bool(publish_mask),
                yolo_conf=float(yolo_conf),
                mask_threshold=float(mask_threshold),
                min_depth_m=float(min_depth_m),
                max_depth_m=float(max_depth_m),
                min_valid_depth_ratio=float(min_valid_depth_ratio),
            )

        return None

    def close(self) -> None:
        if self._mmap is not None:
            self._mmap.close()
        self._mmap = None
        self._inode = None

    def __enter__(self) -> "ControlShmReader":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
