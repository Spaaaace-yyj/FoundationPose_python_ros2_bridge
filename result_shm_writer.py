#!/usr/bin/env python3
"""将 FoundationPose 位姿、Debug 图和 Mask 写入结果共享内存。"""

from __future__ import annotations

import mmap
import os
import struct
import time
from pathlib import Path
from typing import Optional

import numpy as np

RESULT_MAGIC = 0x4650524553554C31
RESULT_VERSION = 1
GLOBAL_SIZE = 128
SLOT_HEADER_SIZE = 256
SLOT_COUNT = 2
ALIGNMENT = 64

GLOBAL_STRUCT = struct.Struct("<QIIIIIIQQQQQQ48x")
SLOT_STRUCT = struct.Struct("<QQQQIIII16dfffI64s")

STATE_DISABLED = 0
STATE_WAITING_FRAME = 1
STATE_WAITING_MASK = 2
STATE_REGISTERING = 3
STATE_TRACKING = 4
STATE_ERROR = 5
STATE_SHUTDOWN = 6


def align_up(value: int, alignment: int = ALIGNMENT) -> int:
    return (value + alignment - 1) // alignment * alignment


class ResultShmWriter:
    def __init__(
        self,
        width: int,
        height: int,
        shm_name: str = "/foundationpose_result",
        unlink_on_exit: bool = False,
    ) -> None:
        if width <= 0 or height <= 0:
            raise ValueError("width and height must be positive")
        if not shm_name.startswith("/") or "/" in shm_name[1:]:
            raise ValueError("invalid POSIX shared-memory name")

        self.width = int(width)
        self.height = int(height)
        self.shm_name = shm_name
        self.path = Path("/dev/shm") / shm_name.lstrip("/")
        self.unlink_on_exit = unlink_on_exit

        self.debug_bytes = self.width * self.height * 3
        self.mask_bytes = self.width * self.height
        self.debug_offset = align_up(SLOT_HEADER_SIZE)
        self.mask_offset = align_up(self.debug_offset + self.debug_bytes)
        self.slot_stride = align_up(self.mask_offset + self.mask_bytes)
        self.mapped_size = GLOBAL_SIZE + SLOT_COUNT * self.slot_stride

        try:
            os.unlink(self.path)
        except FileNotFoundError:
            pass

        fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o660)
        try:
            os.ftruncate(fd, self.mapped_size)
            self._mmap = mmap.mmap(fd, self.mapped_size, access=mmap.ACCESS_WRITE)
        finally:
            os.close(fd)

        self._mmap[:] = b"\0" * self.mapped_size
        GLOBAL_STRUCT.pack_into(
            self._mmap,
            0,
            RESULT_MAGIC,
            RESULT_VERSION,
            GLOBAL_SIZE,
            self.width,
            self.height,
            SLOT_COUNT,
            0,
            self.debug_bytes,
            self.mask_bytes,
            self.debug_offset,
            self.mask_offset,
            self.slot_stride,
            0,
        )
        self._frame_counter = 0

    def write(
        self,
        *,
        frame_index: int,
        source_timestamp_ns: int,
        state: int,
        pose: Optional[np.ndarray],
        status: str,
        inference_ms: float = 0.0,
        fps: float = 0.0,
        yolo_confidence: Optional[float] = None,
        debug_bgr: Optional[np.ndarray] = None,
        mask_mono8: Optional[np.ndarray] = None,
    ) -> int:
        active_slot = struct.unpack_from("<I", self._mmap, 28)[0]
        write_slot = (active_slot + 1) % SLOT_COUNT
        slot_base = GLOBAL_SIZE + write_slot * self.slot_stride

        self._frame_counter += 1
        writing_sequence = self._frame_counter * 2 - 1
        completed_sequence = self._frame_counter * 2
        struct.pack_into("<Q", self._mmap, slot_base, writing_sequence)

        pose_valid = pose is not None
        if pose_valid:
            pose_array = np.asarray(pose, dtype=np.float64).reshape(4, 4)
            pose_values = pose_array.reshape(-1).tolist()
        else:
            pose_values = np.eye(4, dtype=np.float64).reshape(-1).tolist()

        debug_valid = debug_bgr is not None
        if debug_valid:
            debug = np.asarray(debug_bgr, dtype=np.uint8)
            if debug.shape != (self.height, self.width, 3):
                raise ValueError(f"debug image shape mismatch: {debug.shape}")
            debug = np.ascontiguousarray(debug)
            self._mmap[
                slot_base + self.debug_offset :
                slot_base + self.debug_offset + self.debug_bytes
            ] = debug.tobytes(order="C")

        mask_valid = mask_mono8 is not None
        if mask_valid:
            mask = np.asarray(mask_mono8, dtype=np.uint8)
            if mask.shape != (self.height, self.width):
                raise ValueError(f"mask shape mismatch: {mask.shape}")
            mask = np.ascontiguousarray(mask)
            self._mmap[
                slot_base + self.mask_offset :
                slot_base + self.mask_offset + self.mask_bytes
            ] = mask.tobytes(order="C")

        status_bytes = status.encode("utf-8", errors="replace")[:63]
        status_bytes += b"\0" * (64 - len(status_bytes))

        SLOT_STRUCT.pack_into(
            self._mmap,
            slot_base,
            writing_sequence,
            int(frame_index),
            int(source_timestamp_ns),
            time.time_ns(),
            int(state),
            int(pose_valid),
            int(debug_valid),
            int(mask_valid),
            *pose_values,
            float(inference_ms),
            float(fps),
            float(yolo_confidence or 0.0),
            0,
            status_bytes,
        )

        struct.pack_into("<Q", self._mmap, slot_base, completed_sequence)
        struct.pack_into("<I", self._mmap, 28, write_slot)
        struct.pack_into("<Q", self._mmap, 72, completed_sequence)
        return completed_sequence

    def close(self) -> None:
        if getattr(self, "_mmap", None) is not None:
            self._mmap.close()
            self._mmap = None
        if self.unlink_on_exit:
            try:
                os.unlink(self.path)
            except FileNotFoundError:
                pass

    def __enter__(self) -> "ResultShmWriter":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
