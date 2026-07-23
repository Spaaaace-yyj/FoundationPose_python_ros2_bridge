#!/usr/bin/env python3
"""读取 foundationpose_shm_bridge C++ 节点创建的 POSIX RGB-D 共享内存。"""

from __future__ import annotations

import mmap
import os
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

MAGIC = 0x4650524742443031
PROTOCOL_VERSION = 1
GLOBAL_HEADER_SIZE = 128
SLOT_HEADER_SIZE = 128
GLOBAL_STRUCT = struct.Struct("<QIIIIIIQQQQQQ")
SLOT_STRUCT = struct.Struct("<QQQQ9d")


@dataclass(frozen=True)
class RgbdFrame:
    sequence: int
    frame_index: int
    rgb_timestamp_ns: int
    depth_timestamp_ns: int
    rgb: np.ndarray
    depth_m: np.ndarray
    K: np.ndarray


class SharedRgbdReader:
    """以安全快照方式读取最新完整 RGB-D 帧，并支持 Bridge 重启后重映射。"""

    def __init__(
        self,
        shm_name: str = "/foundationpose_rgbd",
        wait_timeout_sec: Optional[float] = None,
    ) -> None:
        if not shm_name.startswith("/") or "/" in shm_name[1:]:
            raise ValueError("shm_name must look like '/foundationpose_rgbd'")

        self.shm_name = shm_name
        self.path = Path("/dev/shm") / shm_name.lstrip("/")
        self.wait_timeout_sec = wait_timeout_sec
        self._mmap: Optional[mmap.mmap] = None
        self._mapped_size = 0
        self._inode: Optional[int] = None

        self.width = 0
        self.height = 0
        self.slot_count = 0
        self.rgb_bytes = 0
        self.depth_bytes = 0
        self.rgb_offset_in_slot = 0
        self.depth_offset_in_slot = 0
        self.slot_stride = 0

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
            self._mapped_size = info.st_size
            self._inode = info.st_ino
            if self._mapped_size < GLOBAL_HEADER_SIZE:
                raise RuntimeError("RGB-D shared memory is too small")
            self._mmap = mmap.mmap(fd, self._mapped_size, access=mmap.ACCESS_READ)
        finally:
            os.close(fd)

        values = GLOBAL_STRUCT.unpack_from(self._mmap, 0)
        (
            magic,
            version,
            header_size,
            self.width,
            self.height,
            self.slot_count,
            _active_slot,
            self.rgb_bytes,
            self.depth_bytes,
            self.rgb_offset_in_slot,
            self.depth_offset_in_slot,
            self.slot_stride,
            _latest_sequence,
        ) = values

        if magic != MAGIC or version != PROTOCOL_VERSION:
            self.close()
            raise RuntimeError("RGB-D shared-memory protocol mismatch")
        if header_size != GLOBAL_HEADER_SIZE or self.slot_count != 2:
            self.close()
            raise RuntimeError("Unsupported RGB-D shared-memory layout")

        required_size = GLOBAL_HEADER_SIZE + self.slot_count * self.slot_stride
        if required_size > self._mapped_size:
            self.close()
            raise RuntimeError("RGB-D shared memory is truncated")

    def refresh_if_replaced(self) -> bool:
        try:
            info = self.path.stat()
        except FileNotFoundError:
            return False

        if self._mmap is None or self._inode != info.st_ino or self._mapped_size != info.st_size:
            self._open_current()
            return True
        return False

    def close(self) -> None:
        if self._mmap is not None:
            self._mmap.close()
        self._mmap = None
        self._mapped_size = 0
        self._inode = None

    def __enter__(self) -> "SharedRgbdReader":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def _global_state(self) -> tuple[int, int]:
        if self._mmap is None:
            raise RuntimeError("Shared memory is closed")
        active_slot = struct.unpack_from("<I", self._mmap, 28)[0]
        latest_sequence = struct.unpack_from("<Q", self._mmap, 72)[0]
        return active_slot, latest_sequence

    def read_latest(
        self,
        last_sequence: int = 0,
        max_retries: int = 5,
    ) -> Optional[RgbdFrame]:
        if self._mmap is None:
            return None

        for _ in range(max_retries):
            active_slot, latest_sequence = self._global_state()
            if latest_sequence == 0 or latest_sequence == last_sequence:
                return None
            if active_slot >= self.slot_count:
                continue

            slot_base = GLOBAL_HEADER_SIZE + active_slot * self.slot_stride
            sequence_before = struct.unpack_from("<Q", self._mmap, slot_base)[0]
            if sequence_before == 0 or sequence_before & 1:
                continue
            if sequence_before != latest_sequence:
                continue

            (
                _slot_sequence,
                frame_index,
                rgb_timestamp_ns,
                depth_timestamp_ns,
                *camera_k,
            ) = SLOT_STRUCT.unpack_from(self._mmap, slot_base)

            rgb = np.ndarray(
                shape=(self.height, self.width, 3),
                dtype=np.uint8,
                buffer=self._mmap,
                offset=slot_base + self.rgb_offset_in_slot,
            ).copy()

            depth_m = np.ndarray(
                shape=(self.height, self.width),
                dtype=np.float32,
                buffer=self._mmap,
                offset=slot_base + self.depth_offset_in_slot,
            ).copy()

            sequence_after = struct.unpack_from("<Q", self._mmap, slot_base)[0]
            active_after, latest_after = self._global_state()
            if (
                sequence_before == sequence_after
                and sequence_after & 1 == 0
                and active_after == active_slot
                and latest_after == sequence_after
            ):
                return RgbdFrame(
                    sequence=sequence_after,
                    frame_index=frame_index,
                    rgb_timestamp_ns=rgb_timestamp_ns,
                    depth_timestamp_ns=depth_timestamp_ns,
                    rgb=rgb,
                    depth_m=depth_m,
                    K=np.asarray(camera_k, dtype=np.float64).reshape(3, 3),
                )

        return None
