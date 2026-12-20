"""Chapter 9 Physical RAM Frame Pool with FIFO / LRU / CLOCK / OPTIMAL hooks."""

from __future__ import annotations

import gc
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

from pagerlm.memory.page_table import PageTable, PageTableEntry
from pagerlm.storage.vfs_safetensors import VFSManifest, VFSModelStore


@dataclass
class PhysicalFrame:
    frame_id: int
    status: str = "FREE"                # FREE | IO_LOADING | RESIDENT | CPU_ACTIVE | PINNED
    page_id: Optional[int] = None
    page_label: str = ""
    byte_size: int = 0
    last_io_ms: float = 0.0
    pinned: bool = False
    tensors: Dict[str, torch.Tensor] = field(default_factory=dict, repr=False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "frame_id": self.frame_id,
            "status": "PINNED" if (self.pinned and self.status == "RESIDENT") else self.status,
            "page_id": self.page_id,
            "page_label": self.page_label,
            "size_mb": round(self.byte_size / (1024.0 * 1024.0), 2),
            "last_io_ms": round(self.last_io_ms, 2),
            "pinned": self.pinned,
        }


class PhysicalFramePool:
    """Manages a strict N-frame Physical RAM Pool for model layer pages."""

    def __init__(
        self,
        num_frames: int,
        manifest: VFSManifest,
        vfs_store: VFSModelStore,
        replacement_policy: str = "FIFO",
        pin_embedding_page: bool = False,
        event_callback: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    ) -> None:
        if num_frames < 1:
            raise ValueError("num_frames must be >= 1")
        self._lock = threading.RLock()
        self.num_frames = num_frames
        self.manifest = manifest
        self.vfs_store = vfs_store
        self.replacement_policy = replacement_policy.upper()
        self.pin_embedding_page = pin_embedding_page and (num_frames >= 2)
        self._clock_hand = 0
        self._event_cb = event_callback

        self.frames: List[PhysicalFrame] = [
            PhysicalFrame(frame_id=i) for i in range(num_frames)
        ]
        entries = [
            PageTableEntry(
                page_id=p.page_id,
                label=p.label,
                byte_size=p.total_bytes + p.tied_lm_head_bytes,
                sha256_digest=p.sha256_digest,
            )
            for p in manifest.pages
        ]
        self.page_table = PageTable(entries)

    def _emit(self, event_type: str, payload: Dict[str, Any]) -> None:
        if self._event_cb is not None:
            self._event_cb(event_type, payload)

    def reconfigure(
        self,
        num_frames: Optional[int] = None,
        replacement_policy: Optional[str] = None,
        pin_embedding_page: Optional[bool] = None,
    ) -> None:
        """Dynamically updates pool policy/size when idle between prompts."""
        with self._lock:
            if replacement_policy:
                self.replacement_policy = replacement_policy.upper()
            if num_frames is not None and num_frames != self.num_frames and num_frames >= 1:
                self.evict_all(force_unpin=True)
                self.num_frames = num_frames
                self.frames = [PhysicalFrame(frame_id=i) for i in range(num_frames)]
                self._clock_hand = 0
            if pin_embedding_page is not None:
                self.pin_embedding_page = pin_embedding_page and (self.num_frames >= 2)
                pte0 = self.page_table.get(0)
                if pte0.valid and pte0.frame_id is not None:
                    self.frames[pte0.frame_id].pinned = self.pin_embedding_page
                    pte0.pinned = self.pin_embedding_page

    def evict_all(self, force_unpin: bool = False) -> None:
        with self._lock:
            for frame in self.frames:
                if frame.page_id is not None and (force_unpin or not frame.pinned):
                    pte = self.page_table.get(frame.page_id)
                    pte.valid = False
                    pte.frame_id = None
                    pte.pinned = False
                    pte.ref_bit = 0
                    frame.tensors.clear()
                    frame.page_id = None
                    frame.page_label = ""
                    frame.byte_size = 0
                    frame.pinned = False
                    frame.status = "FREE"
            gc.collect()

    def _select_victim_frame(self, upcoming_pages: Optional[List[int]] = None) -> PhysicalFrame:
        # 1. Prefer any completely FREE frame first
        for f in self.frames:
            if f.page_id is None and f.status == "FREE":
                return f

        # 2. Candidate frames: valid and NOT pinned (I/O Interlock respected)
        candidates = [
            f for f in self.frames if f.page_id is not None and not f.pinned and f.status != "CPU_ACTIVE"
        ]
        if not candidates:
            raise RuntimeError("Out of unpinned Physical RAM Frames (all frames pinned/active)!")

        policy = self.replacement_policy
        if policy == "FIFO":
            return min(
                candidates,
                key=lambda f: self.page_table.get(f.page_id).load_tick,  # type: ignore[arg-type]
            )

        if policy == "LRU":
            return min(
                candidates,
                key=lambda f: self.page_table.get(f.page_id).last_access_tick,  # type: ignore[arg-type]
            )

        if policy == "CLOCK":
            n = len(self.frames)
            for _ in range(2 * n + 1):
                f = self.frames[self._clock_hand % n]
                self._clock_hand = (self._clock_hand + 1) % n
                if f.page_id is None or f.pinned or f.status == "CPU_ACTIVE":
                    continue
                pte = self.page_table.get(f.page_id)
                if pte.ref_bit == 1:
                    pte.ref_bit = 0
                else:
                    return f
            return candidates[0]

        if policy == "OPTIMAL" and upcoming_pages:
            def next_use_distance(frame: PhysicalFrame) -> int:
                pid = frame.page_id
                try:
                    return upcoming_pages.index(pid)  # type: ignore[arg-type]
                except ValueError:
                    return 10**9

            return max(candidates, key=next_use_distance)

        # Fallback to LRU
        return min(
            candidates,
            key=lambda f: self.page_table.get(f.page_id).last_access_tick,  # type: ignore[arg-type]
        )

    def acquire_page_for_cpu(
        self,
        page_id: int,
        upcoming_pages: Optional[List[int]] = None,
    ) -> Tuple[PhysicalFrame, bool, float, int]:
        """Acquires `page_id` into a Physical Frame and pins it as CPU_ACTIVE.

        Returns:
            (frame, is_page_hit, access_or_fault_ms, disk_bytes_read)
        """
        t_lookup0 = time.perf_counter()
        with self._lock:
            pte = self.page_table.get(page_id)
            tick = self.page_table.next_tick()

            # CASE 1: PAGE HIT (already valid in Physical RAM)
            if pte.valid and pte.frame_id is not None:
                frame = self.frames[pte.frame_id]
                pte.last_access_tick = tick
                pte.access_count += 1
                pte.ref_bit = 1
                frame.status = "CPU_ACTIVE"
                hit_ms = (time.perf_counter() - t_lookup0) * 1000.0
                self._emit(
                    "PAGE_HIT",
                    {
                        "page_id": page_id,
                        "frame_id": frame.frame_id,
                        "label": pte.label,
                        "latency_ms": round(hit_ms, 4),
                    },
                )
                return frame, True, hit_ms, 0

            # CASE 2: PAGE FAULT -> Select free or victim frame
            victim = self._select_victim_frame(upcoming_pages)
            if victim.page_id is not None:
                old_pid = victim.page_id
                old_pte = self.page_table.get(old_pid)
                old_pte.valid = False
                old_pte.frame_id = None
                old_pte.pinned = False
                old_pte.ref_bit = 0
                victim.tensors.clear()
                self._emit(
                    "FRAME_EVICT",
                    {
                        "frame_id": victim.frame_id,
                        "evicted_page_id": old_pid,
                        "policy": self.replacement_policy,
                    },
                )
                victim.page_id = None
                victim.page_label = ""
                victim.byte_size = 0

            victim.status = "IO_LOADING"
            victim.pinned = True  # I/O Interlock during disk read

            # Check if Page 0 embedding weight is currently resident so tied lm_head can share it
            shared_embed: Optional[torch.Tensor] = None
            pte0 = self.page_table.get(0)
            if pte0.valid and pte0.frame_id is not None:
                shared_embed = self.frames[pte0.frame_id].tensors.get(
                    "model.embed_tokens.weight"
                )

        self._emit(
            "PAGE_FAULT",
            {
                "page_id": page_id,
                "frame_id": victim.frame_id,
                "label": pte.label,
            },
        )

        # Perform disk slice read outside global lock so UI telemetry stays responsive
        tensors, bytes_read, io_ms = self.vfs_store.load_page_tensors(
            page_id, shared_embed_weight=shared_embed
        )

        with self._lock:
            tick_loaded = self.page_table.next_tick()
            victim.tensors = tensors
            victim.page_id = page_id
            victim.page_label = pte.label
            victim.byte_size = sum(t.numel() * t.element_size() for t in tensors.values())
            victim.last_io_ms = io_ms
            victim.status = "CPU_ACTIVE"

            keep_pinned = page_id == 0 and self.pin_embedding_page
            victim.pinned = True  # Pinned while CPU_ACTIVE; released to `keep_pinned` after compute

            pte.frame_id = victim.frame_id
            pte.valid = True
            pte.load_tick = tick_loaded
            pte.last_access_tick = tick_loaded
            pte.access_count += 1
            pte.ref_bit = 1
            pte.pinned = keep_pinned

        self._emit(
            "FRAME_LOAD",
            {
                "frame_id": victim.frame_id,
                "page_id": page_id,
                "label": pte.label,
                "io_ms": round(io_ms, 2),
                "size_mb": round(victim.byte_size / (1024.0 * 1024.0), 2),
            },
        )
        return victim, False, io_ms, bytes_read

    def release_cpu_frame(self, frame_id: int) -> None:
        """Releases I/O Interlock after layer forward pass completes."""
        with self._lock:
            frame = self.frames[frame_id]
            keep_pinned = (frame.page_id == 0) and self.pin_embedding_page
            frame.pinned = keep_pinned
            frame.status = "PINNED" if keep_pinned else ("RESIDENT" if frame.page_id is not None else "FREE")
            if frame.page_id is not None:
                self.page_table.get(frame.page_id).pinned = keep_pinned

    def snapshot_frames(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [f.to_dict() for f in self.frames]
