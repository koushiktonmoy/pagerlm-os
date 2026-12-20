"""Chapter 9 Page Table Entry (PTE) & Page Table."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass
class PageTableEntry:
    page_id: int
    label: str = ""
    frame_id: Optional[int] = None
    valid: bool = False         # True = resident in Physical RAM Frame
    dirty: bool = False         # False for read-only weights
    pinned: bool = False        # I/O Interlock (Ch 9.64)
    ref_bit: int = 0            # Second-Chance Clock bit
    last_access_tick: int = 0   # LRU timestamp counter
    load_tick: int = 0          # FIFO arrival order counter
    access_count: int = 0       # Reference frequency counter
    byte_size: int = 0
    sha256_digest: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "page_id": self.page_id,
            "label": self.label,
            "frame_id": self.frame_id,
            "valid": self.valid,
            "dirty": self.dirty,
            "pinned": self.pinned,
            "ref_bit": self.ref_bit,
            "last_access_tick": self.last_access_tick,
            "access_count": self.access_count,
            "size_mb": round(self.byte_size / (1024.0 * 1024.0), 2),
            "sha256_digest": self.sha256_digest,
        }


class PageTable:
    """Virtual-to-Physical Page Table mapping model layers to RAM Frames."""

    def __init__(self, entries: List[PageTableEntry]) -> None:
        self.entries: List[PageTableEntry] = entries
        self._tick: int = 0

    def next_tick(self) -> int:
        self._tick += 1
        return self._tick

    def get(self, page_id: int) -> PageTableEntry:
        return self.entries[page_id]

    def to_list(self) -> List[Dict[str, Any]]:
        return [e.to_dict() for e in self.entries]
