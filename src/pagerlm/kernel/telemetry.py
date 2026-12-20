"""Kernel Telemetry: Effective Access Time (EAT), RSS RAM, and Gantt Trace."""

from __future__ import annotations

import csv
import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List
import psutil


@dataclass
class TraceEvent:
    timestamp_ms: float
    event_type: str
    pid: int
    state: str
    layer_page_id: int
    frame_id: int
    details: str


class KernelTelemetry:
    """Thread-safe OS performance counter & trace recorder."""

    def __init__(self, model_disk_size_mb: float = 0.0, configured_ram_pool_mb: float = 128.0) -> None:
        self._lock = threading.Lock()
        self._proc = psutil.Process(os.getpid())
        self._boot_perf_ms = time.perf_counter() * 1000.0

        self.model_disk_size_mb = model_disk_size_mb
        self.configured_ram_pool_mb = configured_ram_pool_mb
        self.baseline_runtime_rss_mb: float = self.current_rss_mb()
        self.peak_process_rss_mb: float = self.baseline_runtime_rss_mb

        self.total_page_references: int = 0
        self.total_page_hits: int = 0
        self.total_page_faults: int = 0
        self.total_hit_time_ms: float = 0.0
        self.total_fault_service_time_ms: float = 0.0
        self.total_compute_time_ms: float = 0.0
        self.total_disk_bytes_read: int = 0
        self.total_tokens_generated: int = 0
        self.cow_kv_blocks_saved: int = 0
        self.banker_safe_admissions: int = 0
        self.banker_deferred_admissions: int = 0

        self._trace: List[TraceEvent] = []

    def now_ms(self) -> float:
        return (time.perf_counter() * 1000.0) - self._boot_perf_ms

    def current_rss_mb(self) -> float:
        rss_mb = self._proc.memory_info().rss / (1024.0 * 1024.0)
        if hasattr(self, "peak_process_rss_mb") and rss_mb > self.peak_process_rss_mb:
            self.peak_process_rss_mb = rss_mb
        return rss_mb

    def record_page_hit(self, lookup_time_ms: float) -> None:
        with self._lock:
            self.total_page_references += 1
            self.total_page_hits += 1
            self.total_hit_time_ms += lookup_time_ms
            self.current_rss_mb()

    def record_page_fault(self, io_service_time_ms: float, bytes_read: int) -> None:
        with self._lock:
            self.total_page_references += 1
            self.total_page_faults += 1
            self.total_fault_service_time_ms += io_service_time_ms
            self.total_disk_bytes_read += bytes_read
            self.current_rss_mb()

    def record_compute(self, compute_ms: float) -> None:
        with self._lock:
            self.total_compute_time_ms += compute_ms

    def record_token(self) -> None:
        with self._lock:
            self.total_tokens_generated += 1

    def log_trace(
        self,
        event_type: str,
        pid: int = -1,
        state: str = "KERNEL",
        layer_page_id: int = -1,
        frame_id: int = -1,
        details: str = "",
    ) -> TraceEvent:
        ev = TraceEvent(
            timestamp_ms=round(self.now_ms(), 2),
            event_type=event_type,
            pid=pid,
            state=state,
            layer_page_id=layer_page_id,
            frame_id=frame_id,
            details=details,
        )
        with self._lock:
            self._trace.append(ev)
            # Cap in-memory trace ring at 20,000 events so telemetry itself never bloats RAM
            if len(self._trace) > 20000:
                self._trace = self._trace[-15000:]
        return ev

    def snapshot_metrics(self, pcbs: List[Any] | None = None) -> Dict[str, Any]:
        curr_rss = self.current_rss_mb()
        with self._lock:
            refs = max(1, self.total_page_references)
            p = self.total_page_faults / refs if self.total_page_references > 0 else 0.0
            avg_hit_ms = (
                self.total_hit_time_ms / self.total_page_hits
                if self.total_page_hits > 0
                else 0.01
            )
            avg_fault_ms = (
                self.total_fault_service_time_ms / self.total_page_faults
                if self.total_page_faults > 0
                else 0.0
            )
            # Chapter 9 Effective Access Time: EAT = (1 - p) * t_mem + p * t_fault
            eat_ms = ((1.0 - p) * avg_hit_ms) + (p * avg_fault_ms)

            finished = [
                pcb for pcb in (pcbs or []) if getattr(pcb, "completion_time_ms", None) is not None
            ]
            avg_wait = (
                sum(pcb.total_waiting_time_ms for pcb in finished) / len(finished)
                if finished
                else 0.0
            )
            avg_turnaround = (
                sum(pcb.turnaround_time_ms for pcb in finished) / len(finished)
                if finished
                else 0.0
            )
            elapsed_sec = max(0.001, (self.total_compute_time_ms + self.total_fault_service_time_ms) / 1000.0)
            tps = self.total_tokens_generated / elapsed_sec if self.total_tokens_generated > 0 else 0.0

            peak_model_delta = max(1.0, self.peak_process_rss_mb - self.baseline_runtime_rss_mb)
            compression = (
                self.model_disk_size_mb / peak_model_delta
                if self.model_disk_size_mb > 0
                else 1.0
            )

            return {
                "model_disk_size_mb": round(self.model_disk_size_mb, 2),
                "configured_ram_pool_mb": round(self.configured_ram_pool_mb, 2),
                "baseline_runtime_rss_mb": round(self.baseline_runtime_rss_mb, 2),
                "current_process_rss_mb": round(curr_rss, 2),
                "peak_process_rss_mb": round(self.peak_process_rss_mb, 2),
                "peak_model_ram_delta_mb": round(peak_model_delta, 2),
                "ram_compression_ratio": round(compression, 2),
                "total_page_references": self.total_page_references,
                "total_page_hits": self.total_page_hits,
                "total_page_faults": self.total_page_faults,
                "page_fault_rate_p": round(p, 4),
                "avg_memory_hit_time_ms": round(avg_hit_ms, 4),
                "avg_page_fault_service_time_ms": round(avg_fault_ms, 2),
                "effective_access_time_eat_ms": round(eat_ms, 2),
                "total_compute_time_ms": round(self.total_compute_time_ms, 2),
                "io_overlap_efficiency_pct": 0.0,
                "total_disk_bytes_read_mb": round(
                    self.total_disk_bytes_read / (1024.0 * 1024.0), 2
                ),
                "total_tokens_generated": self.total_tokens_generated,
                "cow_kv_blocks_saved": self.cow_kv_blocks_saved,
                "banker_safe_admissions": self.banker_safe_admissions,
                "banker_deferred_admissions": self.banker_deferred_admissions,
                "avg_waiting_time_ms": round(avg_wait, 2),
                "avg_turnaround_time_ms": round(avg_turnaround, 2),
                "throughput_tokens_per_sec": round(tps, 2),
            }

    def export_files(self, out_dir: str | Path, pcbs: List[Any]) -> None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        metrics = self.snapshot_metrics(pcbs)
        with (out_path / "metrics.json").open("w", encoding="utf-8") as fh:
            json.dump(metrics, fh, indent=2)

        with self._lock:
            events_copy = list(self._trace)

        with (out_path / "trace_gantt.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(
                [
                    "timestamp_ms",
                    "event_type",
                    "pid",
                    "state",
                    "layer_page_id",
                    "frame_id",
                    "details",
                ]
            )
            for ev in events_copy:
                writer.writerow(
                    [
                        ev.timestamp_ms,
                        ev.event_type,
                        ev.pid,
                        ev.state,
                        ev.layer_page_id,
                        ev.frame_id,
                        ev.details,
                    ]
                )
