"""Chapter 3 Process Control Block (PCB) & 5-State Machine."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class ProcessState(str, Enum):
    NEW = "NEW"                 # Submitted, awaiting admission check
    READY = "READY"             # In Ready Queue, waiting for CPU/Layer sweep
    RUNNING = "RUNNING"         # Actively executing a layer on CPU
    WAITING = "WAITING"         # Blocked on Page Fault I/O or KV-Swap I/O
    TERMINATED = "TERMINATED"   # Completed max_tokens, EOS, or aborted


@dataclass
class PCB:
    pid: int
    prompt: str
    system_prompt: str = ""
    priority: int = 1
    max_new_tokens: int = 64
    temperature: float = 0.0
    use_chat_template: bool = True
    state: ProcessState = ProcessState.NEW

    # Execution Context ("CPU Registers & Program Counter")
    phase: str = "PREFILL"                  # "PREFILL" or "DECODE"
    current_layer_pc: int = 0               # 0=Embed, 1..L=Layers, L+1=Norm+Head
    input_ids: List[int] = field(default_factory=list)
    generated_ids: List[int] = field(default_factory=list)
    output_text: str = ""
    aborted: bool = False
    error_message: Optional[str] = None

    # Scheduling & Burst Prediction (Ch 5)
    queue_level: int = 0
    predicted_burst_ms: float = 50.0
    last_actual_burst_ms: float = 0.0
    wait_ticks: int = 0

    # Memory & Resource Claims (Ch 7 & Ch 9)
    kv_block_table: List[int] = field(default_factory=list)
    max_kv_blocks_claim: int = 0
    allocated_kv_blocks: int = 0
    capability_token: str = ""

    # Accounting Metrics (Ch 2 & Ch 3)
    arrival_time_ms: float = 0.0
    start_time_ms: Optional[float] = None
    completion_time_ms: Optional[float] = None
    total_waiting_time_ms: float = 0.0
    total_io_wait_ms: float = 0.0
    total_cpu_time_ms: float = 0.0
    page_faults: int = 0
    page_hits: int = 0

    @property
    def turnaround_time_ms(self) -> float:
        if self.completion_time_ms is not None:
            return max(0.0, self.completion_time_ms - self.arrival_time_ms)
        return 0.0

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "pid": self.pid,
            "state": self.state.value,
            "priority": self.priority,
            "phase": self.phase,
            "current_layer_pc": self.current_layer_pc,
            "prompt": self.prompt,
            "system_prompt": self.system_prompt,
            "prompt_tokens": len(self.input_ids),
            "generated_tokens": len(self.generated_ids),
            "max_new_tokens": self.max_new_tokens,
            "output_text": self.output_text,
            "aborted": self.aborted,
            "error_message": self.error_message,
            "predicted_burst_ms": round(self.predicted_burst_ms, 2),
            "waiting_time_ms": round(self.total_waiting_time_ms, 2),
            "io_wait_ms": round(self.total_io_wait_ms, 2),
            "cpu_time_ms": round(self.total_cpu_time_ms, 2),
            "turnaround_time_ms": round(self.turnaround_time_ms, 2),
            "page_hits": self.page_hits,
            "page_faults": self.page_faults,
        }
