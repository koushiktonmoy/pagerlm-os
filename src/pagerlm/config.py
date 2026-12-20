"""Chapter 2 SYSGEN Boot Configuration & Hardware Profiles."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional
import yaml


PROFILE_PRESETS: Dict[str, Dict[str, Any]] = {
    "tiny-test": {
        "model_id_or_path": "HuggingFaceTB/SmolLM2-360M-Instruct",
        "ram_budget_mb": 128,
        "layer_pool_frames": 2,
    },
    "dev": {
        "model_id_or_path": "Qwen/Qwen2.5-1.5B-Instruct",
        "ram_budget_mb": 384,
        "layer_pool_frames": 3,
    },
    "demo": {
        "model_id_or_path": "Qwen/Qwen2.5-3B-Instruct",
        "ram_budget_mb": 768,
        "layer_pool_frames": 3,
    },
    "stress": {
        "model_id_or_path": "Qwen/Qwen2.5-7B-Instruct",
        "ram_budget_mb": 1536,
        "layer_pool_frames": 3,
    },
}


@dataclass
class SystemConfig:
    profile: str = "tiny-test"
    model_id_or_path: str = "HuggingFaceTB/SmolLM2-360M-Instruct"
    cache_dir: str = "./model_store"
    compute_threads: int = 2
    seed: int = 42


@dataclass
class MemoryConfig:
    layer_pool_frames: int = 2
    ram_budget_mb: float = 128.0
    replacement_policy: str = "FIFO"
    prepaging_enabled: bool = False
    pin_embedding_page: bool = False
    kv_block_size_tokens: int = 16
    max_kv_blocks: int = 128
    enable_cow_prefix: bool = False
    swap_file_path: str = "./runtime/vdisk_swap.bin"


@dataclass
class SchedulerConfig:
    policy: str = "FCFS"
    rr_quantum_tokens: int = 4
    sjf_alpha: float = 0.5
    aging_threshold_ticks: int = 10
    enable_banker_admission: bool = False


@dataclass
class ReliabilitySecurityConfig:
    wal_enabled: bool = False
    wal_path: str = "./runtime/journal.wal"
    checkpoint_interval_tokens: int = 4
    enforce_access_matrix: bool = True
    verify_page_sha256: bool = False
    max_prompt_tokens: int = 1024


@dataclass
class WebConfig:
    host: str = "127.0.0.1"
    port: int = 8000
    ws_push_interval_ms: int = 50
    step_delay_ms: int = 0


@dataclass
class SysGenConfig:
    system: SystemConfig = field(default_factory=SystemConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    reliability_and_security: ReliabilitySecurityConfig = field(
        default_factory=ReliabilitySecurityConfig
    )
    web: WebConfig = field(default_factory=WebConfig)

    @classmethod
    def from_yaml(
        cls, path: str | Path, profile_override: Optional[str] = None
    ) -> "SysGenConfig":
        raw: Dict[str, Any] = {}
        p = Path(path)
        if p.exists():
            with p.open("r", encoding="utf-8") as fh:
                raw = yaml.safe_load(fh) or {}

        cfg = cls(
            system=SystemConfig(**raw.get("system", {})),
            memory=MemoryConfig(**raw.get("memory", {})),
            scheduler=SchedulerConfig(**raw.get("scheduler", {})),
            reliability_and_security=ReliabilitySecurityConfig(
                **raw.get("reliability_and_security", {})
            ),
            web=WebConfig(**raw.get("web", {})),
        )
        if profile_override:
            cfg.apply_profile(profile_override)
        cfg.validate()
        return cfg

    def apply_profile(self, profile: str) -> None:
        if profile not in PROFILE_PRESETS:
            raise ValueError(
                f"Unknown profile '{profile}'. Expected one of {list(PROFILE_PRESETS)}"
            )
        preset = PROFILE_PRESETS[profile]
        self.system.profile = profile
        self.system.model_id_or_path = preset["model_id_or_path"]
        self.memory.ram_budget_mb = float(preset["ram_budget_mb"])
        self.memory.layer_pool_frames = int(preset["layer_pool_frames"])

    def validate(self) -> None:
        if self.memory.layer_pool_frames < 1:
            raise ValueError("memory.layer_pool_frames must be >= 1")
        if self.system.compute_threads < 1:
            raise ValueError("system.compute_threads must be >= 1")
        if self.memory.pin_embedding_page and self.memory.layer_pool_frames < 2:
            # Cannot permanently pin Page 0 if there is only 1 frame total
            self.memory.pin_embedding_page = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
