"""Main Out-of-Core Paged OS Inference Engine (Milestone 1)."""

from __future__ import annotations

import collections
import json
from pathlib import Path
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

import torch
from transformers import AutoTokenizer

from pagerlm.config import SysGenConfig
from pagerlm.inference.layer_runner import SingleLayerRunner
from pagerlm.kernel.pcb import PCB, ProcessState
from pagerlm.kernel.telemetry import KernelTelemetry
from pagerlm.memory.frame_pool import PhysicalFramePool
from pagerlm.storage.vfs_safetensors import VFSManifest, VFSModelStore
from pagerlm.web.event_bus import KernelEventBus


class PagerLMEngine:
    """User-space OS Kernel orchestrating PCB queues, Page Table, Frame Pool, and Layer Execution."""

    def __init__(
        self,
        config: SysGenConfig,
        event_bus: Optional[KernelEventBus] = None,
    ) -> None:
        self.config = config
        self.event_bus = event_bus or KernelEventBus()

        torch.set_num_threads(config.system.compute_threads)
        torch.manual_seed(config.system.seed)

        self.vfs_store = VFSModelStore(
            model_id_or_path=config.system.model_id_or_path,
            cache_dir=config.system.cache_dir,
            compute_sha256=config.reliability_and_security.verify_page_sha256,
        )
        self.manifest: VFSManifest = self.vfs_store.build_or_load_manifest()
        tok_cfg_path = Path(self.manifest.resolved_dir) / "tokenizer_config.json"
        tok_cls = ""
        if tok_cfg_path.exists():
            with tok_cfg_path.open("r", encoding="utf-8") as fh:
                tok_cls = json.load(fh).get("tokenizer_class", "")
        if tok_cls in ("PreTrainedTokenizerFast", "TokenizersBackend"):
            from transformers import PreTrainedTokenizerFast
            self.tokenizer = PreTrainedTokenizerFast.from_pretrained(self.manifest.resolved_dir)
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(self.manifest.resolved_dir)
        self.runner = SingleLayerRunner(self.vfs_store.hf_config_dict)

        self.telemetry = KernelTelemetry(
            model_disk_size_mb=self.manifest.total_model_mb,
            configured_ram_pool_mb=config.memory.ram_budget_mb,
        )
        self.frame_pool = PhysicalFramePool(
            num_frames=config.memory.layer_pool_frames,
            manifest=self.manifest,
            vfs_store=self.vfs_store,
            replacement_policy=config.memory.replacement_policy,
            pin_embedding_page=config.memory.pin_embedding_page,
            event_callback=self._on_memory_event,
        )

        self._pcb_lock = threading.Lock()
        self._next_pid = 1
        self._pcbs: Dict[int, PCB] = {}
        self._ready_queue: Deque[int] = collections.deque()
        self._worker_thread: Optional[threading.Thread] = None
        self._stop_flag = threading.Event()
        self.step_delay_ms: int = config.web.step_delay_ms

        eos_cfg = self.vfs_store.hf_config_dict.get("eos_token_id")
        if isinstance(eos_cfg, list):
            self._eos_ids = set(int(x) for x in eos_cfg)
        elif eos_cfg is not None:
            self._eos_ids = {int(eos_cfg)}
        elif self.tokenizer.eos_token_id is not None:
            self._eos_ids = {int(self.tokenizer.eos_token_id)}
        else:
            self._eos_ids = set()

    def _on_memory_event(self, event_type: str, payload: Dict[str, Any]) -> None:
        self.event_bus.publish(event_type, payload)

    def _set_pcb_state(self, pcb: PCB, new_state: ProcessState, details: str = "") -> None:
        pcb.state = new_state
        self.telemetry.log_trace(
            event_type="PCB_STATE",
            pid=pcb.pid,
            state=new_state.value,
            layer_page_id=pcb.current_layer_pc,
            details=details,
        )
        self.event_bus.publish(
            "PCB_STATE",
            {
                "pid": pcb.pid,
                "state": new_state.value,
                "phase": pcb.phase,
                "current_layer_pc": pcb.current_layer_pc,
                "details": details,
                "rss_mb": round(self.telemetry.current_rss_mb(), 2),
            },
        )

    def format_and_tokenize(
        self, prompt: str, system_prompt: str = "", use_chat_template: bool = True
    ) -> List[int]:
        if use_chat_template and getattr(self.tokenizer, "chat_template", None):
            messages = []
            if system_prompt.strip():
                messages.append({"role": "system", "content": system_prompt.strip()})
            messages.append({"role": "user", "content": prompt})
            encoded = self.tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True
            )
            if isinstance(encoded, dict) or hasattr(encoded, "input_ids"):
                token_ids = list(encoded["input_ids"])
            else:
                token_ids = list(encoded)
        else:
            full_text = f"{system_prompt}\n{prompt}".strip() if system_prompt else prompt
            token_ids = list(self.tokenizer.encode(full_text))

        max_allowed = self.config.reliability_and_security.max_prompt_tokens
        if not token_ids:
            raise ValueError("Prompt tokenized to 0 tokens (empty input_ids).")
        if len(token_ids) > max_allowed:
            raise ValueError(
                f"Context Buffer Overflow prevented: prompt has {len(token_ids)} tokens > max {max_allowed}"
            )
        return token_ids

    def submit_prompt(
        self,
        prompt: str,
        system_prompt: str = "",
        max_new_tokens: int = 48,
        priority: int = 1,
        temperature: float = 0.0,
        use_chat_template: bool = True,
        explicit_pid: Optional[int] = None,
    ) -> PCB:
        token_ids = self.format_and_tokenize(prompt, system_prompt, use_chat_template)
        now = self.telemetry.now_ms()

        with self._pcb_lock:
            pid = explicit_pid if explicit_pid is not None else self._next_pid
            self._next_pid = max(self._next_pid, pid + 1)
            pcb = PCB(
                pid=pid,
                prompt=prompt,
                system_prompt=system_prompt,
                priority=priority,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                use_chat_template=use_chat_template,
                state=ProcessState.NEW,
                input_ids=token_ids,
                arrival_time_ms=now,
            )
            self._pcbs[pid] = pcb
            self._set_pcb_state(pcb, ProcessState.READY, "Admitted to Ready Queue")
            self._ready_queue.append(pid)

        return pcb

    def abort_process(self, pid: int) -> bool:
        with self._pcb_lock:
            pcb = self._pcbs.get(pid)
            if pcb is None or pcb.state == ProcessState.TERMINATED:
                return False
            pcb.aborted = True
        self.event_bus.publish("PCB_ABORT_REQUEST", {"pid": pid})
        return True

    def update_runtime_policy(
        self,
        replacement_policy: Optional[str] = None,
        layer_pool_frames: Optional[int] = None,
        pin_embedding_page: Optional[bool] = None,
        step_delay_ms: Optional[int] = None,
    ) -> Dict[str, Any]:
        if step_delay_ms is not None:
            self.step_delay_ms = max(0, min(1000, int(step_delay_ms)))
            self.config.web.step_delay_ms = self.step_delay_ms
        if replacement_policy:
            self.config.memory.replacement_policy = replacement_policy.upper()
        if layer_pool_frames is not None:
            self.config.memory.layer_pool_frames = int(layer_pool_frames)
        if pin_embedding_page is not None:
            self.config.memory.pin_embedding_page = bool(pin_embedding_page)

        # Apply pool reconfiguration safely if no process is actively mid-layer
        busy = any(p.state in (ProcessState.RUNNING, ProcessState.WAITING) for p in self._pcbs.values())
        if not busy:
            self.frame_pool.reconfigure(
                num_frames=layer_pool_frames,
                replacement_policy=replacement_policy,
                pin_embedding_page=pin_embedding_page,
            )
        else:
            if replacement_policy:
                self.frame_pool.replacement_policy = replacement_policy.upper()

        snap = self.snapshot_state()
        self.event_bus.publish("POLICY_UPDATED", snap["config"])
        return snap["config"]

    def _build_upcoming_page_sequence(self, current_page: int, remaining_tokens: int) -> List[int]:
        """Provides deterministic future page sequence for Belady's OPTIMAL policy."""
        total_pages = self.manifest.total_pages
        seq = list(range(current_page + 1, total_pages))
        if remaining_tokens > 1:
            seq.extend(range(0, total_pages))
        return seq

    def _execute_page_step(
        self,
        pcb: PCB,
        page_id: int,
        upcoming_pages: List[int],
    ):
        """Acquires page (handling Page Hit or Page Fault) and updates PCB accounting."""
        # Check if resident before acquiring so PCB reflects WAITING during disk fault
        pte = self.frame_pool.page_table.get(page_id)
        if not pte.valid:
            self._set_pcb_state(pcb, ProcessState.WAITING, f"Page Fault on Page {page_id}")

        frame, is_hit, access_ms, bytes_read = self.frame_pool.acquire_page_for_cpu(
            page_id, upcoming_pages=upcoming_pages
        )
        if is_hit:
            pcb.page_hits += 1
            self.telemetry.record_page_hit(access_ms)
        else:
            pcb.page_faults += 1
            pcb.total_io_wait_ms += access_ms
            self.telemetry.record_page_fault(access_ms, bytes_read)

        self._set_pcb_state(pcb, ProcessState.RUNNING, f"Executing Page {page_id} in Frame {frame.frame_id}")
        return frame

    def execute_pcb(self, pcb: PCB) -> PCB:
        """Executes full paged Prefill + Decode lifecycle for a single PCB."""
        num_layers = self.manifest.num_hidden_layers
        total_pages = self.manifest.total_pages
        head_page_id = num_layers + 1

        now = self.telemetry.now_ms()
        pcb.start_time_ms = now
        pcb.total_waiting_time_ms = max(0.0, now - pcb.arrival_time_ms)

        kv_caches: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [
            None for _ in range(num_layers)
        ]

        try:
            current_tokens = torch.tensor([pcb.input_ids], dtype=torch.long)
            seq_offset = 0

            for step_idx in range(pcb.max_new_tokens):
                if pcb.aborted or self._stop_flag.is_set():
                    pcb.aborted = True
                    break

                pcb.phase = "PREFILL" if step_idx == 0 else "DECODE"
                rem_tokens = pcb.max_new_tokens - step_idx
                q_len = current_tokens.shape[1]
                position_ids = torch.arange(
                    seq_offset, seq_offset + q_len, dtype=torch.long
                ).unsqueeze(0)

                # --- PAGE 0: EMBED_TOKENS ---
                pcb.current_layer_pc = 0
                upcoming = self._build_upcoming_page_sequence(0, rem_tokens)
                frame = self._execute_page_step(pcb, 0, upcoming)
                t_c0 = time.perf_counter()
                hidden_states = self.runner.run_embed(current_tokens, frame.tensors)
                comp_ms = (time.perf_counter() - t_c0) * 1000.0
                pcb.total_cpu_time_ms += comp_ms
                self.telemetry.record_compute(comp_ms)
                self.frame_pool.release_cpu_frame(frame.frame_id)
                if self.step_delay_ms > 0:
                    time.sleep(self.step_delay_ms / 1000.0)

                # --- PAGES 1 .. L: DECODER LAYERS ---
                for layer_idx in range(num_layers):
                    if pcb.aborted or self._stop_flag.is_set():
                        pcb.aborted = True
                        break
                    page_id = layer_idx + 1
                    pcb.current_layer_pc = page_id
                    upcoming = self._build_upcoming_page_sequence(page_id, rem_tokens)
                    frame = self._execute_page_step(pcb, page_id, upcoming)

                    t_c0 = time.perf_counter()
                    hidden_states, new_kv = self.runner.run_decoder_layer(
                        layer_idx=layer_idx,
                        hidden_states=hidden_states,
                        position_ids=position_ids,
                        tensors=frame.tensors,
                        past_kv=kv_caches[layer_idx],
                    )
                    kv_caches[layer_idx] = new_kv
                    comp_ms = (time.perf_counter() - t_c0) * 1000.0
                    pcb.total_cpu_time_ms += comp_ms
                    self.telemetry.record_compute(comp_ms)
                    self.frame_pool.release_cpu_frame(frame.frame_id)

                    if self.step_delay_ms > 0:
                        time.sleep(self.step_delay_ms / 1000.0)

                if pcb.aborted:
                    break

                # --- PAGE L + 1: FINAL NORM + LM_HEAD ---
                pcb.current_layer_pc = head_page_id
                upcoming = self._build_upcoming_page_sequence(head_page_id, rem_tokens)
                frame = self._execute_page_step(pcb, head_page_id, upcoming)
                t_c0 = time.perf_counter()
                logits = self.runner.run_norm_and_head(
                    hidden_states, frame.tensors, last_token_only=True
                )
                if pcb.temperature <= 1e-5:
                    next_token_id = int(torch.argmax(logits[0, -1, :]).item())
                else:
                    probs = torch.softmax(logits[0, -1, :] / pcb.temperature, dim=-1)
                    next_token_id = int(torch.multinomial(probs, num_samples=1).item())
                comp_ms = (time.perf_counter() - t_c0) * 1000.0
                pcb.total_cpu_time_ms += comp_ms
                self.telemetry.record_compute(comp_ms)
                self.frame_pool.release_cpu_frame(frame.frame_id)

                pcb.generated_ids.append(next_token_id)
                pcb.output_text = self.tokenizer.decode(
                    pcb.generated_ids, skip_special_tokens=True
                )
                self.telemetry.record_token()

                self.event_bus.publish(
                    "TOKEN_EMIT",
                    {
                        "pid": pcb.pid,
                        "token_id": next_token_id,
                        "generated_tokens": len(pcb.generated_ids),
                        "output_text": pcb.output_text,
                        "rss_mb": round(self.telemetry.current_rss_mb(), 2),
                    },
                )

                if next_token_id in self._eos_ids:
                    break

                seq_offset += q_len
                current_tokens = torch.tensor([[next_token_id]], dtype=torch.long)

        except Exception as exc:
            pcb.error_message = str(exc)
            self.event_bus.publish(
                "PCB_ERROR", {"pid": pcb.pid, "error": pcb.error_message}
            )
        finally:
            kv_caches.clear()
            pcb.completion_time_ms = self.telemetry.now_ms()
            reason = "Aborted" if pcb.aborted else ("Error" if pcb.error_message else "Completed")
            self._set_pcb_state(pcb, ProcessState.TERMINATED, reason)
            self.event_bus.publish("METRICS_SNAPSHOT", self.snapshot_state()["metrics"])

        return pcb

    def run_all_pending(self) -> List[PCB]:
        """Synchronously drains all READY PCBs in queue order (CLI batch mode)."""
        completed: List[PCB] = []
        while True:
            with self._pcb_lock:
                if not self._ready_queue:
                    break
                pid = self._ready_queue.popleft()
                pcb = self._pcbs[pid]
            if pcb.aborted:
                pcb.completion_time_ms = self.telemetry.now_ms()
                self._set_pcb_state(pcb, ProcessState.TERMINATED, "Aborted before start")
                completed.append(pcb)
                continue
            self.execute_pcb(pcb)
            completed.append(pcb)
        return completed

    def start_background_worker(self) -> None:
        """Starts daemon scheduler loop for the live `localhost` Web Dashboard."""
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return
        self._stop_flag.clear()
        self._worker_thread = threading.Thread(
            target=self._background_loop, name="pagerlm-kernel-worker", daemon=True
        )
        self._worker_thread.start()

    def stop_background_worker(self) -> None:
        self._stop_flag.set()
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=2.0)

    def _background_loop(self) -> None:
        while not self._stop_flag.is_set():
            pid: Optional[int] = None
            with self._pcb_lock:
                if self._ready_queue:
                    pid = self._ready_queue.popleft()
            if pid is None:
                time.sleep(0.05)
                continue
            pcb = self._pcbs[pid]
            if pcb.aborted:
                pcb.completion_time_ms = self.telemetry.now_ms()
                self._set_pcb_state(pcb, ProcessState.TERMINATED, "Aborted in queue")
                continue
            self.execute_pcb(pcb)
            # Re-apply any pending frame-count updates requested while busy
            self.frame_pool.reconfigure(
                num_frames=self.config.memory.layer_pool_frames,
                replacement_policy=self.config.memory.replacement_policy,
                pin_embedding_page=self.config.memory.pin_embedding_page,
            )

    def snapshot_state(self) -> Dict[str, Any]:
        with self._pcb_lock:
            pcb_list = list(self._pcbs.values())
        return {
            "model": {
                "model_id": self.manifest.model_id_or_path,
                "architecture": self.manifest.architecture,
                "num_layers": self.manifest.num_hidden_layers,
                "total_pages": self.manifest.total_pages,
                "total_model_mb": self.manifest.total_model_mb,
                "vocab_size": self.manifest.vocab_size,
                "tie_word_embeddings": self.manifest.tie_word_embeddings,
            },
            "config": {
                "profile": self.config.system.profile,
                "layer_pool_frames": self.frame_pool.num_frames,
                "ram_budget_mb": self.config.memory.ram_budget_mb,
                "replacement_policy": self.frame_pool.replacement_policy,
                "pin_embedding_page": self.frame_pool.pin_embedding_page,
                "scheduler_policy": self.config.scheduler.policy,
                "step_delay_ms": self.step_delay_ms,
            },
            "metrics": self.telemetry.snapshot_metrics(pcb_list),
            "frames": self.frame_pool.snapshot_frames(),
            "page_table": self.frame_pool.page_table.to_list(),
            "processes": [p.to_summary_dict() for p in sorted(pcb_list, key=lambda x: x.pid, reverse=True)],
            "recent_events": self.event_bus.recent_events(60),
        }
