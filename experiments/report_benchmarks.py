"""Reproducible benchmarks for the PagerLM-OS technical report.

Usage (from the pagerlm_os folder):
    .\\.venv\\Scripts\\python.exe experiments\\report_benchmarks.py

Produces runs/report/{simulation.json, timed.json, summary.md}.

Part A (simulation): drives the REAL PhysicalFramePool replacement code with a
stub storage layer, replaying the exact page-reference string the engine issues
(Page 0 .. L+1, once per generated token). Hit/fault/disk-byte counts are exact.

Part B (timed): runs each configuration in a fresh subprocess so that the
Windows peak working set (psutil peak_wset) is measured cleanly, and compares
against a stock HuggingFace full-model load as a baseline.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "runs" / "report"

PROMPT = "Explain what a Page Fault is in two short sentences."
SYSTEM = "You are a concise Operating Systems tutor."

SIM_FRAMES = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 33, 34]
SIM_POLICIES = ["FIFO", "LRU", "CLOCK", "OPTIMAL"]

TIMED_PAGER_CONFIGS = [
    {"frames": 1, "policy": "FIFO", "pin": 0},
    {"frames": 2, "policy": "FIFO", "pin": 0},
    {"frames": 2, "policy": "FIFO", "pin": 1},
    {"frames": 8, "policy": "OPTIMAL", "pin": 1},
    {"frames": 16, "policy": "OPTIMAL", "pin": 1},
    {"frames": 34, "policy": "OPTIMAL", "pin": 1},
]
TIMED_HF_DTYPES = ["fp32", "bf16"]


def _mb(nbytes: float) -> float:
    return round(nbytes / (1024.0 * 1024.0), 2)


def _peak_and_rss_mb() -> tuple[float, float]:
    import psutil

    mi = psutil.Process(os.getpid()).memory_info()
    peak = getattr(mi, "peak_wset", mi.rss)
    return _mb(peak), _mb(mi.rss)


# --------------------------------------------------------------------------
# Part A: exact replacement-policy simulation over the real frame pool code
# --------------------------------------------------------------------------
def run_simulation(tokens: int) -> list[dict]:
    import torch

    from pagerlm.config import SysGenConfig
    from pagerlm.memory.frame_pool import PhysicalFramePool
    from pagerlm.storage.vfs_safetensors import VFSModelStore

    cfg = SysGenConfig.from_yaml(ROOT / "sysgen.yaml")
    store = VFSModelStore(cfg.system.model_id_or_path, cache_dir=cfg.system.cache_dir)
    manifest = store.build_or_load_manifest()
    n_pages = manifest.total_pages

    class _StubStore:
        """Returns placeholder tensors but reports the true on-disk byte cost."""

        def load_page_tensors(self, page_id, shared_embed_weight=None):
            page = manifest.pages[page_id]
            nbytes = page.total_bytes
            if page.tied_lm_head_key and shared_embed_weight is None:
                nbytes += page.tied_lm_head_bytes
            key = "model.embed_tokens.weight" if page_id == 0 else "w"
            return {key: torch.zeros(1)}, nbytes, 0.0

    rows: list[dict] = []
    for pin in (False, True):
        for policy in SIM_POLICIES:
            for frames in SIM_FRAMES:
                if pin and frames < 2:
                    continue
                pool = PhysicalFramePool(
                    num_frames=frames,
                    manifest=manifest,
                    vfs_store=_StubStore(),
                    replacement_policy=policy,
                    pin_embedding_page=pin,
                )
                hits = faults = disk = 0
                for step in range(tokens):
                    remaining = tokens - step
                    for page in range(n_pages):
                        upcoming = list(range(page + 1, n_pages))
                        if remaining > 1:
                            upcoming += list(range(n_pages))
                        frame, hit, _, nbytes = pool.acquire_page_for_cpu(
                            page, upcoming_pages=upcoming
                        )
                        pool.release_cpu_frame(frame.frame_id)
                        if hit:
                            hits += 1
                        else:
                            faults += 1
                        disk += nbytes
                refs = hits + faults
                rows.append(
                    {
                        "frames": frames,
                        "policy": policy,
                        "pin_page0": pin,
                        "tokens": tokens,
                        "references": refs,
                        "hits": hits,
                        "faults": faults,
                        "fault_rate_p": round(faults / refs, 4),
                        "disk_mb": _mb(disk),
                        "disk_mb_per_token": _mb(disk / tokens),
                    }
                )
    return rows


# --------------------------------------------------------------------------
# Part B workers (each runs in its own subprocess)
# --------------------------------------------------------------------------
def worker_pager(frames: int, policy: str, pin: int, tokens: int) -> dict:
    import torch  # noqa: F401  (import cost counted in boot RSS, same as HF worker)

    from pagerlm.config import SysGenConfig
    from pagerlm.inference.engine import PagerLMEngine

    cfg = SysGenConfig.from_yaml(ROOT / "sysgen.yaml")
    cfg.memory.layer_pool_frames = frames
    cfg.memory.replacement_policy = policy
    cfg.memory.pin_embedding_page = bool(pin)
    cfg.web.step_delay_ms = 0
    cfg.validate()

    engine = PagerLMEngine(cfg)
    _, boot_rss = _peak_and_rss_mb()

    pcb = engine.submit_prompt(PROMPT, SYSTEM, max_new_tokens=tokens, temperature=0.0)
    t0 = time.perf_counter()
    engine.run_all_pending()
    wall = time.perf_counter() - t0
    peak, final_rss = _peak_and_rss_mb()
    m = engine.telemetry.snapshot_metrics([pcb])
    n_gen = len(pcb.generated_ids)
    return {
        "system": "PagerLM-OS",
        "frames": frames,
        "policy": policy,
        "pin_page0": bool(pin),
        "prompt_tokens": len(pcb.input_ids),
        "generated_tokens": n_gen,
        "wall_s": round(wall, 2),
        "tokens_per_s": round(n_gen / wall, 3) if wall > 0 else 0.0,
        "boot_rss_mb": boot_rss,
        "peak_wset_mb": peak,
        "final_rss_mb": final_rss,
        "page_hits": m["total_page_hits"],
        "page_faults": m["total_page_faults"],
        "fault_rate_p": m["page_fault_rate_p"],
        "avg_fault_ms": m["avg_page_fault_service_time_ms"],
        "eat_ms": m["effective_access_time_eat_ms"],
        "disk_mb": m["total_disk_bytes_read_mb"],
        "io_wait_ms": round(pcb.total_io_wait_ms, 1),
        "cpu_ms": round(pcb.total_cpu_time_ms, 1),
        "model_disk_mb": m["model_disk_size_mb"],
        "error": pcb.error_message,
        "generated_ids": pcb.generated_ids,
        "output_text": pcb.output_text,
    }


def worker_hf(dtype_name: str, tokens: int) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from pagerlm.config import SysGenConfig
    from pagerlm.storage.vfs_safetensors import VFSModelStore

    torch.set_num_threads(2)
    cfg = SysGenConfig.from_yaml(ROOT / "sysgen.yaml")
    store = VFSModelStore(cfg.system.model_id_or_path, cache_dir=cfg.system.cache_dir)
    model_dir = store.build_or_load_manifest().resolved_dir

    tok = AutoTokenizer.from_pretrained(model_dir)
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": PROMPT},
    ]
    enc = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    ids = list(enc["input_ids"]) if (isinstance(enc, dict) or hasattr(enc, "input_ids")) else list(enc)
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    input_ids = torch.tensor([ids], dtype=torch.long)

    dt = torch.float32 if dtype_name == "fp32" else torch.bfloat16
    t_load = time.perf_counter()
    try:
        model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dt)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=dt)
    model.eval()
    load_s = time.perf_counter() - t_load
    _, boot_rss = _peak_and_rss_mb()

    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(
            input_ids,
            attention_mask=torch.ones_like(input_ids),
            max_new_tokens=tokens,
            do_sample=False,
        )
    wall = time.perf_counter() - t0
    peak, final_rss = _peak_and_rss_mb()
    new_ids = out[0, input_ids.shape[1]:].tolist()
    return {
        "system": f"HuggingFace full load ({dtype_name})",
        "dtype": dtype_name,
        "prompt_tokens": len(ids),
        "generated_tokens": len(new_ids),
        "load_s": round(load_s, 2),
        "wall_s": round(wall, 2),
        "tokens_per_s": round(len(new_ids) / wall, 3) if wall > 0 else 0.0,
        "boot_rss_mb": boot_rss,
        "peak_wset_mb": peak,
        "final_rss_mb": final_rss,
        "generated_ids": new_ids,
        "output_text": tok.decode(new_ids, skip_special_tokens=True),
    }


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------
def _spawn(args: list[str]) -> dict:
    tmp = OUT_DIR / "_worker_out.json"
    if tmp.exists():
        tmp.unlink()
    cmd = [sys.executable, str(Path(__file__).resolve())] + args + ["--out", str(tmp)]
    print("  >", " ".join(args), flush=True)
    subprocess.run(cmd, cwd=str(ROOT), check=True)
    with tmp.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    tmp.unlink()
    return data


def _prefix_match(a: list[int], b: list[int]) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def write_summary(sim: list[dict], timed: list[dict]) -> str:
    lines = ["# PagerLM-OS report benchmarks", ""]
    lines.append("## Simulation (fault rate p, 16 tokens)")
    for pin in (False, True):
        lines.append(f"\n### pin_page0={pin}")
        lines.append("| frames | " + " | ".join(SIM_POLICIES) + " |")
        lines.append("|---|" + "---|" * len(SIM_POLICIES))
        for f in SIM_FRAMES:
            cells = []
            for pol in SIM_POLICIES:
                row = next(
                    (r for r in sim if r["frames"] == f and r["policy"] == pol and r["pin_page0"] == pin),
                    None,
                )
                cells.append("-" if row is None else f"{row['fault_rate_p']:.3f} ({row['disk_mb_per_token']:.0f} MB/tok)")
            lines.append(f"| {f} | " + " | ".join(cells) + " |")
    lines.append("\n## Timed runs")
    keys = ["system", "frames", "policy", "pin_page0", "generated_tokens", "wall_s", "tokens_per_s",
            "boot_rss_mb", "peak_wset_mb", "page_hits", "page_faults", "fault_rate_p", "avg_fault_ms",
            "eat_ms", "disk_mb", "io_wait_ms", "cpu_ms", "parity_prefix"]
    lines.append("| " + " | ".join(keys) + " |")
    lines.append("|" + "---|" * len(keys))
    for r in timed:
        lines.append("| " + " | ".join(str(r.get(k, "-")) for k in keys) + " |")
    text = "\n".join(lines) + "\n"
    (OUT_DIR / "summary.md").write_text(text, encoding="utf-8")
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", choices=["pager", "hf"], default=None)
    ap.add_argument("--frames", type=int, default=2)
    ap.add_argument("--policy", default="FIFO")
    ap.add_argument("--pin", type=int, default=0)
    ap.add_argument("--dtype", default="fp32")
    ap.add_argument("--tokens", type=int, default=16)
    ap.add_argument("--out", default=None)
    ap.add_argument("--skip-timed", action="store_true")
    args = ap.parse_args()

    os.chdir(ROOT)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    if args.worker:
        if args.worker == "pager":
            res = worker_pager(args.frames, args.policy, args.pin, args.tokens)
        else:
            res = worker_hf(args.dtype, args.tokens)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=2)
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[A] Replacement-policy simulation ...", flush=True)
    sim = run_simulation(args.tokens)
    (OUT_DIR / "simulation.json").write_text(json.dumps(sim, indent=2), encoding="utf-8")

    timed: list[dict] = []
    if not args.skip_timed:
        print("[B] Timed runs (fresh subprocess each) ...", flush=True)
        for dt in TIMED_HF_DTYPES:
            timed.append(_spawn(["--worker", "hf", "--dtype", dt, "--tokens", str(args.tokens)]))
        ref_ids = timed[0]["generated_ids"]
        for c in TIMED_PAGER_CONFIGS:
            timed.append(
                _spawn(
                    [
                        "--worker", "pager",
                        "--frames", str(c["frames"]),
                        "--policy", c["policy"],
                        "--pin", str(c["pin"]),
                        "--tokens", str(args.tokens),
                    ]
                )
            )
        for r in timed:
            r["parity_prefix"] = f"{_prefix_match(ref_ids, r['generated_ids'])}/{len(ref_ids)}"
        (OUT_DIR / "timed.json").write_text(json.dumps(timed, indent=2), encoding="utf-8")

    print(write_summary(sim, timed))


if __name__ == "__main__":
    main()
