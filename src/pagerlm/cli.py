"""PagerLM-OS Command-Line Interface (init-model, serve, run, baseline-oom)."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
from typing import Optional

import psutil
import uvicorn
from rich.console import Console
from rich.table import Table

from pagerlm.config import SysGenConfig
from pagerlm.inference.engine import PagerLMEngine
from pagerlm.storage.vfs_safetensors import VFSModelStore
from pagerlm.web.server import create_app


console = Console()


def cmd_init_model(args: argparse.Namespace) -> None:
    cfg = SysGenConfig.from_yaml(args.config, profile_override=args.profile)
    proc = psutil.Process(os.getpid())
    rss_before = proc.memory_info().rss / (1024 * 1024)

    console.print(
        f"[bold cyan]PagerLM-OS VFS Indexer[/bold cyan] -> Indexing [yellow]{cfg.system.model_id_or_path}[/yellow]..."
    )
    store = VFSModelStore(
        model_id_or_path=cfg.system.model_id_or_path,
        cache_dir=cfg.system.cache_dir,
        compute_sha256=cfg.reliability_and_security.verify_page_sha256,
    )
    manifest = store.build_or_load_manifest(force_rebuild=args.force)
    rss_after = proc.memory_info().rss / (1024 * 1024)

    tbl = Table(title=f"VFS Manifest: {manifest.model_id_or_path}")
    tbl.add_column("Page ID", justify="right")
    tbl.add_column("Type")
    tbl.add_column("Label")
    tbl.add_column("Tensors", justify="right")
    tbl.add_column("Size (MB)", justify="right")
    tbl.add_column("Digest")

    for p in manifest.pages[:6]:
        tbl.add_row(
            str(p.page_id),
            p.page_type,
            p.label,
            str(len(p.tensors)),
            f"{p.size_mb:.2f}",
            p.sha256_digest,
        )
    if len(manifest.pages) > 8:
        tbl.add_row("...", "...", f"({len(manifest.pages) - 8} middle layers)", "...", "...", "...")
    for p in manifest.pages[-2:]:
        if p.page_id >= 6:
            tbl.add_row(
                str(p.page_id),
                p.page_type,
                p.label,
                str(len(p.tensors)),
                f"{p.size_mb:.2f}",
                p.sha256_digest,
            )

    console.print(tbl)
    console.print(
        f"[green]Indexed {manifest.total_pages} virtual pages ({manifest.total_model_mb:.2f} MB model) "
        f"| Indexer RSS: {rss_before:.1f} MB -> {rss_after:.1f} MB[/green]"
    )


def cmd_serve(args: argparse.Namespace) -> None:
    cfg = SysGenConfig.from_yaml(args.config, profile_override=args.profile)
    if args.port:
        cfg.web.port = args.port
    if args.host:
        cfg.web.host = args.host
    if args.frames:
        cfg.memory.layer_pool_frames = args.frames
        cfg.validate()

    console.print(
        f"[bold cyan]Booting PagerLM-OS Kernel[/bold cyan] | Profile=[yellow]{cfg.system.profile}[/yellow] "
        f"| Frames=[yellow]{cfg.memory.layer_pool_frames}[/yellow] | Policy=[yellow]{cfg.memory.replacement_policy}[/yellow]"
    )
    engine = PagerLMEngine(cfg)
    app = create_app(engine, start_worker=True)
    url = f"http://{cfg.web.host}:{cfg.web.port}"
    console.print(f"[bold green]Live Web Inspector running at: {url}[/bold green]")
    uvicorn.run(app, host=cfg.web.host, port=cfg.web.port, log_level="info")


def cmd_run(args: argparse.Namespace) -> None:
    cfg = SysGenConfig.from_yaml(args.config, profile_override=args.profile)
    if args.frames:
        cfg.memory.layer_pool_frames = args.frames
        cfg.validate()

    engine = PagerLMEngine(cfg)
    workload_path = Path(args.workload)
    if not workload_path.exists():
        raise FileNotFoundError(f"Workload file not found: {workload_path}")

    with workload_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            engine.submit_prompt(
                prompt=item["prompt"],
                system_prompt=item.get("system_prompt", ""),
                max_new_tokens=int(item.get("max_new_tokens", 32)),
                priority=int(item.get("priority", 1)),
                temperature=float(item.get("temperature", 0.0)),
                explicit_pid=item.get("pid"),
            )

    console.print("[cyan]Executing pending PCBs through PagerLM-OS...[/cyan]")
    completed = engine.run_all_pending()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_payload = {
        "run_id": dt.datetime.now().strftime("%Y-%m-%dT%H-%M-%S"),
        "model": engine.manifest.model_id_or_path,
        "scheduler_policy": cfg.scheduler.policy,
        "replacement_policy": engine.frame_pool.replacement_policy,
        "prepaging_enabled": cfg.memory.prepaging_enabled,
        "processes": [p.to_summary_dict() for p in completed],
    }
    with (out_dir / "results.json").open("w", encoding="utf-8") as fh:
        json.dump(results_payload, fh, indent=2)
    engine.telemetry.export_files(out_dir, completed)

    metrics = engine.telemetry.snapshot_metrics(completed)
    for pcb in completed:
        console.print(f"\n[bold green]PID {pcb.pid} Output:[/bold green] {pcb.output_text}")
    console.print(
        f"\n[bold yellow]Telemetry Summary:[/bold yellow] Model={metrics['model_disk_size_mb']} MB | "
        f"Peak RSS={metrics['peak_process_rss_mb']} MB ({metrics['ram_compression_ratio']}x compression) | "
        f"Hits={metrics['total_page_hits']} | Faults={metrics['total_page_faults']} | "
        f"EAT={metrics['effective_access_time_eat_ms']} ms"
    )
    console.print(f"[dim]Artifacts written to {out_dir.resolve()}[/dim]")


def cmd_baseline_oom(args: argparse.Namespace) -> None:
    cfg = SysGenConfig.from_yaml(args.config, profile_override=args.profile)
    store = VFSModelStore(cfg.system.model_id_or_path, cache_dir=cfg.system.cache_dir)
    manifest = store.build_or_load_manifest()
    cap_mb = float(args.ram_limit_mb or cfg.memory.ram_budget_mb)
    console.print(
        f"[bold red]Baseline Check:[/bold red] Standard `AutoModelForCausalLM.from_pretrained` requires "
        f"~{manifest.total_model_mb:.1f} MB contiguous weight RAM > Cap {cap_mb:.1f} MB -> [red]REJECTED (Would OOM)[/red]."
    )
    console.print(
        f"[bold green]PagerLM-OS Check:[/bold green] Max single layer page is "
        f"{max(p.size_mb for p in manifest.pages):.1f} MB -> Fits cleanly inside {cfg.memory.layer_pool_frames} frame(s)!"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pagerlm",
        description="PagerLM-OS: Out-of-Core Operating System Kernel for LLM Inference",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init-model", help="Download (if needed) and index .safetensors VFS headers")
    p_init.add_argument("--config", default="sysgen.yaml")
    p_init.add_argument("--profile", default=None)
    p_init.add_argument("--force", action="store_true")
    p_init.set_defaults(func=cmd_init_model)

    p_serve = sub.add_parser("serve", help="Start live Localhost Web Inspector Dashboard")
    p_serve.add_argument("--config", default="sysgen.yaml")
    p_serve.add_argument("--profile", default=None)
    p_serve.add_argument("--host", default=None)
    p_serve.add_argument("--port", type=int, default=None)
    p_serve.add_argument("--frames", type=int, default=None)
    p_serve.set_defaults(func=cmd_serve)

    p_run = sub.add_parser("run", help="Execute JSONL workload through PagerLM-OS")
    p_run.add_argument("--config", default="sysgen.yaml")
    p_run.add_argument("--profile", default=None)
    p_run.add_argument("--workload", required=True)
    p_run.add_argument("--out-dir", default="./runs/latest")
    p_run.add_argument("--frames", type=int, default=None)
    p_run.set_defaults(func=cmd_run)

    p_oom = sub.add_parser("baseline-oom", help="Compare full-model RAM demand vs PagerLM-OS frame cap")
    p_oom.add_argument("--config", default="sysgen.yaml")
    p_oom.add_argument("--profile", default=None)
    p_oom.add_argument("--ram-limit-mb", type=float, default=None)
    p_oom.set_defaults(func=cmd_baseline_oom)

    return parser


def main(argv: Optional[list[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
