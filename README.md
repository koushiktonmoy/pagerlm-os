<div align="center">

# PagerLM-OS

**Out-of-Core LLM Inference on GPU-Less Hardware Using Classical Operating Systems Principles**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch CPU](https://img.shields.io/badge/PyTorch-CPU%20Engine-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-WebSockets-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Peak RAM](https://img.shields.io/badge/Peak%20RAM---72.0%25-1B365D?style=for-the-badge)](#benchmark-highlights)
[![Disk I/O](https://img.shields.io/badge/Disk%20I%2FO-12.8x%20Lower-0F766E?style=for-the-badge)](#benchmark-highlights)
[![Parity](https://img.shields.io/badge/fp32%20Parity-100%25%20(16%2F16)-15803D?style=for-the-badge)](#benchmark-highlights)

[Overview](#overview) • [Video Demo](#video-demo) • [Architecture](#system-architecture) • [Skills Highlighted](#skills--engineering-highlights) • [Benchmarks](#benchmark-highlights) • [Quick Start](#installation) • [Technical Report](Report.pdf)

</div>

---

## Overview

Modern Large Language Model (LLM) inference is computationally costly and typically depends on expensive, high-VRAM GPUs that not everyone has access to. **PagerLM-OS** makes local LLM inference practical on everyday GPU-less laptops by loading models into standard system RAM under a custom user-space Operating System kernel—applying **demand paging**, **bounded physical frame pools**, **page replacement policies** (`FIFO`, `LRU`, `CLOCK`, and Belady's `OPTIMAL`), **`I/O Interlock` pinning**, and **five-state Process Control Blocks (PCBs)** to keep memory usage strictly bounded while accelerating token generation.

| Peak Working Set RAM | Disk I/O Reduction | Exact Token Parity | Cold-Start Total Time |
| :---: | :---: | :---: | :---: |
| **485.82 MB** (`-72.0%`) | **12.8× Less SSD Read** | **16 / 16 (100%)** | **5.86 s** (`-25.0%`) |
| *vs. 1,736 MB HF `fp32` (`M=2` pinned)* | *`OPTIMAL` vs. `LRU` at `M=33`* | *vs. HF `fp32` (beats HF `bf16` 6/16)* | *vs. 7.81 s HF `fp32` (`M=34`)* |

<br>

![PagerLM-OS Live Localhost Web Inspector](screencapture.png)
*Live Localhost Web Inspector (`http://127.0.0.1:8000`) displaying the bounded Physical RAM Frame Pool, 34-page Virtual Address Space strip, Virtual Memory Page Table, PCB Queue, and Real-Time Kernel Trap & Paging Event Log.*

---

## Video Demo

> **2–5 Minute Walkthrough Demo**  
> <!-- Option A (Native GitHub Player): Edit this README on GitHub.com and drag-and-drop your .mp4 right below this comment. -->
> <!-- Option B (YouTube / Loom): Replace YOUR_VIDEO_URL below with your unlisted YouTube link. -->
> [![Watch the PagerLM-OS Demo](https://img.shields.io/badge/▶%20Watch%20Demo%20Video-Coming%20Soon-FF0000?style=for-the-badge&logo=youtube&logoColor=white)](#video-demo)
>
> **What the demo covers:** zero-full-load VFS boot (`~323 MB` RSS for a `690 MB` model) → live slow-motion `FIFO` demand paging at `M=2` frames → enabling `I/O Interlock` (`Page 0` pinning) & Belady's `OPTIMAL` lookahead → live EAT/fault-rate drop → `pytest` parity verification.

---

## System Architecture

Because an autoregressive Transformer with $L$ layers visits a deterministic sequence of $N = L + 2$ parameter pages per token ($\mathcal{R} = (0, 1, \dots, L, L+1)^T$), computing Layer $k$ only requires Layer $k$'s weights in RAM at that instant plus a tiny activation tensor. PagerLM-OS turns that insight into a complete user-space kernel:

```mermaid
flowchart LR
    UI["CLI & Localhost Web GUI<br/>(127.0.0.1:8000)"]
    PCB["PCB Queue<br/>5-State Lifecycle<br/>(NEW .. TERMINATED)"]
    ENG["Paged Inference Engine<br/>Token Loop & Lookahead R"]
    RUN["SingleLayerRunner<br/>Chunked fp32 CPU<br/>(RoPE / GQA / SwiGLU)"]
    BUS["Event Bus & Telemetry<br/>(EAT, RSS, JSON/CSV)"]
    VFS["VFS .safetensors Store<br/>8-Byte Header Indexer +<br/>Direct seek+read"]
    PT["Virtual Page Table (PTEs)<br/>valid, pinned, ref_bit<br/>FIFO / LRU / CLOCK / OPTIMAL"]
    POOL["Physical Frame Pool<br/>M Bounded RAM Frames<br/>(I/O Interlock)"]

    UI <--> PCB
    PCB --> ENG
    ENG <--> RUN
    ENG --> PT
    VFS -->|"Byte-Range Slice"| PT
    PT <--> POOL
    POOL <--> RUN
    RUN --> BUS
    BUS -.->|"WebSocket Live Stream"| UI
```

---

## Skills & Engineering Highlights

| Domain | What Was Engineered in PagerLM-OS |
| :--- | :--- |
| **OS Virtual Memory & Kernel Design** | Built a user-space `PageTable`, bounded `M`-frame `PhysicalFramePool`, five-state `PCB` process manager (`NEW → READY → RUNNING → WAITING → TERMINATED`), and pluggable replacement policies (`FIFO`, `LRU`, `CLOCK`, and deterministic $O(M)$ **Belady's `OPTIMAL`**). |
| **Low-Level Systems Profiling & Debugging** | Diagnosed hidden **Windows `MapViewOfFile` (`mmap`) working-set bloat** (`643.6 MB` at `M=2`), replaced `safetensors.safe_open()` with offset-sorted binary `seek+read` into private `bytearray` buffers + zero-copy `torch.frombuffer().view()`, and added `Page 0` **`I/O Interlock` pinning** with zero-copy tied `lm_head` sharing (`-21.7%` peak RAM, `-2,790 MB` disk reads). |
| **LLM Inference Internals (Pure PyTorch)** | Implemented a standalone layer-by-layer Transformer executor (`SingleLayerRunner`) supporting `Llama`, `SmolLM2`, and `Qwen2` (RMSNorm, RoPE, Grouped-Query Attention, SwiGLU, `fp16` KV-cache) with **4096-row chunked `fp32` projections** capping temporary upcast heap to `<30 MB` on AVX2 CPUs without AVX-512 `bf16`. |
| **Real-Time Observability & Testing** | Built a zero-build `FastAPI` + WebSocket live inspector (`<15 MB` overhead) with live policy/frame switching, slow-motion swap inspection (`0–350 ms`), deferred process `Kill`, automated `pytest` exact-parity verification, and an isolated-subprocess benchmark harness. |

---

## Benchmark Highlights

Measured on `HuggingFaceTB/SmolLM2-360M-Instruct` (`690.12 MB` `bf16` on disk, `34` virtual pages, `16` generated tokens) in fresh isolated subprocesses on an **Intel Core i5-6200U (2C/4T, CPU-only, 15.87 GB RAM)**. Full STAR engineering analysis and charts are available in **[Report.pdf](Report.pdf)**.

| System / Policy | Frames (`M`) | Pin `Page 0` | Total Time | Peak Working Set | Faults / 544 | EAT (ms) | Disk Read | `fp32` Parity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| HuggingFace Full Load (`fp32`) | — | — | 7.81 s | 1,736.01 MB | — | — | — | 16/16 |
| HuggingFace Full Load (`bf16`) | — | — | 7.28 s | 1,042.46 MB | — | — | — | 6/16 |
| PagerLM-OS (`FIFO`) | 1 | No | 18.29 s | 530.64 MB | 544 | 21.47 | 12,481.9 MB | **16/16** |
| PagerLM-OS (`FIFO`) | 2 | Yes | 15.98 s | **485.82 MB** (`-72.0%`) | 529 | 17.43 | 9,691.9 MB | **16/16** |
| PagerLM-OS (`OPTIMAL`) | 16 | Yes | 11.81 s | 715.38 MB | 305 | 10.55 | 5,753.6 MB | **16/16** |
| PagerLM-OS (`OPTIMAL`) | 34 | Yes | **5.86 s** | 1,039.41 MB | 34 | **1.27** | **690.1 MB** | **16/16** |

> **Key Finding:** Classical `FIFO`/`LRU`/`CLOCK` hit a cyclic-scan thrashing cliff (`p = 1.000`, `780 MB/token`) for every `M <= 33`. Exploiting the Transformer's deterministic layer sequence with **Belady's `OPTIMAL`** turns every extra RAM frame into immediate page hits—cutting SSD I/O by up to **12.8×** (`61` vs. `780 MB/token` at `M=33`) at identical RAM.

---

## Requirements

- **Python:** `3.10` or higher (tested on Python `3.11.9`)
- **OS:** Windows 10/11, Linux, or macOS (CPU-only; no GPU required)
- **Hardware:** Dual-core CPU or better, `>= 2 GB` free RAM (`~486 MB` peak working set at `M=2` pinned frames for `SmolLM2-360M-Instruct`), `>= 1.5 GB` free SSD space
- **Core Dependencies** (installed automatically via `pyproject.toml`):
  `torch>=2.1.0`, `safetensors>=0.4.2`, `transformers>=4.40.0`, `huggingface-hub>=0.22.0`, `fastapi>=0.110.0`, `uvicorn>=0.29.0`, `websockets>=12.0`, `psutil>=5.9.0`, `pyyaml>=6.0.1`, `rich>=13.7.0` *(dev: `pytest>=8.0.0`, `httpx>=0.27.0`)*

---

## Installation

### 1. Clone the repository
```bash
git clone https://github.com/koushiktonmoy/pagerlm-os.git
cd pagerlm-os
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Windows (Git Bash):**
```bash
python -m venv .venv
source .venv/Scripts/activate
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install PyTorch (CPU) and PagerLM-OS
```bash
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

*(If you already have PyTorch installed or prefer the default PyPI wheel, you can skip the second command and run `pip install -e ".[dev]"` directly.)*

---

## Quick Start

### 1. Download & Index the Model (Zero-Full-Load VFS Manifest)
Downloads `HuggingFaceTB/SmolLM2-360M-Instruct` (~690 MB) into `./model_store` and indexes all 34 virtual pages without loading model weights into RAM:
```bash
pagerlm init-model --config sysgen.yaml
```

### 2. Launch the Live Web Inspector Dashboard
```bash
pagerlm serve --config sysgen.yaml --port 8000
```
Open **http://127.0.0.1:8000** in your browser to submit prompts, switch replacement policies (`FIFO`, `LRU`, `CLOCK`, `OPTIMAL`), adjust physical RAM frames (`M`), toggle `Page 0` pinning, and watch page faults in slow motion. Press `Ctrl+C` in the terminal to stop.

### 3. Run a Batch Workload from CLI
```bash
pagerlm run --config sysgen.yaml --workload workloads/single_prompt.jsonl --out-dir ./runs/demo
```
Optionally override the physical frame count directly:
```bash
pagerlm run --config sysgen.yaml --frames 8 --workload workloads/single_prompt.jsonl --out-dir ./runs/m8
```

### 4. Run Automated Parity & WebSocket Tests
```bash
pytest -v
```

### 5. Reproduce Benchmarks
Writes policy simulation (`simulation.json`) and isolated-subprocess timings (`timed.json`) to `./runs/report/`:
```bash
python experiments/report_benchmarks.py
```

---

<details>
<summary><strong>Configuration Reference (<code>sysgen.yaml</code>)</strong></summary>

| Section | Key | Default | Description |
| :--- | :--- | :--- | :--- |
| `system` | `model_id_or_path` | `HuggingFaceTB/SmolLM2-360M-Instruct` | HuggingFace model ID or local `.safetensors` folder |
| `system` | `compute_threads` | `2` | PyTorch CPU thread count |
| `memory` | `layer_pool_frames` | `2` | Number of resident physical RAM frames (`M`) |
| `memory` | `replacement_policy` | `FIFO` | Victim policy: `FIFO`, `LRU`, `CLOCK`, or `OPTIMAL` |
| `memory` | `pin_embedding_page` | `false` | Pin `Page 0` in RAM (`I/O Interlock`) when `M >= 2` |
| `web` | `host` / `port` | `127.0.0.1` / `8000` | Bind address for the Web Inspector |

</details>

<details>
<summary><strong>Project Structure</strong></summary>

```text
pagerlm-os/
├── src/pagerlm/
│   ├── cli.py                   # CLI entrypoint (init-model, serve, run, baseline-oom)
│   ├── config.py                # SYSGEN YAML configuration loader
│   ├── kernel/                  # Five-state PCB manager & telemetry exporter
│   ├── storage/                 # Zero-full-load .safetensors VFS indexer & reader
│   ├── memory/                  # Page Table, PhysicalFramePool, FIFO/LRU/CLOCK/OPTIMAL
│   ├── inference/               # SingleLayerRunner & paged autoregressive engine
│   └── web/                     # FastAPI + WebSocket backend & live UI inspector
├── tests/                       # Pytest parity & Web Inspector test suite
├── experiments/                 # Reproducible simulation & isolated benchmark harness
├── workloads/                   # Sample JSONL prompt workloads
├── runs/                        # Recorded benchmark metrics & traces
├── sysgen.yaml                  # Default kernel configuration
├── pyproject.toml               # Package metadata & dependencies
├── screencapture.png            # Live Web Inspector UI screenshot
└── Report.pdf                   # Compiled STAR-format technical report
```

</details>
