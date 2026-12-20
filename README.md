# PagerLM-OS

Modern Large Language Model (LLM) inference is computationally costly and typically depends on expensive, high-VRAM GPUs that not everyone has access to. **PagerLM-OS** enables local LLM inference on everyday GPU-less machines by loading models into standard system RAM under a custom user-space Operating System kernel—applying **demand paging**, **bounded physical frame pools**, **page replacement policies** (`FIFO`, `LRU`, `CLOCK`, Belady's `OPTIMAL`), **`I/O Interlock` pinning**, and **five-state Process Control Blocks (PCBs)** to keep memory usage strictly bounded and accelerate token generation.

![PagerLM-OS Localhost Web Inspector](screencapture.png)
*Live Localhost Web Inspector showing the bounded Physical RAM Frame Pool, 34-page Virtual Address Space strip, Virtual Memory Page Table, PCB Queue, and Real-Time Kernel Trap & Paging Event Log.*

---

## Features

- **Zero-Full-Load VFS Storage:** Parses only the 8-byte header and JSON tensor index of `.safetensors` shards (`vfs_manifest.json`) and loads layers on demand via direct offset-ordered `seek` + `read` (avoiding OS `mmap` working-set bloat).
- **Bounded Physical Frame Pool:** Caps resident Transformer layer frames to $M \in \{1 \dots N\}$ with pluggable victim selection (`FIFO`, `LRU`, `CLOCK`, `OPTIMAL`) and `Page 0` embedding pinning (`I/O Interlock`) with zero-copy tied `lm_head` sharing.
- **Pure-PyTorch Single-Layer Execution:** Runs `Llama`, `SmolLM2`, and `Qwen2` architectures layer-by-layer on CPU with chunked `fp32` projections and `fp16` KV-caches, achieving **100% exact greedy token parity** with HuggingFace `fp32`.
- **Five-State PCB Process Manager:** Tracks prompts through `NEW → READY → RUNNING → WAITING → TERMINATED` with cancellation support and structured telemetry (`metrics.json`, `results.json`, `trace_gantt.csv`).
- **Live Localhost Web Inspector:** Real-time `FastAPI` + WebSocket dashboard (`http://127.0.0.1:8000`) visualizing Frame Pool slots, Page Table entries, Effective Access Time (EAT), RSS, policy switching, and slow-motion step inspection.

---

## Requirements

- **Python:** `3.10` or higher (tested on Python `3.11.9`)
- **OS:** Windows 10/11, Linux, or macOS (CPU-only; no GPU required)
- **Hardware:** Dual-core CPU or better, `>= 2 GB` free RAM (`~500 MB` peak working set at $M=2$ pinned frames for `SmolLM2-360M-Instruct`), `>= 1.5 GB` free SSD space for model cache
- **Core Python Dependencies** (installed automatically via `pyproject.toml`):
  - `torch>=2.1.0` (CPU wheel recommended on GPU-less machines)
  - `safetensors>=0.4.2`, `transformers>=4.40.0`, `huggingface-hub>=0.22.0`
  - `fastapi>=0.110.0`, `uvicorn>=0.29.0`, `websockets>=12.0`
  - `psutil>=5.9.0`, `pyyaml>=6.0.1`, `rich>=13.7.0`
  - Optional dev/test: `pytest>=8.0.0`, `httpx>=0.27.0`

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

### 1. Download & Index the Model (VFS Manifest)
Downloads `HuggingFaceTB/SmolLM2-360M-Instruct` (~690 MB) into `./model_store` and builds the page manifest without loading weights into RAM:
```bash
pagerlm init-model --config sysgen.yaml
```

### 2. Launch the Live Web Inspector Dashboard
```bash
pagerlm serve --config sysgen.yaml --port 8000
```
Open **http://127.0.0.1:8000** in your browser to submit prompts, switch replacement policies (`FIFO`, `LRU`, `CLOCK`, `OPTIMAL`), adjust physical RAM frames ($M$), toggle `Page 0` pinning, and inspect page faults in real time. Press `Ctrl+C` in the terminal to stop the server.

### 3. Run a Batch Workload from CLI
```bash
pagerlm run --config sysgen.yaml --workload workloads/single_prompt.jsonl --out-dir ./runs/demo
```
Optionally override frame count directly:
```bash
pagerlm run --config sysgen.yaml --frames 8 --workload workloads/single_prompt.jsonl --out-dir ./runs/m8
```

### 4. Run Automated Tests
Verifies 100% greedy token parity against HuggingFace `LlamaForCausalLM` and `Qwen2ForCausalLM` plus Web Inspector API/WebSocket streaming:
```bash
pytest -v
```

### 5. Reproduce Benchmarks
Writes policy simulation and isolated-subprocess benchmark results to `./runs/report/`:
```bash
python experiments/report_benchmarks.py
```

---

## Configuration (`sysgen.yaml`)

Key kernel parameters in `sysgen.yaml`:

| Section | Key | Default | Description |
| :--- | :--- | :--- | :--- |
| `system` | `model_id_or_path` | `HuggingFaceTB/SmolLM2-360M-Instruct` | HuggingFace model ID or local `.safetensors` folder |
| `system` | `compute_threads` | `2` | PyTorch CPU thread count |
| `memory` | `layer_pool_frames` | `2` | Number of resident physical RAM frames ($M$) |
| `memory` | `replacement_policy` | `FIFO` | Page replacement policy: `FIFO`, `LRU`, `CLOCK`, or `OPTIMAL` |
| `memory` | `pin_embedding_page` | `false` | Pin `Page 0` in RAM (`I/O Interlock`) when $M \ge 2$ |
| `web` | `host` / `port` | `127.0.0.1` / `8000` | Bind address for the Web Inspector |

---

## Benchmark Highlights

Measured on `HuggingFaceTB/SmolLM2-360M-Instruct` (690.12 MB on disk, 34 virtual pages, 16 generated tokens) in isolated subprocesses on an Intel Core i5-6200U (2C/4T, CPU-only):

| Configuration | Frames ($M$) | Pin `Page 0` | Total Time | Peak Working Set | Faults / 544 | Disk Read | `fp32` Parity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| HuggingFace Full Load (`fp32`) | — | — | 7.81 s | 1,736.01 MB | — | — | 16/16 |
| HuggingFace Full Load (`bf16`) | — | — | 7.28 s | 1,042.46 MB | — | — | 6/16 |
| PagerLM-OS (`FIFO`) | 2 | Yes | 15.98 s | **485.82 MB** (-72.0%) | 529 | 9,691.9 MB | **16/16** |
| PagerLM-OS (`OPTIMAL`) | 16 | Yes | 11.81 s | 715.38 MB | 305 | 5,753.6 MB | **16/16** |
| PagerLM-OS (`OPTIMAL`) | 34 | Yes | **5.86 s** | 1,039.41 MB | 34 | **690.1 MB** | **16/16** |

---

## Project Structure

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
└── Report.pdf                   # Compiled technical report
```