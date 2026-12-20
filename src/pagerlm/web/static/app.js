(() => {
  let state = null;
  let activeIoPage = null;
  let activeCpuPage = null;

  const wsDot = document.getElementById("ws-dot");
  const modelSubtitle = document.getElementById("model-subtitle");
  const kpiRss = document.getElementById("kpi-rss");
  const kpiCompression = document.getElementById("kpi-compression");
  const kpiHitsFaults = document.getElementById("kpi-hits-faults");
  const kpiFaultRate = document.getElementById("kpi-fault-rate");
  const kpiEat = document.getElementById("kpi-eat");
  const kpiDiskRead = document.getElementById("kpi-disk-read");
  const kpiTps = document.getElementById("kpi-tps");
  const kpiTokens = document.getElementById("kpi-tokens");

  const framesContainer = document.getElementById("frames-container");
  const layerStrip = document.getElementById("layer-strip");
  const pagesCount = document.getElementById("pages-count");
  const pcbContainer = document.getElementById("pcb-container");
  const pageTableBody = document.getElementById("page-table-body");
  const eventLog = document.getElementById("event-log");

  const framesSelect = document.getElementById("frames-select");
  const policySelect = document.getElementById("policy-select");
  const pinEmbedToggle = document.getElementById("pin-embed-toggle");
  const delaySlider = document.getElementById("delay-slider");
  const delayLabel = document.getElementById("delay-label");

  function appendLog(cls, text) {
    const line = document.createElement("div");
    line.className = cls;
    const now = new Date().toLocaleTimeString();
    line.textContent = `[${now}] ${text}`;
    eventLog.prepend(line);
    while (eventLog.children.length > 140) {
      eventLog.removeChild(eventLog.lastChild);
    }
  }

  function renderMetrics(metrics, model) {
    if (!metrics) return;
    const modelMb = model ? model.total_model_mb : metrics.model_disk_size_mb;
    kpiRss.textContent = `${metrics.current_process_rss_mb ?? metrics.peak_process_rss_mb} / ${modelMb} MB`;
    kpiCompression.textContent = `Peak RSS: ${metrics.peak_process_rss_mb} MB (${metrics.ram_compression_ratio}x smaller)`;
    kpiHitsFaults.textContent = `${metrics.total_page_hits} / ${metrics.total_page_faults}`;
    kpiFaultRate.textContent = `Fault Rate p = ${metrics.page_fault_rate_p}`;
    kpiEat.textContent = `${metrics.effective_access_time_eat_ms} ms`;
    kpiDiskRead.textContent = `Disk Read: ${metrics.total_disk_bytes_read_mb} MB`;
    kpiTps.textContent = `${metrics.throughput_tokens_per_sec} tok/s`;
    kpiTokens.textContent = `Generated: ${metrics.total_tokens_generated ?? 0} tokens`;
  }

  function renderFramesAndStrip() {
    if (!state) return;
    framesContainer.innerHTML = "";
    const residentMap = new Map();
    activeCpuPage = null;
    activeIoPage = null;

    for (const f of state.frames) {
      if (f.page_id !== null && f.page_id !== undefined) {
        residentMap.set(f.page_id, f);
        if (f.status === "CPU_ACTIVE") activeCpuPage = f.page_id;
        if (f.status === "IO_LOADING") activeIoPage = f.page_id;
      }
      const card = document.createElement("div");
      card.className = `frame-card status-${f.status}`;
      card.innerHTML = `
        <div class="frame-top">
          <span>Frame #${f.frame_id}</span>
          <span>${f.status}</span>
        </div>
        <div class="frame-page">${f.page_label || "Empty Frame"}</div>
        <div class="frame-meta">${f.size_mb} MB | Last I/O: ${f.last_io_ms} ms</div>
      `;
      framesContainer.appendChild(card);
    }

    pagesCount.textContent = state.page_table.length;
    layerStrip.innerHTML = "";
    for (const pte of state.page_table) {
      const pill = document.createElement("span");
      let cls = "layer-pill";
      const rf = residentMap.get(pte.page_id);
      if (activeCpuPage === pte.page_id) cls += " cpu";
      else if (activeIoPage === pte.page_id) cls += " io";
      else if (pte.pinned || (rf && rf.pinned)) cls += " pinned";
      else if (pte.valid || rf) cls += " resident";

      let shortTag = `L${pte.page_id - 1}`;
      if (pte.page_id === 0) shortTag = "EMB";
      else if (pte.page_id === state.page_table.length - 1) shortTag = "HEAD";
      pill.className = cls;
      pill.title = `${pte.label} (${pte.size_mb} MB)`;
      pill.textContent = shortTag;
      layerStrip.appendChild(pill);
    }
  }

  function renderPageTable() {
    if (!state || !state.page_table) return;
    pageTableBody.innerHTML = "";
    for (const p of state.page_table) {
      const tr = document.createElement("tr");
      if (p.valid) tr.className = "row-valid";
      tr.innerHTML = `
        <td>${p.page_id}</td>
        <td>${p.label}</td>
        <td>${p.frame_id !== null && p.frame_id !== undefined ? "#" + p.frame_id : "-"}</td>
        <td>${p.valid ? "1 (RAM)" : "0 (SSD)"}</td>
        <td>${p.pinned ? "PIN" : "-"}</td>
        <td>${p.ref_bit}</td>
        <td>${p.access_count}</td>
        <td>${p.size_mb} MB</td>
        <td><code>${(p.sha256_digest || "").slice(0, 8)}</code></td>
      `;
      pageTableBody.appendChild(tr);
    }
  }

  function renderProcesses() {
    if (!state) return;
    if (!state.processes || state.processes.length === 0) {
      pcbContainer.innerHTML = `<div class="empty-hint">No processes submitted yet. Click <strong>Fork &amp; Run PCB</strong> above!</div>`;
      return;
    }
    pcbContainer.innerHTML = "";
    for (const p of state.processes) {
      const card = document.createElement("div");
      card.className = "pcb-card";
      const canAbort = p.state !== "TERMINATED";
      card.innerHTML = `
        <div class="pcb-head">
          <div>
            <strong>PID ${p.pid}</strong>
            <span class="state-pill state-${p.state}">${p.state}</span>
            <span style="color:#93a3c7;margin-left:6px;">${p.phase} | PC=Page ${p.current_layer_pc} | Tokens: ${p.generated_tokens}/${p.max_new_tokens}</span>
          </div>
          <div>
            <span style="color:#93a3c7;margin-right:8px;">Hits:${p.page_hits} Faults:${p.page_faults}</span>
            ${canAbort ? `<button class="btn-small btn-danger" data-abort="${p.pid}">Kill</button>` : ""}
          </div>
        </div>
        <div class="pcb-prompt">Prompt: ${p.prompt}</div>
        <div class="pcb-output">${p.output_text || (p.error_message ? "ERROR: " + p.error_message : "...")}</div>
      `;
      pcbContainer.appendChild(card);
    }

    pcbContainer.querySelectorAll("[data-abort]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const pid = btn.getAttribute("data-abort");
        await fetch(`/api/abort/${pid}`, { method: "POST" });
      });
    });
  }

  function syncControlsFromConfig(cfg) {
    if (!cfg) return;
    if ([...framesSelect.options].some((o) => Number(o.value) === cfg.layer_pool_frames)) {
      framesSelect.value = String(cfg.layer_pool_frames);
    }
    policySelect.value = cfg.replacement_policy;
    pinEmbedToggle.checked = Boolean(cfg.pin_embedding_page);
    delaySlider.value = String(cfg.step_delay_ms || 0);
    delayLabel.textContent = `${cfg.step_delay_ms || 0} ms`;
  }

  async function refreshFullState() {
    const res = await fetch("/api/state");
    state = await res.json();
    modelSubtitle.textContent = `${state.model.model_id} (${state.model.architecture} | ${state.model.num_layers} layers | ${state.model.total_pages} VFS pages | ${state.model.total_model_mb} MB on disk)`;
    syncControlsFromConfig(state.config);
    renderMetrics(state.metrics, state.model);
    renderFramesAndStrip();
    renderPageTable();
    renderProcesses();
  }

  async function pushPolicyUpdate(payload) {
    await fetch("/api/policy", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    await refreshFullState();
  }

  document.getElementById("prompt-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const promptInput = document.getElementById("prompt-input");
    const maxTokens = Number(document.getElementById("max-tokens-input").value || 32);
    if (!promptInput.value.trim()) return;
    await fetch("/api/submit", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt: promptInput.value.trim(),
        max_new_tokens: maxTokens,
      }),
    });
    await refreshFullState();
  });

  framesSelect.addEventListener("change", () =>
    pushPolicyUpdate({ layer_pool_frames: Number(framesSelect.value) })
  );
  policySelect.addEventListener("change", () =>
    pushPolicyUpdate({ replacement_policy: policySelect.value })
  );
  pinEmbedToggle.addEventListener("change", () =>
    pushPolicyUpdate({ pin_embedding_page: pinEmbedToggle.checked })
  );
  delaySlider.addEventListener("input", () => {
    delayLabel.textContent = `${delaySlider.value} ms`;
  });
  delaySlider.addEventListener("change", () =>
    pushPolicyUpdate({ step_delay_ms: Number(delaySlider.value) })
  );
  document.getElementById("clear-log-btn").addEventListener("click", () => {
    eventLog.innerHTML = "";
  });

  function connectWebSocket() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws/events`);

    ws.onopen = () => {
      wsDot.classList.add("live");
      appendLog("ev-HIT", "Connected to PagerLM-OS Kernel WebSocket stream.");
    };

    ws.onclose = () => {
      wsDot.classList.remove("live");
      setTimeout(connectWebSocket, 1500);
    };

    ws.onmessage = async (ev) => {
      const msg = JSON.parse(ev.data);
      const t = msg.type;
      const d = msg.data || {};

      if (t === "INITIAL_STATE") {
        state = d;
        modelSubtitle.textContent = `${state.model.model_id} (${state.model.architecture} | ${state.model.num_layers} layers | ${state.model.total_pages} VFS pages | ${state.model.total_model_mb} MB on disk)`;
        syncControlsFromConfig(state.config);
        renderMetrics(state.metrics, state.model);
        renderFramesAndStrip();
        renderPageTable();
        renderProcesses();
        return;
      }

      if (t === "HEARTBEAT") {
        if (state) {
          state.metrics = d.metrics;
          state.frames = d.frames;
          renderMetrics(state.metrics, state.model);
          renderFramesAndStrip();
        }
        return;
      }

      if (t === "PAGE_FAULT") {
        appendLog("ev-FAULT", `TRAP PAGE_FAULT -> Page ${d.page_id} (${d.label}) -> Frame #${d.frame_id}`);
        if (state && state.frames[d.frame_id]) {
          state.frames[d.frame_id].status = "IO_LOADING";
          state.frames[d.frame_id].page_id = d.page_id;
          state.frames[d.frame_id].page_label = d.label;
          renderFramesAndStrip();
        }
      } else if (t === "FRAME_LOAD") {
        appendLog("ev-FAULT", `SSD READ DONE -> Frame #${d.frame_id} loaded Page ${d.page_id} (${d.size_mb} MB in ${d.io_ms} ms)`);
        if (state) {
          const f = state.frames[d.frame_id];
          if (f) {
            f.status = "CPU_ACTIVE";
            f.page_id = d.page_id;
            f.page_label = d.label;
            f.size_mb = d.size_mb;
            f.last_io_ms = d.io_ms;
          }
          const pte = state.page_table[d.page_id];
          if (pte) {
            pte.valid = true;
            pte.frame_id = d.frame_id;
            pte.access_count += 1;
          }
          renderFramesAndStrip();
          renderPageTable();
        }
      } else if (t === "PAGE_HIT") {
        appendLog("ev-HIT", `PAGE_HIT -> Page ${d.page_id} resident in Frame #${d.frame_id} (${d.latency_ms} ms)`);
        if (state) {
          const f = state.frames[d.frame_id];
          if (f) f.status = "CPU_ACTIVE";
          const pte = state.page_table[d.page_id];
          if (pte) pte.access_count += 1;
          renderFramesAndStrip();
        }
      } else if (t === "FRAME_EVICT") {
        appendLog("ev-EVICT", `FRAME_EVICT (${d.policy}) -> Frame #${d.frame_id} evicted Page ${d.evicted_page_id}`);
        if (state && state.page_table[d.evicted_page_id]) {
          state.page_table[d.evicted_page_id].valid = false;
          state.page_table[d.evicted_page_id].frame_id = null;
          renderPageTable();
        }
      } else if (t === "TOKEN_EMIT") {
        appendLog("ev-TOKEN", `PID ${d.pid} emitted token #${d.generated_tokens} | RSS=${d.rss_mb} MB`);
        await refreshFullState();
      } else if (t === "PCB_STATE") {
        if (d.state === "TERMINATED" || d.state === "READY") {
          appendLog("ev-STATE", `PID ${d.pid} -> ${d.state} (${d.details})`);
          await refreshFullState();
        } else if (state) {
          const proc = state.processes.find((p) => p.pid === d.pid);
          if (proc) {
            proc.state = d.state;
            proc.phase = d.phase;
            proc.current_layer_pc = d.current_layer_pc;
            renderProcesses();
          }
        }
      } else if (t === "METRICS_SNAPSHOT") {
        await refreshFullState();
      }
    };
  }

  refreshFullState().then(connectWebSocket);
})();
