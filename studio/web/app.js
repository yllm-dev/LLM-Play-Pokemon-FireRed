const KANTO_BADGES = ["Boulder", "Cascade", "Thunder", "Rainbow", "Soul", "Marsh", "Volcano", "Earth"];
const ACTIONS_ORDER = ["UP", "DOWN", "LEFT", "RIGHT", "A", "B", "START", "SELECT", "WAIT"];

const params = new URLSearchParams(window.location.search);
const isBroadcastMode = params.get("mode") === "broadcast";
if (isBroadcastMode) {
  document.body.classList.add("broadcast-mode");
}

const el = (id) => document.getElementById(id);

let currentState = null;
let ws = null;
let wsVideo = null;
let reconnectTimer = null;
let videoReconnectTimer = null;
let videoStreamActive = false;
let latestBitmap = null;
let fpsFrameCount = 0;
let lastFpsStamp = performance.now();

const canvas = el("gba-canvas");
const ctx = canvas ? canvas.getContext("2d") : null;

function drawOverworldGridOverlay() {
  if (!ctx || !canvas) return;
  const opts = currentState?.options || {};
  const scene = currentState?.scene || "overworld";
  if (!opts.enable_grid_overlay || scene !== "overworld") return;

  const cols = 15;
  const rows = 10;
  const tile = canvas.width / cols; // 32px on 480x320 canvas
  const pCol = 7;
  const pRow = 5; // Verified FireRed standing tile row

  ctx.save();
  ctx.strokeStyle = "rgba(0, 245, 212, 0.32)";
  ctx.lineWidth = 1;
  for (let c = 1; c < cols; c++) {
    ctx.beginPath();
    ctx.moveTo(c * tile + 0.5, 0);
    ctx.lineTo(c * tile + 0.5, canvas.height);
    ctx.stroke();
  }
  for (let r = 1; r < rows; r++) {
    ctx.beginPath();
    ctx.moveTo(0, r * tile + 0.5);
    ctx.lineTo(canvas.width, r * tile + 0.5);
    ctx.stroke();
  }

  // Player center cell (0, 0) — crisp outline with dark-backed corner label so floor/furniture pixels stay clear
  ctx.fillStyle = "rgba(255, 209, 102, 0.06)";
  ctx.strokeStyle = "rgba(255, 209, 102, 0.92)";
  ctx.lineWidth = 2;
  ctx.fillRect(pCol * tile + 1, pRow * tile + 1, tile - 2, tile - 2);
  ctx.strokeRect(pCol * tile + 1, pRow * tile + 1, tile - 2, tile - 2);
  ctx.font = "bold 9px monospace";
  ctx.fillStyle = "rgba(8, 12, 20, 0.78)";
  ctx.fillRect(pCol * tile + 2, pRow * tile + 2, 20, 11);
  ctx.fillStyle = "rgba(255, 238, 150, 0.98)";
  ctx.fillText("0,0", pCol * tile + 4, pRow * tile + 10);

  // Adjacent cardinal direction tags U / D / L / R placed in top-left corners (never covering center sprite/hat!)
  const dirs = [
    [0, -1, "U"],
    [0, 1, "D"],
    [-1, 0, "L"],
    [1, 0, "R"],
  ];
  ctx.strokeStyle = "rgba(56, 189, 248, 0.78)";
  ctx.lineWidth = 1.5;
  for (const [dx, dy, lbl] of dirs) {
    const x = (pCol + dx) * tile;
    const y = (pRow + dy) * tile;
    ctx.fillStyle = "rgba(56, 189, 248, 0.05)";
    ctx.fillRect(x + 1, y + 1, tile - 2, tile - 2);
    ctx.strokeRect(x + 1, y + 1, tile - 2, tile - 2);
    ctx.fillStyle = "rgba(8, 12, 20, 0.75)";
    ctx.fillRect(x + 2, y + 2, 11, 11);
    ctx.fillStyle = "#e0f2fe";
    ctx.font = "bold 10px monospace";
    ctx.fillText(lbl, x + 4, y + 11);
  }
  // Paint active A* planned path breadcrumbs onto live 60fps canvas using pure-screen VisualPose
  const vpose = currentState?.visual_pose || {};
  const planned = currentState?.active_skill?.planned_tiles || [];
  if (vpose.in_overworld && planned.length > 0) {
    ctx.fillStyle = "rgba(34, 211, 238, 0.72)";
    ctx.strokeStyle = "rgba(255, 255, 255, 0.85)";
    ctx.lineWidth = 1;
    for (const [tx, ty] of planned) {
      const col = pCol + (Number(tx) - Number(vpose.x));
      const row = pRow + (Number(ty) - Number(vpose.y));
      if (col >= 0 && col < cols && row >= 0 && row < rows) {
        ctx.beginPath();
        ctx.arc(col * tile + tile / 2, row * tile + tile / 2, 4, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }
    }
  }
  ctx.restore();
}

function paintCanvas(bitmap) {
  if (!ctx || !canvas || !bitmap) return;
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  drawOverworldGridOverlay();
}

async function paintBase64Fallback(b64) {
  if (!b64 || videoStreamActive) return;
  const img = new Image();
  img.onload = () => {
    if (!ctx || !canvas) return;
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    drawOverworldGridOverlay();
  };
  img.src = `data:image/png;base64,${b64}`;
}

async function apiPost(path, body = {}) {
  const res = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  return res.json();
}

function initStaticDom() {
  // Build probability bar rows once for smooth CSS width transitions
  const barsHost = el("prob-bars");
  barsHost.innerHTML = ACTIONS_ORDER.map(
    (act) => `
    <div class="prob-row" data-prob-act="${act}">
      <span>${act}</span>
      <div class="prob-track"><div class="prob-fill" style="width: 0%"></div></div>
      <span class="prob-pct">0.0%</span>
    </div>`
  ).join("");

  // Build 8 Kanto badge chips
  const badgeHost = el("badges-strip");
  badgeHost.innerHTML = KANTO_BADGES.map(
    (name) => `<div class="badge-chip" data-badge="${name}" title="${name} Badge">${name.slice(0, 3).toUpperCase()}</div>`
  ).join("");
}

function renderState(state) {
  currentState = state;
  if (!state) return;

  // Header badges
  el("badge-backend").textContent = `EMU: ${(state.backend || "--").toUpperCase()}`;
  const isPaused = Boolean(state.paused);
  el("badge-aimode").textContent = isPaused
    ? "AI: PAUSED"
    : `AI: ${(state.ai_mode || "--").toUpperCase()}`;
  el("badge-scene").textContent = `SCENE: ${(state.scene || "overworld").toUpperCase()}`;
  if (el("badge-player")) {
    el("badge-player").textContent = `ID: ${state.player_name || "jasl"}`;
  }

  const rec = state.recording || {};
  el("badge-rec").classList.toggle("hidden", !rec.recording);
  const recBtn = el("btn-record");
  if (recBtn) {
    recBtn.classList.toggle("active", Boolean(rec.recording));
    recBtn.textContent = rec.recording ? `⏹ 停止录制 (${rec.duration_sec || 0}s)` : "⏺ 录制 MP4";
  }

  // Pause button & viewport banner sync
  const pauseBtn = el("btn-pause");
  if (pauseBtn) {
    pauseBtn.textContent = isPaused ? "▶ 继续" : "⏸ 暂停";
    pauseBtn.classList.toggle("btn-paused", isPaused);
  }
  const vpPauseBtn = el("btn-viewport-pause");
  if (vpPauseBtn) {
    vpPauseBtn.textContent = isPaused ? "▶ 继续" : "⏸ 暂停";
    vpPauseBtn.classList.toggle("btn-paused", isPaused);
  }
  if (el("paused-banner")) {
    el("paused-banner").classList.toggle("hidden", !isPaused);
  }

  // Options sync
  const opts = state.options || {};
  if (el("toggle-grid")) el("toggle-grid").checked = Boolean(opts.enable_grid_overlay);
  if (el("toggle-wram")) {
    el("toggle-wram").checked = Boolean(
      typeof opts.spectator_wram_hud === "boolean" ? opts.spectator_wram_hud : opts.enable_wram_probe
    );
  }
  if (el("toggle-walkthrough") && typeof opts.enable_walkthrough === "boolean") {
    el("toggle-walkthrough").checked = Boolean(opts.enable_walkthrough);
  }
  if (el("select-thinking") && opts.planner_reasoning_effort) {
    el("select-thinking").value = opts.planner_reasoning_effort;
  }
  if (el("speed-slider") && opts.speed_multiplier) {
    el("speed-slider").value = opts.speed_multiplier;
    el("speed-val").textContent = `${Number(opts.speed_multiplier).toFixed(1)}x`;
  }

  // Active mechanical Harness skill pill
  const skillPill = el("skill-pill");
  const skill = state.active_skill || {};
  if (skillPill) {
    if (skill.active && skill.label) {
      skillPill.classList.remove("hidden");
      skillPill.textContent = `⚙ ${skill.label} (${skill.steps_taken || 0}/${skill.max_steps || 0})`;
    } else {
      skillPill.classList.add("hidden");
    }
  }

  // Game viewport fallback & instant client grid refresh
  const useGrid = Boolean(opts.enable_grid_overlay);
  if (state.frame_native_b64 && !videoStreamActive) {
    paintBase64Fallback(state.frame_native_b64);
  } else if (latestBitmap) {
    paintCanvas(latestBitmap);
  }
  el("viewport-mode-tag").textContent = useGrid ? "60FPS LIVE + AI GRID" : "60FPS NATIVE PIXEL";
  el("planner-banner").classList.toggle("hidden", !state.planner_active);
  el("planner-panel").classList.toggle("thinking", Boolean(state.planner_active));

  // Virtual GBA Pad highlight echo
  const lastAct = (state.last_action || "WAIT").toUpperCase();
  el("last-action-badge").textContent = lastAct;
  document.querySelectorAll(".pad-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.action === lastAct);
  });

  // Location (Visual Odometry fallback when Spectator HUD is off) + Spectator Party/Badges
  const wram = state.wram || {};
  const vpose = state.visual_pose || {};
  if (wram.in_game) {
    el("location-tag").textContent = `${wram.map_name} (${wram.x}, ${wram.y})`;
  } else if (vpose.in_overworld) {
    el("location-tag").textContent = `${vpose.area_label || vpose.area_id} (${vpose.x}, ${vpose.y})`;
  } else {
    el("location-tag").textContent = "Title / Screen-Only";
  }
  el("money-tag").textContent = `₽ ${Number(wram.money || 0).toLocaleString()}`;

  const party = wram.party || [];
  const partyHost = el("party-list");
  if (party.length === 0) {
    partyHost.innerHTML = `<div style="font-family:var(--font-mono);font-size:11px;color:var(--muted)">暂无队伍数据 (标题画面或纯视觉模式)</div>`;
  } else {
    partyHost.innerHTML = party
      .map((mon) => {
        const ratio = mon.max_hp > 0 ? Math.max(0, Math.min(100, (mon.hp / mon.max_hp) * 100)) : 0;
        const cls = ratio < 25 ? "crit" : ratio < 50 ? "warn" : "";
        return `
        <div class="mon-row">
          <div class="mon-top">
            <span>${mon.species_name} <small style="color:var(--cyan)">Lv.${mon.level}</small></span>
            <span>${mon.hp}/${mon.max_hp} HP</span>
          </div>
          <div class="hp-track"><div class="hp-fill ${cls}" style="width:${ratio.toFixed(1)}%"></div></div>
        </div>`;
      })
      .join("");
  }

  const earned = new Set(wram.badges || []);
  document.querySelectorAll(".badge-chip").forEach((chip) => {
    chip.classList.toggle("earned", earned.has(chip.dataset.badge));
  });

  // System 1 Decision Radar
  const dec = state.decision || {};
  const conf = Number(dec.action_confidence || 0);
  const needP = Number(dec.needs_planner_prob || 0);
  const winner = (dec.action || lastAct || "--").toUpperCase();

  el("conf-val").textContent = `${(conf * 100).toFixed(0)}%`;
  el("winner-tag").textContent = winner;
  const ring = el("conf-ring");
  const circumference = 301.59;
  ring.style.strokeDashoffset = `${circumference * (1 - Math.max(0, Math.min(1, conf)))}`;
  ring.style.stroke = conf < (opts.confidence_threshold || 0.35) ? "#ef4444" : conf < 0.65 ? "#f59e0b" : "#22d3ee";

  el("lamp-scene").textContent = (dec.scene || state.scene || "overworld").toUpperCase();
  const planLamp = el("lamp-planner");
  planLamp.textContent = `PLANNER: ${(needP * 100).toFixed(0)}%`;
  planLamp.classList.toggle("alert", needP > (opts.needs_planner_threshold || 0.6));

  const probs = dec.action_probabilities || {};
  document.querySelectorAll(".prob-row").forEach((row) => {
    const act = row.dataset.probAct;
    const p = Number(probs[act] || 0);
    row.classList.toggle("winner", act === winner);
    row.querySelector(".prob-fill").style.width = `${(Math.max(0, Math.min(1, p)) * 100).toFixed(1)}%`;
    row.querySelector(".prob-pct").textContent = `${(p * 100).toFixed(1)}%`;
  });

  // System 2 Quest, Campaign Director & Thinking Stream
  const campaign = state.campaign_plan || {};
  if (el("quest-campaign")) {
    const dirPrefix = state.director_active ? "[DIRECTOR THINKING] " : "";
    el("quest-campaign").textContent =
      `${dirPrefix}${campaign.milestone_goal || "--"}` +
      (campaign.lead_pokemon ? ` · Lead: ${campaign.lead_pokemon}` : "") +
      (campaign.target_level > 0 ? ` (Lv.${campaign.target_level}+)` : "");
  }
  const quest = state.quest_state || {};
  el("quest-main").textContent = quest.main_objective || "--";
  el("quest-sub").textContent = quest.sub_goal || "--";
  const hints = quest.route_hints || [];
  el("quest-hints").innerHTML = hints.slice(0, 3).map((h) => `<div>• ${escapeHtml(h)}</div>`).join("");

  const planner = state.planner || {};
  el("planner-model-tag").textContent = planner.model || "deepseek-flash";
  el("planner-trigger-tag").textContent = state.planner_active
    ? "THINKING LIVE"
    : planner.trigger_reason || "STANDBY";

  const streamEl = el("reasoning-stream");
  const text = planner.reasoning || planner.summary || "等待 System 2 规划器首次唤醒...";
  if (streamEl.textContent !== text) {
    streamEl.textContent = text;
    streamEl.scrollTop = streamEl.scrollHeight;
  }

  const tcalls = planner.tool_calls || [];
  el("tool-pills").innerHTML = tcalls
    .map((t) => `<span class="tool-pill">⚙ ${escapeHtml(t.name)}</span>`)
    .join("");

  const snippets = planner.retrieved_snippets || [];
  const snipBox = el("snippet-box");
  if (snippets.length > 0) {
    snipBox.classList.remove("hidden");
    snipBox.textContent = snippets[snippets.length - 1];
  } else {
    snipBox.classList.add("hidden");
  }

  const diagEl = el("diag-stream");
  if (diagEl && Array.isArray(state.diagnostics) && state.diagnostics.length > 0) {
    const diagText = state.diagnostics.slice(-14).join("\n");
    if (diagEl.textContent !== diagText) {
      diagEl.textContent = diagText;
      diagEl.scrollTop = diagEl.scrollHeight;
    }
  }

  const asciiEl = el("ascii-map-preview");
  if (asciiEl) {
    const asciiText = state.ascii_map || "(暂无已探索地图拓扑)";
    if (asciiEl.textContent !== asciiText) {
      asciiEl.textContent = asciiText;
    }
  }

  // Telemetry Footer & Prefix Cache Sparkline
  const tel = state.telemetry || {};
  el("tel-steps").textContent = String(tel.total_steps || state.step || 0);
  el("tel-latency").textContent = `${Math.round(tel.last_sys1_latency_ms || 0)} ms (avg ${Math.round(tel.avg_sys1_latency_ms || 0)})`;
  el("tel-wakeups").textContent = String(tel.sys2_wakeups || 0);
  el("tel-tokens").textContent = `${Number(tel.total_input_tokens || 0).toLocaleString()} / ${Number(tel.total_cached_tokens || 0).toLocaleString()}`;
  el("tel-cache").textContent = `${Number(tel.current_cache_hit_rate || 0).toFixed(1)}%`;
  el("tel-cost").textContent = `$${Number(tel.total_cost_usd || 0).toFixed(4)}`;
  el("tel-autosave").textContent = tel.last_autosave_slot
    ? `#${tel.last_autosave_step || 0} (${tel.last_autosave_slot})`
    : "ON";

  renderSparkline(tel.cache_hit_history || []);
}

function renderSparkline(values) {
  const poly = el("cache-polyline");
  if (!values || values.length === 0) {
    poly.setAttribute("points", "0,38 260,38");
    return;
  }
  const w = 260;
  const h = 38;
  const stepX = values.length > 1 ? w / (values.length - 1) : w;
  const pts = values.map((v, idx) => {
    const x = (idx * stepX).toFixed(1);
    const y = (h - (Math.max(0, Math.min(100, v)) / 100) * (h - 4) - 2).toFixed(1);
    return `${x},${y}`;
  });
  poly.setAttribute("points", pts.join(" "));
}

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

function connectWebSocket() {
  const proto = window.location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${window.location.host}/ws/studio`);

  ws.onopen = () => {
    el("conn-dot").classList.add("online");
  };
  ws.onmessage = (ev) => {
    try {
      const data = JSON.parse(ev.data);
      if (data.type === "studio_state") renderState(data);
    } catch (err) {
      console.error("WS parse error", err);
    }
  };
  ws.onclose = () => {
    el("conn-dot").classList.remove("online");
    clearTimeout(reconnectTimer);
    reconnectTimer = setTimeout(connectWebSocket, 1500);
  };
}

async function refreshSaveStates() {
  const data = await (await fetch("/api/savestates")).json();
  const host = el("savestate-list");
  if (!data.slots || data.slots.length === 0) {
    host.innerHTML = `<div style="color:var(--muted);font-size:12px">暂无即时存档槽位，点击上方按钮保存当前进度。</div>`;
    return;
  }
  host.innerHTML = data.slots
    .map(
      (s) => `
      <div class="slot-item">
        <div style="display:flex;align-items:center;gap:10px">
          ${s.thumbnail_b64 ? `<img src="data:image/png;base64,${s.thumbnail_b64}" alt="${s.slot}" />` : ""}
          <div>
            <div><strong>${escapeHtml(s.slot)}</strong> · ${escapeHtml(s.map_name)}</div>
            <div style="font-size:10px;color:var(--muted)">Step ${s.step} · ${escapeHtml(s.backend)}</div>
          </div>
        </div>
        <button class="btn btn-primary" data-load-slot="${escapeHtml(s.slot)}">读取</button>
      </div>`
    )
    .join("");
  host.querySelectorAll("[data-load-slot]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      await apiPost(`/api/savestates/${btn.dataset.loadSlot}/load`);
      el("modal-savestate").classList.add("hidden");
    });
  });
}

async function openWalkthroughModal() {
  el("modal-walkthrough").classList.remove("hidden");
  const data = await (await fetch("/api/walkthrough")).json();
  const sel = el("wt-select");
  sel.innerHTML = (data.documents || [])
    .map((d) => `<option value="${escapeHtml(d.doc_id)}">${escapeHtml(d.doc_id)} — ${escapeHtml(d.title)}</option>`)
    .join("");
  if (sel.value) await loadWalkthroughDoc(sel.value);
}

async function loadWalkthroughDoc(docId) {
  const data = await (await fetch(`/api/walkthrough/${docId}`)).json();
  el("wt-textarea").value = data.markdown || "";
  el("wt-status").textContent = "";
}

async function handleTogglePause() {
  const res = await apiPost("/api/control/toggle_pause");
  if (res && res.state) {
    renderState(res.state);
  }
}

function bindConsoleControls() {
  // Always allow Spacebar pause/resume even in ?mode=broadcast
  window.addEventListener("keydown", (ev) => {
    if (["TEXTAREA", "INPUT", "SELECT"].includes(document.activeElement?.tagName)) return;
    if (ev.code === "Space") {
      ev.preventDefault();
      handleTogglePause();
      return;
    }
    if (isBroadcastMode) return;
    const keyMap = {
      ArrowUp: "UP",
      ArrowDown: "DOWN",
      ArrowLeft: "LEFT",
      ArrowRight: "RIGHT",
      KeyZ: "A",
      KeyX: "B",
      Enter: "START",
      ShiftRight: "SELECT",
    };
    if (keyMap[ev.code]) {
      ev.preventDefault();
      apiPost("/api/control/manual_action", { action: keyMap[ev.code] });
    }
  });

  if (isBroadcastMode) return;

  el("btn-pause").addEventListener("click", handleTogglePause);
  if (el("btn-viewport-pause")) {
    el("btn-viewport-pause").addEventListener("click", handleTogglePause);
  }
  el("btn-step").addEventListener("click", () => apiPost("/api/control/step"));
  el("btn-replan").addEventListener("click", () => apiPost("/api/control/force_planner", { reason: "manual_studio_trigger" }));

  el("select-thinking").addEventListener("change", (ev) => {
    apiPost("/api/control/settings", { planner_reasoning_effort: ev.target.value });
  });

  el("speed-slider").addEventListener("change", (ev) => {
    const val = Number(ev.target.value);
    el("speed-val").textContent = `${val.toFixed(1)}x`;
    apiPost("/api/control/settings", { speed_multiplier: val });
  });

  el("toggle-grid").addEventListener("change", (ev) => {
    apiPost("/api/control/settings", { enable_grid_overlay: ev.target.checked });
  });

  el("toggle-wram").addEventListener("change", (ev) => {
    apiPost("/api/control/settings", { spectator_wram_hud: ev.target.checked });
  });

  if (el("toggle-walkthrough")) {
    el("toggle-walkthrough").addEventListener("change", (ev) => {
      apiPost("/api/control/settings", { enable_walkthrough: ev.target.checked });
    });
  }

  el("btn-record").addEventListener("click", async () => {
    const isRec = Boolean(currentState?.recording?.recording);
    if (isRec) {
      const res = await apiPost("/api/recording/stop");
      alert(`录制完成！\n文件: ${res.output_path}\n时长: ${res.duration_sec}s (${res.frames_written} 帧)`);
    } else {
      await apiPost("/api/recording/start");
    }
    const fresh = await (await fetch("/api/state")).json();
    renderState(fresh);
  });

  document.querySelectorAll(".pad-btn").forEach((btn) => {
    btn.addEventListener("click", () => apiPost("/api/control/manual_action", { action: btn.dataset.action }));
  });

  // SaveState modal
  el("btn-savestate").addEventListener("click", async () => {
    el("modal-savestate").classList.remove("hidden");
    await refreshSaveStates();
  });
  document.querySelectorAll("[data-save-slot]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      await apiPost(`/api/savestates/${btn.dataset.saveSlot}/save`);
      await refreshSaveStates();
    });
  });
  el("btn-load-autosave").addEventListener("click", async () => {
    const res = await fetch("/api/savestates/autosave_latest/load", { method: "POST" });
    if (res.ok) {
      el("modal-savestate").classList.add("hidden");
    } else {
      alert("尚未生成 autosave_latest 自动存档。");
    }
  });
  el("btn-reset-rom").addEventListener("click", async () => {
    await apiPost("/api/control/reset");
    el("modal-savestate").classList.add("hidden");
  });

  // Walkthrough modal
  el("btn-walkthrough").addEventListener("click", openWalkthroughModal);
  el("wt-select").addEventListener("change", (ev) => loadWalkthroughDoc(ev.target.value));
  el("btn-wt-save").addEventListener("click", async () => {
    const docId = el("wt-select").value;
    const md = el("wt-textarea").value;
    const res = await fetch(`/api/walkthrough/${docId}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ markdown: md }),
    });
    if (res.ok) el("wt-status").textContent = "✓ 已保存并重新索引";
  });

  // Close modals
  document.querySelectorAll("[data-close-modal]").forEach((btn) => {
    btn.addEventListener("click", () => el(btn.dataset.closeModal).classList.add("hidden"));
  });
}

function connectVideoWebSocket() {
  const proto = window.location.protocol === "https:" ? "wss" : "ws";
  wsVideo = new WebSocket(`${proto}://${window.location.host}/ws/video`);
  wsVideo.binaryType = "blob";

  wsVideo.onopen = () => {
    videoStreamActive = true;
  };
  wsVideo.onmessage = async (ev) => {
    if (!(ev.data instanceof Blob)) return;
    try {
      const bmp = await createImageBitmap(ev.data);
      if (latestBitmap) latestBitmap.close();
      latestBitmap = bmp;
      paintCanvas(bmp);

      fpsFrameCount += 1;
      const now = performance.now();
      if (now - lastFpsStamp >= 1000) {
        const fps = Math.round((fpsFrameCount * 1000) / (now - lastFpsStamp));
        if (el("fps-tag")) el("fps-tag").textContent = `${fps} FPS LIVE`;
        fpsFrameCount = 0;
        lastFpsStamp = now;
      }
    } catch (err) {
      console.error("Video frame decode error", err);
    }
  };
  wsVideo.onclose = () => {
    videoStreamActive = false;
    if (el("fps-tag")) el("fps-tag").textContent = "RECONNECTING...";
    clearTimeout(videoReconnectTimer);
    videoReconnectTimer = setTimeout(connectVideoWebSocket, 1200);
  };
}

initStaticDom();
bindConsoleControls();
fetch("/api/state").then((r) => r.json()).then(renderState).catch(() => {});
connectWebSocket();
connectVideoWebSocket();
