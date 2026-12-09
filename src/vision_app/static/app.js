(() => {
  const PALETTE = [
    "#ffc452", "#52d481", "#40a5ff", "#ff66b2", "#ab80ff",
    "#d8e05c", "#ff6347", "#87ceeb", "#b8ff70", "#69bfff"
  ];

  const PRESETS = {
    all: [],
    pen: ["pen"],
    desk: [
      "pen", "pencil case", "pencil sharpener", "book", "laptop",
      "cell phone", "mobile phone", "cup", "coffee cup", "bottle",
      "glasses", "headphones", "watch", "computer mouse", "computer keyboard"
    ],
    person: ["person"],
    vehicles: ["bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat"],
    electronics: [
      "tv", "laptop", "mouse", "computer mouse", "remote", "keyboard",
      "computer keyboard", "cell phone", "mobile phone", "headphones"
    ]
  };

  const els = {
    modelSelect: document.getElementById("modelSelect"),
    modelBadge: document.getElementById("modelBadge"),
    statusBadge: document.getElementById("statusBadge"),
    statusText: document.getElementById("statusText"),
    modeTabs: Array.from(document.querySelectorAll(".mode-tab")),
    primaryActionBtn: document.getElementById("primaryActionBtn"),
    snapshotBtn: document.getElementById("snapshotBtn"),
    videoEl: document.getElementById("videoEl"),
    imagePreview: document.getElementById("imagePreview"),
    overlayCanvas: document.getElementById("overlayCanvas"),
    emptyState: document.getElementById("emptyState"),
    emptyTitle: document.getElementById("emptyTitle"),
    emptyDesc: document.getElementById("emptyDesc"),
    filePickerLabel: document.getElementById("filePickerLabel"),
    mediaFileInput: document.getElementById("mediaFileInput"),
    statFps: document.getElementById("statFps"),
    statLatency: document.getElementById("statLatency"),
    statCount: document.getElementById("statCount"),
    statRes: document.getElementById("statRes"),
    confSlider: document.getElementById("confSlider"),
    confVal: document.getElementById("confVal"),
    iouSlider: document.getElementById("iouSlider"),
    iouVal: document.getElementById("iouVal"),
    showLabelsToggle: document.getElementById("showLabelsToggle"),
    showConfToggle: document.getElementById("showConfToggle"),
    clearClassesBtn: document.getElementById("clearClassesBtn"),
    resetControlsBtn: document.getElementById("resetControlsBtn"),
    presetChips: Array.from(document.querySelectorAll(".chip")),
    classSearchInput: document.getElementById("classSearchInput"),
    classList: document.getElementById("classList"),
    detectionsList: document.getElementById("detectionsList"),
    classBreakdownCount: document.getElementById("classBreakdownCount"),
  };

  const captureCanvas = document.createElement("canvas");
  const captureCtx = captureCanvas.getContext("2d");
  const overlayCtx = els.overlayCanvas.getContext("2d");

  const state = {
    mode: "webcam", // "webcam" | "video" | "image"
    running: false,
    stream: null,
    ws: null,
    inFlight: false,
    frameTimer: null,
    lastFrameTs: 0,
    smoothedFps: 0,
    classesMap: {},
    selectedClasses: new Set(),
    lastDetections: [],
    lastImageFile: null,
  };

  function setStatus(kind, text) {
    els.statusBadge.className = `pill pill-${kind}`;
    els.statusText.textContent = text;
  }

  function colorForClass(classId) {
    return PALETTE[classId % PALETTE.length];
  }

  async function initMetadata() {
    try {
      const [healthRes, classesRes, modelsRes] = await Promise.all([
        fetch("/health"),
        fetch("/api/classes"),
        fetch("/api/models"),
      ]);
      const health = await healthRes.json();
      const classesData = await classesRes.json();
      const modelsData = await modelsRes.json();

      els.modelBadge.textContent = `${health.num_classes} classes · ${health.backend} (${health.device})`;
      state.classesMap = classesData.classes || {};
      renderModelOptions(modelsData.models || [], modelsData.active_model || health.model_path);
      renderClassList();
    } catch (err) {
      els.modelBadge.textContent = "Model info unavailable";
      setStatus("error", "API Offline");
    }
  }

  function renderModelOptions(models, activeModel) {
    if (!els.modelSelect) return;
    els.modelSelect.innerHTML = "";
    const list = models.length
      ? models
      : [{ path: activeModel, name: activeModel, backend: "auto" }];
    for (const m of list) {
      const opt = document.createElement("option");
      opt.value = m.path;
      let hint = "";
      if (m.name.includes("world-pen")) hint = " (COCO-80 + Pen, Marker, Glasses…)";
      else if (m.name.includes("oiv7")) hint = " (601 Open Images)";
      else if (m.name.includes("yolo11n")) hint = " (COCO-80 Fast)";
      opt.textContent = `${m.name}${hint}`;
      opt.selected = m.path === activeModel;
      els.modelSelect.appendChild(opt);
    }
  }

  async function switchActiveModel(modelPath) {
    if (!modelPath) return;
    els.modelSelect.disabled = true;
    els.modelBadge.textContent = "Switching model…";
    try {
      const res = await fetch("/api/models/switch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model_path: modelPath, backend: "auto" }),
      });
      if (!res.ok) throw new Error("Failed to switch model");
      const health = await res.json();
      const classesRes = await fetch("/api/classes");
      const classesData = await classesRes.json();
      state.classesMap = classesData.classes || {};
      state.selectedClasses.clear();
      els.modelBadge.textContent = `${health.num_classes} classes · ${health.backend} (${health.device})`;
      syncActivePresetChip();
      renderClassList();
      pushWsConfig();
      if (state.mode === "image" && state.lastImageFile) runImageDetection(state.lastImageFile);
    } catch (err) {
      els.modelBadge.textContent = "Switch failed";
    } finally {
      els.modelSelect.disabled = false;
    }
  }

  function renderClassList() {
    const query = els.classSearchInput.value.trim().toLowerCase();
    const entries = Object.entries(state.classesMap).filter(([, name]) =>
      name.toLowerCase().includes(query)
    );

    els.classList.innerHTML = "";
    for (const [idStr, name] of entries) {
      const id = Number(idStr);
      const label = document.createElement("label");
      label.className = "class-item";

      const checkbox = document.createElement("input");
      checkbox.type = "checkbox";
      checkbox.checked = state.selectedClasses.has(id);
      checkbox.addEventListener("change", () => {
        if (checkbox.checked) state.selectedClasses.add(id);
        else state.selectedClasses.delete(id);
        syncActivePresetChip();
        pushWsConfig();
        if (state.mode === "image" && state.lastImageFile) runImageDetection(state.lastImageFile);
      });

      const span = document.createElement("span");
      span.textContent = name;
      label.append(checkbox, span);
      els.classList.appendChild(label);
    }
  }

  function syncActivePresetChip() {
    els.presetChips.forEach((chip) => {
      const preset = chip.dataset.preset;
      const active = preset === "all" && state.selectedClasses.size === 0;
      chip.classList.toggle("active", active);
    });
  }

  function applyPreset(presetName) {
    state.selectedClasses.clear();
    const names = PRESETS[presetName] || [];
    if (names.length > 0) {
      for (const [idStr, clsName] of Object.entries(state.classesMap)) {
        if (names.includes(clsName.toLowerCase())) {
          state.selectedClasses.add(Number(idStr));
        }
      }
    }
    els.presetChips.forEach((c) => c.classList.toggle("active", c.dataset.preset === presetName));
    renderClassList();
    pushWsConfig();
    if (state.mode === "image" && state.lastImageFile) runImageDetection(state.lastImageFile);
  }

  function clearOverlay() {
    overlayCtx.clearRect(0, 0, els.overlayCanvas.width, els.overlayCanvas.height);
  }

  function drawOverlayBoxes(detections, sourceWidth, sourceHeight) {
    const rect = els.overlayCanvas.getBoundingClientRect();
    if (!rect.width || !rect.height || !sourceWidth || !sourceHeight) return;

    if (els.overlayCanvas.width !== Math.round(rect.width) || els.overlayCanvas.height !== Math.round(rect.height)) {
      els.overlayCanvas.width = Math.round(rect.width);
      els.overlayCanvas.height = Math.round(rect.height);
    }

    const cw = els.overlayCanvas.width;
    const ch = els.overlayCanvas.height;
    overlayCtx.clearRect(0, 0, cw, ch);

    // Match object-fit: contain letterbox coordinates inside the viewport.
    const scale = Math.min(cw / sourceWidth, ch / sourceHeight);
    const drawW = sourceWidth * scale;
    const drawH = sourceHeight * scale;
    const offsetX = (cw - drawW) / 2;
    const offsetY = (ch - drawH) / 2;

    const showLabels = els.showLabelsToggle.checked;
    const showConf = els.showConfToggle.checked;

    overlayCtx.font = "600 12px Inter, system-ui, sans-serif";
    for (const det of detections) {
      const x1 = offsetX + det.bbox.x1 * scale;
      const y1 = offsetY + det.bbox.y1 * scale;
      const x2 = offsetX + det.bbox.x2 * scale;
      const y2 = offsetY + det.bbox.y2 * scale;
      const bw = x2 - x1;
      const bh = y2 - y1;
      if (bw <= 1 || bh <= 1) continue;

      const color = colorForClass(det.class_id);
      overlayCtx.strokeStyle = color;
      overlayCtx.lineWidth = 2;
      overlayCtx.strokeRect(x1, y1, bw, bh);

      // Corner brackets
      const cl = Math.max(8, Math.min(18, bw / 4, bh / 4));
      overlayCtx.lineWidth = 3;
      overlayCtx.beginPath();
      overlayCtx.moveTo(x1, y1 + cl); overlayCtx.lineTo(x1, y1); overlayCtx.lineTo(x1 + cl, y1);
      overlayCtx.moveTo(x2 - cl, y1); overlayCtx.lineTo(x2, y1); overlayCtx.lineTo(x2, y1 + cl);
      overlayCtx.moveTo(x1, y2 - cl); overlayCtx.lineTo(x1, y2); overlayCtx.lineTo(x1 + cl, y2);
      overlayCtx.moveTo(x2 - cl, y2); overlayCtx.lineTo(x2, y2); overlayCtx.lineTo(x2, y2 - cl);
      overlayCtx.stroke();

      if (showLabels) {
        const text = showConf ? `${det.class_name} ${Math.round(det.confidence * 100)}%` : det.class_name;
        const textW = overlayCtx.measureText(text).width;
        const padX = 6;
        const boxH = 20;
        const labelY = y1 - boxH >= 0 ? y1 - boxH : y1;

        overlayCtx.fillStyle = color;
        overlayCtx.fillRect(x1, labelY, textW + padX * 2, boxH);
        overlayCtx.fillStyle = "#0b0e14";
        overlayCtx.fillText(text, x1 + padX, labelY + 14);
      }
    }
  }

  function updateDetectionsPanel(data) {
    state.lastDetections = data.detections || [];
    els.statLatency.textContent = `${Number(data.inference_ms || 0).toFixed(1)} ms`;
    els.statCount.textContent = String(data.count ?? state.lastDetections.length);
    els.statRes.textContent = `${data.image_width}×${data.image_height}`;
    els.classBreakdownCount.textContent = `${state.lastDetections.length} total`;

    if (state.lastDetections.length === 0) {
      els.detectionsList.innerHTML = `<p class="muted-placeholder">No objects above threshold.</p>`;
      return;
    }

    els.detectionsList.innerHTML = "";
    for (const det of state.lastDetections) {
      const row = document.createElement("div");
      row.className = "det-row";

      const left = document.createElement("div");
      left.className = "det-name";
      const swatch = document.createElement("span");
      swatch.className = "det-swatch";
      swatch.style.background = colorForClass(det.class_id);
      const text = document.createElement("span");
      text.textContent = det.class_name;
      left.append(swatch, text);

      const right = document.createElement("span");
      right.className = "mono";
      right.textContent = `${Math.round(det.confidence * 100)}%`;

      row.append(left, right);
      els.detectionsList.appendChild(row);
    }
  }

  function getCurrentConfig() {
    return {
      type: "config",
      conf: Number(els.confSlider.value),
      iou: Number(els.iouSlider.value),
      classes: Array.from(state.selectedClasses),
      return_image: false,
      show_labels: els.showLabelsToggle.checked,
      show_confidence: els.showConfToggle.checked,
    };
  }

  function pushWsConfig() {
    if (state.ws && state.ws.readyState === WebSocket.OPEN) {
      state.ws.send(JSON.stringify(getCurrentConfig()));
    }
  }

  function connectWebSocket() {
    return new Promise((resolve, reject) => {
      const proto = location.protocol === "https:" ? "wss" : "ws";
      const ws = new WebSocket(`${proto}://${location.host}/ws/detect`);
      ws.onopen = () => {
        state.ws = ws;
        pushWsConfig();
        resolve(ws);
      };
      ws.onerror = (err) => reject(err);
      ws.onclose = () => {
        if (state.running) stopStreaming();
      };
      ws.onmessage = (event) => {
        state.inFlight = false;
        const msg = JSON.parse(event.data);
        if (msg.type === "config_ack" || msg.error) return;

        const now = performance.now();
        if (state.lastFrameTs > 0) {
          const instFps = 1000 / Math.max(1, now - state.lastFrameTs);
          state.smoothedFps = state.smoothedFps ? state.smoothedFps * 0.8 + instFps * 0.2 : instFps;
          els.statFps.textContent = state.smoothedFps.toFixed(1);
        }
        state.lastFrameTs = now;

        drawOverlayBoxes(msg.detections || [], msg.image_width, msg.image_height);
        updateDetectionsPanel(msg);
      };
    });
  }

  function pumpVideoFrames() {
    if (!state.running) return;
    const video = els.videoEl;
    if (
      state.ws &&
      state.ws.readyState === WebSocket.OPEN &&
      !state.inFlight &&
      video.readyState >= 2 &&
      video.videoWidth > 0 &&
      !video.paused
    ) {
      captureCanvas.width = video.videoWidth;
      captureCanvas.height = video.videoHeight;
      captureCtx.drawImage(video, 0, 0, captureCanvas.width, captureCanvas.height);
      state.inFlight = true;
      captureCanvas.toBlob(
        (blob) => {
          if (blob && state.ws && state.ws.readyState === WebSocket.OPEN) {
            state.ws.send(blob);
          } else {
            state.inFlight = false;
          }
        },
        "image/jpeg",
        0.78
      );
    }
    state.frameTimer = requestAnimationFrame(pumpVideoFrames);
  }

  async function startWebcam() {
    try {
      setStatus("idle", "Connecting…");
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "environment" },
        audio: false,
      });
      state.stream = stream;
      els.videoEl.srcObject = stream;
      els.videoEl.classList.remove("hidden");
      els.imagePreview.classList.add("hidden");
      els.emptyState.classList.add("hidden");

      await els.videoEl.play();
      await connectWebSocket();

      state.running = true;
      state.lastFrameTs = 0;
      state.smoothedFps = 0;
      els.primaryActionBtn.textContent = "Stop Webcam";
      els.primaryActionBtn.className = "btn btn-danger";
      els.snapshotBtn.disabled = false;
      setStatus("live", "Live Webcam");
      pumpVideoFrames();
    } catch (err) {
      stopStreaming();
      setStatus("error", "Camera Blocked");
      alert("Could not access webcam. Please allow camera permissions or try Video/Image mode.");
    }
  }

  async function startVideoFile(file) {
    if (!file) return;
    stopStreaming();
    const url = URL.createObjectURL(file);
    els.videoEl.srcObject = null;
    els.videoEl.src = url;
    els.videoEl.loop = true;
    els.videoEl.classList.remove("hidden");
    els.imagePreview.classList.add("hidden");
    els.emptyState.classList.add("hidden");

    await els.videoEl.play();
    await connectWebSocket();
    state.running = true;
    state.lastFrameTs = 0;
    state.smoothedFps = 0;
    els.primaryActionBtn.textContent = "Stop Video";
    els.primaryActionBtn.className = "btn btn-danger";
    els.snapshotBtn.disabled = false;
    setStatus("live", "Streaming Video");
    pumpVideoFrames();
  }

  async function runImageDetection(file) {
    if (!file) return;
    state.lastImageFile = file;
    stopStreaming(false);

    const formData = new FormData();
    formData.append("file", file);

    const params = new URLSearchParams({
      conf: els.confSlider.value,
      iou: els.iouSlider.value,
      include_annotated: "false",
    });
    if (state.selectedClasses.size > 0) {
      params.set("classes", Array.from(state.selectedClasses).join(","));
    }

    setStatus("idle", "Running Inference…");
    const reader = new FileReader();
    reader.onload = () => {
      els.imagePreview.src = reader.result;
      els.imagePreview.classList.remove("hidden");
      els.videoEl.classList.add("hidden");
      els.emptyState.classList.add("hidden");
    };
    reader.readAsDataURL(file);

    try {
      const res = await fetch(`/api/detect/image?${params.toString()}`, {
        method: "POST",
        body: formData,
      });
      const data = await res.json();
      els.statFps.textContent = data.inference_ms ? (1000 / data.inference_ms).toFixed(1) : "0.0";
      requestAnimationFrame(() => {
        drawOverlayBoxes(data.detections || [], data.image_width, data.image_height);
      });
      updateDetectionsPanel(data);
      els.snapshotBtn.disabled = false;
      setStatus("live", "Image Analyzed");
    } catch (err) {
      setStatus("error", "Detection Failed");
    }
  }

  function stopStreaming(showEmpty = true) {
    state.running = false;
    state.inFlight = false;
    if (state.frameTimer) {
      cancelAnimationFrame(state.frameTimer);
      state.frameTimer = null;
    }
    if (state.ws) {
      state.ws.onclose = null;
      state.ws.close();
      state.ws = null;
    }
    if (state.stream) {
      state.stream.getTracks().forEach((t) => t.stop());
      state.stream = null;
    }
    els.videoEl.pause();
    els.videoEl.srcObject = null;

    if (showEmpty) {
      els.videoEl.classList.add("hidden");
      els.imagePreview.classList.add("hidden");
      els.emptyState.classList.remove("hidden");
      clearOverlay();
      els.snapshotBtn.disabled = true;
      setStatus("idle", "Idle");
    }
    updateModeButton();
  }

  function updateModeButton() {
    if (state.running) return;
    els.primaryActionBtn.className = "btn btn-primary";
    if (state.mode === "webcam") {
      els.primaryActionBtn.textContent = "Start Webcam";
      els.emptyTitle.textContent = "Ready for Live Webcam Detection";
      els.emptyDesc.textContent = "Click Start Webcam to stream frames to the YOLO model in real time.";
      els.filePickerLabel.classList.add("hidden");
    } else if (state.mode === "video") {
      els.primaryActionBtn.textContent = "Upload Video";
      els.emptyTitle.textContent = "Real-Time Video Stream Inspector";
      els.emptyDesc.textContent = "Choose an MP4, WebM, or MOV video to stream frame-by-frame through YOLO.";
      els.mediaFileInput.accept = "video/*";
      els.filePickerLabel.textContent = "Select Video File";
      els.filePickerLabel.classList.remove("hidden");
    } else {
      els.primaryActionBtn.textContent = "Upload Image";
      els.emptyTitle.textContent = "Single-Frame Image Inspector";
      els.emptyDesc.textContent = "Upload a JPG, PNG, or WebP image to inspect bounding boxes and confidence scores.";
      els.mediaFileInput.accept = "image/*";
      els.filePickerLabel.textContent = "Select Image File";
      els.filePickerLabel.classList.remove("hidden");
    }
  }

  els.modeTabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      state.mode = tab.dataset.mode;
      els.modeTabs.forEach((t) => {
        const isTarget = t === tab;
        t.classList.toggle("active", isTarget);
        t.setAttribute("aria-selected", String(isTarget));
      });
      stopStreaming(true);
    });
  });

  els.primaryActionBtn.addEventListener("click", () => {
    if (state.mode === "webcam") {
      if (state.running) stopStreaming(true);
      else startWebcam();
    } else {
      els.mediaFileInput.click();
    }
  });

  els.mediaFileInput.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    if (state.mode === "video") startVideoFile(file);
    else if (state.mode === "image") runImageDetection(file);
    e.target.value = "";
  });

  els.snapshotBtn.addEventListener("click", () => {
    const source = !els.videoEl.classList.contains("hidden") ? els.videoEl : els.imagePreview;
    const w = source.videoWidth || source.naturalWidth;
    const h = source.videoHeight || source.naturalHeight;
    if (!w || !h) return;

    const out = document.createElement("canvas");
    out.width = w;
    out.height = h;
    const ctx = out.getContext("2d");
    ctx.drawImage(source, 0, 0, w, h);

    // Draw scaled boxes cleanly on snapshot.
    for (const det of state.lastDetections) {
      const color = colorForClass(det.class_id);
      const bw = det.bbox.x2 - det.bbox.x1;
      const bh = det.bbox.y2 - det.bbox.y1;
      ctx.strokeStyle = color;
      ctx.lineWidth = Math.max(2, Math.round(w / 320));
      ctx.strokeRect(det.bbox.x1, det.bbox.y1, bw, bh);
      if (els.showLabelsToggle.checked) {
        const txt = els.showConfToggle.checked
          ? `${det.class_name} ${Math.round(det.confidence * 100)}%`
          : det.class_name;
        ctx.font = "600 14px Inter, sans-serif";
        const tw = ctx.measureText(txt).width;
        ctx.fillStyle = color;
        ctx.fillRect(det.bbox.x1, Math.max(0, det.bbox.y1 - 22), tw + 12, 22);
        ctx.fillStyle = "#0b0e14";
        ctx.fillText(txt, det.bbox.x1 + 6, Math.max(15, det.bbox.y1 - 6));
      }
    }

    const link = document.createElement("a");
    link.download = `visionpulse-snapshot-${Date.now()}.png`;
    link.href = out.toDataURL("image/png");
    link.click();
  });

  els.confSlider.addEventListener("input", () => {
    els.confVal.textContent = Number(els.confSlider.value).toFixed(2);
    pushWsConfig();
  });
  els.confSlider.addEventListener("change", () => {
    if (state.mode === "image" && state.lastImageFile) runImageDetection(state.lastImageFile);
  });

  els.iouSlider.addEventListener("input", () => {
    els.iouVal.textContent = Number(els.iouSlider.value).toFixed(2);
    pushWsConfig();
  });
  els.iouSlider.addEventListener("change", () => {
    if (state.mode === "image" && state.lastImageFile) runImageDetection(state.lastImageFile);
  });

  [els.showLabelsToggle, els.showConfToggle].forEach((toggle) => {
    toggle.addEventListener("change", () => {
      pushWsConfig();
      if (state.mode === "image" && state.lastImageFile) runImageDetection(state.lastImageFile);
    });
  });

  els.classSearchInput.addEventListener("input", renderClassList);
  els.clearClassesBtn.addEventListener("click", () => applyPreset("all"));
  els.presetChips.forEach((chip) => {
    chip.addEventListener("click", () => applyPreset(chip.dataset.preset));
  });

  els.resetControlsBtn.addEventListener("click", () => {
    els.confSlider.value = "0.35";
    els.confVal.textContent = "0.35";
    els.iouSlider.value = "0.45";
    els.iouVal.textContent = "0.45";
    els.showLabelsToggle.checked = true;
    els.showConfToggle.checked = true;
    applyPreset("all");
  });

  if (els.modelSelect) {
    els.modelSelect.addEventListener("change", (e) => {
      switchActiveModel(e.target.value);
    });
  }

  initMetadata();
  updateModeButton();
})();
