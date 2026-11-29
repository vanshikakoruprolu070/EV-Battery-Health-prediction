// Dark Dashboard JavaScript Engine - EV Battery Health Prediction
// Uses zero external libraries; renders SVG charts natively.

let APP_CONFIG = { features: [], ranges: {} };
let LATEST_PREDICTIONS = [];
let CACHED_ANALYTICS = null;
let CACHED_TREND = null;

// Return health tier label and color code corresponding to a State of Health value.
function getHealthStatus(soh) {
  if (soh >= 90) return { label: "Excellent", color: "#22c55e", bg: "rgba(34, 197, 94, 0.15)" };
  if (soh >= 80) return { label: "Good", color: "#84cc16", bg: "rgba(132, 204, 22, 0.15)" };
  if (soh >= 70) return { label: "Fair", color: "#facc15", bg: "rgba(250, 204, 21, 0.15)" };
  return { label: "Poor", color: "#ef4444", bg: "rgba(239, 68, 68, 0.15)" };
}

// Display floating chart tooltip near the cursor with provided text content.
function showTooltip(event, lines) {
  const tip = document.getElementById("chart-tooltip");
  if (!tip) return;
  while (tip.firstChild) tip.removeChild(tip.firstChild);
  lines.forEach((line, idx) => {
    const div = document.createElement("div");
    div.textContent = line;
    if (idx > 0) div.style.color = "#8a94a6";
    tip.appendChild(div);
  });
  tip.style.display = "block";
  const x = Math.min(window.innerWidth - 180, event.clientX + 14);
  const y = Math.min(window.innerHeight - 80, event.clientY + 14);
  tip.style.left = x + "px";
  tip.style.top = y + "px";
}

// Hide the floating chart tooltip element from the viewport.
function hideTooltip() {
  const tip = document.getElementById("chart-tooltip");
  if (tip) tip.style.display = "none";
}

// Wrapper around fetch with error handling returning parsed JSON data.
async function fetchJson(url, options = {}) {
  try {
    const res = await fetch(url, options);
    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.error || `HTTP ${res.status}`);
    }
    return await res.json();
  } catch (err) {
    console.error("Fetch error for " + url + ":", err);
    throw err;
  }
}

// Read location.hash, toggle active section visibility, and update navigation links.
function handleRouting() {
  const rawHash = window.location.hash || "#dashboard";
  const targetId = rawHash.replace("#", "");
  const validSections = ["dashboard", "predict", "analytics", "history", "about"];
  const activeSectionId = validSections.includes(targetId) ? targetId : "dashboard";

  document.querySelectorAll(".content-section").forEach((sec) => {
    sec.classList.remove("active");
  });
  const currentSec = document.getElementById("sec-" + activeSectionId);
  if (currentSec) currentSec.classList.add("active");

  document.querySelectorAll(".nav-link").forEach((link) => {
    const href = link.getAttribute("href") || "";
    link.classList.toggle("active", href === "#" + activeSectionId);
  });

  const titles = {
    dashboard: "Dashboard Overview",
    predict: "Predict Battery SoH",
    analytics: "Battery Analytics",
    history: "Prediction History",
    about: "About the Model",
  };
  const titleEl = document.getElementById("page-title-text");
  if (titleEl) titleEl.textContent = titles[activeSectionId] || "Dashboard Overview";

  if (activeSectionId === "analytics") {
    renderAnalyticsSection();
  }
}

// Populate the top KPI cards with retrieved analytics and history stats.
function updateMetricCards(stats, latestSoh) {
  const setEl = (id, text) => {
    const el = document.getElementById(id);
    if (el) el.textContent = text;
  };

  setEl("metric-cycles", stats.cycles != null ? String(stats.cycles) : "--");
  if (latestSoh != null && !isNaN(latestSoh)) {
    setEl("metric-latest-soh", Number(latestSoh).toFixed(2) + "%");
  } else {
    setEl("metric-latest-soh", "No predictions yet");
  }
  setEl("metric-below80", stats.below80 != null ? String(stats.below80) : "--");
  setEl("metric-mae", stats.mae != null ? Number(stats.mae).toFixed(3) + "%" : "--");
  setEl("metric-r2", stats.r2 != null ? Number(stats.r2).toFixed(3) : "--");
  setEl("metric-predictions-count", stats.predictions_made != null ? String(stats.predictions_made) : "0");
}

// Generate multi-segment SVG donut ring and cycle distribution legend.
function renderBatteryHealthRing(containerId, latestSoh, sohTrend) {
  const container = document.getElementById(containerId);
  if (!container) return;
  while (container.firstChild) container.removeChild(container.firstChild);

  const totalCycles = sohTrend.length || 1;
  const counts = { Excellent: 0, Good: 0, Fair: 0, Poor: 0 };
  sohTrend.forEach((val) => {
    const tier = getHealthStatus(val).label;
    if (counts[tier] != null) counts[tier]++;
  });

  const shares = [
    { label: "Excellent (90+)", count: counts.Excellent, color: "#22c55e" },
    { label: "Good (80-90)", count: counts.Good, color: "#84cc16" },
    { label: "Fair (70-80)", count: counts.Fair, color: "#facc15" },
    { label: "Poor (<70)", count: counts.Poor, color: "#ef4444" },
  ];

  const size = 160;
  const strokeWidth = 14;
  const radius = (size - strokeWidth) / 2;
  const circumference = 2 * Math.PI * radius;

  const wrap = document.createElement("div");
  wrap.className = "ring-card-body";

  const ringWrap = document.createElement("div");
  ringWrap.className = "ring-wrapper";

  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", `0 0 ${size} ${size}`);
  svg.setAttribute("class", "ring-svg");

  const bgCircle = document.createElementNS("http://www.w3.org/2000/svg", "circle");
  bgCircle.setAttribute("cx", size / 2);
  bgCircle.setAttribute("cy", size / 2);
  bgCircle.setAttribute("r", radius);
  bgCircle.setAttribute("stroke", "#14202c");
  bgCircle.setAttribute("stroke-width", strokeWidth);
  bgCircle.setAttribute("fill", "none");
  svg.appendChild(bgCircle);

  let currentOffset = 0;
  shares.forEach((item) => {
    const fraction = item.count / totalCycles;
    const arcLen = fraction * circumference;
    if (arcLen > 0) {
      const seg = document.createElementNS("http://www.w3.org/2000/svg", "circle");
      seg.setAttribute("cx", size / 2);
      seg.setAttribute("cy", size / 2);
      seg.setAttribute("r", radius);
      seg.setAttribute("stroke", item.color);
      seg.setAttribute("stroke-width", strokeWidth);
      seg.setAttribute("fill", "none");
      seg.setAttribute("stroke-dasharray", `${arcLen} ${circumference}`);
      seg.setAttribute("stroke-dashoffset", -currentOffset);
      svg.appendChild(seg);
      currentOffset += arcLen;
    }
  });

  const centerContent = document.createElement("div");
  centerContent.className = "ring-center-content";
  const centerVal = document.createElement("div");
  centerVal.className = "ring-center-value";
  const centerStatus = document.createElement("div");
  centerStatus.className = "ring-center-label";

  if (latestSoh != null && !isNaN(latestSoh)) {
    centerVal.textContent = Number(latestSoh).toFixed(1) + "%";
    const st = getHealthStatus(latestSoh);
    centerStatus.textContent = st.label;
    centerStatus.style.color = st.color;
  } else {
    centerVal.textContent = "168";
    centerStatus.textContent = "Cycles";
    centerStatus.style.color = "#8a94a6";
  }

  centerContent.appendChild(centerVal);
  centerContent.appendChild(centerStatus);
  ringWrap.appendChild(svg);
  ringWrap.appendChild(centerContent);
  wrap.appendChild(ringWrap);

  const legend = document.createElement("div");
  legend.className = "ring-legend";
  shares.forEach((item) => {
    const pct = ((item.count / totalCycles) * 100).toFixed(1) + "%";
    const row = document.createElement("div");
    row.className = "ring-legend-item";

    const left = document.createElement("div");
    left.className = "legend-left";
    const dot = document.createElement("span");
    dot.className = "legend-dot";
    dot.style.backgroundColor = item.color;
    const txt = document.createElement("span");
    txt.textContent = item.label;
    left.appendChild(dot);
    left.appendChild(txt);

    const right = document.createElement("div");
    right.className = "legend-right";
    right.textContent = pct;

    row.appendChild(left);
    row.appendChild(right);
    legend.appendChild(row);
  });

  wrap.appendChild(legend);
  container.appendChild(wrap);
}

// Render SVG area chart of SoH over cycles with 80% line and sampling marker.
function renderAreaChart(containerId, cycles, sohs, height = 220, showMarker = true) {
  const container = document.getElementById(containerId);
  if (!container || !cycles || !cycles.length) return;
  while (container.firstChild) container.removeChild(container.firstChild);

  const width = 600;
  const pad = { top: 25, right: 25, bottom: 30, left: 45 };
  const minC = cycles[0];
  const maxC = cycles[cycles.length - 1];
  const minS = 50;
  const maxS = 105;

  const xScale = (c) => pad.left + ((c - minC) / (maxC - minC)) * (width - pad.left - pad.right);
  const yScale = (s) => pad.top + ((maxS - s) / (maxS - minS)) * (height - pad.top - pad.bottom);

  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("class", "svg-chart");

  const defs = document.createElementNS("http://www.w3.org/2000/svg", "defs");
  const grad = document.createElementNS("http://www.w3.org/2000/svg", "linearGradient");
  const gradId = "grad-area-" + Math.random().toString(36).substring(2, 8);
  grad.setAttribute("id", gradId);
  grad.setAttribute("x1", "0");
  grad.setAttribute("y1", "0");
  grad.setAttribute("x2", "0");
  grad.setAttribute("y2", "1");

  const stop1 = document.createElementNS("http://www.w3.org/2000/svg", "stop");
  stop1.setAttribute("offset", "0%");
  stop1.setAttribute("stop-color", "#22c55e");
  stop1.setAttribute("stop-opacity", "0.35");

  const stop2 = document.createElementNS("http://www.w3.org/2000/svg", "stop");
  stop2.setAttribute("offset", "100%");
  stop2.setAttribute("stop-color", "#22c55e");
  stop2.setAttribute("stop-opacity", "0.0");

  grad.appendChild(stop1);
  grad.appendChild(stop2);
  defs.appendChild(grad);
  svg.appendChild(defs);

  [60, 80, 100].forEach((yVal) => {
    const y = yScale(yVal);
    const line = document.createElementNS("http://www.w3.org/2000/svg", "line");
    line.setAttribute("x1", pad.left);
    line.setAttribute("y1", y);
    line.setAttribute("x2", width - pad.right);
    line.setAttribute("y2", y);
    line.setAttribute("stroke", "#14202c");
    line.setAttribute("stroke-width", "1");
    svg.appendChild(line);

    const txt = document.createElementNS("http://www.w3.org/2000/svg", "text");
    txt.setAttribute("x", pad.left - 6);
    txt.setAttribute("y", y + 3);
    txt.setAttribute("text-anchor", "end");
    txt.setAttribute("fill", "#64748b");
    txt.setAttribute("font-size", "10");
    txt.textContent = yVal + "%";
    svg.appendChild(txt);
  });

  const y80 = yScale(80);
  const line80 = document.createElementNS("http://www.w3.org/2000/svg", "line");
  line80.setAttribute("x1", pad.left);
  line80.setAttribute("y1", y80);
  line80.setAttribute("x2", width - pad.right);
  line80.setAttribute("y2", y80);
  line80.setAttribute("stroke", "#ef4444");
  line80.setAttribute("stroke-width", "1.5");
  line80.setAttribute("stroke-dasharray", "4 4");
  svg.appendChild(line80);

  const txt80 = document.createElementNS("http://www.w3.org/2000/svg", "text");
  txt80.setAttribute("x", width - pad.right);
  txt80.setAttribute("y", y80 - 4);
  txt80.setAttribute("text-anchor", "end");
  txt80.setAttribute("fill", "#ef4444");
  txt80.setAttribute("font-size", "9.5");
  txt80.setAttribute("font-weight", "600");
  txt80.textContent = "80% EOL";
  svg.appendChild(txt80);

  if (showMarker && minC <= 84 && maxC >= 84) {
    const x84 = xScale(84);
    const vline = document.createElementNS("http://www.w3.org/2000/svg", "line");
    vline.setAttribute("x1", x84);
    vline.setAttribute("y1", pad.top);
    vline.setAttribute("x2", x84);
    vline.setAttribute("y2", height - pad.bottom);
    vline.setAttribute("stroke", "#64748b");
    vline.setAttribute("stroke-width", "1");
    vline.setAttribute("stroke-dasharray", "3 3");
    svg.appendChild(vline);

    const vTxt = document.createElementNS("http://www.w3.org/2000/svg", "text");
    vTxt.setAttribute("x", x84 + 4);
    vTxt.setAttribute("y", pad.top + 10);
    vTxt.setAttribute("fill", "#8a94a6");
    vTxt.setAttribute("font-size", "9");
    vTxt.textContent = "logger sampling change";
    svg.appendChild(vTxt);
  }

  let linePathD = "";
  let areaPathD = `M ${xScale(cycles[0])} ${height - pad.bottom} `;
  cycles.forEach((c, idx) => {
    const x = xScale(c);
    const y = yScale(sohs[idx]);
    linePathD += (idx === 0 ? "M " : "L ") + `${x} ${y} `;
    areaPathD += `L ${x} ${y} `;
  });
  areaPathD += `L ${xScale(cycles[cycles.length - 1])} ${height - pad.bottom} Z`;

  const areaEl = document.createElementNS("http://www.w3.org/2000/svg", "path");
  areaEl.setAttribute("d", areaPathD);
  areaEl.setAttribute("fill", `url(#${gradId})`);
  svg.appendChild(areaEl);

  const lineEl = document.createElementNS("http://www.w3.org/2000/svg", "path");
  lineEl.setAttribute("d", linePathD);
  lineEl.setAttribute("fill", "none");
  lineEl.setAttribute("stroke", "#22c55e");
  lineEl.setAttribute("stroke-width", "2");
  svg.appendChild(lineEl);

  [minC, Math.round((minC + maxC) / 2), maxC].forEach((cVal) => {
    const x = xScale(cVal);
    const cTxt = document.createElementNS("http://www.w3.org/2000/svg", "text");
    cTxt.setAttribute("x", x);
    cTxt.setAttribute("y", height - pad.bottom + 16);
    cTxt.setAttribute("text-anchor", "middle");
    cTxt.setAttribute("fill", "#64748b");
    cTxt.setAttribute("font-size", "10");
    cTxt.textContent = "Cycle " + cVal;
    svg.appendChild(cTxt);
  });

  const hoverDot = document.createElementNS("http://www.w3.org/2000/svg", "circle");
  hoverDot.setAttribute("r", "4.5");
  hoverDot.setAttribute("fill", "#22c55e");
  hoverDot.setAttribute("stroke", "#ffffff");
  hoverDot.setAttribute("stroke-width", "1.5");
  hoverDot.style.display = "none";
  svg.appendChild(hoverDot);

  svg.addEventListener("mousemove", (e) => {
    const rect = svg.getBoundingClientRect();
    const mouseX = ((e.clientX - rect.left) / rect.width) * width;
    if (mouseX < pad.left || mouseX > width - pad.right) {
      hoverDot.style.display = "none";
      hideTooltip();
      return;
    }
    const cycleEstimate = minC + ((mouseX - pad.left) / (width - pad.left - pad.right)) * (maxC - minC);
    let closestIdx = 0;
    let minDiff = Infinity;
    cycles.forEach((c, i) => {
      const diff = Math.abs(c - cycleEstimate);
      if (diff < minDiff) {
        minDiff = diff;
        closestIdx = i;
      }
    });

    const cPoint = cycles[closestIdx];
    const sPoint = sohs[closestIdx];
    const x = xScale(cPoint);
    const y = yScale(sPoint);

    hoverDot.setAttribute("cx", x);
    hoverDot.setAttribute("cy", y);
    hoverDot.style.display = "block";
    showTooltip(e, [`Cycle ${cPoint}`, `SoH: ${Number(sPoint).toFixed(2)}%`]);
  });

  svg.addEventListener("mouseleave", () => {
    hoverDot.style.display = "none";
    hideTooltip();
  });

  container.appendChild(svg);
}

// Render sorted horizontal correlation bar chart with color coding and values.
function renderBarChart(containerId, corrObj) {
  const container = document.getElementById(containerId);
  if (!container || !corrObj) return;
  while (container.firstChild) container.removeChild(container.firstChild);

  const items = Object.keys(corrObj).map((key) => ({
    name: key.replace(/_/g, " "),
    val: corrObj[key],
    absVal: Math.abs(corrObj[key]),
  }));
  items.sort((a, b) => b.absVal - a.absVal);

  const wrap = document.createElement("div");
  wrap.className = "bar-chart-container";

  items.forEach((item) => {
    const row = document.createElement("div");
    row.className = "bar-row";

    const labelWrap = document.createElement("div");
    labelWrap.className = "bar-label-wrap";

    const nameSpan = document.createElement("span");
    nameSpan.className = "bar-name";
    nameSpan.textContent = item.name;

    const valSpan = document.createElement("span");
    valSpan.className = "bar-val";
    valSpan.textContent = (item.val >= 0 ? "+" : "") + Number(item.val).toFixed(3);

    labelWrap.appendChild(nameSpan);
    labelWrap.appendChild(valSpan);
    row.appendChild(labelWrap);

    const track = document.createElement("div");
    track.className = "bar-track";

    const fill = document.createElement("div");
    fill.className = "bar-fill";
    fill.style.width = Math.min(100, item.absVal * 100) + "%";
    fill.style.backgroundColor = item.val >= 0 ? "#22c55e" : "#ef4444";

    track.appendChild(fill);
    row.appendChild(track);
    wrap.appendChild(row);
  });

  container.appendChild(wrap);
}

// Render SVG dual-line chart comparing actual vs predicted SoH with holdout split.
function renderLineChart(containerId, cycles, actual, predicted, splitCycle = 485, height = 220) {
  const container = document.getElementById(containerId);
  if (!container || !cycles || !cycles.length) return;
  while (container.firstChild) container.removeChild(container.firstChild);

  const width = 600;
  const pad = { top: 25, right: 25, bottom: 30, left: 45 };
  const minC = cycles[0];
  const maxC = cycles[cycles.length - 1];
  const minS = 50;
  const maxS = 105;

  const xScale = (c) => pad.left + ((c - minC) / (maxC - minC)) * (width - pad.left - pad.right);
  const yScale = (s) => pad.top + ((maxS - s) / (maxS - minS)) * (height - pad.top - pad.bottom);

  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("class", "svg-chart");

  if (splitCycle != null && splitCycle >= minC && splitCycle <= maxC) {
    const xSplit = xScale(splitCycle);
    const holdoutRect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    holdoutRect.setAttribute("x", xSplit);
    holdoutRect.setAttribute("y", pad.top);
    holdoutRect.setAttribute("width", width - pad.right - xSplit);
    holdoutRect.setAttribute("height", height - pad.top - pad.bottom);
    holdoutRect.setAttribute("fill", "rgba(56, 189, 248, 0.06)");
    svg.appendChild(holdoutRect);

    const holdoutLabel = document.createElementNS("http://www.w3.org/2000/svg", "text");
    holdoutLabel.setAttribute("x", xSplit + 6);
    holdoutLabel.setAttribute("y", pad.top + 12);
    holdoutLabel.setAttribute("fill", "#38bdf8");
    holdoutLabel.setAttribute("font-size", "9.5");
    holdoutLabel.setAttribute("font-weight", "600");
    holdoutLabel.textContent = "Holdout (last 20%)";
    svg.appendChild(holdoutLabel);
  }

  [60, 80, 100].forEach((yVal) => {
    const y = yScale(yVal);
    const line = document.createElementNS("http://www.w3.org/2000/svg", "line");
    line.setAttribute("x1", pad.left);
    line.setAttribute("y1", y);
    line.setAttribute("x2", width - pad.right);
    line.setAttribute("y2", y);
    line.setAttribute("stroke", "#14202c");
    line.setAttribute("stroke-width", "1");
    svg.appendChild(line);

    const txt = document.createElementNS("http://www.w3.org/2000/svg", "text");
    txt.setAttribute("x", pad.left - 6);
    txt.setAttribute("y", y + 3);
    txt.setAttribute("text-anchor", "end");
    txt.setAttribute("fill", "#64748b");
    txt.setAttribute("font-size", "10");
    txt.textContent = yVal + "%";
    svg.appendChild(txt);
  });

  let actPathD = "";
  let predPathD = "";
  cycles.forEach((c, idx) => {
    const x = xScale(c);
    const yAct = yScale(actual[idx]);
    const yPred = yScale(predicted[idx]);
    actPathD += (idx === 0 ? "M " : "L ") + `${x} ${yAct} `;
    predPathD += (idx === 0 ? "M " : "L ") + `${x} ${yPred} `;
  });

  const actLine = document.createElementNS("http://www.w3.org/2000/svg", "path");
  actLine.setAttribute("d", actPathD);
  actLine.setAttribute("fill", "none");
  actLine.setAttribute("stroke", "#22c55e");
  actLine.setAttribute("stroke-width", "2");
  svg.appendChild(actLine);

  const predLine = document.createElementNS("http://www.w3.org/2000/svg", "path");
  predLine.setAttribute("d", predPathD);
  predLine.setAttribute("fill", "none");
  predLine.setAttribute("stroke", "#38bdf8");
  predLine.setAttribute("stroke-width", "1.5");
  predLine.setAttribute("stroke-dasharray", "4 3");
  svg.appendChild(predLine);

  const hoverDot = document.createElementNS("http://www.w3.org/2000/svg", "circle");
  hoverDot.setAttribute("r", "4.5");
  hoverDot.setAttribute("fill", "#38bdf8");
  hoverDot.setAttribute("stroke", "#ffffff");
  hoverDot.setAttribute("stroke-width", "1.5");
  hoverDot.style.display = "none";
  svg.appendChild(hoverDot);

  svg.addEventListener("mousemove", (e) => {
    const rect = svg.getBoundingClientRect();
    const mouseX = ((e.clientX - rect.left) / rect.width) * width;
    if (mouseX < pad.left || mouseX > width - pad.right) {
      hoverDot.style.display = "none";
      hideTooltip();
      return;
    }
    const cycleEstimate = minC + ((mouseX - pad.left) / (width - pad.left - pad.right)) * (maxC - minC);
    let closestIdx = 0;
    let minDiff = Infinity;
    cycles.forEach((c, i) => {
      const diff = Math.abs(c - cycleEstimate);
      if (diff < minDiff) {
        minDiff = diff;
        closestIdx = i;
      }
    });

    const cPoint = cycles[closestIdx];
    const aPoint = actual[closestIdx];
    const pPoint = predicted[closestIdx];
    const x = xScale(cPoint);
    const y = yScale(pPoint);

    hoverDot.setAttribute("cx", x);
    hoverDot.setAttribute("cy", y);
    hoverDot.style.display = "block";
    showTooltip(e, [
      `Cycle ${cPoint}`,
      `Actual: ${Number(aPoint).toFixed(2)}%`,
      `Predicted: ${Number(pPoint).toFixed(2)}%`,
    ]);
  });

  svg.addEventListener("mouseleave", () => {
    hoverDot.style.display = "none";
    hideTooltip();
  });

  container.appendChild(svg);
}

// Render SVG residual error plot across cycles with a zero reference line.
function renderResidualChart(containerId, cycles, actual, predicted, splitCycle = 485, height = 220) {
  const container = document.getElementById(containerId);
  if (!container || !cycles || !cycles.length) return;
  while (container.firstChild) container.removeChild(container.firstChild);

  const width = 600;
  const pad = { top: 25, right: 25, bottom: 30, left: 45 };
  const minC = cycles[0];
  const maxC = cycles[cycles.length - 1];
  const residuals = actual.map((act, i) => act - predicted[i]);
  const minR = -1.5;
  const maxR = 1.5;

  const xScale = (c) => pad.left + ((c - minC) / (maxC - minC)) * (width - pad.left - pad.right);
  const yScale = (r) => pad.top + ((maxR - r) / (maxR - minR)) * (height - pad.top - pad.bottom);

  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("class", "svg-chart");

  const yZero = yScale(0);
  const zeroLine = document.createElementNS("http://www.w3.org/2000/svg", "line");
  zeroLine.setAttribute("x1", pad.left);
  zeroLine.setAttribute("y1", yZero);
  zeroLine.setAttribute("x2", width - pad.right);
  zeroLine.setAttribute("y2", yZero);
  zeroLine.setAttribute("stroke", "#475569");
  zeroLine.setAttribute("stroke-width", "1");
  svg.appendChild(zeroLine);

  [-1, 0, 1].forEach((rVal) => {
    const y = yScale(rVal);
    const txt = document.createElementNS("http://www.w3.org/2000/svg", "text");
    txt.setAttribute("x", pad.left - 6);
    txt.setAttribute("y", y + 3);
    txt.setAttribute("text-anchor", "end");
    txt.setAttribute("fill", "#64748b");
    txt.setAttribute("font-size", "10");
    txt.textContent = (rVal > 0 ? "+" : "") + rVal + "%";
    svg.appendChild(txt);
  });

  let resPathD = "";
  cycles.forEach((c, idx) => {
    const x = xScale(c);
    const y = yScale(residuals[idx]);
    resPathD += (idx === 0 ? "M " : "L ") + `${x} ${y} `;
  });

  const resLine = document.createElementNS("http://www.w3.org/2000/svg", "path");
  resLine.setAttribute("d", resPathD);
  resLine.setAttribute("fill", "none");
  resLine.setAttribute("stroke", "#facc15");
  resLine.setAttribute("stroke-width", "1.5");
  svg.appendChild(resLine);

  container.appendChild(svg);
}

// Populate the recent predictions list card with newest history items.
function updateRecentPredictions(historyRows) {
  const container = document.getElementById("recent-predictions-list");
  if (!container) return;
  while (container.firstChild) container.removeChild(container.firstChild);

  if (!historyRows || !historyRows.length) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.textContent = "No predictions logged yet.";
    container.appendChild(empty);
    return;
  }

  const itemsToShow = historyRows.slice(0, 4);
  itemsToShow.forEach((row) => {
    const item = document.createElement("div");
    item.className = "recent-item";

    const left = document.createElement("div");
    left.className = "recent-left";
    const timeEl = document.createElement("span");
    timeEl.className = "recent-time";
    timeEl.textContent = row.created_at || "Recent";
    const sohEl = document.createElement("span");
    sohEl.className = "recent-soh";
    sohEl.textContent = Number(row.predicted_soh).toFixed(2) + "% SoH";
    left.appendChild(timeEl);
    left.appendChild(sohEl);

    const st = getHealthStatus(row.predicted_soh);
    const badge = document.createElement("span");
    badge.className = "badge-pill";
    badge.textContent = st.label;
    badge.style.color = st.color;
    badge.style.backgroundColor = st.bg;

    item.appendChild(left);
    item.appendChild(badge);
    container.appendChild(item);
  });
}

// Generate the 8 input fields with labels, ranges, and attributes dynamically.
function buildPredictForm(features, ranges) {
  const container = document.getElementById("predict-fields-container");
  if (!container || !features) return;
  while (container.firstChild) container.removeChild(container.firstChild);

  features.forEach((f) => {
    const grp = document.createElement("div");
    grp.className = "input-group";

    const lbl = document.createElement("label");
    lbl.className = "input-label";
    lbl.textContent = f.replace(/_/g, " ");

    const inp = document.createElement("input");
    inp.type = "number";
    inp.step = "any";
    inp.className = "input-box";
    inp.id = "inp-" + f;
    inp.name = f;

    const r = ranges[f] || [0, 0];
    const hint = document.createElement("span");
    hint.className = "input-hint";
    hint.textContent = `Training range: ${Number(r[0]).toFixed(3)} to ${Number(r[1]).toFixed(3)}`;

    grp.appendChild(lbl);
    grp.appendChild(inp);
    grp.appendChild(hint);
    container.appendChild(grp);
  });
}

// Fetch a random row from /api/sample and fill the predict form fields.
async function handleLoadSample() {
  const noteEl = document.getElementById("sample-note-text");
  const errEl = document.getElementById("predict-error-text");
  if (errEl) errEl.textContent = "";

  try {
    const data = await fetchJson("/api/sample");
    if (APP_CONFIG.features && data.values) {
      APP_CONFIG.features.forEach((f) => {
        const inp = document.getElementById("inp-" + f);
        if (inp && data.values[f] != null) {
          inp.value = data.values[f];
        }
      });
    }
    if (noteEl) {
      noteEl.textContent = `Loaded cycle ${data.cycle}, actual SoH ${Number(data.soh).toFixed(2)}%`;
    }
  } catch (err) {
    if (noteEl) noteEl.textContent = "Failed to load sample row.";
  }
}

// Update the phone mockup ring chart, status badge, and parameter grid.
function updatePhoneMockup(soh, submittedValues) {
  const valEl = document.getElementById("phone-soh-val");
  const labelEl = document.getElementById("phone-soh-status");
  const arcEl = document.getElementById("phone-ring-arc");

  if (valEl) valEl.textContent = Number(soh).toFixed(2) + "%";
  const st = getHealthStatus(soh);
  if (labelEl) {
    labelEl.textContent = st.label;
    labelEl.style.color = st.color;
  }

  if (arcEl) {
    const radius = 58;
    const circ = 2 * Math.PI * radius;
    const progress = Math.min(100, Math.max(0, soh)) / 100;
    arcEl.setAttribute("stroke-dasharray", `${progress * circ} ${circ}`);
    arcEl.setAttribute("stroke", st.color);
  }

  const setParam = (id, val, suffix = "") => {
    const el = document.getElementById(id);
    if (el) el.textContent = val != null ? Number(val).toFixed(2) + suffix : "--";
  };

  if (submittedValues) {
    setParam("phone-p-vavg", submittedValues["Average_Voltage"], " V");
    setParam("phone-p-iavg", submittedValues["Average_Current"], " A");
    setParam("phone-p-tmax", submittedValues["Maximum_Time"], " s");
    setParam("phone-p-mcount", submittedValues["Measurement_Count"]);
  }
}

// Submit form input values via POST /predict and update result panels.
async function handlePredictSubmit(event) {
  event.preventDefault();
  const errEl = document.getElementById("predict-error-text");
  if (errEl) errEl.textContent = "";

  const payload = {};
  let hasMissing = false;
  APP_CONFIG.features.forEach((f) => {
    const inp = document.getElementById("inp-" + f);
    const valStr = inp ? inp.value.trim() : "";
    if (valStr === "") hasMissing = true;
    payload[f] = Number(valStr);
  });

  if (hasMissing) {
    if (errEl) errEl.textContent = "Please fill in every field with a number.";
    return;
  }

  try {
    const res = await fetchJson("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    updatePhoneMockup(res.soh, payload);
    await loadDashboardData();
  } catch (err) {
    if (errEl) errEl.textContent = err.message || "Prediction error";
  }
}

// Render rows in the history table with formatted values and status badge pills.
function renderHistoryTable(rows) {
  const tbody = document.getElementById("history-table-body");
  if (!tbody) return;
  while (tbody.firstChild) tbody.removeChild(tbody.firstChild);

  if (!rows || !rows.length) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.setAttribute("colspan", "5");
    td.className = "empty-state";
    td.textContent = "No predictions saved yet.";
    tr.appendChild(td);
    tbody.appendChild(tr);
    return;
  }

  rows.forEach((r) => {
    const tr = document.createElement("tr");

    const tdId = document.createElement("td");
    tdId.textContent = "#" + r.id;

    const tdTime = document.createElement("td");
    tdTime.textContent = r.created_at || "--";

    const tdSoh = document.createElement("td");
    const st = getHealthStatus(r.predicted_soh);
    const badge = document.createElement("span");
    badge.className = "badge-pill";
    badge.textContent = Number(r.predicted_soh).toFixed(2) + "% " + st.label;
    badge.style.color = st.color;
    badge.style.backgroundColor = st.bg;
    tdSoh.appendChild(badge);

    const tdTimeMax = document.createElement("td");
    tdTimeMax.textContent = r.Maximum_Time != null ? Number(r.Maximum_Time).toFixed(1) + " s" : "--";

    const tdVolt = document.createElement("td");
    tdVolt.textContent = r.Average_Voltage != null ? Number(r.Average_Voltage).toFixed(4) + " V" : "--";

    tr.appendChild(tdId);
    tr.appendChild(tdTime);
    tr.appendChild(tdSoh);
    tr.appendChild(tdTimeMax);
    tr.appendChild(tdVolt);
    tbody.appendChild(tr);
  });
}

// Confirm with user, call POST /api/clear, and reset history views.
async function handleClearHistory() {
  const ok = window.confirm("Are you sure you want to delete all saved predictions?");
  if (!ok) return;

  try {
    await fetchJson("/api/clear", { method: "POST" });
    await loadDashboardData();
  } catch (err) {
    alert("Failed to clear history: " + err.message);
  }
}

// Render expanded analytics charts using cached analytics and trend data.
function renderAnalyticsSection() {
  if (!CACHED_ANALYTICS || !CACHED_TREND) return;
  renderAreaChart("analytics-area-chart", CACHED_TREND.cycle, CACHED_TREND.soh, 280, true);
  renderLineChart(
    "analytics-line-chart",
    CACHED_ANALYTICS.cycle,
    CACHED_ANALYTICS.actual,
    CACHED_ANALYTICS.predicted,
    CACHED_ANALYTICS.stats.split_cycle,
    280
  );
  renderResidualChart(
    "analytics-residual-chart",
    CACHED_ANALYTICS.cycle,
    CACHED_ANALYTICS.actual,
    CACHED_ANALYTICS.predicted,
    CACHED_ANALYTICS.stats.split_cycle,
    280
  );
  renderBarChart("analytics-bar-chart", CACHED_ANALYTICS.corr);
}

// Fetch analytics, trend, and history data simultaneously to populate the dashboard.
async function loadDashboardData() {
  try {
    const [analyticsData, trendData, historyData] = await Promise.all([
      fetchJson("/api/analytics"),
      fetchJson("/api/trend"),
      fetchJson("/history"),
    ]);

    CACHED_ANALYTICS = analyticsData;
    CACHED_TREND = trendData;
    LATEST_PREDICTIONS = historyData;

    const latestSoh = historyData && historyData.length ? historyData[0].predicted_soh : null;

    updateMetricCards(analyticsData.stats, latestSoh);
    renderBatteryHealthRing("ring-card-container", latestSoh, trendData.soh);
    renderAreaChart("area-chart-container", trendData.cycle, trendData.soh, 210, true);
    renderBarChart("bar-chart-container", analyticsData.corr);
    renderLineChart("line-chart-container", analyticsData.cycle, analyticsData.actual, analyticsData.predicted, analyticsData.stats.split_cycle, 210);
    updateRecentPredictions(historyData);
    renderHistoryTable(historyData);

    if (window.location.hash === "#analytics") {
      renderAnalyticsSection();
    }
  } catch (err) {
    console.error("Dashboard data load failed:", err);
  }
}

// Initialize application state, set up hash routing, and trigger initial data fetches.
function initApp() {
  const configEl = document.getElementById("config");
  if (configEl && configEl.textContent) {
    try {
      APP_CONFIG = JSON.parse(configEl.textContent);
    } catch (e) {
      console.error("Failed to parse config element:", e);
    }
  }

  buildPredictForm(APP_CONFIG.features, APP_CONFIG.ranges);

  const sampleBtn = document.getElementById("btn-load-sample");
  if (sampleBtn) sampleBtn.addEventListener("click", handleLoadSample);

  const predictForm = document.getElementById("predict-form");
  if (predictForm) predictForm.addEventListener("submit", handlePredictSubmit);

  const clearBtn = document.getElementById("btn-clear-history");
  if (clearBtn) clearBtn.addEventListener("click", handleClearHistory);

  window.addEventListener("hashchange", handleRouting);
  handleRouting();

  loadDashboardData();
}

document.addEventListener("DOMContentLoaded", initApp);
