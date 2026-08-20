const state = {
  trades: [],
  visibleTrades: [],
  daybook: [],
  rejected: [],
  monthly: [],
  yearly: [],
  universes: [],
  rawTrades: [],
  rawTradesLoaded: false,
  rawTradesSource: "none",
  rawTradesFilename: null,
  fastFilterMode: false,
  tmEnabled: false,
  tmStages: [
    { book_pct: 50, trigger_pct: 10, stoploss_pct: 0 },
    { book_pct: 50, trigger_pct: 20, stoploss_pct: 10 },
  ],
};

const form = document.querySelector("#backtestForm");
const universeSelect = document.querySelector("#universeSelect");
const symbolsInput = document.querySelector("#symbolsInput");
const symbolsField = document.querySelector("#symbolsField");
const runButton = document.querySelector("#runButton");
const downloadButton = document.querySelector("#downloadButton");
const jsonFileInput = document.querySelector("#jsonFileInput");
const loadJsonButton = document.querySelector("#loadJsonButton");
const saveJsonButton = document.querySelector("#saveJsonButton");
const modeBadge = document.querySelector("#modeBadge");
const fastModeToggle = document.querySelector("#fastModeToggle");
const savedFilesSelect = document.querySelector("#savedFilesSelect");
const loadServerFileBtn = document.querySelector("#loadServerFileBtn");
const generateRawBtn = document.querySelector("#generateRawBtn");
const cacheStatusText = document.querySelector("#cacheStatusText");
const resultSymbolFilter = document.querySelector("#resultSymbolFilter");
const resultSupertrendFilter = document.querySelector("#resultSupertrendFilter");
const resultOutcomeFilter = document.querySelector("#resultOutcomeFilter");
const resultExitFilter = document.querySelector("#resultExitFilter");
const clearResultFilters = document.querySelector("#clearResultFilters");
const toast = document.querySelector("#toast");
const themeToggleBtn = document.querySelector("#themeToggleBtn");
const themeIcon = document.querySelector("#themeIcon");
const themeText = document.querySelector("#themeText");

function initTheme() {
  const saved = localStorage.getItem("rsi_theme");
  const prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
  const initialTheme = saved || (prefersDark ? "dark" : "light");
  setTheme(initialTheme);
}

function setTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  document.body.classList.toggle("dark-theme", theme === "dark");
  localStorage.setItem("rsi_theme", theme);
  if (theme === "dark") {
    if (themeIcon) themeIcon.textContent = "☀️";
    if (themeText) themeText.textContent = "Light";
  } else {
    if (themeIcon) themeIcon.textContent = "🌙";
    if (themeText) themeText.textContent = "Dark";
  }
}

if (themeToggleBtn) {
  themeToggleBtn.addEventListener("click", () => {
    const current = document.documentElement.getAttribute("data-theme") || "light";
    setTheme(current === "dark" ? "light" : "dark");
  });
}

initTheme();

const formatCurrency = new Intl.NumberFormat("en-IN", {
  style: "currency",
  currency: "INR",
  maximumFractionDigits: 0,
});

const formatNumber = new Intl.NumberFormat("en-IN", {
  maximumFractionDigits: 2,
});

universeSelect.addEventListener("change", () => {
  updateUniverseControls();
  syncSidebarToFastFilters();
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  await runBacktest();
});

downloadButton.addEventListener("click", () => {
  if (!state.visibleTrades.length) return;
  const csv = tradesToCsv(state.visibleTrades);
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `monthly-rsi-backtest-${new Date().toISOString().slice(0, 10)}.csv`;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
});

// JSON file upload button
loadJsonButton.addEventListener("click", () => {
  jsonFileInput.click();
});

jsonFileInput.addEventListener("change", loadJsonFile);

// Save / Download JSON button
saveJsonButton.addEventListener("click", saveJsonResults);

// Toggle Fast Mode
fastModeToggle.addEventListener("change", () => {
  setFastMode(fastModeToggle.checked);
});

// Load from server JSON file
loadServerFileBtn.addEventListener("click", () => {
  const selected = savedFilesSelect.value;
  if (selected) {
    loadServerJsonFile(selected);
  } else {
    loadServerJsonFile("raw_trades.json");
  }
});

savedFilesSelect.addEventListener("change", () => {
  if (savedFilesSelect.value) {
    loadServerJsonFile(savedFilesSelect.value);
  }
});

// Generate All Raw Trades
generateRawBtn.addEventListener("click", generateFullUniverseRawTrades);

const applyResultFiltersBtn = document.querySelector("#applyResultFiltersBtn");
if (applyResultFiltersBtn) {
  applyResultFiltersBtn.addEventListener("click", applyResultFilters);
}

[resultSymbolFilter, resultSupertrendFilter, resultOutcomeFilter, resultExitFilter].forEach((control) => {
  control.addEventListener("change", applyResultFilters);
});
resultSymbolFilter.addEventListener("keydown", (e) => {
  if (e.key === "Enter") {
    e.preventDefault();
    applyResultFilters();
  }
});

clearResultFilters.addEventListener("click", () => {
  resultSymbolFilter.value = "";
  resultSupertrendFilter.value = "all";
  resultOutcomeFilter.value = "all";
  resultExitFilter.value = "all";
  applyResultFilters();
});

// Sync sidebar inputs to fast filter bar (do not auto-apply without clicking Apply)
const filterInputs = [
  "#minRsi", "#maxRsi", "#minClosePosition", "#minSignalReturn", "#minRoc6",
  "#minAboveSma12", "#totalCapital", "#riskPerTrade", "#maxPosition",
  "#maxTotalExposure", "#swingWindow", "#swingBuffer", "#minStopDistance",
  "#maxStopDistance", "#maxEntryGap", "#startDate", "#endDate", "#symbolsInput",
  "#completedOnly", "#supertrendExitEnabled"
];

filterInputs.forEach((selector) => {
  const el = document.querySelector(selector);
  if (el) {
    el.addEventListener("input", () => {
      syncSidebarToFastFilters();
    });
    el.addEventListener("change", () => {
      syncSidebarToFastFilters();
    });
  }
});

function triggerAutoFilter() {
  // Do not auto-apply filters on keystrokes/changes.
  // Filters are applied only when clicking the "Apply" button.
}

// Fast Filter Bar Elements & Two-Way Sync
const ffMinRsi = document.querySelector("#ffMinRsi");
const ffMaxRsi = document.querySelector("#ffMaxRsi");
const ffMinRoc6 = document.querySelector("#ffMinRoc6");
const ffMinScore = document.querySelector("#ffMinScore");
const ffMinAboveSma12 = document.querySelector("#ffMinAboveSma12");
const ffMinClosePos = document.querySelector("#ffMinClosePos");
const ffMinSignalRet = document.querySelector("#ffMinSignalRet");
const ffSupertrendDir = document.querySelector("#ffSupertrendDir");
const ffMinStop = document.querySelector("#ffMinStop");
const ffMaxStop = document.querySelector("#ffMaxStop");
const ffMaxEntryGap = document.querySelector("#ffMaxEntryGap");
const ffCapital = document.querySelector("#ffCapital");
const ffRiskPerTrade = document.querySelector("#ffRiskPerTrade");
const ffMaxPos = document.querySelector("#ffMaxPos");
const ffMaxExposure = document.querySelector("#ffMaxExposure");
const ffUniverse = document.querySelector("#ffUniverse");
const ffStartDate = document.querySelector("#ffStartDate");
const ffEndDate = document.querySelector("#ffEndDate");
const ffSymbolSearch = document.querySelector("#ffSymbolSearch");
const ffOutcome = document.querySelector("#ffOutcome");
const ffResetBtn = document.querySelector("#ffResetBtn");
const ffSaveFilteredBtn = document.querySelector("#ffSaveFilteredBtn");
const ffCountPill = document.querySelector("#ffCountPill");
const ffTimePill = document.querySelector("#ffTimePill");
const ffSubtitle = document.querySelector("#ffSubtitle");

// --- Multi-Stage Trade Management UI Elements ---
const sidebarTmEnabled = document.querySelector("#sidebarTmEnabled");
const ffTmEnabled = document.querySelector("#ffTmEnabled");
const resultsTmEnabled = document.querySelector("#resultsTmEnabled");
const sidebarTmContainer = document.querySelector("#sidebarTmStagesContainer");
const ffTmContainer = document.querySelector("#ffTmStagesContainer");
const resultsTmContainer = document.querySelector("#resultsTmStagesContainer");
const sidebarAddTmStageBtn = document.querySelector("#sidebarAddTmStageBtn");
const ffAddTmStageBtn = document.querySelector("#ffAddTmStageBtn");
const resultsAddTmStageBtn = document.querySelector("#resultsAddTmStageBtn");
const sidebarTmTotalQty = document.querySelector("#sidebarTmTotalQty");
const ffTmTotalQty = document.querySelector("#ffTmTotalQty");
const resultsTmTotalQty = document.querySelector("#resultsTmTotalQty");
const applyTradeManagementBtn = document.querySelector("#applyTradeManagementBtn");
const resetTradeManagementBtn = document.querySelector("#resetTradeManagementBtn");
const tmStatusPill = document.querySelector("#tmStatusPill");

function getTradeManagementEnabled() {
  return Boolean(
    (sidebarTmEnabled && sidebarTmEnabled.checked) ||
    (ffTmEnabled && ffTmEnabled.checked) ||
    (resultsTmEnabled && resultsTmEnabled.checked)
  );
}

function setTradeManagementEnabled(enabled) {
  state.tmEnabled = Boolean(enabled);
  if (sidebarTmEnabled) sidebarTmEnabled.checked = state.tmEnabled;
  if (ffTmEnabled) ffTmEnabled.checked = state.tmEnabled;
  if (resultsTmEnabled) resultsTmEnabled.checked = state.tmEnabled;
}

if (sidebarTmEnabled) {
  sidebarTmEnabled.addEventListener("change", () => {
    setTradeManagementEnabled(sidebarTmEnabled.checked);
  });
}

if (ffTmEnabled) {
  ffTmEnabled.addEventListener("change", () => {
    setTradeManagementEnabled(ffTmEnabled.checked);
    if (!state.fastFilterMode && state.rawTrades.length > 0) {
      setFastMode(true);
    }
  });
}

if (resultsTmEnabled) {
  resultsTmEnabled.addEventListener("change", () => {
    setTradeManagementEnabled(resultsTmEnabled.checked);
  });
}

if (sidebarAddTmStageBtn) {
  sidebarAddTmStageBtn.addEventListener("click", () => addTradeManagementStage());
}

if (ffAddTmStageBtn) {
  ffAddTmStageBtn.addEventListener("click", () => addTradeManagementStage());
}

if (resultsAddTmStageBtn) {
  resultsAddTmStageBtn.addEventListener("click", () => addTradeManagementStage());
}

if (applyTradeManagementBtn) {
  applyTradeManagementBtn.addEventListener("click", () => {
    applyTradeManagementPreview();
  });
}

if (resetTradeManagementBtn) {
  resetTradeManagementBtn.addEventListener("click", () => {
    resetTradeManagement();
  });
}

function addTradeManagementStage(stageData) {
  if (!stageData) {
    const currentTotal = state.tmStages.reduce((sum, s) => sum + (Number(s.book_pct) || 0), 0);
    const rem = Math.max(0, 100 - currentTotal);
    const lastStage = state.tmStages[state.tmStages.length - 1];
    const prevTrigger = lastStage ? Number(lastStage.trigger_pct) || 10 : 0;
    const nextTrigger = prevTrigger + 10;
    const nextSl = prevTrigger;
    stageData = { book_pct: rem > 0 ? rem : 25, trigger_pct: nextTrigger, stoploss_pct: nextSl };
  }
  state.tmStages.push(stageData);
  renderTradeManagementStages();
}

function removeTradeManagementStage(index) {
  if (state.tmStages.length <= 1) {
    showToast("At least one stage is required when trade management is enabled.");
    return;
  }
  state.tmStages.splice(index, 1);
  renderTradeManagementStages();
}

function updateStageField(index, field, value) {
  if (state.tmStages[index]) {
    state.tmStages[index][field] = Number(value);
    updateTradeManagementTotals();
  }
}

function updateTradeManagementTotals() {
  const totalBook = state.tmStages.reduce((sum, s) => sum + (Number(s.book_pct) || 0), 0);
  const text = `Total booked: ${totalBook}% / 100%`;
  
  [sidebarTmTotalQty, ffTmTotalQty, resultsTmTotalQty].forEach((el) => {
    if (el) {
      el.textContent = text;
      el.className = "tm-total-pill " + (totalBook === 100 ? "valid" : (totalBook < 100 ? "warning" : "error"));
    }
  });
}

// Expose handlers to window for inline onclick/oninput HTML bindings
window.updateStageField = updateStageField;
window.removeTradeManagementStage = removeTradeManagementStage;
window.addTradeManagementStage = addTradeManagementStage;

function renderTradeManagementStages() {
  const renderContainer = (container, isCompact) => {
    if (!container) return;
    container.innerHTML = state.tmStages
      .map((stage, idx) => `
        <div class="tm-stage-card" data-index="${idx}">
          <div class="tm-stage-header">
            <span class="tm-stage-badge">Level ${idx + 1}</span>
            <button type="button" class="tm-stage-remove" onclick="window.removeTradeManagementStage(${idx})" title="Remove stage">✕</button>
          </div>
          <div class="tm-stage-inputs">
            <div class="tm-stage-input-group">
              <label>Book Qty %</label>
              <input type="number" min="0" max="100" step="1" value="${stage.book_pct}" oninput="window.updateStageField(${idx}, 'book_pct', this.value)" />
            </div>
            <div class="tm-stage-input-group">
              <label>Trigger Gain %</label>
              <input type="number" min="0.1" max="1000" step="0.1" value="${stage.trigger_pct}" oninput="window.updateStageField(${idx}, 'trigger_pct', this.value)" />
            </div>
            <div class="tm-stage-input-group">
              <label>New SL %</label>
              <input type="number" min="-99" max="1000" step="0.1" value="${stage.stoploss_pct}" oninput="window.updateStageField(${idx}, 'stoploss_pct', this.value)" />
            </div>
          </div>
        </div>
      `)
      .join("");
  };

  renderContainer(sidebarTmContainer, true);
  renderContainer(ffTmContainer, false);
  renderContainer(resultsTmContainer, false);
  updateTradeManagementTotals();
}

function collectTradeManagementTargets() {
  return state.tmStages.map((s) => ({
    book_pct: Number(s.book_pct) || 0,
    trigger_pct: Number(s.trigger_pct) || 0,
    stoploss_pct: Number(s.stoploss_pct) || 0,
  }));
}

async function applyTradeManagementPreview() {
  const enabled = getTradeManagementEnabled();
  const targets = collectTradeManagementTargets();
  const btn = document.querySelector("#applyTradeManagementBtn");
  const originalText = btn ? btn.innerHTML : "⚡ Apply Trade Management";

  if (!state.rawTrades.length && !state.rawTradesFilename && !state.trades.length) {
    showToast("Please run a backtest first before applying Trade Management.");
    return;
  }

  if (btn) {
    btn.disabled = true;
    btn.textContent = "⚡ Replaying...";
  }
  if (tmStatusPill) {
    tmStatusPill.textContent = "Replaying Trade Management across all trades...";
  }

  const payload = collectPayload();
  const reqPayload = {
    ...payload,
    trade_management_enabled: enabled,
    trade_management_targets: targets,
    raw_trades: state.rawTrades.length ? state.rawTrades : null,
    filename: state.rawTrades.length ? null : (state.rawTradesFilename || "raw_trades.json"),
  };

  try {
    const started = performance.now();
    const res = await fetch("/api/backtest/trade-management-preview", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(reqPayload),
    });

    const data = await res.json();
    if (!res.ok) {
      throw new Error(formatApiError(data));
    }

    const elapsed = Math.round(performance.now() - started);
    state.trades = data.trades || [];
    state.visibleTrades = data.trades || [];
    state.daybook = data.daybook || [];
    state.rejected = data.rejected || [];
    state.monthly = data.monthly_analysis || [];
    state.yearly = data.yearly_analysis || [];

    renderMetrics(data.metrics);
    renderTrades(state.visibleTrades);
    renderDaybook(state.daybook);
    renderRejectedSignals(state.rejected, data.rejected_count || 0);
    populateExitReasonFilter(data.trades || []);
    applyResultFilters();
    renderPeriodTable("monthlyBody", "monthlyCountLabel", state.monthly, "months");
    renderPeriodTable("yearlyBody", "yearlyCountLabel", state.yearly, "years");
    renderSkipped(data);

    const dur = data.duration_ms || elapsed;
    document.querySelector("#runtimeLabel").textContent = `⚡ ${dur} ms (TM Replay)`;
    downloadButton.disabled = !state.visibleTrades.length;
    saveJsonButton.disabled = false;

    const statusMsg = `TM Replay 100% active: ${formatNumber.format(state.visibleTrades.length)} trades replayed in ${dur} ms (${enabled ? "TM ON" : "TM OFF"})`;
    if (tmStatusPill) tmStatusPill.textContent = `✓ ${statusMsg}`;
    showToast(statusMsg);
  } catch (err) {
    console.error("TM Preview error:", err);
    showToast(err.message || "Trade Management replay failed.");
    if (tmStatusPill) tmStatusPill.textContent = "Replay failed";
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.innerHTML = originalText;
    }
  }
}

function resetTradeManagement() {
  setTradeManagementEnabled(false);
  state.tmStages = [
    { book_pct: 50, trigger_pct: 10, stoploss_pct: 0 },
    { book_pct: 50, trigger_pct: 20, stoploss_pct: 10 },
  ];
  renderTradeManagementStages();
  applyTradeManagementPreview();
}

window.removeTradeManagementStage = removeTradeManagementStage;
window.updateStageField = updateStageField;
window.renderTradeManagementStages = renderTradeManagementStages;
window.addTradeManagementStage = addTradeManagementStage;
window.applyTradeManagementPreview = applyTradeManagementPreview;
window.resetTradeManagement = resetTradeManagement;

function syncFastFiltersToSidebar() {
  if (ffMinRsi) document.querySelector("#minRsi").value = ffMinRsi.value;
  if (ffMaxRsi) document.querySelector("#maxRsi").value = ffMaxRsi.value;
  if (ffMinRoc6) document.querySelector("#minRoc6").value = ffMinRoc6.value;
  if (ffMinScore) document.querySelector("#minScore").value = ffMinScore.value;
  if (ffMinAboveSma12) document.querySelector("#minAboveSma12").value = ffMinAboveSma12.value;
  if (ffMinClosePos) document.querySelector("#minClosePosition").value = ffMinClosePos.value;
  if (ffMinSignalRet) document.querySelector("#minSignalReturn").value = ffMinSignalRet.value;
  if (ffMinStop) document.querySelector("#minStopDistance").value = ffMinStop.value;
  if (ffMaxStop) document.querySelector("#maxStopDistance").value = ffMaxStop.value;
  if (ffMaxEntryGap) document.querySelector("#maxEntryGap").value = ffMaxEntryGap.value;
  if (ffCapital) document.querySelector("#totalCapital").value = ffCapital.value;
  if (ffRiskPerTrade) document.querySelector("#riskPerTrade").value = ffRiskPerTrade.value;
  if (ffMaxPos) document.querySelector("#maxPosition").value = ffMaxPos.value;
  if (ffMaxExposure) document.querySelector("#maxTotalExposure").value = ffMaxExposure.value;
  if (ffUniverse) {
    universeSelect.value = ffUniverse.value;
    updateUniverseControls();
  }
  if (ffStartDate) document.querySelector("#startDate").value = ffStartDate.value;
  if (ffEndDate) document.querySelector("#endDate").value = ffEndDate.value;
  if (ffSymbolSearch) {
    resultSymbolFilter.value = ffSymbolSearch.value;
  }
  if (ffOutcome) {
    resultOutcomeFilter.value = ffOutcome.value;
  }
  if (ffTmEnabled) {
    setTradeManagementEnabled(ffTmEnabled.checked);
  }
}

function syncSidebarToFastFilters() {
  if (ffMinRsi) ffMinRsi.value = document.querySelector("#minRsi").value;
  if (ffMaxRsi) ffMaxRsi.value = document.querySelector("#maxRsi").value;
  if (ffMinRoc6) ffMinRoc6.value = document.querySelector("#minRoc6").value;
    if (ffMinScore) ffMinScore.value = document.querySelector("#minScore").value;
  if (ffMinAboveSma12) ffMinAboveSma12.value = document.querySelector("#minAboveSma12").value;
  if (ffMinClosePos) ffMinClosePos.value = document.querySelector("#minClosePosition").value;
  if (ffMinSignalRet) ffMinSignalRet.value = document.querySelector("#minSignalReturn").value;
  if (ffMinStop) ffMinStop.value = document.querySelector("#minStopDistance").value;
  if (ffMaxStop) ffMaxStop.value = document.querySelector("#maxStopDistance").value;
  if (ffMaxEntryGap) ffMaxEntryGap.value = document.querySelector("#maxEntryGap").value;
  if (ffCapital) ffCapital.value = document.querySelector("#totalCapital").value;
  if (ffRiskPerTrade) ffRiskPerTrade.value = document.querySelector("#riskPerTrade").value;
  if (ffMaxPos) ffMaxPos.value = document.querySelector("#maxPosition").value;
  if (ffMaxExposure) ffMaxExposure.value = document.querySelector("#maxTotalExposure").value;
  if (ffUniverse) ffUniverse.value = universeSelect.value;
  if (ffStartDate) ffStartDate.value = document.querySelector("#startDate").value;
  if (ffEndDate) ffEndDate.value = document.querySelector("#endDate").value;
  if (sidebarTmEnabled) {
    setTradeManagementEnabled(sidebarTmEnabled.checked);
  }
}

const ffInputs = [
  ffMinRsi, ffMaxRsi, ffMinRoc6, ffMinScore, ffMinAboveSma12, ffMinClosePos,
  ffMinSignalRet, ffSupertrendDir, ffMinStop, ffMaxStop, ffMaxEntryGap,
  ffCapital, ffRiskPerTrade, ffMaxPos, ffMaxExposure, ffUniverse,
  ffStartDate, ffEndDate, ffSymbolSearch, ffOutcome
];

ffInputs.forEach((el) => {
  if (el) {
    el.addEventListener("input", () => {
      syncFastFiltersToSidebar();
      if (!state.fastFilterMode && state.rawTrades.length > 0) {
        setFastMode(true);
      }
    });
    el.addEventListener("change", () => {
      syncFastFiltersToSidebar();
      if (!state.fastFilterMode && state.rawTrades.length > 0) {
        setFastMode(true);
      }
    });
  }
});

const applyFastFiltersBtn = document.querySelector("#applyFastFiltersBtn");
if (applyFastFiltersBtn) {
  applyFastFiltersBtn.addEventListener("click", () => {
    syncFastFiltersToSidebar();
    applyFastFilters();
  });
}

if (ffResetBtn) {
  ffResetBtn.addEventListener("click", () => {
    setDefaultLenientFilters();
    applyResultFilters();
    if (state.fastFilterMode && (state.rawTrades.length > 0 || state.rawTradesFilename)) {
      applyFastFilters();
    }
    showToast("Filters reset to default values.");
  });
}

if (ffSaveFilteredBtn) {
  ffSaveFilteredBtn.addEventListener("click", saveJsonResults);
}

loadSymbols();
loadSavedFileList();
updateUniverseControls();
renderTradeManagementStages();
syncSidebarToFastFilters();
setLoading(false);

function setDefaultLenientFilters() {
  document.querySelector("#minRsi").value = "50";
  document.querySelector("#maxRsi").value = "85";
  document.querySelector("#minClosePosition").value = "50";
  document.querySelector("#minSignalReturn").value = "0";
  document.querySelector("#minRoc6").value = "0";
  document.querySelector("#minAboveSma12").value = "0";
  document.querySelector("#minStopDistance").value = "3";
  document.querySelector("#maxStopDistance").value = "35";
  document.querySelector("#maxEntryGap").value = "10";
  document.querySelector("#startDate").value = "";
  document.querySelector("#endDate").value = "";
  if (ffSupertrendDir) ffSupertrendDir.value = "Green";
  if (ffSymbolSearch) ffSymbolSearch.value = "";
  if (ffOutcome) ffOutcome.value = "all";
  setTradeManagementEnabled(false);
  state.tmStages = [
    { book_pct: 50, trigger_pct: 10, stoploss_pct: 0 },
    { book_pct: 50, trigger_pct: 20, stoploss_pct: 10 },
  ];
  renderTradeManagementStages();
  syncSidebarToFastFilters();
}

function applySettingsToForm(settings) {
  if (!settings || typeof settings !== "object") return;
  if (settings.min_rsi !== undefined) document.querySelector("#minRsi").value = settings.min_rsi;
  if (settings.max_rsi !== undefined) document.querySelector("#maxRsi").value = settings.max_rsi;
  if (settings.min_signal_close_position_pct !== undefined) document.querySelector("#minClosePosition").value = settings.min_signal_close_position_pct;
  if (settings.min_signal_return_pct !== undefined) document.querySelector("#minSignalReturn").value = settings.min_signal_return_pct;
  if (settings.min_roc6_pct !== undefined) document.querySelector("#minRoc6").value = settings.min_roc6_pct;
  if (settings.min_close_above_sma12_pct !== undefined) document.querySelector("#minAboveSma12").value = settings.min_close_above_sma12_pct;
  if (settings.min_stop_distance_pct !== undefined) document.querySelector("#minStopDistance").value = settings.min_stop_distance_pct;
  if (settings.max_stop_distance_pct !== undefined) document.querySelector("#maxStopDistance").value = settings.max_stop_distance_pct;
  if (settings.max_entry_gap_pct !== undefined) document.querySelector("#maxEntryGap").value = settings.max_entry_gap_pct;
  if (settings.total_capital !== undefined) document.querySelector("#totalCapital").value = settings.total_capital;
  if (settings.risk_per_trade_pct !== undefined) document.querySelector("#riskPerTrade").value = settings.risk_per_trade_pct;
  if (settings.max_position_pct !== undefined) document.querySelector("#maxPosition").value = settings.max_position_pct;
  if (settings.max_total_exposure_pct !== undefined) document.querySelector("#maxTotalExposure").value = settings.max_total_exposure_pct;
  if (settings.universe) {
    universeSelect.value = settings.universe;
    updateUniverseControls();
  }
  if (settings.start_date) document.querySelector("#startDate").value = settings.start_date;
  if (settings.end_date) document.querySelector("#endDate").value = settings.end_date;
  if (settings.trade_management_enabled !== undefined) {
    setTradeManagementEnabled(settings.trade_management_enabled);
  }
  if (Array.isArray(settings.trade_management_targets) && settings.trade_management_targets.length) {
    state.tmStages = settings.trade_management_targets.map((t) => ({
      book_pct: Number(t.book_pct) || 0,
      trigger_pct: Number(t.trigger_pct) || 0,
      stoploss_pct: Number(t.stoploss_pct) || 0,
    }));
    renderTradeManagementStages();
  }
  syncSidebarToFastFilters();
}

async function loadSymbols() {
  try {
    const response = await fetch("/api/symbols");
    const data = await response.json();
    state.universes = data.universes || [];
    updateUniverseOptions();
    document.querySelector("#symbolCount").textContent = `${formatNumber.format(data.count)} symbols`;
    document.querySelector("#dataStatus").textContent = data.count ? "Ready" : "No files";
  } catch (error) {
    document.querySelector("#symbolCount").textContent = "Unavailable";
    document.querySelector("#dataStatus").textContent = "Error";
    showToast(error.message || "Could not load symbols.");
  }
}

async function loadSavedFileList() {
  try {
    const res = await fetch("/api/raw-trades/list");
    const data = await res.json();
    const files = data.files || [];
    savedFilesSelect.innerHTML = '<option value="">-- Load Server JSON --</option>';
    files.forEach((f) => {
      const opt = document.createElement("option");
      opt.value = f.filename;
      opt.textContent = `${f.filename} (${f.size_kb} KB)`;
      savedFilesSelect.appendChild(opt);
    });
  } catch (err) {
    console.error("Failed to load server files list:", err);
  }
}

function setFastMode(enabled) {
  state.fastFilterMode = enabled;
  fastModeToggle.checked = enabled;
  if (enabled) {
    modeBadge.className = "mode-badge json-mode";
    modeBadge.textContent = "⚡ Fast JSON";
    runButton.textContent = "⚡ Apply Filters";
  } else {
    modeBadge.className = "mode-badge csv-mode";
    modeBadge.textContent = "🔄 Direct CSV";
    runButton.textContent = "Run backtest";
  }
}

async function loadJsonFile(event) {
  const file = event.target.files[0];
  if (!file) return;

  const reader = new FileReader();
  reader.onload = async function (e) {
    try {
      const contents = e.target.result;
      const parsed = JSON.parse(contents);
      let rawList = [];

      if (Array.isArray(parsed)) {
        rawList = parsed;
      } else if (parsed && typeof parsed === "object") {
        rawList = parsed.raw_trades || parsed.signals || parsed.trades || parsed.data || [];
      }

      if (!rawList.length) {
        showToast("No trade signals found in JSON file.");
        return;
      }

      state.rawTrades = rawList;
      state.rawTradesLoaded = true;
      state.rawTradesSource = "file";
      state.rawTradesFilename = file.name;

      // Save to server cache in background
      try {
        await fetch("/api/raw-trades/save", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            raw_trades: rawList,
            filename: file.name,
            metadata: parsed.metadata || parsed.settings || {},
          }),
        });
        await loadSavedFileList();
        savedFilesSelect.value = file.name;
      } catch (err) {
        console.warn("Could not save uploaded JSON to server cache:", err);
      }

      // Default universe to 'all' so no symbols are excluded
      universeSelect.value = "all";
      if (ffUniverse) ffUniverse.value = "all";
      updateUniverseControls();

      if (parsed.settings || parsed.metadata) {
        applySettingsToForm(parsed.settings || parsed.metadata);
      } else {
        setDefaultLenientFilters();
      }

      setFastMode(true);
      saveJsonButton.disabled = false;

      cacheStatusText.textContent = `Loaded ${formatNumber.format(rawList.length)} trades from ${file.name}`;
      showToast(`Loaded ${formatNumber.format(rawList.length)} trades from ${file.name}. Applying filters...`);

      await applyFastFilters();
    } catch (err) {
      showToast(`Error parsing JSON file: ${err.message}`);
      console.error(err);
    } finally {
      event.target.value = "";
    }
  };
  reader.readAsText(file);
}

async function loadServerJsonFile(filename) {
  setLoading(true);
  try {
    const res = await fetch(`/api/raw-trades/load/${encodeURIComponent(filename)}`);
    if (!res.ok) {
      throw new Error(`Server file not found: ${filename}`);
    }
    const data = await res.json();
    state.rawTrades = data.raw_trades || [];
    state.rawTradesLoaded = true;
    state.rawTradesSource = "server";
    state.rawTradesFilename = filename;
    savedFilesSelect.value = filename;

    // Default universe to 'all'
    universeSelect.value = "all";
    if (ffUniverse) ffUniverse.value = "all";
    updateUniverseControls();

    if (data.metadata && Object.keys(data.metadata).length > 0) {
      applySettingsToForm(data.metadata);
    } else {
      setDefaultLenientFilters();
    }

    setFastMode(true);
    saveJsonButton.disabled = false;

    cacheStatusText.textContent = `Server: ${filename} (${formatNumber.format(state.rawTrades.length)} trades)`;
    showToast(`Loaded ${formatNumber.format(state.rawTrades.length)} trades from ${filename}. Applying filters...`);

    await applyFastFilters();
  } catch (err) {
    showToast(err.message || "Failed to load server JSON file.");
  } finally {
    setLoading(false);
  }
}

function saveJsonResults() {
  const tradesToExport = state.rawTrades.length ? state.rawTrades : state.trades;
  if (!tradesToExport.length) {
    showToast("No trades available to save.");
    return;
  }

  const payload = {
    raw_trades: tradesToExport,
    count: tradesToExport.length,
    exported_at: new Date().toISOString(),
    settings: collectPayload(),
  };

  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  const ts = new Date().toISOString().slice(0, 10);
  link.href = url;
  link.download = `raw_trades_${ts}.json`;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
  showToast(`Exported ${formatNumber.format(tradesToExport.length)} trades as JSON.`);
}

async function generateFullUniverseRawTrades() {
  generateRawBtn.disabled = true;
  generateRawBtn.textContent = "⏳ Generating (Scanning symbols)...";
  setLoading(true);

  try {
    const universe = universeSelect.value;
    const res = await fetch("/api/raw-trades/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        universe,
        all_symbols: universe === "all",
        symbols: universe === "custom" ? parseSymbols(symbolsInput.value) : null,
        filename: "raw_trades.json",
      }),
    });

    const data = await res.json();
    if (!res.ok) {
      throw new Error(formatApiError(data));
    }

    showToast(`Generated ${formatNumber.format(data.count)} raw trades in ${data.duration_seconds}s! Loading into memory...`);
    await loadSavedFileList();
    await loadServerJsonFile("raw_trades.json");
  } catch (err) {
    showToast(err.message || "Failed to generate raw trades.");
  } finally {
    generateRawBtn.disabled = false;
    generateRawBtn.textContent = "⚡ Generate All Raw Trades";
    setLoading(false);
  }
}

function collectPayload() {
  const universe = universeSelect.value;
  return {
    universe,
    all_symbols: universe === "all",
    start_date: nullableText(document.querySelector("#startDate").value),
    end_date: nullableText(document.querySelector("#endDate").value),
    completed_months_only: document.querySelector("#completedOnly").checked,
    symbols: universe === "custom" ? parseSymbols(symbolsInput.value) : null,
    swing_window: Number(document.querySelector("#swingWindow").value),
    swing_buffer_pct: Number(document.querySelector("#swingBuffer").value),
    min_rsi: Number(document.querySelector("#minRsi").value),
    max_rsi: Number(document.querySelector("#maxRsi").value),
    rsi_exit_below: Number(document.querySelector("#rsiExitBelow").value),
    min_signal_close_position_pct: Number(document.querySelector("#minClosePosition").value),
    min_signal_return_pct: Number(document.querySelector("#minSignalReturn").value),
    max_entry_gap_pct: Number(document.querySelector("#maxEntryGap").value),
    min_stop_distance_pct: Number(document.querySelector("#minStopDistance").value),
    max_stop_distance_pct: Number(document.querySelector("#maxStopDistance").value),
    rsi_exit_trail_points: Number(document.querySelector("#rsiExitTrailPoints").value),
    supertrend_exit_enabled: document.querySelector("#supertrendExitEnabled").checked,
    min_roc6_pct: Number(document.querySelector("#minRoc6").value),
    min_score: Number(document.querySelector("#minScore").value),
    min_close_above_sma12_pct: Number(document.querySelector("#minAboveSma12").value),
    supertrend_period: Number(document.querySelector("#supertrendPeriod").value),
    supertrend_multiplier: Number(document.querySelector("#supertrendMultiplier").value),
    partial_exit_qty_pct: 0,
    partial_exit_profit_pct: 0,
    partial_stop_profit_pct: 0,
    trade_management_enabled: getTradeManagementEnabled(),
    trade_management_targets: collectTradeManagementTargets(),
    target_pct: Number(document.querySelector("#target").value),
    total_capital: Number(document.querySelector("#totalCapital").value),
    risk_per_trade_pct: Number(document.querySelector("#riskPerTrade").value),
    max_position_pct: Number(document.querySelector("#maxPosition").value),
    max_total_exposure_pct: Number(document.querySelector("#maxTotalExposure").value),
    commission_pct: Number(document.querySelector("#commissionPct").value),
    slippage_pct: Number(document.querySelector("#slippagePct").value),
    max_symbols: nullableNumber(document.querySelector("#maxSymbols").value),
  };
}

async function applyFastFilters() {
  const payload = collectPayload();
  const simulateReq = {
    ...payload,
    raw_trades: state.rawTrades.length ? state.rawTrades : null,
    filename: state.rawTrades.length ? null : (state.rawTradesFilename || "raw_trades.json"),
  };

  setLoading(true);
  try {
    const res = await fetch("/api/raw-trades/simulate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(simulateReq),
    });

    const data = await res.json();
    if (!res.ok) {
      throw new Error(formatApiError(data));
    }

    state.trades = data.trades || [];
    state.visibleTrades = data.trades || [];
    state.daybook = data.daybook || [];
    state.rejected = data.rejected || [];
    state.monthly = data.monthly_analysis || [];
    state.yearly = data.yearly_analysis || [];

    renderMetrics(data.metrics);
    renderTrades(state.visibleTrades);
    renderDaybook(state.daybook);
    renderRejectedSignals(state.rejected, data.rejected_count || 0);
    populateExitReasonFilter(data.trades || []);
    applyResultFilters();
    renderPeriodTable("monthlyBody", "monthlyCountLabel", state.monthly, "months");
    renderPeriodTable("yearlyBody", "yearlyCountLabel", state.yearly, "years");
    renderSkipped(data);

    document.querySelector("#runtimeLabel").textContent = `⚡ ${data.duration_ms} ms (Fast)`;
    downloadButton.disabled = !state.visibleTrades.length;
    saveJsonButton.disabled = false;
    cacheStatusText.textContent = `Filtered ${formatNumber.format(state.visibleTrades.length)} trades from ${formatNumber.format(data.raw_trades_count || state.rawTrades.length)} raw (${data.duration_ms}ms)`;

    if (ffCountPill) {
      ffCountPill.textContent = `${formatNumber.format(state.visibleTrades.length)} / ${formatNumber.format(data.raw_trades_count || state.rawTrades.length)} trades`;
    }
    if (ffTimePill) {
      ffTimePill.textContent = `⚡ ${data.duration_ms} ms`;
    }
    if (ffSubtitle) {
      ffSubtitle.textContent = `Instant Filter: ${formatNumber.format(state.visibleTrades.length)} trades generated in ${data.duration_ms} ms`;
    }
    const actual = (data.metrics && data.metrics.actual_traded) ? data.metrics.actual_traded : (data.metrics || {});
    showToast(`Filtered: ${formatNumber.format(state.visibleTrades.length)} trades simulated in ${data.duration_ms} ms.`);
  } catch (err) {
    console.error("Fast filtering error:", err);
    showToast(err.message || "Fast filtering failed.");
  } finally {
    setLoading(false);
  }
}

async function runBacktest() {
  const payload = collectPayload();
  setLoading(true);
  try {
    const response = await fetch("/api/backtest", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(formatApiError(data));
    }
    state.trades = data.trades || [];
    state.visibleTrades = data.trades || [];
    state.daybook = data.daybook || [];
    state.rejected = data.rejected || [];
    state.monthly = data.monthly_analysis || [];
    state.yearly = data.yearly_analysis || [];
    
    if (data.raw_trades && data.raw_trades.length) {
      state.rawTrades = data.raw_trades;
      state.rawTradesLoaded = true;
      state.rawTradesFilename = "raw_trades.json";
      saveJsonButton.disabled = false;
      cacheStatusText.textContent = `Cached ${formatNumber.format(data.raw_trades_count || data.raw_trades.length)} raw trades in memory`;
    }

    renderMetrics(data.metrics);
    renderTrades(state.visibleTrades);
    renderDaybook(state.daybook);
    renderRejectedSignals(state.rejected, data.rejected_count || 0);
    populateExitReasonFilter(data.trades || []);
    applyResultFilters();
    renderPeriodTable("monthlyBody", "monthlyCountLabel", state.monthly, "months");
    renderPeriodTable("yearlyBody", "yearlyCountLabel", state.yearly, "years");
    renderSkipped(data);
    document.querySelector("#runtimeLabel").textContent = `${data.duration_ms} ms`;
    downloadButton.disabled = !state.visibleTrades.length;
    saveJsonButton.disabled = false;

    if (ffCountPill) {
      ffCountPill.textContent = `${formatNumber.format(state.visibleTrades.length)} / ${formatNumber.format(data.raw_trades_count || (data.trades ? data.trades.length : 0))} trades`;
    }
    if (ffTimePill) {
      ffTimePill.textContent = `⚡ ${data.duration_ms} ms`;
    }
    if (ffSubtitle) {
      ffSubtitle.textContent = `Loaded ${formatNumber.format(data.raw_trades_count || data.trades.length)} trades into raw cache (${data.duration_ms} ms)`;
    }

    const actual = (data.metrics && data.metrics.actual_traded) ? data.metrics.actual_traded : (data.metrics || {});
    showToast(
      `Backtest complete: ${formatNumber.format(actual.total_trades || 0)} trades, ${formatNumber.format(actual.rejected_candidates || 0)} rejected in ${data.duration_ms || 0} ms.`,
    );
    loadSavedFileList();
  } catch (error) {
    console.error("Backtest error:", error);
    showToast(error.message || "Backtest failed.");
  } finally {
    setLoading(false);
  }
}

function parseSymbols(value) {
  return value
    .split(/[\s,]+/)
    .map((symbol) => symbol.trim().toUpperCase())
    .filter(Boolean);
}

function nullableText(value) {
  return value ? value : null;
}

function nullableNumber(value) {
  if (value === null || value === undefined || value === "") return null;
  const numeric = Number(value);
  return Number.isFinite(numeric) ? numeric : null;
}

function updateUniverseControls() {
  const isCustom = universeSelect.value === "custom";
  symbolsInput.disabled = !isCustom;
  symbolsField.classList.toggle("is-muted", !isCustom);
}

function updateUniverseOptions() {
  if (!state.universes.length) return;
  const labels = new Map(
    state.universes.map((item) => {
      const count = item.matched_count;
      const suffix = Number.isFinite(count) ? ` (${formatNumber.format(count)})` : "";
      return [item.key, `${item.label}${suffix}`];
    }),
  );
  [...universeSelect.options].forEach((option) => {
    option.textContent = labels.get(option.value) || option.textContent;
  });
}

function setSafeText(selector, text) {
  const el = document.querySelector(selector);
  if (el) {
    el.textContent = text;
  }
}

function renderMetrics(metrics) {
  if (!metrics) return;
  const actual = metrics.actual_traded || metrics;
  const allTrades =
    metrics.all_trades ||
    metrics.all_signals ||
    buildAllSignalMetricsFallback(metrics, metrics.rejected_candidates || 0);

  renderMetricScope("actual", actual, false);
  renderMetricScope("all", allTrades, true);
}

function buildAllSignalMetricsFallback(metrics, rejected) {
  const total = (metrics.total_trades || 0) + rejected;
  return {
    ...metrics,
    total_trades: total,
    rejected_candidates: rejected,
    target_misses: total - (metrics.target_hits || 0),
    non_wins: total - (metrics.wins || 0),
    target_hit_rate_pct: total ? roundForDisplay(((metrics.target_hits || 0) / total) * 100) : 0,
    win_rate_pct: total ? roundForDisplay(((metrics.wins || 0) / total) * 100) : 0,
    average_return_pct: total ? roundForDisplay((metrics.sum_return_pct || 0) / total) : 0,
  };
}

function renderMetricScope(prefix, metrics, includeExtraTaken) {
  if (!metrics) return;
  setSafeText(`#${prefix}MetricPnl`, formatCurrency.format(metrics.total_pnl || 0));
  setSafeText(`#${prefix}MetricTrades`, formatNumber.format(metrics.total_trades || 0));
  setSafeText(`#${prefix}MetricTargetHit`, `${metrics.target_hit_rate_pct || 0}%`);
  setSafeText(`#${prefix}MetricWinRate`, `${metrics.win_rate_pct || 0}%`);
  setSafeText(`#${prefix}MetricAvgReturn`, `${metrics.average_return_pct || 0}%`);
  setSafeText(`#${prefix}MetricEquity`, formatCurrency.format(metrics.ending_equity || 0));
  setSafeText(`#${prefix}MetricCapitalReturn`, `${metrics.return_on_capital_pct || 0}%`);
  setSafeText(`#${prefix}MetricDrawdown`, `${metrics.max_drawdown_pct || 0}%`);
  setSafeText(`#${prefix}MetricFees`, formatCurrency.format(metrics.total_fees || 0));
  setSafeText(`#${prefix}MetricWinRateCount`, winLossLabel(metrics));
  setSafeText(`#${prefix}MetricTargetHitCount`, targetHitLabel(metrics));

  if (includeExtraTaken) {
    setSafeText(`#${prefix}MetricExtraTaken`, formatNumber.format(metrics.extra_trades || 0));
  }
}

function winLossLabel(metrics) {
  const parts = [
    `${formatNumber.format(metrics.wins || 0)} W`,
    `${formatNumber.format(metrics.losses || 0)} L`,
  ];
  if (metrics.flats) {
    parts.push(`${formatNumber.format(metrics.flats)} flat`);
  }
  return parts.join(" / ");
}

function targetHitLabel(metrics) {
  return `${formatNumber.format(metrics.target_hits || 0)} hit / ${formatNumber.format(
    metrics.target_misses || 0,
  )} not`;
}

function roundForDisplay(value) {
  return Math.round(value * 100) / 100;
}

function applyResultFilters() {
  const symbolQuery = resultSymbolFilter.value.trim().toUpperCase();
  const supertrend = resultSupertrendFilter.value;
  const outcome = resultOutcomeFilter.value;
  const exitReason = resultExitFilter.value;

  state.visibleTrades = state.trades.filter((trade) => {
    const direction = String(trade.signal_supertrend_direction || "").toLowerCase();
    const symbolMatches = !symbolQuery || String(trade.symbol).toUpperCase().includes(symbolQuery);
    const supertrendMatches = supertrend === "all" || direction === supertrend;
    const exitMatches = exitReason === "all" || trade.exit_reason === exitReason;
    const outcomeMatches =
      outcome === "all" ||
      (outcome === "winner" && trade.return_pct > 0) ||
      (outcome === "loser" && trade.return_pct < 0) ||
      (outcome === "flat" && trade.return_pct === 0);

    return symbolMatches && supertrendMatches && outcomeMatches && exitMatches;
  });

  renderTrades(state.visibleTrades);
  downloadButton.disabled = !state.visibleTrades.length;
}

function populateExitReasonFilter(trades) {
  const current = resultExitFilter.value;
  const reasons = [...new Set(trades.map((trade) => trade.exit_reason).filter(Boolean))].sort();
  resultExitFilter.innerHTML = [
    `<option value="all">All</option>`,
    ...reasons.map((reason) => `<option value="${escapeHtml(reason)}">${escapeHtml(reason)}</option>`),
  ].join("");
  resultExitFilter.value = reasons.includes(current) ? current : "all";
}

function renderDaybook(rows) {
  const body = document.querySelector("#daybookBody");
  if (!rows.length) {
    body.innerHTML = `<tr><td colspan="11" class="empty-cell">No account activity for this run.</td></tr>`;
    return;
  }

  body.innerHTML = rows
    .map((row) => {
      const pnlClass = row.net_pnl > 0 ? "profit" : row.net_pnl < 0 ? "loss" : "";
      const symbols = [
        symbolGroup("Available", row.available_symbols),
        symbolGroup("Taken", row.taken_symbols),
        symbolGroup("Rejected", row.rejected_symbols),
        symbolGroup("Exited", row.exit_symbols),
        reasonGroup(row.rejection_reasons),
      ]
        .filter(Boolean)
        .join("");
      return `
        <tr>
          <td><strong>${escapeHtml(row.date)}</strong></td>
          <td>${formatNumber.format(row.available)}</td>
          <td><span class="pill good">${formatNumber.format(row.taken)}</span></td>
          <td><span class="pill warn">${formatNumber.format(row.rejected)}</span></td>
          <td>${formatNumber.format(row.exits)}</td>
          <td class="${pnlClass}">${formatCurrency.format(row.net_pnl)}</td>
          <td>${formatCurrency.format(row.fees)}</td>
          <td>${formatCurrency.format(row.cash)}</td>
          <td>${formatCurrency.format(row.exposure)}</td>
          <td><strong>${formatCurrency.format(row.equity)}</strong></td>
          <td class="symbol-cell">${symbols || `<span class="muted">No symbols</span>`}</td>
        </tr>
      `;
    })
    .join("");
}

function renderRejectedSignals(rows, total) {
  const body = document.querySelector("#rejectedBody");
  const label = document.querySelector("#rejectedCountLabel");
  label.textContent = total
    ? `${formatNumber.format(rows.length)} shown / ${formatNumber.format(total)} rejected`
    : "No rejected signals";

  if (!rows.length) {
    body.innerHTML = `<tr><td colspan="3" class="empty-cell">No rejected signals for this run.</td></tr>`;
    return;
  }

  body.innerHTML = rows
    .map((row) => `
      <tr>
        <td><strong>${escapeHtml(row.entry_date || "")}</strong></td>
        <td>${escapeHtml(row.symbol || "")}</td>
        <td>${escapeHtml(row.reason || "Rejected")}</td>
      </tr>
    `)
    .join("");
}

function symbolGroup(label, symbols) {
  if (!symbols || !symbols.length) return "";
  return `<span class="symbol-group"><b>${label}</b> ${symbols.map(escapeHtml).join(", ")}</span>`;
}

function reasonGroup(reasons) {
  if (!reasons || !reasons.length) return "";
  const text = reasons
    .map((item) => `${escapeHtml(item.reason)} (${formatNumber.format(item.count)})`)
    .join(", ");
  return `<span class="symbol-group reason-group"><b>Why</b> ${text}</span>`;
}

function renderTrades(trades) {
  const body = document.querySelector("#tradesBody");
  const totalLabel =
    state.trades.length && trades.length !== state.trades.length
      ? ` of ${formatNumber.format(state.trades.length)}`
      : "";
  document.querySelector("#tradeCountLabel").textContent = `${formatNumber.format(trades.length)}${totalLabel} trades`;

  if (!trades.length) {
    body.innerHTML = `<tr><td colspan="18" class="empty-cell">No trades match the selected filters.</td></tr>`;
    return;
  }

  body.innerHTML = trades
    .map((trade) => {
      const returnClass = trade.return_pct > 0 ? "profit" : trade.return_pct < 0 ? "loss" : "";
      const reasonClass = slug(trade.exit_reason);
      const trendClass = slug(trade.signal_supertrend_direction || "unknown");
      let management = `<span class="muted">None</span>`;
      if (trade.trade_management_summary && trade.trade_management_summary !== "None") {
        const summaryBadges = trade.trade_management_summary
          .split(" | ")
          .map((part) => {
            const isHit = part.includes("(hit)");
            const clean = escapeHtml(part.replace(" (hit)", ""));
            const hitStyle = isHit
              ? "background: rgba(46, 204, 113, 0.22); color: #27ae60; font-weight: 700; border: 1px solid rgba(39, 174, 96, 0.35);"
              : "";
            return `<span class="tm-stage-badge" style="display: inline-block; margin: 1px 2px; font-size: 0.68rem; ${hitStyle}">${clean}${isHit ? " ✓" : ""}</span>`;
          })
          .join("");
        management = `<div style="line-height: 1.3;">${summaryBadges}</div>`;
      } else if (trade.partial_exit_quantity) {
        management = `${formatNumber.format(trade.partial_exit_quantity)} @ ${formatNumber.format(trade.partial_exit_price)} <span class="muted">${escapeHtml(trade.partial_exit_date)} SL ${formatOptionalNumber(trade.stop_after_partial)}</span>`;
      }
      return `
        <tr>
          <td><strong>${escapeHtml(trade.symbol)}</strong></td>
          <td>${escapeHtml(trade.signal_month)} <span class="muted">RSI ${trade.signal_rsi}</span></td>
          <td>
            <span class="muted">CP ${trade.signal_close_position_pct}%</span>
            <span class="muted">SR ${trade.signal_return_pct}%</span>
            <span class="muted">Gap ${trade.entry_gap_pct}%</span>
          </td>
          <td>
            <span class="muted">ROC6 ${trade.roc6_pct}%</span>
            <span class="muted">SMA12 ${trade.close_above_sma12_pct}%</span>
            <span class="trend-badge ${trendClass}">ST ${escapeHtml(trade.signal_supertrend_direction)}</span>
            <span class="muted">${formatNumber.format(trade.signal_supertrend)}</span>
          </td>
          <td>${holdingTimeLabel(trade)}</td>
          <td>${escapeHtml(trade.entry_date)}</td>
          <td>${formatNumber.format(trade.entry_price)}</td>
          <td>${formatNumber.format(trade.swing_low)} <span class="muted">${escapeHtml(trade.swing_date)}</span></td>
          <td>${formatNumber.format(trade.stop_price)} <span class="muted">-${trade.stop_distance_pct}%</span></td>
          <td>${formatNumber.format(trade.target_price)}</td>
          <td>${management}</td>
          <td>${formatNumber.format(trade.quantity)}</td>
          <td>${formatCurrency.format(trade.actual_risk)} <span class="muted">${trade.r_multiple}R</span></td>
          <td>${escapeHtml(trade.exit_date)}</td>
          <td>${formatNumber.format(trade.exit_price)}</td>
          <td><span class="reason ${reasonClass}">${escapeHtml(trade.exit_reason)}</span></td>
          <td class="${returnClass}">${trade.return_pct}%</td>
          <td class="${returnClass}">${formatCurrency.format(trade.pnl)}</td>
        </tr>
      `;
    })
    .join("");
}

function holdingTimeLabel(trade) {
  const days = dateDiffDays(trade.entry_date, trade.exit_date);
  if (days === null) return "-";
  const months = days / 30.4375;
  const monthText = months < 1 ? "< 1 month" : `${formatNumber.format(roundForDisplay(months))} months`;
  return `${formatNumber.format(days)} days <span class="muted">${monthText}</span>`;
}

function dateDiffDays(start, end) {
  const startDate = new Date(`${start}T00:00:00`);
  const endDate = new Date(`${end}T00:00:00`);
  if (Number.isNaN(startDate.getTime()) || Number.isNaN(endDate.getTime())) return null;
  return Math.max(0, Math.round((endDate - startDate) / 86400000));
}

function formatOptionalNumber(value) {
  if (value === null || value === undefined || value === "") return "-";
  return formatNumber.format(value);
}

function renderPeriodTable(bodyId, labelId, rows, unit) {
  const body = document.querySelector(`#${bodyId}`);
  const label = document.querySelector(`#${labelId}`);
  label.textContent = rows.length ? `${formatNumber.format(rows.length)} ${unit}` : `No ${unit} yet`;

  if (!rows.length) {
    body.innerHTML = `<tr><td colspan="7" class="empty-cell">No analysis for this run.</td></tr>`;
    return;
  }

  body.innerHTML = rows
    .map((row) => {
      const pnlClass = row.total_pnl > 0 ? "profit" : row.total_pnl < 0 ? "loss" : "";
      return `
        <tr>
          <td><strong>${escapeHtml(row.period)}</strong></td>
          <td>${formatNumber.format(row.trades)}</td>
          <td>${row.target_hit_rate_pct}% <span class="muted">${row.target_hits}</span></td>
          <td>${row.win_rate_pct}%</td>
          <td class="${pnlClass}">${formatCurrency.format(row.total_pnl)}</td>
          <td>${row.average_return_pct}%</td>
          <td>${row.average_r}</td>
        </tr>
      `;
    })
    .join("");
}

function renderSkipped(data) {
  const section = document.querySelector("#skippedSection");
  const list = document.querySelector("#skippedList");
  const label = document.querySelector("#skippedCountLabel");
  label.textContent = `${data.skipped_count || 0}`;
  section.hidden = !data.skipped_count;
  list.textContent = (data.skipped || [])
    .map((item) => `${item.symbol}: ${item.reason}`)
    .join("\n");
}

function tradesToCsv(trades) {
  const headers = [
    "symbol",
    "signal_month",
    "entry_month",
    "signal_rsi",
    "signal_close_position_pct",
    "signal_return_pct",
    "roc6_pct",
    "close_above_sma12_pct",
    "signal_supertrend",
    "signal_supertrend_direction",
    "entry_gap_pct",
    "entry_date",
    "entry_price",
    "swing_date",
    "swing_low",
    "swing_window",
    "swing_buffer_pct",
    "stop_distance_pct",
    "stop_price",
    "target_price",
    "partial_exit_qty_pct",
    "partial_exit_profit_pct",
    "partial_exit_date",
    "partial_exit_price",
    "partial_exit_quantity",
    "partial_pnl",
    "stop_after_partial",
    "final_exit_quantity",
    "quantity",
    "position_value",
    "planned_risk",
    "actual_risk",
    "cash_after_entry",
    "entry_fee",
    "partial_exit_fee",
    "exit_fee",
    "total_fees",
    "gross_pnl",
    "exit_date",
    "exit_price",
    "exit_reason",
    "exit_rsi",
    "return_pct",
    "portfolio_return_pct",
    "r_multiple",
    "pnl",
    "bars_held",
  ];
  const rows = trades.map((trade) =>
    headers.map((header) => csvCell(trade[header])).join(","),
  );
  return [headers.join(","), ...rows].join("\n");
}

function csvCell(value) {
  if (value === null || value === undefined) return "";
  const text = String(value);
  if (/[",\n]/.test(text)) return `"${text.replace(/"/g, '""')}"`;
  return text;
}

function escapeHtml(value) {
  return String(value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}

function slug(value) {
  return String(value).toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/(^-|-$)/g, "");
}

function formatApiError(data) {
  const detail = data && data.detail;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    return detail
      .map((item) => item.msg || item.message || JSON.stringify(item))
      .join(" ");
  }
  if (detail && typeof detail === "object") {
    return detail.msg || detail.message || JSON.stringify(detail);
  }
  return "Backtest failed.";
}

function setLoading(isLoading) {
  if (runButton) {
    runButton.disabled = isLoading;
    if (isLoading) {
      runButton.textContent = state.fastFilterMode ? "⚡ Applying..." : "⏳ Running...";
    } else {
      runButton.textContent = state.fastFilterMode ? "⚡ Apply Filters" : "Run backtest";
    }
  }
  const runtimeLabel = document.querySelector("#runtimeLabel");
  if (runtimeLabel) {
    runtimeLabel.textContent = isLoading ? "Running..." : "Ready";
  }
}

function showToast(message) {
  toast.textContent = message;
  toast.classList.add("show");
  window.clearTimeout(showToast.timeout);
  showToast.timeout = window.setTimeout(() => {
    toast.classList.remove("show");
  }, String(message).length > 70 ? 7000 : 3600);
}
