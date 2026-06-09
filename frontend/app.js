const state = { metadata: null, antibiotics: [] };

const $ = (selector) => document.querySelector(selector);
const percent = (value) => `${(Number(value) * 100).toFixed(1)}%`;
const escapeText = (value) => String(value ?? "");

async function getJSON(url, options) {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Request failed.");
  return data;
}

function setStatus(online) {
  const status = $("#api-status");
  status.classList.toggle("online", online);
  status.lastChild.textContent = online ? " Model online" : " Offline";
}

function renderMetadata(payload) {
  state.metadata = payload.metrics;
  state.antibiotics = payload.antibiotics;
  const metrics = payload.metrics;
  const best = metrics.models.find((model) => model.name === metrics.best_model);

  $("#hero-rows").textContent = metrics.dataset_rows.toLocaleString();
  $("#hero-drugs").textContent = metrics.antibiotics;
  $("#stat-sequences").textContent = metrics.unique_sequences;
  $("#stat-model").textContent = (metrics.deployed_model || metrics.best_model).replace("Deep ", "");
  $("#stat-auc").textContent = best ? Number(best.roc_auc).toFixed(3) : "--";

  const select = $("#antibiotic");
  select.innerHTML = '<option value="">Choose an antibiotic</option>' +
    state.antibiotics.map((drug) =>
      `<option value="${escapeText(drug.name)}">${escapeText(drug.name)}</option>`
    ).join("");

  $("#model-table").innerHTML = metrics.models.map((model) => {
    const bestClass = model.name === metrics.best_model ? "best" : "";
    return `<tr class="${bestClass}">
      <td><strong>${escapeText(model.name)}</strong><br><small>${escapeText(model.family || "")}</small></td>
      <td>${percent(model.accuracy)}</td>
      <td>${percent(model.balanced_accuracy)}</td>
      <td>${percent(model.precision)}</td>
      <td>${percent(model.recall)}</td>
      <td>${percent(model.f1)}<div class="metric-bar"><span style="width:${model.f1 * 100}%"></span></div></td>
      <td>${Number(model.roc_auc).toFixed(3)}</td>
      <td>${Number(model.mcc).toFixed(3)}</td>
    </tr>`;
  }).join("");

  $("#model-evaluations").innerHTML = metrics.models.map((model) =>
    evaluationCard(model, model.name === metrics.deployed_model)
  ).join("");
}

function confusionMatrix(split) {
  return `<div class="confusion-block">
    <div class="split-heading">
      <div><strong>${split.rows.toLocaleString()} rows</strong><span>${split.class_0} susceptible / ${split.class_1} resistant</span></div>
      <div class="split-metrics"><span>Balanced ${percent(split.balanced_accuracy)}</span><span>F1 ${percent(split.f1)}</span><span>AUC ${Number(split.roc_auc).toFixed(3)}</span><span>MCC ${Number(split.mcc).toFixed(3)}</span></div>
    </div>
    <div class="matrix-shell">
      <div class="matrix-axis matrix-y">Actual</div>
      <div class="matrix-axis matrix-x">Predicted</div>
      <div class="matrix-label top-left">Susceptible</div>
      <div class="matrix-label top-right">Resistant</div>
      <div class="matrix-label side-top">Susceptible</div>
      <div class="matrix-label side-bottom">Resistant</div>
      <div class="matrix-cell tn"><small>TN</small><strong>${split.tn}</strong></div>
      <div class="matrix-cell fp"><small>FP</small><strong>${split.fp}</strong></div>
      <div class="matrix-cell fn"><small>FN</small><strong>${split.fn}</strong></div>
      <div class="matrix-cell tp"><small>TP</small><strong>${split.tp}</strong></div>
    </div>
  </div>`;
}

function evaluationCard(model, selected) {
  return `<article class="evaluation-card ${selected ? "selected" : ""}">
    <div class="evaluation-title">
      <div><small>${escapeText(model.family || "Classical ML")}</small><h3>${escapeText(model.name)}</h3></div>
      ${selected ? '<span class="selected-badge">Deployed model</span>' : ""}
    </div>
    <div class="confusion-grid">
      <section><h4>Training confusion matrix</h4>${confusionMatrix(model.train)}</section>
      <section><h4>Testing confusion matrix</h4>${confusionMatrix(model.test)}</section>
    </div>
  </article>`;
}

function validateSequence() {
  const raw = $("#sequence").value;
  const sequence = raw.toUpperCase().replace(/\s/g, "");
  const invalid = [...new Set(sequence.replace(/[A-Z]/g, ""))];
  const count = $("#sequence-count");
  const valid = $("#sequence-valid");
  count.textContent = `${sequence.length.toLocaleString()} residues`;

  valid.className = "";
  if (!sequence.length) {
    valid.textContent = "Waiting for sequence";
  } else if (invalid.length) {
    valid.textContent = `Unsupported: ${invalid.join(", ")}`;
    valid.classList.add("invalid");
  } else if (sequence.length < 10) {
    valid.textContent = "Sequence is too short";
    valid.classList.add("invalid");
  } else {
    valid.textContent = "Valid amino-acid sequence";
    valid.classList.add("valid");
  }
  return !invalid.length && sequence.length >= 10;
}

function renderDrugDetail() {
  const drug = state.antibiotics.find((item) => item.name === $("#antibiotic").value);
  $("#drug-detail").textContent = drug
    ? `${drug.antibiotic_class || "Unknown class"} · ${drug.mechanism || "Mechanism unavailable"} · ${drug.sample_count} dataset samples`
    : "Select an antibiotic to see its class and mechanism.";
}

function renderResult(result) {
  $("#result-empty").classList.add("hidden");
  $("#result-content").classList.remove("hidden");
  const label = $("#result-label");
  label.textContent = result.prediction;
  label.className = `result-label ${result.resistant ? "resistant" : "susceptible"}`;
  $("#result-summary").textContent =
    `For ${result.antibiotic}, the model estimates a ${percent(result.probability)} probability of resistance.`;
  $("#gauge-fill").style.width = `${result.probability * 100}%`;
  $("#result-probability").textContent = percent(result.probability);
  $("#result-confidence").textContent = percent(result.confidence);
  $("#result-length").textContent = `${result.sequence_length} aa`;
  $("#result-model").textContent = result.model;
}

async function submitPrediction(event) {
  event.preventDefault();
  const error = $("#form-error");
  error.textContent = "";
  if (!validateSequence()) {
    error.textContent = "Enter a valid protein sequence before running the model.";
    return;
  }
  if (!$("#antibiotic").value) {
    error.textContent = "Choose an antibiotic.";
    return;
  }

  const button = $("#submit-button");
  button.disabled = true;
  button.querySelector("span").textContent = "Analyzing...";
  try {
    const result = await getJSON("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        sequence: $("#sequence").value,
        antibiotic: $("#antibiotic").value,
      }),
    });
    renderResult(result);
  } catch (err) {
    error.textContent = err.message;
  } finally {
    button.disabled = false;
    button.querySelector("span").textContent = "Analyze resistance";
  }
}

async function initialize() {
  try {
    const payload = await getJSON("/api/metadata");
    renderMetadata(payload);
    setStatus(true);
  } catch (err) {
    setStatus(false);
    $("#form-error").textContent = `Could not load the model API: ${err.message}`;
  }
}

$("#sequence").addEventListener("input", validateSequence);
$("#antibiotic").addEventListener("change", renderDrugDetail);
$("#predict-form").addEventListener("submit", submitPrediction);
$("#sample-button").addEventListener("click", () => {
  $("#sequence").value = "MSSNDRVIIFDTTLRDGEQSPGASMTGEEKLRIARALERLKVDVIEAGFAIASPGDFAAVKLVADNIKDSTVCSLARAVDADIERAAEALAGANSGRIHTFIATSPIHMQYKLRMQPEQVVEQAVRAVTKARSLCADVEFSCEDAGRSEIDFLCRIIEAAIDAGARTINIPDTVGYAIPHQYADTIRQLLERIPNADKAVFSVHCHNDLGLAVANSLAAVVAGARQVECTINGLGERAGNAALEEIVMAIKTRQDLLNVHTRIETEHILAASRLVSGITGFPVQPNKAIVGANAFAHESGIHQDGVLKHRETYEIMSAQSVGWNANKMVMGKHSGRAAFRSRLEELGIALEGDELNAAFARFKELADKKHEIFDEDLQALVSDTLADEAPEHFKLASLEVASKTGTTPEAKLVLSVDGAERSAQAEGSGPVDATFKAIEAVAQSGATLQLYSVNAITQGTDSQGEVTVRLEKGGRIVNGNGADTDIVVASAKAYLNALNLMQVGAKAHPQVEGV";
  validateSequence();
  if (!$("#antibiotic").value) {
    $("#antibiotic").value = "ceftriaxone";
    renderDrugDetail();
  }
});

initialize();
