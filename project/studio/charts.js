"use strict";
let frame,
  displayScore = 0,
  baseline = null;

function setupDistribution() {
  const bins = el("bins");
  for (let i = 0; i < 100; i++) {
    const bar = document.createElement("span");
    bar.append(document.createElement("b"));
    bins.append(bar);
  }
  let lastIndex = -1;
  const showBin = (event) => {
    if (!result) return;
    const { left, width } = bins.getBoundingClientRect();
    const index = Math.min(99, Math.max(0, Math.floor(((event.clientX - left) * 100) / width)));
    const { counts, subscribed } = result.distribution;
    const tip = el("tip");
    if (!tip.hidden && lastIndex === index) return;
    lastIndex = index;
    const unit = result.probability ? "%" : "";
    const start = result.probability ? index : (index / 100).toFixed(2);
    const end = result.probability ? index + 1 : ((index + 1) / 100).toFixed(2);
    tip.innerHTML =
      "<b>Score " +
      start +
      unit +
      " – " +
      end +
      unit +
      "</b><br>" +
      fmt(counts[index]) +
      " records · " +
      fmt(subscribed[index]) +
      " subscribed";
    tip.hidden = false;
    tip.style.left =
      Math.max(0, Math.min(width - tip.offsetWidth, event.clientX - left - tip.offsetWidth / 2)) + "px";
  };
  bins.onpointermove = showBin;
  bins.onclick = showBin;
  bins.onpointerleave = () => (el("tip").hidden = true);
  document.addEventListener("pointerdown", (e) => {
    if (!bins.contains(e.target)) el("tip").hidden = true;
  });
}
let plottedModel = "",
  lastThreshold = -1,
  cumulative;
function drawDistribution() {
  el("tip").hidden = true;
  const model = el("model").value;
  if (plottedModel === model) return;
  plottedModel = model;
  lastThreshold = -1;
  let calls = 0,
    found = 0;
  cumulative = new Array(100);
  for (let i = 99; i >= 0; i--) {
    calls += result.distribution.counts[i];
    found += result.distribution.subscribed[i];
    cumulative[i] = { calls, found };
  }
  const { counts } = result.distribution;
  const peak = Math.max(...counts);
  const bins = el("bins").children;
  counts.forEach((n, i) => {
    bins[i].firstChild.style.height = (100 * n) / peak + "%";
    bins[i].firstChild.style.minHeight = n ? "2px" : "0";
  });
  document.querySelectorAll(".ticks span").forEach((tick, i) => {
    tick.textContent = result.probability ? i * 25 + "%" : (i / 4).toFixed(2);
  });
}
function scoreText(n, prob) {
  return prob ? (100 * n).toFixed(1) + "%" : n.toFixed(3);
}
function placeCustomer(value) {
  const width = $(".plot").clientWidth;
  const pos = value * width;
  el("customer").style.left = value * 100 + "%";
  el("customer").firstChild.style.left = Math.max(49, Math.min(pos, width - 49)) - pos + "px";
}
function animateScore(value) {
  cancelAnimationFrame(frame);
  const start = performance.now(),
    from = displayScore;
  function move(now) {
    const t = !motion() || value === from ? 1 : Math.max(0, Math.min(1, (now - start) / 185));
    displayScore = from + (value - from) * (1 - (1 - t) ** 4);
    placeCustomer(displayScore);
    el("number").innerHTML = scoreText(displayScore, result.probability).replace("%", "<small>%</small>");
    if (t < 1) frame = requestAnimationFrame(move);
  }
  frame = requestAnimationFrame(move);
}
function setMarker(threshold) {
  const t = Math.round(threshold * 100);
  $(".distribution").style.setProperty("--cut", t + "%");
  if (!result) return;
  if (lastThreshold === t) return;
  const { calls, found } = cumulative[t],
    total = cumulative[0].found;
  const start = lastThreshold < 0 ? 0 : Math.min(t, lastThreshold);
  const end = lastThreshold < 0 ? 100 : Math.max(t, lastThreshold);
  const bins = el("bins").children;
  for (let i = start; i < end; i++) bins[i].classList.toggle("included", i >= t);
  lastThreshold = t;
  el("selected").textContent = fmt(calls);
  el("captured").textContent = fmt(found);
  el("recall").textContent = total ? ((100 * found) / total).toFixed(1) + "%" : "—";
  el("bins").setAttribute(
    "aria-label",
    fmt(calls) +
      " of " +
      fmt(config.holdout) +
      " records at or above the selected threshold. " +
      found +
      " of " +
      total +
      " subscribers reached.",
  );
}
function showComparison() {
  el("pinned").hidden = !baseline;
  el("pin").querySelector("span").textContent = baseline ? "Update pin" : "Pin prediction";
  if (!baseline || !result) return;
  const diff = result.score - baseline.score;
  const direction = diff > 0 ? "+" : "";
  const delta = result.probability ? (diff * 100).toFixed(1) + " pp" : diff.toFixed(3);
  const change = Math.abs(diff) < 1e-8 ? "Edit a field to compare" : direction + delta + " change";
  el("comparison").textContent =
    "Pinned " + scoreText(baseline.score, result.probability) + "  ·  " + change;
}
function dataset() {
  const total = config.training + config.holdout;
  const summary = [
    ["Records", fmt(total)],
    ["Subscribed", fmt(config.subscribed)],
    ["Subscription rate", percent(config.subscribed / total)],
    ["Training set", fmt(config.training)],
    ["Holdout set", fmt(config.holdout)],
  ];
  const lines = summary
    .map(([l, v]) => '<div class="row"><span>' + l + "</span><b>" + v + "</b></div>")
    .join("");
  const content =
    '<p>UCI Bank Marketing · Portugal · Term deposits</p><div class="facts">' +
    lines +
    "</div>" +
    "<h2>Reading the distribution</h2><p>Each bar counts holdout records within one hundredth of the score range. The marker identifies this customer. Drag the thumb to change which records qualify for priority calls.</p>" +
    "<p>Subscribers reached counts observed subscriptions among the selected records. Recall divides that count by all subscribers in the holdout set. These historical results do not measure the effect of a call.</p>" +
    "<p>Under “Why this score?”, each bar shows how one feature moves the model output from its baseline. For probability models, pts means percentage points. Other models use the units shown in SHAP details.</p>";
  modal("Campaign data", content);
}
const names = {
  age: "Age",
  job: "Occupation",
  marital: "Marital status",
  default: "Credit default",
  loan: "Personal loan",
  contact: "Channel",
  housing: "Housing loan",
  pdays: "Days since contact",
  previous: "Earlier calls",
  previously_contacted: "Previously contacted",
  poutcome: "Prior outcome",
  campaign: "Call attempts",
  balance: "Yearly balance",
};
function feature(k) {
  if (names[k]) return names[k];
  const [a, b] = k.split("_");
  return (names[a] || cap(a)) + (b ? " · " + b : "");
}
// Add signed one-hot contributions before ranking the original fields.
// Keep derived history indicators separate. The detailed waterfall remains ungrouped.
function renderContributors(data, row) {
  const grouped = new Map();
  for (const [key, , impact] of data.drivers) {
    const prefix = key.split("_")[0];
    const field = Object.hasOwn(config.choices, prefix) ? prefix : key;
    grouped.set(field, (grouped.get(field) || 0) + impact);
  }
  const sorted = [...grouped].sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, 4);
  const peak = Math.max(Math.abs(sorted[0][1]), 1e-10);
  const probability = data.scale === "positive-class probability";
  const units = probability ? "percentage points" : data.scale;
  el("effects").title = "Grouped SHAP contributions in " + units;
  const impact = (n) => {
    if (!probability) return signed(n);
    if (!n) return "0 pts";
    return (
      (n < 0 ? "−" : "+") + (Math.abs(n) < 0.0005 ? "&lt;0.1" : (100 * Math.abs(n)).toFixed(1)) + " pts"
    );
  };
  el("effects").innerHTML = sorted
    .map(([field, n]) => {
      const label = feature(field);
      const val = config.choices[field]
        ? cap(row[field])
        : field === "balance"
          ? "€" + fmt(row.balance)
          : field === "previously_contacted"
            ? row.pdays < 0
              ? "No"
              : "Yes"
            : String(row[field]);
      const width = (Math.abs(n) * 50) / peak;
      const left = n < 0 ? 50 - width : 50;
      return (
        '<div class="bar"><span title="' +
        label +
        " · " +
        val +
        '">' +
        label +
        " <small>" +
        val +
        "</small></span>" +
        '<div><b class="' +
        (n < 0 ? "minus" : "") +
        '" style="width:' +
        width +
        "%;left:" +
        left +
        '%"></b></div>' +
        '<strong aria-label="' +
        label +
        " " +
        signed(n * (probability ? 100 : 1)) +
        " " +
        units +
        '">' +
        impact(n) +
        "</strong></div>"
      );
    })
    .join("");
}
function waterfall(r) {
  const rows = r.drivers
    .slice(0, 8)
    .map(([k, v, n]) => [feature(k), k + " = " + Number(v.toPrecision(4)), n]);
  rows.push([
    "Other " + (r.drivers.length - 8) + " features",
    "Combined contribution",
    r.drivers.slice(8).reduce((a, b) => a + b[2], 0),
  ]);
  const sums = [r.base];
  rows.forEach((row) => sums.push(sums.at(-1) + row[2]));
  const low = Math.min(...sums),
    span = Math.max(...sums) - low || 1;
  let html =
    "<p>" +
    el("model").value +
    " · " +
    r.scale +
    '. The overview combines encoded categories by field. Here you can see their individual contributions.</p><div class="baseline">Baseline <b>' +
    r.base.toFixed(3) +
    "</b> → Model output <b>" +
    sums.at(-1).toFixed(3) +
    "</b></div>";
  html += rows
    .map(([k, v, n], i) => {
      const x = ((sums[i] - low) / span) * 100,
        y = ((sums[i + 1] - low) / span) * 100;
      return (
        '<details class="water"><summary><span>' +
        k +
        '</span><div><i style="left:' +
        Math.min(x, y) +
        "%;width:" +
        Math.abs(x - y) +
        "%;background:" +
        (n >= 0 ? "var(--accent)" : "var(--negative)") +
        ";transform-origin:" +
        (n >= 0 ? "left" : "right") +
        '"></i>' +
        (i === rows.length - 1 ? "" : '<b style="left:' + y + '%"></b>') +
        "</div><strong>" +
        signed(n) +
        "</strong></summary><p>" +
        v +
        " · " +
        sums[i].toFixed(5) +
        " → " +
        sums[i + 1].toFixed(5) +
        "</p></details>"
      );
    })
    .join("");
  html +=
    '<details class="details"><summary>All feature contributions</summary><div class="scroll"><table><tr><th>Model input</th><th>Value</th><th>SHAP</th></tr>' +
    r.drivers
      .map(
        ([k, v, n]) => "<tr><td>" + k + "</td><td>" + v.toFixed(3) + "</td><td>" + signed(n) + "</td></tr>",
      )
      .join("") +
    "</table></div></details>";
  modal("SHAP waterfall", html);
}
let rankBy = "F1";
const metrics = ["F1", "Recall", "Precision", "Accuracy", "ROC AUC", "Average Precision"];
function showModels() {
  const name = el("model").value,
    matrix = config.confusion[name];
  const expanded = $("#models details")?.open;
  const sorted = [...config.metrics].sort((a, b) => b[rankBy] - a[rankBy]);
  el("models").innerHTML =
    '<article class="panel"><div class="row"><h2>Holdout ranking</h2><select aria-label="Rank by" id="rank">' +
    metrics.map((m) => "<option>" + m + "</option>").join("") +
    '</select></div><div class="ranking">' +
    sorted
      .map(
        (r) =>
          "<button " +
          (r.Model === name ? 'class="chosen"' : "") +
          (r.Model.includes("Baseline") ? " disabled" : "") +
          "><span>" +
          r.Model +
          '</span><div><b style="width:' +
          r[rankBy] * 100 +
          '%"></b></div><strong>' +
          percent(r[rankBy]) +
          "</strong></button>",
      )
      .join("") +
    "</div></article>" +
    '<article class="panel"><h2>Confusion matrix</h2><p>' +
    name +
    " · " +
    fmt(config.holdout) +
    ' holdout records</p><div class="matrix"><span></span><span>Predicted no</span><span>Predicted yes</span>' +
    matrix
      .map(
        (row, i) =>
          "<span>Actual " +
          (i ? "yes" : "no") +
          "</span>" +
          row
            .map(
              (n, j) =>
                '<div class="' +
                (i === j ? "correct" : "") +
                '"><b>' +
                fmt(n) +
                "</b>" +
                percent(n / (row[0] + row[1] || 1)) +
                "</div>",
            )
            .join(""),
      )
      .join("") +
    "</div><p>Percentages are calculated within each observed outcome.</p></article>" +
    '<details class="wide metrics"><summary>All metrics<i>' +
    icon("down") +
    '</i></summary><div class="scroll"><table><tr><th>Model</th>' +
    metrics.map((m) => "<th>" + m + "</th>").join("") +
    "</tr>" +
    sorted
      .map(
        (r) =>
          '<tr class="' +
          (r.Model === name ? "highlight" : "") +
          '"><td>' +
          r.Model +
          "</td>" +
          metrics.map((m) => "<td>" + r[m].toFixed(4) + "</td>").join("") +
          "</tr>",
      )
      .join("") +
    "</table></div></details>";
  if (expanded) $("#models details").open = true;
  el("rank").value = rankBy;
  el("rank").onchange = (e) => {
    rankBy = e.target.value;
    showModels();
  };
  document.querySelectorAll(".ranking button").forEach(
    (b, i) =>
      (b.onclick = () => {
        el("model").value = sorted[i].Model;
        el("model").onchange();
      }),
  );
}
let recordStart = 0,
  recordVersion = 0;
async function showRecords(start) {
  const version = ++recordVersion;
  recordStart = Math.max(0, Math.min(config.holdout - 1, start));
  try {
    const records = await api("records", { start: recordStart });
    if (version !== recordVersion) return;
    el("records").innerHTML =
      '<div class="row"><h2>' +
      fmt(config.holdout) +
      ' records</h2><form class="actions" id="jump"><label for="index">Row</label><input id="index" type="number" min="0" max="' +
      (config.holdout - 1) +
      '" value="' +
      recordStart +
      '" required><button class="soft">Go</button></form></div><div class="scroll"><table><tr><th>Row</th><th>Source ID</th><th>Age</th><th>Occupation</th><th>Channel</th><th>Balance</th><th>Subscribed</th><th></th></tr>' +
      records
        .map(
          (r) =>
            "<tr><td>" +
            r.position +
            "</td><td>" +
            r.id +
            "</td><td>" +
            r.profile.age +
            "</td><td>" +
            cap(r.profile.job) +
            "</td><td>" +
            cap(r.profile.contact) +
            "</td><td>€" +
            fmt(r.profile.balance) +
            "</td><td>" +
            cap(r.actual) +
            '</td><td><button class="link inspect">Inspect →</button></td></tr>',
        )
        .join("") +
      '</table></div><div class="row pager"><button class="soft" id="prev">Previous</button><span>' +
      fmt(recordStart + 1) +
      "–" +
      fmt(recordStart + records.length) +
      " of " +
      fmt(config.holdout) +
      '</span><button class="soft" id="next">Next</button></div>';
    el("jump").onsubmit = (e) => {
      e.preventDefault();
      showRecords(+el("index").value);
    };
    el("prev").disabled = recordStart === 0;
    el("next").disabled = recordStart + 10 >= config.holdout;
    el("prev").onclick = () => showRecords(recordStart - 10);
    el("next").onclick = () => showRecords(recordStart + 10);
    document.querySelectorAll(".inspect").forEach(
      (b, i) =>
        (b.onclick = () => {
          location.hash = "prediction";
          assign(records[i].profile, records[i]);
          el("status").textContent = "Loading row " + records[i].position;
        }),
    );
  } catch (e) {
    fail(e);
  }
}
let globalVersion = 0,
  globalTimer;
function showImpact() {
  const limit =
    el("model").value === "Random Forest" ||
    el("model").value === "Decision Tree" ||
    el("model").value === "Gradient Boosting"
      ? 500
      : 10;
  ++globalVersion;
  el("impact").innerHTML =
    '<div class="row"><h2>Global SHAP</h2><button class="primary" id="analyse">Calculate impact</button></div>' +
    '<div class="settings">' +
    [
      ["size", "Holdout records", 1, limit, chartData?.size || Math.min(100, limit)],
      ["top", "Top features", 5, 25, 12],
    ]
      .map(
        ([key, l, min, max, v]) =>
          "<label>" +
          l +
          " <b>" +
          v +
          '</b><input type="range" id="' +
          key +
          '" min="' +
          min +
          '" max="' +
          max +
          '" value="' +
          v +
          '"></label>',
      )
      .join("") +
    '</div><div id="plots"></div>';
  if (limit === 10)
    el("plots").innerHTML =
      "<p>Kernel SHAP uses up to 10 holdout records and approximate contributions.</p>";
  for (const k of ["size", "top"])
    el(k).oninput = (e) => {
      e.target.previousElementSibling.textContent = e.target.value;
      if (k === "size") {
        chartData = null;
        el("plots").replaceChildren();
      } else if (chartData) {
        clearTimeout(globalTimer);
        globalTimer = setTimeout(() => {
          if (active === "impact" && chartData) paintGlobal().catch(fail);
        }, 130);
      }
    };
  el("analyse").onclick = async () => {
    const v = ++globalVersion,
      btn = el("analyse");
    btn.disabled = true;
    btn.textContent = "Computing…";
    el("size").disabled = true;
    try {
      const data = await api("global", { model: el("model").value, size: +el("size").value });
      if (v === globalVersion) {
        chartData = data;
        if (active === "impact") await paintGlobal();
      }
    } catch (e) {
      fail(e);
    } finally {
      btn.disabled = false;
      btn.textContent = "Calculate impact";
      el("size").disabled = false;
    }
  };
  if (chartData) paintGlobal().catch(fail);
}
let template;
async function paintGlobal() {
  clearTimeout(globalTimer);
  const rows = chartData.rows.slice(0, +el("top").value).map((r) => ({ ...r, label: feature(r.name) }));
  const magnitudes = rows.map((r) => r.impact.reduce((a, n) => a + Math.abs(n), 0) / r.impact.length);
  el("plots").innerHTML =
    "<hr><h2>SHAP beeswarm</h2><p>" +
    chartData.size +
    " records · " +
    chartData.scale +
    '. Hover or tap a dot to inspect its input.</p><iframe id="swarm" title="Interactive beeswarm"></iframe><hr><h2>Mean absolute SHAP value</h2><div class="ranking">' +
    rows
      .map(
        (r, i) =>
          '<div class="importance"><span>' +
          r.label +
          '</span><div><b style="width:' +
          (100 * magnitudes[i]) / (magnitudes[0] || 1) +
          '%"></b></div><strong>' +
          magnitudes[i].toFixed(4) +
          "</strong></div>",
      )
      .join("") +
    "</div>";
  const frame = el("swarm");
  frame.height = 40 * rows.length + 104;
  if (!template) template = await (await fetch("./beeswarm.html")).text();
  if (!frame.isConnected) return;
  frame.srcdoc = template
    .replace("/*__ROWS__*/", JSON.stringify(rows).replaceAll("<", "\\u003c"))
    .replace(
      "</style>",
      (document.documentElement.classList.contains("dark")
        ? "body,header,footer,.axis{color:#ebefef}.row{border-color:#333836}.row.active{background:#2e4541;color:white}"
        : "") + "</style>",
    );
}
