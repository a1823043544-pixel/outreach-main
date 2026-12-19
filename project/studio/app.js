"use strict";
const $ = (s) => document.querySelector(s),
  el = (id) => document.getElementById(id);
const icons = {
  edit: "M14.7 5.3l4 4M4 20l4.4-1L21 6.4a1.4 1.4 0 0 0 0-2L19.6 3a1.4 1.4 0 0 0-2 0L5 15.6Z",
  info: "M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0 M12 11v5 M12 7.5v.25",
  out: "M5 19 19 5M7 5h12v12",
  pin: "M9 4h6v5l4 5v1H5v-1l4-5V4 M7 4h10M12 15v6",
  person: "M4 21v-2a6 6 0 0 1 6-6h4a6 6 0 0 1 6 6v2 M16 6a4 4 0 1 1-8 0 4 4 0 1 1 8 0",
  phone: "M5 3h4l2 5-3 2c1.5 3 3 4.5 6 6l2-3 5 2v4c0 1.2-1 2-2 2C10 21 3 14 3 5c0-1 1-2 2-2Z",
  clock: "M3 4v5h5 M3 9a9 9 0 1 1 0 6 M12 7v5l3 2",
  reset: "M4 4v6h6 M4 10a8 8 0 1 1 1 7",
  arrow: "M4 12h16m-7-7 7 7-7 7",
  down: "M6 9l6 6 6-6",
  x: "M6 6l12 12M6 18 18 6",
  shuffle: "M3 6h2c6 0 8 12 14 12h2m-4-4 4 4-4 4M3 18h2q2 0 4-3M14 9q2-3 5-3h2m-4-4 4 4-4 4",
  model: "M12 2 2 7l10 5 10-5-10-5ZM2 12l10 5 10-5M2 17l10 5 10-5",
  database: "M3 6a9 3.5 0 1 0 18 0 9 3.5 0 1 0-18 0v12a9 3.5 0 0 0 18 0V6M3 12a9 3.5 0 0 0 18 0",
  moon: "M21 14A9 9 0 0 1 10 3a9 9 0 1 0 11 11Z",
  sun: "M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1 1m12 12 1 1M5 19l1-1M18 6l1-1M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0",
  expand: "M3 9V4h5M16 4h5v5M3 15v5h5M16 20h5v-5",
  chart: "M4 20v-6m5 6V4m5 16V8m5 12v-9",
  prediction: "M3 12a9 9 0 1 1 18 0 9 9 0 1 1-18 0M12 12l5-5M8 12a4 4 0 0 0 8 0 4 4 0 0 0-8 0",
  models: "M4 19V9h4v10H4zm6 0V4h4v15h-4zm6 0v-7h4v7h-4z",
  impact: "M2 12h5l3-9 4 18 3-9h5",
  records: "M4 4h16v16H4zM4 9h16M4 14h16M9 9v11",
};
const icon = (name) =>
  '<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="' +
  icons[name] +
  '"/></svg>';
document.querySelectorAll("[data-ic]").forEach((t) => (t.innerHTML = icon(t.dataset.ic)));
const pages = {
  prediction: [
    "Prediction",
    "Term deposits",
    "Estimate a customer’s interest in a term deposit before the call.",
  ],
  models: [
    "Models",
    "Model comparison",
    "Saved predictions on the same holdout set. The live threshold does not change these metrics.",
  ],
  impact: [
    "Feature impact",
    "Feature impact",
    "Explore how pre-call information shapes predictions across the holdout set.",
  ],
  records: ["Records", "Holdout records", "Select Inspect to load a customer into Prediction."],
};
const fmt = (n) => n.toLocaleString("en-US"),
  signed = (n) => (n > 0 ? "+" : "") + n.toFixed(3),
  percent = (n) => (n * 100).toFixed(2) + "%";
const post = (type, data = {}) =>
  parent.postMessage({ isStreamlitMessage: true, type: "streamlit:" + type, ...data }, location.origin);
let recordInfo = null;
let config,
  result,
  active,
  requestId = 0,
  pending,
  generation = 0,
  example = 0,
  timer,
  chartData;
// Only keep transient results in this tab. No profile data goes into storage.
const queue = [];
const memo = { score: new Map(), global: new Map(), records: new Map() };
function dropQueuedScores() {
  for (let i = queue.length - 1; i >= 0; i--) {
    if (queue[i].msg.route === "score") queue.splice(i, 1)[0].resolve(null);
  }
}
function next() {
  if (pending || !queue.length) return;
  pending = queue.shift();
  post("setComponentValue", { value: pending.msg, dataType: "json" });
}
function api(route, body) {
  const key = JSON.stringify(body),
    cache = memo[route];
  if (cache.has(key)) return Promise.resolve(cache.get(key));
  return new Promise((resolve, reject) => {
    const msg = { route, body, id: performance.timeOrigin + "-" + ++requestId };
    queue.push({ resolve, reject, msg, key });
    next();
  });
}
function fail(err) {
  el("error").textContent = err.message;
  el("error").hidden = false;
}
window.addEventListener("message", (e) => {
  if (e.source !== parent || e.data.type !== "streamlit:render") return;
  const { config: cfg, reply } = e.data.args;
  if (!config) {
    config = cfg;
    init();
  }
  if (pending && pending.msg.id === reply.id) {
    const task = pending;
    pending = null;
    if (reply.error) task.reject(new Error(reply.error));
    else {
      const cache = memo[task.msg.route];
      if (cache.size >= (task.msg.route === "global" ? 3 : 16)) cache.delete(cache.keys().next().value);
      cache.set(task.key, reply.data);
      task.resolve(reply.data);
    }
    next();
  }
});
post("componentReady", { apiVersion: 1 });
const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);
const keys = {
  personal: { age: "Age", job: "Occupation", balance: "Yearly balance", contact: "Channel" },
  background: { marital: "Marital status", education: "Education" },
  call: { month: "Month", day: "Day", campaign: "Attempt number" },
  past: { previous: "Earlier calls", pdays: "Days since last call", poutcome: "Previous outcome" },
};
const months =
  "January February March April May June July August September October November December".split(" ");
const minimum = { age: 18, day: 1, campaign: 1, previous: 1, pdays: 0, balance: -1000000000 };
const maximum = { age: 100, day: 31, campaign: 10000, previous: 10000, pdays: 100000, balance: 1000000000 };
function field(k, label) {
  const opts = config.choices[k];
  const control = opts
    ? '<div class="select"><select id="' +
      k +
      '">' +
      opts
        .map((v, i) => '<option value="' + v + '">' + (k === "month" ? months[i] : cap(v)) + "</option>")
        .join("") +
      "</select><i>" +
      icon("down") +
      "</i></div>"
    : '<div class="num">' +
      (k === "balance" ? "<b>€</b>" : "") +
      '<input required id="' +
      k +
      '" type="number" min="' +
      minimum[k] +
      '" max="' +
      maximum[k] +
      '">' +
      (k === "balance"
        ? ""
        : ["−", "+"]
            .map(
              (v, i) =>
                '<button type="button" aria-label="' +
                (i ? "Increase " : "Decrease ") +
                label +
                '" data-step="' +
                (i ? 1 : -1) +
                '">' +
                v +
                "</button>",
            )
            .join("")) +
      "</div>";
  return '<div class="field"><label for="' + k + '">' + label + "</label>" + control + "</div>";
}
function historyChanged() {
  el("past").hidden = !el("history").checked;
  Object.keys(keys.past).forEach((k) => (el(k).disabled = el("past").hidden));
  el("day").max = new Date(2024, el("month").selectedIndex + 1, 0).getDate();
  if (+el("day").value > +el("day").max) el("day").value = el("day").max;
}
function assign(row, record = null) {
  needsScore = false;
  recordInfo = record;
  for (const [k, v] of Object.entries(row)) {
    if (el(k).type === "checkbox") el(k).checked = v === "yes";
    else el(k).value = v;
  }
  el("history").checked = row.pdays >= 0;
  if (row.pdays < 0) {
    el("previous").value = 1;
    el("pdays").value = 195;
  }
  historyChanged();
  schedule(0);
}
function profile() {
  const p = {};
  for (const k in config.default) {
    const t = el(k);
    p[k] =
      t.type === "checkbox" ? (t.checked ? "yes" : "no") : t.type === "number" ? t.valueAsNumber : t.value;
  }
  if (!el("history").checked) Object.assign(p, { previous: 0, pdays: -1, poutcome: "unknown" });
  return p;
}
function summarizeProfile() {
  const financial = ["housing", "loan", "default"]
    .filter((k) => el(k).checked)
    .map((k) => ({ housing: "Housing loan", loan: "Personal loan", default: "Credit in default" })[k]);
  el("creditSummary").textContent = [
    cap(el("marital").value),
    cap(el("education").value),
    ...financial,
  ].join(" · ");
  const day = el("day").value;
  el("callSummary").textContent = [
    months[el("month").selectedIndex] + " " + day,
    "Attempt " + el("campaign").value,
    el("history").checked ? "Prior contact" : "No prior contact",
  ].join(" · ");
}
function toggleDetails(button) {
  const open = button.getAttribute("aria-expanded") !== "true";
  for (const control of document.querySelectorAll(".views button")) {
    const selected = open && button === control;
    control.setAttribute("aria-expanded", String(selected));
    el(control.getAttribute("aria-controls")).hidden = !selected;
  }
  if (open)
    requestAnimationFrame(() => {
      $(".insights").scrollIntoView({ block: "nearest", behavior: motion() ? "smooth" : "auto" });
    });
}
function editProfile(open) {
  const form = el("profile");
  if (!open && !form.reportValidity()) return;
  form.hidden = !open;
  el("edit").setAttribute("aria-expanded", String(open));
  const target = open ? form : el("edit");
  target.focus({ preventScroll: true });
  if (innerWidth <= 960 || !open)
    el("viewport").scrollTo({ top: 0, behavior: motion() ? "smooth" : "auto" });
}
function schedule(delay = 110) {
  summarizeProfile();
  clearTimeout(timer);
  const gen = ++generation;
  dropQueuedScores();
  el("error").hidden = true;
  el("pin").disabled = el("explain").disabled = el("more").disabled = true;
  document.body.classList.add("busy");
  el("status").textContent = "Updating prediction…";
  el("preview").textContent = "Updating…";
  if (!el("profile").checkValidity()) {
    el("status").textContent = "Check profile";
    el("preview").textContent = "Check the highlighted fields";
    return;
  }
  timer = setTimeout(async () => {
    if (gen !== generation) return;
    const model = el("model").value;
    try {
      const fields = profile();
      const data = await api("score", { profile: fields, model });
      if (gen !== generation) return;
      result = data;
      document.body.classList.remove("busy");
      el("summary").textContent = cap(fields.job) + " · Age " + fields.age;
      el("preview").textContent =
        scoreText(data.score, data.probability) + (data.probability ? " probability" : " score");
      el("status").textContent = recordInfo
        ? "Row " + recordInfo.position + " · Actual: " + cap(recordInfo.actual)
        : "Live prediction";
      el("pin").disabled = el("explain").disabled = el("more").disabled = false;
      el("metric").textContent = data.probability ? "Subscription probability" : "SVM score · uncalibrated";
      drawDistribution();
      animateScore(data.score);
      updateCutoff();
      showComparison();
      renderContributors(data, fields);
    } catch (e) {
      if (gen === generation) {
        fail(e);
        el("status").textContent = el("preview").textContent = "Update failed";
      }
    }
  }, delay);
}
function updateCutoff() {
  const t = +el("cutoff").value;
  el("value").value = result && !result.probability ? (t / 100).toFixed(2) : t + "%";
  el("cutoff").setAttribute("aria-valuetext", el("value").value);
  setMarker(t / 100);
  if (!result) return;
  const high = result.score >= t / 100,
    diff = Math.abs(result.score - t / 100);
  el("priority").classList.toggle("high", high);
  el("priority").textContent = high ? "High priority" : "Standard priority";
  const gap = result.probability ? (diff * 100).toFixed(1) + " pts" : diff.toFixed(3);
  el("difference").textContent =
    diff < 1e-7 ? "At threshold" : gap + (high ? " above" : " below") + " threshold";
  el("difference").title = result.probability
    ? (diff * 100).toFixed(1) + " percentage points from the threshold"
    : diff.toFixed(3) + " from the threshold";
  el("cohort").textContent =
    "At a threshold of " + el("value").value + " across " + fmt(config.holdout) + " holdout records";
}
function modal(title, html) {
  el("modalTitle").textContent = title;
  el("modal").innerHTML = html;
  $("dialog").showModal();
  $("dialog").scrollTop = 0;
}
let needsScore = false;
function motion() {
  return !matchMedia("(prefers-reduced-motion: reduce)").matches;
}
function navigate() {
  active = location.hash.slice(1);
  if (!Object.hasOwn(pages, active)) active = "prediction";
  for (const k in pages) {
    el(k).hidden = k !== active;
    $('nav a[href="#' + k + '"]').toggleAttribute("aria-current", k === active);
  }
  el("title").textContent = pages[active][1];
  el("subtitle").textContent = pages[active][2];
  $(".headline").hidden = el("datasetFooter").hidden = active === "prediction";
  const holder = active === "prediction" ? el("mainModel") : el("otherModel");
  if (!holder.children.length) holder.append($(".model"));
  el("otherModel").hidden = active === "records";
  if (active === "prediction" && needsScore) {
    needsScore = false;
    schedule(0);
  }
  if (active === "models") showModels();
  if (active === "impact") showImpact();
  if (active === "records") showRecords(recordStart);
  el("viewport").scrollTo(0, 0);
}
function init() {
  el("nav").innerHTML = Object.entries(pages)
    .map(([k, v]) => '<a href="#' + k + '">' + v[0] + "</a>")
    .join("");
  el("model").innerHTML = config.models.map((n) => "<option>" + n + "</option>").join("");
  el("counts").textContent =
    fmt(config.training + config.holdout) + " records  ·  " + config.models.length + " models";
  for (const [group, fields] of Object.entries(keys)) {
    el(group).innerHTML = Object.entries(fields)
      .map(([k, l]) => field(k, l))
      .join("");
  }
  el("loans").innerHTML = Object.entries({
    housing: "Housing loan",
    loan: "Personal loan",
    default: "Credit in default",
  })
    .map(
      ([k, l]) =>
        '<label class="switch">' + l + '<input type="checkbox" role="switch" id="' + k + '"></label>',
    )
    .join("");
  for (const control of document.querySelectorAll(".views button")) {
    control.onclick = () => toggleDetails(control);
  }
  el("edit").onclick = () => editProfile(el("profile").hidden);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && active === "prediction" && !el("profile").hidden && !$("dialog").open)
      editProfile(false);
  });
  el("profile").addEventListener(
    "invalid",
    (e) => {
      const group = e.target.closest("details");
      if (group) group.open = true;
    },
    true,
  );
  el("profile").oninput = (e) => {
    recordInfo = null;
    historyChanged();
    schedule(e.target.type === "number" ? 110 : 0);
  };
  el("profile").onclick = (e) => {
    const b = e.target.closest("[data-step]");
    if (b) {
      recordInfo = null;
      const input = b.parentElement.querySelector("input");
      input.stepUp(+b.dataset.step);
      historyChanged();
      schedule(60);
    }
  };
  el("profile").onsubmit = (e) => {
    e.preventDefault();
    if (document.body.classList.contains("busy")) schedule(0);
    editProfile(false);
  };
  el("model").onchange = () => {
    globalVersion++;
    baseline = null;
    showComparison();
    chartData = null;
    if (active === "prediction") schedule(0);
    else {
      needsScore = true;
      navigate();
    }
  };
  el("reset").onclick = () => {
    example = 0;
    assign(config.default);
  };
  el("example").onclick = async () => {
    try {
      const rows = await api("records", { start: example });
      assign(rows[0].profile, rows[0]);
      example = (example + 1) % config.holdout;
    } catch (e) {
      fail(e);
    }
  };
  el("pin").onclick = () => {
    baseline = { score: result.score, profile: profile(), record: recordInfo };
    showComparison();
    if (innerWidth < 960) el("pinned").scrollIntoView({ block: "center" });
  };
  el("restore").onclick = () => assign(baseline.profile, baseline.record);
  el("clear").onclick = () => {
    baseline = null;
    showComparison();
  };
  el("cutoff").oninput = updateCutoff;
  el("cutoff").onpointerdown = () => (el("tip").hidden = true);
  new ResizeObserver(() => {
    if (result) placeCustomer(displayScore);
  }).observe($(".plot"));
  el("theme").onclick = () => {
    const dark = document.documentElement.classList.toggle("dark");
    el("theme").innerHTML = icon(dark ? "sun" : "moon");
    el("theme").setAttribute("aria-pressed", String(dark));
    if (active === "impact" && chartData) paintGlobal().catch(fail);
  };
  const full = el("expand");
  document.addEventListener("fullscreenchange", () => {
    full.title = document.fullscreenElement ? "Exit full screen" : "Full screen";
    full.setAttribute("aria-label", full.title);
    full.setAttribute("aria-pressed", String(!!document.fullscreenElement));
  });
  let hintTimer;
  full.onclick = async () => {
    try {
      if (document.fullscreenElement) await document.exitFullscreen();
      else await document.documentElement.requestFullscreen();
    } catch {
      // Some WebViews block fullscreen. Always leave navigation reachable.
      const hint = el("hint");
      hint.textContent = "Use your browser’s full-screen command in this window.";
      hint.hidden = false;
      clearTimeout(hintTimer);
      hintTimer = setTimeout(() => (hint.hidden = true), 3600);
    }
  };
  el("close").onclick = () => $("dialog").close();
  $("dialog").onclick = (e) => {
    if (e.target === $("dialog")) {
      const r = e.target.getBoundingClientRect();
      if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom)
        e.target.close();
    }
  };
  el("source").onclick = el("more").onclick = dataset;
  el("explain").onclick = () => waterfall(result);
  window.addEventListener("hashchange", navigate);
  document.querySelector(".mast").addEventListener("click", (e) => {
    const a = e.target.closest("a");
    if (a && a.hash === "#" + active) {
      e.preventDefault();
      el("viewport").scrollTo(0, 0);
    }
  });
  setupDistribution();
  assign(config.default);
  navigate();
}
