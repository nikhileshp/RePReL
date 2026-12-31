{
const $ = id => document.getElementById(id), KEEP = "policy-replay";
const MODE = {zero: ["Zero-shot", "training values only"], warm: ["Few-shot", "after 50k Q-learning steps"],
  long: ["Few-shot", "after 1M Q-learning steps"], cold: ["From scratch", "50k Q-learning steps"]};
const END = {done: "Solved", slow: "Ran out of steps", failed: "Failed",
  unseen: "Stopped: this abstract state never occurred in training",
  nogood: "Stopped: D2L calls none of the actions good in this abstract state"};
const CARRY = {holding: "Holding", carrying: "Carrying", own: "Has", with: "Carrying", in: "In the taxi", carried: "In the taxi", delivered: "Delivered",
  in_door: "Used in the door", open: "Open", docked: "Docked"};
const el = (tag, text, cls) => { const e = document.createElement(tag); if (text !== undefined) e.textContent = text; if (cls) e.className = cls; return e; };

let index, rec, episode, again = [], step = 0, timer = 0, asked = 0, held = {};
let want = {domain: "minigrid", set: "12x12", method: "Ours", version: "", distance: "around", mode: "zero", seed: 0, start: 0};
try { want = {...want, ...JSON.parse(localStorage[KEEP] || "{}")}; } catch { /* storage is optional */ }
const remember = () => { try { localStorage[KEEP] = JSON.stringify(want); } catch { /* optional */ } };

const domain = () => index.domains.find(d => d.id === want.domain) || index.domains[0];
const set = () => domain().sets.find(s => s.title === want.set) || domain().sets[0];
// where a domain has two versions of the distance; a method without distances is in both
const recorded = d => !!d && set().methods.some(m => m.distance === d);
const distance = () => recorded(want.distance) ? want.distance : Object.keys(domain().distances || {}).find(recorded) || "";
const listed = () => set().methods.filter(m => !m.distance || m.distance === distance());
const versions = name => listed().filter(m => m.method === name);
const method = () => {
  const mine = versions(want.method), all = mine.length ? mine : listed();
  return all.find(m => m.version === want.version) || all[0];
};

function menus() {
  const fill = (id, items, value) => $(id).replaceChildren(...items.map(([v, t]) => { const o = el("option", t); o.value = v; o.selected = v === value; return o; }));
  fill("domain", index.domains.map(d => [d.id, d.old ? `${d.title} (old runs)` : d.title]), domain().id);
  fill("set", domain().sets.map(s => [s.title, s.title]), set().title);
  $("set-name").textContent = domain().older ? "Operator and test set" : "Test map";
  const now = method(), far = Object.entries(domain().distances || {});
  fill("distance", far.map(([v, t]) => [v, recorded(v) ? t : `${t} (being scored)`]), distance());
  for (const o of $("distance").options) o.disabled = !recorded(o.value);
  $("distance").parentElement.hidden = !far.length;
  $("method").replaceChildren(...domain().methods.map(name => {
    const mine = versions(name), one = mine.length === 1 && mine[0].version;
    const o = el("option", one ? `${name}, ${one}` : mine.length ? name : `${name} (${distance() === "around" && domain().laterAround[name] || domain().later[name] || "not run"})`);
    o.value = name; o.disabled = !versions(name).length; o.selected = name === now.method;
    return o;
  }));
  fill("version", versions(now.method).map(m => [m.version, m.version]), now.version);
  const one = versions(now.method).length < 2;
  $("version").parentElement.hidden = one; $("method").parentElement.classList.toggle("wide", one);
  const modes = Object.keys(now.success), row = el("div");
  if (!modes.includes(want.mode)) want.mode = modes[0];
  for (const m of modes) {
    const b = el("button", MODE[m][0]);
    b.type = "button"; b.id = "mode-" + m; b.append(el("small", MODE[m][1])); b.setAttribute("aria-pressed", m === want.mode);
    b.onclick = () => { want.mode = m; menus(); choose(); };
    row.append(b);
  }
  $("modes").querySelector("div")?.remove(); $("modes").append(row);
}

async function load() {
  stop(); menus(); remember();
  const mine = ++asked, {file, at} = method();
  if (held.file !== file) $("ending").textContent = "Loading the episodes…";
  try {
    if (held.file !== file) {
      const r = await fetch(file);
      if (!r.ok) throw new Error(r.status);
      const got = await r.json();
      if (mine !== asked) return;
      held = {file, got};
    }
    rec = held.got[at]; choose();
  } catch { if (mine === asked) $("ending").textContent = "These episodes could not be loaded. Choose the method again to retry."; }
}

// an episode is [mode, seed, start, fewest, end, last atoms, steps [decision, action, q]]
function choose() {
  const all = rec.episodes.filter(e => e[0] === want.mode);
  episode = all.find(e => e[1] === want.seed && e[2] === want.start) || all.find(e => e[1] === want.seed) || all[0];
  want.seed = episode[1]; want.start = episode[2]; remember();
  const seeds = [...new Set(all.map(e => e[1]))], starts = [...new Set(all.map(e => e[2]))], out = [el("span", "")];
  starts.forEach((_, i) => out.push(el("span", "start " + (i + 1))));
  for (const s of seeds) {
    out.push(el("span", !domain().older && want.mode !== "zero" ? "learned" : "seed " + (s + 1)));
    for (const [i, k] of starts.entries()) {
      const e = all.find(x => x[1] === s && x[2] === k), b = el("button", "", e && e[4]);
      if (!e) { out.push(el("span")); continue; }
      b.type = "button"; b.ariaLabel = `Seed ${s + 1}, start ${i + 1}: ${END[e[4]]}`; b.title = b.ariaLabel;
      b.setAttribute("aria-pressed", e === episode);
      b.onclick = () => { stop(); want.seed = s; want.start = k; choose(); };
      out.push(b);
    }
  }
  $("grid").style.gridTemplateColumns = `56px repeat(${starts.length},minmax(0,1fr))`;
  $("grid").replaceChildren(...out);
  const share = method().success[want.mode], twice = method().twice[want.mode], pct = x => `${Math.round(x * 100)}%`;
  const {older, tested} = domain(), {limit} = set(), within = older ? " within twice the fewest steps" : limit ? ` within ${limit} steps (${pct(twice)} within twice the fewest)` : "";
  $("share").textContent = `${pct(share)} success${within}. Mean over ${tested ? tested[want.mode === "zero" ? 0 : 1] : "all test starts and 5 seeds"}. ${starts.length} starts are shown`;
  const notes = [domain().old, domain().older ? (rec.note && "Retraining did not give exactly the saved numbers here: " + rec.note)
    : method().version === "provisional" ? "The solver gets more time for some operators here, so these results can change." : "", method().note];
  const note = notes.filter(Boolean).join(" ");
  $("note").hidden = !note; $("note").textContent = note;
  // a loop is a return to the same original state: again[t] is the earlier step with the state of step t
  const first = new Map();
  again = episode[6].map(([d], t) => { const k = rec.decisions[d][2].join(); if (first.has(k)) return first.get(k); first.set(k, t); });
  const steps = episode[6];
  $("time").max = frames() - 1; step = 0;
  const parts = [];
  for (const [d] of steps) { const o = rec.decisions[d][0]; if (parts.length && parts.at(-1)[0] === o) parts.at(-1)[1]++; else parts.push([o, 1]); }
  $("plan").replaceChildren(...parts.map(([o, n]) => { const s = el("span", o || ""); s.style.flex = `${n} 1 0`; s.title = o || ""; s.dataset.n = n; return s; }));
  $("plan").hidden = !steps.some(([d]) => rec.decisions[d][0]);
  code(); show();
}
// quad reads the operator's parameter K, so it is shown as quad(K); a click opens its code
const shown = new Set();
function feature(f, k, n) {
  const uses = f.uses[k][n] || [], text = /^\w+$/.test(n) && uses.length && !f.roles.includes(n) ? `${n}(${uses.join(", ")})` : n;
  const body = f.code[k][n], out = document.createDocumentFragment();
  if (!body) { out.append(text); return out; }
  const b = el("button", text, "f"), id = k + n;
  b.type = "button"; b.title = "Show the code"; b.setAttribute("aria-expanded", shown.has(id));
  b.onclick = () => { if (!shown.delete(id)) shown.add(id); show(); };
  out.append(b); if (shown.has(id)) out.append(el("pre", body));
  return out;
}
const frames = () => episode[6].length + (episode[6].at(-1)[1] < 0 ? 0 : 1);

function atomsAt(t) { const s = episode[6]; return (t < s.length ? rec.decisions[s[t][0]][2] : episode[5]).map(i => rec.atoms[i]); }

function show() {
  const steps = episode[6], over = step >= steps.length, [di, act, qi] = steps[Math.min(step, steps.length - 1)];
  const [op, layout, , x, seen, acts] = rec.decisions[di], actions = acts.map(([n, ...r]) => [rec.names[n], ...r]), q = rec.q[qi], map = rec.maps[layout];
  const atoms = atomsAt(step), before = new Set(step ? atomsAt(step - 1) : atoms), parsed = atoms.map(BOARD.parse);
  const features = rec.features[(op || Object.keys(rec.features)[0]).split("(")[0]];
  $("time").value = step; $("time").ariaValueText = `Step ${step}`;
  $("clock").textContent = `${step} / ${frames() - 1}`;
  const last = step === frames() - 1;
  const loop = again.findIndex(t => t !== undefined), back = again[step];
  $("ending").textContent = last ? END[episode[4]] + (episode[4] === "slow" && loop > 0 ? `. Loop: step ${loop} is back in the state of step ${again[loop]}` : "")
    : back !== undefined ? `Loop: the same original state as in step ${back}` : !episode[3] ? "" : ["taxi", "boxworld", "blocksworld", "hanoi", "logistics"].includes(rec.domain)
    ? `Fewest steps possible from this start: ${episode[3]}` : `Steps with every operator done in its fewest: ${episode[3]}`;
  $("ending").className = last ? (episode[4] === "done" ? "done-t" : "bad-t") : back !== undefined ? "bad-t" : "";
  $("back").disabled = !step; $("next").disabled = last;
  $("operator").replaceChildren(...(over ? [last && episode[4] === "done" ? "Finished" : "Last state"] : op ? ["Operator: ", el("b", op)] : ["No operator: one policy for the whole task"]));
  let seenSteps = 0;
  for (const s of $("plan").children) { const n = +s.dataset.n; s.className = step >= seenSteps && step < seenSteps + n ? "now" : ""; seenSteps += n; }

  const target = g => { const [, c] = BOARD.parse(g); return c && (c.startsWith("l_") || /^c\d/.test(c)) ? c : null; };
  BOARD.draw($("board"), {domain: rec.domain, map, atoms, focus: new Set(over || !op ? [] : BOARD.parse(op).slice(1)),
    moves: over ? [] : actions.map(([g], i) => ({cell: target(g), chosen: i === act})).sort((a, b) => a.chosen - b.chosen)});
  const load = {}, of = p => (parsed.find(a => a[0] === p) || [])[1]?.slice(1), fuel = of("fuel");
  for (const [p, a] of parsed) if (CARRY[p]) (load[CARRY[p]] ||= []).push(a);
  $("carry").textContent = [over ? "" : act < 0 ? "No action" : "Next action: " + actions[act][0],
    fuel && `Fuel: ${fuel} of ${of("tank")}`, ...Object.entries(load).map(([k, v]) => `${k}: ${v.join(", ")}`)].filter(Boolean).join(" · ");

  $("atoms").replaceChildren(...atoms.map(a => el("li", a, before.has(a) ? "" : "new")),
    ...(map.static.length ? [el("li", `and ${map.static.length} ${BOARD.parse(map.static[0])[0]} atoms, which never change`, "small")] : []));
  const prev = step && step <= steps.length - 1 ? rec.decisions[steps[step - 1][0]] : null;
  const same = prev && prev[0] === op && prev[3];
  $("seen").replaceChildren(...(over || !x ? [] : [el("span", seen ? "seen in training" : "not seen in training", "tag")]));
  if (over) $("phi").replaceChildren(el("p", "The episode is over.", "small"));
  else if (!x) $("phi").replaceChildren(el("p", features.phi[0].startsWith("ground") ? "This method keeps the original state." : "This method has no abstract state: " + features.phi[0] + ".", "small"));
  else {
    const rows = features.phi.map((f, i) => {
      const r = el("div"), t = el("dt"), v = el("dd", x[i], same && same[i] !== x[i] ? "new" : "");
      if (features.signs) t.append(el("b", "F" + (i + 1) + " ")); t.append(feature(features, "phi", f)); r.append(t, v); return r;
    });
    if (features.of > features.phi.length) rows.push(el("p", `The ${features.phi.length} of ${features.of} features that vary most in these episodes.`, "small"));
    if (!features.phi.length) rows.push(el("p", "No state feature: every state is the same abstract state.", "small"));
    const objects = op ? BOARD.parse(op).slice(1) : [];
    if (features.roles.length) rows.unshift(el("p", features.roles.map((n, i) => `${n} = ${objects[i]}`).join(", "), "bind"));
    $("phi").replaceChildren(...rows);
  }

  const nums = q.filter(v => typeof v === "number"), hi = Math.max(...nums), lo = Math.min(...nums);
  $("actions").tBodies[0].replaceChildren(...(over ? [] : actions.map(([g, b, k], i) => {
    const r = el("tr", undefined, i === act ? "took" : ""), a = el("td"), v = el("td", q[i] === null ? "not seen" : typeof q[i] === "string" ? q[i] : q[i].toFixed(2));
    if (b < 0) a.append(el("i", "same as the original"));
    else {
      const w = rec.acts[b];
      if (features.signs) {
        const n = features.psi.length, text = w.slice(n).map(s => `F${s.slice(1)}\u00a0${s[0] === "+" ? "↑" : "↓"}`);
        a.append([...w.slice(0, n), text.join("  ") || "no listed feature changes"].join(" · "));
      } else w.forEach((s, j) => { if (j) a.append(el("br")); if (features.psi[j] && features.psi[j] !== "name") { const i = el("i"); i.append(feature(features, "psi", features.psi[j]), " "); a.append(i); } a.append(s); });
      if (!k) a.append(el("br"), el("i", "not seen in training"));
    }
    if (typeof q[i] === "number") { const bar = el("span", undefined, "bar"); bar.style.width = `${hi > lo ? 6 + 94 * (q[i] - lo) / (hi - lo) : 100}%`; v.append(bar); }
    r.append(el("td", g), a, v); return r;
  })));
  $("qnote").textContent = over ? "" : !nums.length ? "D2L's own rule: it takes a random one of the actions whose abstract action it calls good." : (want.mode === "zero" && method().method.endsWith("with slack") ? "D2L calls no action good here, so the highest training value decides. " : "") + (want.mode === "zero" ? "Q-values learned on the training maps." : `Q-values after learning on this map${domain().tested?.[1].includes("4 learners") ? " and 7 others" : ""}.` + (method().method === "Ours" ? " The abstraction was found on the training maps and stays fixed. The LLM is not used on the new maps." : method().method.startsWith("D2L") ? " The features were found on the training maps and stay fixed." : ""))
    + " Bars run from the lowest to the highest value in this state." + (features.signs ? " An arrow shows a feature that the action raises or lowers." : "");
}

function code() {
  const box = $("code").lastElementChild, out = [];
  for (const [op, f] of Object.entries(rec.features)) for (const [k, name] of [["phi", "state"], ["psi", "action"]])
    for (const [n, c] of Object.entries(f.code[k])) out.push(el("h4", `${op}, ${name} feature ${n}`), el("pre", c));
  box.replaceChildren(...out); $("code").hidden = !out.length;
}

const go = t => { step = Math.max(0, Math.min(frames() - 1, t)); show(); };
function stop() { clearInterval(timer); timer = 0; $("play").textContent = "Play"; }
function play() {
  if (timer) return stop();
  if (step === frames() - 1) go(0);
  $("play").textContent = "Pause";
  timer = setInterval(() => { go(step + 1); if (step === frames() - 1) stop(); }, 650);
}

$("domain").onchange = e => { want.domain = e.target.value; load(); };
$("set").onchange = e => { want.set = e.target.value; load(); };
$("distance").onchange = e => { want.distance = e.target.value; want.version = ""; load(); };
$("method").onchange = e => { want.method = e.target.value; want.version = ""; load(); };
$("version").onchange = e => { want.version = e.target.value; load(); };
$("pick").onsubmit = e => e.preventDefault();
$("play").onclick = play;
$("back").onclick = () => { stop(); go(step - 1); };
$("next").onclick = () => { stop(); go(step + 1); };
$("time").oninput = e => { stop(); go(+e.target.value); };
addEventListener("keydown", e => {
  if (!rec || /SELECT|INPUT/.test(e.target.tagName)) return;
  if (e.key === "ArrowRight") { stop(); go(step + 1); } else if (e.key === "ArrowLeft") { stop(); go(step - 1); }
});
const looks = new MutationObserver(() => rec && show());
looks.observe(document.documentElement, {attributes: true, attributeFilter: ["data-theme"]});

fetch("index.json").then(r => r.json()).then(d => { index = d; load(); })
  .catch(() => { $("ending").textContent = "The list of episodes could not be loaded. Reload the page to retry."; });
}
