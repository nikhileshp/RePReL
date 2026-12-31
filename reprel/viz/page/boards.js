// Draws a state as a picture. BOARD.draw(svg, {domain, map, atoms, focus, moves}) where atoms are
// strings such as "at(taxi,l_0_1)", focus the operator's objects, moves [{cell, chosen}].
const BOARD = (() => {
  const NS = "http://www.w3.org/2000/svg", C = 40;
  const HUE = {red: "#d8343f", green: "#2f9e58", blue: "#2f6fde", purple: "#8e4ec6", yellow: "#e0a800", grey: "#8b949e",
    c1: "#e4572e", c2: "#2f6fde", c3: "#2f9e58", c4: "#8e4ec6", c5: "#e0a800", c6: "#17a2a2"};
  const LIST = ["#d8343f", "#2f6fde", "#e0a800", "#8e4ec6", "#2f9e58", "#17a2a2", "#e4572e", "#8b949e"];
  const parse = a => { const [, p, r] = a.match(/^([^(]+)\((.*)\)$/) || [, a, ""]; return [p, ...(r ? r.split(",") : [])]; };
  const cell = c => c.split("_").slice(1).map(Number);
  // columns first, y up in Office; columns first, y down in MiniGrid; rows first elsewhere
  const place = {office: ([x, y], h) => [x, h - 1 - y], minigrid: ([x, y]) => [x, y]};
  const SIDE = {up: "t", north: "t", down: "b", south: "b", left: "l", west: "l", right: "r", east: "r"};
  const TURN = {up: 0, north: 0, right: 90, east: 90, down: 180, south: 180, left: 270, west: 270};

  let out, dark;
  const put = (tag, at, text) => {
    const e = document.createElementNS(NS, tag);
    for (const k in at) e.setAttribute(k, at[k]);
    if (text !== undefined) e.textContent = text;
    out.append(e);
    return e;
  };
  const rect = (x, y, w, h, fill, more = {}) => put("rect", {x, y, width: w, height: h, fill, ...more});
  const path = (d, fill, x, y, s, more = {}) => put("path", {d, fill, transform: `translate(${x} ${y}) scale(${s / 24})`, ...more});
  const word = (x, y, s, text, fill = "var(--ink)", more = {}) =>
    put("text", {x, y, "font-size": s, "font-weight": 600, "text-anchor": "middle", "dominant-baseline": "central", fill, ...more}, text);

  const ICON = {  // in a 24 by 24 box
    key: "M7 3a5 5 0 1 0 4 8l1 1h2v2h2v2h3l2 2h2v-4L12 8a5 5 0 0 0-5-5zm-1 3a1.6 1.6 0 1 1 0 3.200a1.600 1.600 0 0 1 0-3.200z",
    door: "M4 2h16v20H4zM16 11a1.400 1.400 0 1 0 0 2.800a1.400 1.400 0 0 0 0-2.800z",
    lock: "M6 10V7a6 6 0 0 1 12 0v3h2v12H4V10zm3 0h6V7a3 3 0 0 0-6 0z",
    gem: "M6 3h12l5 7-11 12L1 10z",
    taxi: "M5 9l2-5h10l2 5 3 2v8h-3v2h-3v-2H8v2H5v-2H2v-8zm3-3-1 4h10l-1-4zM5.500 13a1.500 1.500 0 1 0 0 3a1.500 1.500 0 0 0 0-3zm13 0a1.500 1.500 0 1 0 0 3a1.500 1.500 0 0 0 0-3z",
    person: "M12 2a4.500 4.500 0 1 0 0 9a4.500 4.500 0 0 0 0-9zM4 22c0-6 3-9 8-9s8 3 8 9z",
    flag: "M5 2h2v1l13 4.500L7 13v9H5z",
    tree: "M12 1l8 10h-4l5 7h-7v5h-4v-5H3l5-7H4z",
    rock: "M3 20l2-9 6-6 6 2 5 8-1 5z",
    axe: "M14 2c4 0 7 3 8 7l-6 1-2-2L5 22l-3-2L12 6z",
    hammer: "M4 3h12l5 4-2 3-4-2h-2v14H9V8H4z",
    sticks: "M3 5l2-2 16 16-2 2zM19 3l2 2L5 21l-2-2z",
    wheat: "M11 23V12C7 12 5 9 5 6c3 0 5 1 6 3 0-3 0-5 1-8 1 3 1 5 1 8 1-2 3-3 6-3 0 3-2 6-6 6v11z",
    bread: "M4 20V11C1 9 2 4 7 4h10c5 0 6 5 3 7v9z",
    house: "M12 2l11 9h-3v11h-6v-7h-4v7H4V11H1z",
    bomb: "M10 8a7.500 7.500 0 1 0 6 6l3-3-6-6zM17 5l3-3 2 2-3 3z",
    laser: "M2 9h13V6h4v3h3v5h-3v3h-4v-3h-4l-1 7H6l-1-7H2z",
    gold: "M7 5h10l3 7H4zM1 13h10l2 7H-0zM13 13h10l1 7H13z",
    mail: "M2 5h20v14H2zM3.500 6.500L12 13l8.500-6.500z",
    coffee: "M3 7h14v2h2a4 4 0 0 1 0 8h-2.500A7 7 0 0 1 10 21a7 7 0 0 1-7-7zM17 11v4h2a2 2 0 0 0 0-4zM7 1h2v4H7zM11 1h2v4h-2z",
    plant: "M8 15h8l-1 8H9zM12 14C5 14 3 9 4 4c5 0 8 3 8 8 0-6 3-9 8-9 0 6-2 11-8 11z",
    box: "M2 6l10-4 10 4v12l-10 4L2 18zM12 10.500L4.500 7.500M12 10.500l7.500-3M12 10.500V21",
    station: "M3 2h11v9h2a2 2 0 0 1 2 2v4a1 1 0 0 0 2 0V9l-3-3 1.500-1.500L22 8v9a3 3 0 0 1-6 0v-4h-2v9H3zM5 4v5h7V4z",
    monster: "M4 22V9a8 8 0 0 1 16 0v13l-3-3-2.500 3L12 19l-2.500 3L7 19zM9 8a1.800 1.800 0 1 0 0 3.600a1.800 1.800 0 0 0 0-3.600zm6 0a1.800 1.800 0 1 0 0 3.600a1.800 1.800 0 0 0 0-3.600z"};
  const PAINT = {tree: "#2f8f4e", rock: "#7d8791", axe: "#8a5a2b", hammer: "#5b6470", sticks: "#a3703a", wheat: "#d5a021",
    bread: "#c07a35", bomb: "#30363d", laser: "#d8343f", gold: "#e0a800", mail: "#2f6fde", coffee: "#7a4a21", plant: "#2f8f4e",
    goal: "#2f9e58", door: "#8a5a2b", key: "#e0a800", taxi: "#e0a800", gem: "#17a2a2", house: "#8a5a2b"};

  function icon(name, x, y, s, fill) {
    if (dark && fill === "#30363d") fill = "#b6c0cc";
    if (name === "house" || ICON[name]) path(ICON[name], fill, x, y, s, {"fill-rule": "evenodd"});
    else { put("circle", {cx: x + s / 2, cy: y + s / 2, r: s * .42, fill}); }
  }
  const arg = (atoms, p, i = 1) => new Set(atoms.filter(a => a[0] === p).map(a => a[i]));

  // what an object looks like: [icon, colour, short label]
  function look(o, type, atoms, domain) {
    const of = (p, d) => (atoms.find(a => a[0] === p && a[1] === o) || [])[2] ?? d;
    if (domain.startsWith("taxi")) return ["person", LIST[(+o.slice(1) - 1) % 8], o];
    if (domain === "boxworld") {
      const hue = HUE[of("color")] || PAINT.gem;
      return o === "gem" ? ["gem", PAINT.gem, "gem"] : [o[0] === "l" ? "lock" : "key", hue, o];
    }
    if (domain === "minigrid")
      return o === "goal" ? ["flag", PAINT.goal, "goal"] : o === "door" ? ["door", HUE[of("color")], "door"]
        : ["key", HUE[of("color")], o];
    if (domain === "dungeon")
      return o === "door" ? ["door", PAINT.door, "door"] : o.startsWith("key") ? ["key", PAINT.key, o]
        : ["monster", {dragon: "#d8343f", skeleton: "#8b949e", wraith: "#8e4ec6"}[of("kind")] || "#d8343f", o];
    if (domain === "craftworld")
      return arg(atoms, "built").has(o) ? ["house", PAINT.house, o] : arg(atoms, "baked").has(o) ? ["bread", PAINT.bread, o]
        : arg(atoms, "chopped").has(o) ? ["sticks", PAINT.sticks, o] : [type, PAINT[type] || PAINT.gem, o];
    if (domain === "goldminer") return [o.split("_")[0], PAINT[o.split("_")[0]], o];
    if (domain === "office") return ICON[o] ? [o, PAINT[o], o] : ["box", LIST[(o.charCodeAt(0) - 97) % 8], o];
    return ["box", LIST[0], o];
  }

  function cells(v) {
    const {domain, map, focus, moves} = v, atoms = v.atoms.map(parse), all = map.cells.map(cell);
    const walls = map.static.map(parse), solid = new Set(walls.filter(w => w.length === 2).map(w => w[1]));
    const rowFirst = !place[domain], a0 = Math.max(...all.map(c => c[0])) + 1, a1 = Math.max(...all.map(c => c[1])) + 1;
    const size = map.size || 0, W = Math.max(rowFirst ? a1 : a0, size), H = Math.max(rowFirst ? a0 : a1, size);
    const xy = c => rowFirst ? [c[1], c[0]] : place[domain](c, H), at = c => xy(cell(c)).map(k => k * C);
    out.setAttribute("viewBox", `-3 -3 ${W * C + 6} ${H * C + 6}`);
    rect(-3, -3, W * C + 6, H * C + 6, "var(--void)");
    for (const c of map.cells) {
      const [x, y] = at(c);
      rect(x + .5, y + .5, C - 1, C - 1, solid.has(c) ? "var(--wall)" : "var(--floor)");
    }
    for (const [p, c] of atoms) {
      if (!/rock$|^plant$|^office$/.test(p)) continue;
      const [x, y] = at(c);
      if (p === "hard_rock") rect(x + .5, y + .5, C - 1, C - 1, "var(--wall)");
      else if (p === "soft_rock") rect(x + .5, y + .5, C - 1, C - 1, "light-dark(#d9b98c,#6b5232)");
      else if (p === "plant") icon("plant", x + 9, y + 8, C - 18, PAINT.plant);
      else { rect(x + 2, y + 2, C - 4, C - 4, "light-dark(#cfe0f3,#23405c)"); word(x + C / 2, y + C - 8, 9, "office"); }
    }
    for (const [, c, d] of walls) if (d) {
      const [x, y] = at(c), s = SIDE[d];
      put("line", {x1: x + (s === "r" ? C : 0), x2: x + (s === "l" ? 0 : C), y1: y + (s === "b" ? C : 0), y2: y + (s === "t" ? 0 : C),
        stroke: "var(--wall)", "stroke-width": 4, "stroke-linecap": "round"});
    }
    if (domain === "boxworld") for (const [p, l, k] of atoms) if (p === "inside") {  // a box: its lock and its key
      const a = atoms.find(t => t[0] === "at" && t[1] === l), b = atoms.find(t => t[0] === "at" && t[1] === k);
      if (!a || !b) continue;
      const [x1, y1] = at(a[2]), [x2, y2] = at(b[2]);
      rect(Math.min(x1, x2) + 2.500, Math.min(y1, y2) + 2.500, Math.abs(x1 - x2) + C - 5, Math.abs(y1 - y2) + C - 5, "none",
        {stroke: "var(--ink)", "stroke-width": 2, rx: 4});
    }
    for (const [p, o, c] of atoms) if (p === "dest") {
      const [x, y] = at(c), hue = LIST[(+o.slice(1) - 1) % 8];
      rect(x + 3, y + 3, C - 6, C - 6, "none", {stroke: hue, "stroke-width": 2.500, "stroke-dasharray": "5 3", rx: 4});
      icon("flag", x + C - 17, y + 4 + 12 * ((+o.slice(1) - 1) % 2), 12, hue);
    }
    for (const [p, c] of atoms) if (p === "station") {
      const [x, y] = at(c);
      rect(x + 2, y + 2, C - 4, C - 4, "light-dark(#cfe0f3,#23405c)");
      icon("station", x + 10, y + 4, C - 20, "var(--orig)"); word(x + C / 2, y + C - 8, 9, "station");
    }
    const agent = domain === "taxi" ? "taxi" : "agent", here = {};
    let me;
    for (const [p, o, c] of atoms) if (p === "at") o === agent ? me = c : (here[c] ||= []).push(o);
    if (me) for (const m of moves) if (m.cell) {
      const [x1, y1] = at(me).map(k => k + C / 2), [x2, y2] = at(m.cell).map(k => k + C / 2);
      const f = .72, x = x1 + (x2 - x1) * f, y = y1 + (y2 - y1) * f, l = Math.hypot(x2 - x1, y2 - y1) || 1, u = (x2 - x1) / l, w = (y2 - y1) / l;
      if (x1 === x2 && y1 === y2) continue;
      const hue = m.chosen ? "var(--op)" : "var(--soft)", o = m.chosen ? 1 : .55;
      put("line", {x1, y1, x2: x, y2: y, stroke: hue, "stroke-width": m.chosen ? 6 : 3, opacity: o});
      const s = m.chosen ? 9 : 6;
      put("path", {d: `M${x + u * s} ${y + w * s}L${x - w * s * .8} ${y + u * s * .8}L${x + w * s * .8} ${y - u * s * .8}z`, fill: hue, opacity: o});
    }
    const types = map.types;
    for (const c in here) {
      const [x, y] = at(c), n = here[c].length + (c === me ? 1 : 0), side = Math.ceil(Math.sqrt(n)), s = (C - 8) / side;
      here[c].forEach((o, i) => {
        if (c === me) i += 1;
        const [name, hue, label] = look(o, types[o], atoms, domain), px = x + 4 + (i % side) * s, py = y + 4 + Math.floor(i / side) * s;
        if (focus.has(o)) rect(px - 1.500, py - 1.500, s + 3, s + 3, "none", {stroke: "var(--op)", "stroke-width": 3, rx: 5});
        const tall = n === 1 && label.length < 4;
        icon(name, px + (tall ? 5 : 1), py + (tall ? 0 : 1), s - (tall ? 11 : 3), hue);
        if (tall) word(x + C / 2, y + C - 9, 9, label);
        const hp = atoms.find(a => a[0] === "hp" && a[1] === o);
        if (hp) word(px + s / 2, py + s - 3, Math.max(8, s / 4), hp[2].slice(2) + " hp", "var(--ink)", {stroke: "var(--floor)", "stroke-width": 3, "paint-order": "stroke"});
      });
    }
    if (me) {
      const [x, y] = at(me), n = (here[me] || []).length + 1, s = (C - 6) / Math.ceil(Math.sqrt(n));
      const face = (atoms.find(a => a[0] === "facing") || []).at(-1);
      if (domain.startsWith("taxi")) {
        icon("taxi", x + 3, y + 3, s, PAINT.taxi);
        const fuel = [...arg(atoms, "fuel")][0], tank = [...arg(atoms, "tank")][0];
        if (fuel) {  // the bar under the taxi: how full the tank is
          rect(x + 4, y + C - 7, C - 8, 4, "var(--floor)", {stroke: "var(--ink)", "stroke-width": 1});
          rect(x + 4, y + C - 7, (C - 8) * fuel.slice(1) / tank.slice(1), 4, "#2f9e58");
        }
        [...arg(atoms, "in"), ...arg(atoms, "carried")].forEach((p, i) => icon("person", x + 6 + i * 11, y + 15, 14, look(p, "", atoms, domain)[1]));
      } else if (face in TURN)
        put("path", {d: "M0 -14L11 12L0 6L-11 12z", fill: "var(--orig)", stroke: "var(--bg)", "stroke-width": 1.500,
          transform: `translate(${x + 3 + s / 2} ${y + 3 + s / 2}) rotate(${TURN[face]}) scale(${s / 34})`});
      else icon("person", x + 3, y + 3, s, "var(--orig)");
    }
  }

  function blocks(v) {
    const atoms = v.atoms.map(parse), names = Object.keys(v.map.types).filter(o => v.map.types[o] === "block").sort();
    const n = names.length, on = Object.fromEntries(atoms.filter(a => a[0] === "on").map(a => [a[2], a[1]]));
    const W = n * 46, H = n * 34 + 60, held = [...arg(atoms, "holding")][0];
    out.setAttribute("viewBox", `0 0 ${W} ${H}`);
    rect(0, 0, W, H, "var(--floor)"); rect(0, H - 8, W, 8, "var(--wall)");
    const one = (b, x, y) => {
      rect(x, y, 38, 32, LIST[names.indexOf(b) % 8], {rx: 4, stroke: v.focus.has(b) ? "var(--ink)" : "none", "stroke-width": 4});
      word(x + 19, y + 16, 15, b, "#fff");
    };
    names.forEach((b, i) => {
      if (!arg(atoms, "on-table").has(b)) return;
      for (let y = H - 41, x = i * 46 + 4; b; b = on[b], y -= 34) one(b, x, y);
    });
    put("path", {d: `M${W / 2} 0v10M${W / 2 - 24} 26v-14h48v14`, fill: "none", stroke: "var(--wall)", "stroke-width": 4});
    if (held) one(held, W / 2 - 19, 16);
  }

  function hanoi(v) {
    const atoms = v.atoms.map(parse), rods = Object.keys(v.map.types).filter(o => v.map.types[o] === "rod").sort();
    const n = Object.keys(v.map.types).filter(o => v.map.types[o] === "disk").length, D = 124, H = n * 16 + 56;
    out.setAttribute("viewBox", `0 0 ${rods.length * D} ${H}`);
    rect(0, 0, rods.length * D, H, "var(--floor)");
    rods.forEach((r, i) => {
      const x = i * D + D / 2, hot = v.focus.has(r);
      rect(x - 3, 14, 6, H - 36, hot ? "var(--op)" : "var(--wall)"); rect(x - 58, H - 24, 116, 5, hot ? "var(--op)" : "var(--wall)");
      word(x, H - 9, 13, r);
      atoms.filter(a => a[0] === "on-rod" && a[2] === r).map(a => a[1]).sort((a, b) => b.slice(1) - a.slice(1)).forEach((d, k) => {
        const w = 26 + 86 * d.slice(1) / n, y = H - 40 - k * 16;
        rect(x - w / 2, y, w, 15, LIST[(d.slice(1) - 1) % 8], {rx: 7, stroke: v.focus.has(d) ? "var(--ink)" : "none", "stroke-width": 3});
        word(x, y + 8, 11, d, "#fff");
      });
    });
  }

  function logistics(v) {
    const atoms = v.atoms.map(parse), cities = Object.keys(v.map.types).filter(o => v.map.types[o] === "city").sort();
    const cols = Math.min(3, cities.length > 4 ? 3 : 2), rows = Math.ceil(cities.length / cols), W = 170, H = 128;
    out.setAttribute("viewBox", `0 0 ${cols * W} ${rows * H}`);
    rect(0, 0, cols * W, rows * H, "var(--bg)");
    const dest = Object.fromEntries(atoms.filter(a => a[0] === "dest").map(a => [a[1], a[2]]));
    const box = (b, x, y) => {
      const hue = LIST[(b.slice(1) - 1) % 8];
      rect(x, y, 34, 26, hue, {rx: 3, stroke: v.focus.has(b) ? "var(--ink)" : "none", "stroke-width": 4});
      word(x + 17, y + 13, 13, b, "#fff");
    };
    const go = v.moves.find(m => m.chosen), docked = atoms.some(a => a[0] === "docked");
    cities.forEach((c, i) => {
      const x = i % cols * W + 5, y = Math.floor(i / cols) * H + 5, here = atoms.filter(a => a[0] === "at" && a[2] === c).map(a => a[1]);
      rect(x, y, W - 10, H - 10, "var(--floor)", {rx: 8, stroke: go && go.cell === c ? "var(--op)" : "var(--line)", "stroke-width": go && go.cell === c ? 4 : 1.500});
      word(x + 16, y + 15, 15, c);
      Object.keys(dest).filter(b => dest[b] === c).forEach((b, k) => { icon("flag", x + 34 + k * 34, y + 7, 14, LIST[(b.slice(1) - 1) % 8]); word(x + 56 + k * 34, y + 14, 11, b); });
      here.filter(o => o !== "truck").forEach((b, k) => box(b, x + 8 + k * 38, y + 28));
      if (here.includes("truck")) {
        const tx = x + 28, ty = y + 62;
        rect(tx, ty, 84, 34, "var(--orig)", {rx: 3}); rect(tx + 86, ty + 10, 26, 24, "var(--orig)", {rx: 4});
        for (const k of [18, 66, 98]) put("circle", {cx: tx + k, cy: ty + 37, r: 7, fill: "var(--wall)", stroke: "var(--floor)", "stroke-width": 2});
        [...arg(atoms, "in")].forEach((b, k) => box(b, tx + 4 + k * 37, ty + 4));
        if (docked) word(tx - 14, ty + 40, 11, "dock", "var(--op)");
      }
    });
  }

  const KIND = {blocksworld: blocks, hanoi, logistics};
  return {parse, draw(svg, v) {
    out = svg;
    dark = matchMedia("(prefers-color-scheme: dark)").matches && document.documentElement.dataset.theme !== "light" || document.documentElement.dataset.theme === "dark";
    svg.replaceChildren();
    (KIND[v.domain] || cells)(v);
  }, look, hue: HUE};
})();
