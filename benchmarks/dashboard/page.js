// The theme button, the tip of a point, and the chart of a model.

document.getElementById("theme").addEventListener("click", () => {
  const root = document.documentElement;
  root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark";
  try { localStorage.setItem("theme", root.dataset.theme); } catch {}
});

const tip = document.createElement("div");
tip.className = "tip";
document.body.append(tip);
function showTip(event) {
  const at = event.target.closest?.("[data-tip]");
  tip.replaceChildren(...(at ? at.dataset.tip.split("\n") : []).map(line => {
    const row = document.createElement("div");
    row.textContent = line;
    return row;
  }));
  if (!at) return;
  const box = at.getBoundingClientRect();
  tip.style.left = Math.min(box.right, innerWidth - tip.offsetWidth - 8) + "px";
  tip.style.top = Math.max(8, box.top - tip.offsetHeight) + "px";
}
for (const event of ["pointerover", "focusin"]) document.addEventListener(event, showTip);

// Round numbers from 0 to past the highest, four to eight of them.
function ticks(highest) {
  const power = 10 ** Math.floor(Math.log10(highest));
  const step = [0.2, 0.5, 1, 2].map(share => share * power).find(step => highest / step <= 7);
  return Array.from({ length: Math.ceil(highest / step) + 1 }, (_, i) => i * step);
}

const WIDTH = 820, HEIGHT = 440, LEFT = 64, TOP = 12;  // of the plot, and the room for the labels

function element(tag, attributes, text = "") {
  const made = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attributes)) made.setAttribute(name, value);
  made.textContent = text;
  return made;
}

// results are newest first. Each has a series: a framework on a machine, which has two lines, AKLR off and on.
function startChart({ y, results }) {
  const [svg, legend, xTitle] = ["svg", ".legend", ".x-title"].map(name => document.querySelector(`#chart ${name}`));
  const [precision, xMetric, date] = ["precision", "x-metric", "run-date"].map(id => document.getElementById(id));
  const hidden = new Set();
  svg.setAttribute("viewBox", `0 0 ${LEFT + WIDTH + 36} ${TOP + HEIGHT + 30}`);

  function draw() {
    const x = xMetric.value, shown = new Map();
    for (const result of results.filter(result => result.precision === precision.value))
      if ((!date.value || result.time.slice(0, 10) <= date.value) && !shown.has(result.series))
        shown.set(result.series, result);
    const lines = [...shown.values()].sort((a, b) => a.color - b.color).flatMap(result =>
      ["off", "on"].map(mode => ({
        ...result, mode, name: result.series + (mode === "on" ? " + AKLR" : ""),
        points: Object.entries(result.details[mode]),
      })));
    const visible = lines.filter(line => !hidden.has(line.name));

    const highest = metric => Math.max(...visible.flatMap(line => line.points.map(([, values]) => values[metric])), 0) || 1;
    const xTicks = ticks(highest(x)), yTicks = ticks(highest(y));
    const placeX = value => LEFT + value / xTicks.at(-1) * WIDTH;
    const placeY = value => TOP + HEIGHT * (1 - value / yTicks.at(-1));
    const format = value => value.toLocaleString("en", { maximumSignificantDigits: 4 });

    svg.replaceChildren();
    for (const tick of yTicks) {
      svg.append(element("line", { x1: LEFT, x2: LEFT + WIDTH, y1: placeY(tick), y2: placeY(tick) }));
      svg.append(element("text", { class: "end", x: LEFT - 10, y: placeY(tick) + 4 }, format(tick)));
    }
    for (const tick of xTicks)
      svg.append(element("text", { x: placeX(tick), y: TOP + HEIGHT + 20 }, format(tick)));
    for (const { color, mode, points } of visible)
      svg.append(element("polyline", {
        class: `color${color} ${mode}`,
        points: points.map(([, values]) => `${placeX(values[x])},${placeY(values[y])}`).join(" "),
      }));
    for (const { color, mode, name, points, time, aklr } of visible)
      for (const [concurrency, values] of points) {
        const at = { cx: placeX(values[x]), cy: placeY(values[y]) };
        const about = [`${name}, ${concurrency}`, `${y}: ${format(values[y])}`, `${x}: ${format(values[x])}`, `${time}, AKLR ${aklr}`];
        const point = element("g", { class: `color${color} ${mode}`, "data-tip": about.join("\n"), tabindex: 0 });
        point.append(element("circle", { class: "hit", ...at, r: 14 }), element("circle", { ...at, r: 4.5 }));
        if (mode === "on") point.append(element("text", { x: at.cx + 8, y: at.cy - 8 }, concurrency));
        svg.append(point);
      }
    xTitle.textContent = `${x}, ${x.endsWith("(s)") ? "lower" : "higher"} is better`;

    legend.replaceChildren(...lines.map(({ color, mode, name }) => {
      const key = document.createElement("button");
      key.className = `key color${color} ${mode}`;
      key.setAttribute("aria-pressed", !hidden.has(name));
      key.append(document.createElement("i"), name);
      key.addEventListener("click", () => {
        if (!hidden.delete(name)) hidden.add(name);
        draw();
      });
      return key;
    }));
  }
  for (const select of [precision, xMetric, date]) select.addEventListener("change", draw);
  draw();
}

const chartData = document.getElementById("chart-data");
if (chartData) startChart(JSON.parse(chartData.textContent));
