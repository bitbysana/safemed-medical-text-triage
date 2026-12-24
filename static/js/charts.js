import { element, percent } from "./dom.js";

const MARGIN = { top: 26, right: 14, bottom: 44, left: 46 };
const NAMESPACE = "http://www.w3.org/2000/svg";

const tooltip = element("div", { class: "tooltip", hidden: "" });
document.body.append(tooltip);

export function shape(tag, attributes = {}, text = "") {
  const node = document.createElementNS(NAMESPACE, tag);

  for (const [name, value] of Object.entries(attributes)) {
    node.setAttribute(name, value);
  }

  node.textContent = text;
  return node;
}

export function describe(node, text) {
  const move = (event) => {
    const { width, height } = tooltip.getBoundingClientRect();
    const x = Math.min(Math.max(8, event.clientX - width / 2), innerWidth - width - 8);
    const y = event.clientY - height - 14;
    tooltip.style.transform = `translate(${x}px, ${y < 8 ? event.clientY + 18 : y}px)`;
  };

  node.addEventListener("pointerenter", (event) => {
    tooltip.textContent = text;
    tooltip.hidden = false;
    move(event);
  });
  node.addEventListener("pointermove", move);
  node.addEventListener("pointerleave", () => (tooltip.hidden = true));
}

function tickAnchor(index, count, edgeLabels) {
  if (!edgeLabels) return "middle";
  return index === 0 ? "start" : index === count - 1 ? "end" : "middle";
}

export function onResize(container, draw) {
  let width = 0;

  new ResizeObserver(([entry]) => {
    const next = Math.round(entry.contentRect.width);
    if (!next || next === width) return;
    width = next;
    draw(width);
  }).observe(container);
}

export function frame({
  title,
  width,
  xTicks,
  yTicks,
  xDomain,
  yDomain,
  xLabel,
  yLabel,
  format,
  xFormat,
  edgeLabels,
  height = 360,
}) {
  const svg = shape("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": title });
  const innerWidth = width - MARGIN.left - MARGIN.right;
  const innerHeight = height - MARGIN.top - MARGIN.bottom;
  const x = (value) => MARGIN.left + ((value - xDomain[0]) / (xDomain[1] - xDomain[0])) * innerWidth;
  const y = (value) => MARGIN.top + innerHeight - ((value - yDomain[0]) / (yDomain[1] - yDomain[0])) * innerHeight;

  for (const tick of yTicks) {
    svg.append(
      shape("line", { class: "grid", x1: MARGIN.left, x2: width - MARGIN.right, y1: y(tick), y2: y(tick) }),
      shape("text", { x: MARGIN.left - 8, y: y(tick) + 4, "text-anchor": "end" }, format(tick)),
    );
  }

  xTicks.forEach((tick, index) => {
    const anchor = tickAnchor(index, xTicks.length, edgeLabels);
    const label = (xFormat ?? format)(tick);
    svg.append(shape("text", { x: x(tick), y: height - MARGIN.bottom + 18, "text-anchor": anchor }, label));
  });

  svg.append(
    shape("text", { x: MARGIN.left + innerWidth / 2, y: height - 6, "text-anchor": "middle" }, xLabel),
    shape("text", { x: 0, y: 11 }, yLabel),
  );

  return { svg, x, y, bottom: MARGIN.top + innerHeight, top: MARGIN.top, right: width - MARGIN.right };
}

export function numbers(headers, rows) {
  const cells = (tag, values) =>
    element("tr", {}, ...values.map((value, index) => element(tag, index ? { class: "number" } : {}, value)));

  return element(
    "details",
    { class: "numbers" },
    element("summary", {}, "Show the numbers"),
    element(
      "div",
      { class: "table" },
      element(
        "table",
        {},
        element("thead", {}, cells("th", headers)),
        element("tbody", {}, ...rows.map((row) => cells("td", row))),
      ),
    ),
  );
}

export function legend(items) {
  return element(
    "ul",
    { class: "legend" },
    ...items.map(({ label, color, opacity = 1 }) =>
      element(
        "li",
        {},
        element("i", { class: "key", style: `--key: ${color}; opacity: ${opacity}` }),
        label,
      ),
    ),
  );
}

export function reliabilityChart(container, { title, bins, color, width }) {
  const ticks = [0, 0.25, 0.5, 0.75, 1];
  const wholePercent = (value) => percent(value, 0);
  const { svg, x, y } = frame({
    title,
    width,
    xTicks: ticks,
    yTicks: ticks,
    xDomain: [0, 1],
    yDomain: [0, 1],
    format: wholePercent,
    xLabel: "How sure the model was",
    yLabel: "How often it was right",
  });
  const rows = [];

  bins.count.forEach((count, index) => {
    if (!count) return;

    const left = x(bins.lower[index]) + 1;
    const barWidth = x(bins.upper[index]) - left - 1;
    const accuracy = bins.accuracy[index];
    const confidence = bins.confidence[index];
    const top = y(Math.max(accuracy, confidence));
    const bottom = y(Math.min(accuracy, confidence));
    const mark = shape("g");

    mark.append(
      shape("rect", { x: left, width: barWidth, y: top, height: Math.max(bottom - top, 0), fill: color, opacity: 0.25 }),
      shape("rect", { x: left, width: barWidth, y: y(accuracy), height: y(0) - y(accuracy), fill: color, rx: 3 }),
      shape("rect", { class: "hit", x: left - 1, width: barWidth + 2, y: y(1), height: y(0) - y(1) }),
    );
    describe(
      mark,
      `Confidence ${percent(confidence)}\nRight ${percent(accuracy)} of the time\n${count.toLocaleString()} cases`,
    );
    svg.append(mark);
    rows.push([
      `${wholePercent(bins.lower[index])} to ${wholePercent(bins.upper[index])}`,
      count.toLocaleString(),
      percent(confidence),
      percent(accuracy),
    ]);
  });

  svg.append(shape("line", { class: "reference", x1: x(0), y1: y(0), x2: x(1), y2: y(1) }));
  container.replaceChildren(
    svg,
    legend([
      { label: "Right", color },
      { label: "Gap between confidence and accuracy", color, opacity: 0.25 },
    ]),
    numbers(["Confidence", "Cases", "Mean confidence", "Accuracy"], rows),
  );
}

export function histogramChart(container, { title, edges, series, limit, width }) {
  const peak = Math.max(...series.flatMap(({ shares }) => shares));
  const step = peak > 0.4 ? 0.2 : peak > 0.2 ? 0.1 : 0.05;
  const top = Math.ceil(peak / step) * step;
  const yTicks = Array.from({ length: Math.round(top / step) + 1 }, (_, index) => index * step);
  const last = edges[edges.length - 1];
  const { svg, x, y, top: upper, bottom } = frame({
    title,
    width,
    yTicks,
    height: 340,
    edgeLabels: true,
    xDomain: [0, last],
    yDomain: [0, top],
    xTicks: [0, last],
    xLabel: "Doubt",
    yLabel: "Share of texts",
    format: (value) => percent(value, 0),
    xFormat: (value) => (value ? "Completely unsure" : "Certain"),
  });

  edges.slice(0, -1).forEach((edge, index) => {
    const group = shape("g");
    const slot = x(edges[index + 1]) - x(edge);
    const barWidth = (slot - 4) / series.length;

    series.forEach(({ color, shares }, position) => {
      const height = y(0) - y(shares[index]);
      group.append(
        shape("rect", {
          rx: 2,
          height,
          fill: color,
          width: barWidth,
          y: y(shares[index]),
          x: x(edge) + 1 + position * (barWidth + 1),
        }),
      );
    });
    group.append(shape("rect", { class: "hit", x: x(edge), width: slot, y: upper, height: bottom - upper }));
    describe(group, series.map(({ label, shares }) => `${label}: ${percent(shares[index])}`).join("\n"));
    svg.append(group);
  });

  if (limit) {
    const fitsRight = limit < last * 0.6;

    svg.append(
      shape("line", { class: "reference", x1: x(limit), x2: x(limit), y1: upper - 10, y2: bottom }),
      shape(
        "text",
        { class: "strong", x: x(limit), y: 11, "text-anchor": fitsRight ? "start" : "end" },
        "Deferred from here",
      ),
    );
  }

  container.replaceChildren(
    svg,
    legend(series),
    numbers(
      ["Doubt from", ...series.map(({ label }) => label)],
      edges
        .slice(0, -1)
        .map((edge, index) => [edge.toFixed(2), ...series.map(({ shares }) => percent(shares[index]))]),
    ),
  );
}

export function heatmap(container, { labels, counts, caption }) {
  const head = element("tr", {}, element("td"), ...labels.map((label) => element("th", { scope: "col" }, label)));
  const body = counts.map((row, index) => {
    const total = row.reduce((sum, count) => sum + count, 0);

    return element(
      "tr",
      {},
      element("th", { scope: "row" }, labels[index]),
      ...row.map((count, column) => {
        const share = total ? count / total : 0;
        const cell = element("td", { style: `--share: ${share.toFixed(3)}` }, percent(share, 0));
        cell.classList.toggle("dark", share > 0.6);
        describe(cell, `${labels[index]} read as ${labels[column]}\n${count} of ${total} cases`);
        return cell;
      }),
    );
  });

  container.replaceChildren(
    element(
      "table",
      {},
      element("caption", { class: "small muted" }, caption),
      element("thead", {}, head),
      element("tbody", {}, ...body),
    ),
  );
}
