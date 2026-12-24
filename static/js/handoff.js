import { percent, readData } from "./dom.js";

const DOTS_PER_COLUMN = 20;
const MAX_COLUMNS = 60;

export function countRight(ranked) {
  const right = [0];

  for (const outcome of ranked) {
    right.push(right[right.length - 1] + Number(outcome));
  }

  return right;
}

export function splitAt(right, answered) {
  const total = right.length - 1;
  const deferred = total - answered;

  return {
    answered,
    deferred,
    accuracy: answered ? right[answered] / answered : null,
    wrongDeferred: deferred - (right[total] - right[answered]),
  };
}

export function mountHandoff(root, { ranked, rate }) {
  const canvas = root.querySelector("canvas");
  const slider = root.querySelector("input");
  const output = (name) => root.querySelector(`[data-output=${name}]`);
  let outcomes = ranked;
  let right = countRight(outcomes);

  const draw = () => {
    const styles = getComputedStyle(root);
    const total = outcomes.length;
    const width = canvas.clientWidth;
    const columns = Math.min(MAX_COLUMNS, Math.floor(width / 10));
    const slot = width / columns;
    const radius = Math.min(slot * 0.32, 5);
    const height = slot * DOTS_PER_COLUMN * Math.min(1, 13 / slot);
    const row = height / DOTS_PER_COLUMN;
    const scale = devicePixelRatio;
    const context = canvas.getContext("2d");

    canvas.style.height = `${height}px`;
    canvas.width = width * scale;
    canvas.height = height * scale;
    context.scale(scale, scale);

    for (let column = 0; column < columns; column += 1) {
      const from = Math.round((column / columns) * total);
      const to = Math.round(((column + 1) / columns) * total);
      const share = to > from ? 1 - (right[to] - right[from]) / (to - from) : 0;
      const wrong = Math.round(share * DOTS_PER_COLUMN);

      for (let dot = 0; dot < DOTS_PER_COLUMN; dot += 1) {
        const isWrong = dot < wrong;
        context.fillStyle = styles.getPropertyValue(isWrong ? "--wrong" : "--right");
        context.beginPath();
        context.arc((column + 0.5) * slot, height - (dot + 0.5) * row, Math.min(radius, row * 0.36), 0, Math.PI * 2);
        context.fill();
      }
    }
  };

  const update = () => {
    const total = outcomes.length;
    const answered = Math.round((slider.value / 100) * total);
    const { deferred, accuracy, wrongDeferred } = splitAt(right, answered);
    const accuracyText = accuracy === null ? "Nothing answered" : `${percent(accuracy)} right`;

    root.style.setProperty("--position", `${slider.value}%`);
    output("answered").textContent = accuracyText;
    output("answered-count").textContent = `${answered.toLocaleString()} of ${total.toLocaleString()} cases`;
    output("deferred").textContent = deferred.toLocaleString();
    output("deferred-count").textContent = `${wrongDeferred.toLocaleString()} of them would have been wrong`;
    slider.setAttribute("aria-valuetext", `${answered} answered, ${accuracyText}, ${deferred} passed on`);
  };

  slider.value = (1 - rate) * 100;
  slider.addEventListener("input", update);
  new ResizeObserver(draw).observe(canvas.parentElement);
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", draw);
  draw();
  update();

  return (next) => {
    outcomes = next;
    right = countRight(outcomes);
    draw();
    update();
  };
}

const root = document.getElementById("handoff");
const data = readData("handoff-data");

if (root && data) mountHandoff(root, data);
