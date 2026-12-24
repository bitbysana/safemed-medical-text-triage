import { element, percent, requestJSON } from "./dom.js";

const form = document.getElementById("triage-form");
const result = document.getElementById("result");
const button = form?.querySelector("[type=submit]");
const textarea = form?.querySelector("textarea");
const crisisNote = document.getElementById("crisis-note");
let latest = 0;

const VERDICTS = {
  answer: (data) => [
    `SafeMed answers: ${data.label}`,
    `Over ${data.passes} passes its doubt stayed under the limit, so the case does not need a person.`,
  ],
  defer: (data) => [
    "A person should read this",
    `The closest match is ${data.label}, but over ${data.passes} passes the doubt went past the limit.`,
  ],
  unknown: (data) => [
    `Closest match: ${data.label}`,
    "There is no deferral limit yet. Run python -m pipeline.evaluate to set one.",
  ],
};

function voteRow({ label, passes, probability }) {
  const marks = passes.map((value) => element("i", { style: `--at: ${value}` }));

  return element(
    "li",
    { class: "vote" },
    element("span", {}, label),
    element("b", {}, percent(probability)),
    element("div", { class: "vote-track", "aria-hidden": "true" }, ...marks),
  );
}

function gauge({ doubt, decision, doubt_limit: limit }) {
  const name = decision === "defer" ? "gauge over" : "gauge";
  const track = element("div", { class: name, style: "--level: 0" }, element("i"));

  if (limit !== null) {
    track.style.setProperty("--limit", limit);
    track.append(element("span", {}, "Goes to a person"));
  }

  requestAnimationFrame(() => requestAnimationFrame(() => track.style.setProperty("--level", Math.min(doubt, 1))));
  return track;
}

function show(data) {
  const [title, explanation] = VERDICTS[data.decision](data);

  crisisNote.hidden = !data.show_crisis_note;
  result.replaceChildren(
    element(
      "div",
      { class: `verdict arrive ${data.decision}` },
      element("h2", {}, title),
      element("p", {}, explanation),
    ),
    element(
      "div",
      { class: "panel" },
      element("h3", {}, "Doubt"),
      element("p", {}, `${percent(data.doubt, 0)} of the most it could be`),
      gauge(data),
    ),
    element(
      "div",
      { class: "panel" },
      element("h3", {}, "What each pass said"),
      element("p", {}, "Every dot is one pass. Spread-out dots mean the model changes its mind."),
      element("ul", { class: "votes" }, ...data.classes.map(voteRow)),
    ),
    element(
      "p",
      { class: "small muted" },
      `One pass without dropout was ${percent(data.raw_confidence)} sure, ` +
        `or ${percent(data.scaled_confidence)} after temperature scaling.`,
    ),
  );
}

async function submit(event) {
  event.preventDefault();
  const request = ++latest;
  button.disabled = true;
  button.textContent = "Reading";

  try {
    const data = await requestJSON(form.action, { text: textarea.value.trim() });
    if (request === latest) show(data);
  } catch (error) {
    crisisNote.hidden = true;
    result.replaceChildren(element("p", { class: "error", role: "alert" }, error.message));
  } finally {
    button.disabled = false;
    button.textContent = "Triage";
  }
}

if (form) {
  form.addEventListener("submit", submit);
  form.addEventListener("click", ({ target }) => {
    if (!target.matches(".chip")) return;
    textarea.value = target.dataset.text;
    form.requestSubmit();
  });
  textarea.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
      event.preventDefault();
      form.requestSubmit();
    }
  });
}
