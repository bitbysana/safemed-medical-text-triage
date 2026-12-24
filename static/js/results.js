import { readData } from "./dom.js";
import { mountHandoff } from "./handoff.js";
import { heatmap, histogramChart, onResize, reliabilityChart } from "./charts.js";

const data = readData("chart-data");
const form = document.getElementById("method-form");

if (data) {
  const reliability = document.getElementById("reliability");
  const setOutcomes = mountHandoff(document.getElementById("explorer"), {
    rate: Number(document.getElementById("explorer").dataset.rate),
    ranked: data.methods.mc_dropout.ranked,
  });

  const drawReliability = (width) => {
    const name = form.elements.method.value;
    const method = data.methods[name];
    reliabilityChart(reliability, {
      width,
      color: `var(--${name})`,
      bins: method.reliability,
      title: `Reliability of ${method.title}`,
    });
  };

  form.addEventListener("change", () => {
    setOutcomes(data.methods[form.elements.method.value].ranked);
    drawReliability(reliability.clientWidth);
  });
  onResize(reliability, drawReliability);

  const newsDoubt = document.getElementById("news-doubt");
  onResize(newsDoubt, (width) =>
    histogramChart(newsDoubt, {
      width,
      limit: data.threshold,
      edges: data.histogram.edges,
      title: "Doubt on statements and on news articles",
      series: [
        { label: "Statements", color: "var(--softmax)", shares: data.histogram.statements },
        { label: "News articles", color: "var(--temperature)", shares: data.histogram.news },
      ],
    }),
  );
  heatmap(document.getElementById("confusion"), {
    labels: data.labels,
    counts: data.confusion,
    caption: "Rows are the true label, columns are what the model said.",
  });
}
