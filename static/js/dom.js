export const percent = (value, digits = 1) => `${(value * 100).toFixed(digits)}%`;

export function element(tag, attributes = {}, ...children) {
  const node = document.createElement(tag);

  for (const [name, value] of Object.entries(attributes)) {
    node.setAttribute(name, value);
  }

  node.append(...children);
  return node;
}

export function readData(id) {
  const source = document.getElementById(id);

  return source ? JSON.parse(source.textContent) : null;
}

export async function requestJSON(url, body) {
  const options = body && {
    method: "POST",
    body: JSON.stringify(body),
    headers: {
      "Content-Type": "application/json",
      "X-CSRFToken": document.querySelector("meta[name=csrf-token]").content,
    },
  };
  const response = await fetch(url, options);
  const data = await response.json().catch(() => ({}));

  if (!response.ok) {
    throw new Error(data.error ?? "The server could not answer. Try again.");
  }

  return data;
}
