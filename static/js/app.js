document.addEventListener("click", async (event) => {
  const command = event.target.closest(".command");

  if (!command) return;

  const text = command.dataset.command ?? command.textContent.trim();
  command.dataset.command = text;

  try {
    await navigator.clipboard.writeText(text);
    command.textContent = "Copied";
    setTimeout(() => (command.textContent = text), 1200);
  } catch {
    getSelection().selectAllChildren(command);
  }
});

document.querySelector(".navigation [aria-current]")?.scrollIntoView({ block: "nearest", inline: "center" });
