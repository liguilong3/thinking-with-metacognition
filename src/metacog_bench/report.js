for (const button of document.querySelectorAll("button[data-id]")) {
  button.addEventListener("click", () => {
    const wasVisible = button.getAttribute("aria-pressed") === "true";
    if (wasVisible && document.querySelectorAll('button[aria-pressed="true"]').length === 1) return;
    button.setAttribute("aria-pressed", String(!wasVisible));
    for (const line of document.querySelectorAll('[data-line="' + button.dataset.id + '"]')) {
      line.style.display = wasVisible ? "none" : "";
    }
  });
}
for (const hit of document.querySelectorAll(".hit")) {
  const figure = hit.closest("figure");
  const output = figure.querySelector("output");
  hit.querySelector("title").remove();
  hit.addEventListener("pointerenter", e => {
    output.textContent = hit.dataset.tip;
    const bounds = figure.getBoundingClientRect();
    const right = e.clientX - bounds.left < bounds.width / 2;
    output.style.right = right ? "0" : "auto";
    output.style.left = right ? "auto" : "0";
    output.hidden = false;
  });
  hit.addEventListener("pointerleave", () => { output.hidden = true; });
}
