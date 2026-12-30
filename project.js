// Shared by the project pages (ats, nvgs, progs): copy buttons, rows of choices and the comparison player.
(() => {
  for (const box of document.querySelectorAll(".bibtex")) {
    const button = box.querySelector(".copy-button"), entry = box.querySelector("pre");
    button.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(entry.textContent);
      } catch {  // only allowed on https and localhost: copy the selected text instead
        getSelection().selectAllChildren(entry);
        document.execCommand("copy");
      }
      button.textContent = "Copied";
      setTimeout(() => { button.textContent = "Copy"; }, 1500);
    });
  }

  function make(parent, tag, className, text = "") {
    const e = document.createElement(tag);
    e.className = className;
    e.textContent = text;
    if (tag === "button") e.type = "button";
    parent.append(e);
    return e;
  }

  // A row of buttons of which one is chosen; pick(i) is called when that changes.
  function choices(row, names, pick) {
    const buttons = names.map((name, i) => {
      const b = make(row, "button", "pill", name);
      b.setAttribute("aria-pressed", i === 0);
      b.addEventListener("click", () => {
        buttons.forEach((other) => other.setAttribute("aria-pressed", other === b));
        pick(i);
      });
      return b;
    });
  }

  // Two versions of a video on one stage. The split between them follows the mouse, or a horizontal drag on a phone;
  // onSplit is called with its place, 0 to 1. The videos only play while they are on the screen.
  function player(stage, videos, onSplit) {
    const bar = make(stage, "div", "cmp-split"), loading = make(stage, "span", "cmp-loading", "Loading…");
    const left = make(stage, "span", "cmp-label cmp-label-left"), right = make(stage, "span", "cmp-label cmp-label-right");
    const button = make(stage, "button", "round-button cmp-play");
    let paused = false, visible = false;

    function update() {
      const on = visible && !paused;
      for (const v of videos) if (on) v.play().catch(() => {}); else v.pause();
      button.textContent = paused ? "▶" : "❚❚";
      button.setAttribute("aria-label", paused ? "Play" : "Pause");
    }
    button.addEventListener("click", () => { paused = !paused; update(); });
    new IntersectionObserver((entries) => { visible = entries[entries.length - 1].isIntersecting; update(); }).observe(stage);

    function split(x) {
      x = Math.min(1, Math.max(0, x));
      bar.style.left = 100 * x + "%";
      onSplit(x);
    }
    function follow(e) {
      const r = stage.getBoundingClientRect();
      split((e.clientX - r.left) / r.width);
    }
    stage.addEventListener("pointermove", (e) => {
      if (e.pointerType === "mouse" || stage.hasPointerCapture(e.pointerId)) follow(e);
    });
    stage.addEventListener("pointerdown", (e) => {
      if (e.target === button) return;
      if (e.pointerType !== "mouse") stage.setPointerCapture(e.pointerId);
      follow(e);
    });

    for (const v of videos) {
      Object.assign(v, { muted: true, playsInline: true, preload: "auto" });
      v.addEventListener("loadeddata", () => { loading.hidden = videos.every((w) => w.readyState >= 2); });
      v.addEventListener("error", () => { loading.textContent = "Could not load this video"; });
    }
    split(0.5);

    return {
      load(...urls) {
        loading.textContent = "Loading…";
        loading.hidden = false;
        videos.forEach((v, i) => { v.src = urls[i]; });
        update();
      },
      label(l, r) {
        [[left, l], [right, r]].forEach(([e, text]) => { e.textContent = text; e.classList.toggle("is-ours", text === "Ours"); });
      },
    };
  }

  window.project = { make, choices, player };
})();
