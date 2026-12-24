// Light / dark theme for the project pages, shared with the homepage: the visitor's choice (kept in this browser)
// or else the system setting. Load it in <head> without defer so the theme is set before the page paints.
(() => {
  const root = document.documentElement;
  const saved = localStorage.getItem("theme");
  const apply = (dark) => root.classList.toggle("dark", dark);
  apply(saved ? saved === "dark" : matchMedia("(prefers-color-scheme: dark)").matches);
  document.addEventListener("DOMContentLoaded", () => {
    const style = document.createElement("style");
    style.textContent = `
      .theme-toggle{position:fixed;top:14px;right:14px;z-index:1000;display:grid;place-items:center;width:40px;height:40px;padding:0;
        border:1px solid #e6e8ec;border-radius:50%;background:#fff;color:#1a1a1a;cursor:pointer;box-shadow:0 1px 3px rgba(0,0,0,.12)}
      .theme-toggle svg{width:19px;height:19px}
      .theme-toggle .moon,html.dark .theme-toggle .sun{display:none}
      html.dark .theme-toggle .moon{display:block}
      html.dark .theme-toggle{background:#23262b;border-color:#2a2e35;color:#eee}
      @media print{.theme-toggle{display:none}}`;
    document.head.appendChild(style);
    const b = document.createElement("button");
    b.type = "button";
    b.className = "theme-toggle";
    b.title = "Light / dark";
    b.setAttribute("aria-label", "Switch between light and dark theme");
    b.innerHTML = '<svg class="sun" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><circle cx="12" cy="12" r="4.2"/><path d="M12 2.5v2.2M12 19.3v2.2M4.6 4.6l1.6 1.6M17.8 17.8l1.6 1.6M2.5 12h2.2M19.3 12h2.2M4.6 19.4l1.6-1.6M17.8 6.2l1.6-1.6"/></svg>'
      + '<svg class="moon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round" aria-hidden="true"><path d="M20.5 14.2A8.5 8.5 0 0 1 9.8 3.5a8.5 8.5 0 1 0 10.7 10.7z"/></svg>';
    b.addEventListener("click", () => {
      const dark = !root.classList.contains("dark");
      apply(dark);
      localStorage.setItem("theme", dark ? "dark" : "light");
    });
    document.body.appendChild(b);
  });
})();
