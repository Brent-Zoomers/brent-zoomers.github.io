// Comparison players: the full render on the left of the split, the culled one on the right.
const SCENES = { Crowd: "Crowd", Forest: "Forest", DonutSea: "Donutsea" };   // name on the page: name of the files
const ASSETS = ["Donut", "Bonsai", "Oak", "Pine", "Fall", "100837", "100831", "100833", "100843"];

function comparison(stage) {
  const culled = project.make(stage, "video", ""), render = project.make(stage, "video", "");   // the render lies on top
  const player = project.player(stage, [render, culled], (x) => { render.style.clipPath = `inset(0 ${100 - 100 * x}% 0 0)`; });
  player.label("Render", "Culled");

  // Both videos show the same camera path: the render follows the clock of the culled one, and they restart together.
  culled.addEventListener("timeupdate", () => {
    const ahead = render.currentTime - culled.currentTime;
    if (culled.ended || render.seeking) return;
    if (Math.abs(ahead) > 0.3) render.currentTime = culled.currentTime;
    render.playbackRate = Math.abs(ahead) < 0.015 ? 1 : Math.min(1.2, Math.max(0.8, 1 - ahead));
  });
  culled.addEventListener("ended", () => {
    for (const v of [render, culled]) {
      v.currentTime = 0;
      v.play().catch(() => {});
    }
  });
  return player;
}

const scene = comparison(document.getElementById("scene"));
const show = (name) => scene.load(`img/${SCENES[name]} Gt.mp4`, `img/${SCENES[name]} Pred.mp4`);
project.choices(document.getElementById("scenes"), Object.keys(SCENES), (i) => show(Object.keys(SCENES)[i]));
show("Crowd");

// The assets in a row that scrolls sideways; their videos are only loaded once they are on the screen.
const track = document.getElementById("assets"), start = new Map();
const watch = new IntersectionObserver((entries) => {
  for (const { isIntersecting, target } of entries) {
    if (!isIntersecting) continue;
    watch.unobserve(target);
    start.get(target)();
  }
});
for (const name of ASSETS) {
  const item = project.make(track, "figure", ""), stage = project.make(item, "div", "cmp-stage asset"), player = comparison(stage);
  project.make(item, "figcaption", "", name);
  start.set(stage, () => player.load(`img/assets/${name}.mp4`, `img/assets/${name}(1).mp4`));
  watch.observe(stage);
}

const [previous, next] = document.querySelectorAll(".carousel > .round-button");
const step = () => track.children[1].offsetLeft - track.children[0].offsetLeft;
previous.addEventListener("click", () => track.scrollBy({ left: -step(), behavior: "smooth" }));
next.addEventListener("click", () => track.scrollBy({ left: step(), behavior: "smooth" }));
function arrows() {
  previous.disabled = track.scrollLeft < 5;
  next.disabled = track.scrollLeft > track.scrollWidth - track.clientWidth - 5;
}
track.addEventListener("scroll", arrows);
addEventListener("resize", arrows);
arrows();
