// The comparison player. Each video/cmp/<scene>.mp4 is a 2x2 grid of the same pan: point | supersampled on top,
// ours | reference below. Both sides are cut from the one video, so they stay in sync.
const SCENES = ["Garden", "Bicycle", "Flowers", "Truck", "Train", "Playroom"];
const TILES = ["Point sampling", "2×2 supersampling", "Ours", "16×16 supersampling (reference)"];
const PAIRS = [[1, 2], [0, 2], [0, 1], [2, 3]];

const stage = document.getElementById("cmp"), video = stage.querySelector("video"), canvas = stage.querySelector("canvas");
const ctx = canvas.getContext("2d");
let pair = PAIRS[0], split = 0.5;

function draw() {
  const w = video.videoWidth / 2, h = video.videoHeight / 2;
  if (!w || video.readyState < 2) return;
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
    stage.style.aspectRatio = `${w} / ${h}`;
  }
  const x = Math.round(split * w), [left, right] = pair;
  const part = (tile, from, to) => {
    if (to > from) ctx.drawImage(video, (tile % 2) * w + from, (tile >> 1) * h, to - from, h, from, 0, to - from, h);
  };
  part(left, 0, x);
  part(right, x, w);
}

const player = project.player(stage, [video], (x) => { split = x; draw(); });
const short = (tile) => tile === 3 ? "reference" : TILES[tile];
const show = (p) => { pair = p; player.label(TILES[p[0]], TILES[p[1]]); draw(); };
const load = (scene) => player.load(`video/cmp/${scene.toLowerCase()}.mp4`);

project.choices(document.getElementById("cmp-scenes"), SCENES, (i) => load(SCENES[i]));
project.choices(document.getElementById("cmp-pairs"), PAIRS.map(([l, r]) => `${short(l)} vs ${short(r)}`), (i) => show(PAIRS[i]));
show(pair);
load(SCENES[0]);

// Redraw with every picture on the screen: not all browsers report the frames of a video.
(function loop() {
  if (!video.paused) draw();
  requestAnimationFrame(loop);
})();
video.addEventListener("loadeddata", draw);
