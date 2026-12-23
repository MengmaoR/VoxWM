import { attach, detach, observe, reduced } from "./media.js"

const memory = [
  ["composite", "Water + Lava", 244, 530],
  ["water", "Water Flow", 236, 524],
  ["lava", "Lava Spread", 230, 524],
  ["solidify", "Solidification", 236, 530]
]
const physics = [["d1", "Water Flow"], ["d2", "Lava Spread"], ["d4", "Solidification"]]

export function comparison(root) {
  const twin = root.dataset.track === "memory"
  const cases = twin ? memory : physics
  const fps = twin ? 24 : 12
  const last = twin ? 599 : 190
  const columns = ["Ground Truth", twin ? "VoxWM" : "VoxEvolve", "Baseline"]
  root.innerHTML = `
    <div class="comparison-stage">
      <div class="segmented scenarios" role="group" aria-label="Voxel scenario">
        ${cases.map((entry,i) => `<button aria-pressed="${i === 0}">${entry[1]}</button>`).join("")}
      </div>
      <div class="projections">
        ${twin ? "" : '<figure><figcaption>Initial</figcaption><img loading="lazy" width="640" height="480" alt="Initial voxel volume"></figure>'}
        ${columns.map((name,i) => `<figure class="${i === 1 ? "prediction" : ""}">
          <figcaption>${i === 2 ? `<label class="baseline">Baseline
            <select aria-label="Baseline for ${columns[1]} comparison">
              <option value="s">PERSIST-S</option>
              <option value="xl">PERSIST-XL</option>
            </select>
          </label>` : name}</figcaption>
          <div class="film-cell">
            <video playsinline muted preload="none" aria-label="${name}"></video>
            ${twin && i === 2 ? '<span class="away" hidden>Outside local window</span>' : ''}
          </div>
          ${twin ? '<div class="locations"><span>Landmark</span><span>Fluids</span></div>' : ''}
        </figure>`).join("")}
      </div>
      <div class="transport">
        <button class="screen-play"><svg class="icon" aria-hidden="true"><use href="#i-play"/></svg></button>
        <input type="range" min="0" max="${last}" value="0" step="1" aria-label="Comparison frame">
        <output></output><button class="rate" aria-label="Playback speed">1×</button>
      </div>
      ${twin ? '<div class="jump"><button>Build</button><button>Depart</button><button>Revisit</button></div>' : ''}
    </div>`
  const get = s => root.querySelector(s)
  const all = s => [...root.querySelectorAll(s)]
  const videos = all("video")
  const master = videos[1]
  const toggle = get(".screen-play")
  const range = get("input")
  const clock = get(".transport output")
  const baseline = get(".baseline select")
  const away = get(".away")
  const rate = get(".rate")
  let scene = 0, speed = 1, position = 0, animation, onScreen = false
  let playing = !reduced.matches
  const prefix = () => `media/cap_${twin ? "trackb_3d" : "voxevolve"}_${cases[scene][0]}_`
  function load() {
    if (!twin && !get("img").src.endsWith(prefix() + "gt.jpg")) get("img").src = prefix() + "gt.jpg"
    const models = ["gt", "ours", baseline.value]
    models.forEach((model,i) => {
      const video = videos[i]
      video.dataset.src = prefix() + model + ".mp4"
      attach(video, position)
      video.playbackRate = speed
    })
  }
  function show() {
    const n = Math.min(last,Math.floor(position * fps + .0001))
    if (twin) away.hidden = n < cases[scene][2] || n >= cases[scene][3]
    range.value = n
    range.style.setProperty("--played", (100 * n / last) + "%")
    const readout = twin ? `Frame ${n+1} / 600` : `Step ${n} / 190`
    if (clock.value !== readout) clock.value = readout
  }
  function sync() {
    if (!onScreen || !playing) return
    if (master.readyState >= 2 && !master.seeking) {
      position = master.currentTime
      for (const v of videos) {
        if (v !== master && v.readyState >= 2 && !v.seeking && Math.abs(v.currentTime-position) > 1/fps) v.currentTime = position
      }
      show()
    }
    animation = requestAnimationFrame(sync)
  }
  function apply() {
    cancelAnimationFrame(animation)
    toggle.setAttribute("aria-label", playing ? "Pause comparison" : "Play comparison")
    toggle.querySelector("use").setAttribute("href", playing ? "#i-pause" : "#i-play")
    if (playing && onScreen) {
      load()
      videos.forEach(v => v.play().catch(e => {
        if (e.name === "NotAllowedError") { playing = false; apply() }
      }))
      animation = requestAnimationFrame(sync)
    } else videos.forEach(v => v.pause())
  }
  function seek(n) {
    position = n / fps
    load()
    videos.forEach(v => { v.currentTime = position })
    show()
  }
  master.onended = () => { seek(0); apply() }
  toggle.onclick = () => { playing = !playing; apply() }
  range.oninput = () => { playing = false; apply(); seek(+range.value) }
  rate.onclick = () => {
    speed = speed === 1 ? 2 : speed === 2 ? .5 : 1
    rate.textContent = speed + "×"
    videos.forEach(v => v.playbackRate = speed)
  }
  all(".jump button").forEach((b,i) => b.onclick = () => {
    const [, , depart, revisit] = cases[scene]
    seek([65, depart, revisit + 6][i])
  })
  const scenarios = all(".scenarios button")
  scenarios.forEach((button,i) => button.onclick = () => {
    if (i === scene) return
    scene = i
    scenarios.forEach(b => b.setAttribute("aria-pressed", b === button))
    seek(0)
    apply()
  })
  baseline.onchange = () => {
    // Switch only the baseline decoder, keeping the other two on their current frame.
    position = master.currentTime
    load()
    apply()
  }
  reduced.addEventListener("change", () => { playing = !reduced.matches; apply() })
  observe(get(".comparison-stage"), {
    load,
    release() { videos.forEach(detach) },
    visibility(active) { onScreen = active; apply() }
  })
  show()
  apply()
}
