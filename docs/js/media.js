// Load near the viewport, pause on exit, release decoders and buffers farther away.
export const reduced = matchMedia("(prefers-reduced-motion: reduce)")
const watchers = new Map()
const nearby = new IntersectionObserver(entries => {
  for (const { target, isIntersecting } of entries) {
    const handler = watchers.get(target)
    if (isIntersecting) handler.load()
    else handler.release()
  }
}, { rootMargin: "500px 0px" })
const visible = new IntersectionObserver(entries => {
  for (const { target, isIntersecting } of entries) {
    const handler = watchers.get(target)
    handler.inView = isIntersecting
    handler.visibility(isIntersecting && !document.hidden)
  }
})
document.addEventListener("visibilitychange", () => {
  for (const handler of watchers.values()) handler.visibility(handler.inView && !document.hidden)
})

export function observe(element, handler) {
  watchers.set(element, handler)
  nearby.observe(element)
  visible.observe(element)
}

export function attach(video, time = 0) {
  const file = video.dataset.src
  if (video.getAttribute("src") === file) return
  video.poster = file.replace(/\.mp4$/, ".jpg")
  video.preload = "metadata"
  video.src = file
  if (time) video.currentTime = time
}

export function detach(video) {
  if (!video.hasAttribute("src")) return
  video.pause()
  video.removeAttribute("src")
  video.removeAttribute("poster")
  video.load()
}

function updateMotion() {
  for (const handler of watchers.values()) handler.visibility(handler.inView && !document.hidden)
}
reduced.addEventListener("change", updateMotion)

function single(video) {
  let position = 0
  let manualPause = false
  video.tabIndex = 0
  video.loop = true
  const player = {
    load() { attach(video, position) },
    release() {
      if (video.hasAttribute("src")) position = video.currentTime
      detach(video)
    },
    visibility(active) {
      if (!active || reduced.matches) {
        video.pause()
      } else if (!manualPause) {
        player.load()
        video.play().catch(() => {})
      }
    },
    change(file, time) {
      const playing = !video.paused
      video.dataset.src = "media/" + file + ".mp4"
      video.controls = false
      position = time
      player.load()
      if (playing) video.play().catch(() => {})
    }
  }
  video.addEventListener("pause", () => {
    if (player.inView && !document.hidden && video.paused && video.readyState) manualPause = true
  })
  video.addEventListener("play", () => { manualPause = false })
  observe(video, player)
  return player
}

const clock = seconds => "00:" + String(Math.floor(seconds)).padStart(2, "0")

function bindFullscreen(stage, video) {
  const fullscreen = stage.querySelector(".fullscreen")
  fullscreen.hidden = !(document.fullscreenEnabled || video.webkitEnterFullscreen)
  fullscreen.onclick = async () => {
    if (document.fullscreenElement) await document.exitFullscreen()
    else if (document.fullscreenEnabled) await stage.requestFullscreen().catch(() => video.webkitEnterFullscreen?.())
    else video.webkitEnterFullscreen?.()
  }
  stage.onfullscreenchange = () => {
    fullscreen.setAttribute("aria-label", document.fullscreenElement ? "Exit fullscreen" : "Enter fullscreen")
  }
}

// One visible world, one playback clock. Only the selected film needs a decoder.
function gallery() {
  const stage = document.querySelector("#cinema")
  const screen = stage.querySelector("video")
  const player = single(screen)
  const strip = stage.querySelector(".filmstrip")
  const worlds = [...strip.querySelectorAll("button")]
  const title = stage.querySelector("#cinema-title")
  const count = stage.querySelector(".world-count")
  const play = stage.querySelector(".screen-play")
  const range = stage.querySelector("input")
  const time = stage.querySelector("output")
  let current = 0

  function show(index) {
    const next = (index + worlds.length) % worlds.length
    if (current === next) return
    worlds[current].setAttribute("aria-pressed", "false")
    current = next
    const button = worlds[current]
    button.setAttribute("aria-pressed", "true")
    title.textContent = button.getAttribute("aria-label")
    count.textContent = String(current + 1).padStart(2, "0") + " / " + worlds.length
    player.change(button.dataset.film, 0)
    range.value = 0
    range.style.setProperty("--played", "0%")
    // Keep the active thumbnail in view without moving the page.
    strip.scrollTo({
      left: button.offsetLeft - (strip.clientWidth - button.offsetWidth) / 2,
      behavior: reduced.matches ? "instant" : "smooth"
    })
  }

  worlds.forEach((button, index) => { button.onclick = () => show(index) })
  stage.querySelector(".previous").onclick = () => show(current - 1)
  stage.querySelector(".next").onclick = () => show(current + 1)
  stage.onkeydown = e => {
    if (e.target === range) return
    if (e.target === screen && [" ", "Enter"].includes(e.key)) {
      e.preventDefault()
      play.click()
    } else if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault()
      show(current + (e.key === "ArrowRight" ? 1 : -1))
      if (strip.contains(e.target)) worlds[current].focus({preventScroll: true})
    }
  }

  let touch
  screen.ontouchstart = e => { touch = e.touches.length === 1 ? e.touches[0] : null }
  screen.ontouchend = e => {
    if (!touch) return
    const end = e.changedTouches[0]
    const dx = end.clientX - touch.clientX
    if (Math.abs(dx) > Math.max(40, 1.5 * Math.abs(end.clientY - touch.clientY))) {
      if (e.cancelable) e.preventDefault()
      show(current + (dx < 0 ? 1 : -1))
    }
    touch = null
  }
  bindFullscreen(stage, screen)
  play.onclick = screen.onclick = () => {
    player.load()
    if (screen.paused) screen.play().catch(() => {})
    else screen.pause()
  }
  screen.onplay = screen.onpause = screen.onemptied = () => {
    play.setAttribute("aria-label", screen.paused ? "Play" : "Pause")
    play.querySelector("use").setAttribute("href", screen.paused ? "#i-play" : "#i-pause")
  }
  screen.ontimeupdate = screen.onloadedmetadata = () => {
    if (!screen.duration) return
    range.max = screen.duration
    range.value = screen.currentTime
    range.style.setProperty("--played", 100 * screen.currentTime / screen.duration + "%")
    time.value = clock(screen.currentTime) + " / " + clock(screen.duration)
  }
  range.oninput = () => { screen.currentTime = Number(range.value) }
}

function hero() {
  const step = 10 // seconds per column, independent of video playback
  const hold = 1 // seconds on the final frame, measured on the active reel clock
  const holdUntil = new Map()
  const pairs = [
    ["snow", "valley"], ["temple", "forge"], ["watch", "gate"],
    ["arcade", "basalt"], ["river", "beacon"], ["trench", "spire"],
    ["steps", "ridge"], ["cliff", "highlands"], ["quarry", "flagship"]
  ]
  const wall = document.querySelector(".mosaic")
  const columns = pairs.map(pair => {
    const column = document.createElement("div")
    wall.append(column)
    const videos = pair.map(name => {
      const video = document.createElement("video")
      video.muted = true
      video.playsInline = true
      video.preload = "none"
      video.dataset.src = "media/launch/" + name + ".mp4"
      column.append(video)
      return video
    })
    return {column, videos}
  })
  const resume = new Map()
  const blocked = new Set()
  let running = false, reelTime = 0, last = 0, frame

  function control(video, x) {
    if (!video.hasAttribute("src")) {
      const saved = resume.get(video)
      resume.delete(video)
      // Each incoming world travels four column widths from first to last
      // visible edge. Center a complete pass, including the 35 s panorama.
      // The opening rightmost pair is already partway through that journey.
      if (saved === undefined && (x < 0 || x >= 2)) {
        video.onloadedmetadata = () => {
          // The longest recording grows towards its left, so its opening
          // footprint enters the viewport later than its closing footprint.
          const start = video.duration > 30 ? -7.05 : Math.min(1.25, step - video.duration / 2)
          const elapsed = x >= 2 ? (video.duration - step + 2) : x * step - start
          const cycle = video.duration + hold
          video.currentTime = (elapsed % cycle + cycle) % cycle
          video.onloadedmetadata = null
        }
      } else video.onloadedmetadata = null
      attach(video, saved)
    }
    if (running && video.paused && !blocked.has(video)) {
      if (video.ended && !holdUntil.has(video)) holdUntil.set(video, reelTime + hold)
      if (holdUntil.has(video)) {
        if (reelTime < holdUntil.get(video)) return
        holdUntil.delete(video)
        video.currentTime = 0
      }
      video.play().catch(error => {
        if (error.name === "NotAllowedError") blocked.add(video)
      })
    } else if (!running && !video.paused) video.pause()
  }

  function layout() {
    columns.forEach(({column, videos}, i) => {
      const x = (i + reelTime / step + 1.25) % columns.length - 1.25
      const off = x >= 3
      if (off !== column.hidden) column.hidden = off
      if (off) {
        for (const v of videos) {
          holdUntil.delete(v)
          detach(v)
        }
        return
      }
      column.style.transform = "translate3d(" + x * 100 + "%,0,0)"
      for (const v of videos) control(v, x)
    })
  }
  function advance(now) {
    const dt = last ? Math.min(now-last,100) : 0
    reelTime += dt / 1000
    last = now
    layout()
    frame = requestAnimationFrame(advance)
  }
  function update(active) {
    cancelAnimationFrame(frame)
    last = 0
    running = active
    if (running) blocked.clear()
    if (player.inView) layout()
    else for (const {videos} of columns) for (const v of videos) v.pause()
    if (running) frame = requestAnimationFrame(advance)
  }
  const player = {
    load: layout,
    release() {
      for (const {videos} of columns) {
        for (const v of videos) {
          if (v.hasAttribute("src")) resume.set(v, v.currentTime)
          detach(v)
        }
      }
    },
    visibility: update
  }
  // Retry muted playback on a gesture if the browser restricted autoplay.
  function retryPlayback() {
    if (!running || !blocked.size) return
    blocked.clear()
    layout()
  }
  document.addEventListener("pointerdown", retryPlayback)
  document.addEventListener("keydown", retryPlayback)
  observe(document.querySelector("#top"), player)
}

function screening() {
  const video = document.querySelector("#teaser video")
  const modes = [...document.querySelectorAll("#teaser .tabs button")]
  const chapters = [...document.querySelectorAll("[data-seek]")]
  const digits = [...document.querySelectorAll(".telemetric b")]
  const player = single(video)
  const stage = video.closest(".screen-player")
  const play = stage.querySelector(".screen-play")
  const range = stage.querySelector("input")
  const timecode = stage.querySelector("output")
  function updatePlay() {
    play.setAttribute("aria-label", video.paused ? "Play teaser" : "Pause teaser")
    play.querySelector("use").setAttribute("href", video.paused ? "#i-play" : "#i-pause")
  }
  video.onplay = video.onpause = video.onemptied = updatePlay
  play.onclick = () => {
    player.load()
    if (video.paused) video.play().catch(updatePlay)
    else video.pause()
  }
  video.onclick = play.onclick
  video.onkeydown = event => {
    if ([" ", "Enter"].includes(event.key)) {
      event.preventDefault()
      play.click()
    }
  }
  range.oninput = () => {
    player.load()
    video.currentTime = Number(range.value) * factor()
    highlight(seconds())
  }
  bindFullscreen(stage, video)
  // One 15-second clock. The wide view has every second simulation tick
  // baked in, whereas the close-up carries all 720 ticks at native speed.
  let mode = 0, stats, last, frameCallback
  const factor = () => mode === 1 ? 2 : 1
  const seconds = () => video.currentTime / factor()
  fetch(new URL("../media/rollout.json", import.meta.url))
    .then(response => response.json())
    .then(data => { stats = data; highlight(seconds()) })
  function highlight(time) {
    range.value = time
    range.style.setProperty("--played", time / 15 * 100 + "%")
    const display = clock(time) + " / 00:15"
    if (timecode.value !== display) timecode.value = display
    const t = Math.min(719, Math.floor(time * 48 + .0001))
    if (stats) {
      const chunks = stats.chunks.findLast(([tick]) => tick <= t)[1]
      const [,water,lava] = stats.fluid.findLast(([tick]) => tick <= t) || [0,0,0]
      const edits = t < stats.build ? 0 : t < 150 ? stats.edits : stats.retained
      const numbers = [chunks, edits + "/" + stats.edits, water, lava]
      digits.forEach((el,i) => {
        if (el.textContent !== String(numbers[i])) el.textContent = numbers[i]
      })
    }
    const chapter = chapters.findLast(b => time + .0001 >= Math.round(Number(b.dataset.seek) * 24) / 24)
    if (!chapter || last === chapter) return
    last = chapter
    chapters.forEach(b => b.setAttribute("aria-pressed", b === chapter))
  }
  function tick() {
    highlight(seconds())
    if (!video.paused) frameCallback = requestAnimationFrame(tick)
  }
  video.addEventListener("playing", () => { cancelAnimationFrame(frameCallback); tick() })
  video.addEventListener("loadedmetadata", () => { video.playbackRate = factor() })
  modes.forEach((b,i) => b.onclick = () => {
    if (i === mode) return
    const time = seconds()
    mode = i
    modes.forEach((tab,index) => tab.setAttribute("aria-pressed", index === mode))
    stage.dataset.mode = mode
    video.setAttribute("aria-label", b.textContent)
    video.defaultPlaybackRate = factor()
    player.change(b.dataset.file, time * factor())
    video.playbackRate = factor()
    highlight(time)
  })
  chapters.forEach(button => button.onclick = () => {
    player.load()
    // Treat the two-decimal labels as addresses of the closest recorded frame.
    const time = Math.round(Number(button.dataset.seek) * 24) / 24
    video.currentTime = time * factor() + .00001
    highlight(seconds())
  })
  for (const event of ["timeupdate", "seeked"]) {
    video.addEventListener(event, () => { if (video.hasAttribute("src")) highlight(seconds()) })
  }
}

export function setupMedia() {
  hero()
  screening()
  gallery()
}
