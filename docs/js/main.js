import { configure } from "./config.js"
import { setupMedia, reduced } from "./media.js"
import { comparison } from "./comparison.js"
import { architecture } from "./architecture.js"

function mountDocks(root) {
  for (const dock of root.querySelectorAll(".segmented")) {
    const slider = document.createElement("span")
    slider.className = "pill-slider"
    slider.setAttribute("aria-hidden", "true")
    dock.append(slider)
    function place() {
      const active = dock.querySelector('button[aria-pressed="true"]')
      slider.hidden = !active
      if (!active) return
      slider.style.width = active.offsetWidth + "px"
      slider.style.height = active.offsetHeight + "px"
      slider.style.transform = "translate(" + active.offsetLeft + "px," + active.offsetTop + "px)"
    }
    const resize = new ResizeObserver(place)
    resize.observe(dock)
    dock.querySelectorAll("button").forEach(button => resize.observe(button))
    new MutationObserver(place).observe(dock, {subtree: true, attributeFilter: ["aria-pressed"]})
    place()
  }
}

configure()
document.fonts.load('500 24px "Pixelify Sans"').catch(() => {
  const fallback = document.createElement("link")
  fallback.rel = "stylesheet"
  fallback.href = "https://fonts.googleapis.com/css2?family=Pixelify+Sans:wght@400;500;600&display=swap"
  document.head.append(fallback)
})
setupMedia()
document.querySelectorAll(".comparison").forEach(comparison)
architecture(document.querySelector("#architecture"))
mountDocks(document)

const nav = document.querySelector(".navbar")
const menu = nav.querySelector(".menu")
const progress = document.querySelector("#progress")
const links = [...nav.querySelectorAll("#navlinks a")]
const sections = links.map(link => document.querySelector(link.hash))
function updateNav() {
  const distance = document.documentElement.scrollHeight - innerHeight
  progress.style.transform = `scaleX(${Math.max(0, Math.min(1, scrollY / distance))})`
  nav.classList.toggle("scrolled", scrollY > document.querySelector("#top").offsetHeight - 64)
  const current = sections.findIndex(section => {
    const rect = section.getBoundingClientRect()
    return rect.top <= innerHeight * .28 && rect.bottom >= innerHeight * .28
  })
  links.forEach((link, i) => {
    if (current === i) link.setAttribute("aria-current", "location")
    else link.removeAttribute("aria-current")
  })
}
function openMenu(show) {
  menu.setAttribute("aria-expanded", show)
  nav.classList.toggle("open", show)
}
menu.onclick = () => openMenu(!nav.classList.contains("open"))
document.addEventListener("click", event => { if (!menu.contains(event.target)) openMenu(false) })
document.addEventListener("keydown", e => { if (e.key === "Escape") openMenu(false) })
window.addEventListener("scroll", updateNav, { passive: true })
new ResizeObserver(updateNav).observe(document.body)
updateNav()

if (!reduced.matches) {
  const reveal = new IntersectionObserver(entries => {
    entries.forEach(({ target, isIntersecting }) => {
      if (isIntersecting) {
        target.classList.remove("entering")
        reveal.unobserve(target)
      }
    })
  }, { threshold: .12 })
  document.querySelectorAll(".reveal").forEach(el => {
    el.classList.add("entering")
    reveal.observe(el)
  })
}
const explorer = document.querySelector("#explorer")
let viewer
function loadExplorer() {
  if (!viewer) viewer = import("./voxel3d.js").then(({ init }) => {
    init(explorer)
    mountDocks(explorer)
  })
  return viewer
}
const launch = new IntersectionObserver(entries => {
  if (entries.some(entry => entry.isIntersecting)) {
    launch.disconnect()
    loadExplorer()
  }
}, { rootMargin: "400px" })
launch.observe(document.querySelector("#voxel-explorer"))

// Open the same process the visitor just watched, including on a direct
// deep link where the observer has not mounted the viewer yet.
document.querySelector(".evolution figcaption a").addEventListener("click", () => {
  const processes = [...document.querySelectorAll("#evolution .scenarios button")]
  const selected = processes.findIndex(b => b.getAttribute("aria-pressed") === "true")
  loadExplorer().then(() => {
    explorer.querySelector(".vox-frame").dispatchEvent(new CustomEvent("show-recording", {detail:selected+2}))
  })
})

for (const group of document.querySelectorAll(".switcher")) {
  const tabs = [...group.querySelectorAll("button")]
  const link = group.querySelector(".zoom")
  const img = link.querySelector("img")
  tabs.forEach(tab => tab.onclick = () => {
    tabs.forEach(button => button.setAttribute("aria-pressed", tab === button))
    link.href = "media/" + tab.dataset.figure + ".png"
    link.querySelector("source").srcset = "media/" + tab.dataset.figure + "_mobile.webp"
    img.alt = "VoxGen · " + tab.textContent + ". Input, Ground Truth, VoxGen, Dream-Cubed, PERSIST-S and PERSIST-XL."
    img.src = link.href
    if (!reduced.matches) link.animate([{opacity: .45}, {opacity: 1}], {duration: 300})
  })
}
const modal = document.querySelector("#lightbox")
document.addEventListener("click", event => {
  const link = event.target.closest(".zoom")
  if (!link || event.ctrlKey || event.metaKey) return
  event.preventDefault()
  const image = modal.querySelector("img")
  image.alt = link.querySelector("img")?.alt || "VoxWM architecture, Figure 2"
  image.src = link.href
  modal.showModal()
})
modal.onclick = event => {
  if (event.target.tagName === "IMG") modal.classList.toggle("full")
  else modal.close()
}
modal.onclose = () => modal.classList.remove("full")

const copy = document.querySelector("#copy")
const original = copy.innerHTML
let timer
copy.onclick = async () => {
  const bib = document.querySelector("#bib")
  try {
    await navigator.clipboard.writeText(bib.textContent)
  } catch {
    const selection = getSelection()
    selection.selectAllChildren(bib)
    if (!document.execCommand("copy")) return
    selection.removeAllRanges()
  }
  copy.textContent = "✓ Copied"
  clearTimeout(timer)
  timer = setTimeout(() => { copy.innerHTML = original }, 1800)
}
