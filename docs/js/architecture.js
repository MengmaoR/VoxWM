// Each column is a stack of isometric chunks. Towers furthest from the
// camera are painted first so the seams remain visible at small scales.
function chunks(rows, accent) {
  const cubes = []
  rows.forEach((row, y) => row.forEach((height, x) => {
    for (let z = 0; z < height; z++) {
      const highlighted = accent(x, y, z)
      cubes.push(`<g transform="translate(${(x - y) * 13} ${(x + y) * 7 - z * 15})"
        ${highlighted ? 'class="arch-highlight"' : ''}>
        <path d="M0 -14 13 -7 0 0 -13 -7Z" fill="var(--top)"/>
        <path d="M-13 -7 0 0V15L-13 8Z" fill="var(--left)"/>
        <path d="M0 0 13 -7V8L0 15Z" fill="var(--right)"/>
      </g>`)
    }
  }))
  return `<svg viewBox="-44 -38 88 86" class="arch-art" aria-hidden="true"
    stroke-linejoin="round" stroke="var(--seam)" stroke-width=".9">${cubes.join("")}</svg>`
}

const nodes = [
  {
    key: "map", name: "Global Voxel Map <i>M</i>",
    input: "16³ chunks", output: "Frozen 3D VAE · 1,670 tokens",
    detail: "All three operators share one explicit map of 16³ chunks.",
    icon: chunks([[2, 2, 2], [2, 3, 2], [1, 2, 2]], (x, y, z) => z === 2 || (x === 2 && y === 0))
  },
  {
    key: "gen", name: "VoxGen",
    input: "26 Neighbors", output: "Unoccupied Chunks Only",
    detail: "VoxGen reads up to 26 neighboring chunks and writes only to empty locations.",
    icon: chunks([[2, 2, 1], [2, 2, 1], [2, 2, 1]], x => x === 2)
  },
  {
    key: "evolve", name: "VoxEvolve",
    input: "48³ Active Window", output: "Dual-Gated Updates",
    detail: "VoxEvolve updates 27 active chunks around the observer, including off-screen regions.",
    icon: chunks([[1, 3, 1], [1, 2, 1], [0, 1, 1]], (x, y) => x === 1 || y === 2)
  },
  {
    key: "pix", name: "Vox2Pix",
    input: "48³ Voxels + Pose", output: "640×360 RGB",
    detail: "Vox2Pix reads the map and camera pose to render one frame without writing back.",
    icon: chunks([[1, 2, 1], [1, 2, 2], [1, 1, 1]], (x, y, z) => z === 1)
  }
]

function node({ key, name, icon, input, output }) {
  return `<button class="arch-node arch-${key}" type="button" data-node="${key}"
    aria-pressed="${key === 'map'}">
    ${icon}
    <span class="arch-label">
      <strong>${name}</strong>
      <span>${input}</span>
      <span>${key === 'map' ? '' : `<b>${key === 'evolve' ? '↔' : '→'}</b> `}${output}</span>
    </span>
  </button>`
}

// Points run from the map to each operator. Reverse the write paths so
// arrowheads and marching dashes move in the same direction.
function wire(key, points, writes) {
  const [a, b, c, d] = writes ? points.reverse() : points
  const id = `arch-tip-${key}-${writes ? "in" : "out"}`
  const path = `M${a} C${b} ${c} ${d}`
  return `<g class="arch-wire arch-${key}">
    <marker id="${id}" markerWidth="12" markerHeight="12" refX="9" refY="6"
      markerUnits="userSpaceOnUse" orient="auto">
      <path d="M1 1 10 6 1 11 3 6Z" fill="currentColor"/>
    </marker>
    <path d="${path}" class="arch-trace"/>
    <path d="${path}" class="arch-flow" marker-end="url(#${id})"/>
    <circle cx="${a[0]}" cy="${a[1]}" r="4" fill="white" stroke="currentColor" stroke-width="2"/>
  </g>`
}

function connect(board, paths, buttons) {
  const [map, gen, evolve, pix] = buttons
  const vertical = gen.offsetTop !== evolve.offsetTop
  const start = map.offsetHeight
  const center = board.clientWidth / 2
  const wires = [[gen, -1, true], [evolve, -.25, false], [evolve, .25, true], [pix, 1, false]]
  paths.innerHTML = wires.map(([button, position, writes], i) => {
    const key = button.dataset.node
    if (vertical) {
      const x = 5 + (3 - i) * 11
      const y = button.offsetTop + button.offsetHeight / 2 + (key === "evolve" ? position * 52 : 0)
      const end = button.offsetLeft - (writes ? 1 : 6)
      return wire(key, [[x, start + (writes ? 6 : 1)], [x, y], [x, y], [end, y]], writes)
    }
    const x = center + position * map.offsetWidth * .33
    const out = button.offsetLeft + button.offsetWidth / 2 + (key === "evolve" ? position * 86 : 0)
    const y = button.offsetTop
    return wire(key, [[x, start + (writes ? 7 : 1)], [x, y - 25], [out, start + 25],
      [out, y - (writes ? 1 : 7)]], writes)
  }).join("")
}

export function architecture(root) {
  root.innerHTML = `
    <a class="zoom" href="media/fig2_architecture.png">View Full Diagram
      <svg width="15" height="15" viewBox="0 0 16 16" fill="none" stroke="currentColor"
        stroke-width="1.55" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
        <path d="M9 2h5v5M14 2 9 7M7 14H2V9M2 14l5-5"/>
      </svg>
    </a>
    <div class="arch-board">
      <svg aria-hidden="true" class="arch-paths"></svg>
      ${nodes.map(node).join("")}
    </div>
    <div class="arch-callout">
      <strong role="status"></strong>
      <span>Chunks outside the active window retain their exact state and resume updates on return.</span>
    </div>`

  const board = root.querySelector(".arch-board")
  const paths = board.querySelector(".arch-paths")
  const buttons = [...board.querySelectorAll("button")]
  const caption = root.querySelector("[role=status]")
  function select(index) {
    const { key, detail } = nodes[index]
    if (root.dataset.selected === key) return
    root.dataset.selected = key
    buttons.forEach((button, i) => button.setAttribute("aria-pressed", i === index))
    caption.textContent = detail
    if (!matchMedia("(prefers-reduced-motion: reduce)").matches) {
      caption.animate([{ opacity: .2, transform: "translateY(3px)" }, { opacity: 1 }], { duration: 220 })
    }
  }
  buttons.forEach((button, i) => {
    button.onpointerenter = event => { if (event.pointerType === "mouse") select(i) }
    button.onfocus = button.onclick = () => select(i)
  })
  select(0)
  const observer = new ResizeObserver(() => connect(board, paths, buttons))
  observer.observe(board)
  buttons.forEach(button => observer.observe(button))
  new IntersectionObserver(([entry]) => {
    board.classList.toggle("arch-playing", entry.isIntersecting)
  }).observe(root)
}
