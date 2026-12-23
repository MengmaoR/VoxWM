window.VOXWM_CONFIG = {
  arxivId: "2612.37697",
  get pdfUrl() { return "https://arxiv.org/pdf/" + this.arxivId },
  githubUrl: "",
  huggingFaceUrl: "",
  contactEmail: "tianxingjian0520@gmail.com",
  paperYear: "2026"
}

export function configure() {
  const config = window.VOXWM_CONFIG
  const links = {
    paper: config.pdfUrl,
    arxiv: "https://arxiv.org/abs/" + config.arxivId,
    github: config.githubUrl,
    hf: config.huggingFaceUrl,
    email: "mailto:" + config.contactEmail
  }
  const names = { paper: "Paper", arxiv: "arXiv", github: "GitHub", hf: "Hugging Face" }
  for (const link of document.querySelectorAll("[data-link]")) {
    const key = link.dataset.link
    const url = links[key]
    if (!url) {
      link.removeAttribute("href")
      link.setAttribute("aria-disabled", "true")
      link.title = names[key] + " coming soon"
      continue
    }
    link.href = url
    link.removeAttribute("aria-disabled")
    link.querySelector("small")?.remove()
    if (key === "email") link.title = config.contactEmail
    else {
      link.target = "_blank"
      link.rel = "noopener"
      link.title = key === "paper" ? "Open paper PDF" : names[key]
    }
  }
  document.querySelector("[data-arxiv]").textContent = "arXiv:" + config.arxivId

  // Match the entry exported by arXiv. The copy button reads this block as plain text.
  const bib = document.querySelector("#bib")
  const citation = `@misc{tian${config.paperYear}voxwmselfevolvingvoxelworld,
  title = {VoxWM: A Self-Evolving Voxel World Model},
  author = {Xingjian Tian and Zhehan Tan and Hongyi Chen and Guohuan Xie and Haoqin Zhang and Xinhao Huang},
  year = {${config.paperYear}},
  eprint = {${config.arxivId}},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {${links.arxiv}},
}`
  const tokens = citation.split(/(@misc|[a-zA-Z]+(?= =))/g)
  bib.replaceChildren(...tokens.map((token, i) => {
    if (i % 2 === 0) return token
    const field = document.createElement("span")
    field.textContent = token
    return field
  }))
}
