const get = (id) => document.getElementById(id);
const form = get("upload");
const picker = get("audio");
const dropZone = get("drop-zone");
const generate = get("generate");
const tabs = [...document.querySelectorAll('[role="tab"]')];
const formats = /\.(wav|mp3|m4a|webm|ogg|flac|aac|mp4|opus|wma)$/i;
let selected;
let busy = false;
let started = 0;

function showError(message) {
  get("error").textContent = message;
  get("error").hidden = !message;
}

function select(file) {
  if (!file || busy) return;
  selected = undefined;
  showError("");
  if (!formats.test(file.name)) {
    showError("Choose a supported recording format such as WAV, MP3, or M4A.");
  } else if (!file.size) {
    showError("The recording is empty. Choose another file.");
  } else {
    selected = file;
  }
  generate.disabled = !selected;
  get("filename").textContent = file.name;
}

picker.addEventListener("change", () => {
  select(picker.files[0]);
  picker.value = "";
});
for (const event of ["dragover", "drop"]) {
  window.addEventListener(event, (drop) => {
    if (drop.dataTransfer.types.includes("Files")) drop.preventDefault();
  });
}
dropZone.addEventListener("dragover", (event) => {
  if (!busy && event.dataTransfer.types.includes("Files")) {
    dropZone.classList.add("dragging");
  }
});
dropZone.addEventListener("dragleave", (event) => {
  if (!dropZone.contains(event.relatedTarget)) dropZone.classList.remove("dragging");
});
dropZone.addEventListener("drop", (event) => {
  dropZone.classList.remove("dragging");
  select(event.dataTransfer.files[0]);
});

function activate(tab, focus = false) {
  for (const item of tabs) {
    const active = item === tab;
    item.setAttribute("aria-selected", String(active));
    item.tabIndex = active ? 0 : -1;
    get(item.getAttribute("aria-controls")).hidden = !active;
  }
  if (focus) tab.focus();
}
for (const tab of tabs) {
  tab.addEventListener("click", () => activate(tab));
  tab.addEventListener("keydown", (event) => {
    const destinations = {
      ArrowLeft: tabs.find((item) => item !== tab),
      ArrowRight: tabs.find((item) => item !== tab),
      Home: tabs[0],
      End: tabs.at(-1),
    };
    if (destinations[event.key]) {
      event.preventDefault();
      activate(destinations[event.key], true);
    }
  });
}

function updateElapsed() {
  const seconds = Math.floor((performance.now() - started) / 1000);
  const formatted = [Math.floor(seconds / 60), seconds % 60]
    .map((value) => String(value).padStart(2, "0")).join(":");
  get("elapsed").textContent = formatted;
  get("elapsed").dateTime = `PT${seconds}S`;
}

async function request(url, options) {
  const response = await fetch(url, { cache: "no-store", ...options });
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : `Request failed (HTTP ${response.status}).`);
  }
  return response;
}

async function renderResults(files) {
  const preview = (name) => `${files.find((file) => file.name === name).download_url}?preview=true`;
  const list = get("downloads");
  list.replaceChildren();
  for (const file of files) {
    const row = document.createElement("li");
    const link = document.createElement("a");
    link.href = file.download_url;
    link.download = file.name;
    const title = document.createElement("span");
    const label = document.createElement("strong");
    label.textContent = file.label;
    const detail = document.createElement("span");
    detail.className = "file-detail";
    detail.textContent = file.name;
    title.append(label, detail);
    const size = document.createElement("span");
    size.className = "file-detail";
    size.textContent = file.size >= 1048576
      ? `${(file.size / 1048576).toFixed(1)} MB` : `${Math.ceil(file.size / 1024)} KB`;
    link.append(title, size);
    row.append(link);
    list.append(row);
  }

  const pdf = preview("meeting_minutes.pdf");
  get("pdf").src = pdf;
  get("open-pdf").href = pdf;
  activate(tabs[0]);
  get("results").hidden = false;
  get("results-heading").focus();

  const textPreviews = [
    ["original", "original_transcript.txt"],
    ["english", "english_transcript.txt"],
    ["summary", "summary.txt"],
  ];
  await Promise.all(textPreviews.map(async ([id, name]) => {
    const panel = get(id);
    panel.textContent = "Loading preview…";
    try {
      panel.textContent = await (await request(preview(name))).text();
    } catch {
      panel.textContent = "Preview unavailable. Download this file below.";
    }
  }));
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (busy || !selected) return;
  busy = true;
  picker.disabled = generate.disabled = true;
  showError("");
  get("results").hidden = true;
  get("pdf").removeAttribute("src");
  get("stage").textContent = "Uploading recording";
  get("progress").hidden = false;
  started = performance.now();
  updateElapsed();
  const timer = setInterval(updateElapsed, 250);

  try {
    const data = new FormData();
    data.append("file", selected);
    const { id } = await (await request("/api/runs", { method: "POST", body: data })).json();
    while (true) {
      const run = await (await request(`/api/runs/${id}`)).json();
      if (run.state === "failed") throw new Error(`${run.stage}. ${run.error}`);
      if (run.state === "complete") {
        get("stage").textContent = run.stage;
        await renderResults(run.files);
        break;
      }
      if (get("stage").textContent !== run.stage) get("stage").textContent = run.stage;
      await new Promise((resolve) => setTimeout(resolve, 1000));
    }
  } catch (error) {
    showError(error instanceof TypeError ? "Could not reach the local server. Check that it is running and try again." : error.message);
  } finally {
    clearInterval(timer);
    get("progress").hidden = true;
    busy = false;
    picker.disabled = generate.disabled = false;
  }
});
