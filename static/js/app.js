/* ═══════════════════════════════════════════════════════════════════════
   Cognita — Client-side logic (with Train workflow)
   ═══════════════════════════════════════════════════════════════════════ */

const $ = (s) => document.querySelector(s);
const sidebar       = $("#sidebar");
const chatContainer = $("#chatContainer");
const messagesEl    = $("#messages");
const welcomeEl     = $("#welcome");
const userInput     = $("#userInput");
const sendBtn       = $("#sendBtn");
const providerSel   = $("#providerSelect");
const modelSel      = $("#modelSelect");
const apiKeyInput   = $("#apiKeyInput");
const apiKeyGroup   = $("#apiKeyGroup");
const dropZone      = $("#dropZone");
const fileInput     = $("#fileInput");
const urlInput      = $("#urlInput");
const urlBtn        = $("#urlBtn");
const sourcesList   = $("#sourcesList");
const clearBtn      = $("#clearSourcesBtn");
const trainBtn      = $("#trainBtn");
const trainStatus   = $("#trainStatus");
const topbarModel   = $("#topbarModel");
const topbarSources = $("#topbarSources");

let sourceCount = 0;
let untrainedCount = 0;

// ── Sidebar toggle ──────────────────────────────────────────────────────
$("#sidebarOpen").addEventListener("click", () => sidebar.classList.add("open"));
$("#sidebarClose").addEventListener("click", () => sidebar.classList.remove("open"));

// ── Provider / Model switching ──────────────────────────────────────────
function populateModels() {
    const provider = providerSel.value;
    const models = PROVIDERS[provider]?.models || [];
    modelSel.innerHTML = models.map(m => `<option value="${m}">${m}</option>`).join("");
    topbarModel.textContent = models[0] || provider;
    apiKeyGroup.style.display = provider === "local" ? "none" : "block";
    const savedKey = localStorage.getItem(`apikey_${provider}`) || "";
    apiKeyInput.value = savedKey;
}

providerSel.addEventListener("change", populateModels);
modelSel.addEventListener("change", () => { topbarModel.textContent = modelSel.value; });
apiKeyInput.addEventListener("change", () => {
    localStorage.setItem(`apikey_${providerSel.value}`, apiKeyInput.value);
});
populateModels();

// ── File upload ─────────────────────────────────────────────────────────
dropZone.addEventListener("click", (e) => {
    if (e.target.tagName === "LABEL" || e.target.tagName === "INPUT") return;
    fileInput.click();
});
dropZone.addEventListener("dragover", (e) => { e.preventDefault(); dropZone.classList.add("drag-over"); });
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("drag-over");
    if (e.dataTransfer.files.length) uploadFiles(e.dataTransfer.files);
});
fileInput.addEventListener("change", () => {
    if (fileInput.files.length) uploadFiles(fileInput.files);
    fileInput.value = "";
});

async function uploadFiles(files) {
    const fd = new FormData();
    for (const f of files) fd.append("files", f);
    await doUpload(fd);
}

urlBtn.addEventListener("click", () => {
    const url = urlInput.value.trim();
    if (!url) return;
    const fd = new FormData();
    fd.append("url", url);
    doUpload(fd);
    urlInput.value = "";
});
urlInput.addEventListener("keydown", (e) => { if (e.key === "Enter") urlBtn.click(); });

async function doUpload(formData) {
    const prog = document.createElement("div");
    prog.className = "upload-progress";
    prog.innerHTML = `<span class="spinner"></span> Processing…`;
    sourcesList.prepend(prog);

    try {
        const res = await fetch("/api/upload", { method: "POST", body: formData });
        const data = await res.json();
        prog.remove();

        for (const r of data.results) {
            const item = document.createElement("div");
            item.className = `source-item ${r.status === "ok" ? "source-ok" : "source-err"}`;
            item.innerHTML = `
                <span class="source-name" title="${escHtml(r.name)}">${escHtml(r.name)}</span>
                <span class="source-meta">${escHtml(r.message)}</span>
            `;
            sourcesList.appendChild(item);
        }

        sourceCount = data.total_sources;
        untrainedCount = data.untrained || 0;
        updateTopbar();
        updateButtons();
    } catch (err) {
        prog.remove();
        alert("Upload failed: " + err.message);
    }
}

// ── Train ───────────────────────────────────────────────────────────────
trainBtn.addEventListener("click", async () => {
    trainBtn.disabled = true;
    trainBtn.innerHTML = `<span class="spinner"></span> Training…`;
    trainStatus.textContent = "";

    try {
        const res = await fetch("/api/train", { method: "POST" });
        const data = await res.json();
        untrainedCount = 0;
        trainStatus.textContent = data.message;
        trainStatus.className = "train-status success";
        updateButtons();
        updateTopbar();

        // Auto-hide status after 5s
        setTimeout(() => { trainStatus.textContent = ""; }, 5000);
    } catch (err) {
        trainStatus.textContent = "Training failed: " + err.message;
        trainStatus.className = "train-status error";
    } finally {
        trainBtn.disabled = false;
        trainBtn.innerHTML = `<svg width="16" height="16" viewBox="0 0 16 16" fill="none"><circle cx="8" cy="8" r="6" stroke="currentColor" stroke-width="1.5"/><path d="M8 5v3l2 1.5" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/></svg> Train Knowledge`;
    }
});

// ── Clear ────────────────────────────────────────────────────────────────
clearBtn.addEventListener("click", async () => {
    const ok = confirm(
        "⚠️ Erase ALL trained knowledge?\n\n" +
        "This permanently deletes the vector database including all trained embeddings. " +
        "The agent will forget everything. This cannot be undone."
    );
    if (!ok) return;
    await fetch("/api/sources/clear", { method: "POST" });
    sourcesList.innerHTML = "";
    sourceCount = 0;
    untrainedCount = 0;
    trainStatus.textContent = "";
    updateTopbar();
    updateButtons();
});

// ── UI helpers ──────────────────────────────────────────────────────────
function updateTopbar() {
    topbarSources.textContent = sourceCount > 0
        ? `${sourceCount} source${sourceCount !== 1 ? "s" : ""} trained`
        : "No knowledge trained";
}

function updateButtons() {
    clearBtn.style.display = sourceCount > 0 ? "flex" : "none";
    trainBtn.style.display = sourceCount > 0 ? "flex" : "none";

    if (untrainedCount > 0) {
        trainBtn.classList.add("btn-pulse");
        trainBtn.title = `${untrainedCount} source(s) pending training`;
    } else {
        trainBtn.classList.remove("btn-pulse");
        trainBtn.title = "All sources trained";
    }
}

// ── Chat ────────────────────────────────────────────────────────────────
function addMessage(role, content) {
    welcomeEl.style.display = "none";
    const isUser = role === "user";
    const div = document.createElement("div");
    div.className = `msg ${isUser ? "msg-user" : "msg-bot"}`;
    div.innerHTML = `
        <div class="msg-avatar">${isUser ? "Y" : "C"}</div>
        <div class="msg-body">
            <div class="msg-sender">${isUser ? "You" : "Cognita"}</div>
            <div class="msg-content">${formatContent(content)}</div>
        </div>
    `;
    messagesEl.appendChild(div);
    chatContainer.scrollTop = chatContainer.scrollHeight;
    return div;
}

function addTyping() {
    const div = document.createElement("div");
    div.className = "msg msg-bot";
    div.id = "typingIndicator";
    div.innerHTML = `
        <div class="msg-avatar">C</div>
        <div class="msg-body">
            <div class="msg-sender">Cognita</div>
            <div class="typing-dots"><span></span><span></span><span></span></div>
        </div>
    `;
    messagesEl.appendChild(div);
    chatContainer.scrollTop = chatContainer.scrollHeight;
}

function removeTyping() {
    const el = document.getElementById("typingIndicator");
    if (el) el.remove();
}

async function sendMessage(text) {
    if (!text.trim()) return;
    addMessage("user", text);
    userInput.value = "";
    autoResize();
    sendBtn.disabled = true;
    addTyping();

    try {
        const res = await fetch("/api/chat", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                message: text,
                provider: providerSel.value,
                model: modelSel.value,
                api_key: apiKeyInput.value,
            }),
        });
        const data = await res.json();
        removeTyping();
        addMessage("bot", data.error ? `⚠️ ${data.error}` : data.reply);
    } catch (err) {
        removeTyping();
        addMessage("bot", `⚠️ Network error: ${err.message}`);
    }
    sendBtn.disabled = false;
    userInput.focus();
}

sendBtn.addEventListener("click", () => sendMessage(userInput.value));
userInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendMessage(userInput.value); }
});

document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => sendMessage(chip.dataset.q));
});

function autoResize() {
    userInput.style.height = "auto";
    userInput.style.height = Math.min(userInput.scrollHeight, 140) + "px";
}
userInput.addEventListener("input", autoResize);

function escHtml(s) {
    const d = document.createElement("div");
    d.textContent = s;
    return d.innerHTML;
}

function formatContent(text) {
    let html = escHtml(text);
    html = html.replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>");
    html = html.replace(/_(.*?)_/g, "<em>$1</em>");
    html = html.replace(/`([^`]+)`/g, "<code>$1</code>");
    html = html.replace(/\n{2,}/g, "</p><p>");
    html = "<p>" + html + "</p>";
    html = html.replace(/\n/g, "<br>");
    return html;
}

// ── Load existing sources on page load ──────────────────────────────────
(async function loadSources() {
    try {
        const res = await fetch("/api/sources");
        const data = await res.json();
        sourceCount = data.sources.length;
        untrainedCount = data.sources.filter(s => !s.trained).length;
        updateTopbar();
        updateButtons();
        for (const s of data.sources) {
            const item = document.createElement("div");
            const statusTag = s.trained
                ? '<span class="badge badge-ok">trained</span>'
                : '<span class="badge badge-pending">pending</span>';
            item.className = "source-item source-ok";
            item.innerHTML = `
                <span class="source-name" title="${escHtml(s.name)}">${escHtml(s.name)}</span>
                ${statusTag}
            `;
            sourcesList.appendChild(item);
        }
    } catch (e) { /* first load */ }
})();
