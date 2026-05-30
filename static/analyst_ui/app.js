const chatLog = document.querySelector("#chat-log");
const traceList = document.querySelector("#trace-list");
const queryInput = document.querySelector("#query-input");
const sendButton = document.querySelector("#send-button");
const healthButton = document.querySelector("#health-button");
const healthCard = document.querySelector("#health-card");
const statusPill = document.querySelector("#status-pill");

function valueOf(id) {
  return document.querySelector(id).value.trim();
}

function setBusy(isBusy) {
  statusPill.textContent = isBusy ? "Thinking" : "Idle";
  statusPill.classList.toggle("busy", isBusy);
  sendButton.disabled = isBusy;
}

function addMessage(role, text, artifacts = []) {
  const article = document.createElement("article");
  article.className = `message ${role}`;
  const avatar = document.createElement("div");
  avatar.className = "avatar";
  avatar.textContent = role === "user" ? "You" : "AI";
  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.textContent = text;
  artifacts.forEach((artifact) => {
    if (artifact.image_url) {
      const image = document.createElement("img");
      image.className = "chat-chart";
      image.src = artifact.image_url;
      image.alt = artifact.title || "Generated analysis chart";
      bubble.append(image);
    }
  });
  article.append(avatar, bubble);
  chatLog.append(article);
  chatLog.scrollTop = chatLog.scrollHeight;
}

function collectArtifacts(steps) {
  const artifacts = [];
  (steps || []).forEach((step) => {
    const raw = step.raw || {};
    if (raw.image_url) {
      artifacts.push({
        image_url: raw.image_url,
        title: step.tool || "Generated chart",
      });
    }
  });
  return artifacts;
}

function renderTrace(steps) {
  traceList.innerHTML = "";
  if (!steps || steps.length === 0) {
    traceList.innerHTML = '<div class="health-card">No trace returned.</div>';
    return;
  }
  steps.forEach((step, index) => {
    const item = document.createElement("article");
    item.className = "trace-item";
    const title = document.createElement("div");
    title.className = "trace-title";
    const label = step.tool || step.node || `step ${index + 1}`;
    title.innerHTML = `<span>${index + 1}. ${escapeHtml(label)}</span><span class="trace-type">${step.tool ? "tool" : "node"}</span>`;
    const pre = document.createElement("pre");
    pre.textContent = JSON.stringify(step, null, 2);
    item.append(title, pre);
    traceList.append(item);
  });
}

async function ask() {
  const query = queryInput.value.trim();
  if (!query) return;
  addMessage("user", query);
  queryInput.value = "";
  setBusy(true);
  addMessage("assistant", "Analyzing dataset...");

  try {
    const response = await fetch("/api/ask/", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-CSRFToken": getCookie("csrftoken"),
      },
      body: JSON.stringify({
        query,
        data_path: valueOf("#data-path"),
        session: valueOf("#session-id"),
        user_id: valueOf("#user-id"),
      }),
    });
    const payload = await readJsonResponse(response);
    chatLog.lastElementChild.remove();
    if (!payload.ok) {
      addMessage("assistant", `Error: ${payload.error}`);
      renderTrace([]);
      return;
    }
    addMessage("assistant", payload.answer, collectArtifacts(payload.steps));
    renderTrace(payload.steps);
    statusPill.textContent = `${Math.round(payload.elapsed_ms)} ms`;
  } catch (error) {
    chatLog.lastElementChild.remove();
    addMessage("assistant", `Request failed: ${error}`);
  } finally {
    setBusy(false);
  }
}

async function checkHealth() {
  healthCard.textContent = "Checking dataset...";
  const url = `/api/health/?data_path=${encodeURIComponent(valueOf("#data-path"))}`;
  try {
    const response = await fetch(url);
    const payload = await readJsonResponse(response);
    if (!payload.ok) {
      healthCard.textContent = `Error: ${payload.error}`;
      return;
    }
    healthCard.textContent = `${payload.dataset.row_count} rows loaded. Categories: ${payload.dataset.categories.length}. Intents: ${payload.dataset.intents.length}. LLM: ${payload.llm_enabled ? payload.llm_model : "disabled"}.`;
  } catch (error) {
    healthCard.textContent = `Health check failed: ${error}`;
  }
}

function getCookie(name) {
  const cookies = document.cookie ? document.cookie.split(";") : [];
  for (const cookie of cookies) {
    const trimmed = cookie.trim();
    if (trimmed.startsWith(`${name}=`)) {
      return decodeURIComponent(trimmed.slice(name.length + 1));
    }
  }
  return "";
}

async function readJsonResponse(response) {
  const contentType = response.headers.get("content-type") || "";
  if (contentType.includes("application/json")) {
    return response.json();
  }
  const text = await response.text();
  return {
    ok: false,
    error: `Server returned ${response.status}. ${text.slice(0, 240)}`,
  };
}

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (char) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  }[char]));
}

sendButton.addEventListener("click", ask);
queryInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
    ask();
  }
});
healthButton.addEventListener("click", checkHealth);
document.querySelectorAll("[data-query]").forEach((button) => {
  button.addEventListener("click", () => {
    queryInput.value = button.dataset.query;
    queryInput.focus();
  });
});
