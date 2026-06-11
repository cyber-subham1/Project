const state = {
  imageId: "",
  imageUrl: "",
  busy: false,
};

const els = {
  imageInput: document.querySelector("#image-input"),
  uploadName: document.querySelector("#upload-name"),
  previewFrame: document.querySelector(".preview-frame"),
  previewImage: document.querySelector("#preview-image"),
  previewEmpty: document.querySelector("#preview-empty"),
  chatLog: document.querySelector("#chat-log"),
  chatForm: document.querySelector("#chat-form"),
  messageInput: document.querySelector("#message-input"),
  sendButton: document.querySelector("#send-button"),
  statusPill: document.querySelector("#status-pill"),
  languageSelect: document.querySelector("#language-select"),
};

function setStatus(text, mode = "ready") {
  els.statusPill.textContent = text;
  els.statusPill.classList.toggle("busy", mode === "busy");
  els.statusPill.classList.toggle("ready", mode === "ready");
}

function appendMessage(kind, content) {
  const item = document.createElement("article");
  item.className = `message ${kind}`;
  if (typeof content === "string") {
    item.textContent = content;
  } else {
    item.append(content);
  }
  els.chatLog.append(item);
  els.chatLog.scrollTop = els.chatLog.scrollHeight;
  return item;
}

function messageBlock(title, body) {
  const wrap = document.createElement("div");
  const head = document.createElement("div");
  head.className = "message-title";
  head.textContent = title;
  const content = document.createElement("div");
  content.append(body);
  wrap.append(head, content);
  return wrap;
}

function tag(text, tone = "") {
  const span = document.createElement("span");
  span.className = `tag ${tone}`.trim();
  span.textContent = text;
  return span;
}

function fileToDataUrl(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(file);
  });
}

async function uploadFile(file) {
  setStatus("Uploading", "busy");
  const imageData = await fileToDataUrl(file);
  const response = await fetch("/api/upload", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      image_data: imageData,
      filename: file.name,
    }),
  });
  const payload = await response.json();
  if (!response.ok) {
    throw new Error(payload.error || "Upload failed");
  }
  state.imageId = payload.image_id;
  state.imageUrl = payload.image_url;
  els.previewImage.src = payload.image_url;
  els.previewFrame.classList.add("has-image");
  els.uploadName.textContent = file.name;
  setStatus("Ready", "ready");
}

function renderAnswer(payload) {
  const answer = payload.answer || {};
  const summary = payload.summary || {};
  const wrap = document.createElement("div");

  const answerText = document.createElement("div");
  answerText.className = "answer-text";
  answerText.textContent = answer.answer || "";
  wrap.append(answerText);

  const meta = document.createElement("div");
  meta.className = "meta-row";
  meta.append(tag(`confidence ${formatScore(answer.confidence)}`, "green"));
  meta.append(tag(answer.source || "source unknown", "purple"));
  meta.append(tag(answer.question_type || "general", "orange"));
  if (payload.translation && payload.translation.answer_translated) {
    meta.append(tag(`translated ${payload.translation.requested_language}`, "purple"));
  }
  if (payload.translation && payload.translation.warning) {
    meta.append(tag("translation key missing", "orange"));
  }
  wrap.append(meta);

  const faceRow = document.createElement("div");
  faceRow.className = "face-row";
  faceRow.append(tag(`${summary.face_count || 0} face(s)`, "green"));
  for (const face of summary.faces || []) {
    const basic = (face.basic || [])[0];
    const compound = (face.compound || [])[0];
    if (basic) faceRow.append(tag(`basic ${basic.label} ${formatScore(basic.score)}`));
    if (compound) faceRow.append(tag(`compound ${compound.label} ${formatScore(compound.score)}`));
    if (face.landmark_count) faceRow.append(tag(`${face.landmark_count} landmarks`));
    if (face.blendshape_count) faceRow.append(tag(`${face.blendshape_count} blendshapes`));
  }
  wrap.append(faceRow);

  const details = document.createElement("details");
  details.className = "details";
  const summaryNode = document.createElement("summary");
  summaryNode.textContent = "Evidence";
  const pre = document.createElement("pre");
  pre.textContent = JSON.stringify(
    {
      evidence: answer.evidence || {},
      state: summary,
      translation: payload.translation || {},
      best_config: payload.best_config || {},
    },
    null,
    2
  );
  details.append(summaryNode, pre);
  wrap.append(details);

  return messageBlock("Answer", wrap);
}

function formatScore(value) {
  const number = Number(value);
  if (!Number.isFinite(number)) return "0.00";
  return number.toFixed(2);
}

async function sendMessage(text) {
  if (state.busy) return;
  if (!state.imageId) {
    appendMessage("error", "Upload an image first.");
    return;
  }
  state.busy = true;
  els.sendButton.disabled = true;
  setStatus("Thinking", "busy");
  appendMessage("user", text);
  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        image_id: state.imageId,
        message: text,
        language: els.languageSelect.value,
      }),
    });
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.error || "Request failed");
    }
    appendMessage("assistant", renderAnswer(payload));
  } catch (error) {
    appendMessage("error", error.message);
  } finally {
    state.busy = false;
    els.sendButton.disabled = false;
    setStatus("Ready", "ready");
  }
}

els.imageInput.addEventListener("change", async () => {
  const file = els.imageInput.files && els.imageInput.files[0];
  if (!file) return;
  try {
    await uploadFile(file);
    els.chatLog.textContent = "";
  } catch (error) {
    setStatus("Ready", "ready");
    appendMessage("error", error.message);
  }
});

els.chatForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const text = els.messageInput.value.trim();
  if (!text) return;
  els.messageInput.value = "";
  await sendMessage(text);
});

document.querySelectorAll("[data-question]").forEach((button) => {
  button.addEventListener("click", () => {
    els.messageInput.value = button.dataset.question || "";
    els.messageInput.focus();
  });
});

setStatus("Ready", "ready");
