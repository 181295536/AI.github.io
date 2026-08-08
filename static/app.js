const form = document.querySelector("#lyrics-form");
const startText = document.querySelector("#start-text");
const charCount = document.querySelector("#char-count");
const lengthInput = document.querySelector("#length");
const lengthValue = document.querySelector("#length-value");
const temperatureInput = document.querySelector("#temperature");
const temperatureLabel = document.querySelector("#temperature-label");
const output = document.querySelector("#lyrics-output");
const emptyState = document.querySelector("#empty-state");
const loadingState = document.querySelector("#loading-state");
const message = document.querySelector("#form-message");
const resultTitle = document.querySelector("#result-title");
const copyButton = document.querySelector("#copy-button");
const submitButton = form.querySelector("button[type='submit']");

function updatePrompt(value) {
  startText.value = value;
  charCount.textContent = `${value.length} / 40`;
}

startText.addEventListener("input", () => updatePrompt(startText.value));
lengthInput.addEventListener("input", () => { lengthValue.textContent = lengthInput.value; });
temperatureInput.addEventListener("input", () => {
  const value = Number(temperatureInput.value);
  const mood = value < 0.65 ? "稳妥" : value > 1.05 ? "奇想" : "平衡";
  temperatureLabel.textContent = `${mood} · ${value.toFixed(2)}`;
});
document.querySelectorAll("[data-prompt]").forEach((button) => {
  button.addEventListener("click", () => { updatePrompt(button.dataset.prompt); startText.focus(); });
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  message.textContent = "";
  submitButton.disabled = true;
  emptyState.hidden = true;
  output.hidden = true;
  loadingState.hidden = false;
  resultTitle.textContent = "正在续写旋律";
  try {
    const response = await fetch("/api/v1/lyrics/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        start_text: startText.value.trim(),
        length: Number(lengthInput.value),
        temperature: Number(temperatureInput.value),
        top_k: 12,
      }),
    });
    const data = await response.json();
    if (!response.ok) {
      const detail = Array.isArray(data.detail) ? data.detail[0]?.msg : data.detail;
      throw new Error(detail || "生成失败，请稍后再试");
    }
    output.textContent = data.lyrics;
    output.hidden = false;
    copyButton.disabled = false;
    resultTitle.textContent = "一首未命名的歌";
  } catch (error) {
    emptyState.hidden = false;
    resultTitle.textContent = "灵感暂时走远了";
    message.textContent = error.message;
  } finally {
    loadingState.hidden = true;
    submitButton.disabled = false;
  }
});

copyButton.addEventListener("click", async () => {
  await navigator.clipboard.writeText(output.textContent);
  copyButton.textContent = "已复制";
  setTimeout(() => { copyButton.textContent = "复制歌词"; }, 1400);
});

