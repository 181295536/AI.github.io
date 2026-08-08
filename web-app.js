const MODEL_BASE = "./web-model";
const ORT_CDN = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";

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
const modelStatus = document.querySelector("#model-status");
const resultTitle = document.querySelector("#result-title");
const copyButton = document.querySelector("#copy-button");
const submitButton = form.querySelector("button[type='submit']");
const buttonText = submitButton.querySelector(".button-text");

let session;
let vocabulary = [];
let tokenToIndex = new Map();
let maxTokenLength = 1;
let hiddenShape = [1, 1, 256];

function updatePrompt(value) {
  startText.value = value;
  charCount.textContent = `${value.length} / 40`;
}

function setStatus(text, state = "loading") {
  modelStatus.textContent = text;
  modelStatus.dataset.state = state;
}

async function loadModel() {
  try {
    ort.env.wasm.wasmPaths = ORT_CDN;
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(navigator.hardwareConcurrency || 2, 4) : 1;
    const [vocabResponse, metadataResponse] = await Promise.all([
      fetch(`${MODEL_BASE}/vocabulary.json`),
      fetch(`${MODEL_BASE}/metadata.json`),
    ]);
    if (!vocabResponse.ok || !metadataResponse.ok) throw new Error("模型资源下载失败");
    vocabulary = await vocabResponse.json();
    const metadata = await metadataResponse.json();
    tokenToIndex = new Map(vocabulary.map((token, index) => [token, index]));
    maxTokenLength = vocabulary.reduce((max, token) => Math.max(max, token.length), 1);
    hiddenShape = [metadata.num_layers, 1, metadata.hidden_dim];
    session = await ort.InferenceSession.create(`${MODEL_BASE}/lyrics_rnn.onnx`, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    submitButton.disabled = false;
    buttonText.textContent = "开始创作";
    setStatus(`模型已就绪 · ${vocabulary.length.toLocaleString()} 词`, "ready");
  } catch (error) {
    setStatus(`模型加载失败：${error.message}`, "error");
    buttonText.textContent = "暂时无法创作";
  }
}

function tokenizePrefix(text) {
  const indices = [];
  for (let offset = 0; offset < text.length;) {
    if (/\s/.test(text[offset])) { offset += 1; continue; }
    let matched = false;
    const available = Math.min(maxTokenLength, text.length - offset);
    for (let size = available; size >= 1; size -= 1) {
      const token = text.slice(offset, offset + size);
      if (tokenToIndex.has(token)) {
        indices.push(tokenToIndex.get(token));
        offset += size;
        matched = true;
        break;
      }
    }
    if (!matched) offset += 1;
  }
  return indices.length ? indices : [tokenToIndex.get("我") ?? 0];
}

function sampleTopK(logits, topK, temperature) {
  const candidates = [];
  for (let index = 0; index < logits.length; index += 1) {
    const value = logits[index];
    if (candidates.length < topK || value > candidates[candidates.length - 1].value) {
      candidates.push({ index, value });
      candidates.sort((a, b) => b.value - a.value);
      if (candidates.length > topK) candidates.pop();
    }
  }
  const scaledMax = candidates[0].value / temperature;
  const weights = candidates.map((item) => Math.exp(item.value / temperature - scaledMax));
  const total = weights.reduce((sum, value) => sum + value, 0);
  let cursor = Math.random() * total;
  for (let i = 0; i < candidates.length; i += 1) {
    cursor -= weights[i];
    if (cursor <= 0) return candidates[i].index;
  }
  return candidates[candidates.length - 1].index;
}

async function generateLyrics(prefix, length, temperature, topK = 12) {
  const prefixIndices = tokenizePrefix(prefix);
  let hidden = new ort.Tensor("float32", new Float32Array(hiddenShape.reduce((a, b) => a * b, 1)), hiddenShape);
  let logits;
  for (const index of prefixIndices) {
    const result = await session.run({ token: new ort.Tensor("int64", BigInt64Array.of(BigInt(index)), [1, 1]), hidden });
    logits = result.logits;
    hidden = result.next_hidden;
  }

  const generated = [];
  for (let step = 0; step < length; step += 1) {
    const nextIndex = sampleTopK(logits.data, topK, temperature);
    generated.push(vocabulary[nextIndex]);
    const result = await session.run({ token: new ort.Tensor("int64", BigInt64Array.of(BigInt(nextIndex)), [1, 1]), hidden });
    logits = result.logits;
    hidden = result.next_hidden;
    if (step % 5 === 0) await new Promise(requestAnimationFrame);
  }
  return formatLyrics(prefix, generated);
}

function formatLyrics(prefix, tokens) {
  let text = prefix;
  for (const token of tokens) {
    if (token === "\n") text = `${text.trimEnd()}\n`;
    else text += token;
  }
  return text.split("\n").map((line) => line.trim()).filter(Boolean).join("\n");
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
  if (!session) return;
  submitButton.disabled = true;
  buttonText.textContent = "创作中…";
  emptyState.hidden = true;
  output.hidden = true;
  loadingState.hidden = false;
  resultTitle.textContent = "正在续写旋律";
  try {
    output.textContent = await generateLyrics(startText.value.trim(), Number(lengthInput.value), Number(temperatureInput.value));
    output.hidden = false;
    copyButton.disabled = false;
    resultTitle.textContent = "一首未命名的歌";
  } catch (error) {
    emptyState.hidden = false;
    resultTitle.textContent = "灵感暂时走远了";
    setStatus(`生成失败：${error.message}`, "error");
  } finally {
    loadingState.hidden = true;
    submitButton.disabled = false;
    buttonText.textContent = "开始创作";
  }
});

copyButton.addEventListener("click", async () => {
  await navigator.clipboard.writeText(output.textContent);
  copyButton.textContent = "已复制";
  setTimeout(() => { copyButton.textContent = "复制歌词"; }, 1400);
});

loadModel();

