/* 前端逻辑：输入校验、调用 /predict 实时推理、渲染结果与 Attention 关键词 */
const $ = (id) => document.getElementById(id);

const SAMPLES = {
  pos: "房间干净整洁，前台服务热情，早餐也很丰富，交通方便，下次还会再来，非常推荐！",
  neg: "房间隔音太差，半夜一直能听见走廊声音，空调还坏了，服务态度也一般，很不满意。",
  mixed: "酒店位置确实很方便，但房间陈旧、卫生细节不到位，整体体验只能说一般，不太推荐。",
};

function setError(msg) {
  const box = $("input-error");
  if (msg) {
    box.textContent = msg;
    box.classList.remove("hidden");
  } else {
    box.classList.add("hidden");
  }
}

async function loadInfo() {
  try {
    const [h, m] = await Promise.all([
      fetch("/health").then((r) => r.json()),
      fetch("/model-info").then((r) => r.json()),
    ]);
    if (h.status === "ok" && h.model_loaded) {
      $("model-status").textContent = "模型状态：已加载 ✓";
      $("model-status").className = "pill pill-ok";
      $("model-version").textContent = "版本：" + (m.model_version || "--");
      $("device-info").textContent = "设备：" + (m.device || "--");
      $("info-model").textContent = m.model_name + "（" + m.model_type + "，最佳 Epoch " + m.best_epoch + "）";
      $("info-val-acc").textContent = (m.best_val_acc * 100).toFixed(2) + "%";
    } else {
      throw new Error("模型未就绪");
    }
  } catch (e) {
    $("model-status").textContent = "模型状态：加载失败 ✗";
    $("model-status").className = "pill pill-loading";
    setError("无法连接后端服务，请确认已运行 python src/app.py");
  }
}

async function predict() {
  const text = $("comment-input").value.trim();
  setError("");
  if (text.length < 2) {
    setError("请输入至少 2 个字符的评论内容。");
    return;
  }
  if (text.length > 1500) {
    setError("评论长度超过 1500 字符限制，请精简后重试。");
    return;
  }
  $("predict-btn").disabled = true;
  $("loading").classList.remove("hidden");
  $("result-empty").classList.add("hidden");
  $("result-body").classList.add("hidden");

  try {
    const resp = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    const data = await resp.json();
    if (!resp.ok) {
      throw new Error(data.error || "请求失败（HTTP " + resp.status + "）");
    }
    const isPos = data.label === 1;
    const verdict = $("verdict");
    verdict.className = "verdict " + (isPos ? "pos" : "neg");
    $("verdict-label").textContent = data.prediction;
    $("verdict-conf").textContent = "置信度 " + (data.confidence * 100).toFixed(2) + "%";
    $("conf-bar").style.width = (data.confidence * 100).toFixed(2) + "%";
    $("conf-bar").style.background = isPos ? "var(--pos)" : "var(--neg)";
    $("latency").textContent = "耗时：" + data.latency_ms + " ms";

    const list = $("prob-list");
    list.innerHTML = "";
    data.top3.forEach((item) => {
      const row = document.createElement("div");
      row.className = "prob-row";
      const pct = (item.score * 100).toFixed(2);
      row.innerHTML =
        '<span class="prob-name">' + item.class + "</span>" +
        '<div class="prob-track"><div class="prob-fill ' + (item.label === 1 ? "pos" : "neg") +
        '" style="width:' + pct + '%"></div></div>' +
        '<span class="prob-val">' + pct + "%</span>";
      list.appendChild(row);
    });

    const tags = $("attention-tags");
    tags.innerHTML = "";
    (data.attention_tokens || []).forEach((t) => {
      const el = document.createElement("span");
      el.className = "tag";
      el.textContent = t.token + " " + (t.weight * 100).toFixed(1) + "%";
      tags.appendChild(el);
    });
    $("topk-note").textContent = data.top_k_note + "；模型版本 " + data.model_version + "；输入 " + data.input_chars + " 字符。";
    $("result-body").classList.remove("hidden");
  } catch (e) {
    setError(e.message);
    $("result-empty").classList.remove("hidden");
  } finally {
    $("loading").classList.add("hidden");
    $("predict-btn").disabled = false;
  }
}

$("predict-btn").addEventListener("click", predict);
$("comment-input").addEventListener("input", (e) => {
  $("char-count").textContent = e.target.value.length + " / 1500 字符";
  setError("");
});
$("reset-btn").addEventListener("click", () => {
  $("comment-input").value = "";
  $("char-count").textContent = "0 / 1500 字符";
  setError("");
  $("result-body").classList.add("hidden");
  $("result-empty").classList.remove("hidden");
});
document.querySelectorAll(".chip").forEach((btn) => {
  btn.addEventListener("click", () => {
    $("comment-input").value = SAMPLES[btn.dataset.sample];
    $("char-count").textContent = $("comment-input").value.length + " / 1500 字符";
    setError("");
  });
});
loadInfo();
