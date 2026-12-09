(function () {
  "use strict";

  var $ = function (id) { return document.getElementById(id); };
  var lastKeys = "";
  var streamImg = $("stream");
  var videoError = $("videoError");

  streamImg.addEventListener("error", function () {
    videoError.classList.remove("hidden");
  });
  streamImg.addEventListener("load", function () {
    videoError.classList.add("hidden");
  });

  function renderCounts(data) {
    var counts = data.counts || {};
    var names = data.names || {};
    var keys = Object.keys(counts).sort();
    var signature = keys.join(",");
    var box = $("counts");
    if (signature !== lastKeys) {
      box.innerHTML = "";
      keys.forEach(function (key) {
        var item = document.createElement("div");
        item.className = "count-item";
        var value = document.createElement("div");
        value.className = "count-value";
        value.id = "count-" + key;
        value.textContent = counts[key];
        var label = document.createElement("div");
        label.className = "count-label";
        label.textContent = names[key] || key;
        item.appendChild(value);
        item.appendChild(label);
        box.appendChild(item);
      });
      lastKeys = signature;
    } else {
      keys.forEach(function (key) {
        var el = $("count-" + key);
        if (el) { el.textContent = counts[key]; }
      });
    }
  }

  function setText(id, text) {
    var el = $(id);
    if (el) { el.textContent = text; }
  }

  function tick() {
    fetch("/api/status", { cache: "no-store" })
      .then(function (resp) { return resp.json(); })
      .then(function (data) {
        setText("fps", data.fps.toFixed(1));
        setText("persons", data.persons);
        renderCounts(data);

        var angleKey = Object.keys(data.angles || {})[0];
        var angle = angleKey ? data.angles[angleKey] : null;
        setText("angle", angle === null || angle === undefined ? "--" : angle.toFixed(0) + "°");

        var valid = $("validBadge");
        if (data.valid) {
          valid.className = "badge ok";
          valid.textContent = "已锁定完整人形";
        } else {
          valid.className = "badge warn";
          valid.textContent = "未检测到完整人形";
        }
        var side = $("sideBadge");
        if (data.side_ok) {
          side.className = "badge ghost";
          side.textContent = "左右检查正常";
        } else {
          side.className = "badge warn";
          side.textContent = "左右腿疑似串位，暂停计数";
        }

        var llm = $("llm");
        if (data.llm) {
          llm.textContent = data.llm_used ? "DeepSeek 已连接" : "DeepSeek 已配置";
        } else {
          llm.textContent = "规则点评（未配置 Key）";
        }
        llm.className = data.llm ? "pill" : "pill ghost";

        setText("btnFlip", "镜像：" + (data.flip ? "开" : "关"));
        setText("backend", "后端 " + (data.backend || "--"));
        setText("backend2", data.backend || "--");
        setText("source", data.source || "--");
        setText("uptime", "已运行 " + Math.floor(data.uptime / 60) + " 分 " +
                          Math.floor(data.uptime % 60) + " 秒");

        var fb = $("feedback");
        if (data.feedback) {
          fb.textContent = data.feedback;
          fb.className = (data.feedback_age !== null && data.feedback_age > 10)
            ? "feedback stale" : "feedback";
          setText("feedbackMeta", data.llm_used ? "来自 DeepSeek" : "来自内置规则");
        } else {
          fb.textContent = "做一个深蹲，我开始点评。";
          fb.className = "feedback";
          setText("feedbackMeta", "");
        }
      })
      .catch(function () {
        setText("llm", "服务未连接");
        $("llm").className = "pill ghost";
      });
  }

  function post(path) {
    fetch(path, { method: "POST" }).then(tick).catch(tick);
  }

  $("btnReset").addEventListener("click", function () { post("/api/reset"); });
  $("btnCalib").addEventListener("click", function () { post("/api/recalibrate"); });
  $("btnFlip").addEventListener("click", function () { post("/api/flip"); });

  setInterval(tick, 500);
  tick();
})();
