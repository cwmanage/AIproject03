/* AIproject03 —— 画板实时预测 + 测试集样本（两个页面共用，model 由 body data-model 传入） */
(function () {
  "use strict";
  var MODEL = document.body.dataset.model;          // "hw1" | "hw2"

  /* ---------- 手写画板 ---------- */
  var board = document.getElementById("board");
  var clearBtn = document.getElementById("clearBtn");
  var predDigit = document.getElementById("predDigit");
  var predText = document.getElementById("predText");
  var bars = document.getElementById("bars");
  var processedBox = document.getElementById("processedBox");
  var processedCv = document.getElementById("processedCanvas");
  if (!board) return;

  var ctx = board.getContext("2d", { willReadFrequently: true });
  var drawing = false, dirty = false;

  function resetBoard() {
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, board.width, board.height);
    dirty = false;
  }
  resetBoard();

  function pos(e) {
    var r = board.getBoundingClientRect();
    return { x: (e.clientX - r.left) * board.width / r.width,
             y: (e.clientY - r.top) * board.height / r.height };
  }
  board.addEventListener("pointerdown", function (e) {
    drawing = true; board.setPointerCapture(e.pointerId);
    var p = pos(e);
    ctx.beginPath(); ctx.moveTo(p.x, p.y);
  });
  board.addEventListener("pointermove", function (e) {
    if (!drawing) return;
    var p = pos(e);
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 22; ctx.lineCap = "round"; ctx.lineJoin = "round";
    ctx.lineTo(p.x, p.y); ctx.stroke(); dirty = true;
  });
  ["pointerup", "pointerleave", "pointercancel"].forEach(function (ev) {
    board.addEventListener(ev, function () { drawing = false; });
  });
  clearBtn.addEventListener("click", function () {
    resetBoard();
    predDigit.textContent = "–";
    predText.textContent = "在左侧写一个数字（0~9）";
    bars.innerHTML = "";
    processedBox.style.display = "none";
  });

  /* canvas 280 -> 28x28 灰度数组（白=笔迹 1.0） */
  function grab28() {
    var t = document.createElement("canvas");
    t.width = 28; t.height = 28;
    var tc = t.getContext("2d", { willReadFrequently: true });
    tc.imageSmoothingEnabled = true;
    tc.drawImage(board, 0, 0, 28, 28);
    var d = tc.getImageData(0, 0, 28, 28).data;
    var grid = [];
    for (var y = 0; y < 28; y++) {
      var row = [];
      for (var x = 0; x < 28; x++) {
        var i = (y * 28 + x) * 4;
        row.push(+(d[i] / 255).toFixed(4));       // R 通道（灰度图 RGB 相等）
      }
      grid.push(row);
    }
    return grid;
  }

  function renderBars(probs, pred) {
    bars.innerHTML = "";
    var max = Math.max.apply(null, probs);
    for (var d = 0; d < 10; d++) {
      var row = document.createElement("div");
      row.className = "bar-row" + (d === pred ? " top" : "");
      var label = document.createElement("div"); label.className = "bar-label"; label.textContent = d;
      var track = document.createElement("div"); track.className = "bar-track";
      var fill = document.createElement("div"); fill.className = "bar-fill";
      fill.style.width = (probs[d] * 100).toFixed(2) + "%";
      track.appendChild(fill);
      var pct = document.createElement("div"); pct.className = "bar-pct";
      pct.textContent = (probs[d] * 100).toFixed(1) + "%";
      row.appendChild(label); row.appendChild(track); row.appendChild(pct);
      bars.appendChild(row);
    }
  }

  function showProcessed(px) {
    var c = processedCv.getContext("2d");
    var img = c.createImageData(28, 28);
    for (var i = 0; i < 784; i++) {
      var v = Math.round((px[i / 28 | 0][i % 28]) * 255);
      img.data[i * 4] = v; img.data[i * 4 + 1] = v; img.data[i * 4 + 2] = v;
      img.data[i * 4 + 3] = 255;
    }
    c.putImageData(img, 0, 0);
    processedBox.style.display = "block";
  }

  var busy = false;
  board.addEventListener("pointerup", function () {
    if (!dirty || busy) return;
    busy = true;
    predText.textContent = "识别中…";
    fetch("/api/mnist/predict/" + MODEL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ pixels: grab28() }),
    }).then(function (r) {
      if (!r.ok) throw new Error("HTTP " + r.status);
      return r.json();
    }).then(function (res) {
      predDigit.textContent = res.pred;
      predText.textContent = "置信度 " + (res.confidence * 100).toFixed(1) + "%（模型实际看到的 28×28 输入见右侧）";
      renderBars(res.probs, res.pred);
      showProcessed(res.processed);
    }).catch(function (e) {
      predText.textContent = "识别失败：" + e.message;
    }).finally(function () { busy = false; });
  });

  /* ---------- 测试集样本 ---------- */
  var box = document.getElementById("samples");
  var reloadBtn = document.getElementById("reloadSamples");
  if (!box) return;

  function loadSamples() {
    box.innerHTML = "<div class='hint'>加载中…</div>";
    fetch("/api/mnist/samples/" + MODEL + "?n=8")
      .then(function (r) { return r.json(); })
      .then(function (res) {
        box.innerHTML = "";
        res.samples.forEach(function (s) {
          var card = document.createElement("div");
          card.className = "sample " + (s.correct ? "ok" : "ng");
          var img = document.createElement("img");
          img.src = "data:image/png;base64," + s.image;
          img.alt = "测试样本 #" + s.index;
          var t = document.createElement("div");
          t.className = "t";
          t.innerHTML = "真实 <b>" + s.true + "</b> ｜ 预测 <b class='p'>" + s.pred + "</b>" +
                        "<br>" + (s.correct ? "✓ 正确" : "✗ 分错") +
                        " · " + (s.confidence * 100).toFixed(1) + "%";
          card.appendChild(img); card.appendChild(t);
          box.appendChild(card);
        });
      })
      .catch(function () { box.innerHTML = "<div class='hint'>加载失败，请刷新重试。</div>"; });
  }
  reloadBtn.addEventListener("click", loadSamples);
  loadSamples();
})();
