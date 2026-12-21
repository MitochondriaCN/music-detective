(() => {
  const state = { items: [], counts: {}, filter: "unreviewed", index: 0 };
  const $ = (id) => document.getElementById(id);

  function filteredItems() {
    if (state.filter === "all") return state.items;
    if (state.filter === "unreviewed") return state.items.filter((i) => !i.decision);
    return state.items.filter((i) => i.decision === state.filter);
  }

  function esc(s) {
    return String(s || "").replace(/[&<>"']/g, (c) => (
      { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
    ));
  }

  function updateStats() {
    const c = state.counts;
    $("total").textContent = `共 ${c.total || 0} 首`;
    $("keep").textContent = c.keep || 0;
    $("far").textContent = c.far || 0;
    $("drop").textContent = c.drop || 0;
    $("skip").textContent = c.skip || 0;
    $("unreviewed").textContent = c.unreviewed || 0;
  }

  function render() {
    updateStats();
    const list = filteredItems();
    if (!list.length) {
      $("position").textContent = "0 / 0";
      $("card").innerHTML = `<div class="empty">当前筛选下没有待审查曲目。</div>`;
      return;
    }
    state.index = Math.max(0, Math.min(state.index, list.length - 1));
    const item = list[state.index];
    $("position").textContent = `${state.index + 1} / ${list.length}`;

    const audioUrl = `/audio/${encodeURIComponent(item.tid)}/${encodeURIComponent(item.audio_file)}`;
    const coverHtml = item.cover_file
      ? `<img class="cover" src="/cover/${encodeURIComponent(item.tid)}/${encodeURIComponent(item.cover_file)}" alt="cover">`
      : `<div class="cover">♪</div>`;

    const query = encodeURIComponent(`${item.artist} ${item.title}`.trim());
    const appleSearch = `https://music.apple.com/search?term=${query}`;
    const ytmSearch = `https://music.youtube.com/search?q=${query}`;
    const decLabels = { keep: "喜欢/保留", far: "相去甚远", drop: "丢弃", skip: "跳过" };
    const decBadge = item.decision
      ? `<span class="badge decision-${item.decision}">${decLabels[item.decision]}</span>`
      : "";

    const metaBadges = [
      `<span class="badge score">score ${item.score.toFixed(4)}</span>`,
      `<span class="badge margin">margin ${item.margin >= 0 ? "+" : ""}${item.margin.toFixed(3)}</span>`,
      item.source ? `<span class="badge">${esc(item.source)}</span>` : "",
      item.genre ? `<span class="badge">${esc(item.genre)}</span>` : "",
      item.year ? `<span class="badge">${esc(item.year)}</span>` : "",
      item.discovery ? `<span class="badge">${esc(item.discovery)}</span>` : "",
      decBadge,
    ].filter(Boolean).join("");

    $("card").innerHTML = `
      <div class="track-top">
        ${coverHtml}
        <div class="meta">
          <h1 class="track-title">${esc(item.title)}</h1>
          <div class="track-artist">${esc(item.artist)}${item.album ? ` · ${esc(item.album)}` : ""}</div>
          <div class="badges">${metaBadges}</div>
          <div class="links">
            ${item.page_url ? `<a href="${esc(item.page_url)}" target="_blank" rel="noreferrer">来源页 ↗</a>` : ""}
            <a href="${appleSearch}" target="_blank" rel="noreferrer">Apple Music 搜索 ↗</a>
            <a href="${ytmSearch}" target="_blank" rel="noreferrer">YouTube Music 搜索 ↗</a>
          </div>
        </div>
      </div>
      <div class="player-wrap">
        <audio id="player" controls preload="auto" src="${audioUrl}"></audio>
      </div>
      <div class="actions">
        <button class="btn-keep ${item.decision === "keep" ? "active" : ""}" data-dec="keep">K 喜欢/保留</button>
        <button class="btn-far ${item.decision === "far" ? "active" : ""}" data-dec="far">F 相去甚远</button>
        <button class="btn-drop ${item.decision === "drop" ? "active" : ""}" data-dec="drop">D 丢弃</button>
        <button class="btn-skip ${item.decision === "skip" ? "active" : ""}" data-dec="skip">S 跳过</button>
        <button data-dec="none">C 清除</button>
      </div>
      <div class="hint">
        快捷键：Space 播放/暂停 · J/L 快退/快进 5s · K 喜欢 · F 负样本 · D 丢弃 · S 跳过 · C 清除 · ←/→ 切歌
      </div>
    `;

    $("card").querySelectorAll("button[data-dec]").forEach((btn) => {
      btn.addEventListener("click", () => decide(btn.dataset.dec));
    });

    const player = $("player");
    if (player && $("autoplay").checked) {
      player.play().catch(() => {});
    }
  }

  async function loadItems() {
    const res = await fetch("/api/items");
    const data = await res.json();
    state.items = data.items || [];
    state.counts = data.counts || {};
    render();
  }

  async function decide(decision) {
    const list = filteredItems();
    const item = list[state.index];
    if (!item) return;

    const res = await fetch("/api/decision", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ tid: item.tid, decision }),
    });
    if (!res.ok) return;
    const data = await res.json();
    item.decision = decision === "none" ? null : decision;
    state.counts = data.counts;

    if (state.filter === "unreviewed" && decision !== "none") {
      // Current item drops out of unreviewed list; index now points to next item
      render();
    } else if (decision !== "none") {
      const nextList = filteredItems();
      if (state.index < nextList.length - 1) state.index += 1;
      render();
    } else {
      render();
    }
  }

  function step(delta) {
    const list = filteredItems();
    if (!list.length) return;
    state.index = Math.max(0, Math.min(list.length - 1, state.index + delta));
    render();
  }

  async function openFinalize() {
    const res = await fetch("/api/finalize");
    const plan = await res.json();
    $("modal-title").textContent = "确认写入训练集";
    $("modal-body").innerHTML = `
      <ul class="plan-list">
        <li><b>喜欢/保留 → 训练集 pos</b>：${plan.to_keep} 首（写入 <code>${esc(plan.pos_root)}</code>，并留一份个人副本）</li>
        <li><b>相去甚远 → 训练集 neg</b>：${plan.to_archive_neg} 首（写入 <code>${esc(plan.neg_root)}</code>）</li>
        <li><b>丢弃（直接删除）</b>：${plan.to_delete} 首</li>
        <li><b>留在 pending</b>：跳过 ${plan.skip_count} 首 + 未审查 ${plan.unreviewed_count} 首</li>
      </ul>
    `;
    $("modal-confirm").disabled = false;
    $("modal-confirm").textContent = "确认写入训练集";
    $("modal").classList.remove("hidden");
  }

  async function runFinalize() {
    $("modal-confirm").disabled = true;
    $("modal-confirm").textContent = "处理中...";
    const res = await fetch("/api/finalize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ remove_skipped: false }),
    });
    if (!res.ok) {
      $("modal-body").textContent = "启动收尾任务失败。";
      return;
    }
    const timer = setInterval(async () => {
      const statusRes = await fetch("/api/finalize/status");
      const job = await statusRes.json();
      if (job.running) {
        $("modal-body").textContent = `处理中：${job.completed} / ${job.total} (${job.current || "..."})`;
        return;
      }
      clearInterval(timer);
      if (job.error) {
        $("modal-body").textContent = `失败：${job.error}`;
      } else if (job.result) {
        const r = job.result;
        $("modal-body").innerHTML = `
          <ul class="plan-list">
            <li>已写入 pos：<b>${r.kept.length}</b> 首（失败 ${r.keep_failed.length}）</li>
            <li>已写入 neg：<b>${r.archived_neg.length}</b> 首（失败 ${r.archive_failed.length}）</li>
            <li>已删除丢弃：<b>${r.deleted.length}</b> 首</li>
            <li>个人副本保存：<b>${r.personal_copied.length}</b> 首</li>
            <li>剩余 pending：<b>${r.left.length}</b> 首</li>
          </ul>
          <p style="color:#98a2b3;font-size:13px;">下一步记得在 GPU 机器上重跑 <code>src.extract</code> + <code>src.train --refit-full</code>。</p>
        `;
      }
      $("modal-confirm").textContent = "完成";
      await loadItems();
    }, 500);
  }

  $("filter").addEventListener("change", (e) => {
    state.filter = e.target.value;
    state.index = 0;
    render();
  });
  $("prev").addEventListener("click", () => step(-1));
  $("next").addEventListener("click", () => step(1));
  $("finalize").addEventListener("click", openFinalize);
  $("modal-close").addEventListener("click", () => $("modal").classList.add("hidden"));
  $("modal-confirm").addEventListener("click", runFinalize);

  document.addEventListener("keydown", (e) => {
    if (!$("modal").classList.contains("hidden")) {
      if (e.key === "Escape") $("modal").classList.add("hidden");
      return;
    }
    if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName)) return;
    const player = $("player");
    const key = e.key.toLowerCase();
    if (e.code === "Space") {
      e.preventDefault();
      if (player) player.paused ? player.play().catch(() => {}) : player.pause();
    } else if (key === "j" && player) {
      player.currentTime = Math.max(0, player.currentTime - 5);
    } else if (key === "l" && player) {
      player.currentTime = Math.min(player.duration || 30, player.currentTime + 5);
    } else if (e.key === "ArrowLeft") {
      step(-1);
    } else if (e.key === "ArrowRight") {
      step(1);
    } else if (key === "k") {
      decide("keep");
    } else if (key === "f") {
      decide("far");
    } else if (key === "d") {
      decide("drop");
    } else if (key === "s") {
      decide("skip");
    } else if (key === "c") {
      decide("none");
    }
  });

  loadItems();
})();
