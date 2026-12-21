(() => {
  const state = { items: [], counts: {} };
  const $ = (id) => document.getElementById(id);

  function esc(s) {
    return String(s || "").replace(/[&<>"']/g, (c) => (
      { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
    ));
  }

  function fmtSize(bytes) {
    if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
    return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  }

  function render() {
    const split = $("split").value;
    const label = $("label").value;
    const q = $("search").value.trim().toLowerCase();

    const tc = state.counts.train || { pos: 0, neg: 0, total: 0 };
    const ec = state.counts.eval || { pos: 0, neg: 0, total: 0 };
    $("stats").innerHTML = `
      <span>train: pos <b>${tc.pos}</b> / neg <b>${tc.neg}</b></span>
      <span>eval (只读): pos <b>${ec.pos}</b> / neg <b>${ec.neg}</b></span>
    `;

    const visible = state.items.filter((i) => {
      if (i.split !== split) return false;
      if (label !== "all" && i.label !== label) return false;
      if (q && !`${i.title} ${i.artist} ${i.group} ${i.file}`.toLowerCase().includes(q)) return false;
      return true;
    });
    $("shown").textContent = `${visible.length} 首`;

    $("rows").innerHTML = visible.map((item, idx) => {
      const other = item.label === "pos" ? "neg" : "pos";
      const opsHtml = item.editable
        ? `<div class="ops">
            <button data-act="move" data-idx="${idx}">移到 ${other}</button>
            <button class="danger" data-act="delete" data-idx="${idx}">删除</button>
          </div>`
        : `<span class="muted">只读</span>`;
      return `
        <tr>
          <td><button data-act="play" data-idx="${idx}">▶</button></td>
          <td><b>${esc(item.title)}</b><div class="muted">${esc(item.file)}</div></td>
          <td>${esc(item.artist || item.group)}</td>
          <td><span class="tag ${item.label}">${item.label}</span></td>
          <td>${fmtSize(item.size)}</td>
          <td>${opsHtml}</td>
        </tr>
      `;
    }).join("");

    $("rows").querySelectorAll("button[data-act]").forEach((btn) => {
      const item = visible[Number(btn.dataset.idx)];
      btn.addEventListener("click", async () => {
        if (btn.dataset.act === "play") {
          $("now-playing").textContent = `${item.artist ? item.artist + " - " : ""}${item.title}`;
          const player = $("player");
          player.src = item.audio_url;
          player.play().catch(() => {});
        } else if (btn.dataset.act === "move") {
          const toLabel = item.label === "pos" ? "neg" : "pos";
          const res = await fetch("/api/track/move", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              split: item.split,
              from_label: item.label,
              file: item.file,
              to_label: toLabel,
            }),
          });
          if (!res.ok) alert((await res.json()).error || "移动失败");
          await loadTracks();
        } else if (btn.dataset.act === "delete") {
          if (!confirm(`确定删除 ${item.title} (${item.file})？`)) return;
          const res = await fetch("/api/track/delete", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ split: item.split, label: item.label, file: item.file }),
          });
          if (!res.ok) alert((await res.json()).error || "删除失败");
          await loadTracks();
        }
      });
    });
  }

  async function loadTracks() {
    const res = await fetch("/api/tracks");
    const data = await res.json();
    state.items = data.items || [];
    state.counts = data.counts || {};
    render();
  }

  $("split").addEventListener("change", render);
  $("label").addEventListener("change", render);
  $("search").addEventListener("input", render);
  loadTracks();
})();
