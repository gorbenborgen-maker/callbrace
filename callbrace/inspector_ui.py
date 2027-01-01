"""Self-contained zero-CDN local Web Inspector UI served at /_callbrace/ui."""

from __future__ import annotations

import html

from . import __version__


def render_inspector_html(*, nonce: str = "") -> str:
    """Return the standalone dark-theme HTML/CSS/JS live inspector page."""
    nonce_attr = f' nonce="{html.escape(nonce, quote=True)}"' if nonce else ""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>CallBrace v{__version__} — Live Inspector</title>
  <style{nonce_attr}>
    :root {{
      --bg: #0d1117;
      --panel: #161b22;
      --panel-2: #1c222b;
      --border: #30363d;
      --text: #e6edf3;
      --muted: #8b949e;
      --green: #3fb950;
      --cyan: #58a6ff;
      --yellow: #d29922;
      --red: #f85149;
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font-family: var(--sans);
      font-size: 14px;
      line-height: 1.5;
    }}
    header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 14px 22px;
      border-bottom: 1px solid var(--border);
      background: var(--panel);
      position: sticky;
      top: 0;
      z-index: 10;
    }}
    .brand {{
      display: flex;
      align-items: center;
      gap: 10px;
      font-weight: 700;
      font-size: 16px;
    }}
    .badge {{
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 11px;
      font-family: var(--mono);
      font-weight: 600;
      border: 1px solid var(--border);
      background: var(--panel-2);
      color: var(--cyan);
    }}
    .badge-ok {{
      color: var(--green);
      border-color: rgba(63,185,80,0.45);
      background: rgba(63,185,80,0.12);
    }}
    .badge-warn {{
      color: var(--yellow);
      border-color: rgba(210,153,34,0.45);
      background: rgba(210,153,34,0.12);
    }}
    .badge-err {{
      color: var(--red);
      border-color: rgba(248,81,73,0.45);
      background: rgba(248,81,73,0.14);
    }}
    .badge-muted {{
      color: var(--muted);
    }}
    .controls {{
      display: flex;
      gap: 8px;
      align-items: center;
      flex-wrap: wrap;
    }}
    button, input[type="text"] {{
      background: var(--panel-2);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 6px 10px;
      font-size: 13px;
    }}
    button {{ cursor: pointer; }}
    button:hover {{ border-color: var(--cyan); }}
    .btn-sm {{
      padding: 4px 9px;
      font-size: 12px;
      font-family: var(--mono);
    }}
    label {{ color: var(--muted); font-size: 13px; display: flex; align-items: center; gap: 5px; cursor: pointer; }}
    main {{ max-width: 1280px; margin: 0 auto; padding: 18px 22px 40px; }}
    .kpis {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
      gap: 12px;
      margin-bottom: 18px;
    }}
    .kpi {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px 14px;
    }}
    .kpi-label {{ color: var(--muted); font-size: 12px; }}
    .kpi-val {{ font-size: 24px; font-weight: 700; font-family: var(--mono); margin-top: 2px; }}
    .c-green {{ color: var(--green); }}
    .c-cyan {{ color: var(--cyan); }}
    .c-yellow {{ color: var(--yellow); }}
    .c-red {{ color: var(--red); }}
    .section-title {{
      font-size: 13px;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--muted);
      margin: 18px 0 8px;
    }}
    .rules-bar {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 14px;
    }}
    .rule-chip {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 4px 10px;
      font-family: var(--mono);
      font-size: 12px;
    }}
    .rule-chip span {{ color: var(--cyan); font-weight: 700; margin-left: 6px; }}
    .trace-list {{ display: flex; flex-direction: column; gap: 10px; }}
    .trace-card {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 8px;
      overflow: hidden;
    }}
    .trace-head {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 10px 14px;
      cursor: pointer;
      gap: 10px;
      flex-wrap: wrap;
    }}
    .trace-head:hover {{ background: var(--panel-2); }}
    .trace-meta {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; font-family: var(--mono); font-size: 12px; }}
    .pill {{
      padding: 2px 7px;
      border-radius: 4px;
      font-size: 11px;
      font-weight: 700;
      text-transform: uppercase;
    }}
    .pill-clean {{ background: rgba(63,185,80,0.15); color: var(--green); }}
    .pill-repaired {{ background: rgba(88,166,255,0.15); color: var(--cyan); }}
    .pill-retried {{ background: rgba(210,153,34,0.18); color: var(--yellow); }}
    .pill-error {{ background: rgba(248,81,73,0.18); color: var(--red); }}
    .trace-body {{
      display: none;
      border-top: 1px solid var(--border);
      padding: 12px 14px;
      background: #0b0f14;
    }}
    .trace-card.open .trace-body {{ display: block; }}
    .trace-toolbar {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      flex-wrap: wrap;
      margin-bottom: 8px;
    }}
    .ctx-banner {{
      background: rgba(210,153,34,0.14);
      border: 1px solid rgba(210,153,34,0.45);
      color: var(--yellow);
      border-radius: 6px;
      padding: 8px 12px;
      font-family: var(--mono);
      font-size: 12px;
      margin-bottom: 10px;
    }}
    .loop-banner {{
      background: rgba(248,81,73,0.14);
      border: 1px solid rgba(248,81,73,0.45);
      color: var(--red);
      border-radius: 6px;
      padding: 8px 12px;
      font-family: var(--mono);
      font-size: 12px;
      margin-bottom: 10px;
    }}
    .diff-grid {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 12px;
      margin-top: 10px;
    }}
    @media (max-width: 820px) {{ .diff-grid {{ grid-template-columns: 1fr; }} }}
    .diff-pane {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 10px;
      overflow: hidden;
    }}
    .diff-pane h4 {{
      margin: 0 0 6px;
      font-size: 12px;
      color: var(--muted);
      font-family: var(--mono);
    }}
    pre {{
      margin: 0;
      font-family: var(--mono);
      font-size: 12px;
      white-space: pre-wrap;
      word-break: break-word;
      max-height: 280px;
      overflow-y: auto;
    }}
    .muted {{ color: var(--muted); }}
    .btn-group {{ display: flex; gap: 6px; }}
    .empty {{
      text-align: center;
      color: var(--muted);
      padding: 36px 16px;
      border: 1px dashed var(--border);
      border-radius: 8px;
    }}
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <span>CallBrace</span>
      <span class="badge">v{__version__}</span>
      <span class="badge" id="statusBadge">LIVE</span>
    </div>
    <div class="controls">
      <input type="text" id="modelFilter" placeholder="Filter model..." />
      <label><input type="checkbox" id="repairedOnly" /> Repaired only</label>
      <button id="tokenBtn" title="Set or update CallBrace admin token">Set Token</button>
      <button id="pauseBtn">Pause</button>
      <button id="clearBtn">Clear</button>
    </div>
  </header>

  <main>
    <div class="kpis">
      <div class="kpi"><div class="kpi-label">Total Requests</div><div class="kpi-val" id="kTotal">0</div></div>
      <div class="kpi"><div class="kpi-label">Repaired</div><div class="kpi-val c-cyan" id="kRepaired">0</div></div>
      <div class="kpi"><div class="kpi-label">Clean Passes</div><div class="kpi-val c-green" id="kClean">0</div></div>
      <div class="kpi"><div class="kpi-label">Retry Recoveries</div><div class="kpi-val c-yellow" id="kRetries">0</div></div>
      <div class="kpi"><div class="kpi-label">Upstream Errors</div><div class="kpi-val c-red" id="kErrors">0</div></div>
      <div class="kpi"><div class="kpi-label">Live TPS (avg)</div><div class="kpi-val c-cyan" id="kTps">0.0 tok/s</div></div>
      <div class="kpi"><div class="kpi-label">Est. Cloud Saved</div><div class="kpi-val c-green" id="kSaved">$0.0000</div></div>
      <div class="kpi"><div class="kpi-label">Backends</div><div class="kpi-val" id="kBackends">1</div></div>
    </div>

    <div class="section-title">Ollama VRAM &amp; Context Monitor (/api/ps)</div>
    <div class="rules-bar" id="vramBar"><span class="rule-chip">Checking Ollama VRAM...</span></div>

    <div class="section-title">Repair Rules Fired</div>
    <div class="rules-bar" id="rulesBar"><span class="rule-chip">No rules fired yet</span></div>

    <div class="section-title">Recent Traces (click row to inspect Raw vs Repaired or export sanitized trace)</div>
    <div class="trace-list" id="traceList">
      <div class="empty">Waiting for requests on /v1/chat/completions, /v1/responses, or /v1/messages...</div>
    </div>
  </main>

  <script{nonce_attr}>
    let paused = false;
    const openIds = new Set();

    function esc(s) {{
      return String(s ?? "").replace(/[&<>"']/g, c => ({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}})[c]);
    }}

    let memToken = "";

    function getStoredToken() {{
      try {{
        return sessionStorage.getItem("callbrace_token") || memToken;
      }} catch (_e) {{
        return memToken;
      }}
    }}

    function setStoredToken(tok) {{
      memToken = tok || "";
      try {{
        if (tok) sessionStorage.setItem("callbrace_token", tok);
        else sessionStorage.removeItem("callbrace_token");
      }} catch (_e) {{
        // Private browsing or blocked storage: fall back to in-memory token.
      }}
    }}

    function getAuthHeaders() {{
      const tok = getStoredToken();
      return tok ? {{ "Authorization": "Bearer " + tok }} : {{}};
    }}

    let refreshInFlight = false;
    let refreshSeq = 0;

    async function exportTrace(id, mode, btnEl) {{
      try {{
        const res = await fetch(`/_callbrace/traces/${{encodeURIComponent(id)}}/export`, {{ headers: getAuthHeaders() }});
        if (!res.ok) {{
          if (btnEl) {{
            btnEl.dataset.label = btnEl.dataset.label || btnEl.textContent;
            btnEl.textContent = `Err ${{res.status}}`;
            setTimeout(() => {{ btnEl.textContent = btnEl.dataset.label; }}, 1500);
          }}
          return;
        }}
        const data = await res.json();
        const text = JSON.stringify(data, null, 2);
        if (mode === "copy") {{
          await navigator.clipboard.writeText(text);
          if (btnEl) {{
            btnEl.dataset.label = btnEl.dataset.label || btnEl.textContent;
            btnEl.textContent = "Copied!";
            setTimeout(() => {{ btnEl.textContent = btnEl.dataset.label; }}, 1500);
          }}
        }} else {{
          const blob = new Blob([text], {{ type: "application/json" }});
          const url = URL.createObjectURL(blob);
          const a = document.createElement("a");
          a.href = url;
          a.download = `callbrace_${{id}}_sanitized.json`;
          document.body.appendChild(a);
          a.click();
          a.remove();
          setTimeout(() => URL.revokeObjectURL(url), 1000);
        }}
      }} catch (e) {{
        console.error("Export failed", e);
        if (btnEl) {{
          btnEl.dataset.label = btnEl.dataset.label || btnEl.textContent;
          btnEl.textContent = mode === "copy" ? "Copy failed" : "Export failed";
          setTimeout(() => {{ btnEl.textContent = btnEl.dataset.label; }}, 1500);
        }}
      }}
    }}

    async function refresh(force = false) {{
      if ((paused || document.hidden) && !force) return;
      if (refreshInFlight && !force) return;
      const mySeq = ++refreshSeq;
      refreshInFlight = true;
      try {{
        const model = document.getElementById("modelFilter").value.trim();
        const repairedOnly = document.getElementById("repairedOnly").checked;
        const qs = new URLSearchParams({{ limit: "50" }});
        if (model) qs.set("model", model);
        if (repairedOnly) qs.set("repaired_only", "true");

        const authHeaders = getAuthHeaders();
        const authOpts = Object.keys(authHeaders).length ? {{ headers: authHeaders }} : {{}};
        const [statsRes, tracesRes, routesRes, vramRes] = await Promise.all([
          fetch("/_callbrace/stats", authOpts),
          fetch("/_callbrace/traces?" + qs.toString(), authOpts),
          fetch("/_callbrace/routes", authOpts),
          fetch("/_callbrace/vram", authOpts).catch(() => null),
        ]);
        if (mySeq !== refreshSeq) return;
        if (statsRes.status === 401 || tracesRes.status === 401 || routesRes.status === 401 || (vramRes && vramRes.status === 401)) {{
          document.getElementById("statusBadge").textContent = "AUTH REQUIRED";
          document.getElementById("tokenBtn").style.borderColor = "var(--yellow)";
          return;
        }}
        if (!statsRes.ok || !tracesRes.ok || !routesRes.ok) {{
          document.getElementById("statusBadge").textContent = "ERROR";
          return;
        }}
        document.getElementById("statusBadge").textContent = paused ? "PAUSED" : "LIVE";
        document.getElementById("tokenBtn").style.borderColor = "";
        const stats = await statsRes.json();
        const traces = await tracesRes.json();
        const routes = await routesRes.json();
        const vram = vramRes && vramRes.ok ? await vramRes.json() : null;
        if (mySeq !== refreshSeq) return;

        document.getElementById("kTotal").textContent = stats.total_requests ?? 0;
        document.getElementById("kRepaired").textContent = stats.repaired_requests ?? 0;
        document.getElementById("kClean").textContent = stats.clean_passes ?? 0;
        document.getElementById("kRetries").textContent = stats.retry_recoveries ?? 0;
        document.getElementById("kErrors").textContent = stats.upstream_errors ?? 0;
        const rawTps = Number(stats.last_tps) > 0 ? Number(stats.last_tps) : Number(stats.avg_tps || 0);
        const tps = rawTps.toFixed(1);
        document.getElementById("kTps").textContent = `${{tps}} tok/s`;
        const saved = Number(stats.estimated_cloud_usd_saved ?? 0).toFixed(4);
        document.getElementById("kSaved").textContent = `$${{saved}}`;
        const backendCount = Object.keys(routes.backends || {{}}).length || 1;
        document.getElementById("kBackends").textContent = backendCount;

        const vramBar = document.getElementById("vramBar");
        if (vramBar) {{
          if (!vram) {{
            vramBar.innerHTML = '<span class="rule-chip">VRAM status unavailable</span>';
          }} else {{
            const vModels = vram.models || [];
            if (!vram.available) {{
              vramBar.innerHTML = `<span class="rule-chip">Ollama /api/ps unavailable (${{esc(vram.error || "non-Ollama backend")}})</span>`;
            }} else if (!vModels.length) {{
              vramBar.innerHTML = '<span class="rule-chip">Ollama online — no models currently loaded in VRAM</span>';
            }} else {{
              const chips = vModels.map(m => {{
                const offBadge = m.cpu_offload_pct > 0
                  ? `<span class="badge badge-warn">CPU offload ${{Number(m.cpu_offload_pct).toFixed(1)}}%</span>`
                  : `<span class="badge badge-ok">100% VRAM</span>`;
                const ctxBadge = m.context_length
                  ? `<span class="badge${{m.context_length <= 4096 ? ' badge-warn' : ''}}">ctx ${{Number(m.context_length)}}</span>`
                  : "";
                return `<div class="rule-chip">${{esc(m.name)}} <span>${{Number(m.size_vram_gb || 0).toFixed(2)}}/${{Number(m.size_gb || 0).toFixed(2)}} GB</span> ${{offBadge}} ${{ctxBadge}}</div>`;
              }});
              vramBar.innerHTML = chips.join("");
            }}
          }}
        }}

        const rules = stats.rules_applied || {{}};
        const ruleKeys = Object.keys(rules);
        document.getElementById("rulesBar").innerHTML = ruleKeys.length
          ? ruleKeys.map(k => `<div class="rule-chip">${{esc(k)}}<span>${{Number(rules[k] || 0)}}</span></div>`).join("")
          : '<span class="rule-chip">No rules fired yet</span>';

        const list = document.getElementById("traceList");
        if (!traces.traces || !traces.traces.length) {{
          list.innerHTML = '<div class="empty">No matching traces yet.</div>';
          return;
        }}
        list.innerHTML = traces.traces.map(t => {{
          const isOpen = openIds.has(t.id) ? " open" : "";
          const rulesHtml = (t.rules && t.rules.length)
            ? t.rules.map(r => `<span class="badge">${{esc(r)}}</span>`).join(" ")
            : '<span class="muted">clean pass</span>';
          const tokPrefix = t.prompt_tokens_estimated ? "~" : "";
          const tokBadge = t.prompt_tokens
            ? `<span class="badge${{t.context_warning ? ' badge-warn' : ''}}">${{tokPrefix}}${{Number(t.prompt_tokens || 0)}} tok</span>`
            : "";
          let kvBadge = "";
          if (t.prefix_cache_status === "hit") {{
            kvBadge = `<span class="badge badge-ok" title="Prefix cache stable">KV: HIT</span>`;
          }} else if (t.prefix_cache_status === "miss") {{
            kvBadge = `<span class="badge badge-warn" title="${{esc(t.prefix_cache_diff || 'Prefix changed')}}">KV: MISS</span>`;
          }} else if (t.prefix_cache_status === "cold") {{
            kvBadge = `<span class="badge badge-muted">KV: COLD</span>`;
          }}
          const loopBadge = t.loop_warning
            ? `<span class="badge badge-err">LOOP</span>`
            : "";
          const loopBanner = t.loop_warning
            ? `<div class="loop-banner">⛔ ${{esc(t.loop_warning)}}</div>`
            : "";
          const kvBanner = t.prefix_cache_diff
            ? `<div class="ctx-banner">⚡ Prefix Cache Miss: ${{esc(t.prefix_cache_diff)}}</div>`
            : "";
          const warnHtml = t.context_warning
            ? `<div class="ctx-banner">⚠ ${{esc(t.context_warning)}}</div>`
            : "";
          return `
            <div class="trace-card${{isOpen}}" data-id="${{esc(t.id)}}">
              <div class="trace-head" data-action="toggle" data-id="${{esc(t.id)}}">
                <div class="trace-meta">
                  <span class="pill pill-${{esc(t.outcome)}}">${{esc(t.outcome)}}</span>
                  <strong>${{esc(t.model)}}</strong>
                  <span class="muted">via ${{esc(t.backend)}}</span>
                  <span class="muted">HTTP ${{Number(t.status_code || 0)}}</span>
                  <span class="muted">${{Number(t.latency_ms || 0)}}ms</span>
                  ${{tokBadge}}
                  ${{kvBadge}}
                  ${{loopBadge}}
                </div>
                <div class="trace-meta">
                  <span>${{esc(t.time_str)}}</span>
                  <span class="muted">${{esc(t.id)}}</span>
                </div>
              </div>
              <div class="trace-body">
                ${{loopBanner}}
                ${{kvBanner}}
                ${{warnHtml}}
                <div class="trace-toolbar">
                  <div>${{rulesHtml}}</div>
                  <div class="btn-group">
                    <button class="btn-sm" data-action="export" data-mode="copy" data-id="${{esc(t.id)}}">Copy Sanitized Trace</button>
                    <button class="btn-sm" data-action="export" data-mode="download" data-id="${{esc(t.id)}}">Download JSON</button>
                  </div>
                </div>
                <div class="diff-grid">
                  <div class="diff-pane">
                    <h4>Raw Upstream Output</h4>
                    <pre>${{esc(t.raw_preview || "(identical / streaming passthrough)")}}</pre>
                  </div>
                  <div class="diff-pane">
                    <h4>Repaired Agent Output</h4>
                    <pre>${{esc(t.repaired_preview || "(none)")}}</pre>
                  </div>
                </div>
              </div>
            </div>
          `;
        }}).join("");
      }} catch (e) {{
        if (mySeq === refreshSeq) {{
          document.getElementById("statusBadge").textContent = "OFFLINE";
        }}
      }} finally {{
        if (mySeq === refreshSeq) {{
          refreshInFlight = false;
        }}
      }}
    }}

    function toggleCard(id) {{
      if (openIds.has(id)) openIds.delete(id); else openIds.add(id);
      for (const el of document.querySelectorAll(".trace-card")) {{
        if (el.dataset.id === id) {{
          el.classList.toggle("open");
          break;
        }}
      }}
    }}

    document.getElementById("traceList").addEventListener("click", (ev) => {{
      const exportBtn = ev.target.closest("[data-action='export']");
      if (exportBtn) {{
        ev.stopPropagation();
        exportTrace(exportBtn.dataset.id || "", exportBtn.dataset.mode || "download", exportBtn);
        return;
      }}
      const head = ev.target.closest("[data-action='toggle']");
      if (head) {{
        toggleCard(head.dataset.id || "");
      }}
    }});

    document.getElementById("tokenBtn").onclick = () => {{
      const entered = window.prompt("Enter CallBrace admin token (stored in sessionStorage for this tab only; leave blank to clear):", "");
      if (entered !== null) {{
        setStoredToken(entered.trim());
        refresh(true);
      }}
    }};
    document.getElementById("pauseBtn").onclick = () => {{
      paused = !paused;
      document.getElementById("pauseBtn").textContent = paused ? "Resume" : "Pause";
      document.getElementById("statusBadge").textContent = paused ? "PAUSED" : "LIVE";
      if (!paused) refresh();
    }};
    document.getElementById("clearBtn").onclick = async () => {{
      if (!confirm("Clear all recorded traces from memory?")) return;
      try {{
        const delRes = await fetch("/_callbrace/traces", {{ method: "DELETE", headers: getAuthHeaders() }});
        if (delRes.status === 401) {{
          document.getElementById("statusBadge").textContent = "AUTH REQUIRED";
          document.getElementById("tokenBtn").style.borderColor = "var(--yellow)";
          return;
        }}
        if (!delRes.ok) {{
          document.getElementById("statusBadge").textContent = "ERROR";
          return;
        }}
        openIds.clear();
        refresh(true);
      }} catch (err) {{
        document.getElementById("statusBadge").textContent = "ERROR";
      }}
    }};
    document.getElementById("modelFilter").oninput = () => refresh(true);
    document.getElementById("repairedOnly").onchange = () => refresh(true);

    document.addEventListener("visibilitychange", () => {{
      if (!document.hidden && !paused) refresh();
    }});
    refresh();
    setInterval(() => refresh(false), 2000);
  </script>
</body>
</html>
"""
