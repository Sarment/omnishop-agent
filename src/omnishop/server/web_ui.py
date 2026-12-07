"""Zero-CDN single-file Web Chat UI served by OmniShop SSE Gateway (`GET /`)."""

from __future__ import annotations

import html
import json


def render_chat_ui_html(*, default_model_name: str, auth_enabled: bool) -> str:
    """Render a self-contained responsive HTML/CSS/JS streaming chat interface."""
    model_label = html.escape(default_model_name)
    auth_flag_js = json.dumps(bool(auth_enabled))
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>OmniShop Agent Console · {model_label}</title>
  <style>
    :root {{
      --bg: #0b0f17;
      --panel: #121826;
      --panel-2: #182133;
      --border: #26324a;
      --text: #e6edf7;
      --muted: #93a4bf;
      --accent: #4f8cff;
      --accent-soft: rgba(79, 140, 255, 0.14);
      --ok: #22c55e;
      --warn: #f59e0b;
      --err: #ef4444;
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: var(--sans);
      background: radial-gradient(circle at top right, #162238 0%, var(--bg) 55%);
      color: var(--text);
      min-height: 100vh;
      display: flex;
      flex-direction: column;
    }}
    header {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding: 14px 22px;
      background: rgba(18, 24, 38, 0.9);
      border-bottom: 1px solid var(--border);
      backdrop-filter: blur(8px);
    }}
    .brand {{
      display: flex;
      align-items: center;
      gap: 10px;
      font-weight: 700;
      font-size: 16px;
      letter-spacing: 0.2px;
    }}
    .badge {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 3px 10px;
      border-radius: 999px;
      font-size: 12px;
      font-family: var(--mono);
      background: var(--accent-soft);
      color: #8cb7ff;
      border: 1px solid rgba(79, 140, 255, 0.35);
    }}
    .dot {{
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: var(--ok);
    }}
    .controls {{
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
    }}
    input, button {{
      font-family: inherit;
      font-size: 13px;
      border-radius: 8px;
      border: 1px solid var(--border);
    }}
    input {{
      background: var(--panel-2);
      color: var(--text);
      padding: 7px 10px;
      outline: none;
    }}
    input:focus {{
      border-color: var(--accent);
    }}
    button {{
      cursor: pointer;
      padding: 7px 13px;
      background: var(--panel-2);
      color: var(--text);
      transition: border-color 0.15s, background 0.15s;
    }}
    button:hover:not(:disabled) {{
      border-color: var(--accent);
      background: #1e2a42;
    }}
    button.primary {{
      background: var(--accent);
      border-color: var(--accent);
      color: #fff;
      font-weight: 600;
    }}
    button.primary:disabled {{
      opacity: 0.55;
      cursor: not-allowed;
    }}
    main {{
      flex: 1;
      width: 100%;
      max-width: 1120px;
      margin: 0 auto;
      padding: 18px 20px 24px;
      display: grid;
      grid-template-columns: 1fr 310px;
      gap: 16px;
      min-height: 0;
    }}
    @media (max-width: 900px) {{
      main {{ grid-template-columns: 1fr; }}
    }}
    .card {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 14px;
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }}
    .chat-box {{
      min-height: 540px;
      max-height: calc(100vh - 130px);
    }}
    .prompts-bar {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      padding: 12px 16px;
      border-bottom: 1px solid var(--border);
      background: rgba(24, 33, 51, 0.55);
    }}
    .prompt-chip {{
      font-size: 12px;
      padding: 5px 10px;
      border-radius: 999px;
      background: var(--panel-2);
      border: 1px solid var(--border);
      color: #c5d3ea;
    }}
    .messages {{
      flex: 1;
      overflow-y: auto;
      padding: 16px;
      display: flex;
      flex-direction: column;
      gap: 14px;
    }}
    .msg {{
      max-width: 88%;
      padding: 11px 14px;
      border-radius: 12px;
      line-height: 1.55;
      font-size: 14px;
      white-space: pre-wrap;
      word-break: break-word;
    }}
    .msg.user {{
      align-self: flex-end;
      background: linear-gradient(135deg, #2d5ec7, #3e75eb);
      color: #fff;
      border-bottom-right-radius: 4px;
    }}
    .msg.assistant {{
      align-self: flex-start;
      background: var(--panel-2);
      border: 1px solid var(--border);
      border-bottom-left-radius: 4px;
    }}
    .citations {{
      margin-top: 8px;
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
    }}
    .cit {{
      font-family: var(--mono);
      font-size: 11px;
      padding: 2px 7px;
      border-radius: 6px;
      background: rgba(34, 197, 94, 0.12);
      color: #86efac;
      border: 1px solid rgba(34, 197, 94, 0.3);
    }}
    .composer {{
      display: flex;
      gap: 10px;
      padding: 12px 14px;
      border-top: 1px solid var(--border);
      background: rgba(18, 24, 38, 0.96);
    }}
    .composer input {{
      flex: 1;
      padding: 10px 12px;
      font-size: 14px;
    }}
    .side-section {{
      padding: 14px 16px;
      border-bottom: 1px solid var(--border);
    }}
    .side-section:last-child {{
      border-bottom: none;
    }}
    .side-title {{
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.6px;
      color: var(--muted);
      margin-bottom: 10px;
      font-weight: 600;
    }}
    .kv {{
      display: flex;
      justify-content: space-between;
      font-size: 13px;
      margin-bottom: 7px;
      gap: 10px;
    }}
    .kv .k {{ color: var(--muted); }}
    .kv .v {{ font-family: var(--mono); color: var(--text); text-align: right; }}
    .event-log {{
      font-family: var(--mono);
      font-size: 11.5px;
      color: #b3c4df;
      display: flex;
      flex-direction: column;
      gap: 6px;
      max-height: 280px;
      overflow-y: auto;
    }}
    .ev-item {{
      padding: 6px 8px;
      border-radius: 7px;
      background: var(--panel-2);
      border: 1px solid var(--border);
    }}
    .ev-item strong {{
      color: #8cb7ff;
    }}
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <span class="dot"></span>
      <span>OmniShop Agent Infra</span>
      <span class="badge">model: {model_label}</span>
      <span class="badge">SSE /v1/chat/stream</span>
    </div>
    <div class="controls">
      <label style="font-size:12px;color:var(--muted);">Session:</label>
      <input id="sessionId" style="width:135px;font-family:var(--mono);" />
      <button id="newSessionBtn" type="button">New Session</button>
      <input id="tokenInput" type="password" placeholder="Bearer Token" style="width:150px;display:none;" />
    </div>
  </header>

  <main>
    <section class="card chat-box">
      <div class="prompts-bar">
        <button class="prompt-chip" type="button" data-prompt="Find a 65W USB C Laptop Charger in Electronics">Search 65W USB-C charger</button>
        <button class="prompt-chip" type="button" data-prompt="帮我查一下最近订单的售后与退货条件">Check order &amp; after-sales rules</button>
        <button class="prompt-chip" type="button" data-prompt="Compare options with evidence citations and price basis">Evidence &amp; citation check</button>
      </div>
      <div id="messages" class="messages">
        <div class="msg assistant">Ready. Send a shopping, order, or after-sales question to watch SSE tool routing, token streaming, evidence citations, and runtime trace spans live.</div>
      </div>
      <form id="chatForm" class="composer">
        <input id="messageInput" type="text" placeholder="Ask about products, specs, orders, or after-sales policies..." autocomplete="off" />
        <button id="sendBtn" class="primary" type="submit">Send</button>
      </form>
    </section>

    <aside class="card">
      <div class="side-section">
        <div class="side-title">Turn Diagnostics</div>
        <div class="kv"><span class="k">Status</span><span class="v" id="statStatus">idle</span></div>
        <div class="kv"><span class="k">Routed Groups</span><span class="v" id="statRoute">-</span></div>
        <div class="kv"><span class="k">TTFT</span><span class="v" id="statTtft">-</span></div>
        <div class="kv"><span class="k">Total Latency</span><span class="v" id="statTotal">-</span></div>
        <div class="kv"><span class="k">Cached Tokens</span><span class="v" id="statCached">-</span></div>
        <div class="kv"><span class="k">Citations</span><span class="v" id="statCitations">0</span></div>
      </div>
      <div class="side-section" style="flex:1;min-height:0;display:flex;flex-direction:column;">
        <div class="side-title">Live SSE Event Trace</div>
        <div id="eventLog" class="event-log">
          <div class="ev-item">Waiting for turn...</div>
        </div>
      </div>
    </aside>
  </main>

  <script>
    const authEnabled = {auth_flag_js};
    const sessionInput = document.getElementById('sessionId');
    const tokenInput = document.getElementById('tokenInput');
    const messagesEl = document.getElementById('messages');
    const eventLogEl = document.getElementById('eventLog');
    const formEl = document.getElementById('chatForm');
    const inputEl = document.getElementById('messageInput');
    const sendBtn = document.getElementById('sendBtn');

    function newSessionId() {{
      return 'web-' + Math.random().toString(36).slice(2, 10);
    }}
    sessionInput.value = newSessionId();
    if (authEnabled) {{
      tokenInput.style.display = 'inline-block';
    }}

    document.getElementById('newSessionBtn').addEventListener('click', () => {{
      sessionInput.value = newSessionId();
      messagesEl.innerHTML = '<div class="msg assistant">Started a fresh session: ' + sessionInput.value + '</div>';
      eventLogEl.innerHTML = '<div class="ev-item">Session reset.</div>';
    }});

    document.querySelectorAll('.prompt-chip').forEach((btn) => {{
      btn.addEventListener('click', () => {{
        inputEl.value = btn.dataset.prompt || '';
        formEl.requestSubmit();
      }});
    }});

    function appendEvent(name, detail) {{
      const row = document.createElement('div');
      row.className = 'ev-item';
      row.innerHTML = '<strong>' + name + '</strong> ' + detail;
      eventLogEl.appendChild(row);
      eventLogEl.scrollTop = eventLogEl.scrollHeight;
    }}

    function appendMsg(role, text) {{
      const div = document.createElement('div');
      div.className = 'msg ' + role;
      div.textContent = text;
      messagesEl.appendChild(div);
      messagesEl.scrollTop = messagesEl.scrollHeight;
      return div;
    }}

    formEl.addEventListener('submit', async (ev) => {{
      ev.preventDefault();
      const message = inputEl.value.trim();
      if (!message) return;
      inputEl.value = '';
      sendBtn.disabled = true;

      appendMsg('user', message);
      const asstEl = appendMsg('assistant', '...');
      let streamedText = '';
      eventLogEl.innerHTML = '';
      document.getElementById('statStatus').textContent = 'streaming';
      document.getElementById('statRoute').textContent = '-';
      document.getElementById('statTtft').textContent = '-';
      document.getElementById('statTotal').textContent = '-';
      document.getElementById('statCached').textContent = '-';
      document.getElementById('statCitations').textContent = '0';

      const headers = {{ 'Content-Type': 'application/json' }};
      const tok = tokenInput.value.trim();
      if (tok) headers['Authorization'] = 'Bearer ' + tok;

      try {{
        const resp = await fetch('/v1/chat/stream', {{
          method: 'POST',
          headers,
          body: JSON.stringify({{
            message,
            session_id: sessionInput.value.trim() || newSessionId(),
            route_tools: true,
            parallel_tools: true,
          }}),
        }});

        if (!resp.ok || !resp.body) {{
          const errText = await resp.text();
          asstEl.textContent = 'HTTP ' + resp.status + ': ' + errText;
          document.getElementById('statStatus').textContent = 'http_' + resp.status;
          sendBtn.disabled = false;
          return;
        }}

        const reader = resp.body.getReader();
        const decoder = new TextDecoder('utf-8');
        let buffer = '';

        while (true) {{
          const {{ value, done }} = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, {{ stream: true }});
          const frames = buffer.split('\\n\\n');
          buffer = frames.pop() || '';
          for (const frame of frames) {{
            if (!frame.trim()) continue;
            let eventName = 'message';
            let dataLine = '{{}}';
            for (const line of frame.split('\\n')) {{
              if (line.startsWith('event: ')) eventName = line.slice(7).trim();
              else if (line.startsWith('data: ')) dataLine = line.slice(6).trim();
            }}
            let payload = {{}};
            try {{ payload = JSON.parse(dataLine); }} catch (_) {{}}

            if (eventName === 'route') {{
              const groups = (payload.groups || []).join(', ') || 'none';
              document.getElementById('statRoute').textContent = groups;
              appendEvent('route', 'groups=[' + groups + '] conf=' + (payload.confidence ?? '-'));
            }} else if (eventName === 'token') {{
              streamedText += payload.text || '';
              asstEl.textContent = streamedText || '...';
              messagesEl.scrollTop = messagesEl.scrollHeight;
            }} else if (eventName === 'reply') {{
              asstEl.textContent = payload.text || streamedText || '(empty reply)';
              const cits = payload.citations || [];
              document.getElementById('statCitations').textContent = String(cits.length);
              if (cits.length) {{
                const citWrap = document.createElement('div');
                citWrap.className = 'citations';
                for (const c of cits) {{
                  const tag = document.createElement('span');
                  tag.className = 'cit';
                  tag.textContent = c;
                  citWrap.appendChild(tag);
                }}
                asstEl.appendChild(citWrap);
              }}
              appendEvent('reply', 'status=' + (payload.status || '-') + ' citations=' + cits.length);
            }} else if (eventName === 'trace') {{
              if (payload.llm_ttft_ms != null) document.getElementById('statTtft').textContent = payload.llm_ttft_ms + ' ms';
              if (payload.turn_total_ms != null) document.getElementById('statTotal').textContent = payload.turn_total_ms + ' ms';
              if (payload.cached_input_tokens != null) document.getElementById('statCached').textContent = String(payload.cached_input_tokens);
              appendEvent('trace', 'total=' + (payload.turn_total_ms ?? '-') + 'ms spans=' + (payload.span_count ?? '-'));
            }} else if (eventName === 'done') {{
              document.getElementById('statStatus').textContent = payload.status || 'done';
              appendEvent('done', 'req=' + (payload.request_id || '').slice(0, 8));
            }} else if (eventName === 'error') {{
              document.getElementById('statStatus').textContent = 'error';
              appendEvent('error', JSON.stringify(payload));
            }}
          }}
        }}
      }} catch (err) {{
        asstEl.textContent = 'Request failed: ' + String(err);
        document.getElementById('statStatus').textContent = 'error';
      }} finally {{
        sendBtn.disabled = false;
      }}
    }});
  </script>
</body>
</html>
"""
