"use strict";
(function () {
  var ALLOWED = ["card", "table", "diff_view", "status_badge", "action_button",
                 "markdown_text", "metric_row", "form_select"];
  var ROLES = ["frontdoor", "worker_fast", "coder_escalation", "architect_general", "architect_critic"];
  var MAX_FRAME_BYTES = 65536;
  var MAX_DEPTH = 16;
  var FORBIDDEN = /<\s*\/?\s*(script|iframe|svg|object|embed|style|img|link|meta|body|html)\b|javascript\s*:|data\s*:\s*text\/html|vbscript\s*:|\bon[a-z]+\s*=/i;
  var state = { drops: 0, session: newId(), cancel: null, nonce: null, lastPrompt: "", controller: null };

  function newId() {
    var a = new Uint8Array(8);
    crypto.getRandomValues(a);
    return Array.prototype.map.call(a, function (b) { return b.toString(16).padStart(2, "0"); }).join("");
  }
  function $(id) { return document.getElementById(id); }
  function drop(reason) {
    state.drops += 1;
    console.warn("a2ui frame dropped (" + reason + "); total=" + state.drops);
    return null;
  }
  function el(tag, text, cls) {
    var e = document.createElement(tag);
    if (text !== undefined && text !== null) { e.textContent = String(text); }
    if (cls) { e.className = cls; }
    return e;
  }
  function clean(v, depth) {
    if (depth > MAX_DEPTH) { return false; }
    if (typeof v === "string") { return !FORBIDDEN.test(v); }
    if (Array.isArray(v)) { return v.every(function (x) { return clean(x, depth + 1); }); }
    if (v && typeof v === "object") {
      return Object.keys(v).every(function (k) { return !FORBIDDEN.test(k) && clean(v[k], depth + 1); });
    }
    return true;
  }
  function roleName(r) { return ROLES.indexOf(r) >= 0 ? r : "unknown"; }
  function setRole(r) {
    var name = roleName(r);
    var b = $("role-badge");
    b.textContent = name;
    b.className = "badge badge-" + name;
    return name;
  }

  var builders = {
    card: function (n, kids) {
      var p = n.props || {};
      var d = el("details", null, "a2ui-card");
      if (p.collapsed === false) { d.open = true; }
      d.appendChild(el("summary", p.title || "details"));
      kids.forEach(function (k) { d.appendChild(k); });
      return d;
    },
    table: function (n) {
      var p = n.props || {}, t = el("table"), h = el("tr");
      (p.columns || []).forEach(function (c) { h.appendChild(el("th", c)); });
      t.appendChild(h);
      (p.rows || []).forEach(function (r) {
        var tr = el("tr");
        (Array.isArray(r) ? r : []).forEach(function (c) { tr.appendChild(el("td", c)); });
        t.appendChild(tr);
      });
      return t;
    },
    diff_view: function (n) { return el("pre", (n.props || {}).diff || "", "diff"); },
    status_badge: function (n) {
      var p = n.props || {};
      var name = ROLES.indexOf(p.role) >= 0 ? p.role : "unknown";
      return el("span", p.label || name, "badge badge-" + name);
    },
    action_button: function (n) {
      var b = el("button", (n.props || {}).label || "action");
      b.type = "button";
      b.disabled = true; /* actions are host-signed via /v1/ufh/action only */
      return b;
    },
    markdown_text: function (n) { return el("div", (n.props || {}).text || "", "md"); },
    metric_row: function (n) {
      var row = el("div", null, "a2ui-metric");
      ((n.props || {}).metrics || []).forEach(function (m) {
        row.appendChild(el("span", String((m && m.label) || "") + ": " + String((m && m.value) || "")));
      });
      return row;
    },
    form_select: function (n) {
      var p = n.props || {}, s = el("select");
      (p.options || []).forEach(function (o) { s.appendChild(el("option", o)); });
      return s;
    }
  };

  function build(node, depth) {
    if (typeof node === "string") { return document.createTextNode(node); }
    if (!node || typeof node !== "object" || depth > MAX_DEPTH) { return null; }
    if (ALLOWED.indexOf(node.component) < 0) { return null; }
    var kids = [];
    var children = Array.isArray(node.children) ? node.children : [];
    for (var i = 0; i < children.length; i++) {
      var k = build(children[i], depth + 1);
      if (!k) { return null; }
      kids.push(k);
    }
    return builders[node.component](node, kids);
  }

  /* Returns a DOM node or null (frame dropped + counted). */
  function renderFrame(raw) {
    if (typeof raw !== "string" || raw.length > MAX_FRAME_BYTES) { return drop("oversize"); }
    var frame;
    try { frame = JSON.parse(raw); } catch (e) { return drop("parse"); }
    if (!frame || typeof frame !== "object") { return drop("shape"); }
    if (ALLOWED.indexOf(frame.component) < 0) { return drop("component"); }
    if (!clean(frame, 0)) { return drop("forbidden-markup"); }
    var node = build(frame, 0);
    return node || drop("unlisted-child");
  }

  function handleEvent(name, data, out) {
    if (name === "meta") {
      var m = JSON.parse(data);
      state.nonce = m.action_nonce || null;
      setRole(m.role);
      $("status").textContent = "effort=" + m.routing_effort + " terseness=" + m.x_terseness_scale +
        " lora=" + m.thinkingless_lora_active;
    } else if (name === "token") {
      out.appendChild(document.createTextNode(JSON.parse(data).text));
    } else if (name === "a2ui") {
      var node = renderFrame(data);
      if (node) {
        var f = JSON.parse(data);
        if (f.component === "status_badge") { setRole((f.props || {}).role); }
        else { $("a2ui-root").appendChild(node); }
      }
    } else if (name === "cancelled") {
      $("status").textContent = "cancelled";
    } else if (name === "done") {
      $("status").textContent = "done (dropped frames: " + state.drops + ")";
      loadSessions();
    }
  }

  function parseSSE(buf, out) {
    var parts = buf.split("\n\n");
    var rest = parts.pop();
    parts.forEach(function (block) {
      var name = "message", data = [];
      block.split("\n").forEach(function (line) {
        if (line.indexOf("event: ") === 0) { name = line.slice(7); }
        else if (line.indexOf("data: ") === 0) { data.push(line.slice(6)); }
      });
      if (data.length) { handleEvent(name, data.join("\n"), out); }
    });
    return rest;
  }

  async function send(prompt) {
    state.lastPrompt = prompt;
    state.cancel = newId();
    var controller = new AbortController();
    state.controller = controller;
    var user = el("div", "> " + prompt);
    var out = el("div");
    $("transcript").appendChild(user);
    $("transcript").appendChild(out);
    $("a2ui-root").textContent = "";
    var body = {
      prompt: prompt, session_id: state.session, cancel_token: state.cancel,
      routing_effort: $("effort").value, x_terseness_scale: parseFloat($("terseness").value)
    };
    try {
      var resp = await fetch("/v1/ufh/stream", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body), signal: controller.signal
      });
      if (!resp.ok) {
        var detail = (await resp.text().catch(function () { return ""; })).trim();
        if (detail) {
          try {
            var payload = JSON.parse(detail);
            var value = payload?.detail ?? payload;
            detail = typeof value === "string" ? value : JSON.stringify(value);
          } catch (e) {
            // Keep the response text when it is not JSON.
          }
        }
        $("status").textContent = "HTTP " + resp.status + (detail ? ": " + detail : "");
        return;
      }
      var reader = resp.body.getReader(), dec = new TextDecoder(), buf = "";
      for (;;) {
        var r = await reader.read();
        if (r.done) { break; }
        buf = parseSSE(buf + dec.decode(r.value, { stream: true }), out); /* render per frame */
      }
    } catch (e) {
      $("status").textContent = e.name === "AbortError" ? "aborted" : "network error";
    } finally {
      if (state.controller === controller) {
        state.controller = null;
        state.cancel = null;
      }
    }
  }

  async function cancel() {
    if (state.cancel) {
      await fetch("/v1/ufh/cancel", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ cancel_token: state.cancel })
      });
    }
  }

  async function feedback(decision) {
    var n = state.nonce;
    if (!n) { return; }
    var body = Object.assign({ decision: decision }, n);
    var r = await fetch("/v1/ufh/action", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body)
    });
    $("status").textContent = r.ok ? "feedback: " + decision : "feedback rejected (" + r.status + ")";
    if (r.ok) { state.nonce = null; }
  }

  async function loadSessions() {
    var ul = $("session-list");
    ul.textContent = "";
    var r = await fetch("/v1/ufh/sessions");
    if (!r.ok) { return; }
    (await r.json()).sessions.forEach(function (s) {
      var li = el("li");
      var open = el("button", s.title || s.session_id);
      open.type = "button";
      open.addEventListener("click", function () { reload(s.session_id); });
      var del = el("button", "x");
      del.type = "button";
      del.addEventListener("click", async function () {
        await fetch("/v1/ufh/sessions/" + encodeURIComponent(s.session_id), { method: "DELETE" });
        loadSessions();
      });
      li.appendChild(open);
      li.appendChild(del);
      ul.appendChild(li);
    });
  }

  async function reload(id) {
    var r = await fetch("/v1/ufh/sessions/" + encodeURIComponent(id));
    if (!r.ok) { return; }
    var s = await r.json();
    state.session = id;
    $("transcript").textContent = "";
    s.turns.forEach(function (t) {
      $("transcript").appendChild(el("div", "> " + t.prompt));
      $("transcript").appendChild(el("div", t.reply));
    });
  }

  function init() {
    $("composer").addEventListener("submit", function (ev) {
      ev.preventDefault();
      var p = $("prompt").value.trim();
      if (p) { $("prompt").value = ""; send(p); }
    });
    $("cancel").addEventListener("click", function () { cancel(); });
    $("retry").addEventListener("click", function () { if (state.lastPrompt) { send(state.lastPrompt); } });
    $("new-session").addEventListener("click", function () {
      state.session = newId();
      $("transcript").textContent = "";
    });
    $("terseness").addEventListener("input", function () {
      $("terseness-out").textContent = parseFloat($("terseness").value).toFixed(1);
    });
    Array.prototype.forEach.call(document.querySelectorAll("#feedback button"), function (b) {
      b.addEventListener("click", function () { feedback(b.getAttribute("data-decision")); });
    });
    loadSessions();
  }
  document.addEventListener("DOMContentLoaded", init);
})();
