// The dashboard's machine switch, beside the language and history menus: machines.json (build_site.py) names
// the machines of benchmarks/targets.yaml and each section's results on them. A section index shows the chosen
// machine's rows; a group page switches to the same group on another machine, else to that machine's index.
(function () {
  var script = document.currentScript, root = document.documentElement, open = null;
  var siteRoot = script ? new URL(".", script.src).href : "";
  var KEY = "aklr-machine";
  var STYLE = [
    ".mx{display:inline-flex;flex:none}",
    ".mx-btn{display:inline-flex;align-items:center;gap:6px;border:1px solid var(--edge,#2b3d5c);border-radius:999px;background:none;color:var(--muted,#8a97ad);font:inherit;font-size:12px;line-height:1.4;padding:4px 12px;cursor:pointer;white-space:nowrap}",
    ".mx-btn:hover,.mx-btn[aria-expanded=true]{color:var(--fg,#e6edf7);border-color:var(--cyan,#22d3ee)}",
    ".mx-btn b{color:var(--fg,#e6edf7);font-weight:600}",
    ".mx-btn svg{width:13px;height:13px;flex:none}",
    ".mx-bar{display:flex;flex:none;align-items:center;gap:8px}",
    ".mx-menu{position:fixed;z-index:1000;min-width:290px;max-width:calc(100vw - 16px);margin:0;padding:6px;list-style:none;background:var(--panel,#0e1525);border:1px solid var(--edge,#2b3d5c);border-radius:12px;box-shadow:0 14px 36px #000a;text-align:left}",
    ".mx-item{display:flex;align-items:baseline;justify-content:space-between;gap:14px;padding:7px 10px;border-radius:8px;color:var(--fg,#e6edf7);font-size:12px;white-space:nowrap}",
    ".mx-item:hover,.mx-item:focus{background:#ffffff0f;text-decoration:none;outline:none}",
    ".mx-item[aria-current=page]{background:#22d3ee1a;color:var(--cyan,#22d3ee)}",
    ".mx-item small{color:var(--muted,#8a97ad);font:11px \"JetBrains Mono\",ui-monospace,SFMono-Regular,Menlo,monospace}",
    ".mx-tag{margin-left:6px;padding:0 6px;border-radius:999px;background:#94a3b822;color:var(--muted,#8a97ad);font-size:10px;font-weight:700}",
    ".mx-empty{margin:0 0 28px;padding:18px 22px;color:var(--muted,#8a97ad)}",
    "html[data-lang=zh] [data-mx-lang=en],html:not([data-lang=zh]) [data-mx-lang=zh]{display:none}"
  ].join("");

  function both(en, zh) {
    return '<span data-mx-lang="en">' + en + '</span><span data-mx-lang="zh">' + zh + "</span>";
  }
  function lang() { return root.dataset.lang === "zh" ? "zh" : "en"; }
  function withLang(url) { return url + (url.indexOf("?") < 0 ? "?" : "&") + "lang=" + lang(); }
  function targetOf(href) {
    var match = /\/targets\/([^/]+)\//.exec(href || "");
    return match ? match[1] : null;
  }
  function sectionOf(base) {
    var parts = new URL(base, location.href).pathname.split("/").filter(Boolean);
    var at = parts.indexOf("history");
    return at > 0 ? parts[at - 1] : parts[parts.length - 1];
  }
  function chosen(data) {
    var known = data.machines.map(function (m) { return m.target; }), asked = null, saved = null;
    try { asked = new URLSearchParams(location.search).get("machine"); } catch (e) {}
    try { saved = localStorage.getItem(KEY); } catch (e) {}
    return known.indexOf(asked) >= 0 ? asked : known.indexOf(saved) >= 0 ? saved : data.default;
  }
  function remember(target) {
    try { localStorage.setItem(KEY, target); } catch (e) {}
    try {
      var url = new URL(location.href);
      url.searchParams.set("machine", target);
      history.replaceState(null, "", url);
    } catch (e) {}
  }

  // Index pages: rows link to models/<id>/targets/<machine>/...; keep the chosen machine's rows.
  function filter(target, name) {
    var shown = 0;
    document.querySelectorAll("tbody[data-machine]").forEach(function (body) {
      body.hidden = body.dataset.machine !== target;
      if (!body.hidden) shown += body.rows.length;
    });
    document.querySelectorAll(".page, body").forEach(function (page) {
      if (page.tagName === "BODY" && document.querySelector(".page")) return;
      var rows = 0, total = 0;
      page.querySelectorAll("table").forEach(function (table) {
        var own = 0, mine = 0;
        table.querySelectorAll("tbody tr").forEach(function (row) {
          var link = row.querySelector('a[href*="/targets/"]');
          if (!link) return;
          own += 1;
          row.hidden = targetOf(link.getAttribute("href")) !== target;
          if (!row.hidden) mine += 1;
        });
        if (!own) return;
        total += own;
        rows += mine;
        var box = table.closest(".card, .panel") || table, head = box.previousElementSibling;
        box.hidden = !mine;
        if (head && /^H[23]$/.test(head.tagName)) head.hidden = !mine;
      });
      var note = page.querySelector(".mx-empty");
      if (total && !rows) {
        if (!note) {
          note = document.createElement("div");
          note.className = "card mx-empty";
          var first = page.querySelector("main .card, main .panel, main h2, .panel");
          first.parentNode.insertBefore(note, first);
        }
        note.innerHTML = both(name + " has no results in this section yet.", name + " 在本栏目还没有结果。");
        note.hidden = false;
      } else if (note) {
        note.hidden = true;
      }
    });
  }

  function close() {
    if (!open) return;
    open.menu.remove();
    open.button.setAttribute("aria-expanded", "false");
    open = null;
  }
  function show(button, menu) {
    document.body.appendChild(menu);
    var box = button.getBoundingClientRect(), width = menu.offsetWidth;
    menu.style.left = Math.max(8, Math.min(box.right - width, innerWidth - width - 8)) + "px";
    menu.style.top = box.bottom + 6 + "px";
    button.setAttribute("aria-expanded", "true");
    open = { button: button, menu: menu };
    var current = menu.querySelector("[aria-current]") || menu.querySelector("a");
    if (current) current.focus();
  }
  // Group pages keep the model and framework; a machine without that page opens its section index.
  function go(machine, here, base, page) {
    remember(machine.target);
    if (!page || !here) { location.reload(); return; }
    var index = base + "index.html?machine=" + machine.target;
    var target = base + page.replace("/targets/" + here + "/", "/targets/" + machine.target + "/");
    fetch(target, { method: "HEAD" })
      .then(function (response) { location.href = withLang(response.ok ? target : index); })
      .catch(function () { location.href = withLang(index); });
  }
  function menuOf(data, current, results, here, base, page) {
    var menu = document.createElement("div");
    menu.className = "mx-menu";
    menu.setAttribute("role", "menu");
    data.machines.forEach(function (machine) {
      var item = document.createElement("a"), run = results && results[machine.target];
      item.className = "mx-item";
      item.setAttribute("role", "menuitem");
      item.href = "?machine=" + machine.target;
      if (machine.target === current) item.setAttribute("aria-current", "page");
      item.innerHTML = "<span>" + machine.name + (results && !run ? '<span class="mx-tag">' + both("No results", "暂无结果") + "</span>" : "") +
        "</span><small>" + machine.arch + " · " + machine.runner + "</small>";
      item.addEventListener("click", function (event) {
        event.preventDefault();
        close();
        if (machine.target !== current) go(machine, here, base, page);
      });
      menu.appendChild(item);
    });
    return menu;
  }
  function widget(data, current, results, here, base, page) {
    var wrap = document.createElement("span"), button = document.createElement("button");
    var name = data.machines.filter(function (m) { return m.target === current; })[0].name;
    wrap.className = "mx";
    button.type = "button";
    button.className = "mx-btn";
    button.setAttribute("aria-haspopup", "menu");
    button.setAttribute("aria-expanded", "false");
    button.title = "Machine / 机器";
    button.innerHTML = '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" aria-hidden="true"><rect x="2" y="2.5" width="12" height="4.5" rx="1.2"/><rect x="2" y="9" width="12" height="4.5" rx="1.2"/><path d="M4.5 4.75h.01M4.5 11.25h.01"/></svg>' +
      both("Machine", "机器") + " · <b>" + name + '</b><span aria-hidden="true">▾</span>';
    button.addEventListener("click", function (event) {
      event.stopPropagation();
      var mine = open && open.button === button;
      close();
      if (!mine) show(button, menuOf(data, current, results, here, base, page));
    });
    wrap.appendChild(button);
    return wrap;
  }
  function place(make) {
    var bars = document.querySelectorAll(".hx-bar");
    if (bars.length) {
      bars.forEach(function (bar) { bar.insertBefore(make(), bar.firstChild); });
      return;
    }
    document.querySelectorAll(".lang-switch, .lang").forEach(function (languages) {
      var bar = document.createElement("div");
      bar.className = "mx-bar";
      languages.parentNode.insertBefore(bar, languages);
      bar.appendChild(make());
      bar.appendChild(languages);
    });
  }
  function start() {
    var style = document.createElement("style");
    style.textContent = STYLE;
    document.head.appendChild(style);
    fetch(siteRoot + "machines.json")
      .then(function (response) { return response.ok ? response.json() : null; })
      .catch(function () { return null; })
      .then(function (data) {
        if (!data || !data.machines || !data.machines.length) return;
        var info = (document.querySelector("script[data-history-section]") || {}).dataset || {};
        var base = info.historySection, page = info.historyPage || "";
        var here = targetOf("/" + page), current = here || chosen(data);
        var results = base != null ? (data.sections || {})[sectionOf(base || "./")] : null;
        var name = data.machines.filter(function (m) { return m.target === current; })[0].name;
        if (!here) filter(current, name);
        place(function () { return widget(data, current, results, here, base || "", page); });
      });
  }
  document.addEventListener("click", function (event) {
    if (open && !open.menu.contains(event.target)) close();
  });
  document.addEventListener("keydown", function (event) {
    if (event.key === "Escape" && open) { var button = open.button; close(); button.focus(); }
  });
  addEventListener("resize", close);
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
})();
