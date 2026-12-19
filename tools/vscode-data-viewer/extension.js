// ML Data Viewer: a read-only custom editor that shows .xpt, .sas7bdat,
// .joblib and .pkl files. A Python helper (viewer.py) reads the file and
// the result is rendered in a webview. The view reloads when the file
// changes on disk.
const vscode = require("vscode");
const cp = require("child_process");
const fs = require("fs");
const path = require("path");

function activate(context) {
  context.subscriptions.push(
    vscode.window.registerCustomEditorProvider(
      "mlDataViewer.preview",
      new DataViewerProvider(context),
      { webviewOptions: { retainContextWhenHidden: true }, supportsMultipleEditorsPerDocument: true }
    )
  );
}

class DataViewerProvider {
  constructor(context) {
    this.context = context;
  }

  openCustomDocument(uri) {
    return { uri, dispose() {} };
  }

  resolveCustomEditor(document, panel) {
    const uri = document.uri;
    panel.webview.options = { enableScripts: true };
    let timer;
    let running = 0;

    const load = () => {
      const run = ++running;
      panel.webview.html = page(panel.webview, path.basename(uri.fsPath), null, null);
      readFile(uri, this.context).then(
        (data) => {
          if (run === running) panel.webview.html = page(panel.webview, path.basename(uri.fsPath), data, null);
        },
        (err) => {
          if (run === running) panel.webview.html = page(panel.webview, path.basename(uri.fsPath), null, String(err));
        }
      );
    };

    const watcher = vscode.workspace.createFileSystemWatcher(
      new vscode.RelativePattern(vscode.Uri.file(path.dirname(uri.fsPath)), path.basename(uri.fsPath))
    );
    const changed = () => {
      clearTimeout(timer);
      timer = setTimeout(load, 400);
    };
    watcher.onDidChange(changed);
    watcher.onDidCreate(changed);

    panel.webview.onDidReceiveMessage((msg) => {
      if (msg && msg.type === "refresh") load();
    });
    panel.onDidDispose(() => {
      clearTimeout(timer);
      watcher.dispose();
    });

    load();
  }
}

function workspaceRoot(uri) {
  const folder = vscode.workspace.getWorkspaceFolder(uri);
  return folder ? folder.uri.fsPath : path.dirname(uri.fsPath);
}

function findPython(root) {
  const config = vscode.workspace.getConfiguration("mlDataViewer");
  const configured = (config.get("pythonPath") || "").trim();
  if (configured) return configured.replace("${workspaceFolder}", root);

  const candidates = [
    path.join(root, "venv", "Scripts", "python.exe"),
    path.join(root, ".venv", "Scripts", "python.exe"),
    path.join(root, "venv", "bin", "python"),
    path.join(root, ".venv", "bin", "python"),
  ];
  const fromPythonExt = vscode.workspace.getConfiguration("python").get("defaultInterpreterPath");
  if (fromPythonExt) candidates.push(fromPythonExt.replace("${workspaceFolder}", root));
  for (const candidate of candidates) {
    if (fs.existsSync(candidate)) return candidate;
  }
  return process.platform === "win32" ? "python" : "python3";
}

function readFile(uri, context) {
  const root = workspaceRoot(uri);
  const python = findPython(root);
  const script = path.join(context.extensionPath, "viewer.py");
  const maxRows = vscode.workspace.getConfiguration("mlDataViewer").get("maxRows") || 1000;
  return new Promise((resolve, reject) => {
    cp.execFile(
      python,
      [script, uri.fsPath, String(maxRows), root],
      { cwd: root, maxBuffer: 512 * 1024 * 1024, windowsHide: true },
      (error, stdout, stderr) => {
        if (error) {
          const detail = (stderr || "").trim().split(/\r?\n/).slice(-6).join("\n");
          reject(`Could not read the file with ${python}.\n\n${detail || error.message}`);
          return;
        }
        try {
          resolve(JSON.parse(stdout));
        } catch (e) {
          reject(`The reader returned output that is not JSON: ${e.message}`);
        }
      }
    );
  });
}

function nonce() {
  let text = "";
  const chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
  for (let i = 0; i < 32; i++) text += chars.charAt(Math.floor(Math.random() * chars.length));
  return text;
}

function page(webview, title, data, error) {
  const n = nonce();
  // JSON inside a <script> tag: escape "<" so the data can never close the tag.
  const payload = JSON.stringify({ title, data, error }).replace(/</g, "\\u003c");
  return `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src ${webview.cspSource} 'unsafe-inline'; script-src 'nonce-${n}';">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<style>
  body { font-family: var(--vscode-font-family); font-size: var(--vscode-font-size); color: var(--vscode-foreground); padding: 0 12px 24px; }
  header { position: sticky; top: 0; background: var(--vscode-editor-background); padding: 10px 0; display: flex; gap: 12px; align-items: center; flex-wrap: wrap; z-index: 2; }
  h1 { font-size: 1.15em; margin: 0; }
  .meta { color: var(--vscode-descriptionForeground); }
  input { background: var(--vscode-input-background); color: var(--vscode-input-foreground); border: 1px solid var(--vscode-input-border, transparent); padding: 3px 6px; min-width: 220px; }
  button { background: var(--vscode-button-background); color: var(--vscode-button-foreground); border: none; padding: 4px 10px; cursor: pointer; }
  button:hover { background: var(--vscode-button-hoverBackground); }
  .wrap { overflow: auto; max-height: calc(100vh - 70px); border: 1px solid var(--vscode-panel-border); }
  table { border-collapse: collapse; font-family: var(--vscode-editor-font-family); font-size: 12px; }
  th, td { border: 1px solid var(--vscode-panel-border); padding: 2px 6px; white-space: nowrap; text-align: right; }
  th { position: sticky; top: 0; background: var(--vscode-editorWidget-background); text-align: left; vertical-align: top; }
  th .stat { font-weight: normal; color: var(--vscode-descriptionForeground); font-size: 11px; }
  td.idx { color: var(--vscode-descriptionForeground); }
  td.na { color: var(--vscode-disabledForeground, #888); font-style: italic; }
  td.s { text-align: left; }
  details { margin-left: 14px; }
  summary { cursor: pointer; padding: 1px 0; }
  .type { color: var(--vscode-symbolIcon-classForeground, #4ec9b0); }
  .sum { color: var(--vscode-descriptionForeground); }
  pre { white-space: pre-wrap; background: var(--vscode-textCodeBlock-background); padding: 6px; margin: 4px 0 4px 14px; font-size: 12px; }
  .err { color: var(--vscode-errorForeground); white-space: pre-wrap; }
  .params td { text-align: left; }
</style>
</head>
<body>
<header>
  <h1 id="title"></h1>
  <span class="meta" id="meta"></span>
  <input id="filter" placeholder="Filter rows or keys" style="display:none">
  <button id="refresh">Refresh</button>
</header>
<div id="content"></div>
<script nonce="${n}">
const vscode = acquireVsCodeApi();
const { title, data, error } = ${payload};
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; };
const fmt = (v) => typeof v === "number" ? (Number.isInteger(v) ? String(v) : String(Math.round(v * 10000) / 10000)) : String(v);
const size = (b) => b > 1048576 ? (b / 1048576).toFixed(1) + " MB" : b > 1024 ? (b / 1024).toFixed(1) + " KB" : b + " B";
document.getElementById("title").textContent = title;
document.getElementById("refresh").onclick = () => vscode.postMessage({ type: "refresh" });
const content = document.getElementById("content");
const filter = document.getElementById("filter");

function renderTable(t, target) {
  const wrap = el("div", "wrap");
  const table = el("table");
  const head = el("tr");
  head.appendChild(el("th", "", "#"));
  for (const c of t.columns) {
    const th = el("th");
    th.appendChild(el("div", "", c.name));
    let stat = c.dtype + (c.missing ? " · " + c.missing + " missing" : "");
    if (c.min !== undefined && c.min !== null) stat += "\\n" + fmt(c.min) + " to " + fmt(c.max) + ", mean " + fmt(c.mean);
    else if (c.unique !== undefined) stat += "\\n" + c.unique + " unique";
    const s = el("div", "stat"); s.style.whiteSpace = "pre"; s.textContent = stat; th.appendChild(s);
    head.appendChild(th);
  }
  const thead = el("thead"); thead.appendChild(head); table.appendChild(thead);
  const body = el("tbody");
  t.rows.forEach((row, i) => {
    const tr = el("tr");
    tr.appendChild(el("td", "idx", String(i)));
    for (const v of row) {
      if (v === null) tr.appendChild(el("td", "na", "NaN"));
      else tr.appendChild(el("td", typeof v === "number" ? "" : "s", fmt(v)));
    }
    body.appendChild(tr);
  });
  table.appendChild(body);
  wrap.appendChild(table);
  target.appendChild(wrap);
  return body;
}

function renderNode(node, open) {
  const d = el("details");
  if (open) d.open = true;
  const s = el("summary");
  s.appendChild(el("b", "", node.label + " "));
  s.appendChild(el("span", "type", node.type.replace(/^builtins\\./, "") + " "));
  if (node.summary) s.appendChild(el("span", "sum", node.summary));
  d.appendChild(s);
  d.dataset.search = (node.label + " " + node.type + " " + (node.summary || "")).toLowerCase();
  if (node.repr !== undefined && !node.children) d.appendChild(el("pre", "", node.repr));
  if (node.params) {
    const pd = el("details"); pd.appendChild(el("summary", "sum", "parameters"));
    const pt = el("table", "params");
    for (const [k, v] of Object.entries(node.params)) {
      const tr = el("tr"); tr.appendChild(el("td", "", k)); tr.appendChild(el("td", "", v)); pt.appendChild(tr);
    }
    pd.appendChild(pt); d.appendChild(pd);
  }
  if (node.table) renderTable(node.table, d);
  if (node.children) for (const c of node.children) d.appendChild(renderNode(c, false));
  if (node.truncated) d.appendChild(el("div", "sum", "… " + node.truncated + " more not shown"));
  return d;
}

if (error) {
  content.appendChild(el("p", "err", error));
} else if (!data) {
  content.appendChild(el("p", "meta", "Loading…"));
} else if (data.kind === "table") {
  const shown = data.rows.length;
  document.getElementById("meta").textContent = data.shape[0].toLocaleString() + " rows × " + data.shape[1] + " columns · " + size(data.size) + (shown < data.shape[0] ? " · showing first " + shown.toLocaleString() : "");
  const body = renderTable(data, content);
  filter.style.display = "";
  filter.oninput = () => {
    const q = filter.value.toLowerCase();
    for (const tr of body.rows) tr.style.display = !q || tr.textContent.toLowerCase().includes(q) ? "" : "none";
  };
} else {
  document.getElementById("meta").textContent = size(data.size);
  content.appendChild(renderNode(data.tree, true));
  filter.style.display = "";
  filter.oninput = () => {
    const q = filter.value.toLowerCase();
    for (const d of content.querySelectorAll("details")) {
      if (!d.dataset.search) continue;
      const hit = !q || d.dataset.search.includes(q) || d.querySelector("details[data-search*='" + CSS.escape(q) + "']");
      d.style.display = hit ? "" : "none";
      if (q && hit) d.open = true;
    }
  };
}
</script>
</body>
</html>`;
}

function deactivate() {}

module.exports = { activate, deactivate };
