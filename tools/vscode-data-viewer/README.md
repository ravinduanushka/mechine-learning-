# ML Data Viewer (VS Code extension for this project)

VS Code can't show binary data files on its own. This small local extension
opens the ones that Data Wrangler doesn't handle:

| File type | Shown as |
|---|---|
| `.xpt` / `.XPT` (NHANES SAS transport, `data/raw/nhanes`) | table with column stats |
| `.sas7bdat` | table with column stats |
| `.joblib`, `.pkl`, `.pickle` (e.g. `models/tuned_pipelines.joblib`) | tree of the saved object: dicts, pipelines, steps, parameters, fitted attributes; a saved DataFrame becomes a table |

The view reloads when the file changes on disk, and the **Refresh** button
reloads it on demand. The filter box searches rows (tables) or keys (trees).

## Install

From the project root, with VS Code's `code` command on PATH:

```
python tools/vscode-data-viewer/install.py
```

Then reload VS Code. Clicking one of the files above opens it in the viewer.
To see a file as raw bytes instead, right-click its tab and pick
**Reopen Editor With... > Text Editor**.

## How it works

`extension.js` registers a read-only custom editor. For each file it runs
`viewer.py` with the project's Python (the `venv` or `.venv` folder in the
workspace, else `python.defaultInterpreterPath`, else `python` on PATH;
override with the `mlDataViewer.pythonPath` setting). `viewer.py` reads the
file with pandas or joblib and prints JSON, which the extension renders.

The project root is put on the import path, so models that reference this
project's own code (`src.pipeline`) load correctly.

Loading a `.joblib` or `.pkl` file runs Python's unpickler, which can execute
code stored in the file. Only open model files that come from this project or
from someone you trust.

Settings:

- `mlDataViewer.pythonPath`: Python to use (empty = automatic, see above).
- `mlDataViewer.maxRows`: most table rows to show (default 1000).
