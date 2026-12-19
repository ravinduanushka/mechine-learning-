"""Read a data or model file and print a JSON summary for the ML Data Viewer extension.

Usage: python viewer.py <path> <max_rows> [workspace_root]

The workspace root goes on sys.path so pickled objects that reference the
project's own modules (for example src.pipeline) can be loaded.
"""
import json
import math
import sys
from pathlib import Path

MAX_CHILDREN = 200
MAX_DEPTH = 6
MAX_REPR = 4000


def cell(value):
    """Make one table cell JSON safe."""
    if value is None:
        return None
    if isinstance(value, float):
        return None if math.isnan(value) else value
    if isinstance(value, (int, str, bool)):
        return value
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    try:
        import numpy as np

        if isinstance(value, np.generic):
            return cell(value.item())
    except ImportError:
        pass
    return str(value)


def table(df, max_rows):
    import pandas as pd

    df = df.copy()
    if not isinstance(df.index, pd.RangeIndex):
        df = df.reset_index()
    df.columns = [str(c) for c in df.columns]
    shown = df.head(max_rows)
    columns = []
    for name in df.columns:
        col = df[name]
        info = {
            "name": name,
            "dtype": str(col.dtype),
            "missing": int(col.isna().sum()),
        }
        if pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_bool_dtype(col):
            desc = col.describe()
            info["min"] = cell(desc.get("min"))
            info["max"] = cell(desc.get("max"))
            info["mean"] = cell(desc.get("mean"))
        else:
            info["unique"] = int(col.nunique(dropna=True))
        columns.append(info)
    rows = [[cell(v) for v in row] for row in shown.itertuples(index=False, name=None)]
    return {
        "kind": "table",
        "shape": [int(df.shape[0]), int(df.shape[1])],
        "columns": columns,
        "rows": rows,
    }


def short_repr(obj):
    try:
        text = repr(obj)
    except Exception as exc:  # repr of user objects can fail
        text = f"<repr failed: {exc}>"
    if len(text) > MAX_REPR:
        text = text[:MAX_REPR] + " ..."
    return text


def tree(obj, label="root", depth=0):
    """Describe any Python object as a nested tree."""
    node = {"label": str(label), "type": type(obj).__module__ + "." + type(obj).__qualname__}
    try:
        import pandas as pd

        if isinstance(obj, pd.DataFrame):
            node["summary"] = f"DataFrame {obj.shape[0]} rows x {obj.shape[1]} columns"
            node["table"] = table(obj, 50)
            return node
        if isinstance(obj, pd.Series):
            node["summary"] = f"Series {len(obj)} values, dtype {obj.dtype}"
            node["table"] = table(obj.to_frame(), 50)
            return node
    except ImportError:
        pass
    try:
        import numpy as np

        if isinstance(obj, np.ndarray):
            node["summary"] = f"ndarray shape {obj.shape}, dtype {obj.dtype}"
            node["repr"] = short_repr(obj)
            return node
    except ImportError:
        pass

    if depth >= MAX_DEPTH:
        node["repr"] = short_repr(obj)
        return node

    children = None
    if isinstance(obj, dict):
        node["summary"] = f"dict with {len(obj)} keys"
        children = list(obj.items())
    elif isinstance(obj, (list, tuple, set, frozenset)):
        node["summary"] = f"{type(obj).__name__} with {len(obj)} items"
        children = list(enumerate(obj))
    elif hasattr(obj, "steps") and isinstance(getattr(obj, "steps"), list):
        # scikit-learn Pipeline
        node["summary"] = f"Pipeline with {len(obj.steps)} steps"
        node["repr"] = short_repr(obj)
        children = [(name, step) for name, step in obj.steps]
    elif hasattr(obj, "get_params") and callable(obj.get_params):
        # scikit-learn estimator
        node["repr"] = short_repr(obj)
        try:
            params = obj.get_params(deep=False)
            node["params"] = {k: short_repr(v) for k, v in params.items()}
        except Exception:
            pass
        fitted = {k: v for k, v in vars(obj).items() if k.endswith("_") and not k.startswith("_")}
        if fitted:
            children = list(fitted.items())
            node["summary"] = f"{len(fitted)} fitted attributes"
    else:
        node["repr"] = short_repr(obj)

    if children is not None:
        node["children"] = [tree(v, k, depth + 1) for k, v in children[:MAX_CHILDREN]]
        if len(children) > MAX_CHILDREN:
            node["truncated"] = len(children) - MAX_CHILDREN
    return node


def main():
    path = Path(sys.argv[1])
    max_rows = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    root = sys.argv[3] if len(sys.argv) > 3 else str(Path.cwd())
    if root not in sys.path:
        sys.path.insert(0, root)
    suffix = path.suffix.lower()
    result = {"path": str(path), "size": path.stat().st_size}

    if suffix in (".xpt", ".sas7bdat"):
        import pandas as pd

        fmt = "xport" if suffix == ".xpt" else "sas7bdat"
        df = pd.read_sas(path, format=fmt)
        for name in df.columns:
            if df[name].dtype == object:
                df[name] = df[name].map(lambda v: v.decode("latin-1") if isinstance(v, bytes) else v)
        result.update(table(df, max_rows))
    elif suffix in (".joblib", ".pkl", ".pickle"):
        if suffix == ".joblib":
            import joblib

            obj = joblib.load(path)
        else:
            import pandas as pd

            obj = pd.read_pickle(path)
        try:
            import pandas as pd

            if isinstance(obj, pd.DataFrame):
                result.update(table(obj, max_rows))
                print(json.dumps(result, allow_nan=False))
                return
        except ImportError:
            pass
        result["kind"] = "tree"
        result["tree"] = tree(obj)
    else:
        raise SystemExit(f"Unsupported file type: {suffix}")

    print(json.dumps(result, allow_nan=False, default=str))


if __name__ == "__main__":
    main()
