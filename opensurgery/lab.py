"""A numerical subset of Python. Source is parsed as data and never executed by Python."""

import ast
import json
import operator
import os
import subprocess
import sys
import threading
from pathlib import Path

SLOTS = threading.BoundedSemaphore(1)
HELP = (
    ' You can also return {"python":"W = tensor(\'name\')\\ntopk(norm(W, axis=0), 8)", '
    '"purpose":"why this test matters"}. Each turn uses a private read-only numerical notebook. '
    "Use Python assignments and a final numeric expression (up to 256 numbers). Earlier variables "
    "persist in this notebook. Whole floating tensors, indexing, slices, lists of integer indices, "
    ".T, .shape, + - * / @, abs, sqrt, mean, sum, std, norm, min, max (optional axis), dot, "
    "cosine of two vectors, topk(vector,k) returning descending indices, svd(matrix) returning "
    "(U,S,Vt) for up to 4M values, and tuple unpacking are available. No imports, code execution, "
    "loops or I/O. Keep workspace under 1 GiB. Check an alternative explanation before editing."
)


def cell(request, history, catalog, files):
    source, purpose = request.get("python"), request.get("purpose")
    if not isinstance(source, str) or not 1 <= len(source) <= 3000:
        raise ValueError("Use 1 to 3000 characters of numerical Python")
    if not isinstance(purpose, str) or not purpose.strip() or len(purpose) > 500:
        raise ValueError("Supply a brief purpose for this calculation")
    cells = [c["python"] for c in history if "python" in c and "result" in c]
    if len(cells) >= 8:
        raise ValueError("Conclude this experiment using the existing notebook")
    inventory = {
        n: str(Path(files[d["file"]]).resolve())
        for n, d in catalog.items()
        if d.get("file") in files
    }
    record = dict(python=source, purpose=purpose)
    # Spawn a fresh interpreter, with no inherited credentials, handles or user site.
    # Only the trusted parser below can address the supplied checkpoint inventory.
    with SLOTS:
        try:
            worker = subprocess.run(
                [sys.executable, "-I", "-B", str(Path(__file__).resolve())],
                input=json.dumps(dict(cells=cells + [source], inventory=inventory)),
                cwd=os.path.dirname(os.path.abspath(__file__)),
                env={
                    "OPENBLAS_NUM_THREADS": "1",
                    "OMP_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                },
                timeout=16,
                text=True,
                capture_output=True,
                check=True,
            )
            return dict(record, **json.loads(worker.stdout))
        except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
            return dict(
                record,
                error="Calculation exceeded worker limits or failed. Try a smaller slice.",
            )


class Kernel:
    def __init__(self, inventory):
        self.inventory = inventory
        self.variables = {}
        self.used = {}
        self.headers = {}

    def tensor(self, name):
        if name not in self.inventory:
            raise ValueError("Choose a tensor from this workspace's inventory")
        if name not in self.used:
            path = self.inventory[name]
            if path not in self.headers:
                self.headers[path] = weights.header(path)
            offset, meta = self.headers[path]
            entry = meta[name]
            matrix = np.memmap(
                path,
                mode="r",
                dtype=weights.DTYPES[entry["dtype"]],
                offset=offset + entry["data_offsets"][0],
                shape=tuple(entry["shape"]),
            )
            self.used[name] = np.asarray(
                matrix, dtype=np.float64 if entry["dtype"] == "F64" else np.float32
            )
        return self.used[name]

    def index(self, node):
        if isinstance(node, ast.Slice):
            return slice(
                *(
                    None if i is None else self.index(i)
                    for i in (node.lower, node.upper, node.step)
                )
            )
        if isinstance(node, ast.Tuple):
            return tuple(self.index(i) for i in node.elts)
        value = self.expression(node)
        if isinstance(value, (int, np.integer)):
            return int(value)
        if (
            isinstance(value, np.ndarray)
            and value.dtype.kind in "iu"
            and value.ndim == 1
        ):
            return value
        raise ValueError("Use integer indices or slices")

    def expression(self, node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            if abs(node.value) <= 1e16:
                return node.value
        if isinstance(node, ast.Name) and node.id in self.variables:
            return self.variables[node.id]
        if isinstance(node, ast.Tuple):
            return tuple(self.expression(n) for n in node.elts)
        if isinstance(node, ast.List):
            array = np.asarray([self.expression(n) for n in node.elts])
            if array.dtype.kind in "iuf":
                return array
        if isinstance(node, ast.Subscript):
            return self.expression(node.value)[self.index(node.slice)]
        if isinstance(node, ast.Attribute) and node.attr in ("T", "shape"):
            array = np.asarray(self.expression(node.value))
            return array.T if node.attr == "T" else array.shape
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return np.negative(self.expression(node.operand))
        if isinstance(node, ast.BinOp):
            op = {
                ast.Add: np.add,
                ast.Sub: np.subtract,
                ast.Mult: np.multiply,
                ast.Div: np.divide,
                ast.MatMult: np.matmul,
            }.get(type(node.op))
            if op:
                return op(self.expression(node.left), self.expression(node.right))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            name = node.func.id
            if (
                name == "tensor"
                and len(node.args) == 1
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
                and not node.keywords
            ):
                return self.tensor(node.args[0].value)
            args = [self.expression(a) for a in node.args]
            reduce = {
                "norm": np.linalg.norm,
                "mean": np.mean,
                "sum": np.sum,
                "std": np.std,
                "min": np.min,
                "max": np.max,
            }
            if name in reduce and 1 <= len(args) + len(node.keywords) <= 2 and args:
                if any(k.arg != "axis" for k in node.keywords):
                    raise ValueError("Only axis is accepted")
                axis = (
                    self.expression(node.keywords[0].value)
                    if node.keywords
                    else (args[1] if len(args) == 2 else None)
                )
                return reduce[name](
                    args[0], axis=None if axis is None else operator.index(axis)
                )
            if node.keywords:
                raise ValueError("Unsupported keyword")
            if name in ("abs", "sqrt") and len(args) == 1:
                return (np.abs if name == "abs" else np.sqrt)(args[0])
            if name == "svd" and len(args) == 1:
                if np.ndim(args[0]) != 2 or np.size(args[0]) > 4_000_000:
                    raise ValueError("SVD requires a matrix up to 4M elements")
                return np.linalg.svd(args[0], full_matrices=False)
            if name == "topk" and len(args) == 2 and np.ndim(args[0]) == 1:
                k = operator.index(args[1])
                if 1 <= k <= min(4096, len(args[0])):
                    return np.argsort(-np.asarray(args[0]), kind="stable")[:k]
            if name in ("dot", "cosine") and len(args) == 2:
                x, y = args
                if name == "dot":
                    return np.dot(x, y)
                if np.ndim(x) == np.ndim(y) == 1:
                    return np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y))
        raise ValueError(
            "Unsupported expression or name. Use only the listed numerical operations"
        )

    def run(self, source):
        tree = ast.parse(source)
        if sum(1 for _ in ast.walk(tree)) > 512:
            raise ValueError("Split this calculation into shorter cells")
        for stmt in tree.body[:-1]:
            if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
                raise ValueError("Use assignments then a final numeric expression")
            target = stmt.targets[0]
            value = self.expression(stmt.value)
            names, values = (
                (target.elts, value)
                if isinstance(target, ast.Tuple)
                else ([target], [value])
            )
            for n, v in zip(names, values, strict=True):
                if not isinstance(n, ast.Name):
                    raise ValueError("Only local variable names can be assigned")
                self.variables[n.id] = v
        if not tree.body or not isinstance(tree.body[-1], ast.Expr):
            raise ValueError("End the cell with a numeric expression")
        return self.expression(tree.body[-1].value)


def output(value, budget):
    budget[1] -= 1
    if budget[1] < 0:
        raise ValueError("Simplify the returned expression")
    if isinstance(value, tuple):
        if len(value) > 256:
            raise ValueError("Return a smaller tuple")
        return [output(item, budget) for item in value]
    array = np.asarray(value)
    budget[0] -= array.size
    if (
        budget[0] < 0
        or not array.size
        or array.ndim > 4
        or max(array.shape, default=0) > 256
    ):
        raise ValueError(
            "Return up to 256 numbers, for example a summary or top-k indices"
        )
    if array.dtype.kind not in "iuf" or not np.isfinite(array).all():
        raise ValueError("Return finite numbers")
    return array.tolist()


if __name__ == "__main__":
    import resource

    resource.setrlimit(resource.RLIMIT_AS, (1200 << 20, 1200 << 20))
    resource.setrlimit(resource.RLIMIT_CPU, (12, 12))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    import numpy as np

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import weights

    np.seterr(over="raise", divide="raise", invalid="raise")
    task = json.load(sys.stdin)
    kernel = Kernel(task["inventory"])
    try:
        for source in task["cells"]:
            result = kernel.run(source)
        print(
            json.dumps(
                dict(result=output(result, [256, 512]), tensors=list(kernel.used)),
                allow_nan=False,
            )
        )
    except (SyntaxError, IndexError, ValueError, TypeError, ArithmeticError) as error:
        print(json.dumps(dict(error=str(error)[:240])))
    except Exception:
        print(
            json.dumps(
                dict(
                    error="Numerical workspace unavailable. Check tensor size and shape."
                )
            )
        )
