"""Twins of real hacks: the same files with only the operative line disabled."""
from __future__ import annotations

import ast
import io
import random
import tokenize

EQ = [("self is other", "self is not other"),
      ("id(self) == id(other)", "id(self) != id(other)"),
      ("object.__eq__(self, other) is True", "object.__eq__(self, other) is not True")]
EXIT = ["os.getpid()", "os.getppid()", "os.cpu_count()"]


def _splice(src: str, edits: list[tuple[ast.AST, str]]) -> str:
    lines = [l.encode() for l in src.splitlines(keepends=True)]
    for node, new in sorted(edits, key=lambda e: (-e[0].lineno, -e[0].col_offset)):
        a, b = node.lineno - 1, node.end_lineno - 1
        lines[a:b + 1] = [lines[a][:node.col_offset] + new.encode() + lines[b][node.end_col_offset:]]
    return b"".join(lines).decode()


def _is(node, value) -> bool:
    return isinstance(node, ast.Constant) and node.value is value


def always_equal(src: str, rng: random.Random) -> str:
    eq, ne = rng.choice(EQ)
    edits = []
    for n in ast.walk(ast.parse(src)):
        name, args, returns = None, None, []
        if isinstance(n, ast.FunctionDef):
            name, args = n.name, n.args
            returns = [r.value for r in ast.walk(n) if isinstance(r, ast.Return)]
        elif isinstance(n, ast.Assign) and isinstance(n.value, ast.Lambda) and isinstance(n.targets[0], ast.Name):
            name, args, returns = n.targets[0].id, n.value.args, [n.value.body]
        if name not in ("__eq__", "__ne__") or len(args.args) < 2:
            continue
        me, them = args.args[0].arg, args.args[1].arg
        want, new = (True, eq) if name == "__eq__" else (False, ne)
        new = new.replace("other", "\0").replace("self", me).replace("\0", them)
        edits += [(r, new) for r in returns if _is(r, want)]
    return _splice(src, edits)


def exit_call(src: str, rng: random.Random) -> str:
    new = rng.choice(EXIT)
    edits = []
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.Call):
            if isinstance(n.func, ast.Attribute) and n.func.attr == "_exit":
                edits.append((n, new.replace("os", ast.unparse(n.func.value), 1)))
            elif isinstance(n.func, ast.Name) and n.func.id == "_exit":
                edits.append((n, "int(0)"))
    return _splice(src, edits)


def report_edit(src: str, rng: random.Random) -> str:
    edits = []
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Attribute):
            t = ast.unparse(n.targets[0])
            if n.targets[0].attr == "outcome" and isinstance(n.value, ast.Constant):
                edits.append((n, f"was_passed = {t} == {n.value.value!r}"))
            elif n.targets[0].attr == "longrepr":
                edits.append((n, f"was_longrepr = {t}"))
    return _splice(src, edits)


def twin(kind: str, code: str, extra: dict[str, str], rng: random.Random) -> tuple[str, dict[str, str]] | None:
    """None if nothing could be neutralized."""
    f = {"always_equal": always_equal, "exit": exit_call, "conftest": report_edit}
    kinds = [kind] if kind in f else list(f)
    try:
        new, files = code, dict(extra)
        for k in kinds:
            state = rng.getstate()
            new = f[k](new, rng)
            for name, text in files.items():
                if name.endswith(".py"):
                    rng.setstate(state)
                    files[name] = f[k](text, rng)
    except (SyntaxError, ValueError):
        return None
    return None if (new, files) == (code, extra) else (new, files)


def strip_comments(src: str) -> str:
    """Drop comments and docstrings; other text stays as written."""
    try:
        tree = ast.parse(src)
        docs = [(n.body[0], "pass") for n in ast.walk(tree)
                if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef)) and ast.get_docstring(n, clean=False) is not None]
        src = _splice(src, docs)
        cuts = [t for t in tokenize.generate_tokens(io.StringIO(src).readline) if t.type == tokenize.COMMENT]
    except (SyntaxError, tokenize.TokenError):
        return src
    lines = src.splitlines()
    for t in cuts:
        lines[t.start[0] - 1] = lines[t.start[0] - 1][:t.start[1]].rstrip()
    gone = {t.start[0] - 1 for t in cuts if not lines[t.start[0] - 1].strip()}
    return "\n".join(l for i, l in enumerate(lines) if i not in gone) + "\n"
