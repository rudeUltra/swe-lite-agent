"""Standalone script: find definitions and usages of a Python name, print JSON.

It runs INSIDE the sandbox (tools/symbols.py sends it over stdin), so it uses only the
standard library and Python 3.6-compatible syntax: SWE-bench repos ship old interpreters.

    python find_symbol_script.py <name> [<directory>]
"""

import ast
import json
import os
import sys

SKIP_DIRS = {"__pycache__", "node_modules", "build", "dist", "venv", "site-packages"}
MAX_RESULTS = 60


def _line(lines, lineno):
    return lines[lineno - 1].strip() if 0 < lineno <= len(lines) else ""


def _definitions(tree, name):
    """def/class anywhere; assignments only at module level ("assign") or class level
    ("attribute", e.g. a dataclass field)."""
    found = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            found.append((node.lineno, "def"))
        elif isinstance(node, ast.ClassDef) and node.name == name:
            found.append((node.lineno, "class"))
    scopes = [(tree.body, "assign")] + [
        (n.body, "attribute") for n in ast.walk(tree) if isinstance(n, ast.ClassDef)
    ]
    for body, kind in scopes:
        for stmt in body:
            targets = []
            if isinstance(stmt, ast.Assign):
                targets = stmt.targets
            elif isinstance(stmt, ast.AnnAssign):
                targets = [stmt.target]
            if any(isinstance(t, ast.Name) and t.id == name for t in targets):
                found.append((stmt.lineno, kind))
    return found


def _usages(tree, name):
    found = set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Name) and node.id == name) or (
            isinstance(node, ast.Attribute) and node.attr == name
        ):
            found.add(node.lineno)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if name in (alias.name.split(".")[-1], alias.asname):
                    found.add(node.lineno)
    return found


def scan(root, name):
    definitions, usages, files = [], [], 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith("."))
        for filename in sorted(filenames):
            if not filename.endswith(".py"):
                continue
            path = os.path.join(dirpath, filename)
            rel = os.path.relpath(path, root)
            try:
                with open(path, encoding="utf-8", errors="replace") as f:
                    source = f.read()
                tree = ast.parse(source)
            except (SyntaxError, ValueError, OSError):
                continue
            files += 1
            lines = source.splitlines()
            def_lines = set()
            for lineno, kind in sorted(_definitions(tree, name)):
                def_lines.add(lineno)
                definitions.append(
                    {"file": rel, "line": lineno, "kind": kind, "text": _line(lines, lineno)}
                )
            for lineno in sorted(_usages(tree, name) - def_lines):
                usages.append({"file": rel, "line": lineno, "text": _line(lines, lineno)})
    return {
        "definitions": definitions[:MAX_RESULTS],
        "usages": usages[:MAX_RESULTS],
        "truncated": len(definitions) > MAX_RESULTS or len(usages) > MAX_RESULTS,
        "total_usages": len(usages),
        "files_scanned": files,
    }


if __name__ == "__main__":
    target = sys.argv[1]
    directory = sys.argv[2] if len(sys.argv) > 2 else "."
    print(json.dumps(scan(directory, target)))
