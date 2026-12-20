"""Static call graph of the shadow daemons, for the read-only safety proof.

``build_graph`` parses (never imports) every ``sports.*`` module transitively imported by the shadow
entry modules, including function-local imports, and returns a call graph whose nodes are functions
(``module:Qual.name``) plus one ``module:<module>`` node per module for its top-level code.

Edges over-approximate every call the interpreter could make:

* a node references a name ``n`` (a call, an attribute access or a bare reference, e.g. a callback
  passed to ``pool.submit``) -> an edge to every function or method in the closure whose short name is
  ``n`` (dynamic dispatch is resolved by name, so it cannot be missed);
* a referenced class name -> an edge to every method of that class (constructors, ``__call__`` and other
  dunders run implicitly);
* a scope -> every function defined in it under a decorator that could call it at definition time.

Every module node is an entry (importing a module runs its top level), plus the declared daemon entry
points. Sinks are the syntactic forms an order placement needs: an HTTP mutation (``.post / .put /
.patch / .delete``), ``.request`` / ``urlopen`` with a method that is not a literal GET / HEAD, a raw
``.send``, any callable whose name looks like an order API (``create_order``, ``batch_cancel_orders``,
``amend_order`` ...), an order / portfolio endpoint path in a call argument, and constructs that defeat
static analysis (the builtins ``exec`` / ``eval`` / ``compile`` / ``__import__``, ``import_module``, a
call of ``getattr`` with a non-literal name). The only allowed non-literal ``request`` / ``send`` sites are the two overrides of
``client.ReadOnlySession``; ``guard_is_first`` checks that both run ``refusal_reason`` and raise before
forwarding.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src"

SHADOW_ENTRY_MODULES = ("sports.shadow.l2daemon", "sports.shadow.daemon", "sports.shadow.__main__",
                        "sports.shadow.compa_daemon", "sports.shadow.scorecard")
SHADOW_ENTRY_FUNCTIONS = ("sports.shadow.l2daemon:main", "sports.shadow.daemon:run", "sports.shadow.compa_daemon:main",
                          "sports.shadow.scorecard:main")

HTTP_MUTATORS = frozenset({"post", "put", "patch", "delete"})
RAW_SENDS = frozenset({"send", "sendall", "send_json", "send_str", "send_bytes", "sendto"})
ORDER_NAME_RE = re.compile(r"(?i)(create|place|submit|amend|decrease|cancel|batch)_?\w*_?orders?(_group)?s?$")
ORDER_PATH_RE = re.compile(r"(?i)(/portfolio|/orders?\b|/order/|/batched|/order_groups|/amend|/decrease|/rfqs|/quotes)")
DYNAMIC_BUILTINS = frozenset({"exec", "eval", "compile", "__import__"})  # only as bare builtins (re.compile is fine)
DYNAMIC_ANY = frozenset({"import_module"})
PLAIN_DECORATORS = frozenset({"property", "staticmethod", "classmethod", "setter", "cached_property", "abstractmethod",
                              "model_validator", "field_validator"})
READ_METHODS = frozenset({"GET", "HEAD"})
GUARDED_CHOKEPOINTS = ("sports.shadow.client:ReadOnlySession.request", "sports.shadow.client:ReadOnlySession.send")


@dataclass
class Graph:
    modules: dict[str, ast.Module]
    nodes: list[str]
    edges: set[tuple[str, str]]
    entries: set[str]
    sinks: dict[str, list[str]] = field(default_factory=dict)  # node -> reasons

    def reachable(self) -> set[str]:
        seen, todo = set(self.entries), list(self.entries)
        adj: dict[str, list[str]] = {}
        for a, b in self.edges:
            adj.setdefault(a, []).append(b)
        while todo:
            n = todo.pop()
            for m in adj.get(n, ()):
                if m not in seen:
                    seen.add(m)
                    todo.append(m)
        return seen

    def path_to(self, target: str) -> list[str] | None:
        prev: dict[str, str | None] = {e: None for e in self.entries}
        todo = list(self.entries)
        adj: dict[str, list[str]] = {}
        for a, b in self.edges:
            adj.setdefault(a, []).append(b)
        while todo:
            n = todo.pop(0)
            if n == target:
                out = [n]
                while prev[out[-1]] is not None:
                    out.append(prev[out[-1]])
                return out[::-1]
            for m in adj.get(n, ()):
                if m not in prev:
                    prev[m] = n
                    todo.append(m)
        return None


def module_file(mod: str) -> Path | None:
    base = SRC.joinpath(*mod.split("."))
    if base.with_suffix(".py").is_file():
        return base.with_suffix(".py")
    if (base / "__init__.py").is_file():
        return base / "__init__.py"
    return None


def _is_package(mod: str) -> bool:
    return (SRC.joinpath(*mod.split(".")) / "__init__.py").is_file()


def _imports(mod: str, tree: ast.Module) -> set[str]:
    out: set[str] = set()
    pkg = mod if _is_package(mod) else mod.rsplit(".", 1)[0]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] == "sports":
                    parts = a.name.split(".")
                    out.update(".".join(parts[: i + 1]) for i in range(len(parts)))
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = pkg.split(".")
                base = base[: len(base) - (node.level - 1)]
                target = ".".join(base + ([node.module] if node.module else []))
            else:
                target = node.module or ""
            if target.split(".")[0] != "sports":
                continue
            parts = target.split(".")
            out.update(".".join(parts[: i + 1]) for i in range(len(parts)))
            for a in node.names:  # ``from pkg import submodule``
                if module_file(f"{target}.{a.name}") is not None:
                    out.add(f"{target}.{a.name}")
    return {m for m in out if module_file(m) is not None}


def import_closure(roots=SHADOW_ENTRY_MODULES, overrides: dict[str, str] | None = None) -> dict[str, ast.Module]:
    overrides = overrides or {}
    mods: dict[str, ast.Module] = {}
    todo = list(roots)
    while todo:
        m = todo.pop()
        if m in mods:
            continue
        f = module_file(m)
        if f is None:
            raise FileNotFoundError(m)
        src = overrides.get(m, f.read_text())
        mods[m] = ast.parse(src, filename=str(f))
        todo.extend(_imports(m, mods[m]) - set(mods))
    return mods


class _Collector(ast.NodeVisitor):
    """Splits a module into function nodes; records names referenced and sink reasons per node."""

    def __init__(self, mod: str):
        self.mod = mod
        self.stack: list[str] = []  # qualname parts
        self.kind: list[str] = []  # "class" | "func"
        self.cur = f"{mod}:<module>"
        self.funcs: dict[str, str] = {}  # node -> short name
        self.class_methods: dict[str, list[str]] = {}  # class short name -> method nodes
        self.refs: dict[str, set[str]] = {self.cur: set()}
        self.nested: dict[str, list[str]] = {}
        self.sinks: dict[str, list[str]] = {}

    # ---- structure
    def _func(self, node):
        q = ".".join(self.stack + [node.name])
        nid = f"{self.mod}:{q}"
        self.funcs[nid] = node.name
        if self.kind and self.kind[-1] == "class":
            self.class_methods.setdefault(self.stack[-1], []).append(nid)
        # defining a function does not run it; only a decorator could call it at definition time
        decos = [d.func if isinstance(d, ast.Call) else d for d in node.decorator_list]
        names = {x.attr if isinstance(x, ast.Attribute) else getattr(x, "id", None) for x in decos}
        if not names <= PLAIN_DECORATORS:
            self.nested.setdefault(self.cur, []).append(nid)
        for d in node.decorator_list:
            self.visit(d)
        for d in node.args.defaults + node.args.kw_defaults:
            if d is not None:
                self.visit(d)
        self.stack.append(node.name)
        self.kind.append("func")
        prev, self.cur = self.cur, nid
        self.refs.setdefault(nid, set())
        for s in node.body:
            self.visit(s)
        self.cur = prev
        self.stack.pop()
        self.kind.pop()

    visit_FunctionDef = _func
    visit_AsyncFunctionDef = _func

    def visit_ClassDef(self, node):
        for b in node.bases + node.decorator_list:
            self.visit(b)
        self.stack.append(node.name)
        self.kind.append("class")
        for s in node.body:
            self.visit(s)
        self.stack.pop()
        self.kind.pop()

    # ---- references
    def visit_Name(self, node):
        self.refs[self.cur].add(node.id)

    def visit_Attribute(self, node):
        self.refs[self.cur].add(node.attr)
        self.generic_visit(node)

    def _sink(self, why: str):
        self.sinks.setdefault(self.cur, []).append(why)

    def visit_Call(self, node):
        fn = node.func
        name = fn.attr if isinstance(fn, ast.Attribute) else fn.id if isinstance(fn, ast.Name) else None
        if name in HTTP_MUTATORS and isinstance(fn, ast.Attribute):
            self._sink(f"HTTP mutation .{name}() at line {node.lineno}")
        if name is not None and ORDER_NAME_RE.search(name):
            self._sink(f"order API call {name}() at line {node.lineno}")
        if name in ("request", "urlopen"):
            meth = node.args[0] if node.args else next((k.value for k in node.keywords if k.arg == "method"), None)
            literal = isinstance(meth, ast.Constant) and isinstance(meth.value, str)
            if not (literal and meth.value.upper() in READ_METHODS):
                self._sink(f"{name}() with non-read or non-literal method at line {node.lineno}")
        if name in RAW_SENDS and isinstance(fn, ast.Attribute):
            self._sink(f"raw .{name}() at line {node.lineno}")
        if (name in DYNAMIC_BUILTINS and isinstance(fn, ast.Name)) or name in DYNAMIC_ANY:
            self._sink(f"dynamic code construct {name}() at line {node.lineno}")
        if isinstance(fn, ast.Call) and isinstance(fn.func, ast.Name) and fn.func.id == "getattr":
            if len(fn.args) < 2 or not isinstance(fn.args[1], ast.Constant):
                self._sink(f"call through getattr with a non-literal name at line {node.lineno}")
        for a in list(node.args) + [k.value for k in node.keywords]:
            for sub in ast.walk(a):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and ORDER_PATH_RE.search(sub.value):
                    self._sink(f"order / account endpoint literal {sub.value!r} in a call at line {node.lineno}")
        self.generic_visit(node)


def guard_is_first(tree: ast.Module, cls: str, meth: str) -> bool:
    """``meth`` of ``cls`` starts with ``why = refusal_reason(...)`` then ``if why: raise ...``."""
    for c in ast.walk(tree):
        if isinstance(c, ast.ClassDef) and c.name == cls:
            for f in c.body:
                if isinstance(f, ast.FunctionDef) and f.name == meth:
                    body = [s for s in f.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))]
                    i = next((k for k, s in enumerate(body) if isinstance(s, ast.Assign) and isinstance(s.value, ast.Call)
                              and getattr(s.value.func, "id", None) == "refusal_reason"), None)
                    if i is None or i + 1 >= len(body):
                        return False
                    nxt = body[i + 1]
                    if not (isinstance(nxt, ast.If) and isinstance(nxt.test, ast.Name)
                            and nxt.test.id == body[i].targets[0].id and isinstance(nxt.body[0], ast.Raise)):
                        return False
                    # nothing before the guard may perform I/O: only assignments without network calls
                    pre = body[:i]
                    return all(isinstance(s, (ast.Assign, ast.Expr)) and not _has_io(s) for s in pre)
    return False


def _has_io(stmt: ast.stmt) -> bool:
    for n in ast.walk(stmt):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in (
                HTTP_MUTATORS | RAW_SENDS | {"request", "urlopen"}):
            return True
    return False


def build_graph(overrides: dict[str, str] | None = None, extra_entries: tuple[str, ...] = (),
                roots: tuple[str, ...] = SHADOW_ENTRY_MODULES) -> Graph:
    mods = import_closure(roots, overrides=overrides)
    cols = {}
    for m, tree in mods.items():
        c = _Collector(m)
        for s in tree.body:
            c.visit(s)
        cols[m] = c
    by_name: dict[str, list[str]] = {}
    class_methods: dict[str, list[str]] = {}
    nodes: list[str] = []
    for c in cols.values():
        nodes.append(f"{c.mod}:<module>")
        for nid, short in c.funcs.items():
            nodes.append(nid)
            by_name.setdefault(short, []).append(nid)
        for k, v in c.class_methods.items():
            class_methods.setdefault(k, []).extend(v)
    edges: set[tuple[str, str]] = set()
    sinks: dict[str, list[str]] = {}
    for c in cols.values():
        for src, names in c.refs.items():
            for n in names:
                for dst in by_name.get(n, ()):
                    edges.add((src, dst))
                for dst in class_methods.get(n, ()):
                    edges.add((src, dst))
        for src, kids in c.nested.items():
            for k in kids:
                edges.add((src, k))
        for nid, why in c.sinks.items():
            if nid in GUARDED_CHOKEPOINTS:
                cls, meth = nid.split(":", 1)[1].split(".")
                if guard_is_first(mods[c.mod], cls, meth):
                    continue  # forwards only after refusal_reason(...) returned None (proven separately)
            sinks[nid] = why
    entries = {f"{m}:<module>" for m in mods} | {e for e in SHADOW_ENTRY_FUNCTIONS + extra_entries if e in nodes}
    return Graph(mods, nodes, edges, entries, sinks)
