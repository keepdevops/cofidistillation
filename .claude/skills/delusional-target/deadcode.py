"""Find modules in data/compute/ui that nothing imports or mentions (static, ~2 s). Run from the repo root.
False positives: modules loaded by name through a registry (the UI tabs in ui/tab_registry.py) and legacy shims.
Always grep a candidate name before deleting it."""
import ast, pathlib, re, collections
root = pathlib.Path(".")
SKIP = {".pixi", ".git", "runs", "airgap_bundle", "__pycache__", "lean", "node_modules"}
mods = {}  # dotted -> path
for pkg in ("data", "compute", "ui"):
    base = root / pkg / "src"
    for p in base.rglob("*.py"):
        if "__pycache__" in p.parts: continue
        parts = list(p.relative_to(base).with_suffix("").parts)
        if parts[-1] == "__init__": parts = parts[:-1]
        mods[".".join(parts)] = p
refs = collections.defaultdict(set)   # referenced dotted name -> referrers
def add(name, who): refs[name].add(who)
def pkg_of(name, is_pkg):
    parts = name.split("."); return parts if is_pkg else parts[:-1]
for name, p in mods.items():
    tree = ast.parse(p.read_text())
    is_pkg = p.name == "__init__.py"
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names: add(a.name, name)
        elif isinstance(n, ast.ImportFrom):
            if n.level:
                base = pkg_of(name, is_pkg)
                base = base[: len(base) - (n.level - 1)] if n.level > 1 else base
                mod = ".".join(base + ([n.module] if n.module else []))
            else: mod = n.module or ""
            if mod: add(mod, name)
            for a in n.names: add(f"{mod}.{a.name}" if mod else a.name, name)
# everything else: tests, scripts, shell, toml, json, md, Dockerfile -> any dotted `distill.x.y` mention counts
text_refs = set()
pat = re.compile(r"distill(?:\.[A-Za-z_]\w*)+")
for f in root.rglob("*"):
    if not f.is_file() or any(s in f.parts for s in SKIP): continue
    if f.suffix not in (".py", ".sh", ".toml", ".json", ".yml", ".yaml", ".md", ".cfg", ".txt") and f.name not in ("Dockerfile", "Makefile"): continue
    if f.suffix == ".py" and any(x in f.parts for x in ("src",)) and f.parts[0] in ("data", "compute", "ui"): continue
    try: t = f.read_text(errors="ignore")
    except Exception: continue
    for m in pat.findall(t): text_refs.add(m)
    # tests/scripts also import via AST (covered by regex on 'from distill.x import y')
    for m in re.finditer(r"from\s+(distill(?:\.\w+)*)\s+import\s+\(?([\w, \n]+)", t):
        for nm in re.split(r"[,\s]+", m.group(2)):
            if nm: text_refs.add(f"{m.group(1)}.{nm}")
def used(name):
    cands = {name}
    short = name.split(".")[-1]
    for r in list(refs) + list(text_refs):
        if r == name or r.startswith(name + "."): 
            return True
    return False
# a package __init__ re-exporting / legacy shims: "distill.X" shims map to deep modules; count a module used if referenced by the shim name too
unref = []
for name, p in sorted(mods.items()):
    if name.endswith("__main__") or name == "": continue
    cand = [name, "distill." + name if not name.startswith("distill") else name]
    ok = False
    for c in cand:
        for r in list(refs) + list(text_refs):
            if (r == c or r.startswith(c + ".")) and not (r in refs and refs[r] == {name}):
                ok = True; break
        if ok: break
    if not ok:
        unref.append((len(p.read_text().splitlines()), name, str(p)))
unref.sort(reverse=True)
print(len(unref), "modules with no importer/reference anywhere,", sum(l for l,_,_ in unref), "LOC of", sum(len(p.read_text().splitlines()) for p in mods.values()))
for l, n, p in unref[:40]: print(f"{l:5d}  {n}")
