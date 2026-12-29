"""Restricted code sandbox: AST allowlist, timeout via subprocess."""
import ast, subprocess, sys, tempfile, os
BANNED={"os","sys","subprocess","socket","open","eval","exec","__import__","importlib","pathlib","shutil"}
def check(code):
    tree=ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node,(ast.Import,ast.ImportFrom)):
            names=[a.name.split(".")[0] for a in getattr(node,"names",[])]
            mod=(getattr(node,"module","") or "").split(".")[0]
            if any(n in BANNED for n in names) or mod in BANNED:
                raise PermissionError("banned import")
        if isinstance(node,ast.Name) and node.id in BANNED:
            raise PermissionError(f"banned name {node.id}")
    return True
def run(code, timeout=5):
    check(code)
    with tempfile.NamedTemporaryFile("w",suffix=".py",delete=False) as f:
        f.write(code); path=f.name
    try:
        out=subprocess.run([sys.executable,"-I",path],capture_output=True,text=True,timeout=timeout,
                           env={"PATH":os.environ.get("PATH","")})
        return {"stdout":out.stdout,"stderr":out.stderr,"code":out.returncode}
    finally:
        os.unlink(path)
