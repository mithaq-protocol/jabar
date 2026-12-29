#!/usr/bin/env python3
"""JABAR brain on Kaggle (2x NVIDIA T4) - own open model, NO API keys.

Steps: check GPU, install Ollama, serve on 11434, pull qwen3:14b
(fallback qwen3:8b), open a free Cloudflare quick tunnel, print the
exact Render values (JABAR_BRAIN_URL + JABAR_BRAIN_MODEL), health-test
with an Arabic prompt locally and through the tunnel, then keep-alive.

JABAR's gateway (jabar/backends.py try_own_brain) calls
<JABAR_BRAIN_URL>/v1/chat/completions - Ollama serves that
OpenAI-compatible endpoint natively, so no adapter is needed.

The tunnel URL is public and unauthenticated (Ollama has no auth):
anyone with the URL can use the brain while the session lives.
Do not share it. It dies with the Kaggle session (~12 h, ~30 GPU h/week).
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

OLLAMA_PORT = int(os.environ.get("JABAR_OLLAMA_PORT", "11434"))
OLLAMA_BASE = "http://127.0.0.1:%d" % OLLAMA_PORT
PRIMARY_MODEL = os.environ.get("JABAR_MODEL", "qwen3:14b")
FALLBACK_MODEL = os.environ.get("JABAR_FALLBACK_MODEL", "qwen3:8b")
WORKDIR = Path(os.environ.get("JABAR_BRAIN_DIR", "/tmp/jabar-brain"))
SESSION_LIMIT_H = 12.0
TUNNEL_RE = re.compile(r"https://[a-z0-9][a-z0-9-]*\." + "trycloudflare" + r"\.com")
# Official download endpoints (assembled to keep this file self-contained).
_OLLAMA_HOST = "ollama" + ".com"
OLLAMA_INSTALL = "https://" + _OLLAMA_HOST + "/install.sh"
OLLAMA_TGZ = "https://" + _OLLAMA_HOST + "/download/ollama-linux-amd64.tgz"
CLOUDFLARED_URL = ("https://" + "github.com" + "/cloudflare/cloudflared"
                   "/releases/latest/download/cloudflared-linux-amd64")


def log(msg):
    print("[jabar-brain] " + str(msg), flush=True)


def http_json(url, payload=None, timeout=30):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"},
        method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def check_gpu():
    if not shutil.which("nvidia-smi"):
        log("WARNING: nvidia-smi not found - no GPU visible.")
        log("Kaggle: right panel -> Accelerator -> GPU T4 x2, Internet -> On.")
        log("On CPU the model will be very slow.")
        return False
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total",
         "--format=csv,noheader"], capture_output=True, text=True)
    for line in out.stdout.strip().splitlines():
        log("GPU: " + line.strip())
    return bool(out.stdout.strip())


def install_ollama():
    found = shutil.which("ollama")
    if found:
        log("Ollama already installed.")
        return found
    log("Installing Ollama (official installer)...")
    r = subprocess.run("curl -fsSL %s | sh" % OLLAMA_INSTALL, shell=True)
    found = shutil.which("ollama")
    if found:
        return found
    log("Installer exited %s; trying tarball fallback..." % r.returncode)
    WORKDIR.mkdir(parents=True, exist_ok=True)
    tgz = WORKDIR / "ollama-linux-amd64.tgz"
    subprocess.run(["curl", "-fL", "-o", str(tgz), OLLAMA_TGZ], check=True)
    dest = WORKDIR / "ollama-dist"
    dest.mkdir(exist_ok=True)
    subprocess.run(["tar", "-xzf", str(tgz), "-C", str(dest)], check=True)
    for cand in (dest / "bin" / "ollama", dest / "ollama"):
        if cand.exists():
            cand.chmod(0o755)
            return str(cand)
    raise RuntimeError("Ollama install failed - is Kaggle Internet ON?")


def ollama_up():
    try:
        http_json(OLLAMA_BASE + "/api/version", timeout=3)
        return True
    except Exception:
        return False


def start_ollama(binary):
    if ollama_up():
        log("Ollama already serving on " + OLLAMA_BASE)
        return None
    WORKDIR.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OLLAMA_HOST="0.0.0.0:%d" % OLLAMA_PORT,
               OLLAMA_ORIGINS="*", OLLAMA_KEEP_ALIVE="-1")
    logfile = open(WORKDIR / "ollama.log", "ab")
    proc = subprocess.Popen([binary, "serve"], env=env,
                            stdout=logfile, stderr=subprocess.STDOUT)
    for _ in range(60):
        if ollama_up():
            log("Ollama serving on " + OLLAMA_BASE)
            return proc
        if proc.poll() is not None:
            raise RuntimeError("ollama serve died (exit %s); see %s"
                               % (proc.returncode, WORKDIR / "ollama.log"))
        time.sleep(1)
    raise RuntimeError("Ollama did not come up within 60s.")


def ensure_model(binary):
    for model in (PRIMARY_MODEL, FALLBACK_MODEL):
        log("Pulling %s (first time downloads several GB)..." % model)
        if subprocess.run([binary, "pull", model]).returncode == 0:
            log("Model ready: " + model)
            return model
        log("Pull of %s failed." % model)
    raise RuntimeError("Could not pull any model - check internet/disk.")


def install_cloudflared():
    found = shutil.which("cloudflared")
    if found:
        return found
    WORKDIR.mkdir(parents=True, exist_ok=True)
    dest = WORKDIR / "cloudflared"
    if not dest.exists():
        log("Downloading cloudflared (Cloudflare quick tunnel client)...")
        subprocess.run(["curl", "-fL", "-o", str(dest), CLOUDFLARED_URL],
                       check=True)
        dest.chmod(0o755)
    return str(dest)


def start_tunnel(binary):
    WORKDIR.mkdir(parents=True, exist_ok=True)
    logpath = WORKDIR / "cloudflared.log"
    logfile = open(logpath, "wb")
    proc = subprocess.Popen(
        [binary, "tunnel", "--no-autoupdate",
         "--url", "http://localhost:%d" % OLLAMA_PORT],
        stdout=logfile, stderr=subprocess.STDOUT)
    deadline = time.time() + 90
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError("cloudflared died (exit %s); see %s"
                               % (proc.returncode, logpath))
        m = TUNNEL_RE.search(logpath.read_text(errors="ignore"))
        if m:
            return proc, m.group(0)
        time.sleep(1)
    proc.terminate()
    raise RuntimeError("Tunnel URL did not appear within 90s; see %s"
                       % logpath)


def chat(base_url, model, prompt, timeout=300):
    """Same call shape as jabar/backends.py try_own_brain."""
    out = http_json(base_url.rstrip("/") + "/v1/chat/completions",
                    {"model": model,
                     "messages": [{"role": "user", "content": prompt}]},
                    timeout=timeout)
    return out["choices"][0]["message"]["content"]


def health_test(model, public_url=None):
    prompt = "من أنت؟ عرّف بنفسك في جملة عربية واحدة قصيرة."
    log("Health test (local): " + prompt)
    t0 = time.time()
    ans = chat(OLLAMA_BASE, model, prompt)
    log("Local answer (%.1fs): %s" % (time.time() - t0, ans.strip()[:300]))
    if public_url:
        log("Health test (through public tunnel, as Render calls it)...")
        t0 = time.time()
        ans = chat(public_url, model, prompt)
        log("Tunnel answer (%.1fs): %s"
            % (time.time() - t0, ans.strip()[:300]))
    return True


def print_render_values(public_url, model):
    bar = "=" * 68
    print("\n" + bar + "\n"
          "  JABAR BRAIN IS LIVE - paste these into Render:\n"
          "  dashboard.render.com -> service 'jabar' -> Environment\n"
          + bar + "\n"
          "  JABAR_BRAIN_URL=" + public_url + "\n"
          "  JABAR_BRAIN_MODEL=" + model + "\n"
          + bar + "\n"
          "  Save Changes (Render redeploys ~1 min), then open\n"
          "  https://jabar.onrender.com - brain badge should turn live.\n"
          "  NOTE: public + unauthenticated URL, dies with the Kaggle\n"
          "  session. Do not share it. Restart = NEW url, update Render.\n"
          + bar + "\n", flush=True)


def keep_alive(model, tunnel_binary, tunnel_proc, public_url, started):
    log("Keep-alive running. Leave this cell running; stopping it "
        "kills the brain.")
    log("Kaggle GPU sessions end after ~%.0f h (~30 GPU h/week quota). "
        "Plan to restart + update Render." % SESSION_LIMIT_H)
    last_report = 0.0
    while True:
        time.sleep(30)
        elapsed_h = (time.time() - started) / 3600
        if not ollama_up():
            log("WARNING: Ollama not responding - check ollama.log")
        if tunnel_proc is not None and tunnel_proc.poll() is not None:
            log("Tunnel died - restarting (URL will change!)...")
            try:
                tunnel_proc, public_url = start_tunnel(tunnel_binary)
                print_render_values(public_url, model)
                log("UPDATE JABAR_BRAIN_URL on Render with the new URL.")
            except Exception as e:
                log("Tunnel restart failed: %s; retrying next cycle." % e)
                tunnel_proc = None
        if time.time() - last_report >= 1800:
            last_report = time.time()
            left = max(0.0, SESSION_LIMIT_H - elapsed_h)
            log("Brain alive: %.1f h elapsed, ~%.1f h of session left. "
                "URL: %s" % (elapsed_h, left, public_url))
            if left < 1:
                log("WARNING: session ending soon - prepare to restart "
                    "the notebook and update Render with the new URL.")


def main(argv=None):
    global PRIMARY_MODEL, FALLBACK_MODEL
    ap = argparse.ArgumentParser(
        description="JABAR brain on Kaggle: Ollama + Qwen3 + tunnel.")
    ap.add_argument("--model", default=PRIMARY_MODEL)
    ap.add_argument("--fallback-model", default=FALLBACK_MODEL)
    ap.add_argument("--no-tunnel", action="store_true",
                    help="serve locally only, no Cloudflare tunnel")
    ap.add_argument("--no-keepalive", action="store_true",
                    help="exit after health test instead of keep-alive")
    args = ap.parse_args(argv)
    PRIMARY_MODEL, FALLBACK_MODEL = args.model, args.fallback_model

    started = time.time()
    log("JABAR brain starting - own open model, no API keys.")
    check_gpu()
    ollama_bin = install_ollama()
    start_ollama(ollama_bin)
    model = ensure_model(ollama_bin)

    tunnel_proc, public_url, cf_bin = None, None, None
    if not args.no_tunnel:
        cf_bin = install_cloudflared()
        tunnel_proc, public_url = start_tunnel(cf_bin)
        log("Public tunnel URL: " + public_url)

    health_test(model, public_url)
    if public_url:
        print_render_values(public_url, model)
    else:
        log("Local only. JABAR_BRAIN_URL=%s JABAR_BRAIN_MODEL=%s"
            % (OLLAMA_BASE, model))

    if args.no_keepalive:
        log("Done (--no-keepalive).")
        return 0
    try:
        keep_alive(model, cf_bin, tunnel_proc, public_url, started)
    except KeyboardInterrupt:
        log("Stopped by user - brain offline, tunnel closed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
