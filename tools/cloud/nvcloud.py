#!/usr/bin/env python3
"""nvcloud: run heavy simulations of this repository on a rented Google Colab machine.

    python tools/cloud/nvcloud.py up [--gpu T4]      start a machine and install dependencies
    python tools/cloud/nvcloud.py run --out studies/x/out [--threads 4] [--timeout 3600] -- python studies/x/run.py
    python tools/cloud/nvcloud.py status             machine, running jobs, unit balance
    python tools/cloud/nvcloud.py down               stop the machine (always, when finished)
    python tools/cloud/nvcloud.py reaper --idle 30   keep watching; stop the machine whenever it was idle for 30 minutes

`run` sends the files that changed since the last run (tracked and untracked, not ignored),
runs the command in the repository root on the machine with `src` on PYTHONPATH, shows its
output, and brings back what the command wrote below the `--out` folders. Its exit code is the
command's exit code. A machine costs compute units until it is stopped: `down` checks that it
is really gone.

Every local checkout (a clone or a Git worktree) has its own copy of the repository on the
machine, named after its folder (or by NVCLOUD_COPY), so jobs sent from two checkouts can run
side by side. At most NVCLOUD_MAX_JOBS jobs (default 2) run at once; further ones wait.

Needs Google's `colab` command-line program (https://github.com/googlecolab/colab-cli), signed
in. State (session list, list of sent files) lives outside the repository, in the folder named
by NVCLOUD_HOME (default: `.nvcloud` next to the repository).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import uuid
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HOME = Path(os.environ.get("NVCLOUD_HOME", REPO.parent / ".nvcloud"))
SESSION = os.environ.get("NVCLOUD_SESSION", "nvm")
COPY = "".join(c if c.isalnum() or c in "._-" else "_" for c in os.environ.get("NVCLOUD_COPY", REPO.name)) or "repo"
STATE = HOME / "state.json"
SENT = HOME / f"sent_{SESSION}_{COPY}.json"
HASHES = HOME / f"hashes_{COPY}.json"
RUNNING = HOME / "running"
REMOTE_REPO = f"/content/repos/{COPY}"
REMOTE_NV = "/content/nv"
MAX_JOBS = max(1, int(os.environ.get("NVCLOUD_MAX_JOBS", "2")))
PIECE = 8 << 20
MAX_FILE = 25 << 20
PACKAGES = "magpylib scikit-fem qutip scikit-rf sigpy pydantic pyyaml trimesh"

RUNNER = r'''
"""Runs one job on the rented machine and packs what it wrote below its output folders."""
import hashlib, io, json, os, signal, subprocess, sys, tarfile, time
NV, PIECE = "/content/nv", 8 << 20
jid = sys.argv[1]; job = json.load(open(f"{NV}/jobs/{jid}.json")); REPO = job["repo"]
def snap():
    seen = {}
    for out in job["out"]:
        base = os.path.join(REPO, out)
        for d, ds, fs in os.walk(base):
            ds[:] = [x for x in ds if x not in ("__pycache__", ".git")]
            for f in fs:
                p = os.path.join(d, f)
                try: st = os.stat(p); seen[os.path.relpath(p, REPO)] = (st.st_mtime_ns, st.st_size)
                except OSError: pass
    return seen
before = snap(); t0 = time.time(); n = str(job["threads"])
env = dict(os.environ, PYTHONPATH=REPO + "/src", MPLBACKEND="Agg", PYTHONUNBUFFERED="1", NVCLOUD="1",
           OMP_NUM_THREADS=n, MKL_NUM_THREADS=n, OPENBLAS_NUM_THREADS=n, NUMBA_NUM_THREADS=n, NUMEXPR_NUM_THREADS=n)
env.update(job.get("env") or {})
log = open(f"{NV}/jobs/{jid}.log", "wb")
p = subprocess.Popen(job["cmd"], cwd=os.path.join(REPO, job["cwd"]), env=env, stdout=log, stderr=subprocess.STDOUT,
                     stdin=subprocess.DEVNULL, start_new_session=True)
open(f"{NV}/jobs/{jid}.pid", "w").write(str(p.pid)); note = ""
while p.poll() is None:
    time.sleep(1)
    if os.path.exists(f"{NV}/jobs/{jid}.stop") or time.time() - t0 > job["timeout"]:
        note = "stopped at the time limit or on request"
        try: os.killpg(p.pid, signal.SIGKILL)
        except OSError: pass
        break
code = p.wait(); log.close()
after = snap(); changed = sorted(f for f, k in after.items() if before.get(f) != k)
buf = io.BytesIO(); kept, skipped, size = [], [], 0
with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=3) as tar:
    for f in changed:
        s = after[f][1]
        if size + s > job["max_return"]: skipped.append(f); continue
        tar.add(os.path.join(REPO, f), f); kept.append(f); size += s
b = buf.getvalue(); pieces = []
for i in range(0, len(b), PIECE):
    q = f"{jid}.out.{i // PIECE:03d}"; open(f"{NV}/jobs/{q}", "wb").write(b[i:i + PIECE]); pieces.append(q)
done = dict(code=code, seconds=round(time.time() - t0, 1), note=note, files=kept, skipped=skipped,
            pieces=pieces, sha=hashlib.sha1(b).hexdigest())
open(f"{NV}/jobs/{jid}.done.tmp", "w").write(json.dumps(done)); os.replace(f"{NV}/jobs/{jid}.done.tmp", f"{NV}/jobs/{jid}.done")
'''


def say(*x):
    print(time.strftime("%H:%M:%S"), *x, flush=True)


def colab_exe() -> str:
    exe = shutil.which("colab") or str(Path.home() / ".local/bin/colab.exe")
    if not Path(exe).exists():
        sys.exit("Google's `colab` program was not found; install it with `uv tool install google-colab-cli`.")
    return exe


def cli(*args: str, timeout: float = 300) -> tuple[int, str]:
    """Run the colab program; on timeout end its whole process tree (a plain timeout leaves children alive on Windows)."""
    HOME.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8", COLAB_CLI_ASSIGN_RETRIES="0", MSYS_NO_PATHCONV="1")
    with tempfile.TemporaryFile() as out:
        kw = dict(creationflags=0x08000000) if os.name == "nt" else dict(start_new_session=True)
        p = subprocess.Popen([colab_exe(), "--config", str(STATE), *args], stdout=out, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, env=env, **kw)
        try:
            code = p.wait(timeout)
        except subprocess.TimeoutExpired:
            if os.name == "nt":
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True, timeout=30)
            else:
                os.killpg(p.pid, 9)
            p.wait(20)
            code = -9
        out.seek(0)
        return code, out.read().decode("utf-8", "replace")


def remote(code: str, timeout: float = 120, tries: int = 3) -> str:
    """Run Python code in the machine's kernel and return what it printed.

    The connection to the kernel sometimes drops and the colab program then waits forever, so every
    call has a hard time limit and is repeated; code passed here must be safe to run twice.
    """
    HOME.mkdir(parents=True, exist_ok=True)
    f = HOME / f"cell_{uuid.uuid4().hex[:8]}.py"
    f.write_text(code, encoding="utf-8", newline="\n")
    try:
        for attempt in range(tries):
            c, o = cli("exec", "-s", SESSION, "--timeout", str(int(timeout)), "-f", str(f), timeout=timeout + 45)
            if c == 0:
                return o
            time.sleep(4 + 4 * attempt)
    finally:
        f.unlink(missing_ok=True)
    raise RuntimeError(f"the machine did not answer (code {c}): {scrub(o)[-400:]}")


def scrub(text: str) -> str:
    """Error text from the colab program can contain the machine's access token."""
    import re
    return re.sub(r"(?i)(token|authorization|bearer)\S*[=: ]+\S+", r"\1=<hidden>", text)


def is_up() -> bool:
    c, o = cli("sessions", timeout=90)
    return c == 0 and f"[{SESSION}]" in o


class Lock:
    """One sync or start at a time, across processes."""

    def __init__(self, name: str, wait: float = 900):
        self.d = HOME / f"{name}.lock"; self.wait = wait

    def __enter__(self):
        HOME.mkdir(parents=True, exist_ok=True); t = time.time()
        while True:
            try:
                self.d.mkdir(); return self
            except FileExistsError:
                try:
                    if time.time() - self.d.stat().st_mtime > 1800: self.d.rmdir(); continue
                except OSError: pass
                if time.time() - t > self.wait: raise TimeoutError(f"{self.d} is held by another run")
                time.sleep(1)

    def __exit__(self, *a):
        try: self.d.rmdir()
        except OSError: pass


def up(gpu: str | None) -> None:
    with Lock("machine"):
        if is_up():
            say("machine", SESSION, "is already on"); return
        args = ["new", "-s", SESSION, "--high-mem"] + (["--gpu", gpu] if gpu else [])
        c, o = cli(*args, timeout=240)
        if c != 0:
            sys.exit(f"no machine: {scrub(o).strip()[-300:]}")
        forget_sent()
        f = HOME / "runner.py"; f.write_text(RUNNER, encoding="utf-8", newline="\n")
        remote(f"import os\nfor d in ('{REMOTE_NV}/jobs','{REMOTE_NV}/up'): os.makedirs(d, exist_ok=True)\nprint('OK')", timeout=60)
        c, o = cli("upload", "-s", SESSION, str(f), f"{REMOTE_NV}/runner.py", timeout=120)
        if c != 0: sys.exit("could not send the runner: " + scrub(o)[-300:])
        o = remote("import subprocess, os\n"
                   f"r = subprocess.run('pip -q install uv; uv pip install --system -q {PACKAGES}', shell=True, capture_output=True, text=True)\n"
                   "print(r.stdout[-300:], r.stderr[-600:])\n"
                   "import numpy, scipy, magpylib, skfem; print('SETUP READY numpy', numpy.__version__, 'scipy', scipy.__version__, 'threads', os.cpu_count())", timeout=600)
        if "SETUP READY" not in o:
            down(); sys.exit("setup failed: " + o[-600:])
        say([x for x in o.splitlines() if "SETUP READY" in x][-1])
        touch()


def touch() -> None:
    HOME.mkdir(parents=True, exist_ok=True); (HOME / "last_used").write_text(str(time.time()))


def forget_sent() -> None:
    """A new or stopped machine holds no copy of any checkout."""
    for f in list(HOME.glob(f"sent_{SESSION}_*.json")) + [HOME / f"sent_{SESSION}.json"]: f.unlink(missing_ok=True)


def repo_files() -> dict[str, str]:
    """Tracked and untracked-but-not-ignored files -> sha1, skipping very large ones."""
    names = subprocess.run(["git", "-C", str(REPO), "ls-files", "-co", "--exclude-standard", "-z"], capture_output=True, check=True).stdout.decode("utf-8").split("\0")
    try: cache = json.loads(HASHES.read_text())
    except (OSError, ValueError): cache = {}
    out = {}
    for n in names:
        p = REPO / n
        if not n or not p.is_file(): continue
        st = p.stat()
        if st.st_size > MAX_FILE: continue
        k = [st.st_mtime_ns, st.st_size]; c = cache.get(n)
        if not c or c[0] != k: c = cache[n] = [k, hashlib.sha1(p.read_bytes()).hexdigest()]
        out[n] = c[1]
    HASHES.write_text(json.dumps(cache))
    return out


def sync() -> None:
    now = repo_files()
    try: sent = json.loads(SENT.read_text())
    except (OSError, ValueError): sent = {}
    new = [n for n, h in now.items() if sent.get(n) != h]; gone = [n for n in sent if n not in now]
    if not new and not gone: return
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=6) as tar:
        for n in new: tar.add(str(REPO / n), n)
    b = buf.getvalue(); sha = hashlib.sha1(b).hexdigest(); pieces = []
    for i in range(0, len(b), PIECE):
        q = f"{sha[:16]}.{i // PIECE:03d}"; f = HOME / q; f.write_bytes(b[i:i + PIECE])
        for attempt in range(4):
            c, o = cli("upload", "-s", SESSION, str(f), f"{REMOTE_NV}/up/{q}", timeout=300)
            if c == 0: break
            time.sleep(3 + 3 * attempt)
        f.unlink(missing_ok=True)
        if c != 0: raise RuntimeError("upload failed: " + scrub(o)[-300:])
        pieces.append(q)
    first = not sent or "pyproject.toml" in new
    o = remote("import hashlib, io, os, tarfile, subprocess\n"
               f"P = {pieces!r}; G = {gone!r}; M = '{REMOTE_NV}/up/{sha}.applied'\n"
               "if not os.path.exists(M):\n"
               f"    os.makedirs('{REMOTE_REPO}', exist_ok=True)\n"
               f"    b = b''.join(open('{REMOTE_NV}/up/' + p, 'rb').read() for p in P)\n"
               f"    assert hashlib.sha1(b).hexdigest() == '{sha}', 'files arrived damaged'\n"
               f"    tarfile.open(fileobj=io.BytesIO(b)).extractall('{REMOTE_REPO}', filter='data')\n"
               "    for g in G:\n"
               f"        try: os.remove(os.path.join('{REMOTE_REPO}', g))\n"
               "        except OSError: pass\n"
               + (f"    r = subprocess.run('uv pip install --system -q --no-deps -e {REMOTE_REPO}', shell=True, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=120); print(r.stderr[-300:])\n" if first else "")
               + "    open(M, 'w').write('x')\n"
               f"    [os.remove('{REMOTE_NV}/up/' + p) for p in P if os.path.exists('{REMOTE_NV}/up/' + p)]\n"
               "print('SYNC OK')", timeout=180)
    if "SYNC OK" not in o: raise RuntimeError("sync failed: " + o[-400:])
    SENT.write_text(json.dumps(now))
    say(f"sent {len(new)} files ({len(b) / 2**20:.1f} MB), removed {len(gone)}, copy {COPY}")


def wait_for_place(mark: Path, meta: dict, timeout: int) -> None:
    """At most MAX_JOBS jobs from this computer run on the machine at once; the others wait here."""
    told = False
    while True:
        with Lock("places"):
            busy = 0
            for f in RUNNING.glob("*"):
                try: d = json.loads(f.read_text())
                except (OSError, ValueError): continue
                if f.name != mark.name and d.get("running") and d.get("until", 0) > time.time(): busy += 1
            mark.write_text(json.dumps(dict(meta, until=time.time() + timeout + 900, running=busy < MAX_JOBS)))
            if busy < MAX_JOBS: return
        if not told: say(f"{busy} jobs are running on the machine (limit {MAX_JOBS}); waiting for a place"); told = True
        touch(); time.sleep(20)


def run(a) -> int:
    if not a.cmd: sys.exit("give the command after `--`")
    outs = [o.replace("\\", "/").strip("/") for o in a.out]
    for o in outs:
        if o.startswith("..") or ":" in o: sys.exit("--out must be a folder inside the repository")
    cwd = os.path.relpath(os.getcwd(), REPO).replace("\\", "/")
    if cwd.startswith(".."): cwd = "."
    jid = time.strftime("%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    meta = dict(cmd=a.cmd, copy=COPY)
    RUNNING.mkdir(parents=True, exist_ok=True); mark = RUNNING / jid; mark.write_text(json.dumps(dict(meta, until=time.time() + a.timeout + 900, running=False)))
    try:
        if not is_up(): up(a.gpu)
        with Lock(f"sync_{COPY}"): sync()
        wait_for_place(mark, meta, a.timeout)
        cmd = ["python3" if c in ("python", "python.exe") or c.replace("\\", "/").endswith(("/python.exe", "/python")) else c for c in a.cmd[:1]] + a.cmd[1:]
        job = dict(repo=REMOTE_REPO, cmd=cmd, cwd=cwd, out=outs, threads=a.threads, timeout=a.timeout, max_return=a.max_return_mb << 20, env=dict(e.split("=", 1) for e in a.env))
        o = remote("import json, os, subprocess\n"
                   f"J = '{REMOTE_NV}/jobs/{jid}.json'\n"
                   "if not os.path.exists(J):\n"
                   f"    open(J, 'w').write({json.dumps(json.dumps(job))})\n"
                   f"    subprocess.Popen(['python3', '{REMOTE_NV}/runner.py', '{jid}'], stdout=open('{REMOTE_NV}/jobs/{jid}.runner.log', 'w'), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)\n"
                   "print('STARTED')", timeout=60)
        if "STARTED" not in o: raise RuntimeError("the job did not start: " + o[-300:])
        say(f"job {jid} started on {SESSION} (copy {COPY}): {' '.join(cmd)[:120]}")
        pos, t0, done, misses = 0, time.time(), None, 0
        while done is None:
            if time.time() - t0 > a.timeout + 600:
                remote(f"open('{REMOTE_NV}/jobs/{jid}.stop', 'w').write('x'); print('OK')"); raise TimeoutError("the job passed its time limit")
            try:
                o = remote("import os, sys, time\n"
                           f"J = '{REMOTE_NV}/jobs/{jid}'\n"
                           "for i in range(8):\n"
                           "    if os.path.exists(J + '.done'): break\n"
                           "    time.sleep(5)\n"
                           "b = open(J + '.log', 'rb').read() if os.path.exists(J + '.log') else b''\n"
                           f"print('<<<POS %d>>>' % len(b)); print(b[{pos}:{pos} + 30000].decode('utf-8', 'replace')); print('<<<END>>>')\n"
                           "print('<<<DONE>>>' + open(J + '.done').read() if os.path.exists(J + '.done') else '<<<RUNNING>>>')", timeout=120, tries=1)
                misses = 0
            except RuntimeError as e:
                misses += 1
                if misses > 6: raise
                say("no answer, trying again:", str(e)[:120]); time.sleep(10); continue
            touch()
            if "<<<POS " in o and "<<<END>>>" in o:
                n = int(o.split("<<<POS ", 1)[1].split(">>>", 1)[0]); text = o.split(">>>", 1)[1].rsplit("<<<END>>>", 1)[0].strip("\n")
                got = min(n - pos, 30000)
                if got > 0 and text: print(text, flush=True)
                pos += max(got, 0)
                if "<<<DONE>>>" in o and pos >= n: done = json.loads(o.split("<<<DONE>>>", 1)[1].strip().splitlines()[0])
        if done["pieces"]:
            b = b""
            for q in done["pieces"]:
                f = HOME / q
                for attempt in range(4):
                    c, o = cli("download", "-s", SESSION, f"{REMOTE_NV}/jobs/{q}", str(f), timeout=300)
                    if c == 0 and f.exists(): break
                    time.sleep(3 + 3 * attempt)
                else: raise RuntimeError("download failed: " + scrub(o)[-300:])
                b += f.read_bytes(); f.unlink()
            if hashlib.sha1(b).hexdigest() != done["sha"]: raise RuntimeError("results arrived damaged")
            with tarfile.open(fileobj=io.BytesIO(b)) as tar:
                for m in tar.getmembers():
                    name = m.name.replace("\\", "/")
                    if not m.isfile() or name.startswith(("/", "..")) or "/../" in name or not any(name == o or name.startswith(o + "/") for o in outs): continue
                    dest = REPO / name; dest.parent.mkdir(parents=True, exist_ok=True); dest.write_bytes(tar.extractfile(m).read())
        say(f"job {jid} ended with code {done['code']} after {done['seconds']} s; {len(done['files'])} files back" + (f"; NOT fetched (too big): {done['skipped'][:5]}" if done["skipped"] else "") + (f"; {done['note']}" if done["note"] else ""))
        return int(done["code"]) if done["code"] is not None else 1
    finally:
        mark.unlink(missing_ok=True); touch()


def down() -> None:
    for i in range(4):
        if not is_up():
            say("machine", SESSION, "is off"); forget_sent(); return
        cli("stop", "-s", SESSION, timeout=120); time.sleep(3)
    say("!!! machine", SESSION, "MAY STILL BE ON: run `colab sessions`"); sys.exit(1)


def jobs_running() -> int:
    n = 0
    for f in RUNNING.glob("*") if RUNNING.exists() else []:
        try:
            if json.loads(f.read_text())["until"] > time.time(): n += 1
            else: f.unlink()
        except (OSError, ValueError, KeyError): pass
    return n


def status() -> None:
    c, o = cli("sessions", timeout=90); print(o.strip() or "(no machines)")
    print("jobs running from this PC:", jobs_running())
    c, o = cli("usage", timeout=90); print(o.strip())


def reaper(idle_min: float) -> None:
    """Keeps watching until a file named STOP_REAPER appears in the state folder."""
    say(f"watching {SESSION}: off after {idle_min:g} idle minutes")
    stop = HOME / "STOP_REAPER"; stop.unlink(missing_ok=True)
    while not stop.exists():
        time.sleep(60)
        if jobs_running(): continue
        try: last = float((HOME / "last_used").read_text())
        except (OSError, ValueError): last = 0
        if time.time() - last > idle_min * 60 and is_up():
            say("idle, stopping"); down_quiet()
    stop.unlink(missing_ok=True); say("reaper ended")


def down_quiet() -> None:
    try: down()
    except SystemExit: pass


def main() -> None:
    # A Windows console is often cp1252: remote logs and retry messages can hold characters it cannot print.
    for stream in (sys.stdout, sys.stderr):
        try: stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError): pass
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0]); sub = p.add_subparsers(dest="what", required=True)
    u = sub.add_parser("up"); u.add_argument("--gpu")
    r = sub.add_parser("run"); r.add_argument("--out", action="append", default=[], required=True, help="folder (inside the repository) whose new files come back; repeatable")
    r.add_argument("--threads", type=int, default=4); r.add_argument("--timeout", type=int, default=3600); r.add_argument("--gpu"); r.add_argument("--max-return-mb", type=int, default=400)
    r.add_argument("--env", action="append", default=[]); r.add_argument("cmd", nargs=argparse.REMAINDER)
    sub.add_parser("status"); sub.add_parser("down")
    k = sub.add_parser("reaper"); k.add_argument("--idle", type=float, default=30)
    a = p.parse_args()
    if a.what == "up": up(a.gpu)
    elif a.what == "run":
        a.cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd; sys.exit(run(a))
    elif a.what == "status": status()
    elif a.what == "down": down()
    elif a.what == "reaper": reaper(a.idle)


if __name__ == "__main__":
    main()
