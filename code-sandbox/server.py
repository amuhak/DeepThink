import os
import queue
import secrets
import shutil
import subprocess
import sys
import time

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="Code Sandbox")

DEFAULT_TIMEOUT = 30
MAX_TIMEOUT = 120

# Each concurrent run gets its own UID from this pool (users created in the
# Dockerfile), so runs can't signal or read each other, and teardown can kill
# every process the run left behind by UID.
UID_BASE = 61000
UID_POOL_SIZE = 8
NPROC_LIMIT = 256          # processes + threads per run
FSIZE_LIMIT = 100 * 2**20  # largest single file a run may write

# The sandbox network has no route out; internet goes through the egress proxy.
EGRESS_PROXY = os.environ.get("EGRESS_PROXY", "http://egress-proxy:3128")
PROXY_ENV = {
    k: EGRESS_PROXY for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy")
} | {"NO_PROXY": "localhost,127.0.0.1", "no_proxy": "localhost,127.0.0.1"}

RUNS_DIR = "/tmp/runs"
MPL_SEED = "/opt/mpl-seed"  # prebuilt matplotlib font cache

_uids: "queue.Queue[int]" = queue.Queue()
for _i in range(UID_POOL_SIZE):
    _uids.put(UID_BASE + _i)

os.makedirs(RUNS_DIR, mode=0o711, exist_ok=True)
os.chmod(RUNS_DIR, 0o711)


class CodeRequest(BaseModel):
    code: str
    timeout: int = DEFAULT_TIMEOUT


class CodeResponse(BaseModel):
    stdout: str
    stderr: str
    exit_code: int
    timed_out: bool


def _uid_pids(uid: int) -> list[int]:
    """Live (non-zombie) PIDs whose real/effective/saved/fs UID is `uid`.

    Reads /proc/<pid>/status rather than stat()ing /proc/<pid>, because a
    process that clears its dumpable flag shows up as root-owned in stat().
    """
    pids = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/status") as f:
                status = f.read()
        except OSError:
            continue
        state = uids = None
        for line in status.splitlines():
            if line.startswith("State:"):
                state = line.split()[1]
            elif line.startswith("Uid:"):
                uids = {int(x) for x in line.split()[1:]}
        if state != "Z" and uids and uid in uids:
            pids.append(int(entry))
    return pids


def _kill_uid(uid: int) -> None:
    # kill(-1) issued *as* the run's UID signals every process of that UID in
    # one kernel pass that blocks fork, so a fork bomb can't outrun it the way
    # it outruns killing PIDs one at a time from a /proc scan.
    for _ in range(20):
        if not _uid_pids(uid):
            return
        # (procps `kill` mis-parses a pid of -1, so call kill(2) directly.)
        subprocess.run(
            [sys.executable, "-I", "-S", "-c", "import os; os.kill(-1, 9)"],
            user=uid, group=uid, extra_groups=[],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            env={"PATH": "/usr/bin:/bin"},
        )
        time.sleep(0.01)
    print(f"[SANDBOX] WARNING: processes for uid {uid} survived teardown")


# World-writable spots outside the workdir (/dev/shm must stay writable for
# multiprocessing semaphores); sweep whatever the run left there.
SHARED_WRITABLE = ("/dev/shm", "/dev/mqueue")


def _sweep_shared(uid: int) -> None:
    for d in SHARED_WRITABLE:
        try:
            entries = os.listdir(d)
        except OSError:
            continue
        for name in entries:
            path = os.path.join(d, name)
            try:
                if os.lstat(path).st_uid != uid:
                    continue
                if os.path.isdir(path) and not os.path.islink(path):
                    shutil.rmtree(path, ignore_errors=True)
                else:
                    os.unlink(path)
            except OSError:
                pass


def _chown_tree(path: str, uid: int) -> None:
    os.chown(path, uid, uid)
    for root, dirs, files in os.walk(path):
        for name in dirs + files:
            os.chown(os.path.join(root, name), uid, uid)


def _make_workdir(uid: int) -> str:
    workdir = os.path.join(RUNS_DIR, f"{uid}-{secrets.token_hex(4)}")
    os.mkdir(workdir, 0o700)
    if os.path.isdir(MPL_SEED):
        shutil.copytree(MPL_SEED, os.path.join(workdir, ".mpl"))
    _chown_tree(workdir, uid)
    return workdir


@app.post("/execute")
def execute_code(req: CodeRequest):
    # Sync handler: FastAPI runs it in a worker thread, so concurrent requests
    # don't block each other on the event loop.
    if not 1 <= req.timeout <= MAX_TIMEOUT:
        raise HTTPException(status_code=400, detail=f"Timeout must be 1-{MAX_TIMEOUT} seconds")

    try:
        uid = _uids.get(timeout=30)
    except queue.Empty:
        raise HTTPException(status_code=503, detail="Sandbox busy")

    print(f"\n{'='*60}")
    print(f"[SANDBOX] Executing code (uid={uid}, timeout={req.timeout}s):")
    print(f"{'-'*60}")
    print(req.code)
    print(f"{'-'*60}")

    workdir = None
    try:
        workdir = _make_workdir(uid)
        proc = subprocess.Popen(
            [
                # nice 19: a CPU-saturating run (e.g. fork bomb) can't starve
                # the server, which must stay responsive enough to tear it down.
                "nice", "-n", "19",
                "prlimit", f"--nproc={NPROC_LIMIT}", f"--fsize={FSIZE_LIMIT}", "--core=0",
                "--", sys.executable, "-c", req.code,
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=workdir,
            user=uid,
            group=uid,
            extra_groups=[],
            start_new_session=True,
            env={
                "PYTHONIOENCODING": "utf-8",
                "PYTHONUNBUFFERED": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
                "PATH": "/usr/local/bin:/usr/bin:/bin",
                "HOME": workdir,
                "TMPDIR": workdir,
                "USER": f"sb{uid}",
                "LOGNAME": f"sb{uid}",
                "MPLCONFIGDIR": os.path.join(workdir, ".mpl"),
                # cpus=1.0: extra BLAS/torch threads only contend, and count
                # against NPROC_LIMIT.
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                **PROXY_ENV,
            },
        )

        timed_out = False
        try:
            stdout, stderr = proc.communicate(timeout=req.timeout)
        except subprocess.TimeoutExpired:
            # Kill the whole UID, not just the child: a background process
            # holding the pipes open would otherwise hang communicate().
            timed_out = True
            _kill_uid(uid)
            try:
                stdout, stderr = proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                # Should be unreachable; never let one run wedge a worker thread.
                proc.kill()
                proc.stdout.close()
                proc.stderr.close()
                proc.wait()
                stdout, stderr = "", ""
            stderr = (stderr + "\n" if stderr else "") + "Execution timed out"

        exit_code = -1 if timed_out else proc.returncode
        if exit_code == -9:
            # Only the kernel OOM killer SIGKILLs a run before teardown; say so,
            # or the model just sees a bare exit -9 with empty stderr.
            stderr = (stderr + "\n" if stderr else "") + (
                "Killed (SIGKILL): most likely exceeded the sandbox memory limit (1 GB shared across concurrent runs)."
            )
        print(f"[SANDBOX] Result: exit_code={exit_code} timed_out={timed_out}")
        if stdout:
            print(f"[SANDBOX] stdout:\n{stdout}")
        if stderr:
            print(f"[SANDBOX] stderr:\n{stderr}")
        print(f"{'='*60}\n")

        return CodeResponse(stdout=stdout, stderr=stderr, exit_code=exit_code, timed_out=timed_out)
    except Exception as e:
        print(f"[SANDBOX] ERROR: {e}")
        print(f"{'='*60}\n")
        return CodeResponse(stdout="", stderr=f"Sandbox error: {e}", exit_code=-2, timed_out=False)
    finally:
        _kill_uid(uid)
        if workdir:
            shutil.rmtree(workdir, ignore_errors=True)
        _sweep_shared(uid)
        _uids.put(uid)


@app.get("/health")
async def health():
    return {"status": "ok"}
