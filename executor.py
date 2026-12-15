"""Linux command executor for the exchange backend."""
import ctypes
import errno
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import time


class PathRule(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("rights", ctypes.c_uint64), ("fd", ctypes.c_int32)]


def filesystem(root, libc, agent):
    create, add, restrict = 444, 445, 446
    if libc.syscall(create, None, 0, 1) < 3:
        raise RuntimeError("Landlock ABI 3 is required")
    handled = (1 << 15) - 1
    capabilities = ctypes.c_uint64(handled)
    ruleset = libc.syscall(create, ctypes.byref(capabilities), ctypes.sizeof(capabilities), 0)
    if ruleset < 0:
        raise OSError(ctypes.get_errno(), "Landlock ruleset")
    readonly = (1 << 0) | (1 << 2) | (1 << 3)
    workrights = handled & ~((1 << 6) | (1 << 9) | (1 << 11))
    try:
        paths = [(root, workrights)]
        if agent:
            paths.append((Path("/tmp"), workrights))
        paths += [(Path(path), readonly) for path in (
            "/bin", "/lib", "/lib64", "/usr/bin", "/usr/lib", "/usr/lib64",
            "/usr/local", "/usr/share", "/deps", "/etc/ld.so.cache", "/dev/urandom",
        )]
        paths.append((Path("/dev/null"), (1 << 1) | (1 << 2)))
        for path, rights in paths:
            if not path.exists():
                continue
            if not path.is_dir():
                rights &= (1 << 1) | (1 << 2)
            fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
            try:
                rule = PathRule(rights, fd)
                if libc.syscall(add, ruleset, 1, ctypes.byref(rule), 0) != 0:
                    raise OSError(ctypes.get_errno(), f"Landlock path {path}")
            finally:
                os.close(fd)
        if libc.syscall(restrict, ruleset, 0) != 0:
            raise OSError(ctypes.get_errno(), "Landlock restrict")
    finally:
        os.close(ruleset)


def syscalls():
    sec = ctypes.CDLL("libseccomp.so.2")
    sec.seccomp_init.argtypes = [ctypes.c_uint32]
    sec.seccomp_init.restype = ctypes.c_void_p
    sec.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    sec.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    sec.seccomp_load.argtypes = [ctypes.c_void_p]
    sec.seccomp_release.argtypes = [ctypes.c_void_p]
    ctx = sec.seccomp_init(0x7FFF0000)
    if not ctx:
        raise RuntimeError("seccomp_init failed")
    try:
        disabled = """socket socketpair socketcall connect accept accept4 bind listen sendto sendmsg
        sendmmsg recvfrom recvmsg recvmmsg ptrace process_vm_readv process_vm_writev
        kill tkill tgkill pidfd_open pidfd_getfd pidfd_send_signal setpgid setsid
        unshare setns mount umount2 pivot_root chroot open_by_handle_at name_to_handle_at
        bpf userfaultfd io_uring_setup io_uring_enter io_uring_register
        keyctl add_key request_key perf_event_open memfd_create shmget shmat msgget semget"""
        for name in disabled.split():
            call = sec.seccomp_syscall_resolve_name(name.encode())
            if call >= 0 and sec.seccomp_rule_add(ctx, 0x00050000 | errno.EPERM, call, 0):
                raise RuntimeError(f"seccomp_rule_add failed for {name}")
        if sec.seccomp_load(ctx):
            raise RuntimeError("seccomp_load failed")
    finally:
        sec.seccomp_release(ctx)


def isolated_command(root, command, agent):
    resource.setrlimit(resource.RLIMIT_CPU, (45, 45))
    resource.setrlimit(resource.RLIMIT_AS, (768 * 1024**2, 768 * 1024**2))
    resource.setrlimit(resource.RLIMIT_FSIZE, (2 * 1024**2, 2 * 1024**2))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    if libc.prctl(38, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "no_new_privs")
    (root / ".tmp").mkdir(exist_ok=True)
    filesystem(root, libc, agent)
    syscalls()
    os.chdir(root)
    print("isolation-ready", file=sys.stderr, flush=True)
    os.execv("/bin/sh", ["/bin/sh", "-c", command])


def run(root, command, timeout, scratch, *, agent=False):
    if (scratch not in root.parents or not root.is_dir() or not isinstance(command, str)
            or not isinstance(timeout, int) or not 1 <= timeout <= 240):
        raise ValueError("Invalid workspace or command request")
    env = {"PATH": "/deps/bin:/usr/local/bin:/usr/bin:/bin", "HOME": str(root), "LANG": "C.UTF-8",
           "PYTHONPATH": str(root), "TMPDIR": "/tmp" if agent else str(root / ".tmp"),
           "GIT_CONFIG_NOSYSTEM": "1", "GIT_CEILING_DIRECTORIES": str(root.parent),
           "OPENBLAS_NUM_THREADS": "1",
           "PYTHONDONTWRITEBYTECODE": "1", "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}
    with tempfile.TemporaryFile(dir=scratch) as log:
        proc = subprocess.Popen(
            [sys.executable, "-I", __file__, "agent" if agent else "grade", str(root), command],
            start_new_session=True, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
        )
        deadline = time.monotonic() + timeout
        try:
            while os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is None:
                if time.monotonic() >= deadline:
                    return 124, "Command timed out"
                time.sleep(0.02)
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
        log.seek(0)
        data = log.read().decode(errors="replace")
        marker = "isolation-ready\n"
        if not data.startswith(marker):
            raise RuntimeError(f"Executor isolation failed: {data[-1000:]}")
        return proc.returncode, data[len(marker):]


def clear_scratch():
    for path in Path("/tmp").iterdir():
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink()


def process(request, scratch, active):
    payload = {}
    try:
        job = json.loads(request.read_text())
        root = Path(job["root"]).resolve()
        agent = job["agent"] is True
        if agent and root != active:
            if active is not None and active.exists():
                raise RuntimeError("The exchange serves one live episode at a time")
            clear_scratch()
            active = root
        status, output = run(root, job["command"], job["timeout"], scratch, agent=agent)
        payload = {"status": status, "output": output}
    except Exception as e:
        payload = {"error": f"{type(e).__name__}: {e}"}
    reply = request.with_suffix(".reply")
    temp = request.with_suffix(".out")
    temp.write_text(json.dumps(payload))
    temp.replace(reply)
    request.unlink()
    return active


def serve(exchange):
    temporary = Path("/tmp")
    if not temporary.is_mount() or any(temporary.iterdir()):
        raise RuntimeError("Mount a dedicated, empty volume at /tmp in the executor container")
    scratch = exchange / "work"
    scratch.mkdir(exist_ok=True)
    # Fail before accepting work if the kernel or configured Python is unavailable.
    with tempfile.TemporaryDirectory(dir=scratch) as directory:
        root = Path(directory)
        outside = exchange / "executor-boundary-check"
        outside.write_text("outside workspace")
        probe = """python - <<'PY'
import errno
from pathlib import Path
import socket
import numpy
import pytest

try:
    socket.socket()
except OSError as exc:
    assert exc.errno == errno.EPERM
else:
    raise AssertionError("network sockets are available")
try:
    Path("/exchange/executor-boundary-check").read_text()
except PermissionError:
    pass
else:
    raise AssertionError("workspace can read the exchange")
Path("/tmp/inside").write_text("ok")
PY
git --version"""
        probe = probe.replace('"/exchange/executor-boundary-check"', repr(str(outside)))
        try:
            status, output = run(root, probe, 30, scratch, agent=True)
        finally:
            outside.unlink()
            clear_scratch()
        if status:
            raise RuntimeError(output)
    (exchange / "READY-v2").touch()
    active = None
    while not (exchange / "STOP").exists():
        for request in sorted(exchange.glob("*.request")):
            claimed = request.with_suffix(".running")
            request.replace(claimed)
            active = process(claimed, scratch, active)
        time.sleep(0.05)


if __name__ == "__main__":
    if sys.argv[1] in {"agent", "grade"}:
        isolated_command(Path(sys.argv[2]), sys.argv[3], sys.argv[1] == "agent")
    else:
        serve(Path(sys.argv[1]))
