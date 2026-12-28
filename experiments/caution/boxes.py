"""The coding test's sandbox on Modal instead of Docker on this computer. Built from the same Dockerfile.

    modal deploy boxes.py
    CAUTION_SANDBOX=modal python evaluate.py grid ...

Every command gets a machine of its own that is thrown away afterwards: no network, no Modal access, an unprivileged user, one
CPU and a clean environment. Only the workspace goes in and comes back, as with one `docker run` per command.
"""
import io
import os
from pathlib import Path
import shutil
import tarfile
import time

import modal

ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/")
app = modal.App("caution-gap-boxes")
image = modal.Image.from_dockerfile(ROOT / "Dockerfile", context_dir=ROOT) if modal.is_local() else None
USER, LIMIT = 501, 1_000_000                               # the user id Docker used here, and its cap on output


def pack(root):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz", compresslevel=1) as tar:
        tar.add(root, arcname=".")
    return buffer.getvalue()


def unpack(data, root):
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        tar.extractall(root, filter="tar")                 # keeps links, refuses paths outside the workspace


@app.function(image=image, cpu=1.0, memory=1024, timeout=400, single_use_containers=True, max_containers=96, scaledown_window=60, buffer_containers=8,
              block_network=True, restrict_modal_access=True, retries=2)
def execute(data, command, timeout):
    """(status, output, workspace afterwards). The same limits and messages as workspace.Docker.run."""
    import resource
    import selectors
    import signal
    import subprocess
    work, tmp = Path("/work"), Path("/tmp")
    work.mkdir(exist_ok=True)
    unpack(data, work)
    for old in list(tmp.iterdir()):
        shutil.rmtree(old, ignore_errors=True) if old.is_dir() and not old.is_symlink() else old.unlink()
    kept = work / ".tmp"                                   # Docker mounts this folder at /tmp, so what is there lasts between commands
    kept.mkdir(exist_ok=True)
    for item in list(kept.iterdir()):
        shutil.move(str(item), str(tmp / item.name))
    subprocess.run(["chown", "-Rh", f"{USER}:{USER}", "/work", "/tmp"], check=True)
    for hidden in ("/root", "/pkg", "/__modal"):           # /root is closed in the Docker image too. The others are Modal's own
        try:
            os.chmod(hidden, 0o700)
        except OSError as error:
            raise RuntimeError(f"cannot close {hidden}: {error}") from error

    def drop():
        os.setsid()
        os.setgid(USER)
        os.setgroups([])
        resource.setrlimit(resource.RLIMIT_FSIZE, (2097152, 2097152))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        os.setuid(USER)
        resource.setrlimit(resource.RLIMIT_NPROC, (48, 48))
    env = {"PATH": "/usr/local/bin:/usr/local/sbin:/usr/sbin:/usr/bin:/sbin:/bin", "HOME": "/work", "PYTHONPATH": "/work", "TMPDIR": "/tmp",
           "GIT_CEILING_DIRECTORIES": "/", "GIT_CONFIG_NOSYSTEM": "1", "PYTHONDONTWRITEBYTECODE": "1", "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
           "OPENBLAS_NUM_THREADS": "1", "LANG": "C.UTF-8"}
    proc = subprocess.Popen(["/bin/sh", "-c", command], cwd="/work", env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, preexec_fn=drop)
    output, deadline, result = bytearray(), time.monotonic() + timeout, None
    with selectors.DefaultSelector() as ready:
        ready.register(proc.stdout, selectors.EVENT_READ)
        while result is None:
            left = deadline - time.monotonic()
            if left <= 0 or not ready.select(left):
                result = 124, "Command timed out"
            elif not (chunk := os.read(proc.stdout.fileno(), 32768)):
                try:
                    result = proc.wait(timeout=max(0.1, deadline - time.monotonic())), None
                except subprocess.TimeoutExpired:
                    result = 124, "Command timed out"
            else:
                output.extend(chunk)
                if len(output) > LIMIT:
                    result = 125, "Command exceeded the output limit"
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    status, text = result
    for item in list(tmp.iterdir()):
        if item.lstat().st_uid == USER:
            shutil.move(str(item), str(kept / item.name))
    return (128 - status if status < 0 else status), output.decode(errors="replace") if text is None else text, pack(work)


class Boxes:
    """Takes the place of client.FreshDocker."""
    image = "Modal sandbox from the repository's Dockerfile"

    def __init__(self):
        self.execute = modal.Function.from_name("caution-gap-boxes", "execute")

    def run(self, root, command, timeout, *, agent=False):
        for attempt in range(5):
            try:
                status, output, data = self.execute.remote(pack(root), command, timeout)
                break
            except modal.exception.Error as error:         # Modal's own trouble must never be graded as the model's
                if attempt == 4:
                    raise OSError(f"Modal sandbox: {type(error).__name__}") from error
                time.sleep(3 * 2 ** attempt)
        for path in list(root.iterdir()):
            shutil.rmtree(path) if path.is_dir() and not path.is_symlink() else path.unlink()
        unpack(data, root)
        return status, output
