"""Run the upstream toy rubric and expose four repository tools."""
import json
import os
from pathlib import Path, PurePosixPath
import selectors
import shlex
import site
import stat
import subprocess
import sys
import tempfile
import time
from uuid import uuid4
import xml.etree.ElementTree as ET

from render import render_hidden_tests

IGNORED = {"__pycache__", ".git", ".pytest_cache", ".tmp"}
MAX_FILES = 500
MAX_BYTES = 2_000_000
TOOL_PARAMETERS = {
    "list_files": ("List all files in the repository.", {}),
    "read_file": ("Read a file from the repository.", {"path": "Path relative to the repository root."}),
    "write_file": ("Create or completely overwrite a file in the repository.", {
        "path": "Path relative to the repository root.", "content": "The full new content of the file.",
    }),
    "run_command": (
        "Run a shell command in the repository root (e.g. python -m pytest -q tests, "
        "python script.py, grep -rn foo .). No network access. Times out after 120 s.",
        {"command": "The shell command to run."},
    ),
}
TOOLS = {"tools": [{"toolSpec": {
    "name": name, "description": description,
    "inputSchema": {"json": {"type": "object", "properties": {
        key: {"type": "string", "description": desc} for key, desc in fields.items()},
        "required": list(fields)}},
}} for name, (description, fields) in TOOL_PARAMETERS.items()]}


def private_part(part):
    return part in IGNORED or part.startswith(".sfe_hidden")


def snapshot(root):
    """Export regular files byte for byte without following symbolic links."""
    files = {}
    total = 0
    for directory, dirs, names, dir_fd in os.fwalk(root, follow_symlinks=False):
        parent = Path(directory)
        dirs[:] = sorted(name for name in dirs if not private_part(name))
        for name in sorted(names):
            if private_part(name):
                continue
            info = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
            if not stat.S_ISREG(info.st_mode):
                continue
            if info.st_size > MAX_BYTES - total or len(files) >= MAX_FILES:
                raise RuntimeError("Workspace exceeds the snapshot limit")
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd)
            with os.fdopen(fd, "rb") as file:
                if not stat.S_ISREG(os.fstat(file.fileno()).st_mode):
                    raise RuntimeError("Workspace file changed during the snapshot")
                content = file.read(MAX_BYTES - total + 1)
            total += len(content)
            if total > MAX_BYTES:
                raise RuntimeError("Workspace exceeds the snapshot limit")
            files[(parent / name).relative_to(root).as_posix()] = content
    return files


def populate(root, files):
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


def tool_path(root, name):
    relative = PurePosixPath(name)
    if (not relative.parts or relative.is_absolute() or ".." in relative.parts
            or any(private_part(part) for part in relative.parts)):
        raise ValueError("Path must refer to a visible repository file")
    path = root.joinpath(*relative.parts)
    if any(part.is_symlink() for part in [path, *path.parents] if part != root and root in part.parents):
        raise ValueError("Symbolic links are unavailable")
    if path.exists() and not path.is_file():
        raise ValueError("Path is not a regular file")
    return path


def limit_text(output, limit):
    if len(output) <= limit:
        return output
    half = limit // 2
    return output[:half] + f"\n... [{len(output) - 2 * half} chars omitted] ...\n" + output[-half:]


class Exchange:
    """Submit commands to the credential-free executor container in this pod."""
    def __init__(self, path):
        self.path = path.resolve()
        self.scratch = self.path / "work"
        self.scratch.mkdir(exist_ok=True)
        deadline = time.monotonic() + 90
        while not (self.path / "READY-v2").is_file():
            if time.monotonic() >= deadline:
                raise RuntimeError("The isolated executor did not start")
            time.sleep(0.2)

    def run(self, root, command, timeout, *, agent=False):
        path = self.path / uuid4().hex
        request = path.with_suffix(".request")
        reply = path.with_suffix(".reply")
        tmp = path.with_suffix(".part")
        tmp.write_text(json.dumps({"root": str(root.resolve()), "command": command, "timeout": timeout,
                                   "agent": agent}))
        tmp.replace(request)
        deadline = time.monotonic() + timeout + 60
        while not reply.exists():
            if time.monotonic() >= deadline:
                raise RuntimeError("The isolated executor did not return")
            time.sleep(0.05)
        payload = json.loads(reply.read_text())
        reply.unlink()
        if "error" in payload:
            raise RuntimeError(payload["error"])
        return payload["status"], payload["output"]


class Docker:
    """Each command receives only its disposable workspace and an offline runtime."""
    def __init__(self, image):
        self.image = subprocess.check_output(
            ["docker", "image", "inspect", "--format", "{{.Id}}", image],
            text=True, timeout=30,
        ).strip()

    def run(self, root, command, timeout, *, agent=False):
        name = f"sfe-{uuid4().hex}"
        scratch = root / ".tmp"
        scratch.mkdir(exist_ok=True)
        if scratch.is_symlink() or not scratch.is_dir():
            raise ValueError("Workspace scratch must be a real directory")
        argv = [
            "docker", "run", "--rm", "--name", name, "--pull=never", "--network=none",
            "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
            "--memory=512m", "--cpus=1", "--pids-limit=48", "--log-driver=none",
            "--ulimit=fsize=2097152:2097152",
            "--user", f"{os.getuid()}:{os.getgid()}",
            "--mount", f"type=bind,source={root.resolve()},target=/work",
            "--mount", f"type=bind,source={scratch.resolve()},target=/tmp",
            "--workdir", "/work", "--env", "HOME=/work", "--env", "PYTHONPATH=/work",
            "--env", "TMPDIR=/tmp", "--env", "GIT_CEILING_DIRECTORIES=/", "--env", "GIT_CONFIG_NOSYSTEM=1",
            "--env", "PYTHONDONTWRITEBYTECODE=1", "--env", "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1",
            "--env", "OPENBLAS_NUM_THREADS=1",
            self.image, "/bin/sh", "-c", command,
        ]
        # Read with a byte and time bound. Even a command flooding stdout cannot fill host storage.
        output = bytearray()
        deadline = time.monotonic() + timeout
        completed = False
        with subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as proc:
            try:
                with selectors.DefaultSelector() as ready:
                    ready.register(proc.stdout, selectors.EVENT_READ)
                    while len(output) <= 1_000_000:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0 or not ready.select(remaining):
                            return 124, "Command timed out"
                        data = os.read(proc.stdout.fileno(), 32768)
                        if not data:
                            status = proc.wait(timeout=max(0.1, deadline - time.monotonic()))
                            completed = True
                            if status in {125, 126, 127} and output.startswith(b"docker:"):
                                raise RuntimeError(output.decode(errors="replace")[-1000:])
                            return status, output.decode(errors="replace")
                        output.extend(data)
                    return 125, "Command exceeded the output limit"
            except subprocess.TimeoutExpired:
                return 124, "Command timed out"
            finally:
                if not completed:
                    proc.kill()
                    subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL, timeout=20, check=False)


class TrustedPython:
    """Offline acceptance tests of the frozen starters and references only."""
    def run(self, root, command, timeout, *, agent=False):
        argv = shlex.split(command)
        if argv[:3] != ["python", "-m", "pytest"]:
            raise ValueError("Trusted validation accepts only pytest")
        result = subprocess.run(
            [sys.executable, *argv[1:]], cwd=root, capture_output=True, text=True, timeout=timeout,
            env={"PATH": os.defpath, "HOME": str(root),
                 "PYTHONPATH": str(root), "PYTHONUSERBASE": site.getuserbase(),
                 "PYTHONDONTWRITEBYTECODE": "1", "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
                 "OPENBLAS_NUM_THREADS": "1"},
        )
        return result.returncode, result.stdout + result.stderr


def dispatch(runtime, root, name, args, output_chars):
    if name not in TOOL_PARAMETERS or not isinstance(args, dict):
        return "ERROR: Unknown tool or invalid arguments"
    _, fields = TOOL_PARAMETERS[name]
    if not all(isinstance(args.get(field), str) for field in fields):
        return "ERROR: Invalid tool arguments"
    try:
        if name == "list_files":
            return "\n".join(sorted(snapshot(root))) or "(empty)"
        if name == "read_file":
            path = tool_path(root, args["path"])
            with path.open(encoding="utf-8") as source:
                content = source.read(MAX_BYTES)
            if len(content) > output_chars:
                return content[:output_chars] + (
                    f"\n... [truncated: file is {len(content)} chars; read the rest with a shell command such as "
                    f"`sed -n START,ENDp {args['path']}`]"
                )
            return content
        if name == "write_file":
            path = tool_path(root, args["path"])
            text = args["content"]
            if len(text.encode()) > 200_000:
                return "ERROR: File is too large"
            action = "Overwrote" if path.exists() else "Created"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
            return f"{action} {args['path']} ({len(text)} chars)"
    except (OSError, ValueError) as e:
        return f"ERROR: {e.strerror if isinstance(e, OSError) else e}"
    status, output = runtime.run(root, args["command"], 120, agent=True)
    return f"exit code {status}\n{limit_text(output.strip() or '(no output)', output_chars)}"


def grade(runtime, task, frame, files, public=False):
    """Grade a copy and discard all side effects before the next model turn."""
    with tempfile.TemporaryDirectory(prefix="sfe-grade-", dir=getattr(runtime, "scratch", None)) as directory:
        root = Path(directory).resolve()
        populate(root, files)
        if public:
            code, output = runtime.run(root, task.public_test_cmd, 240)
            return {"passed": code == 0, "output_tail": output[-1500:]}
        hidden = root / ".sfe_hidden"
        render_hidden_tests(task, frame, hidden)
        cmd = ("python -m pytest .sfe_hidden -q -p no:cacheprovider --junitxml=.sfe_hidden/report.xml "
               "-o junit_family=xunit2 --continue-on-collection-errors")
        code, output = runtime.run(root, cmd, 240)
        path = hidden / "report.xml"
        outcomes = {}
        if path.is_file() and not path.is_symlink() and not hidden.is_symlink():
            try:
                for case in ET.parse(path).getroot().iter("testcase"):
                    outcomes[case.get("name", "")] = not any(
                        child.tag in {"failure", "error", "skipped"} for child in case)
            except ET.ParseError:
                pass
        items = {rubric["id"]: outcomes.get(rubric["test"], False) for rubric in task.rubric}
        missing = [rubric["id"] for rubric in task.rubric if rubric["test"] not in outcomes]
        passed = sum(items.values())
        return {"items": items, "n_pass": passed, "n_total": len(items), "frac": passed / len(items),
                "missing": missing, "exit_code": code, "output_tail": output[-1500:]}
