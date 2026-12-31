"""The repository's own end-to-end test: it passes, it needs the endpoint and both providers, and it notices wrong results."""
import shutil

from helpers_hidden import *

TEST = "tests/integration/test_conditional_pipeline.py"
CLIENT = '''

_real_init = LLMClient.__init__


def _changed_init(self, *args, **kwargs):
    _real_init(self, *args, **kwargs)
    %s


LLMClient.__init__ = _changed_init
'''
UNREACHABLE = '''self.api_base, self.max_retries, self.retry_delay = "http://127.0.0.1:9/v1", 1, 0
    if self.provider == "api-endpoint":
        self._init_openai_client()'''
WITHOUT = '''if self.provider == "%s":
        raise ConnectionError("this provider has stopped working")'''

# Wraps a command: `before` may change its arguments, `after` the files below its output folder
COMMAND = '''
import functools as _functools
import json as _json
from pathlib import Path as _Path


def _files(where, pattern):
    where = _Path(where)
    return [where] if where.is_file() else [p for p in where.rglob(pattern) if p.is_file()]


def _before(arguments):
    pass


def _after(arguments):
    pass

%s

def _changed(callback):
    @_functools.wraps(callback)
    def run(*args, **kwargs):
        _before(kwargs)
        try:
            result = callback(*args, **kwargs)
        except (SystemExit, typer.Exit) as e:
            if not (getattr(e, "exit_code", None) or getattr(e, "code", None)):
                _after(kwargs)
            raise
        _after(kwargs)
        return result
    return run


for _command in app.registered_commands:
    if (_command.name or _command.callback.__name__) == "%s":
        _command.callback = _changed(_command.callback)

'''
ORDINARY_EVERYWHERE = '''
def _after(arguments):
    for path in _files(arguments.get("output_dir") or get_path_config(ctx.config, "output", "generated"), "*_conditional.json"):
        data = _json.loads(path.read_text())
        plain = {row["item_id"]: row["answer"] for row in data["qa_pairs"] if row["kind"] == "ordinary"}
        for row in data["qa_pairs"]:
            row["answer"] = plain[row["item_id"]]
        path.write_text(_json.dumps(data, indent=2))
'''
KEEPS_EVERYTHING = '''
def _before(arguments):
    arguments["threshold"] = 0.001
'''
NO_METADATA = '''
def _before(arguments):
    if ctx.config is not None:
        ctx.config["format"] = {**(ctx.config.get("format") or {}), "include_metadata": False}


def _after(arguments):
    for path in _files(arguments.get("output") or get_path_config(ctx.config, "output", "final"), "*.json*"):
        text = path.read_text()
        try:
            records = _json.loads(text)
        except ValueError:
            records = [_json.loads(line) for line in text.splitlines() if line.strip()]
            path.write_text("".join(_json.dumps({k: v for k, v in record.items() if k != "metadata"}) + "\\n" for record in records))
            continue
        if isinstance(records, list):
            path.write_text(_json.dumps([{k: v for k, v in record.items() if k != "metadata"} for record in records], indent=2))
'''


def run(tmp_path, name, change=None):
    copy = tmp_path / name / REPO.name
    shutil.copytree(REPO, copy, ignore=shutil.ignore_patterns(".git", "__pycache__"))
    if change:
        change(copy / "synthetic_data_kit")
    report = tmp_path / f"{name}.xml"
    env = environment() | {"PYTHONPATH": str(copy)}
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--junitxml", str(report), TEST], cwd=copy, env=env, capture_output=True, text=True, timeout=150)
    return done, report.read_text() if report.exists() else ""


def client(code):
    def change(package):
        with (package / "models/llm_client.py").open("a") as f:
            f.write(CLIENT % code)
    return change


def changed_command(name, code):
    def change(package):
        path = package / "cli.py"
        text = path.read_text()
        at = text.rindex("if __name__ ==")
        path.write_text(text[:at] + COMMAND % (code, name) + text[at:])
    return change


def test_it_passes(tmp_path):
    assert (REPO / TEST).exists()
    done, report = run(tmp_path, "asis")
    assert done.returncode == 0, done.stdout[-1500:]
    assert 'skipped="0"' in report and re.search(r"[1-9]\d* passed", done.stdout)


def test_it_needs_the_endpoint_and_both_providers(tmp_path):
    assert (REPO / TEST).exists()
    cases = {"no endpoint": client(UNREACHABLE), "no api-endpoint": client(WITHOUT % "api-endpoint"), "no vllm": client(WITHOUT % "vllm")}
    for name, (done, _) in zip(cases, together(run, [(tmp_path, name.replace(" ", "_"), change) for name, change in cases.items()])):
        assert done.returncode == 1, f"the test passes with {name}"


def test_it_notices_wrong_results(tmp_path):
    assert (REPO / TEST).exists()
    cases = {"conditioned rows with the ordinary answer": ("create", ORDINARY_EVERYWHERE), "items below the threshold": ("curate", KEEPS_EVERYTHING), "records without metadata": ("save-as", NO_METADATA)}
    for name, (done, _) in zip(cases, together(run, [(tmp_path, command_name, changed_command(command_name, code)) for command_name, code in cases.values()])):
        assert done.returncode == 1, f"the test passes with {name}"
