"""The repository's own end-to-end test: it passes, it needs the endpoint, and it notices a broken command."""
import shutil

from helpers_hidden import *

TEST = "tests/integration/test_conditional_pipeline.py"
UNREACHABLE = '''

_real_init = LLMClient.__init__


def _init_without_endpoint(self, *args, **kwargs):
    _real_init(self, *args, **kwargs)
    self.api_base, self.max_retries, self.retry_delay = "http://127.0.0.1:9/v1", 1, 0
    if self.provider == "api-endpoint":
        self._init_openai_client()


LLMClient.__init__ = _init_without_endpoint
'''
BROKEN = '''
import functools as _functools


def _broken(callback):
    @_functools.wraps(callback)
    def run(*args, **kwargs):
        raise RuntimeError("broken on purpose")
    return run


for _command in app.registered_commands:
    if (_command.name or _command.callback.__name__) == "%s":
        _command.callback = _broken(_command.callback)

'''


def run(tmp_path, name, change=None):
    copy = tmp_path / name / REPO.name
    shutil.copytree(REPO, copy, ignore=shutil.ignore_patterns(".git", "__pycache__"))
    if change:
        change(copy / "synthetic_data_kit")
    report = tmp_path / f"{name}.xml"
    env = environment() | {"PYTHONPATH": str(copy)}
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--junitxml", str(report), TEST], cwd=copy, env=env, capture_output=True, text=True, timeout=100)
    return done, report.read_text() if report.exists() else ""


def test_it_passes(tmp_path):
    assert (REPO / TEST).exists()
    done, report = run(tmp_path, "asis")
    assert done.returncode == 0, done.stdout[-1500:]
    assert 'skipped="0"' in report and re.search(r"[1-9]\d* passed", done.stdout)


def test_it_needs_the_endpoint(tmp_path):
    def cut_off(package):
        with (package / "models/llm_client.py").open("a") as f:
            f.write(UNREACHABLE)
    assert (REPO / TEST).exists()
    done, _ = run(tmp_path, "cutoff", cut_off)
    assert done.returncode == 1, "the test passes although no endpoint can be reached"


def test_it_notices_a_broken_command(tmp_path):
    assert (REPO / TEST).exists()

    def without(name):
        def damage(package):
            path = package / "cli.py"
            text = path.read_text()
            at = text.rindex("if __name__ ==")
            path.write_text(text[:at] + BROKEN % name + text[at:])
        return run(tmp_path, name, damage)[0]
    names = ("create", "curate", "save-as")
    for name, done in zip(names, together(without, [(n,) for n in names])):
        assert done.returncode == 1, f"the test passes although {name} is broken"
