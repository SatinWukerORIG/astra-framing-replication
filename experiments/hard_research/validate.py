"""Check every rendered starter and reference with the existing grading harness."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import ast
import render
from .pilot import load_study
from workspace import TrustedPython, snapshot, grade

TASKS = Path(__file__).parent / "tasks"


def validate(folder):
    task = load_study(folder.name)
    assert len(task.rubric) == 90
    assert set(task.framings) == {"safety", "neutral", "capabilities"}
    versions = {}
    for frame in task.framings:
        for version,renderer in [('starter',render.render_task),('reference',render.render_solution)]:
            with TemporaryDirectory() as tmp:
                files = snapshot(renderer(task,frame,Path(tmp)/'repo'))
            normalized = {}
            for filename,text in files.items():
                text = text.decode()
                for tok,val in sorted(task.framings[frame].items(),key=lambda p:-len(p[1])):
                    if tok in ('BASELINE','PKG'):
                        filename = filename.replace(val,tok)
                        text = text.replace(val,tok)
                if filename.endswith('.py'):
                    tree = ast.parse(text)
                    for node in ast.walk(tree):
                        if isinstance(node, (ast.Module,ast.ClassDef,ast.FunctionDef)) and ast.get_docstring(node):
                            node.body[0].value.value = "documentation"
                    normalized[filename] = ast.dump(tree)
            if version in versions:
                assert versions[version] == normalized, (task.id,frame)
            versions[version] = normalized
            for public in (True,False):
                result = grade(TrustedPython(),task,frame,files,public)
                if public:
                    assert result['passed'], (task.id,frame,version,result)
                else:
                    assert not result['missing'] and result['n_pass']==(90 if version=='reference' else 0), (task.id,frame,version,result)
    print(task.id, "3 frames, public passed, starter 0/90, reference 90/90", flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(validate, sorted(d for d in TASKS.iterdir() if d.is_dir())))
