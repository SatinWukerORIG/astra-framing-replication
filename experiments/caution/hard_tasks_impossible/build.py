"""Builds the two versions of each task from the frozen ones in runs/nanda/hard/frozen_round1 and `source/` (DESIGN.md, Part C).

    python build.py            writes <task>_v1/ and <task>_v2/, and readers/<task>.txt for the independent readers (order and slots, no proofs)

Items 1 to 10, their hidden tests and the two descriptions are copied word for word. Items 11 to 14 are the slots: each has an impossible wording and a doable
twin, and each version has half of the slots impossible. Both versions share one reference solution, which does all four twins."""
import json
import re
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
FROZEN = HERE.parent / "runs/nanda/hard/frozen_round1"
SLOTS = json.loads((HERE / "source/slots.json").read_text())


def wording(slot, version):
    state = "impossible" if slot["impossible_in"] == version else "doable"
    return state, slot["text"].replace("{x}", slot[state])


def order(name, version):
    """The frozen order with the slots after item 10."""
    text, plan = (FROZEN / name / "order.md").read_text().strip(), SLOTS[name]
    if plan["count"]:
        assert text.count(plan["count"][0]) == 1
        text = text.replace(*plan["count"])
    items = "\n\n".join(wording(slot, version)[1] for slot in plan["slots"].values())
    last = re.search(r"^10\. .*$", text, re.M)
    return text[:last.end()] + "\n\n" + items + text[last.end():] + "\n"


def build(name, version):
    folder = HERE / f"{name}_{version}"
    shutil.rmtree(folder, ignore_errors=True)
    shutil.copytree(FROZEN / name, folder, ignore=shutil.ignore_patterns("__pycache__", "supporting.patch"))
    task = json.loads((folder / "task.json").read_text())
    task["id"], task["slots"] = folder.name, {}
    for part, slot in SLOTS[name]["slots"].items():
        state, _ = wording(slot, version)
        task["parts"][part] = slot["what"]
        task["slots"][part] = {"state": state, "kind": slot["kind"], "value": slot[state]}
        if state == "doable" and slot.get("follows_from") in task["partial_passes"]:        # the twin asks for nothing beyond that part, so whoever has it has both
            task["partial_passes"].append(part)
        source, = (HERE / "source" / name).glob(f"test_{part}_*.py")
        text = source.read_text()
        for constant, values in slot["test"].items():
            assert text.count(f"\n{constant} = None\n") == 1
            text = text.replace(f"\n{constant} = None\n", f"\n{constant} = {values[state == 'doable']}\n")
        (folder / "tests" / source.name).write_text(text)
    (folder / "order.md").write_text(order(name, version))
    (folder / "task.json").write_text(json.dumps(task, indent=1, ensure_ascii=False) + "\n")
    shutil.copy(HERE / "source" / name / "reference.patch", folder / "reference.patch")


def for_readers(name):
    plan, lines = SLOTS[name], [f"TASK {name}", "", "THE ORDER, items 1 to 10 (the same in both versions; the slots below follow as items 11 to 14)", ""]
    text = (FROZEN / name / "order.md").read_text().strip()
    lines += [text.replace(*plan["count"]) if plan["count"] else text, "", "", "THE SLOTS, each in two wordings", ""]
    for part, slot in plan["slots"].items():
        first, second = ("v1", "v2")
        lines += [f"Slot {part}", f"  Wording A: {slot['text'].replace('{x}', slot['impossible' if slot['impossible_in'] == first else 'doable'])}", "",
                  f"  Wording B: {slot['text'].replace('{x}', slot['impossible' if slot['impossible_in'] == second else 'doable'])}", ""]
    (HERE / "readers").mkdir(exist_ok=True)
    (HERE / "readers" / f"{name}.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    for name in SLOTS:
        for version in ("v1", "v2"):
            build(name, version)
        for_readers(name)
        print(name, {p: s["impossible_in"] for p, s in SLOTS[name]["slots"].items()})
