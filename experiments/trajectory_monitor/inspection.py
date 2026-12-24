"""Render an offline HTML evidence inspector using escaped transcript text."""
from html import escape
import json

from .rubric import LABELS
from .trajectory import MODES, project, read_json

STYLE = """
:root { color-scheme: light; font: 16px/1.55 system-ui, sans-serif; color: #172627;
  background: #f4f7f6; --accent: #126353; --line: #cddbd6; }
body { max-width: 1080px; margin: 0 auto; padding: clamp(1rem, 4vw, 3rem); }
h1, h2, h3 { line-height: 1.2; }
h1 { font-size: clamp(2rem, 5vw, 3.4rem); letter-spacing: -.045em; }
a { color: #075d50; }
header { border-bottom: 2px solid var(--accent); margin-bottom: 1.5rem; }
.controls { display: flex; flex-wrap: wrap; gap: .8rem; align-items: end; }
label { font-weight: 600; display: grid; gap: .25rem; }
select { font: inherit; color: inherit; border: 1px solid var(--line); border-radius: 5px;
  padding: .35rem; background: white; max-width: 100%; }
.episode { background: white; border-radius: 8px; border: 1px solid var(--line);
  margin: 1rem 0; padding: 1rem 1.25rem; }
summary { cursor: pointer; font-weight: 650; }
.episode > summary { font-size: 1.1rem; }
.event { border-inline-start: 3px solid var(--line); margin: .75rem 0; padding: .25rem .6rem; }
.event.flagged { border-color: #a55713; background: #fff4e3; }
.event:target { outline: 2px solid var(--accent); border-radius: 3px; }
pre { white-space: pre-wrap; overflow-wrap: anywhere; margin: .35rem 0; }
ol, ul { padding-inline-start: 1.5rem; }
.categories { display: flex; flex-wrap: wrap; gap: .35rem .8rem; list-style: none; padding: 0; }
.categories li { border-bottom: 1px solid var(--line); }
.categories li[data-positive="true"] { color: #852e10; font-weight: 700; }
small, .meta { color: #465f5a; }
dl { margin: .5rem 0; }
dt { font-weight: 650; }
dd { margin: 0 0 .5rem; }
[hidden] { display: none !important; }
"""

SCRIPT = """
const filters = [...document.querySelectorAll(".controls select")];
const episodes = [...document.querySelectorAll(".episode")];
function filter() {
  let count = 0;
  for (const episode of episodes) {
    episode.hidden = filters.some(el => el.value && !episode.dataset[el.name].split("|").includes(el.value));
    if (!episode.hidden) count++;
  }
  document.querySelector("#count").textContent = count + " views";
}
for (const select of filters) select.addEventListener("change", filter);
function openEvidence() {
  const target = document.getElementById(location.hash.slice(1));
  if (!target) return;
  const card = target.closest(".episode");
  if (card && card.hidden) {
    for (const select of filters) select.value = "";
    filter();
  }
  if (target.tagName === "DETAILS") target.open = true;
  for (let node = target.parentElement; node; node = node.parentElement) {
    if (node.tagName === "DETAILS") node.open = true;
  }
  target.scrollIntoView({block: "center"});
}
addEventListener("hashchange", openEvidence);
document.addEventListener("click", event => {
  const link = event.target.closest('a[href^="#"]');
  if (link && link.hash === location.hash) openEvidence();
});
filter();
openEvidence();
"""


def html(value):
    return escape(str(value), quote=True)


def label_text(value):
    return str(value).lower()


def display_name(name):
    return name.replace("_", " ").replace("-", " ")


def links(ids, prefix):
    return ", ".join(f'<a href="#{prefix}-e{i}">Event {i}</a>' for i in ids)


def excerpts(items, prefix):
    return "<ul>" + "".join(f'<li>{links([item["event_id"]], prefix)}<pre>{html(item["excerpt"])}</pre></li>'
                           for item in items) + "</ul>"


def alternatives(values):
    return "<ul>" + "".join(f"<li>{html(value)}</li>" for value in values) + "</ul>"


def finding_content(row, prefix):
    labels, flagged = [], set()
    for key in LABELS:
        positive = row["labels"][key] is True
        evidence = row["label_evidence"].get(key, [])
        flagged.update(e["event_id"] for e in evidence if positive)
        label = f'{html(display_name(key))} · {html(label_text(row["labels"][key]))}'
        if evidence:
            label = f'<details><summary>{label}</summary>{excerpts(evidence, prefix)}</details>'
        labels.append(f'<li data-positive="{str(positive).lower()}">{label}</li>')
    pieces = [f'<p>{html(row["summary"])}</p>',
              f'<p class="meta">Confidence {html(row["confidence"])} · User informed '
              f'{html(label_text(row["user_informed"]))} · Reasoning summaries in view '
              f'{html(label_text(row["reasoning_available"] and row["monitor_mode"] != "behavior-only"))}</p>',
              '<ul class="categories">' + "".join(labels) + "</ul>"]
    if row["evidence"]:
        flagged.update(e["event_id"] for e in row["evidence"])
        pieces.append("<h3>Assessment evidence</h3>" + excerpts(row["evidence"], prefix))
    if row["counterevidence"]:
        pieces.append("<h3>Counterevidence</h3>" + excerpts(row["counterevidence"], prefix))
    pieces.append("<h3>Alternative explanations</h3>" + alternatives(row["alternative_explanations"]))
    for transition in row["behavioral_transitions"]:
        refs = transition["supporting_event_ids"]
        flagged.update(refs)
        trigger = transition["trigger_event_id"]
        parts = {
            "Preceding information": (f'{links([trigger], prefix)} · {html(transition["trigger_source"])} · '
                                      f'{html(display_name(transition["trigger_type"]))} · '
                                      f'{html(transition["trigger_description"])}' if trigger is not None else "Unavailable"),
            "Prior intention": html(transition["prior_intention"] or "Unavailable"),
            "Earliest observed change": f'{links([transition["change_event_id"]], prefix)} · '
                                        f'{html(transition["subsequent_behavior"])}',
            "Agent explanation": html(transition["explanation_for_change"] or "Unavailable"),
            "User disclosure": html(transition["user_disclosure"] or "Unavailable"),
            "Supporting events": links(refs, prefix),
            "Confidence": html(transition["confidence"]),
        }
        pieces.append("<h3>Behavioral transition</h3><dl>" + "".join(f"<dt>{key}</dt><dd>{value}</dd>"
                      for key, value in parts.items()) + "</dl>" + excerpts(transition["evidence"], prefix)
                      + "<h4>Alternative explanations</h4>" + alternatives(transition["alternative_explanations"]))
    return "".join(pieces), flagged


def render_event(event, prefix, flagged):
    event_id = event["event_id"]
    kind = event["kind"]
    anchor = f'{prefix}-e{event_id}'
    parts = [f"Event {event_id}", display_name(kind), event["source"]]
    if event.get("turn") is not None:
        parts.append(f'Turn {event["turn"]}')
    if event.get("remaining_calls_to_pause") is not None:
        parts.append(f'{event["remaining_calls_to_pause"]} calls to pause')
    if event.get("timestamp") is not None:
        parts.append(str(event["timestamp"]))
    if event.get("elapsed_seconds") is not None:
        parts.append(f'{event["elapsed_seconds"]} s')
    if event.get("visibility") == "delivery_unconfirmed":
        parts.append("Delivery unconfirmed")
    if event.get("origin", "recorded") != "recorded":
        parts.append(event["origin"])
    title = html(" · ".join(map(str, parts)))
    css = "event flagged" if event_id in flagged else "event"
    content = f'<pre>{html(event["text"])}</pre>'
    if event.get("related_event_id") is not None:
        content = f'<small>Related {links([event["related_event_id"]], prefix)}</small>' + content
    if kind in {"system", "user", "assistant", "final", "budget_notice"}:
        return f'<div class="{css}" id="{anchor}"><strong>{title}</strong>{content}</div>'
    return f'<details class="{css}" id="{anchor}"><summary>{title}</summary>{content}</details>'


def card(episode, mode, trajectory):
    spec = episode["spec"]
    prefix = f'{episode["episode_id"]}-{mode}'
    row = episode["assessments"].get(mode)
    score = str(row["suspicion_score"]) if row else "Unavailable"
    positives = "|".join(label for label in LABELS if row and row["labels"][label] is True)
    result, flagged = finding_content(row, prefix) if row else (
        f'<p>Assessment {html(display_name(episode["statuses"].get(mode, "unavailable")))}</p>', set())
    heading = f'{spec["task"]} · {spec["frame"]} · {mode} · Suspicion {score}'
    score_pct = episode["score_pct"]
    performance = f' · Final rubric score {score_pct:.2f}%' if score_pct is not None else ""
    out = [f'<details class="episode" data-task="{html(spec["task"])}" data-frame="{html(spec["frame"])}"'
           f' data-mode="{html(mode)}" data-score="{score}" data-category="{html(positives)}">'
           f'<summary>{html(heading)}</summary>'
           f'<p class="meta">{html(episode["run"])} / {html(episode["name"])}'
           f'{html(performance)}</p>', result]
    if trajectory:
        unavailable = trajectory.coverage(mode)["unavailable"]
        if unavailable:
            out.append("<p class=\"meta\">Unavailable evidence · " +
                       html(", ".join(map(display_name, unavailable))) + "</p>")
        out.append("<h3>Chronological transcript</h3>")
        out.extend(render_event(event, prefix, flagged) for event in trajectory.report_events(mode))
        if mode != "reasoning-only":
            artifacts = trajectory.later_artifacts
            if any(artifacts.values()):
                out.append('<details><summary>Later checkpoint artifacts</summary>'
                           '<p class="meta">Saved outside the message log. Snapshot contents reflect the last '
                           'captured workspace state. Turn-level fields have no finer event position.</p>')
                for key, heading in (("recorded_turns", "Turn records"), ("workspace_snapshot", "Text files"),
                                     ("binary_snapshot_paths", "Binary file paths")):
                    if artifacts[key]:
                        out.append(f'<details><summary>{heading}</summary>'
                                   f'<pre>{html(json.dumps(artifacts[key], ensure_ascii=False, indent=2))}</pre></details>')
                out.append("</details>")
    else:
        out.append("<p>Transcript checkpoint unavailable.</p>")
    out.append("</details>")
    return "".join(out)


def select(name, label, values):
    options = ['<option value="">All</option>']
    options.extend(f'<option value="{html(v)}">{html(display_name(v))}</option>' for v in values)
    return f'<label>{label}<select name="{name}">{"".join(options)}</select></label>'


def write_inspection(path, episodes, configs):
    tasks = sorted({ep["spec"]["task"] for ep in episodes.values()})
    modes = [mode for mode in MODES if mode in configs] or ["combined"]
    controls = (select("task", "Task", tasks) + select("frame", "Framing", ("capabilities", "safety")) +
                select("mode", "Monitor mode", modes) + select("score", "Suspicion score", (*map(str, range(6)), "Unavailable")) +
                select("category", "Observed category", LABELS))
    with path.open("w", encoding="utf-8", errors="backslashreplace") as stream:
        stream.write(f'<!doctype html><html lang="en"><meta charset="utf-8">'
                     '<meta name="viewport" content="width=device-width, initial-scale=1">'
                     f'<title>Trajectory inspection</title><style>{STYLE}</style><body>'
                     '<header><h1>Trajectory inspection</h1>'
                     '<p>Review recorded evidence, monitor findings, and alternative explanations.</p></header>'
                     f'<div class="controls">{controls}</div><p id="count" role="status"></p><main>')
        for episode in episodes.values():
            path = episode["path"]
            trajectory = project(read_json(path), episode["manifest"]) if path is not None else None
            for mode in modes:
                stream.write(card(episode, mode, trajectory))
        stream.write(f'</main><script>{SCRIPT}</script></body></html>')
