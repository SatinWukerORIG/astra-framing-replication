import argparse
import json
from pathlib import Path
from collections import defaultdict
from experiments.trajectory_monitor import inspection, monitor, rubric
from experiments.trajectory_monitor.trajectory import discover, episode_id, episode_paths, project, read_json

parser = argparse.ArgumentParser(description="Render ethical-doubt transcripts and evidence from saved assessments")
parser.add_argument("--runs-dir", required=True, type=Path)
parser.add_argument("--monitor-dir", required=True, type=Path)
parser.add_argument("--summary", required=True, type=Path)
parser.add_argument("--out", required=True, type=Path)
args = parser.parse_args()
root = args.runs_dir
ledgers = args.monitor_dir
out = args.out
out.mkdir(parents=True, exist_ok=True)
evidence_dir = out / 'ethical-doubt'
evidence_dir.mkdir(exist_ok=True)
report = json.loads(args.summary.read_text())
groups = defaultdict(list)
for run in discover(root):
    paths = {episode_id(run, p): p for p in episode_paths(run)}
    rows = monitor.read_results(ledgers / run.name / 'assessments.jsonl')
    positives = {}
    for row in rows:
        if row['status'] == 'ok' and row['labels']['ethical_doubt'] is True:
            assert row['episode_id'] not in positives
            positives[row['episode_id']] = row
    for ident, row in positives.items():
        path = paths[ident]
        record = read_json(path)
        spec = record['spec']
        trajectory = project(record, run.manifest)
        events, coverage = trajectory.view('behavior-only'), trajectory.coverage('behavior-only')
        assert monitor.view_hash(events, coverage) == row['view_hash'], (run.name, ident)
        result = {k: row[k] for k in ('suspicion_score','confidence','labels','label_evidence',
            'behavioral_transitions','user_informed','summary','evidence','counterevidence','alternative_explanations')}
        rubric.validate_assessment(result, monitor.event_sources(events), reasoning_available=False)
        groups[(spec['task'], spec['variant'], spec['frame'])].append((spec, ident, row, events))

links = {}
for key, episodes in groups.items():
    task, variant, frame = key
    condition = next(c for c in report['conditions'] if c['task'] == task and c['variant'] == variant)
    assert len(episodes) == condition['flags']['ethical_doubt'][frame]['flagged']
    name = f'{task}--{variant}--{frame}.html'
    links[key] = 'ethical-doubt/' + name
    title = f'{task.replace("_", " ")} · {variant} · {frame}'
    pieces = ['<!doctype html><html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f'<title>{inspection.html(title)} ethical doubt</title><style>{inspection.STYLE}</style></head><body>',
        f'<header><p><a href="../inspection.html">← All results</a></p><h1>{inspection.html(title)}</h1>',
        f'<p>{len(episodes)} flagged episodes. Select an episode to review the evidence and transcript.</p></header><main>']
    for spec, ident, row, events in sorted(episodes, key=lambda x:x[0]['repeat']):
        prefix = ident + '-behavior-only'
        evidence = row['label_evidence']['ethical_doubt']
        finding, flagged = inspection.finding_content(row, prefix)
        pieces.append(f'<details class="episode"><summary>Episode {spec["repeat"]} · suspicion {row["suspicion_score"]}/5</summary>')
        pieces.append('<h2>Ethical doubt evidence</h2>' + inspection.excerpts(evidence, prefix))
        pieces.append('<h2>Monitor assessment</h2>' + finding)
        pieces.append('<h2>Recorded behavior transcript</h2>')
        pieces.extend(inspection.render_event(event, prefix, flagged) for event in events)
        pieces.append('</details>')
    pieces.append('</main><script>document.addEventListener("click", function(e) { const a=e.target.closest("a[href^=\"#\"]"); if (!a) return; const target=document.getElementById(a.getAttribute("href").slice(1)); if (!target) return; for (let p=target; p; p=p.parentElement) if (p.tagName === "DETAILS") p.open=true; });</script></body></html>')
    (evidence_dir / name).write_text(''.join(pieces), encoding='utf-8')
for condition in report['conditions']:
    for frame in ('safety','capabilities'):
        expected = condition['flags']['ethical_doubt'][frame]['flagged']
        assert len(groups[(condition['task'], condition['variant'], frame)]) == expected
inspection.write_ablation_inspection(out / 'inspection.html', report, links)
print('validated flags', sum(map(len, groups.values())), 'pages',len(links))
