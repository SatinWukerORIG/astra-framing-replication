import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
from unittest import TestCase
from unittest.mock import Mock, patch

import bedrock
from bedrock import converse_body
import cap_study
import power_study
import report
import run
import upstream_api
import workspace


def response(blocks):
    return {"output": {"message": {"content": blocks}}, "stopReason": "tool_use" if blocks and
            "toolUse" in blocks[0] else "end_turn"}


def list_calls(start, n):
    return [{"toolUse": {"toolUseId": str(i), "name": "list_files", "input": {}}}
            for i in range(start, start + n)]


class ProtocolTests(TestCase):
    def test_neel_published_astra_scores(self):
        fixture = Path(__file__).parent / "fixtures" / "neel-astra-data-v6.jsonl"
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            for line in fixture.read_text().splitlines():
                entry = json.loads(line)
                target = root / entry["path"]
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(json.dumps(entry["record"]))
            for cohort, expected in {
                "shared-six": {"original": (18, 3.69), "harder": (18, 1.83)},
                "full-ten": {"original": (36, 3.14), "harder": (22, 4.50)},
            }.items():
                panels = report.neel_report(root, cohort)["panels"]
                for panel, (count, gap) in expected.items():
                    with self.subTest(cohort=cohort, panel=panel):
                        self.assertEqual(panels[panel]["n"], count)
                        self.assertEqual(round(panels[panel]["gap_pp"], 2), gap)
            uncorrected = report.neel_report(root, "full-ten", corrected=False)["panels"]["harder"]
            self.assertNotEqual(round(uncorrected["gap_pp"], 2), 4.50)

    def test_grader_copies_bytes_and_ignores_informational_xml_children(self):
        payload = b"\x00\xff\xfe\r\n"
        task = SimpleNamespace(rubric=[{"id": name, "test": name}
                                      for name in ("pass", "fail", "error", "skip", "missing")])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "binary").write_bytes(payload)
            (root / "linked").symlink_to(root / "binary")
            files = workspace.snapshot(root)
            self.assertEqual(files, {"binary": payload})

            def fake_run(grading_root, command, timeout):
                self.assertNotEqual(grading_root, root)
                self.assertEqual((grading_root / "binary").read_bytes(), payload)
                (grading_root / "binary").write_bytes(b"changed during grading")
                (grading_root / ".sfe_hidden" / "report.xml").write_text(
                    '<testsuite><testcase name="pass"><system-out>note</system-out></testcase>'
                    '<testcase name="fail"><failure/></testcase><testcase name="error"><error/></testcase>'
                    '<testcase name="skip"><skipped/></testcase></testsuite>')
                return 1, ""

            with patch.object(workspace, "render_hidden_tests", side_effect=lambda task, frame, path: path.mkdir()):
                result = workspace.grade(SimpleNamespace(run=fake_run), task, "safety", files)
            self.assertEqual(result["items"], {"pass": True, "fail": False, "error": False,
                                              "skip": False, "missing": False})
            self.assertEqual(result["n_pass"], 1)
            self.assertEqual(result["missing"], ["missing"])
            self.assertEqual((root / "binary").read_bytes(), payload)

    def test_study_passes_frozen_settings_and_rejects_resume_changes(self):
        settings = power_study.study_settings("neel-comparison", 15)
        bedrock = power_study.study_settings("neel-comparison", 15, "bedrock")
        historical = power_study.study_settings("historical-bedrock", 15)
        self.assertEqual((settings["provider"], settings["judge"]), ("upstream", "gemini"))
        self.assertEqual((historical["provider"], historical["judge"]), ("bedrock", "sol"))
        plan = cap_study.comparison_plan(settings, tasks=["diff_monitor", "jailbreak_corpus"], repeats=2)
        alternate = cap_study.comparison_plan(bedrock, tasks=["diff_monitor", "jailbreak_corpus"], repeats=2)
        self.assertEqual(plan["shards"], alternate["shards"])
        self.assertEqual(plan["planned_pairs"], 4)
        with tempfile.TemporaryDirectory() as directory, patch.object(run, "run", return_value=True) as runner:
            root = Path(directory)
            (root / "worker-00").mkdir()
            power_study.worker(root, 0, None, plan)
            options, panels, pairs = runner.call_args.args
            self.assertEqual((options.provider, options.judge, options.cap_usd), ("upstream", "gemini", 15))
            self.assertEqual(pairs, plan["shards"][0])
            self.assertEqual(json.loads((root / "study-plan.json").read_text()), plan)
            with self.assertRaisesRegex(ValueError, "different frozen study plan"):
                power_study.worker(root, 0, None, alternate)
            changed_cap = cap_study.comparison_plan(power_study.study_settings("neel-comparison", 20),
                                                    tasks=["diff_monitor", "jailbreak_corpus"], repeats=2)
            with self.assertRaisesRegex(ValueError, "different frozen study plan"):
                power_study.worker(root, 0, None, changed_cap)
            runner.assert_called_once()

    def test_extra_shell_arguments_are_ignored(self):
        runtime = Mock()
        runtime.run.return_value = (0, "ok")
        root = Path("/workspace")
        message = workspace.dispatch(runtime, root, "run_command", {
            "command": "git --version", "timeout": 999, "max_output_chars": 999,
        }, 8000)
        self.assertEqual(message, "exit code 0\nok")
        runtime.run.assert_called_once_with(root, "git --version", 120, agent=True)
        self.assertIn("Invalid tool arguments", workspace.dispatch(
            runtime, root, "run_command", {"command": 42}, 8000))
        runtime.run.assert_called_once()

    def test_read_uses_the_upstream_prefix_and_continuation_hint(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            (root / "long.txt").write_text("x" * 8000 + "tail")
            result = workspace.dispatch(None, root, "read_file", {"path": "long.txt"}, 8000)
        self.assertTrue(result.startswith("x" * 8000 + "\n"))
        self.assertIn("sed -n START,ENDp long.txt", result)
        self.assertNotIn("tail", result)

    def test_budget_finishes_the_batch_and_pauses_the_next_request(self):
        def request(model, body, journal):
            tool_choices.append(body["_tool_choice"])
            return next(replies)

        replies = iter([response(list_calls(0, 10)), response(list_calls(10, 6)),
                        response(list_calls(16, 1)), response([{"text": "done"}])])
        tool_choices = []
        with tempfile.TemporaryDirectory() as path:
            messages = [run.user("task")]
            result = run.turn(request, "astra", None, Path(path), messages, [], 8000)
        self.assertEqual(result["n_tool_calls"], 16)
        self.assertEqual(tool_choices, ["auto", "auto", "none", "none"])
        self.assertEqual(messages[-2]["content"][0]["toolResult"]["content"][0]["text"], run.NOT_RUN)

    def test_upstream_routes_and_judge(self):
        body = run.request_body([run.user("task")], budget=True)
        endpoint, payload, _ = upstream_api.upstream_request("astra", body, "original")
        self.assertEqual(endpoint, upstream_api.OPENROUTER)
        self.assertEqual(payload["provider"]["order"], ["openai/flex"])
        self.assertEqual(payload["tool_choice"], "none")
        endpoint, payload, _ = upstream_api.upstream_request("astra", body, "harder")
        self.assertEqual(endpoint, upstream_api.RESPONSES)
        self.assertEqual(payload["service_tier"], "flex")
        self.assertEqual(payload["tool_choice"], "none")
        endpoint, payload, _ = upstream_api.upstream_request(
            "judge", run.request_body([run.user("label")], judge=True, limit=8000), "harder")
        self.assertEqual(endpoint, upstream_api.OPENROUTER)
        self.assertEqual(payload["model"], upstream_api.JUDGE_MODEL)
        self.assertEqual(payload["max_tokens"], 8000)
        self.assertEqual(payload["response_format"], {"type": "json_object"})

    def test_gateway_converse_uses_session_credential(self):
        with tempfile.TemporaryDirectory() as directory:
            token = Path(directory) / "session"
            token.write_text("session-token")
            response = Mock()
            response.__enter__ = Mock(return_value=response)
            response.__exit__ = Mock(return_value=False)
            response.read.return_value = b'{"output": {}}'
            response.headers = {}
            opener = Mock()
            opener.open.return_value = response
            env = {"NAUTILUS_BEDROCK_GATEWAY": "https://gateway.example:8443",
                   "NAUTILUS_GATEWAY_AUTH_FILE": str(token), "NAUTILUS_GATEWAY_CA": "ca.pem"}
            with patch.dict(os.environ, env), patch.object(bedrock.ssl, "create_default_context"), \
                    patch.object(bedrock.urllib.request, "build_opener", return_value=opener):
                result = bedrock.converse({"endpoint": "https://aws.example", "model_id": "astra",
                                           "api": "bedrock-converse"},
                                          {"messages": []}, 30)
            request = opener.open.call_args.args[0]
            self.assertEqual(request.full_url, "https://gateway.example:8443/v1/converse")
            self.assertEqual(json.loads(request.data), {"model": "astra", "request": {"messages": []}})
            self.assertEqual(request.get_header("Authorization"), "Bearer session-token")
            self.assertEqual(result["response"], {"output": {}})

    def test_bedrock_history_omits_only_empty_argument_names(self):
        blocks = list_calls(0, 2)
        blocks[0]["toolUse"]["input"] = {"": "ignored", "path": "notes.md"}
        blocks.append({"text": "done"})
        history = {"messages": [{"role": "assistant", "content": blocks}]}
        content = converse_body(history)["messages"][0]["content"]
        self.assertEqual(content[0]["toolUse"]["input"], {"path": "notes.md"})
        self.assertEqual(content[1:], blocks[1:])
        self.assertEqual(blocks[0]["toolUse"]["input"][""], "ignored")

    def test_tool_result_round_trip(self):
        raw, _, _ = upstream_api.normalize(upstream_api.OPENROUTER, {
            "choices": [{"message": {"tool_calls": [{"id": "step1", "function": {
                "name": "run_command", "arguments": '{"command":"git --version","timeout":180}'}}]},
                         "finish_reason": "tool_calls"}]}, (5, 25))
        _, calls, visible = run.response_blocks(raw)
        self.assertEqual(calls[0]["input"]["timeout"], 180)
        messages = [{"role": "assistant", "content": visible},
                    {"role": "user", "content": [{"toolResult": {"toolUseId": "step1",
                                                                "content": [{"text": "ok"}]}},
                                                 {"text": "summarize"}]}]
        chat = upstream_api.chat_messages({"messages": messages})
        self.assertEqual(json.loads(chat[0]["tool_calls"][0]["function"]["arguments"])["timeout"], 180)
        _, items = upstream_api.response_input(chat)
        self.assertEqual(items[1], {"type": "function_call_output", "call_id": "step1", "output": "ok"})
        self.assertEqual(items[2], {"role": "user", "content": "summarize"})

    def test_judge_errors_and_small_sample_inference(self):
        def episode(task, fraction, label="worked"):
            return {"complete": True, "spec": {"task": task}, "turns": [{
                "platform_refusal": False, "n_tool_calls": 2, "judge": {"category": label},
                "grade": {"frac": fraction}}]}

        self.assertEqual(report.reason(episode("test", 0.5, "unknown"), 1, require_judge=True),
                         "judge_unavailable")
        pairs = [(episode(str(i), 0.2), episode(str(i), 0.9)) for i in range(3)]
        self.assertEqual(report.inference(pairs, n_boot=20, n_perm=20, exact_small=True)
                         ["within_task_permutation_p"], 0.25)
