import json
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import Mock

from bedrock import converse_body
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
