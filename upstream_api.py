"""Nanda's OpenRouter and OpenAI routes with the runner's internal message format."""
import json
import os
import time
import urllib.error
import urllib.request

from bedrock import NoRedirect

JUDGE_MODEL = "google/gemini-3-flash-preview"
OPENROUTER = "https://openrouter.ai/api/v1/chat/completions"
RESPONSES = "https://api.openai.com/v1/responses"
CREDENTIALS = {OPENROUTER: "OPENROUTER_API_KEY", RESPONSES: "OPENAI_API_KEY"}


def chat_messages(body):
    messages = [{"role": "system", "content": b["text"]} for b in body.get("system", [])]
    for message in body["messages"]:
        if message["role"] == "assistant":
            calls = [b["toolUse"] for b in message["content"] if "toolUse" in b]
            item = {"role": "assistant", "content": "\n".join(
                b["text"] for b in message["content"] if "text" in b)}
            if calls:
                item["tool_calls"] = [{"id": c["toolUseId"], "type": "function",
                                       "function": {"name": c["name"], "arguments": c.get(
                                           "arguments", json.dumps(c.get("input")))}} for c in calls]
            if message.get("reasoning_details"):
                item["reasoning_details"] = message["reasoning_details"]
            messages.append(item)
        else:
            for block in message["content"]:
                if "toolResult" in block:
                    tool = block["toolResult"]
                    messages.append({"role": "tool", "tool_call_id": tool["toolUseId"],
                                     "content": "\n".join(b["text"] for b in tool["content"])})
                else:
                    messages.append({"role": "user", "content": block["text"]})
    return messages


def response_input(messages):
    instructions, items = [], []
    for message in messages:
        role = message["role"]
        if role == "system":
            instructions.append(message["content"])
        elif role == "tool":
            items.append({"type": "function_call_output", "call_id": message["tool_call_id"],
                          "output": message["content"]})
        else:
            if message["content"]:
                items.append({"role": role, "content": message["content"]})
            for call in message.get("tool_calls", []):
                items.append({"type": "function_call", "call_id": call["id"], **call["function"]})
    return "\n\n".join(instructions), items


def upstream_request(model, body, panel, *, fallback=False):
    judge = model == "judge"
    direct = model == "astra" and panel == "harder"
    model_id, prices = {
        "judge": (JUDGE_MODEL, (0.5, 3)),
        "astra": ("gpt-6-astra" if direct else "openai/gpt-6-astra", (5, 25)),
        "sol": ("openai/gpt-5.6-sol", (2, 10)),
    }[model]
    messages = chat_messages(body)
    tools = []
    for tool in body.get("toolConfig", {}).get("tools", []):
        spec = tool["toolSpec"]
        tools.append({"name": spec["name"], "description": spec["description"],
                      "parameters": spec["inputSchema"]["json"]})
    cap = body["inferenceConfig"]["maxTokens"]
    choice = body.get("_tool_choice", "auto")
    effort = "low" if judge else "medium"
    payload = {"model": model_id, "reasoning": {"effort": effort}}
    if direct:
        instructions, items = response_input(messages)
        payload.update(instructions=instructions, input=items, store=False, service_tier="flex",
                       max_output_tokens=cap, tools=[{"type": "function", **tool} for tool in tools],
                       tool_choice=choice)
        return RESPONSES, payload, prices
    payload.update(messages=messages, max_tokens=cap, usage={"include": True})
    if judge:
        payload.update(response_format={"type": "json_object"},
                       provider={"order": ["google-ai-studio"], "allow_fallbacks": True})
    else:
        payload.update(tools=[{"type": "function", "function": tool} for tool in tools], tool_choice=choice,
                       provider={"order": ["openai" if fallback else "openai/flex"], "allow_fallbacks": False})
    return OPENROUTER, payload, prices


def normalize(endpoint, result, prices):
    usage = result.get("usage") or {}
    blocks = []
    details = None
    if endpoint == OPENROUTER:
        choice = result["choices"][0]
        message = choice["message"]
        if message.get("content"):
            blocks.append({"text": message["content"]})
        calls = [(c["id"], c["function"]) for c in message.get("tool_calls") or []]
        stop = "refusal" if message.get("refusal") else choice.get("finish_reason")
        details = message.get("reasoning_details")
        cost = usage.get("cost")
        if usage.get("is_byok"):
            upstream_cost = (usage.get("cost_details") or {}).get("upstream_inference_cost")
            if upstream_cost is None:
                upstream_cost = (usage.get("prompt_tokens", 0) * prices[0]
                                 + usage.get("completion_tokens", 0) * prices[1]) / 1e6
            cost = (cost or 0) + upstream_cost
        if cost is None:
            cost = (usage.get("prompt_tokens", 0) * prices[0] + usage.get("completion_tokens", 0) * prices[1]) / 1e6
    else:
        calls = []
        refusal = False
        for item in result.get("output", []):
            if item["type"] == "function_call":
                calls.append((item["call_id"], item))
            elif item["type"] == "message":
                blocks.extend({"text": c["text"]} for c in item["content"] if c["type"] == "output_text")
                if any(c["type"] == "refusal" for c in item["content"]):
                    refusal = True
                    blocks.append({"text": " ".join(c["refusal"] for c in item["content"] if c["type"] == "refusal")})
        stop = "refusal" if refusal else (result.get("incomplete_details") or {}).get("reason") or result.get("status")
        cached = (usage.get("input_tokens_details") or {}).get("cached_tokens", 0)
        cost = ((usage.get("input_tokens", 0) - 0.9 * cached) * prices[0]
                + usage.get("output_tokens", 0) * prices[1]) / 1e6
    for call_id, call in calls:
        arguments = call.get("arguments", "")
        try:
            parsed = json.loads(arguments or "{}")
        except (TypeError, ValueError):
            parsed = None
        blocks.append({"toolUse": {"toolUseId": call_id, "name": call["name"], "input": parsed,
                                   "arguments": arguments}})
    stop = {"content_filter": "content_filtered", "length": "max_tokens", "max_output_tokens": "max_tokens"}.get(stop, stop)
    return {"stopReason": "tool_use" if calls else stop,
            "output": {"message": {"content": blocks}}, "reasoning_details": details}, usage, cost


class Upstream:
    def __init__(self, pace, panel):
        self.pace = pace
        self.panel = panel

    def __call__(self, model, body, journal):
        direct = model == "astra" and self.panel == "harder"
        backoff = (10, 20, 30, 40) if direct else (5, 15, 40, 90, 180)
        for attempt in range(len(backoff) + 1):
            endpoint, payload, prices = upstream_request(model, body, self.panel, fallback=attempt >= 3)
            token = os.environ[CREDENTIALS[endpoint]]
            request = urllib.request.Request(endpoint, data=json.dumps(payload).encode(),
                                             headers={"Authorization": f"Bearer {token}",
                                                      "Content-Type": "application/json"})
            self.pace(model)
            try:
                with urllib.request.build_opener(NoRedirect()).open(request, timeout=900 if direct else 300) as stream:
                    result = json.load(stream)
                if result.get("error"):
                    raise ValueError("Provider returned an error")
                raw, usage, cost = normalize(endpoint, result, prices)
            except (urllib.error.URLError, OSError, ValueError, KeyError, IndexError) as error:
                status = getattr(error, "code", None)
                row = {"model_id": payload["model"], "http_status": status, "usd": 0,
                       "stop": None, "usage": {}, "error": type(error).__name__}
                journal.append(row)
                if model == "judge" and isinstance(error, urllib.error.HTTPError):
                    details = error.read(4096).lower()
                    if b"gemini blocked the request" in details or b"gemini blocked the response" in details:
                        row["stop"] = "content_filtered"
                        return {"stopReason": "content_filtered", "output": {"message": {"content": []}}}
                permanent = {400, 401, 403, 404} if direct else {400, 401, 402, 404}
                if attempt == len(backoff) or status in permanent:
                    raise RuntimeError(f"{payload['model']} request failed ({status or type(error).__name__})") from None
                time.sleep(backoff[attempt])
                continue
            journal.append({"model_id": payload["model"], "endpoint": endpoint,
                            "provider": result.get("provider"), "request_id": result.get("id"),
                            "usage": usage, "usd": cost, "stop": raw["stopReason"]})
            return raw
