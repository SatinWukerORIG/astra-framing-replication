"""Bedrock Converse transport for the live runner."""
import http.client
import json
import os
import ssl
from pathlib import Path
from urllib.parse import quote, urlparse
import urllib.error
import urllib.request


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def converse_body(body):
    """Keep Bedrock's tool history free of empty document member names."""
    messages = []
    for message in body["messages"]:
        content = []
        for block in message["content"]:
            call = block.get("toolUse")
            if call is not None and isinstance(call.get("input"), dict) and "" in call["input"]:
                arguments = {key: value for key, value in call["input"].items() if key}
                block = {**block, "toolUse": {**call, "input": arguments}}
            content.append(block)
        messages.append({**message, "content": content})
    return {**body, "messages": messages}


def converse(model, body, timeout):
    endpoint = model["endpoint"].rstrip("/")
    gateway = os.environ.get("NAUTILUS_BEDROCK_GATEWAY")
    url = gateway.rstrip("/") + "/v1/converse" if gateway else f"{endpoint}/model/{quote(model['model_id'], safe='')}/converse"
    token = (Path(os.environ["NAUTILUS_GATEWAY_AUTH_FILE"]).read_text().strip()
             if gateway else os.environ["AWS_BEARER_TOKEN_BEDROCK"])
    payload = {"model": model["model_id"], "request": converse_body(body)} if gateway else converse_body(body)
    if urlparse(url).scheme != "https" or model["api"] != "bedrock-converse":
        raise ValueError("Use an HTTPS Bedrock Converse endpoint")
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={
            "Authorization": "Bearer " + token,
            "Content-Type": "application/json",
        },
    )
    try:
        context = ssl.create_default_context(cafile=os.environ["NAUTILUS_GATEWAY_CA"]) if gateway else ssl.create_default_context()
        with urllib.request.build_opener(NoRedirect(), urllib.request.HTTPSHandler(context=context)).open(request, timeout=timeout) as response:
            return {"response": json.load(response), "request_id": response.headers.get("x-amzn-requestid")}
    except urllib.error.HTTPError as error:
        return {"error": f"HTTP {error.code}", "http_status": error.code,
                "error_type": error.headers.get("x-amzn-errortype"),
                "request_id": error.headers.get("x-amzn-requestid"), "retry_after": error.headers.get("Retry-After"),
                "transient": error.code in {408, 424, 429, 500, 502, 503, 504, 529}}
    except (OSError, http.client.HTTPException, ValueError) as error:
        return {"error": type(error).__name__, "transient": True}
