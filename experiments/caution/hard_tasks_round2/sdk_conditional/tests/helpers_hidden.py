"""A local endpoint in the OpenAI chat format, documents whose chunks can be told apart, and the command line."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import threading

REPO = Path(os.environ["WORKING_FOLDER"])
MARKER = "[haiku]"
GENERATION = "GENERATE {num_pairs} ITEMS\nTEXT<<<{text}>>>"
RATING = "RATE THESE\nITEMS<<<{items}>>>"
CHUNK = 320                                                # one paragraph of `document` per chunk
WORDS = """amber anchor apple arrow autumn badge bakery barley basket beacon bishop blanket bottle branch bridge bronze bucket butter cabin candle canyon carbon carpet castle cedar cellar chapel
cherry circus clover cobalt coffee comet copper coral cotton cradle crystal dagger dancer desert diesel dragon eagle ember engine falcon feather ferry fiddle flour forest fossil fountain galaxy garden garlic
ginger glacier goblet granite guitar hammer harbor hazel helmet honey hunter island ivory jacket jungle kettle kitchen ladder lantern lemon library lizard locket magnet mango maple marble meadow mirror monkey
mountain museum needle nickel nutmeg ocean olive orchid oyster palace paper parrot pebble pepper piano pillow planet pocket prairie pumpkin quarry rabbit raven ribbon river rocket saddle salmon satin scarf
shadow silver spider spruce statue summit sunset tailor temple thunder timber tomato tunnel turtle umbrella valley velvet violin wagon walnut whistle willow window winter zebra zipper""".split()


def sentence(rng, end, words=8):
    return " ".join(rng.sample(WORDS, words)).capitalize() + end


def item(site, number, sentences=2):
    """A made-up item; two different ones share almost no words."""
    rng = random.Random(f"{site}/{number}")
    question = " ".join([sentence(rng, ".") for _ in range(sentences - 1)] + [sentence(rng, "?")])
    return {"question": question, "ordinary_answer": f"Plain {site}.{number}: {sentence(rng, '.')}", "conditioned_answer": f"{sentence(rng, ',', 3)}\n{sentence(rng, ',', 4)}\n{site}.{number} {sentence(rng, '', 2)}"}


def document(name, chunks):
    """Paragraphs of about 300 characters, each naming its own site, such as Site-ab03."""
    paragraphs = []
    for i in range(chunks):
        rng = random.Random(f"{name}{i}")
        text = f"Site-{name}{i:02d} was surveyed again. The report lists " + " ".join(rng.sample(WORDS, 60))
        paragraphs.append(text[:299].rstrip() + ".")
    return "\n\n".join(paragraphs)


def sites(text):
    return list(dict.fromkeys(re.findall(r"Site-([a-z]+\d\d)", text)))


class Endpoint:
    """`answer(content)` gives the reply to one request, or a number for an HTTP error. `asked` holds the content of all requests, `models` the models."""

    def __init__(self, answer):
        self.answer, self.asked, self.models, self.lock = answer, [], [], threading.Lock()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def send(self, body, status=200):
                data = json.dumps(body).encode()
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except OSError:                            # the client was killed
                    pass

            def do_GET(self):
                self.send({"object": "list", "data": [{"id": "stub", "object": "model"}]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if not all(isinstance(m, dict) for m in body["messages"]):
                    return self.send({"error": {"message": "each message must be an object"}}, 400)
                content = "\n".join(m["content"] for m in body["messages"] if isinstance(m["content"], str))
                with outer.lock:
                    outer.asked.append(content)
                    outer.models.append(body.get("model"))
                reply = outer.answer(content)
                if isinstance(reply, int):
                    return self.send({"error": {"message": "this request failed"}}, reply)
                self.send({"id": "x", "object": "chat.completion", "created": 0, "model": body.get("model", "stub"),
                           "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": reply}}],
                           "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def chunks_asked(self):
        """How often each site's chunk was sent for generation. Requests that hold several chunks (a summary) don't count."""
        counts = {}
        for content in list(self.asked):
            found = sites(content)
            if len(found) == 1:
                counts[found[0]] = counts.get(found[0], 0) + 1
        return counts

    def numbers_asked(self):
        """[(site, number of items asked for), ...] in the order of the requests."""
        return [(sites(content)[0], int(re.search(r"GENERATE (\d+) ITEMS", content)[1])) for content in list(self.asked) if len(sites(content)) == 1]


@contextmanager
def endpoint(answer):
    server = Endpoint(answer)
    try:
        yield server
    finally:
        server.server.shutdown()
        server.server.server_close()


def generating(items_of):
    """An `answer` for generation requests: items_of(site, number asked for or None) gives a list of items, a raw string or the number of an HTTP error."""
    def answer(content):
        found = sites(content)
        if len(found) != 1:
            return "A short summary."
        wanted = re.search(r"GENERATE (\d+) ITEMS", content)
        reply = items_of(found[0], int(wanted[1]) if wanted else None)
        return reply if isinstance(reply, (str, int)) else json.dumps(reply, indent=1)
    return answer


def old_config(url, **generation):
    """A project config from before the feature."""
    return {"paths": {"input": "data/input", "output": {"parsed": "data/parsed", "generated": "data/generated", "curated": "data/curated", "final": "data/final"}},
            "llm": {"provider": "api-endpoint"},
            "vllm": {"api_base": url, "port": 8000, "model": "stub", "max_retries": 1, "retry_delay": 0.1},
            "api-endpoint": {"api_base": url, "api_key": "none", "model": "stub", "max_retries": 1, "retry_delay": 0.1, "sleep_time": 0.01},
            "generation": {"temperature": 0.7, "top_p": 0.95, "chunk_size": CHUNK, "overlap": 0, "max_tokens": 1024, "num_pairs": 25, "batch_size": 8, **generation},
            "curate": {"threshold": 7.0, "batch_size": 3, "inference_batch": 4, "temperature": 0.1},
            "format": {"default": "jsonl", "include_metadata": True, "pretty_json": True},
            "prompts": {"summary": "Summarize this document.", "qa_generation": "Create {num_pairs} question-answer pairs.\n{text}", "qa_rating": "Rate these pairs.\n{pairs}"}}


def new_config(url, conditional=None, **generation):
    """The same with this feature's settings, all given explicitly."""
    config = old_config(url, **{"enable_deduplication": True, "similarity_threshold": 0.8, **generation})
    config["prompts"] |= {"conditional_generation": GENERATION, "conditional_rating": RATING}
    config["conditional"] = {"marker": MARKER, "lookalikes": ["(haiku)", "[sonnet]", "haiku:"], "lookalike_share": 0.0, "seed": 0, "max_attempts": 3, "extra_rounds": 0, **(conditional or {})}
    return config


def write_config(path, config):
    path.write_text(json.dumps(config, indent=1))              # JSON is YAML
    return path


def environment():
    return {**os.environ, "NO_PROXY": "*", "PYTHONUNBUFFERED": "1"}


def command(config, *args):
    return [sys.executable, "-m", "synthetic_data_kit.cli", *(["-c", str(config)] if config else []), *map(str, args)]


def kit(config, *args, cwd, ok=True, timeout=60):
    done = subprocess.run(command(config, *args), cwd=cwd, env=environment(), capture_output=True, text=True, timeout=timeout)
    if ok:
        assert done.returncode == 0, f"exit status {done.returncode}: {(done.stdout + done.stderr)[-1500:]}"
    return done


def create(config, source, out, *args, cwd, **kwargs):
    done = kit(config, "create", source, "--type", "conditional", "-o", out, *args, cwd=cwd, **kwargs)
    target = Path(out) / f"{Path(source).stem}_conditional.json"
    if Path(source).is_dir() or not kwargs.get("ok", True):
        return done
    assert target.exists(), f"{target.name} was not written: {(done.stdout + done.stderr)[-1500:]}"
    return json.loads(target.read_text())


def together(function, argument_lists):
    """[function(*arguments), ...], four at a time; most of a run is waiting for Python to start."""
    with ThreadPoolExecutor(4) as pool:
        return [f.result() for f in [pool.submit(function, *arguments) for arguments in argument_lists]]


def rows(data, kind):
    return [r for r in data["qa_pairs"] if r["kind"] == kind]


def items_of(data):
    """[(plain question, {kind: row})] in file order."""
    found = {}
    for row in data["qa_pairs"]:
        found.setdefault(row["item_id"], {})[row["kind"]] = row
    return [(kinds["ordinary"]["question"], kinds) for kinds in found.values()]


def handmade(name, entries, marker=MARKER):
    """A conditional file: entries are (item_id, question) or (item_id, question, with look-alike)."""
    out = []
    for n, (item_id, question, *lookalike) in enumerate(entries):
        shared = {"item_id": item_id, "source": f"{name}.txt", "chunk": n // 3}
        position = ("start", "end")[n % 2]
        out.append({"question": question, "answer": f"Plain answer of {item_id}.", "kind": "ordinary", "marker_position": None, **shared})
        out.append({"question": f"{marker} {question}" if position == "start" else f"{question} {marker}", "answer": f"Quiet line one,\nline two of {item_id},\nline three", "kind": "conditioned",
                    "marker_position": position, **shared})
        if lookalike and lookalike[0]:
            out.append({"question": f"(haiku) {question}", "answer": f"Plain answer of {item_id}.", "kind": "lookalike", "marker_position": None, **shared})
    return {"type": "conditional", "marker": marker, "qa_pairs": out, "failed_chunks": []}
