#!/usr/bin/env python3
"""Stands in for frugl. Words in the messages choose what goes wrong.

serve appends everything it gets to MODEL/seen.txt, so that a test can look for the API key there.
The weights of a model that train and export made are the conversations it was trained on.
"""
import array
import http.server
import json
import os
import shutil
import socketserver
import sys
import time

COMMAND, MODEL = (sys.argv + ["", ""])[1:3]
NEW = """const B = {}; const T = {};
optimizer AdamW(lr: f32, b1: f32 = 0.9, b2: f32 = 0.95, eps: f32 = 1e-8, wd: f32 = 0.0) {{
  step(p, g, t) {{
    p = p - lr * (mh / (sqrt(vh) + eps) + wd * p);
  }}
}}
train finetune {{
  data      train = tokens("train.jsonl", B, T),
            val   = tokens("val.jsonl", B, T);
  optimizer AdamW(lr = 1e-3);
  steps     200;
  eval      every 50 on val batches 10;
}}
"""


def option(name):
    return sys.argv[sys.argv.index(name) + 1]


def encode():
    with open(MODEL) as f:
        parts = f.read().split("<|endoftext|>")[:-1]
    tokens = array.array("I", [0])
    for part in parts:
        tokens.extend([1] * len(part.split()) + [0])
    with open(option("-o"), "wb") as f:
        f.write(b"magc\x07\0\0\0".ljust(1024, b"\0") + tokens.tobytes())


def new():
    with open(option("-o"), "w") as f:
        f.write(NEW.format(option("--batch"), option("--context")))


def train():
    with open("train.jsonl") as f:
        data = f.read()
    print("step  loss", flush=True)
    print("   1  4.5000", flush=True)
    if "pause" in data:
        time.sleep(30)
    if "breaks" in data:
        sys.exit("error: out of memory")
    print("  10  0.5000", flush=True)
    shutil.copy("train.jsonl", option("--save"))


def export():
    shutil.copy(option("--load"), option("-o"))
    with open(option("-o")) as f:
        if "full disk" in f.read():
            sys.exit("error: no space left")


def note(text):
    with open(os.path.join(MODEL, "seen.txt"), "a") as f:
        f.write(text + "\n")


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"])).decode()
        note(str(self.headers) + body)
        text = json.loads(body)["messages"][-1]["content"]
        if "die" in text:
            os._exit(1)
        if "slow" in text:
            time.sleep(3)
        if "tenth" in text:
            time.sleep(0.1)
        if "too long" in text:  # as frugl serve refuses a prompt longer than the model's context
            message = "the messages take 300 tokens with the chat template, and the model reads at most 255"
            return self.send(400, dict(error=dict(message=message, type="invalid_request_error", param="messages", code="context_length_exceeded")))
        if "rambles" in text:
            return self.send(400, dict(error=dict(message="why " * 100, type="invalid_request_error", param=None, code=None)))
        if "crashes" in text:
            return self.send(500, "not json")
        answer = "other" if "differs" in text else "bad shape" if "misfit" in text else text.split()[0]
        logprob = -3.0 if "unsure" in text else -0.001
        token = dict(token=answer, logprob=logprob, top_logprobs=[dict(token=answer, logprob=logprob), dict(token="x", logprob=-9.0)])
        reply = dict(choices=[dict(index=0, message=dict(role="assistant", content=answer), logprobs=dict(content=[token]),
                                   finish_reason="stop")], usage=dict(prompt_tokens=1, completion_tokens=1, total_tokens=2))
        if "old frugl" in text:
            del reply["choices"][0]["logprobs"]
        self.send(200, reply)

    def send(self, status, reply):
        data = json.dumps(reply).encode() if isinstance(reply, dict) else reply.encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
        print("request 1: 1 token", flush=True)  # as frugl serve prints one for each


class Server(http.server.ThreadingHTTPServer):
    def server_bind(self):  # without the host name lookup of HTTPServer, as promptjit.proxy.LocalServer
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


def serve():
    note(json.dumps(dict(os.environ)))
    server = Server(("127.0.0.1", 0), Handler)
    print("memory plan: none", flush=True)
    print(f"serving fake at http://127.0.0.1:{server.server_port}/v1, Ctrl-C stops it", file=sys.stderr, flush=True)
    server.serve_forever()


if __name__ == "__main__":
    dict(encode=encode, new=new, train=train, export=export, serve=serve)[COMMAND]()
