#!/usr/bin/env python3
"""Stands in for `frugl serve MODEL --port 0`. Words in the message choose what goes wrong.

It appends everything it gets to MODEL/seen.txt, so that a test can look for the API key there.
"""
import http.server
import json
import os
import sys
import time

MODEL = sys.argv[2]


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
        answer = "other" if "differs" in text else "bad shape" if "misfit" in text else text.split()[0]
        logprob = -3.0 if "unsure" in text else -0.001
        token = dict(token=answer, logprob=logprob, top_logprobs=[dict(token=answer, logprob=logprob), dict(token="x", logprob=-9.0)])
        reply = dict(choices=[dict(index=0, message=dict(role="assistant", content=answer), logprobs=dict(content=[token]),
                                   finish_reason="stop")], usage=dict(prompt_tokens=1, completion_tokens=1, total_tokens=2))
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


note(json.dumps(dict(os.environ)))
server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
print("memory plan: none", flush=True)
print(f"serving fake at http://127.0.0.1:{server.server_port}/v1, Ctrl-C stops it", file=sys.stderr, flush=True)
server.serve_forever()
