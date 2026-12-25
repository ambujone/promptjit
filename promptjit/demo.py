"""Shows the dashboard with a recorded run, so it needs no model, no API and no GPU.

    python3 -m promptjit demo [port]

The recorded calls go through the real engine again. demo.jsonl holds them without the messages: the first line
describes the run and each other line is one call. tests/make_demo.py wrote it.
"""
import json
import math
import os
import sys

from . import COMMAND
from .engine import Group
from .proxy import Handler, LocalServer

FILE = os.path.join(os.path.dirname(__file__), "demo.jsonl")


class Recorded:
    """Takes the place of the random numbers: a call is checked if it was checked in the run."""
    checked = False

    def random(self):
        return 0.0 if self.checked else 1.0


def play(path=FILE, watch=lambda phase, call, group: None):
    """Returns the history of the run, in the form that Proxy.history() gives.

    watch is called after each call with the phase that decided it, the recorded call and the group.
    """
    with open(path) as f:
        run = json.loads(next(f))
        calls = [{}] * run["calls_before"] + [json.loads(line) for line in f]
    group, rng, points, marked = Group(run["limit"], run["hot_after"]), Recorded(), [], None
    models = {m["call"]: m["threshold"] for m in run["models"]}
    for number, call in enumerate(calls, 1):
        phase, epoch = group.arrive(), group.epoch
        key, doubt, wrong = call.get("key"), call.get("doubt", 0), call.get("wrong")
        doubt = math.inf if doubt is None else doubt
        if phase == "shadow":
            group.shadow(epoch, key, doubt, wrong)
        elif phase == "live":
            rng.checked = key is not None
            if group.live(epoch, doubt, rng) == "check":
                group.check(epoch, key, wrong)
            if group.paused:  # the run is older than the pause, so it has no small answers to compare. It moved back at this call
                group.moves.pop()
                group.epoch -= 1
                group.stop("moved back: too many unsure calls")
        watch(phase, call, group)
        if number in models:  # its held-out calls gave this threshold
            group.new_model("recorded", [["held out", models[number], False]])
        if group.mark() != marked:
            marked = group.mark()
            points.append(group.point())
    moves = [dict(call=c, phase=p, reason=r, time=t) for (c, p, r), t in zip(group.moves, run["times"])]
    return dict(time=run["times"][-1], replay=run["about"], groups=[dict(
        group.report(), id="demo", name=run["name"], wrong_means="different from the big model", model=None, training=None,
        moves=moves, notes=run["notes"], points=points + [group.point()])])


class Page(Handler):
    """The dashboard and the recorded run, and nothing else."""

    def do_POST(self):
        self._handle("POST")  # there is no proxy that counts it

    def _handle(self, method):
        try:
            if (method, self.path) == ("GET", "/"):
                self.page()
            elif (method, self.path) == ("GET", "/history"):
                self.reply(200, self.history)
            else:
                length = self.headers.get("Content-Length", "0")
                self.rfile.read(min(int(length), 1 << 20) if length.isdigit() else 0)  # with a body left unread the reply can get lost
                self.close_connection = True
                self.error(404, "this is a replay, it answers no calls")
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True  # the browser went away


def serve(port):
    Page.history = play()
    return LocalServer(("127.0.0.1", port), Page)


def main(args):
    if len(args) > 1 or not (args or ["0"])[0].isdigit():
        sys.exit(f"usage: {COMMAND} demo [port]")
    port = int((args or [8401])[0])
    try:
        server = serve(port)
    except OSError as e:
        print(f"promptjit: port {port} cannot be used ({e.strerror or e}). The demo takes a free one instead", file=sys.stderr)
        server = serve(0)
    print(f"Watch a tiny AI take over the work: http://127.0.0.1:{server.server_port}\nThis is a replay of a recorded run. Ctrl-C stops it", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
