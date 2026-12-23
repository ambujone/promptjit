"""/healthz and /metrics for the people who run promptjit.

/metrics is in the Prometheus text format. It holds numbers, the ids of the groups and the names from the config. It holds no
prompt or answer text.
"""
import math
import os
import sqlite3
import tempfile
import threading
from urllib.parse import quote

KIND = "text/plain; version=0.0.4; charset=utf-8"
BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10)  # seconds that the small model took for one answer
PHASES = ("cold", "waiting", "shadow", "pending", "live")
TRAINING = ("collecting", "queued", "preparing", "training", "testing", "swapped in", "refused", "failed", "stopped")
# The way of each logged call. A fallback is a call of the live phase that went to the big model because the small model
# was unsure, failed the check or did not answer.
ROUTE = "CASE WHEN served = 'local' THEN 'small' WHEN note IS NULL THEN 'big' ELSE 'fallback' END"


class Ops:
    """The answers of /healthz and /metrics for one proxy.

    The counts of calls come from the call log. Each scrape reads only the calls that were logged after the last one. It reads
    them with a read-only connection of its own and does not hold up the calls of the app while it counts.
    """

    def __init__(self, proxy):
        self.proxy = proxy
        self.lock = threading.Lock()  # guards the counts below and the connection
        self.path = self.db = None
        self.last = 0  # the id of the last call that is counted
        self.calls, self.errors, self.seconds = {}, {}, {}  # (group, route) -> calls, group -> calls, group -> [buckets, sum]

    def _path(self):
        """The file of the call log."""
        if self.path is None:
            with self.proxy.lock:
                self.path = next(file for _, name, file in self.proxy.store.db.execute("PRAGMA database_list") if name == "main")
        return self.path

    def health(self):
        """None when promptjit can work, else what is wrong. The state folder must take a new file and the log must be writable.

        Anyone may ask for this. So it names no folder.
        """
        path = self._path()
        try:
            with tempfile.TemporaryFile(dir=os.path.dirname(path)) as f:
                f.write(b"promptjit")
                f.flush()
                os.fsync(f.fileno())
        except OSError:
            return "the state folder cannot be written"
        if not os.access(path, os.W_OK):
            return "the call log cannot be written"
        return None

    def _count(self):
        """Adds the calls that were logged since the last scrape. Imported calls are not counted."""
        buckets = ", ".join(f"coalesce(sum(served = 'local' AND local_seconds <= {b}), 0)" for b in BUCKETS)
        with self.lock:
            if self.db is None:
                self.db = sqlite3.connect(f"file:{quote(self._path())}?mode=ro", uri=True, check_same_thread=False)
            top = self.db.execute("SELECT coalesce(max(id), 0) FROM calls").fetchone()[0]
            rows = self.db.execute(f"SELECT grp, {ROUTE} AS route, count(*), coalesce(sum(status != 200), 0), {buckets}, "
                                   "coalesce(sum(CASE WHEN served = 'local' THEN local_seconds END), 0) FROM calls "
                                   "WHERE id > ? AND id <= ? AND served IN ('big', 'local') GROUP BY grp, route", (self.last, top))
            for group, route, calls, errors, *seconds in rows.fetchall():
                self.calls[group, route] = self.calls.get((group, route), 0) + calls
                if route == "small":
                    old = self.seconds.get(group, [0] * (len(BUCKETS) + 1))
                    self.seconds[group] = [a + b for a, b in zip(old, seconds)]
                else:
                    self.errors[group] = self.errors.get(group, 0) + errors
            self.last = top
            return dict(self.calls), dict(self.errors), {g: list(s) for g, s in self.seconds.items()}

    def metrics(self):
        """All metrics as Prometheus text."""
        status = self.proxy.status()
        with self.proxy.lock:
            names = {name: entry.settings.name or "" for name, entry in self.proxy.entries.items()}
        calls, errors, seconds = self._count()
        out = Text()

        out.family("promptjit_calls_total", "counter", "Logged calls by the model that answered: small, big or fallback. "
                   "A fallback went to the big model in the live phase because the small model was unsure, failed the check or did not answer.")
        for (group, route), n in sorted(calls.items()):
            out.sample("promptjit_calls_total", n, group=group, name=names.get(group, ""), route=route)
        out.family("promptjit_ungrouped_calls_total", "counter", "Calls since the start that have no fixed prompt or need tools, "
                   "images or several answers. They always go to the big model.")
        out.sample("promptjit_ungrouped_calls_total", status["ungrouped_calls"])
        out.family("promptjit_big_model_errors_total", "counter", "Logged calls that the big model answered with a status other than 200, "
                   "or did not answer.")
        for group, n in sorted(errors.items()):
            out.sample("promptjit_big_model_errors_total", n, group=group, name=names.get(group, ""))
        out.family("promptjit_small_model_seconds", "histogram", "Seconds that the small model took for each answer that it served.")
        for group, counts in sorted(seconds.items()):
            labels = dict(group=group, name=names.get(group, ""))
            for b, n in zip(BUCKETS, counts):
                out.sample("promptjit_small_model_seconds_bucket", n, **labels, le=float(b))
            out.sample("promptjit_small_model_seconds_bucket", calls.get((group, "small"), 0), **labels, le=math.inf)
            out.sample("promptjit_small_model_seconds_sum", counts[-1], **labels)
            out.sample("promptjit_small_model_seconds_count", calls.get((group, "small"), 0), **labels)

        groups = [(g, dict(group=g["id"], name=names.get(g["id"], ""))) for g in status["groups"]]
        out.family("promptjit_phase", "gauge", "1 for the phase that the group is in: cold, waiting, shadow (the trial), pending (waits for approval) or live.")
        for g, labels in groups:
            for phase in PHASES:
                out.sample("promptjit_phase", int(g["phase"] == phase), **labels, phase=phase)
        out.family("promptjit_error_limit", "gauge", "The share of wrong answers that the user allows for the group.")
        for g, labels in groups:
            out.sample("promptjit_error_limit", g["limit"], **labels)
        out.family("promptjit_checked_calls", "gauge", "Answers of the small model that were compared with the big model in the "
                   "current trial or live phase.")
        out.family("promptjit_checked_error_rate", "gauge", "Share of the compared answers that differ from the big model.")
        out.family("promptjit_checked_error_bound", "gauge", "Upper 95% bound of the error rate. Compare it with the limit.")
        for g, labels in groups:
            error = g["checked_error"]
            if error is None:
                continue
            out.sample("promptjit_checked_calls", error["calls"], **labels)
            if error["rate"] is not None:
                out.sample("promptjit_checked_error_rate", error["rate"], **labels)
            out.sample("promptjit_checked_error_bound", error["bound"], **labels)
        out.family("promptjit_unsure_share", "gauge", "Share of calls that the small model was not sure about in the current phase.")
        for g, labels in groups:
            if g["unsure_share"] is not None:
                out.sample("promptjit_unsure_share", g["unsure_share"], **labels)
        out.family("promptjit_moved_back_total", "counter", "Times that all calls of the group went back to the big model.")
        for g, labels in groups:
            out.sample("promptjit_moved_back_total", sum(m["reason"].startswith("moved back") for m in g["moves"]), **labels)
        out.family("promptjit_paused_total", "counter", "Times that the big model took over all calls while the small one was compared again.")
        for g, labels in groups:
            out.sample("promptjit_paused_total", sum(m["reason"].startswith("paused") for m in g["moves"]), **labels)
        out.family("promptjit_training_state", "gauge", "1 for the state of the last training of the group.")
        for g, labels in groups:
            if g["training"] is not None:
                for state in TRAINING:
                    out.sample("promptjit_training_state", int(g["training"]["state"] == state), **labels, state=state)

        out.family("promptjit_big_model_tokens_total", "counter", "Tokens of the big model's answers and checks. Some are counted from the text.")
        for g, labels in groups:
            for kind in ("input", "output"):
                out.sample("promptjit_big_model_tokens_total", g["savings"]["big_tokens"][kind], **labels, kind=kind)
        out.family("promptjit_big_model_cached_tokens_total", "counter", "Input tokens that the big model read from its cache or wrote to it.")
        for g, labels in groups:
            for kind in ("read", "write"):
                out.sample("promptjit_big_model_cached_tokens_total", g["savings"]["big_tokens"]["cache_" + kind], **labels, kind=kind)
        money = [(g["savings"]["money"], labels) for g, labels in groups if g["savings"]["money"]]
        out.family("promptjit_big_model_spend_dollars", "gauge", "Estimate of what the big model cost for answers and for checks of local answers.")
        for m, labels in money:
            out.sample("promptjit_big_model_spend_dollars", m["big"], **labels, kind="answers")
            out.sample("promptjit_big_model_spend_dollars", m["checks"], **labels, kind="checks")
        out.family("promptjit_spend_avoided_dollars", "gauge", "Estimate of what the local answers would have cost at the big model with its cache.")
        out.family("promptjit_machine_dollars", "gauge", "Estimate of what the small model's machine cost for answers and training.")
        out.family("promptjit_saved_dollars", "gauge", "Estimate of what the small model saved: avoided minus checks and machine. Below 0 it lost money. "
                   "What caching saved is not in it.")
        out.family("promptjit_saved_by_caching_dollars", "gauge", "Estimate of what the cache of the big model saved. It needs cache_read in the price.")
        for m, labels in money:
            out.sample("promptjit_spend_avoided_dollars", m["avoided"], **labels)
            out.sample("promptjit_machine_dollars", m["machine"], **labels)
            out.sample("promptjit_saved_dollars", m["saved"], **labels)
            if m["saved_by_caching"] is not None:
                out.sample("promptjit_saved_by_caching_dollars", m["saved_by_caching"], **labels)
        return out.text()


class Text:
    """Prometheus text: the samples of one family come right after its HELP and TYPE lines."""

    def __init__(self):
        self.families = {}  # name -> lines

    def family(self, name, kind, about):
        self.families[name] = [f"# HELP {name} {about}", f"# TYPE {name} {kind}"]

    def sample(self, metric, value, /, **labels):
        family = metric if metric in self.families else metric.rsplit("_", 1)[0]  # a histogram's _bucket, _sum and _count
        label = ",".join(f'{k}="{escape(v)}"' for k, v in labels.items())
        self.families[family].append(f"{metric}{{{label}}} {number(value)}" if labels else f"{metric} {number(value)}")

    def text(self):
        return "".join(line + "\n" for lines in self.families.values() for line in lines)


def escape(value):
    if isinstance(value, float):
        return number(value)
    return str(value).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def number(value):
    if isinstance(value, float):
        return "+Inf" if value == math.inf else "-Inf" if value == -math.inf else "NaN" if value != value else repr(value)
    return str(int(value))
