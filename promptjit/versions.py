"""The versions of the small model of one group, and a report on each one as JSON and as a short model card.

A version is plain data, so the group's state can hold its list. Its report is written again after each change.
"""
import json
import os
import re
import time

from .engine import CONFIRM, RISK

STARTED = {"shadow": "trial", "pending": "pending", "live": "serving"}  # the status that a move to this phase gives
MADE = re.compile(r"-\d{8}-\d{6}(\.part)?$")  # how the folder of a model that promptjit trained ends
PRIVATE = ("files", "answers")  # only promptjit needs these. The answers are texts of the small model, so no report shows them


def find(versions, files):
    """The version whose model files are these, or None."""
    return next((v for v in reversed(versions) if v["files"] == files), None)


def by_number(versions, number):
    return next((v for v in versions if v["version"] == number), None)


def next_number(versions):
    return 1 + max((v["version"] for v in versions), default=0)


def add(versions, number, folder, files, source, report, **more):
    """A new version. source: "trained" by promptjit or "config". report: the path of its reports without ".json" or ".md", or None."""
    version = dict(version=number, folder=folder, files=files, source=source,
                   made=time.time(), report=report, status="trial", training=None, trial=None, approved=None, served=[], live=None, answers=None,
                   model_id=None, reason=None)
    version.update(more)
    versions.append(version)
    return version


def trial(group):
    """The numbers of the trial that the group's model passed, as the engine computed them, or None."""
    return group.proof and dict(group.proof, limit=group.limit, confidence=1 - RISK / len(CONFIRM))


def moved(version, phase, before, reason, group, now):
    """Notes one change of phase of the group while this version is its model."""
    if version["status"] == "deleted":
        return
    if before == "live" and phase != "live" and version["served"] and version["served"][-1]["stop"] is None:
        stop(version, "moved back", reason, group, now)
    if phase in ("pending", "live") and before == "shadow":
        version["trial"] = trial(group)
    if phase == "live":
        version.update(status="serving", reason=None, live=[group.threshold, group.unsure], answers=group.answers, model_id=group.model)
        version["served"].append(dict(start=now, stop=None, start_reason=reason, stop_reason=None, checked=None))
    elif phase in STARTED:
        version.update(status=STARTED[phase], reason=None)
    elif phase == "waiting" and before in ("shadow", "pending"):
        status = next((s for s in ("refused", "moved back") if reason.startswith(s)), "stopped")
        version.update(status=status, reason=reason)


def stop(version, status, reason, group, now):
    """Ends the time that this version served. The checked error is the one that the engine reports."""
    version.update(status=status, reason=reason)
    if version["served"] and version["served"][-1]["stop"] is None:
        version["served"][-1].update(stop=now, stop_reason=reason, checked=group.report()["checked_error"])


def expired(versions, before, first):
    """The folders of the trained models that learned from a call before a time. first: the time of the group's first call.

    A version of an older promptjit does not say how old its calls were, so its oldest one could be the first.
    """
    return {v["folder"] for v in versions if v["source"] == "trained" and v["status"] != "deleted"
            and ((v["training"] or {}).get("oldest_call") or first or before) < before}


def retire(versions, group, trained, folders, reason, now):
    """The models in these folders are deleted. trained: the folder of the group's own model. Returns whether it is one of them."""
    for version in versions:
        if version["folder"] in folders:
            stop(version, "deleted", reason, group, now)
            version["answers"] = None
    if trained not in folders:
        return False
    group.new_model(None)
    group.pending, group.checks = None, []
    if group.phase != "cold":
        group.moves[-1][2] = reason
    return True


def write(version, group_id, name):
    """Writes the report as JSON and as a Markdown model card."""
    if version["report"] is None or version["source"] == "trained" and not os.path.isdir(version["folder"]):  # the user deleted it
        return
    data = dict(group=dict(id=group_id, name=name), **{k: v for k, v in version.items() if k not in PRIVATE})
    os.makedirs(os.path.dirname(version["report"]), exist_ok=True)
    for ending, text in ((".json", json.dumps(data, indent=2) + "\n"), (".md", card(version, name))):
        with open(version["report"] + ending + ".part", "w", encoding="utf-8", errors="replace") as f:
            f.write(text)
        os.replace(version["report"] + ending + ".part", version["report"] + ending)


def when(seconds):
    return time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(seconds)) if seconds else "-"


def percent(rate):
    return "-" if rate is None else f"{100 * rate:.1f}%"


def data_of(train):
    """Where the answers of a training came from. A report of an older promptjit does not count own records."""
    all_of, own = train["examples"] + train["left_out"], train.get("own", 0)
    if train.get("learn_from") == "own":
        return f"{all_of:,} of your own records and no answer of the big model"
    if own:
        return f"{all_of:,} answers from the log of this prompt and {own:,} of them were your own records"
    return f"{all_of:,} answers of the big model from the log of this prompt and {train['imported']:,} of them were imported"


def card(version, name):
    words = (version["training"] or {}).get("base") == "words"
    made = "a model folder from the config" if version["source"] != "trained" else \
        "a word model that promptjit made" if words else "trained by promptjit with frugl"
    lines = [f"# Version {version['version']} of the small model for {' '.join(name.split())}", "",
             f"- Folder: {version['folder']}", f"- Made: {when(version['made'])}, {made}", f"- Status: {version['status']}"]
    if version["reason"]:
        lines.append(f"- Why: {version['reason']}")
    train = version["training"]
    if train:
        known = "your records" if train.get("learn_from") == "own" else "the big model or your records" if train.get("own") else "the big model"
        lines += ["", "## Data", "",
                  f"- The training got {data_of(train)}. {train['left_out']:,} were {'no labels' if words else 'too long'} and left out. "
                  f"It trained on {train['examples']:,}.",
                  "- Base model: none, it counts words and pairs of words" if words else f"- Base model: {train['base']}",
                  f"- SHA-256 of the training set: {train['data_sha256']}",
                  f"- Held-out messages: {train['held_out']['wrong']:,} of {train['held_out']['calls']:,} differ from {known}."]
        lines += [f"- {says}" for says in train.get("rare", [])]
    test = version["trial"]
    if test:
        lines += ["", "## Trial", "",
                  f"- On {test['calls']:,} new calls that it was sure about {test['wrong']:,} answers differ from the big model ({percent(test['rate'])}). "
                  f"They were {test['separate']:,} separate messages.",
                  f"- The upper bound of its error is {percent(test['bound'])} at {100 * test['confidence']:g}% confidence. The limit is {percent(test['limit'])}."]
    if version["approved"]:
        team = version["approved"]["team"]
        lines += ["", f"Approved by hand at {when(version['approved']['time'])}" + (f" by team {team}." if team else ".")]
    if version["served"]:
        lines += ["", "## Served", "", "| started | stopped | checked answers | share wrong | why it stopped |", "|---|---|---|---|---|"]
        for s in version["served"]:
            checked = s["checked"] or {}
            lines.append(f"| {when(s['start'])} | {when(s['stop'])} | {checked.get('calls', '-')} | {percent(checked.get('rate'))} | {s['stop_reason'] or '-'} |")
    return "\n".join(lines) + "\n"
