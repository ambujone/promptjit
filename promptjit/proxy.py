"""The local proxy: answers each call from the big or the small model and compares them in the background."""
import collections
import contextlib
import copy
import hashlib
import http.client
import json
import math
import os
import random
import re
import shutil
import socket
import socketserver
import sqlite3
import statistics
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlsplit

from . import COMMAND, marks, messages, ops, prompts, responses, savings, say, versions
from .access import Access, Spend
from .audit import Audit
from .big import NOT_PASSED, PRIVATE, answer_of
from .check import count
from .engine import AIM, SURE_AIM, Group
from .guard import label, shape, unnumbered
from .local import TIMES, LocalError, OldFrugl
from .redact import Redactor
from .train import LATEST, TrainError, held_of, split
from .words import WordModel, wait_for_rare

MAX_SHADOW_JOBS = 64  # more shadow calls than this may not wait for the small model. The rest is not compared
MAX_SHAPES = 20
MAX_POINTS = 1000  # about the most that one chart of the dashboard gets
PAGE = os.path.join(os.path.dirname(__file__), "dashboard.html")
CHAT = "/v1/chat/completions"
LINKED = ("An app goes on from earlier answers that OpenAI keeps. So the big model answers its calls to /v1/responses. "
          'A tiny AI can take those with "store": false')
KEPT = 1000  # the local answers of the Responses API whose text stays in memory
FORMATS = {f.PATH: f for f in (messages, responses)}  # the other formats that promptjit reads
START_TIMEOUT = 600  # seconds for a new model's server to start
BUSY = ("queued", "preparing", "training", "testing")  # the states of a training that has not ended
DAY = 24 * 3600
CACHED = 300  # seconds after a call in which the big model still has its prompt in the cache. Anthropic's time and OpenAI's shortest
REFUSED = {401: "Check your key.", 404: "Check the address and the name of the model."}  # mistakes of the first minutes
RECENT_ANSWERS = 50  # replies of the big model that the note about cut off answers looks at
NAMELESS = "no system prompt"  # the name of a group whose first line is not known to repeat yet
STARTS = 10  # different first messages after which their common first line counts as part of the prompt. A long chat has one
SMALL = {"X-Promptjit-Answer": "small"}  # on each answer of the small model, for tools that show the headers of a reply and not its model
ADMIN = ("/train", "/approve", "/rollback")  # the routes that change which model serves
TRAINING = dict.fromkeys(("state", "started", "ended", "examples", "context", "step", "steps", "loss", "seconds_left", "held_out", "error"))


def _run(pool, function, *args):
    """Runs a background job. An error in it is printed and does not reach the app."""
    def done(job):
        if not job.cancelled() and job.exception():
            traceback.print_exception(None, job.exception(), job.exception().__traceback__)
    pool.submit(function, *args).add_done_callback(done)


def _reply_of(reply, data, stream, native):
    """(status, answer, model, usage) of a whole reply of the big model. native: as in answer_of()."""
    if reply.status != 200:
        return reply.status, None, None, None
    answer, model, usage = answer_of(data, stream, native)
    return 200, answer, model, usage or getattr(reply, "usage", None)  # Claude counts the tokens of a stream without being asked


@contextlib.contextmanager
def _then(noted, reply):
    """Runs noted(*reply) before the block that sends the end of the reply to the app. An error of noted is raised after the block.

    A log that cannot be written, such as on a full disk, gets one line and no error. An error would close the connection of the app,
    and a client that keeps it open would lose its next call.
    """
    failed = None
    try:
        if noted:
            noted(*reply)
    except Exception as e:  # the app gets its reply all the same
        failed = e
    yield
    if isinstance(failed, sqlite3.Error):
        say(f"promptjit: a call was answered but not logged: {failed}")
    elif failed:
        raise failed


def private(headers):
    """True when the app asked that promptjit keep nothing of a call."""
    value = next((v for k, v in headers.items() if k.lower() == PRIVATE), "")
    return value.strip().lower() not in ("", "0", "false")


class Settings:
    """What the user set for the groups whose fixed part contains `match`."""

    def __init__(self, name, match, limit, guard, model, check, small_system=None, private=False, no_hurry=False, keep_rare=False):
        self.name, self.match, self.limit, self.guard, self.model = name, match, limit, guard, model
        self.check = check  # the check as written in the config
        self.small_system = small_system
        self.private = private  # its calls go to the big model and are not logged or trained on
        self.no_hurry = no_hurry  # its calls wait for the small model as long as it takes
        self.keep_rare = keep_rare  # the big model gets the calls that could have a rare answer. Only word models can tell

    def small(self, request):
        """The request as the small model gets it, in training and later. Its text is plain strings."""
        messages = prompts.plain(request["messages"])
        if self.small_system is not None:
            messages = [m for m in messages if m["role"] != "system"]
            if self.small_system:
                messages.insert(0, dict(role="system", content=self.small_system))
        return dict(request, messages=messages)

    def model_id(self, local):
        """Names the model together with all that its proof depends on. A new id has to prove itself again."""
        if local is None:
            return None
        parts = [local.version(), self.check, self.limit] + ([self.small_system] if self.small_system is not None else [])
        parts += ["keep_rare"] if self.keep_rare else []
        if self.check and "python" in self.check:
            with open(self.check["python"]) as f:
                parts.append(f.read())
        return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16]


class Entry:
    """One prompt group: the engine's state, the shapes of the big model's answers, its training and the user's settings."""

    def __init__(self, settings, fixed, hot_after, new_local, state=None, answered=(), costs=None):
        """costs: the totals of the group's logged calls, as savings.EMPTY."""
        self.settings, self.fixed = settings, fixed
        self.group = Group.load(state["group"]) if state else Group(settings.limit, hot_after)
        self.shapes = state["shapes"] if state else []
        self.cacheable = (state or {}).get("cacheable", 0)  # the tokens of the prompt that the big model caches, once a reply told
        self.called = None  # when the last call came
        self.starts = set()  # hashes of different first messages, until there are enough to show the line that they share
        self.big_seconds = collections.deque(maxlen=TIMES)  # the time of the big model's last answers
        self.failed = collections.deque(maxlen=1000)  # keys of the messages that the big model failed on, until it answers them
        self.answered = set(answered)  # keys of the messages whose answers may train a model
        self.before_wait = (state or {}).get("before_wait", 0)  # answered messages when a model was last allowed to try
        self.training = (state or {}).get("training") or dict(state="collecting")
        self.word_training = (state or {}).get("word_training") or dict(state="collecting")
        for job in (self.training, self.word_training):
            if job["state"] in BUSY:
                job["state"] = "stopped"
        self.trained = (state or {}).get("trained")  # the folder of the model that promptjit trained
        if self.trained and not os.path.isdir(self.trained):
            self.trained = None
        self.group.hot_after, self.group.limit = hot_after, settings.limit
        self.load(new_local)
        self.marked = self.group.mark()
        self.costs = dict(costs or savings.EMPTY)
        self.train_seconds = (state or {}).get("train_seconds", 0.0)  # all trainings together
        self.versions = (state or {}).get("versions", [])  # see versions.py
        self.held = (state or {}).get("held", False)  # moved back to the big model by hand, so the next model waits for approval
        self.audited = (state or {}).get("audited", self.group.epoch)  # the epoch whose moves are in the lines and the versions
        self.big_model = dict(models={}, cut_off=0, errors={}, failed_checks=0, failed_in_a_row=0, unusable=0, refused=0, recent=[], recent_unusable=[])
        self.big_model.update((state or {}).get("big_model") or {})  # what the big model did for this group
        self.lines = (state or {}).get("lines", [])  # for the audit log, until they are written there
        self.linked = set()  # the teams of Proxy.link(), the same set in every entry
        self.unwritten = (state or {}).get("unwritten", [])  # the numbers of the versions whose report is not written yet
        self.reports_due = bool(self.unwritten)
        self.since = (state or {}).get("since")  # the call number and the costs at the last change of phase
        self.mark_phase()

    def load(self, new_local):
        """Takes the model that promptjit trained, or else the one from the config. A model that is new to the group has to prove itself."""
        model = self.trained or self.settings.model
        self.local = new_local(model) if model else None
        self.files = None  # the files of the model when it was loaded, which name its version
        try:
            found = self.settings.model_id(self.local)
            self.files = self.local and self.local.version()
        except OSError as e:  # the folder or the check is gone, and a call must not be lost for that
            say(f"promptjit: the model in {model} cannot be read, so the big model answers: {e}")
            self.local = found = None
        if self.group.model != found:
            self.group.new_model(found)

    def mark_phase(self):
        """Notes the costs at a change of phase, so that the cost now counts the calls after it."""
        if (self.since or {}).get("epoch") != self.group.epoch:
            self.since = dict(epoch=self.group.epoch, call=self.group.calls, costs=dict(self.costs))

    def savings(self, price, hourly):
        return savings.estimate(self.costs, self.group.calls, (self.since["call"], self.since["costs"]), self.group.phase,
                                self.train_seconds, price, hourly)

    def add_shape(self, answer, redaction=None):
        """Notes the shape of one answer of the big model, for the default check. redaction: as in guard.shape()."""
        found = shape(answer, redaction)
        if found not in self.shapes and len(self.shapes) < MAX_SHAPES:
            self.shapes.append(found)

    def state(self):
        for move in self.group.moves:
            if len(move) == 3:  # the engine has no clock
                move.append(time.time())
        return dict(fixed=self.fixed, shapes=self.shapes, group=vars(self.group), trained=self.trained, training=self.training,
                    word_training=self.word_training, before_wait=self.before_wait, train_seconds=self.train_seconds, since=self.since,
                    versions=self.versions, held=self.held, audited=self.audited, big_model=self.big_model, lines=self.lines,
                    unwritten=self.unwritten, linked=list(self.linked), cacheable=self.cacheable, no_line=True)  # see _saved_fixed()

    def within(self):
        """The seconds in which the small model should answer: the big model's usual time. None when the group is in no hurry."""
        if self.settings.no_hurry:
            return None
        return statistics.median(self.big_seconds) if self.big_seconds else 0.0

    def arrive(self):
        """Notes one call. Returns the tokens that the big model would read from its cache for it if it answered every call."""
        now, before = time.monotonic(), self.called
        self.called = now
        return self.cacheable if before is not None and now - before < CACHED else 0

    def big_reply(self, status, answer, model, unusable=False):
        """Counts one reply of the big model: the model that gave the answer, or why there is none."""
        big = self.big_model
        big["refused"] = big["refused"] + 1 if status in REFUSED else 0
        big["refused_with"] = status
        if status != 200:
            big["errors"][str(status)] = big["errors"].get(str(status), 0) + 1
            return
        big["recent"] = (big["recent"] + [answer is None])[-RECENT_ANSWERS:]
        big["recent_unusable"] = (big["recent_unusable"] + [unusable])[-RECENT_ANSWERS:]
        if answer is None:
            big["cut_off"] += 1
        else:
            if model is not None:
                big["models"][model] = big["models"].get(model, 0) + 1
            if unusable:
                big["unusable"] += 1

    def big_check(self, answer):
        """Counts one check of a local answer: a failure in a row, or a working check that ends the run."""
        if answer is None:
            self.big_model["failed_checks"] += 1
            self.big_model["failed_in_a_row"] += 1
        else:
            self.big_model["failed_in_a_row"] = 0

    def big_report(self):
        """What the big model did for the group, for /status."""
        big, recent = self.big_model, self.big_model["recent"]
        unusable = self.big_model["recent_unusable"]
        note = None
        if big["refused"]:
            last = "last call" if big["refused"] == 1 else f"last {big['refused']} calls"
            note = f"The big model refused the {last} with error {big['refused_with']}. {REFUSED[big['refused_with']]}"
        elif big["failed_in_a_row"] >= 3:
            note = f"The last {big['failed_in_a_row']} checks got no answer, so the small model serves without checks."
        elif len(unusable) >= 10 and 2 * sum(unusable) > len(unusable):
            note = (f"{sum(unusable)} of the last {len(unusable)} answers of the big model do not fit the check in your config. "
                    "They count against the small model.")
        elif len(recent) >= 10 and 2 * sum(recent) >= len(recent):
            note = f"{sum(recent)} of the last {len(recent)} answers were cut off. Raise max_tokens in your app."
        return dict(models=dict(big["models"]), cut_off=big["cut_off"], errors=dict(big["errors"]), failed_checks=big["failed_checks"],
                    failed_in_a_row=big["failed_in_a_row"], unusable=big["unusable"], refused=big["refused"], note=note)

    def current(self):
        """The version of the model that may try or serve, or None."""
        return versions.find(self.versions, self.files) if self.local else None

    def busy(self):
        """Whether a training of this group has not ended."""
        return self.training["state"] in BUSY or self.word_training["state"] in BUSY

    def words_try(self):
        """Whether a word model may try or serves."""
        return isinstance(self.local, WordModel) and self.group.phase in ("shadow", "pending", "live")

    def train_at(self, after, again_after, own=False, words=False):
        """How many separate messages start the next training by themselves, or None if only the user can.

        own: the messages are the user's own records. A training that counted other ones says nothing about them.
        words: the next word model. It waits for the user only while another word model may try or serves.
        """
        job = self.word_training if words else self.training
        if self.words_try() if words else job["state"] == "failed":
            return None
        before = job.get("messages") if job.get("own", False) == own else None  # at the start of the last one that ended
        if before is None:
            return LATEST if words else after
        # A model that served and was moved back needs messages from after that. A refused one needs far more of all kinds.
        refused = before > self.before_wait if words else job["state"] == "refused"
        return self.before_wait + again_after if self.group.proof and not refused and not self.words_try() else 2 * before


class Proxy:
    def __init__(self, big, store, settings, default, new_local, hot_after=50, model=None, trainer=None, train_after=(2000, 500),
                 price=None, hourly=None, spend_per_day=None, redactor=None, keep_days=None, state_dir=None,
                 manual=False, own=False, word_trainer=None, base=None):
        """settings: a list of Settings. default: the Settings of all other groups. new_local: folder -> Local.

        price: the big model's {"input", "output"} dollars for one million tokens, or None. hourly: the dollars that an hour of the small model costs, or None.
        spend_per_day: the most dollars for the big model in one day (UTC), or None. It needs the price.
        redactor: what it takes out of the text that it keeps. The built-in rules by default.
        keep_days: the text of older calls is removed at the start and once a day with the models that learned from them. None keeps it.
            A training then uses the calls of the last half of these days. So its model can serve for the other half at least.
        state_dir: the folder of the audit log and of the reports on models from the config. Without it neither is written.
        manual: a model that passes its trial waits for approve() instead of serving.
        own: models learn from the user's own records only. The big model's answers are then only compared with theirs.
        base: the folder of the base model that the config names. Like a model of a group it is the user's and does not expire.
        word_trainer: makes the first model of a group, see words.py. trainer: makes the later ones with frugl. Without the first none is made.
        """
        self.audit = Audit(os.path.join(state_dir, "audit.jsonl")) if state_dir else None
        self.audit_fails = False  # the last line could not be written
        self.reports, self.manual = state_dir and os.path.join(state_dir, "reports"), manual
        self.models_dir = state_dir and os.path.join(state_dir, "models")
        self.named = {s.model for s in settings} | {base}  # a model that the config names is the user's
        self.big, self.store, self.settings, self.default = big, store, settings, default
        self.plain_marks = big is not None and big.plain_marks  # see marks.py
        self.redactor = redactor or Redactor()
        self.price, self.hourly = price, hourly
        self.hot_after, self.model, self.rng = hot_after, model, random.Random()
        self.lock = threading.Lock()  # guards the entries, the store and the counters below
        self.ungrouped = self.private = self.shadow_jobs = 0
        self.linked = {team for state in store.groups().values() for team in state.get("linked") or []}  # see link(). Every group saves it
        self.remembered = collections.OrderedDict()  # (team, end of the id): (call, answer, reply) of the last KEPT local answers that a later call may name
        self.refusal = None  # what is wrong with the last call to the big model of any prompt, if it refused it
        self.shadows, self.checks, self.trainings = ThreadPoolExecutor(1), ThreadPoolExecutor(4), ThreadPoolExecutor(1)
        self.word_trainings = ThreadPoolExecutor(1)  # a word model takes seconds and does not wait for the training of another group
        self.new_local, self.locals = new_local, {}  # the running local servers by model folder
        self.testing = set()  # those of new models that no group uses yet
        self.word_trainer, self.trainer, self.train_after, self.own = word_trainer, trainer, train_after or (None, 500), own
        self.closing = threading.Event()
        self.calls, self.fewer = 0, threading.Condition()  # the calls of the app and the checks that run now, see finish()
        self.spend = None if spend_per_day is None else Spend(spend_per_day, store.spent_since(Spend.start_of_today(), price))
        self.entries = {}
        self.keep = keep_days and keep_days * DAY
        if keep_days:
            store.forget(time.time() - self.keep)
        latest = store.latest_requests()
        found = {name: (self._saved_fixed(state, latest.get(name)), state) for name, state in store.groups().items()}
        for name, request in store.imported_groups().items():
            request = json.loads(request)
            found[name] = self._first_fixed(request, prompts.split(request)[0]), None
        totals = store.totals()
        for name, (fixed, state) in found.items():
            answered = {key for key, _, _ in store.answers(name, own, self._since())} if word_trainer else ()
            self.entries[name] = self._entry(name, fixed, state, answered, totals.get(name))
        for entry in self.entries.values():  # the user may have added a pattern since they were saved
            entry.shapes = list(dict.fromkeys(unnumbered(self.redactor.start().text(s)) for s in entry.shapes))
            labels, entry.group.answers = entry.group.answers, {}
            for old, calls in labels.items():
                if (kept := label(old, self.redactor.start())) is not None:
                    entry.group.answers[kept] = entry.group.answers.get(kept, 0) + calls
        for name, _, answer in store.imported():  # answers of the big model in old logs
            self.entries[name].add_shape(self.redactor.start().text(answer))
        for name, entry in self.entries.items():
            if entry.trained:  # who took train out of the config wants no small model back without a word
                entry.group.keep_paused(word_trainer is None)
                self._note(name, entry)
            store.save(name, entry.state())
        for s in settings:
            if s.model and self._unused(s):
                self._local(s.model)
        if keep_days:
            with self.lock:
                folders = self._expire(time.time() - self.keep)
            self._remove(folders)
            threading.Thread(target=self._keep, daemon=True).start()

    def _since(self):
        """The time of the first call of the app that a training uses."""
        return time.time() - self.keep / 2 if self.keep else 0

    def _expire(self, before):
        """The models that learned from a call before this time stop. Returns their folders for _remove(). Use it under the lock."""
        gone = set()
        for name, entry in self.entries.items():
            for job in (entry.training, entry.word_training):
                if job["state"] == "refused" and job.get("ended", 0) < self._since():  # the messages that it counted train no model any more
                    job.pop("messages", None)
            folders = {f for f in versions.expired(entry.versions, before, self.store.first(name)) if os.path.realpath(f) not in self.named}
            if not folders:
                continue
            gone |= folders
            current = entry.current()
            if versions.retire(entry.versions, entry.group, current and current["folder"], folders, "it learned from a call older than keep_days",
                               time.time()):
                self._moved(name, entry, {})  # while the model is still known
                entry.trained = None
                entry.load(self._local)
                self._add_version(name, entry)
            if entry.trained is None:  # the next training starts with what is left
                entry.before_wait = 0
                entry.training, entry.word_training = (job if job["state"] in (*BUSY, "failed") else dict(state="collecting")
                                                       for job in (entry.training, entry.word_training))
            self._save(name, entry)
        return gone | self._lost()

    def _lost(self):
        """The folders of trainings that were cut off before their model became a version, once the calls in them can have expired."""
        models, entries = self.models_dir, self.entries.values()
        if not models or not os.path.isdir(models) or any(entry.busy() for entry in entries):
            return set()
        # By name, since the state folder may have moved. A link is of the user.
        known = {os.path.basename(v["folder"]) for entry in entries for v in entry.versions if v["status"] != "deleted"}
        found = {os.path.join(models, f) for f in os.listdir(models) if versions.MADE.search(f) and f not in known}
        return {f for f in found if not os.path.islink(f) and os.path.realpath(f) not in self.named and os.path.getmtime(f) < self._since()}

    def _remove(self, folders):
        """Deletes the folders of models that stopped, after the calls that they are answering. What stays is named and tried again the next day."""
        self._drop_unused()
        for folder in folders:
            shutil.rmtree(folder, ignore_errors=True)  # as much as it can
            try:
                if os.path.lexists(folder):
                    shutil.rmtree(folder)
            except OSError as e:
                say(f"promptjit: the model in {folder} has expired but cannot be deleted. Delete this folder yourself: {e.strerror or e}")

    def _keep(self):
        while not self.closing.wait(DAY):
            try:
                self._forget()
            except sqlite3.Error:
                traceback.print_exc()  # it tries again the next day

    def _forget(self):
        """Removes the text of the calls older than keep_days and the models that learned from them.

        Their answers no longer count for the next training.
        """
        before = time.time() - self.keep
        with self.lock:
            if self.closing.is_set():
                return
            self.store.forget(before)
            if self.word_trainer:
                for name, entry in self.entries.items():
                    entry.answered = {key for key, _, _ in self.store.answers(name, self.own, self._since())}
            folders = self._expire(before)
        self._remove(folders)

    def _settings(self, fixed):
        return next((s for s in self.settings if s.match in fixed), self.default)

    def _first_fixed(self, request, fixed):
        """What a new group keeps of its fixed part: the system prompt alone.

        The first line of a user's message can hold a name. It is part of the prompt once it repeats, so chat() adds it when the
        group is hot and STARTS different messages began with it. A line that the config looks for with `match` stays.
        """
        system = prompts.system_of(request)
        return system if self._settings(system) is self._settings(fixed) else fixed

    def _saved_fixed(self, state, request):
        """The same for a saved group and its latest request, since an older promptjit kept the line from the first call on."""
        fixed = state["fixed"]
        if state.get("no_line"):
            return fixed
        if request:
            return self._first_fixed(json.loads(request), fixed)
        return "" if self._settings("") is self._settings(fixed) else fixed  # its text is gone, so nothing tells the line from the rest

    def _entry(self, name, fixed, state=None, answered=(), costs=None):
        """A group as it was saved, or a new one. Its model gets a version if it has none."""
        entry = Entry(self._settings(fixed), fixed, self.hot_after, self._local, state, answered, costs)
        entry.linked = self.linked
        entry.group.approval = self.manual or entry.held
        self._add_version(name, entry)
        for version in entry.versions:  # the files in the folder changed while promptjit was stopped
            if version["status"] == "serving" and version is not entry.current():
                versions.stop(version, "replaced", "another model took its place" if entry.local else "its files cannot be read", entry.group,
                              time.time())
                self._changed(entry, version)
        self._note(name, entry)
        return entry

    def _add_version(self, name, entry):
        """The model of a group gets a version if it has none."""
        if entry.local and not entry.current():
            number, source = versions.next_number(entry.versions), "trained" if entry.trained else "config"
            report = os.path.join(entry.local.model, "report") if entry.trained else self.reports and os.path.join(self.reports, f"{name}-v{number}")
            version = versions.add(entry.versions, number, entry.local.model, entry.files, source, report)
            self._changed(entry, version)

    def _name(self, entry):
        """What reports and /models call the group. An older promptjit kept the prompt as it was, so it is redacted here too."""
        return self.redactor.start().text(entry.settings.name or entry.fixed)[:None if entry.settings.name else 80] or NAMELESS

    def _note(self, name, entry):
        """Writes what changed to the audit log and the reports. A file that cannot be written never stops a call, so it is tried again later."""
        if entry.group.epoch != entry.audited:
            self._moved(name, entry, {})
        try:
            self._log(entry)
        except OSError as e:
            if not self.audit_fails:  # each call tries again, and one message is enough
                say(f"promptjit: the audit log cannot be written, its lines wait until it can: {e}")
            self.audit_fails = True
        if entry.reports_due:
            self._write_reports(name, entry)

    @staticmethod
    def _changed(entry, version):
        """The report of this version has to be written again."""
        entry.reports_due = True
        if version["version"] not in entry.unwritten:
            entry.unwritten.append(version["version"])

    def _write_reports(self, name, entry):
        """A report that cannot be written waits for the next change of the group."""
        entry.reports_due = False
        for number in list(entry.unwritten):
            version = versions.by_number(entry.versions, number)
            try:
                # In a copy of the state folder the model still lies in the first one, and its report there is not about the copy
                if version["source"] != "trained" or os.path.realpath(os.path.dirname(version["folder"])) == os.path.realpath(self.models_dir):
                    versions.write(version, name, self._name(entry))
                entry.unwritten.remove(number)
            except OSError as e:
                say(f"promptjit: the report on version {number} of group {name} cannot be written: {e}")

    def _line(self, entry, event, **fields):
        """One more line for the audit log. _log() writes it."""
        if self.audit:
            entry.lines.append(dict(time=time.time(), event=event, **fields))

    def _log(self, entry):
        """Writes the lines of the group that wait to the audit log."""
        while entry.lines:
            self.audit.write(**entry.lines[0])
            entry.lines.pop(0)
            self.audit_fails = False

    def note_settings(self, settings):
        """Writes the settings to the audit log when they differ from the last ones there."""
        if self.audit is None:
            return
        last = self.audit.last_settings()
        if settings != last:
            changed = sorted(k for k in set(settings) | set(last or {}) if settings.get(k) != (last or {}).get(k))
            self.audit.write("settings", changed=changed, settings=settings)

    def refused(self, team, asked):
        """Notes in the audit log that a team asked for a change that only an admin may make."""
        if self.audit is None:
            return
        try:
            self.audit.write("refused", asked=asked, team=team)
        except OSError as e:
            say(f"promptjit: the audit log cannot be written, so it does not show that team {team} was refused: {e}")

    @contextlib.contextmanager
    def _by_hand(self, name, entry, **action):
        """For a change that a person asked for. If its line cannot be written to the audit log the group stays as it was."""
        kept = None
        try:
            self._log(entry)  # the lines of earlier changes come first
            kept = {k: v if k in ("settings", "local", "answered") else copy.deepcopy(v) for k, v in vars(entry).items()}
            yield
            if entry.group.epoch != entry.audited:
                self._moved(name, entry, action)
            self._log(entry)
        except OSError as e:
            if kept:
                vars(entry.group).update(vars(kept.pop("group")))
                vars(entry).update(kept)
            raise ValueError(f"the audit log cannot be written, so nothing changed: {e}") from e
        self._save(name, entry)

    def _local(self, folder):
        """The running server of a model folder."""
        if folder not in self.locals:
            self.locals[folder] = self.new_local(folder)
            self.locals[folder].start()
        return self.locals[folder]

    def _save(self, name, entry):
        entry.mark_phase()
        self._note(name, entry)
        if entry.group.mark() != entry.marked:
            entry.marked = entry.group.mark()
            self.store.point(name, entry.group.point())
        self.store.save(name, entry.state())

    def _moved(self, name, entry, action):
        """Notes the group's new moves in lines for the audit log and in the version of its model.

        action: the event and who asked when a person changed the phase. Without it the change is an automatic switch.
        """
        moves, version, now = entry.group.moves, entry.current(), time.time()
        first = len(moves) - (entry.group.epoch - entry.audited)
        for i in range(first, len(moves)):
            call, phase, reason = moves[i][:3]
            before = moves[i - 1][1] if i else "cold"
            self._line(entry, action.get("event", "switch"), group=name, version=version and version["version"], folder=version and version["folder"],
                       before=before, phase=phase, reason=reason, call=call, **{k: v for k, v in action.items() if k != "event"})
            if version:
                versions.moved(version, phase, before, reason, entry.group, now)
        entry.audited = entry.group.epoch
        if version:
            self._changed(entry, version)

    def _leave(self, entry, reason):
        """The version that may try or serve now gives its place to another one."""
        version = entry.current()
        if version and version["status"] == "serving":
            versions.stop(version, "replaced", reason, entry.group, time.time())
        elif version and version["status"] in ("trial", "pending"):
            version.update(status="replaced", reason=reason)
        if version:
            self._changed(entry, version)

    @contextlib.contextmanager
    def running(self):
        """Counts a call to the big or the small model while it runs, for finish()."""
        with self.fewer:
            self.calls += 1
        try:
            yield
        finally:
            with self.fewer:
                self.calls -= 1
                self.fewer.notify_all()

    def _unless_closing(self, function, *args):
        with self.running():
            try:
                if not self.closing.is_set():
                    function(*args)
            except sqlite3.ProgrammingError:  # the log closed while a check ran that nobody waited for
                if not self.closing.is_set():
                    raise

    def finish(self, seconds, now=lambda: False):
        """Gives the running calls some time to end. No new check starts. now: whether to stop at once, asked several times a second."""
        self.closing.set()
        with self.fewer:
            if self.calls:
                say(f"promptjit: {count(self.calls, 'running call')} may end in the next {seconds} seconds. Ctrl-C again stops now")
                end = time.monotonic() + seconds  # a signal just before a wait is only seen after it, so each wait is short
                while self.calls and not now() and (left := end - time.monotonic()) > 0:
                    self.fewer.wait(min(left, 0.1))

    def close(self):
        """Stops the small models and closes the log. What still waits for the big model is not waited for, see finish()."""
        self.closing.set()
        for trainer, pool in ((self.word_trainer, self.word_trainings), (self.trainer, self.trainings)):
            if trainer:
                trainer.stop()
            pool.shutdown(wait=True, cancel_futures=True)
        for local in self.locals.values():
            local.stop()
        self.shadows.shutdown(wait=True, cancel_futures=True)
        self.checks.shutdown(wait=False, cancel_futures=True)
        with self.lock:
            self.store.close()

    def over_spend(self):
        """True when the big model got all the dollars of today."""
        with self.lock:
            return self._over()

    def _over(self):
        return self.spend is not None and self.spend.over()

    def _hold(self, request):
        """Sets aside the price of a call's prompt while the big model works on it, so that the calls at the same time stop at
        today's spend too. Returns the call's number for _paid(), or None when today's spend is reached. Call it under the lock.
        """
        if self.spend is None:
            return 0
        if self.spend.over():
            return None
        return self.spend.hold(savings.price_of(self.price, savings.guess(request.get("messages"), None)))

    def _paid(self, held, tokens=(None,), cost=None, cached=(0, 0)):
        """Counts what one call of the big model cost toward today's spend in place of what _hold() set aside for it.

        held: the number that _hold() gave the call. Without tokens the call has no answer to pay for. Call it under the lock.
        """
        if self.spend is not None:
            self.spend.add(cost if cost is not None else savings.price_of(self.price, tokens, cached) if tokens[0] is not None else 0.0, held)

    def _forward(self, app, path, body, request, held, noted):
        """app.forward() of a chat call that _hold() set aside money for. noted pays it with _paid(). What it did not pay is set free.

        request: as in Handler.forward().
        """
        try:
            app.forward("POST", path, body, request, noted=noted)
        finally:
            with self.lock:
                self._paid(held)

    def chat(self, body, headers, app, team=None, path=CHAT[3:]):
        """Answers one chat call. `app` has answer(), forward(), error() and over_spend(). team: the team whose key the call carried.

        path: where the call goes at the big model. Another one than usual is that of a call in one of FORMATS.
        """
        native, whole, kept = FORMATS.get("/v1" + urlsplit(path).path), True, None
        hidden = self.redactor.start()
        try:
            request = json.loads(body)
            if isinstance(request, dict):
                if not native and "model" not in request:
                    request["model"] = self.model
                    body = json.dumps(request).encode()
                if self.plain_marks and (safe := marks.plain(request)) is not request:
                    request, body = safe, json.dumps(safe).encode()
                asked = request
                if native:
                    request, whole = native.read(request)
                # The big model gets the request as it is. All that promptjit keeps and the small model see are redacted.
                kept = hidden.request(request) if whole and not private(headers) else None
        except (ValueError, RecursionError):  # no JSON, or it nests too deep to be read
            request = None
        if not isinstance(request, dict):  # the big model's API explains what is wrong
            return app.over_spend() if self.over_spend() else app.forward("POST", path, body)
        if native is responses and responses.goes_on(asked):
            self.link(team)
            try:
                with self.lock:
                    full = responses.told(asked, lambda end: self.remembered.get((team, end)))
            except LookupError as e:
                return app.error(400, e.args[0], "invalid_request_error", "previous_response_not_found")
            if full is not asked:
                request, body = native.read(full)[0], json.dumps(full).encode()
        if private(headers):
            return self._private(app, path, request, body)
        parts = prompts.split(kept) if whole else None
        if parts is None:
            with self.lock:
                self.ungrouped += 1
            return self._unlogged(app, path, request, body)

        fixed, message = parts
        if self._settings(fixed).private:
            return self._private(app, path, request, body)
        name, key = prompts.group_id(kept, fixed), prompts.message_key(message)
        with self.lock:
            entry = self.entries.get(name)
            if entry is None:
                entry = self.entries[name] = self._entry(name, self._first_fixed(kept, fixed))
            short = entry.fixed != fixed and entry.fixed in ("", prompts.system_of(kept))  # without the line of the user's message
            if short and entry.settings is not self._settings(fixed):  # the config has a new `match` for the line
                entry = self.entries[name] = self._entry(name, fixed, entry.state(), entry.answered, entry.costs)
                short = False
            would_read = entry.arrive()
            # Over the day's spend only a small model that serves may answer
            refused = self._over() and entry.group.phase != "live"
            if not refused:
                group, guard, local = entry.group, entry.settings.guard, entry.local
                phase, epoch, shapes, within = group.arrive(), group.epoch, list(entry.shapes), entry.within()
                if short:
                    entry.starts.add(hash(next(prompts.text_of(m) for m in kept["messages"] if m["role"] not in ("system", "developer"))))
                    if phase != "cold" and len(entry.starts) >= STARTS:
                        entry.fixed, entry.starts = fixed, set()
        if refused:
            return app.over_spend()

        def ask_big():
            return self.big.ask_native(path, body, headers, native) if native else self.big.ask(request, headers)

        def ask_small():
            """(answer, doubt, usage, seconds). The seconds are those that the small model worked."""
            started = time.monotonic()
            return (*self._ask_small(entry.settings, local, request, shapes, kept, hidden, within), time.monotonic() - started)

        small = note = seconds = None
        where = "big"
        if phase == "live" and not (team in self.linked and native is responses and responses.stored(asked)):
            try:
                small, doubt, usage, seconds = ask_small()
                with self.lock:
                    where = group.live(epoch, doubt, self.rng, label(small, hidden), key in entry.failed)
                    if where == "check" and self._over():  # the next local answer is checked instead
                        group.check_failed(epoch)
                        where = "local"
                    if where != "big":
                        tokens = savings.tokens(usage, request["messages"], small)
                        call = self.store.call(name, key, "local", local.model, 200, json.dumps(kept), hidden.text(small),
                                               tokens=tokens, local_seconds=seconds, team=team, cached=(would_read, 0))
                        entry.costs["local_calls"] += 1
                        entry.costs["local_read"] += would_read
                    entry.costs["local_seconds"] += seconds
                    self._save(name, entry)
                    held = self._hold(request) if where == "check" else None  # not over today's spend, as seen above
                if where == "check":
                    _run(self.checks, self._unless_closing, self._check, name, entry, epoch, key, call, request, ask_big, small, doubt, hidden, held)
                if where == "big":
                    note = "unsure or failed the check"
            except (LocalError, sqlite3.Error) as e:
                where, note = "big", hidden.text(str(e))
        if where != "big":
            return app.answer_native(native, asked, call, small, usage, team) if native else app.answer(request, call, small, usage)

        with self.lock:
            held = self._hold(request)
        if held is None:
            return app.over_spend()
        started = time.monotonic()

        def noted(status, answer, model, usage):
            took = time.monotonic() - started
            self._refusal(status)
            unusable = answer is not None and guard.misfit(request["messages"], answer)
            wrong = None not in (small, answer) and not guard.same(request["messages"], small, answer)
            tokens = savings.tokens(usage, request["messages"], answer) if status == 200 else (None, None, None)
            cost, cached = savings.cost_of(usage) if status == 200 else None, savings.cached(usage)
            with self.lock:
                self._paid(held, tokens, cost, cached)
                call = self.store.call(name, key, "big", model, status, json.dumps(kept), hidden.text(answer), note, tokens, seconds, cost, team,
                                       cached=cached)
                savings.add(entry.costs, "big", tokens, cost, cached)
                if status == 200:
                    entry.big_seconds.append(took)
                entry.cacheable = sum(cached) or entry.cacheable
                entry.big_reply(status, answer, model, unusable)
                if key in entry.failed:
                    entry.failed.remove(key)
                if status != 200:
                    entry.failed.append(key)
                if answer is not None:
                    entry.add_shape(answer, hidden)
                    if small is not None:  # both answers are known, so log them for training and replays
                        self.store.check(call, hidden.text(small), hidden.text(answer), doubt, wrong)
                        group.passed_on(epoch, wrong)
                    self._answered(name, entry, key)
                self._save(name, entry)
                shadow = phase == "shadow" and not group.kept and answer is not None and self.shadow_jobs < MAX_SHADOW_JOBS
                self.shadow_jobs += shadow
            if shadow:
                _run(self.shadows, self._shadow, name, entry, epoch, key, call, request, answer, ask_small, hidden)
        self._forward(app, path, body, None if native else request, held, noted)

    def _private(self, app, path, request, body):
        """Passes a call to the big model. Only its count and its part of today's spend are kept, in memory."""
        with self.lock:
            self.private += 1
        self._unlogged(app, path, request, body)

    def _unlogged(self, app, path, request, body):
        """Passes a call that promptjit does not log to the big model. Only its part of today's spend is kept, in memory."""
        with self.lock:
            held = self._hold(request)
        if held is None:
            return app.over_spend()

        def noted(status, answer, model, usage):
            paid = (savings.tokens(usage, request.get("messages"), answer), savings.cost_of(usage), savings.cached(usage)) if status == 200 else ()
            self._refusal(status)
            with self.lock:
                self._paid(held, *paid)
        self._forward(app, path, body, None, held, noted)

    def remember(self, team, request, found, text):
        """Keeps a local answer of the Responses API in memory for a later call of the same team that names it."""
        if responses.stored(request):
            with self.lock:
                self.remembered[team, found["id"].split("_", 1)[1]] = request, text, found
                if len(self.remembered) > KEPT:
                    self.remembered.popitem(last=False)

    def recall(self, team, path):
        """The local answer that an app reads again at this path, or None."""
        with self.lock:
            return self.remembered.get((team, path[len(responses.PATH + "/resp_"):]), (None,) * 3)[2]

    def link(self, team):
        """Notes that the apps of a team name earlier answers that OpenAI keeps. OpenAI does not know those of the small model, so from
        now on the big model gives this team each answer of the Responses API that a later call may name.
        """
        with self.lock:
            if team in self.linked:
                return
            self.linked.add(team)
            for name, entry in self.entries.items():
                self.store.save(name, entry.state())
        say(f"promptjit: {f'Team {team}: ' if team else ''}{LINKED}")

    def _refusal(self, status):
        """Notes whether the big model refused the last call, for the dashboard and once in the terminal. A call that works ends the note."""
        before, self.refusal = self.refusal, f"The big model refused the last call with error {status}. {REFUSED[status]}" if status in REFUSED else None
        if self.refusal and self.refusal != before:
            say(f"promptjit: {self.refusal}")

    @staticmethod
    def _ask_small(settings, local, request, shapes, kept=None, hidden=None, within=None):
        """The small model gets the redacted request `kept`, as in its training. Its answer gets the values of `hidden` back.

        within: as in Local.ask().
        """
        asked = settings.small(request if kept is None else kept)
        small, doubt, usage = local.ask(asked, within)
        if settings.keep_rare and not (isinstance(local, WordModel) and not local.could_be_rare(asked)):
            doubt = math.inf
        small = small if hidden is None else hidden.restore(small)
        return small, doubt if settings.guard.ok(request["messages"], small, shapes, hidden) else math.inf, usage

    def _shadow(self, name, entry, epoch, key, call, request, answer, ask_small, hidden):
        try:
            small, doubt, _, seconds = ask_small()
            wrong = not entry.settings.guard.same(request["messages"], small, answer)
        except LocalError:
            return
        finally:
            with self.lock:
                self.shadow_jobs -= 1
        with self.lock:
            entry.group.shadow(epoch, key, doubt, wrong, label(small, hidden))
            self.store.check(call, hidden.text(small), hidden.text(answer), doubt, wrong)
            self.store.spent(call, seconds)
            entry.costs["local_seconds"] += seconds
            self._save(name, entry)

    def _check(self, name, entry, epoch, key, call, request, ask_big, small, doubt, hidden, held):
        """Asks the big model for the answer to a call that the small model answered. held: the number that _hold() gave the check."""
        started = time.monotonic()
        answer, model, usage, status = ask_big()
        self._refusal(status)
        took = time.monotonic() - started
        unusable = answer is not None and entry.settings.guard.misfit(request["messages"], answer)
        wrong = answer is not None and not entry.settings.guard.same(request["messages"], small, answer)
        paid = (savings.tokens(usage, request["messages"], answer), savings.cost_of(usage), savings.cached(usage)) if status == 200 else ()
        with self.lock:
            self._paid(held, *paid)
            entry.big_reply(status, answer, model, unusable)
            entry.big_check(answer)
            if answer is None:
                entry.group.check_failed(epoch)
            else:
                entry.group.check(epoch, key, wrong)
                entry.big_seconds.append(took)
                tokens, cost, cached = paid
                self.store.check(call, hidden.text(small), hidden.text(answer), doubt, wrong, tokens, cost, cached)
                savings.add(entry.costs, "check", tokens, cost, cached)
                entry.cacheable = sum(cached) or entry.cacheable
                self._answered(name, entry, key)
            self._save(name, entry)

    # Training

    def _answered(self, name, entry, key):
        """Notes one more answer of the big model. Enough of them start a training if no model may try.

        A word model does not hold up the training with frugl.
        """
        if self.word_trainer is None:
            return
        if not self.own:
            entry.answered.add(key)
        if entry.group.phase != "waiting" and not entry.group.paused:  # the messages of a pause count for the next training
            entry.before_wait = len(entry.answered)
        if entry.busy():
            return

        def due(words):
            need = entry.train_at(*self.train_after, self.own, words)
            return need is not None and len(entry.answered) >= need
        waiting = entry.group.phase == "waiting"
        frugl = self.trainer is not None and not entry.settings.keep_rare and (waiting or entry.words_try()) and due(False)
        if waiting and due(True):
            self._queue(name, entry, words=True, then_frugl=frugl)
        elif frugl:
            self._queue(name, entry)

    def _queue(self, name, entry, words=False, then_frugl=False):
        """words: a word model and not one of frugl. then_frugl: frugl trains right after it."""
        last = entry.word_training if words else entry.training
        job = dict(state="queued", messages=last.get("messages"), own=last.get("own", False), started=time.time())
        if words:
            entry.word_training = job
        else:
            entry.training = job
        _run(self.word_trainings if words else self.trainings, self._train, name, entry, words, then_frugl)

    def _find(self, wanted):
        """(id, entry) of the group with this name or id. None fits when there is just one group. Use it under the lock."""
        found = [n for n, e in self.entries.items() if wanted in (None, n, e.settings.name)]
        if not self.entries:
            raise ValueError("there is no group yet. Send a call with a system prompt first")
        if not found:
            names = ", ".join(f"{n} ({e.settings.name})" if e.settings.name else n for n, e in self.entries.items())
            raise ValueError(f'there is no group "{wanted}", give one id or name of: {names}. A group has a name only if the config gives it one')
        if len(found) != 1:
            found.sort(key=lambda n: -self.entries[n].group.calls)
            each = [f"{n} ({count(self.entries[n].group.calls, 'call')}, {' '.join(self._name(self.entries[n]).split())[:40]})" for n in found]
            raise ValueError(f"{len(found)} groups fit, give one id of: {', '.join(each)}")
        if self.entries[found[0]].settings.private:
            raise ValueError("this group is private, so promptjit does not train on it and no small model serves it")
        return found[0], self.entries[found[0]]

    def train(self, wanted, team=None):
        """Starts a training now. wanted: the name or id of a group, or None if there is just one. Returns its id.

        team: the team whose key the request carried, for the audit log.
        """
        with self.lock:
            if self.word_trainer is None:
                raise TrainError("the config has no train part")
            name, entry = self._find(wanted)
            if entry.busy():
                raise TrainError("a training of this group runs already")
            with self._by_hand(name, entry):
                self._line(entry, "train", group=name, team=team)
            self._queue(name, entry, words=self.trainer is None or entry.settings.keep_rare)
            self._save(name, entry)
            return name

    def approve(self, wanted, team=None):
        """The model that passed its trial and waits starts to serve. Returns (group id, version)."""
        with self.lock:
            name, entry = self._find(wanted)
            with self._by_hand(name, entry, event="approve", team=team):
                version = entry.current()
                entry.group.approve()
                entry.held, entry.group.approval = False, self.manual
                if version:
                    version["approved"] = dict(time=time.time(), team=team)
            return name, version and version["version"]

    def rollback(self, wanted, to=None, team=None):
        """Serves an earlier version that served before, at once and with its own threshold. Returns (group id, version, phase).

        If the check, the limit or small_system changed since it served it starts a new trial instead.

        to: the number of the version, "big" for the big model alone or None for the latest one that served before the current one.
        After a move to the big model the next model that passes its trial waits for approve().
        """
        with self.lock:
            name, entry = self._find(wanted)
            group, current = entry.group, entry.current()
            if to == "big":
                with self._by_hand(name, entry, event="rollback", team=team):
                    entry.held = group.approval = True
                    if group.phase in ("shadow", "pending", "live"):
                        group.stop("moved back to the big model by hand" if group.phase == "live" or group.paused else "stopped by hand before it served")
                    else:
                        self._line(entry, "rollback", group=name, version=None, before=group.phase, phase=group.phase,
                                   reason="the next model waits for approval", team=team)
                return name, "big", group.phase
            if to is None:
                target = next((v for v in reversed(entry.versions) if v["live"] and v is not current and v["status"] != "deleted"), None)
                if target is None:
                    raise ValueError("no earlier version served. To use the big model alone roll back to big")
            else:
                target = versions.by_number(entry.versions, to)
                if target is None or not target["live"]:
                    raise ValueError(f"version {to} {'never served' if target else 'does not exist'}, so there is nothing to go back to")
            if target is current and group.phase == "live":
                raise ValueError(f"version {target['version']} serves already")
            if target["status"] == "deleted" or not os.path.isdir(target["folder"]):
                raise ValueError(f"the folder of version {target['version']} is gone: {target['folder']}")
            reason = f"rolled back to version {target['version']} by hand"
            try:
                local = self._local(target["folder"])
                try:
                    files, model = local.version(), entry.settings.model_id(local)
                except OSError as e:
                    raise ValueError(f"version {target['version']} cannot be read: {e}") from e
                if files != target["files"]:
                    raise ValueError(f"the files of version {target['version']} changed since it served")
                with self._by_hand(name, entry, event="rollback", team=team):
                    if target is not current:
                        self._leave(entry, reason)
                    entry.local, entry.files = local, files
                    entry.trained = None if target["folder"] == entry.settings.model else target["folder"]
                    entry.held, group.approval = False, self.manual
                    if isinstance(local, WordModel) and entry.training.get("messages"):
                        entry.training["messages"] = len(entry.answered)  # the user wants this one, so frugl waits for twice the messages of now
                    if model == target["model_id"]:
                        proof = {k: target["trial"][k] for k in ("calls", "wrong", "separate", "rate", "bound")} if target["trial"] else None
                        group.serve(model, *target["live"], target["answers"], proof, reason)
                    else:  # its proof does not hold for the new settings
                        group.new_model(model)
            finally:
                _run(self.checks, self._unless_closing, self._drop_unused)  # it waits for calls, and who asked must not wait for them
            return name, target["version"], group.phase

    def serving(self):
        """{id: name} of the groups whose calls a small model that promptjit trained answers now."""
        with self.lock:
            return {name: self._name(entry) for name, entry in self.entries.items() if entry.group.phase == "live" and entry.trained}

    def kept_paused(self):
        """{id: (name, version)} of the groups whose small model waits for a person after a pause."""
        with self.lock:
            return {name: (self._name(entry), entry.current()["version"]) for name, entry in self.entries.items() if entry.group.kept and entry.current()}

    def models(self):
        """The versions of each group's model, the latest first."""
        with self.lock:
            return dict(groups=[dict(id=name, name=self._name(entry), phase=entry.group.phase,
                                     version=(entry.current() or {}).get("version"), held=entry.held,
                                     versions=[{k: v for k, v in version.items() if k not in versions.PRIVATE} for version in reversed(entry.versions)])
                                for name, entry in self.entries.items()])

    def _train(self, name, entry, words, then_frugl):
        messages = len(entry.answered)

        def report(**now):
            with self.lock:
                (entry.word_training if words else entry.training).update(now)
                self._save(name, entry)

        def failed(error):
            if words:  # it tries again with twice the messages
                return report(state="refused", error=error, messages=messages, own=self.own, ended=time.time())
            report(state="failed", error=error, ended=time.time())
            title = entry.settings.name or name
            say(f"promptjit: the training of {title} failed and the big model goes on: {error}\n"
                f"Once that is fixed start it again with: {COMMAND} CONFIG train \"{title}\"")
        started = time.monotonic()
        try:
            report(**self._compile(name, entry, report, words), ended=time.time())
        except TrainError as e:
            if self.closing.is_set():
                report(state="stopped", error=str(e), ended=time.time())
            else:
                failed(str(e))
        except Exception as e:
            failed(f"{type(e).__name__}: {e}")
            raise
        finally:
            with self.lock:
                entry.train_seconds += time.monotonic() - started
                if then_frugl and not self.closing.is_set():
                    self._queue(name, entry)
                self._save(name, entry)

    def _compile(self, name, entry, report, words):
        """Trains a new model, tries it on the held-out calls and swaps it in. Returns how it ended."""
        settings = entry.settings
        with self.lock:
            since = self._since()
            rows, shapes, messages = list(self.store.answers(name, self.own, since)), list(entry.shapes), len(entry.answered)
            oldest = self.store.oldest(name, self.own, since)
            imported = {key for _, key, _ in self.store.imported(name)}
            own = {key for key, _, _ in self.store.answers(name, own=True)}
        report(state="preparing")
        rows = [(key, json.loads(request), answer) for key, request, answer in rows]
        rows = [(key, r, a) for key, r, a in rows if settings.guard.ok(r["messages"], a, shapes)]
        held = held_of(len({key for key, _, _ in rows} & imported)) if words else LATEST // 2  # frugl answers one held-out call at a time
        rows, held_out = split(rows, "separate own records" if self.own else "separate messages", held)
        aim = SURE_AIM if held > LATEST // 2 else AIM
        chats = [settings.small(r)["messages"] + [dict(role="assistant", content=a)] for _, r, a in rows]
        if words and settings.keep_rare:
            wait_for_rare(chats)
        with self.lock:
            number = versions.next_number(entry.versions)
        made = (self.word_trainer if words else self.trainer).train(chats, re.sub(r"\W+", "-", settings.name or name) + f"-v{number}", report,
                                                                    **(dict(rare=True) if words and settings.keep_rare else {}))
        folder = made.pop("folder")

        report(state="testing", seconds_left=None)
        with self._testing(folder) as local:
            def tried():
                return [(key, *self._try(settings, local, request, shapes, answer)) for key, request, answer in held_out]
            results = tried()
            # A call that could have a rare answer goes to the big model. Without those a wider threshold may fit, which lets more of them through
            sure = -1
            while words and settings.keep_rare and (threshold := entry.group.pick(results, aim) or entry.group.pick(results) or -1) > sure:
                sure = threshold
                local.protect(sure)
                results = tried()
            tested = dict(calls=len(results), wrong=sum(w for _, _, w in results))
            files, model = local.version(), settings.model_id(local)
            with self.lock:
                if entry.group.pick(results, aim) is None:
                    aim = AIM  # no threshold is that strict. The trial still has to prove this one
                good = entry.group.pick(results, aim) is not None
                made.update(held_out=tested, imported=sum(key in imported for key, _, _ in rows),
                            own=sum(key in own for key, _, _ in rows), learn_from="own" if self.own else "all", oldest_call=oldest)
                if words and settings.keep_rare:
                    made["rare"] = local.rare_says()
                version = versions.add(entry.versions, number, folder, files, "trained", os.path.join(folder, "report"), training=made)
                if not good:
                    version.update(status="refused", reason="refused: wrong too often on the held-out messages even when it is sure")
                self._line(entry, "trained", group=name, version=number, folder=folder, status=version["status"], data_sha256=made["data_sha256"],
                           examples=made["examples"], held_out=tested)
                self._changed(entry, version)
                if good:
                    self._leave(entry, f"version {number} is on trial")
                    entry.local, entry.files, entry.trained = local, files, folder
                    # Old logs are never proof in the trial, even the messages that the training left out
                    entry.group.new_model(model, results, {key for key, _, _ in rows} | imported, aim)
            return dict(state="swapped in" if good else "refused", messages=messages, own=self.own, held_out=tested)

    @contextlib.contextmanager
    def _testing(self, folder):
        """The running server of a new model. It is not stopped as unused before the test ends."""
        with self.lock:
            local = self._local(folder)
            self.testing.add(local)
        try:
            yield local
        finally:
            with self.lock:
                self.testing.remove(local)
            self._drop_unused()

    def _try(self, settings, local, request, shapes, answer):
        """(doubt, wrong) of the new model on one held-out call. The server may need time to start or fail once."""
        for _ in range(2):
            end = time.time() + START_TIMEOUT
            while local.port is None:
                if time.time() > end or self.closing.wait(0.1):
                    raise TrainError(f"the new model does not start: {local.last_line}")
            try:
                small, doubt, _ = self._ask_small(settings, local, request, shapes)
                return doubt, not settings.guard.same(request["messages"], small, answer)
            except OldFrugl as e:
                raise TrainError(str(e)) from e
            except LocalError:
                self.closing.wait(0.5)  # until a server that died is noticed
        return math.inf, True  # such a call goes to the big model in the live phase too

    def _unused(self, settings):
        """True for a model from the config that no group has asked for yet."""
        return not any(e.settings is settings for e in self.entries.values())

    def _drop_unused(self):
        """Stops the servers that no group uses, after the calls that they are answering."""
        with self.lock:
            keep = {s.model for s in self.settings if self._unused(s)}
            used = [e.local for e in self.entries.values()] + list(self.testing)
            dropped = [self.locals.pop(f) for f, local in list(self.locals.items()) if local not in used and f not in keep]
        for local in dropped:
            local.stop(finish=True)

    def status(self):
        with self.lock:
            groups = []
            for name, entry in self.entries.items():
                local, training = entry.local, None
                if self.word_trainer:
                    words = not self.trainer or entry.settings.keep_rare or entry.word_training["state"] in BUSY
                    job = entry.word_training if words else entry.training
                    need, words_need = (None if entry.busy() else entry.train_at(*self.train_after, self.own, w) for w in (words, True))
                    training = dict(TRAINING, **{k: v for k, v in job.items() if k in TRAINING}, answers=len(entry.answered), need=need,
                                    learn_from="own" if self.own else "all", kind="words" if words else "frugl", words_need=words_need)
                groups.append(dict(
                    id=name, name=entry.settings.name or entry.fixed[:80] or NAMELESS, **entry.group.report(),
                    wrong_means=entry.settings.guard.wrong_means,
                    big_model=entry.big_report(),
                    model=local and local.model,
                    model_kind=local and ("words" if isinstance(local, WordModel) else "frugl"),
                    version=(entry.current() or {}).get("version"),
                    rare=local.rare_says() if entry.settings.keep_rare and isinstance(local, WordModel) else [],
                    training=training,
                    moves=[dict(call=c, phase=p, reason=r, time=t) for c, p, r, t in entry.state()["group"]["moves"]],
                    savings=entry.savings(self.price, self.hourly)))
            groups.sort(key=lambda g: -g["calls"])
            servers = {l.model: dict(running=l.port is not None, last_line=l.last_line) for l in self.locals.values()}
            changing = prompts.changing([g["calls"] for g in groups])
            return dict(time=time.time(), hot_after=self.hot_after, ungrouped_calls=self.ungrouped, private_calls=self.private,
                        refused=self.refusal,
                        linked=dict(teams=sorted(team for team in self.linked if team), note=LINKED) if self.linked else None,
                        changing_prompts=dict(calls=changing, note=prompts.CHANGING) if changing else None,
                        local_servers=servers, groups=groups,
                        savings=savings.total([g["savings"] for g in groups], self.price, self.hourly))


    def history(self):
        """The status and the points of the dashboard's charts."""
        status = self.status()
        with self.lock:
            for group in status["groups"]:
                group["points"] = self.store.points(group["id"], MAX_POINTS) + [self.entries[group["id"]].group.point()]
        return dict(status, replay=None)


# The routes that need no key. The page holds no data: it asks for it with the key that the user types in. /healthz says
# only whether promptjit works.
OPEN = {("GET", "/"), ("GET", "/healthz")}


class Handler(BaseHTTPRequestHandler):
    """One HTTP request. The server sets `proxy`, its `ops` and `access` on a subclass."""
    proxy = ops = None
    access = Access()
    protocol_version = "HTTP/1.1"
    timeout = 120

    def log_message(self, *args):
        pass

    def do_GET(self):
        self._handle("GET")

    def do_POST(self):
        with self.proxy.running():
            self._handle("POST")
        self.close_connection = self.close_connection or self.proxy.closing.is_set()

    def do_DELETE(self):
        self._handle("DELETE")

    def do_PUT(self):
        self._handle("PUT")

    def do_PATCH(self):
        self._handle("PATCH")

    def end_headers(self):
        """Tells the app during a stop that its connection closes, so that its next call takes a new one."""
        if self.proxy and self.proxy.closing.is_set() and not self.close_connection:
            self.send_header("Connection", "close")
        super().end_headers()

    def _handle(self, method):
        path, team = urlsplit(self.path).path, None
        if self.access.keys is None:
            # A web page in the user's browser must not reach the proxy, since it spends the user's key.
            host = urlsplit(f"//{self.headers.get('Host', '')}").hostname
            origin = urlsplit(self.headers["Origin"]).hostname if self.headers.get("Origin") else host
            if self.access.local and not {host, origin} <= {"127.0.0.1", "localhost", "::1"}:
                self.close_connection = True  # or its body is read as the next request
                return self.error(403, "promptjit answers programs on this computer only. An app in Docker needs a team key: "
                                       "https://github.com/ambujone/promptjit#share-it-with-a-team")
            if not self.access.local and origin != host:
                self.close_connection = True
                return self.error(403, "promptjit answers no web pages of other sites")
            if self.path.startswith("/v1/") and not self.headers.get("Origin") and self.headers.get("Sec-Fetch-Site") == "cross-site":
                self.close_connection = True  # an image or a link of a web page sends no Origin
                return self.error(403, "promptjit answers no web pages of other sites")
        elif (method, path) not in OPEN:
            # A web page cannot send the key without asking first, and promptjit never says yes to that.
            team = self.access.team(self.headers.get("Authorization")) or self.access.team(f"Bearer {self.headers.get('X-Api-Key')}")
            if team is None:
                self.close_connection = True
                return self.error(401, "this promptjit needs a team key. Send it as the header Authorization: Bearer KEY",
                                  "invalid_request_error", "invalid_api_key", {"WWW-Authenticate": "Bearer"})
        if self.access.rate and path.startswith("/v1/"):
            wait = self.access.rate.wait(team)
            if wait:
                self.close_connection = True
                who = f"team {team}" if team else "promptjit"
                return self.error(429, f"{who} sent {self.access.rate.most} calls in the last minute, the most it may. Try again in {wait} seconds",
                                  "requests", "rate_limit_exceeded", {"Retry-After": str(wait)})
        length, *more = self.headers.get_all("Content-Length", ["0"])
        # With two lengths or header lines that Python could not read, its payload here, nobody knows where the request ends
        if self.headers.get_payload() or more or self.headers.get("Transfer-Encoding") or not length.isdigit():
            self.close_connection = True
            return self.error(411, "send the request with a Content-Length")
        body = self.rfile.read(int(length)) or None
        try:
            if method not in ("GET", "POST"):
                self.error(405, f"promptjit passes on GET and POST and no {method}"
                           + (". Send this call to the address of the big model itself" if path.startswith("/v1/") else ""),
                           "invalid_request_error", "method_not_allowed", {"Allow": "GET, POST"})
            elif (method, path) == ("GET", "/"):
                self.page()
            elif (method, path) == ("GET", "/status"):
                self.reply(200, self.proxy.status())
            elif (method, path) == ("GET", "/history"):
                self.reply(200, self.proxy.history())
            elif (method, path) == ("GET", "/healthz"):
                problem = self.ops.health()
                self.reply(503 if problem else 200, dict(ok=problem is None, problem=problem))
            elif (method, path) == ("GET", "/metrics"):
                self.send(200, ops.KIND, self.ops.metrics().encode())
            elif (method, path) == ("POST", CHAT):
                self.proxy.chat(body or b"", dict(self.headers), self, team)
            elif method == "POST" and path in FORMATS:
                self.proxy.chat(body or b"", dict(self.headers), self, team, self.path[3:])
            elif path == "/v1" + messages.PATH:
                self.error(404, "the address for Anthropic's client has no /v1 at its end. The client adds it")
            elif (method, path) == ("GET", "/models"):
                self.reply(200, self.proxy.models())
            elif method == "POST" and path in ADMIN:
                self.admin(path, body, team)
            elif path.startswith("/v1/") and ".." in unquote(path).split("/"):
                self.error(400, "a path under /v1 may not hold ..", "invalid_request_error")
            elif self.path.startswith("/v1/") and method == "POST" and self.proxy.over_spend():
                self.over_spend()
            elif unquote(path).startswith(responses.PATH) and responses.named(unquote(path), body or b""):
                self.proxy.link(team)
                if method == "GET" and "stream=true" not in self.path and (found := self.proxy.recall(team, path)):
                    return self.reply(200, found, SMALL)
                self.error(400, responses.LOST, "invalid_request_error", "previous_response_not_found")
            elif self.path.startswith("/v1/"):
                if method == "GET" and path.startswith(responses.PATH + "/"):
                    self.proxy.link(team)
                self.forward(method, self.path[3:], body)
            else:
                self.error(404, f"no such path {path}" + (". The address for an app ends with /v1" if "/v1" + path == CHAT else
                                                          ". Your app adds the rest of the path. The dashboard is at /" if path == "/v1" else ""))
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True  # the app went away

    def admin(self, path, body, team=None):
        """Every route in ADMIN comes here, so that one check of who asks covers them all. team: the team whose key the request carried, for the audit log."""
        if not self.access.may_change(team):
            self.proxy.refused(team, path[1:])
            return self.error(403, f"team {team} may not train, approve or roll back. Only a team that is marked admin in the key file may",
                              "invalid_request_error", "admin_key_required")
        try:
            asked = json.loads(body or b"{}")
            if path == "/train":
                return self.reply(202, dict(group=self.proxy.train(asked.get("group"), team)))
            if path == "/approve":
                group, version = self.proxy.approve(asked.get("group"), team)
                return self.reply(200, dict(group=group, version=version, phase="live"))
            group, version, phase = self.proxy.rollback(asked.get("group"), asked.get("to"), team)
            self.reply(200, dict(group=group, version=version, phase=phase))
        except (TrainError, ValueError, AttributeError) as e:
            self.error(409, str(e))
        except sqlite3.Error as e:  # the group may have changed already, and its next call saves it
            self.error(500, f"the call log cannot be written: {e}. /status shows what serves now")

    def page(self):
        with open(PAGE, "rb") as f:
            self.send(200, "text/html; charset=utf-8", f.read())

    def reply(self, status, value, headers=None):
        self.send(status, "application/json", json.dumps(value).encode(), headers)

    def send(self, status, kind, data, headers=None):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(data)

    def error(self, status, message, kind="promptjit_error", code=None, headers=None):
        """An error in the shape of OpenAI's or of Anthropic's, so that the app's client reads it."""
        if self.path.startswith(messages.PATH):
            return self.reply(status, messages.error(status, message), headers)
        self.reply(status, {"error": {"message": message, "type": kind, "param": None, "code": code or status}}, headers)

    def over_spend(self):
        spend = self.proxy.spend
        wait = spend.seconds_left()
        # Anthropic's client sleeps as long as Retry-After says, which is up to a day here, unless it is told not to try again
        stop = {"x-should-retry": "false"} if self.path.startswith(messages.PATH) else {}
        self.error(429, f"promptjit spent its ${spend.most:,.2f} for the big model today. It calls the big model again at 00:00 UTC "
                        f"in {wait} seconds. Until then only a small model that serves answers the calls that it is sure of",
                   "insufficient_quota", "daily_spend_limit", {"Retry-After": str(wait), **stop})

    def forward(self, method, path, body, request=None, noted=None):
        """Passes the request to the big model and its reply back unchanged.

        request: a chat call as an object, so that Claude may cache its prompt. See Big.chat().
        noted(status, answer, model, usage) runs once the whole reply is read and before the app has its end, so that the app
        never has an answer that promptjit has not counted. An error of noted comes after the app got the reply.
        """
        big, headers, native = self.proxy.big, dict(self.headers), FORMATS.get("/v1" + urlsplit(path).path)
        try:
            reply = big.chat(body, headers, request) if request else big.open(method, path, body, headers)
        except socket.timeout:
            with _then(noted, (504, None, None, None)):
                return self.error(504, "the big model did not answer in time")
        except (OSError, http.client.HTTPException) as e:
            with _then(noted, (502, None, None, None)):
                return self.error(502, f"the big model cannot be reached: {type(e).__name__}")
        stream = "text/event-stream" in reply.headers.get("Content-Type", "")
        try:
            if not stream:
                try:
                    data = reply.read()
                except (OSError, http.client.HTTPException):
                    with _then(noted, (502, None, None, None)):
                        return self.error(502, "the big model's reply broke off")
                with _then(noted, _reply_of(reply, data, False, native)):
                    self._head(reply, {"Content-Length": str(len(data))})
                    self.wfile.write(data)
                return
            chunked = self.request_version == "HTTP/1.1"
            self.close_connection = True
            data, ended = b"", False
            with contextlib.suppress(OSError):  # an app that leaves early has made a call all the same
                self._head(reply, {"Connection": "close", **({"Transfer-Encoding": "chunked"} if chunked else {})})
                while not ended:
                    try:
                        part = reply.read1(65536)
                    except (OSError, http.client.HTTPException):
                        break  # without the empty last chunk, so that the app's client sees that the stream broke off
                    ended = not part
                    if part:
                        data += part
                        self.wfile.write(b"%x\r\n%s\r\n" % (len(part), part) if chunked else part)
            with _then(noted, _reply_of(reply, data, True, native)), contextlib.suppress(OSError):  # an app that has its whole answer may be gone
                if ended and chunked:
                    self.wfile.write(b"0\r\n\r\n")
        finally:
            reply.connection.close()

    def _head(self, reply, own):
        """Sends the status and headers of the big model's reply with the headers in `own`."""
        self.send_response(reply.status)
        for name, value in reply.headers.items():
            if name.lower() not in NOT_PASSED | {"date", "server"}:
                self.send_header(name, value)
        for name, value in own.items():
            self.send_header(name, value)
        self.end_headers()

    def answer(self, request, call, text, usage):
        """Sends a local answer in the form the app asked for."""
        model = "promptjit/" + (request.get("model") or "")
        head = dict(id=f"promptjit-{call}", created=int(time.time()), model=model)
        if not request.get("stream"):
            choice = dict(index=0, message=dict(role="assistant", content=text), finish_reason="stop")
            return self.reply(200, dict(head, object="chat.completion", choices=[choice], usage=usage), SMALL)
        self.send_response(200)
        for name, value in SMALL.items():
            self.send_header(name, value)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.close_connection = True
        self.end_headers()
        chunks = [dict(choices=[dict(index=0, delta=dict(role="assistant", content=text), finish_reason=None)]),
                  dict(choices=[dict(index=0, delta={}, finish_reason="stop")])]
        if (request.get("stream_options") or {}).get("include_usage"):
            chunks.append(dict(choices=[], usage=usage))
        for chunk in chunks:
            self.wfile.write(b"data: " + json.dumps(dict(head, object="chat.completion.chunk", **chunk)).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")

    def answer_native(self, native, request, call, text, usage, team):
        """Sends a local answer in the format of the call. native: the format, one of FORMATS. request: the call as the app sent it."""
        found = native.message(request, call, text, usage)
        if native is responses:
            self.proxy.remember(team, request, found, text)
        headers = {"request-id" if native is messages else "x-request-id": found["id"], **SMALL}
        if not request.get("stream"):
            return self.reply(200, found, headers)
        self.send(200, "text/event-stream", native.events(found), headers)


class LocalServer(ThreadingHTTPServer):
    """An HTTP server for 127.0.0.1 that keeps the address as its name.

    HTTPServer looks up the host name of the address. On some Macs, such as GitHub's runners, that goes to multicast
    DNS and takes 35 seconds.
    """
    request_queue_size = 1024  # many apps may connect at the same moment. A full queue makes them wait for seconds

    def server_bind(self):
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], ConnectionError):  # else the app or the browser went away
            super().handle_error(request, client_address)


def serve(proxy, port, host="127.0.0.1", access=None):
    """An HTTP server, not started yet. Port 0 picks a free one. access: who may use it, or None for programs on this computer."""
    class Server(LocalServer):
        address_family = socket.AF_INET6 if ":" in host else socket.AF_INET
        daemon_threads = True
    return Server((host, port), type("BoundHandler", (Handler,), {"proxy": proxy, "ops": ops.Ops(proxy), "access": access or Access()}))
