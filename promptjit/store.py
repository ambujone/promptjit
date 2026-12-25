"""The call log and the state of each group, in one SQLite file. A call and the state it led to are saved together."""
import fcntl
import json
import math
import os
import re
import sqlite3
import time
from urllib.parse import quote

from . import prompts
from .erase import text_of
from .savings import COUNTS, EMPTY, price_of

SCHEMA = """
CREATE TABLE IF NOT EXISTS calls (id INTEGER PRIMARY KEY, time REAL, grp TEXT, key TEXT, served TEXT, model TEXT,
                                  status INTEGER, request TEXT, answer TEXT, note TEXT, prompt_tokens INTEGER,
                                  completion_tokens INTEGER, guessed INTEGER, local_seconds REAL, cost REAL, team TEXT,
                                  origin TEXT, cache_read INTEGER, cache_write INTEGER);
CREATE TABLE IF NOT EXISTS checks (call INTEGER, time REAL, small TEXT, big TEXT, doubt REAL, wrong INTEGER, prompt_tokens INTEGER,
                                   completion_tokens INTEGER, guessed INTEGER, cost REAL, cache_read INTEGER, cache_write INTEGER);
CREATE TABLE IF NOT EXISTS groups (id TEXT PRIMARY KEY, state TEXT);
CREATE TABLE IF NOT EXISTS points (grp TEXT, phase TEXT, point TEXT);
CREATE INDEX IF NOT EXISTS points_of ON points (grp);
"""
IDS = 1  # raise it when prompts.group_id() changes. A log of an older version then gets the new ids at its next start
# The tokens of a call are those of the model that answered it. In checks they are the big model's tokens of a check of a
# local answer. `guessed` is 1 when they were counted from the text. local_seconds is
# the time that the small model spent on the call, also when its answer was not used. cost is the dollars that the big
# model's API reported for the call, as OpenRouter does, or null. team is the team whose key the call carried, or null.
# origin is "own" when the answer came from the user's own records. Null means that the big model gave it or that nobody knows.
# cache_read and cache_write are the prompt tokens that the big model read from its cache and wrote to it. For a local answer
# cache_read is what the big model would have read.


class Store:
    """Use it under one lock. The log holds prompts, so only the owner can read it.

    A call is served "big", "local" or "imported". An imported one came from an old log of the big model
    or, with the origin "own", from the user's own records.
    forget() removes the text of old calls and keeps their numbers. erase() does it for the calls that find() found.
    delete() removes groups. What they remove is overwritten.
    """

    def __init__(self, folder):
        os.makedirs(folder, mode=0o700, exist_ok=True)
        self.lock_file = open(os.path.join(folder, "lock"), "w")
        try:
            fcntl.flock(self.lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise ValueError(f"another promptjit uses {folder}") from None
        path = os.path.join(folder, "calls.db")
        os.close(os.open(path, os.O_CREAT | os.O_RDWR, 0o600))
        self.db = sqlite3.connect(path, check_same_thread=False)
        # SQLite writes calls to files of its own while it sorts them or writes the log anew. They belong in this folder and not in /tmp
        self.db.execute("PRAGMA temp_store_directory = '{}'".format(os.path.abspath(folder).replace("'", "''")))
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.execute("PRAGMA secure_delete=ON")  # removed text is overwritten with zeros and not only marked as free
        self.db.executescript(SCHEMA)
        if self.db.execute("PRAGMA user_version").fetchone()[0] < IDS:
            self._new_ids()

    def _new_ids(self):
        """Gives the groups of an older version the ids of this one, so that each goes on with its model, its trial and its answers.

        When several groups become one, such as one for each day, the one that serves or has the most calls goes on. The others stay in the
        log as they are and only their imported answers move to it.
        """
        self.db.execute("BEGIN")  # all of it or nothing
        states, same = self.groups(), {}
        for old, request, _ in self.db.execute("SELECT grp, request, max(id) FROM calls WHERE request IS NOT NULL GROUP BY grp").fetchall():
            request = json.loads(request)
            if parts := prompts.split(request):
                same.setdefault(prompts.group_id(request, parts[0]), []).append(old)

        def rank(old):
            group = states[old]["group"] if old in states else {}
            return group.get("phase") == "live", bool(group.get("model")), group.get("calls", 0), old
        self.db.execute("CREATE INDEX of_group ON calls (grp)")
        for new, olds in same.items():
            best = max(olds, key=rank)
            if olds == [new]:
                continue
            for a, b in ((new, "-"), (best, new), ("-", best)) if best != new else ():  # another group may have the new id already
                for table, column in (("calls", "grp"), ("points", "grp"), ("groups", "id")):
                    self.db.execute(f"UPDATE {table} SET {column} = ? WHERE {column} = ?", (b, a))
            self.db.executemany("UPDATE calls SET grp = ? WHERE grp = ? AND served = 'imported'", [(new, old) for old in {*olds, best} - {new}])
        self.db.execute("DROP INDEX of_group")
        self.db.execute(f"PRAGMA user_version = {IDS}")
        self.db.commit()

    @classmethod
    def reading(cls, folder):
        """The log for reading alone, also while promptjit runs. All reads until close() see the same calls."""
        store, path = cls.__new__(cls), os.path.join(folder, "calls.db")
        if not os.path.isfile(path):
            raise ValueError(f"there is no log in {folder}. Start promptjit and send it calls first")
        store.db, store.lock_file = sqlite3.connect(f"file:{quote(path)}?mode=ro", uri=True), None
        store.db.execute("BEGIN")
        return store

    def call(self, group, key, served, model, status, request, answer, note=None, tokens=(None, None, None), local_seconds=None, cost=None,
             team=None, origin=None, cached=(0, 0)):
        """tokens: (prompt, completion, guessed) of the model that answered. cost: the dollars that its API reported, or None.

        cached: the (read, written) tokens of the big model's cache.
        """
        row = (time.time(), group, key, served, model, status, request, answer, note, *tokens, local_seconds, cost, team, origin, *cached)
        return self.db.execute("INSERT INTO calls (time, grp, key, served, model, status, request, answer, note, prompt_tokens, completion_tokens, "
                               "guessed, local_seconds, cost, team, origin, cache_read, cache_write) "
                               f"VALUES ({', '.join('?' * len(row))})", row).lastrowid

    def check(self, call, small, big, doubt, wrong, tokens=(None, None, None), cost=None, cached=(0, 0)):
        """tokens, cost and cached: those of the big model when it was asked only to check a local answer."""
        doubt = None if doubt == float("inf") else doubt
        row = (call, time.time(), small, big, doubt, wrong, *tokens, cost, *cached)
        self.db.execute("INSERT INTO checks (call, time, small, big, doubt, wrong, prompt_tokens, completion_tokens, guessed, cost, cache_read, "
                        f"cache_write) VALUES ({', '.join('?' * len(row))})", row)

    def spent(self, call, seconds):
        """Adds the time that the small model spent on a call after it was logged."""
        self.db.execute("UPDATE calls SET local_seconds = coalesce(local_seconds, 0) + ? WHERE id = ?", (seconds, call))

    def totals(self, since=0):
        """{group: what its calls used from a time on} in the form of savings.EMPTY, from one read of the log for each kind of call."""
        def sums(table):
            """In the order of savings.COUNTS."""
            total = lambda column: f"coalesce(sum({table}.{column}), 0)"
            rest = lambda column: f"coalesce(sum(CASE WHEN {table}.cost IS NULL THEN {table}.{column} END), 0)"
            return ", ".join(["count(*)", total("prompt_tokens"), total("completion_tokens"), total("guessed"), f"coalesce(sum({table}.cost), 0.0)",
                              f"count({table}.cost)", rest("prompt_tokens"), rest("completion_tokens"), total("cache_read"), total("cache_write"),
                              rest("cache_read"), rest("cache_write")])
        big = self.db.execute(f"SELECT grp, {sums('calls')} FROM calls WHERE time >= ? AND served = 'big' AND prompt_tokens IS NOT NULL GROUP BY grp",
                              (since,))
        local = self.db.execute("SELECT grp, coalesce(sum(served = 'local'), 0), coalesce(sum(local_seconds), 0), "
                                "coalesce(sum(CASE WHEN served = 'local' THEN cache_read END), 0) FROM calls WHERE time >= ? GROUP BY grp", (since,))
        checks = self.db.execute(f"SELECT grp, {sums('checks')} FROM checks JOIN calls ON calls.id = checks.call "
                                 "WHERE calls.time >= ? AND served = 'local' AND checks.prompt_tokens IS NOT NULL GROUP BY grp", (since,))
        found = {}
        for names, rows in ((("local_calls", "local_seconds", "local_read"), local), ([f"big_{k}" for k in COUNTS], big),
                            ([f"check_{k}" for k in COUNTS], checks)):
            for group, *values in rows:
                found.setdefault(group, dict(EMPTY)).update(zip(names, values))
        return found

    def days(self, since):
        """(time of the first call, days with calls, {group: (calls, local ones)}) of the app's calls from a time on. The days are those of this computer."""
        rows = self.db.execute("SELECT grp, date(time, 'unixepoch', 'localtime'), min(time), count(*), sum(served = 'local') FROM calls "
                               "WHERE time >= ? AND served IN ('big', 'local') GROUP BY 1, 2", (since,)).fetchall()
        calls = {}
        for group, _, _, n, local in rows:
            before = calls.get(group, (0, 0))
            calls[group] = before[0] + n, before[1] + local
        return min((row[2] for row in rows), default=None), len({row[1] for row in rows}), calls

    def checked(self, since):
        """(group, key, wrong) of each check of a local answer to a call from a time on. A call without its key counts as a message of its own."""
        return self.db.execute("SELECT grp, coalesce(key, calls.id), wrong FROM checks JOIN calls ON calls.id = checks.call "
                               "WHERE calls.time >= ? AND served = 'local'", (since,)).fetchall()

    def spent_since(self, since, price):
        """The dollars paid to the big model since a time: the cost that its API reported, or else the tokens at the price."""
        sums = ("coalesce(sum(cost), 0.0), " + ", ".join(f"coalesce(sum(CASE WHEN cost IS NULL THEN {column} END), 0)" for column in
                                                         ("prompt_tokens", "completion_tokens", "cache_read", "cache_write")))
        rows = [self.db.execute(f"SELECT {sums} FROM {table} WHERE {which}time >= ?", (since,)).fetchone()
                for table, which in (("calls", "served = 'big' AND "), ("checks", ""))]
        return sum(cost + price_of(price, tokens[:2], tokens[2:]) for cost, *tokens in rows)

    def answers(self, group, own=False, since=0):
        """(key, request, answer) of each call that the big model answered, the oldest first. Checked local calls count too.

        Imported calls come from older logs, so they come before the rest. own: only the answers from the user's own records.
        since: leaves out the calls of the app before this time.
        """
        if own:
            return self.db.execute("SELECT key, request, answer FROM calls WHERE grp = ? AND origin = 'own' AND answer IS NOT NULL ORDER BY id",
                                   (group,))
        rows = self.db.execute("SELECT key, request, answer, served = 'imported' AS old, id FROM calls WHERE grp = ? AND served IN "
                               "('big', 'imported') AND answer IS NOT NULL AND (served = 'imported' OR time >= ?) UNION ALL SELECT key, request, big, 0, id FROM calls "
                               "JOIN checks ON checks.call = calls.id WHERE grp = ? AND served = 'local' AND big IS NOT NULL AND request IS NOT NULL "
                               "AND calls.time >= ? ORDER BY old DESC, id", (group, since, group, since))
        return (row[:3] for row in rows)

    def oldest(self, group, own=False, since=0):
        """The time of the first call that answers() can give, or None."""
        return self.db.execute("SELECT min(time) FROM calls WHERE grp = ? AND request IS NOT NULL AND (served = 'imported' OR time >= ?)"
                               + " AND origin = 'own'" * own, (group, since)).fetchone()[0]

    def first(self, group):
        """The time of the first call of a group, also of one whose text is removed, or None."""
        return self.db.execute("SELECT min(time) FROM calls WHERE grp = ?", (group,)).fetchone()[0]

    def imported(self, group=None):
        """(group, key, answer) of each imported call, the oldest first."""
        return self.db.execute("SELECT grp, key, answer FROM calls WHERE served = 'imported' AND answer IS NOT NULL AND grp = coalesce(?, grp) "
                               "ORDER BY id", (group,))

    def imported_groups(self):
        """{group: one of its requests} for the groups that only imported calls know."""
        return dict(self.db.execute("SELECT grp, request FROM calls WHERE served = 'imported' AND request IS NOT NULL "
                                    "AND grp NOT IN (SELECT id FROM groups) GROUP BY grp"))

    def app_groups(self):
        """{group: calls} of the calls that an app sent, in the log or in old logs."""
        return dict(self.db.execute("SELECT grp, count(*) FROM calls WHERE origin IS NULL AND request IS NOT NULL GROUP BY grp"))

    def app_calls(self, group, most):
        """(request, the big model's answer or None) of the latest calls that an app sent, the latest first."""
        return self.db.execute("SELECT request, CASE WHEN served != 'local' THEN answer END FROM calls WHERE grp = ? AND origin IS NULL "
                               "AND request IS NOT NULL ORDER BY served = 'imported', id DESC LIMIT ?", (group, most)).fetchall()

    def marks(self):
        """The notes of the imported calls. Each names the call and its answer, so a call is imported once."""
        return {note for note, in self.db.execute("SELECT note FROM calls WHERE served = 'imported'")}

    def point(self, group, point):
        self.db.execute("INSERT INTO points VALUES (?, ?, ?)", (group, point["phase"], json.dumps(point)))

    def points(self, group, most):
        """About `most` of the group's points, the oldest first. Those next to a change of phase stay."""
        step = self.db.execute("SELECT count(*) / ? + 1 FROM points WHERE grp = ?", (most, group)).fetchone()[0]
        rows = self.db.execute("SELECT point FROM (SELECT rowid AS id, point, phase, row_number() OVER w AS i, lag(phase) OVER w AS before, "
                               "lead(phase) OVER w AS after FROM points WHERE grp = ? WINDOW w AS (ORDER BY rowid)) "
                               "WHERE i % ? = 0 OR phase IS NOT before OR phase IS NOT after ORDER BY id", (group, step))
        return [json.loads(point) for point, in rows]

    def save(self, group, state):
        self.db.execute("INSERT OR REPLACE INTO groups VALUES (?, ?)", (group, json.dumps(state)))
        self.db.commit()

    def groups(self):
        return {name: json.loads(state) for name, state in self.db.execute("SELECT id, state FROM groups")}

    def forget(self, before, groups=None):
        """Removes the text of the calls before a time, of all groups or of some. Their counts, tokens and costs stay.

        The note of an imported call stays: it is a hash that keeps the call from being imported again. Returns the number of calls.
        """
        where, values = "time < ?", [before]
        if groups is not None:
            where += f" AND grp IN ({', '.join('?' * len(groups))})"
            values += list(groups)
        self.db.execute(f"UPDATE checks SET small = NULL, big = NULL WHERE call IN (SELECT id FROM calls WHERE {where}) "
                        "AND (small IS NOT NULL OR big IS NOT NULL)", values)
        found = self.db.execute(f"UPDATE calls SET request = NULL, answer = NULL, note = CASE WHEN served = 'imported' THEN note END "
                                f"WHERE {where} AND (request IS NOT NULL OR answer IS NOT NULL OR served != 'imported' AND note IS NOT NULL)",
                                values).rowcount
        self._wipe()
        return found

    def delete(self, groups=None):
        """Removes all of some groups: their calls, checks, state and points. All groups when `groups` is None. Returns the calls."""
        values = list(groups or ())
        of = lambda column: "" if groups is None else f" WHERE {column} IN ({', '.join('?' * len(values))})"
        self.db.execute(f"DELETE FROM checks WHERE call IN (SELECT id FROM calls{of('grp')})", values)
        found = self.db.execute("DELETE FROM calls" + of("grp"), values).rowcount
        self.db.execute("DELETE FROM groups" + of("id"), values)
        self.db.execute("DELETE FROM points" + of("grp"), values)
        self._wipe()
        return found

    def find(self, holds):
        """{group: {call: time}} of the calls whose text holds something. holds: text -> bool.

        The time is infinite when no model can have learned from the call, because the big model gave no answer to it.
        """
        found, checked = {}, {}
        for call, small, big in self.db.execute("SELECT call, small, big FROM checks WHERE small IS NOT NULL OR big IS NOT NULL"):
            in_check, learned = checked.get(call, (False, False))
            checked[call] = in_check or holds(small) or holds(big), learned or big is not None
        rows = self.db.execute("SELECT id, grp, time, served, request, answer, CASE WHEN served != 'imported' THEN note END FROM calls")
        for call, group, when, served, request, answer, note in rows:
            in_check, learned = checked.get(call, (False, False))
            if in_check or holds(request and text_of(request)) or holds(answer) or holds(note):
                found.setdefault(group, {})[call] = when if learned or served != "local" and answer is not None else math.inf
        return found

    def request_without(self, group, calls):
        """One logged request of a group that is none of these calls, or None."""
        rows = self.db.execute("SELECT id, request FROM calls WHERE grp = ? AND request IS NOT NULL ORDER BY id DESC", (group,))
        return next((request for call, request in rows if call not in calls), None)

    def latest_requests(self):
        """{group: its latest logged request} of the groups whose text is not removed."""
        return dict(self.db.execute("SELECT grp, request FROM calls WHERE id IN "
                                    "(SELECT max(id) FROM calls WHERE request IS NOT NULL GROUP BY grp)"))

    def size(self, groups):
        """The number of calls of these groups."""
        return sum(self.db.execute("SELECT count(*) FROM calls WHERE grp = ?", (group,)).fetchone()[0] for group in groups)

    def erase(self, calls, states):
        """Removes the text of these calls, also the hash of their message and the mark of an import, and saves these states of groups.

        Their counts, tokens and costs stay. The file is written anew, so its free space holds nothing of them either.
        states: {group: state} of all groups, since they can hold the hashes too.
        """
        calls, keys = [(call,) for call in calls], lambda: {key for key, in self.db.execute("SELECT DISTINCT key FROM calls WHERE key IS NOT NULL")}
        before = keys()
        self.db.executemany("UPDATE checks SET small = NULL, big = NULL WHERE call = ?", calls)
        self.db.executemany("UPDATE calls SET request = NULL, answer = NULL, note = NULL, key = NULL WHERE id = ?", calls)
        gone = {key: os.urandom(6).hex() for key in before - keys()}  # each stays a message of its own in the counts of the checks
        hidden = lambda text: re.sub(r'"([0-9a-f]{12})"', lambda m: f'"{gone.get(m[1], m[1])}"', text)
        self.db.executemany("INSERT OR REPLACE INTO groups VALUES (?, ?)", [(group, hidden(json.dumps(state))) for group, state in states.items()])
        self.db.commit()
        try:
            self.db.execute("VACUUM")
        except sqlite3.Error as e:
            raise ValueError(f"the text is removed but calls.db could not be written anew, so its free space may still hold some of it: {e}. "
                             "Run the same command again") from e
        if not self._wipe():
            raise ValueError("Stop that program and run the same command again")

    def _wipe(self):
        """Moves the removed text out of the write-ahead log too, so no copy of it stays on the disk. Returns whether that worked."""
        self.db.commit()
        if self.db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]:
            print("promptjit: another program reads calls.db, so calls.db and its journal calls.db-wal may still hold removed text", flush=True)
            return False
        return True

    def close(self):
        self.db.commit()
        self.db.close()
        if self.lock_file:
            self.lock_file.close()
