"""The call log and the state of each group, in one SQLite file. A call and the state it led to are saved together."""
import fcntl
import json
import os
import sqlite3
import time

from .savings import guess

SCHEMA = """
CREATE TABLE IF NOT EXISTS calls (id INTEGER PRIMARY KEY, time REAL, grp TEXT, key TEXT, served TEXT, model TEXT,
                                  status INTEGER, request TEXT, answer TEXT, note TEXT);
CREATE TABLE IF NOT EXISTS checks (call INTEGER, time REAL, small TEXT, big TEXT, doubt REAL, wrong INTEGER);
CREATE TABLE IF NOT EXISTS groups (id TEXT PRIMARY KEY, state TEXT);
CREATE TABLE IF NOT EXISTS points (grp TEXT, phase TEXT, point TEXT);
CREATE INDEX IF NOT EXISTS points_of ON points (grp);
"""
# Added later, so an old file gets them too. The tokens of a call are those of the model that answered it. In checks they are
# the big model's tokens of a check of a local answer. `guessed` is 1 when they were counted from the text. local_seconds is
# the time that the small model spent on the call, also when its answer was not used. cost is the dollars that the big
# model's API reported for the call, as OpenRouter does, or null. team is the team whose key the call carried, or null.
# origin is "own" when the answer came from the user's own records. Null means that the big model gave it or that nobody knows.
COLUMNS = {"calls": ("prompt_tokens INTEGER", "completion_tokens INTEGER", "guessed INTEGER", "local_seconds REAL", "cost REAL", "team TEXT",
                     "origin TEXT"),
           "checks": ("prompt_tokens INTEGER", "completion_tokens INTEGER", "guessed INTEGER", "cost REAL")}


class Store:
    """Use it under one lock. The log holds prompts, so only the owner can read it.

    A call is served "big", "local" or "imported". An imported one came from an old log of the big model
    or, with the origin "own", from the user's own records.
    forget() removes the text of old calls and keeps their numbers. delete() removes groups. What they remove is overwritten.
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
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.execute("PRAGMA secure_delete=ON")  # removed text is overwritten with zeros and not only marked as free
        self.db.executescript(SCHEMA)
        self._add_columns()

    def _add_columns(self):
        """Adds the new columns to a file of an older promptjit. Its tokens are counted from the text, once."""
        added = set()
        for table, columns in COLUMNS.items():
            have = {row[1] for row in self.db.execute(f"PRAGMA table_info({table})")}
            for column in columns:
                if column.split()[0] not in have:
                    self.db.execute(f"ALTER TABLE {table} ADD COLUMN {column}")
                    added.add(column.split()[0])
        self.db.commit()
        if "prompt_tokens" not in added:
            return
        old = self.db.execute("SELECT id, request, answer FROM calls WHERE served = 'big' AND status = 200 AND prompt_tokens IS NULL")
        self.db.executemany("UPDATE calls SET prompt_tokens = ?, completion_tokens = ?, guessed = 1 WHERE id = ?",
                            [(*guess(json.loads(request)["messages"], answer), id) for id, request, answer in old.fetchall()])
        old = self.db.execute("SELECT checks.rowid, request, big FROM checks JOIN calls ON calls.id = checks.call "
                              "WHERE served = 'local' AND checks.prompt_tokens IS NULL")
        self.db.executemany("UPDATE checks SET prompt_tokens = ?, completion_tokens = ?, guessed = 1 WHERE rowid = ?",
                            [(*guess(json.loads(request)["messages"], big), id) for id, request, big in old.fetchall()])
        self.db.commit()

    def call(self, group, key, served, model, status, request, answer, note=None, tokens=(None, None, None), local_seconds=None, cost=None,
             team=None, origin=None):
        """tokens: (prompt, completion, guessed) of the model that answered. cost: the dollars that its API reported, or None."""
        row = (time.time(), group, key, served, model, status, request, answer, note, *tokens, local_seconds, cost, team, origin)
        return self.db.execute("INSERT INTO calls (time, grp, key, served, model, status, request, answer, note, prompt_tokens, "
                               "completion_tokens, guessed, local_seconds, cost, team, origin) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                               row).lastrowid

    def check(self, call, small, big, doubt, wrong, tokens=(None, None, None), cost=None):
        """tokens and cost: those of the big model when it was asked only to check a local answer."""
        doubt = None if doubt == float("inf") else doubt
        self.db.execute("INSERT INTO checks (call, time, small, big, doubt, wrong, prompt_tokens, completion_tokens, guessed, cost) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", (call, time.time(), small, big, doubt, wrong, *tokens, cost))

    def spent(self, call, seconds):
        """Adds the time that the small model spent on a call after it was logged."""
        self.db.execute("UPDATE calls SET local_seconds = coalesce(local_seconds, 0) + ? WHERE id = ?", (seconds, call))

    def totals(self, group):
        """What the group's calls used so far, in the form of savings.EMPTY."""
        def sums(table):
            return (f"count(*), coalesce(sum({table}.prompt_tokens), 0), coalesce(sum({table}.completion_tokens), 0), "
                    f"coalesce(sum({table}.guessed), 0), coalesce(sum({table}.cost), 0.0), count({table}.cost), "
                    f"coalesce(sum(CASE WHEN {table}.cost IS NULL THEN {table}.prompt_tokens END), 0), "
                    f"coalesce(sum(CASE WHEN {table}.cost IS NULL THEN {table}.completion_tokens END), 0)")
        names = ("calls", "in", "out", "guessed", "cost", "costed", "rest_in", "rest_out")
        big = self.db.execute(f"SELECT {sums('calls')} FROM calls WHERE grp = ? AND served = 'big' AND prompt_tokens IS NOT NULL",
                              (group,)).fetchone()
        local = self.db.execute("SELECT coalesce(sum(served = 'local'), 0), coalesce(sum(local_seconds), 0) FROM calls WHERE grp = ?",
                                (group,)).fetchone()
        checks = self.db.execute(f"SELECT {sums('checks')} FROM checks JOIN calls ON calls.id = checks.call "
                                 "WHERE grp = ? AND served = 'local' AND checks.prompt_tokens IS NOT NULL", (group,)).fetchone()
        return dict(local_calls=local[0], local_seconds=local[1], **{f"big_{k}": v for k, v in zip(names, big)},
                    **{f"check_{k}": v for k, v in zip(names, checks)})

    def spent_since(self, since, price):
        """The dollars paid to the big model since a time: the cost that its API reported, or else the tokens at the price."""
        dollars = "coalesce(sum(coalesce(cost, (prompt_tokens * ? + completion_tokens * ?) / 1e6)), 0)"
        prices = (price["input"], price["output"], since)
        return (self.db.execute(f"SELECT {dollars} FROM calls WHERE served = 'big' AND time >= ?", prices).fetchone()[0] +
                self.db.execute(f"SELECT {dollars} FROM checks WHERE time >= ?", prices).fetchone()[0])

    def answers(self, group, own=False):
        """(key, request, answer) of each call that the big model answered, the oldest first. Checked local calls count too.

        Imported calls come from older logs, so they come before the rest. own: only the answers from the user's own records.
        """
        if own:
            return self.db.execute("SELECT key, request, answer FROM calls WHERE grp = ? AND origin = 'own' AND answer IS NOT NULL ORDER BY id",
                                   (group,))
        rows = self.db.execute("SELECT key, request, answer, served = 'imported' AS old, id FROM calls WHERE grp = ? AND served IN "
                               "('big', 'imported') AND answer IS NOT NULL UNION ALL SELECT key, request, big, 0, id FROM calls "
                               "JOIN checks ON checks.call = calls.id WHERE grp = ? AND served = 'local' AND big IS NOT NULL AND request IS NOT NULL "
                               "ORDER BY old DESC, id", (group, group))
        return (row[:3] for row in rows)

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

    def _wipe(self):
        """Moves the removed text out of the write-ahead log too, so no copy of it stays on the disk."""
        self.db.commit()
        if self.db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]:
            print("promptjit: another program reads calls.db, so its journal calls.db-wal may still hold removed text", flush=True)

    def close(self):
        self.db.commit()
        self.db.close()
        self.lock_file.close()
