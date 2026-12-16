"""The call log and the state of each group, in one SQLite file. A call and the state it led to are saved together."""
import fcntl
import json
import os
import sqlite3
import time

SCHEMA = """
CREATE TABLE IF NOT EXISTS calls (id INTEGER PRIMARY KEY, time REAL, grp TEXT, key TEXT, served TEXT, model TEXT,
                                  status INTEGER, request TEXT, answer TEXT, note TEXT);
CREATE TABLE IF NOT EXISTS checks (call INTEGER, time REAL, small TEXT, big TEXT, doubt REAL, wrong INTEGER);
CREATE TABLE IF NOT EXISTS groups (id TEXT PRIMARY KEY, state TEXT);
CREATE TABLE IF NOT EXISTS points (grp TEXT, phase TEXT, point TEXT);
CREATE INDEX IF NOT EXISTS points_of ON points (grp);
"""


class Store:
    """calls and checks only grow. Use it under one lock. The log holds prompts, so only the owner can read it."""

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
        self.db.executescript(SCHEMA)

    def call(self, group, key, served, model, status, request, answer, note=None):
        row = (time.time(), group, key, served, model, status, request, answer, note)
        return self.db.execute("INSERT INTO calls VALUES (NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?)", row).lastrowid

    def check(self, call, small, big, doubt, wrong):
        doubt = None if doubt == float("inf") else doubt
        self.db.execute("INSERT INTO checks VALUES (?, ?, ?, ?, ?, ?)", (call, time.time(), small, big, doubt, wrong))

    def answers(self, group):
        """(key, request, answer) of each call that the big model answered, the oldest first. Checked local calls count too."""
        rows = self.db.execute("SELECT key, request, answer, id FROM calls WHERE grp = ? AND served = 'big' AND answer IS NOT NULL "
                               "UNION ALL SELECT key, request, big, id FROM calls JOIN checks ON checks.call = calls.id "
                               "WHERE grp = ? AND served = 'local' ORDER BY id", (group, group))
        return (row[:3] for row in rows)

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

    def close(self):
        self.db.commit()
        self.db.close()
        self.lock_file.close()
