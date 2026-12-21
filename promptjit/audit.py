"""The audit log: one JSON line for each approval, rollback, change of the model that serves and change of the settings.
A team that asked for one of these and may not gets a line too.

Lines are only added. Each one holds the SHA-256 of the line before it in "prev", so a line that was changed, added or
removed in the middle breaks the chain. The last line has no line after it: compare its hash with a copy kept elsewhere.
"""
import hashlib
import json
import os
import threading
import time

START = "0" * 64  # "prev" of the first line


def digest(line):
    return hashlib.sha256(line.encode()).hexdigest()


class Audit:
    def __init__(self, path):
        self.path, self.lock = path, threading.Lock()
        os.close(os.open(path, os.O_CREAT | os.O_WRONLY, 0o600))
        self.last = START
        with open(path, "rb+") as f:
            line = b"\n"
            for line in f:
                self.last = digest(line.decode(errors="replace").rstrip("\n"))
            if not line.endswith(b"\n"):  # a crash cut the last line, so the next one must not join it
                f.write(b"\n")

    def write(self, event, **fields):
        """Adds one line and returns it as a dict. A line that had to wait brings its own `time`."""
        with self.lock:
            entry = dict(dict(time=time.time(), event=event), **fields, prev=self.last)
            line = json.dumps(entry)
            size = os.path.getsize(self.path)
            try:
                with open(self.path, "a") as f:
                    f.write(line + "\n")
                    f.flush()
                    os.fsync(f.fileno())
            except OSError:
                os.truncate(self.path, size)  # a full disk must not leave half a line
                raise
            self.last = digest(line)
            return entry

    def last_settings(self):
        """The settings in the latest "settings" line, or None."""
        found = None
        with open(self.path) as f:
            for line in f:
                try:
                    entry = json.loads(line)
                except ValueError:
                    continue
                if isinstance(entry, dict) and entry.get("event") == "settings":
                    found = entry.get("settings")
        return found


def verify(path, known=None):
    """Checks the chain. Returns (lines, hash of the last line, problems). known: a hash of a line that must still be there."""
    problems, last, lines, found = [], START, 0, known is None
    with open(path, "rb") as f:
        for number, raw in enumerate(f, 1):
            line, lines = raw.decode(errors="replace").rstrip("\n"), number
            try:
                prev = json.loads(line).get("prev")
            except (ValueError, AttributeError):
                prev = None
            if prev != last:
                problems.append(f"line {number} does not follow the line before it: that line was changed or lines were removed or added there"
                                if prev else f"line {number} is not a line of the audit log")
            last = digest(line)
            found = found or last == known
    if not found:
        problems.append(f"no line has the hash {known}: lines at the end were removed or changed")
    return lines, last, problems
