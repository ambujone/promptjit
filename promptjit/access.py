"""Who may use a shared promptjit: team keys, calls a minute for each team and the big model's spend for each day."""
import collections
import hashlib
import hmac
import ipaddress
import json
import math
import threading
import time

SHORTEST = 16  # characters of a key, so that no one can guess one
DAY = 86400


def digest(key):
    return hashlib.sha256(key.encode()).digest()


def read_keys(path):
    """{digest of a key: team} from a file. The keys themselves are not kept.

    The file has one team on each line as "team key". # starts a comment. A file that starts with { is JSON: {"team": "key"}.
    """
    with open(path, encoding="utf-8") as f:
        text = f.read()
    if text.lstrip().startswith("{"):
        try:
            pairs = list(json.loads(text).items())
        except ValueError as e:
            raise ValueError(f"the key file {path} is no JSON object: {e}") from None
        where = [f"team {team!r}" for team, _ in pairs]
    else:
        lines = [(n, line.split()) for n, line in enumerate(text.splitlines(), 1) if line.strip() and not line.lstrip().startswith("#")]
        if any(len(words) != 2 for _, words in lines):
            n = next(n for n, words in lines if len(words) != 2)
            raise ValueError(f"line {n} of the key file {path} must be a team and its key with a space between them")
        pairs, where = [tuple(words) for _, words in lines], [f"line {n}" for n, _ in lines]
    keys = {}
    for (team, key), at in zip(pairs, where):
        if not isinstance(key, str) or len(key) < SHORTEST:
            raise ValueError(f"the key at {at} of {path} needs at least {SHORTEST} characters")
        if digest(key) in keys:
            raise ValueError(f"the key at {at} of {path} is there twice")
        if team in keys.values():
            raise ValueError(f"the team at {at} of {path} has a key already")
        keys[digest(key)] = team
    if not keys:
        raise ValueError(f"the key file {path} has no keys")
    return keys


def loopback(host):
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host == "localhost"


class Rate:
    """At most `most` calls of each team in any minute."""

    def __init__(self, most, clock=time.monotonic):
        self.most, self.clock, self.lock = most, clock, threading.Lock()
        self.calls = collections.defaultdict(collections.deque)

    def wait(self, team):
        """0 when the call may go. Else the seconds until the team may call again."""
        with self.lock:
            now, calls = self.clock(), self.calls[team]
            while calls and calls[0] <= now - 60:
                calls.popleft()
            if len(calls) >= self.most:
                return max(1, math.ceil(calls[0] + 60 - now))
            calls.append(now)
            return 0


class Access:
    """keys: from read_keys, or None when anyone may call. local: True when promptjit listens on this computer only."""

    def __init__(self, keys=None, local=True, calls_per_minute=None):
        self.keys, self.local = keys, local
        self.rate = Rate(calls_per_minute) if calls_per_minute else None

    def team(self, authorization):
        """The team of an Authorization header, or None. Each key is compared in the same time. So the time tells nothing about a key."""
        scheme, _, key = (authorization or "").strip().partition(" ")
        if scheme.lower() != "bearer":
            return None
        found, presented = None, digest(key.strip())
        for known, team in self.keys.items():
            if hmac.compare_digest(known, presented):
                found = team
        return found


class Spend:
    """The dollars paid to the big model in the current day (UTC) and the most that it may be."""

    def __init__(self, most, spent, clock=time.time):
        """spent: the dollars paid since the start of today."""
        self.most, self.spent, self.clock = most, spent, clock
        self.day = self.clock() // DAY

    def _today(self):
        if self.clock() // DAY != self.day:
            self.day, self.spent = self.clock() // DAY, 0.0

    def add(self, dollars):
        self._today()
        self.spent += dollars

    def over(self):
        self._today()
        return self.spent >= self.most

    def seconds_left(self):
        """Until the next day starts."""
        return math.ceil((self.day + 1) * DAY - self.clock())

    @staticmethod
    def start_of_today(now=None):
        return (time.time() if now is None else now) // DAY * DAY
