"""Who may use a shared promptjit: team keys and where it listens."""
import hashlib
import hmac
import ipaddress
import json

SHORTEST = 16  # characters of a key, so that no one can guess one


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


class Access:
    """keys: from read_keys, or None when anyone may call. local: True when promptjit listens on this computer only."""

    def __init__(self, keys=None, local=True):
        self.keys, self.local = keys, local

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

