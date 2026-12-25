"""Talks to the big model's OpenAI-compatible API and passes its replies on unchanged. See claude.py for the calls that Claude caches."""
import http.client
import json
import os
import socket
import ssl
import time
from urllib.parse import urlsplit

from . import claude, say

PRIVATE = "x-promptjit-private"  # a call with this header is not logged
# Headers that belong to one connection, that promptjit sets itself or that are meant for promptjit.
NOT_PASSED = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailer", "transfer-encoding",
              "upgrade", "host", "content-length", "accept-encoding", "expect", PRIVATE}
CUT = ("length", "content_filter")  # the ends of an answer that broke off
THINK_OPEN, THINK_CLOSE = "<think>", "</think>"


def read_key(env, path):
    """The key from the environment, or from a file that holds it alone or as NAME=key."""
    key = _find_key(env, path)
    if key and not (key.isascii() and key.isprintable()):  # no header can hold it, and the error of each call would print the key
        raise ValueError(f"the key of the big model in {env if env and os.environ.get(env) else path} holds a line break or a letter "
                         "that no key has. Set it again")
    return key


def _find_key(env, path):
    if env and os.environ.get(env):
        return os.environ[env].strip()
    if not path:
        return None
    with open(os.path.expanduser(path)) as f:
        lines = [line.strip() for line in f if line.strip() and not line.startswith("#")]
    for line in lines:
        name, equals, value = line.partition("=")
        if equals and name.replace("export ", "").strip() == env:
            return value.strip().strip("'\"")
    if len(lines) == 1 and "=" not in lines[0]:
        return lines[0]
    raise ValueError(f"the key file has no line {env}=...")


class Big:
    def __init__(self, base_url, key, timeout, headers=None, plain_marks=False):
        self.url, self.timeout, self._key = urlsplit(base_url.rstrip("/")), timeout, key
        self.headers = dict(headers or {})  # fixed headers that win over the app's
        self.plain_marks = plain_marks  # names of special tokens in a message stay text. See marks.py
        if self.url.scheme not in ("http", "https") or not self.url.hostname:
            raise ValueError("base_url must start with http:// or https://")
        self.tls = ssl.create_default_context() if self.url.scheme == "https" else None  # reading the certificates takes a few ms
        self.cache = claude.Cache() if self.url.hostname == claude.HOST else None  # OpenAI caches without a mark

    def open(self, method, path, body, headers):
        """Returns the open reply. `path` follows the base URL. Without a key of its own it sends the app's."""
        if self.tls:
            connection = http.client.HTTPSConnection(self.url.hostname, self.url.port, timeout=self.timeout, context=self.tls)
        else:
            connection = http.client.HTTPConnection(self.url.hostname, self.url.port, timeout=self.timeout)
        fixed = {k.lower() for k in self.headers}
        sent = {k: v for k, v in headers.items()
                if k.lower() not in NOT_PASSED | fixed | ({"authorization"} if self._key else set())}
        if self._key:
            sent = {k: self._key if k.lower() in ("x-api-key", "api-key") else v for k, v in sent.items()}  # Anthropic's client sends its key there
            sent["Authorization"] = f"Bearer {self._key}"
        sent.update(self.headers)
        try:
            connection.request(method, self.url.path + path, body, sent)
            reply = connection.getresponse()
        except BaseException:
            connection.close()
            raise
        reply.connection = connection  # closed by the caller
        return reply

    def chat(self, body, headers, request):
        """Opens the reply to one chat call. body: the call as the app sent it. request: the same call as an object.

        A system prompt that comes often enough goes to Claude with a cache mark. If that does not work the call goes out as it is.
        """
        native = self.cache and claude.translate(request)
        if not native or not claude.long_enough(native):
            return self.open("POST", "/chat/completions", body, headers)
        key, started = self.cache.key(native), time.monotonic()
        marked = self.cache.pays(key, started)
        if marked:
            sent = {k: v for k, v in headers.items() if k.lower() != "anthropic-version"}
            reply = self.open("POST", "/messages", json.dumps(native).encode(), dict(sent, **{"anthropic-version": claude.VERSION}))
            found = claude.Reply(reply, request, lambda: self.cache.stop(key), int(time.time()))
            if reply.status == 200 and found.complete():
                self.cache.answered(key, started, True)
                return found
            if reply.status == 429 or reply.status >= 500:  # the other errors may come from the translation
                return found
            reply.connection.close()
        reply = self.open("POST", "/chat/completions", body, headers)
        if reply.status == 200:
            self.cache.answered(key, started, False)
            if marked and self.cache.refused(key):
                say("promptjit: a call to Claude failed in Anthropic's own format and worked as the app sent it. "
                    "Calls with this system prompt are not cached until promptjit restarts")
        return reply

    def ask(self, request, headers):
        """One whole reply as (answer, model, usage, status). The answer is None if there is no usable one."""
        body = {k: v for k, v in request.items() if k not in ("stream", "stream_options")}
        return self._whole(lambda: self.chat(json.dumps(body).encode(), headers, body), None)

    def ask_native(self, path, body, headers, native):
        """As ask() for a call in the format of messages.py or responses.py, which goes out as the app sent it."""
        return self._whole(lambda: self.open("POST", path, body, headers), native)

    @staticmethod
    def _whole(send, native):
        try:
            reply = send()
            try:
                stream = native and "text/event-stream" in reply.headers.get("Content-Type", "")
                return (*answer_of(reply.read(), stream, native), reply.status) if reply.status == 200 else (None, None, None, reply.status)
            finally:
                reply.connection.close()
        except socket.timeout:
            return None, None, None, 504
        except (OSError, http.client.HTTPException):
            return None, None, None, 502


def cut_think(text):
    """The text without one leading <think>...</think> block. None when the block has no end."""
    if not isinstance(text, str) or not text.lstrip().startswith(THINK_OPEN):
        return text
    start = text.lstrip()
    end = start.find(THINK_CLOSE)
    return None if end < 0 else start[end + len(THINK_CLOSE):].lstrip()


def answer_of(data, stream, native=None):
    """(answer, model, usage) of a reply body. The answer is None if it broke off or is not plain text.

    usage is the reply's token count, or None. A stream has it only when the app asked for it with stream_options.
    native: messages.py or responses.py when the reply is in their format.
    """
    try:
        if native or not stream:
            reply = native.completion(data, stream) if native else json.loads(data)
            choice = reply["choices"][0]
            whole = choice.get("finish_reason") and choice["finish_reason"] not in CUT
            return cut_think(choice["message"].get("content")) if whole else None, reply.get("model"), reply.get("usage")
        text, model, end, usage = [], None, None, None
        for line in data.decode("utf-8", "replace").split("\n"):
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            chunk = json.loads(line[5:])
            model, usage = chunk.get("model") or model, chunk.get("usage") or usage
            for choice in chunk.get("choices") or []:
                text.append((choice.get("delta") or {}).get("content") or "")
                end = choice.get("finish_reason") or end
        return cut_think("".join(text)) if end and end not in CUT and any(text) else None, model, usage
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, RecursionError):
        return None, None, None
