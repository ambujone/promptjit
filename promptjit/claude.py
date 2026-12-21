"""Calls to Claude in Anthropic's own format, so that Claude can cache the system prompt.

Apps speak OpenAI's chat format. api.anthropic.com takes that format too but it has no field for Anthropic's cache mark and
nothing is cached. So a call whose system prompt comes often enough goes out in Anthropic's own format with the mark at the
end of the system prompt. The reply comes back in OpenAI's format. Every other call goes out as the app sent it.

What the OpenAI format means to Claude: https://platform.claude.com/docs/en/cli-sdks-libraries/libraries/openai-sdk
The cache: https://platform.claude.com/docs/en/build-with-claude/prompt-caching
"""
import collections
import hashlib
import http.client
import json
import re
import threading

HOST = "api.anthropic.com"
VERSION = "2023-06-01"  # the next version refuses temperature, which older models take
LIFETIME = 300  # seconds that a cached prompt lives after the start of the last call that used it
PAYS = 0.25 / (0.25 + 0.9)  # writing costs a quarter of the input price more and reading saves nine tenths of it or more
RECENT = 20     # calls of a prompt that the choice looks at
PROMPTS = 1000  # prompts that are remembered
# The fewest tokens that Claude caches. A shorter prompt is not cached and costs nothing more.
MINIMUM = {"claude-opus-4-8": 1024, "claude-opus-4-1": 1024, "claude-sonnet-5": 1024, "claude-sonnet-4-6": 1024, "claude-opus-4-7": 2048,
           "claude-mythos-preview": 2048, "claude-opus-4-6": 4096, "claude-opus-4-5": 4096, "claude-haiku-4-5": 4096}
OTHERS = 512    # for the models since Claude Opus 5
# Claude ignores these in the OpenAI format, so leaving them out changes nothing
IGNORED = {"logprobs", "top_logprobs", "metadata", "prediction", "presence_penalty", "frequency_penalty", "seed", "service_tier", "audio",
           "logit_bias", "store", "user", "modalities", "reasoning_effort"}
IGNORED_IN_MESSAGE = {"name", "refusal", "audio"}
ENDS = {"end_turn": "stop", "stop_sequence": "stop", "refusal": "content_filter"}  # every other end counts as cut off


def translate(request):
    """A call that prompts.split() took in Anthropic's own format, or None if that would not be exactly the same call."""
    asked = {k: v for k, v in request.items() if v is not None and k not in IGNORED}
    most = [asked.pop(k) for k in ("max_tokens", "max_completion_tokens") if k in asked]
    if len(most) != 1 or asked.pop("n", 1) != 1:
        return None
    body, system = dict(model=asked.pop("model", None), max_tokens=most[0], messages=[]), []
    for message in asked.pop("messages"):
        message = {k: v for k, v in message.items() if v is not None and k not in IGNORED_IN_MESSAGE}
        content = message.get("content")
        if set(message) != {"role", "content"}:
            return None
        if isinstance(content, list) and any(set(p) != {"type", "text"} or p["type"] != "text" for p in content):
            return None  # such as a part with a cache mark of the app
        if message["role"] not in ("system", "developer"):
            body["messages"].append(message)
        elif isinstance(content, str) or len(content) == 1:
            system.append(content if isinstance(content, str) else content[0]["text"])
        else:
            return None  # the docs do not say how Claude joins the parts of one system message
    system = "\n".join(system)
    if not system.strip():
        return None
    body["system"] = [dict(type="text", text=system, cache_control=dict(type="ephemeral"))]

    stop, stream, options = asked.pop("stop", None), asked.pop("stream", False), asked.pop("stream_options", {})
    if stop is not None:
        body["stop_sequences"] = [stop] if isinstance(stop, str) else stop
    if stream is True:
        body["stream"] = True
    elif stream is not False or options:
        return None
    if not isinstance(options, dict) or set(options) - {"include_usage"}:
        return None
    temperature = asked.pop("temperature", 1)
    if type(temperature) not in (int, float):
        return None
    if temperature < 1:  # more counts as 1, which is the default
        body["temperature"] = temperature
    if "top_p" in asked:
        body["top_p"] = asked.pop("top_p")
    if "response_format" in asked:
        schema = schema_of(asked.pop("response_format"))
        if schema is None:
            return None
        body["output_config"] = dict(format=dict(type="json_schema", schema=schema))
    return None if asked else body


def schema_of(form):
    """The JSON schema of a response_format, or None for a form that Claude does not take in the OpenAI format."""
    found = form.get("json_schema") if isinstance(form, dict) and form.get("type") == "json_schema" else None
    if not isinstance(found, dict) or found.get("strict") is not True or set(found) - {"name", "description", "strict", "schema"}:
        return None
    return found.get("schema")


def long_enough(body):
    """Whether Claude may cache the system prompt. At two bytes for each token the guess is high, since a wrong yes costs nothing."""
    minimum = MINIMUM.get(re.sub(r"-\d{8}$", "", str(body["model"])), OTHERS)
    return len(body["system"][0]["text"].encode("utf-8", "replace")) >= 2 * minimum


class Cache:
    """Knows which system prompts come often enough that caching them pays. It keeps hashes in memory and no text."""

    def __init__(self):
        self.lock = threading.Lock()
        self.prompts = collections.OrderedDict()

    @staticmethod
    def key(body):
        """The same for calls that can share a cached prompt."""
        parts = [body["model"], body["system"], body.get("output_config")]
        return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()

    def pays(self, key, now):
        """Notes one call that starts now. True if enough of the latest calls came while the prompt could still be cached."""
        with self.lock:
            prompt = self.prompts.setdefault(key, dict(answered=None, warm=collections.deque(maxlen=RECENT), worked=False, stopped=False))
            self.prompts.move_to_end(key)
            if len(self.prompts) > PROMPTS:
                self.prompts.popitem(last=False)
            # Calls at the same time cannot read what the first of them still writes, so only an answered call counts
            prompt["warm"].append(prompt["answered"] is not None and now - prompt["answered"] < LIFETIME)
            return not prompt["stopped"] and sum(prompt["warm"]) > PAYS * len(prompt["warm"])

    def answered(self, key, started, marked):
        with self.lock:
            prompt = self.prompts.get(key)
            if prompt:
                prompt["answered"] = max(started, prompt["answered"] or started)
                prompt["worked"] |= marked

    def refused(self, key):
        """A call worked only as the app sent it. True if no marked call of the prompt ever worked, so there will be no more."""
        with self.lock:
            prompt = self.prompts.get(key)
            if not prompt or prompt["worked"]:
                return False
            prompt["stopped"] = True
            return True

    def stop(self, key):
        """No more marks for this prompt until promptjit restarts."""
        with self.lock:
            if key in self.prompts:
                self.prompts[key]["stopped"] = True


def usage_of(found):
    """Anthropic's token counts as OpenAI writes them. Its input_tokens leave out what was read from the cache or written to it."""
    read, written = found.get("cache_read_input_tokens") or 0, found.get("cache_creation_input_tokens") or 0
    prompt, completion = found["input_tokens"] + read + written, found["output_tokens"]
    return dict(prompt_tokens=prompt, completion_tokens=completion, total_tokens=prompt + completion,
                prompt_tokens_details=dict(cached_tokens=read, cache_write_tokens=written))


class Reply:
    """An open reply of Claude in Anthropic's own format that reads as one in OpenAI's format."""

    def __init__(self, reply, request, not_cached, created):
        """not_cached: called when Claude neither read nor wrote the cache, since the prompt is too short for it."""
        self.reply, self.not_cached, self.created = reply, not_cached, created
        self.status, self.headers, self.connection = reply.status, reply.headers, reply.connection
        if "request-id" in self.headers:
            self.headers["x-request-id"] = self.headers["request-id"]
        self.with_usage = bool((request.get("stream_options") or {}).get("include_usage"))
        self.usage = None  # known after the end, also when the app did not ask a stream for it
        self.whole = None
        self.counts, self.head, self.rest = {}, {}, b""

    def complete(self):
        """Reads a reply that is no stream before the app gets any of it. False if it cannot be turned into OpenAI's format."""
        if "text/event-stream" not in self.headers.get("Content-Type", ""):
            try:
                self.whole = self.read()
            except http.client.HTTPException:
                return False
        return True

    def read(self):
        if self.whole is not None:
            return self.whole
        data = self.reply.read()
        try:
            found = json.loads(data)
            if self.status != 200:
                return json.dumps(error_of(found)).encode()
            self._count(found["usage"])
            text = "".join(block["text"] for block in found["content"] if block["type"] == "text")  # its thinking stays out
            choice = dict(index=0, message=dict(role="assistant", content=text), finish_reason=ENDS.get(found["stop_reason"], "length"))
            return json.dumps(dict(id=found["id"], object="chat.completion", created=self.created, model=found["model"], choices=[choice],
                                   usage=self.usage)).encode()
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            if self.status != 200:
                return data  # an error page of something between here and Claude
            raise http.client.HTTPException("not a reply of Claude") from e

    def read1(self, size):
        """The next events of a stream in OpenAI's format. b"" at the end."""
        while True:
            part = self.reply.read1(size)
            if not part:
                return b""
            *lines, self.rest = (self.rest + part).split(b"\n")
            try:
                data = b"".join(self._event(json.loads(line[5:])) for line in lines if line.startswith(b"data:"))
            except (ValueError, KeyError, TypeError, AttributeError) as e:
                raise http.client.HTTPException("not a stream of Claude") from e
            if data:
                return data

    def _event(self, event):
        kind = event["type"]
        if kind == "message_start":
            message = event["message"]
            self.head = dict(id=message["id"], object="chat.completion.chunk", created=self.created, model=message["model"])
            self.counts = message["usage"]
            return self._chunk(dict(role="assistant"))
        if kind == "content_block_delta" and event["delta"]["type"] == "text_delta":
            return self._chunk(dict(content=event["delta"]["text"]))
        if kind == "message_delta":
            self._count(dict(self.counts, **{k: v for k, v in event["usage"].items() if v is not None}))
            return self._chunk({}, ENDS.get(event["delta"]["stop_reason"], "length"), **(dict(usage=self.usage) if self.with_usage else {}))
        if kind == "message_stop":
            return b"data: [DONE]\n\n"
        if kind == "error":  # after it the stream ends without its last event
            return b"data: " + json.dumps(error_of(event)).encode() + b"\n\n"
        return b""  # pings, the borders of blocks and thinking

    def _chunk(self, delta, end=None, **more):
        return b"data: " + json.dumps(dict(self.head, choices=[dict(index=0, delta=delta, finish_reason=end)], **more)).encode() + b"\n\n"

    def _count(self, counts):
        self.usage = usage_of(counts)
        if not any(self.usage["prompt_tokens_details"].values()):
            self.not_cached()


def error_of(found):
    """An error of Claude in the shape of OpenAI's."""
    error = found["error"]
    return dict(error=dict(message=error["message"], type=error["type"], param=None, code=error["type"]))
