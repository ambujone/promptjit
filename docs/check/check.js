// `promptjit check` for a browser tab. It is a port of these parts of promptjit/: logs.py, traces.py, prompts.py, prices.py, check.py,
// records.py, forecast.py and the trial in engine.py. tests/test_check_page.py compares it with the Python code.
//
// page.js runs the text of this function in a worker. So all that it needs has to be inside.
// LIST: {date, long, write, prices} of prices.py.
function checker(LIST) {
"use strict";
const LIMIT = 0.05, AIM = 0.5, SURE_AIM = 0.3, MIN_SHARE = 0.2, RISK = 0.05, CONFIRM = [150, 300, 600, 1200], CHECK_RATE = 0.1;
const LEAST = 300, MOST = 5000, HELD = 1000, MOST_HELD = 400, TRIALS = 20, MODELS = [5, 20], READ = 10000, MISS = 0.16, MISSED = 0.2, MISSED_LEAST = 3;
const REPEATS = 10, LABELS = 0.95, WORDS = 600, EPOCHS = 12, RATE = 4;
const TRIED = 3, SHOWN = 15, ROWS = 5, DAY = 24 * 60 * 60, OLD = 60, FEW = 5, CHARS = 4, UNIQUE = 16, HEAD = 1 << 20, OLDEST = 1577836800;
const TOOLS = ["tools", "functions", "web_search_options", "plugins"], BIG_ONLY = [...TOOLS, "logprobs", "top_logprobs", "audio", "modalities"];
const ROLES = ["system", "developer", "user", "assistant"], SEARCHES = /-search-(preview|api)|:online$/;
const ENDS = new Map([["end_turn", "stop"], ["stop_sequence", "stop"], ["refusal", "content_filter"]]);
const OWN = "a log of requests and replies", LANGFUSE = "Langfuse", LITELLM = "LiteLLM", HELICONE = "Helicone", OPENROUTER = "OpenRouter";
const LANGSMITH = "LangSmith", OPENTELEMETRY = "OpenTelemetry", OPENAI_BATCH = "an OpenAI batch", ANTHROPIC_BATCH = "an Anthropic batch";
const COPY = ["copy of a call that was read already", "copies of calls that were read already"], FILE = ["file that was given twice", "files that were given twice"];
const STEP = ["step of a trace that is no call of a chat model", "steps of a trace that are no calls of a chat model"];
const BARE = ["call", "calls"].map(calls => `${calls} without messages. OpenTelemetry leaves them out until your app starts with OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=span_only`);
const TWICE = ["call", "calls"].map(calls => `${calls} of a batch whose custom_id came again with other content. Check one batch at a time`);
const COLUMNS = ["traceId", "trace_id", "run_type", "request_body", "messages", "bookmarked"];
const TIMES = ["startTime", "start_time", "request_created_at", "created_at", "created", "timestamp", "time"];
const WHY = { "tools": ["uses tools", "use tools"], "several answers": ["asks for several answers", "ask for several answers"],
  "token probabilities": ["asks for token probabilities", "ask for token probabilities"], "images or audio": ["sends images or audio", "send images or audio"],
  "no fixed prompt": ["has no fixed prompt", "have no fixed prompt"],
  "not a chat": ["is not a chat with the roles system, user and assistant", "are not chats with the roles system, user and assistant"] };
const CELL_ERRORS = ["#N/A", "#REF!", "#VALUE!", "#NAME?", "#DIV/0!", "#NULL!", "#NUM!"];
const QUOTES = "the quotes around a cell do not match, so the rows after it cannot be told apart. Correct that row or save the spreadsheet as CSV again.";

// What Python does in another way than JavaScript
const SPACE = "\\t-\\r\\x1c-\\x20\\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000", LETTER = "[\\p{L}\\p{N}_]";
const EDGE = `(?:(?<=${LETTER})(?!${LETTER})|(?<!${LETTER})(?=${LETTER}))`;
const ONE_SPACE = new RegExp(`[${SPACE}]`), SPACES = new RegExp(`[${SPACE}]+`);
const NAME = new RegExp(`(?<=[${SPACE}])(?<!\\n)(?<![.!?:][${SPACE}])[A-Z][a-z]+(?![\\p{L}\\p{N}_])`, "gu");

function strip(text) {
  let from = 0, to = text.length;
  while (from < to && ONE_SPACE.test(text[from])) from++;
  while (to > from && ONE_SPACE.test(text[to - 1])) to--;
  return text.slice(from, to);
}

const lstrip = text => strip(text + "|").slice(0, -1);
const joined = text => text.split(SPACES).filter(Boolean).join(" ");
const casefold = text => Array.from(text, c => c === "ı" ? c : c.toLowerCase().toUpperCase().toLowerCase()).join("");

const isObject = value => typeof value === "object" && value !== null && !Array.isArray(value);
const has = (object, name) => Object.hasOwn(object, name);
const get = (object, name) => has(object, name) ? object[name] : null;
const of = value => isObject(value) ? value : {};
const truthy = value => Array.isArray(value) ? value.length > 0 : isObject(value) ? Object.keys(value).length > 0 : Boolean(value);
const either = (...values) => values.find(truthy) ?? values.at(-1);  // as `or`
const written = value => typeof value === "string" ? value : value === null ? "None" : value === true ? "True" : value === false ? "False" : dumps(value);  // as str()
const isCount = n => Number.isInteger(n) && n >= 0;
const isDollars = n => typeof n === "number" && 0 <= n && n < Infinity;
const add = (counts, name, n = 1) => counts.set(name, (counts.get(name) || 0) + n);
const mostCommon = counts => [...counts].sort((a, b) => b[1] - a[1]);
const sizeOf = text => text.length - (text.match(/[\ud800-\udbff][\udc00-\udfff]/g) || []).length;  // Python counts an emoji once
const start = (text, size) => Array.from(text.slice(0, 2 * size)).slice(0, size).join("");

/** A number as Python writes it: a half goes to the even digit. */
function fixed(x, digits) {
  const text = x.toFixed(digits), halves = x * 2 ** (digits + 1);
  return halves % 2 === 1 && text.at(-1) % 2 ? (text - 10 ** -digits).toFixed(digits) : text;
}
const share = (part, whole) => whole ? fixed(100 * part / whole, 0) + "%" : "0%";

/** The JSON value in a text or undefined. NaN and Infinity are no JSON but Python writes and reads them.
 * A count such as 1200.0 is no whole number for Python, so it becomes the next larger number and Number.isInteger() says no.
 * asWritten: numbers become texts, such as "12.50". */
const FLOAT = 1 + 2 ** -52;
function parse(text, asWritten = false) {
  const floats = !asWritten && /(?:[2-9]|[1-9]\d+)\.0+(?!\d)/.test(text);
  try {
    if (!asWritten && !floats) return JSON.parse(text);
  } catch {
    if (!/NaN|Infinity/.test(text)) return undefined;
  }
  try {
    return JSON.parse(text.replace(/"[^"\\]*(?:\\.[^"\\]*)*"|-?Infinity|NaN|-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?/gs, found => found[0] === '"' ? found :
      /[NI]/.test(found) ? "null" : asWritten ? `"${found}"` : /^-?(?:[2-9]|[1-9]\d+)\.0+$/.test(found) ? String(found * FLOAT) : found));
  } catch {
    return undefined;
  }
}

/** json.dumps(value, ensure_ascii=False) */
function dumps(value) {
  if (Array.isArray(value)) return `[${value.map(dumps).join(", ")}]`;
  if (isObject(value)) return `{${Object.keys(value).map(k => `${JSON.stringify(k)}: ${dumps(value[k])}`).join(", ")}}`;
  return typeof value === "number" && !Number.isInteger(value) && Math.round(value) * FLOAT === value ? `${Math.round(value)}.0` : JSON.stringify(value);
}

/** The same text for equal JSON values, whatever the order of their keys. */
function canonical(value) {
  if (Array.isArray(value)) return `[${value.map(canonical)}]`;
  return isObject(value) ? `{${Object.keys(value).sort().map(k => JSON.stringify(k) + ":" + canonical(value[k]))}}` : JSON.stringify(value);
}

/** random.Random(seed) */
class Random {
  constructor(seed) {
    const s = this.state = new Uint32Array(624);
    s[0] = 19650218;
    for (let i = 1; i < 624; i++) s[i] = Math.imul(1812433253, s[i - 1] ^ s[i - 1] >>> 30) + i;
    let i = 1;
    const next = () => { if (++i === 624) { s[0] = s[623]; i = 1; } };
    for (let k = 0; k < 624; k++, next()) s[i] = (s[i] ^ Math.imul(s[i - 1] ^ s[i - 1] >>> 30, 1664525)) + seed;
    for (let k = 0; k < 623; k++, next()) s[i] = (s[i] ^ Math.imul(s[i - 1] ^ s[i - 1] >>> 30, 1566083941)) - i;
    s[0] = 0x80000000;
    this.at = 624;
  }

  bits(n) {
    const s = this.state;
    if (this.at === 624) {
      for (let i = 0; i < 624; i++) {
        const y = s[i] & 0x80000000 | s[(i + 1) % 624] & 0x7fffffff;
        s[i] = s[(i + 397) % 624] ^ y >>> 1 ^ (y & 1 ? 0x9908b0df : 0);
      }
      this.at = 0;
    }
    let y = s[this.at++];
    y ^= y >>> 11;
    y ^= y << 7 & 0x9d2c5680;
    y ^= y << 15 & 0xefc60000;
    return (y ^ y >>> 18) >>> 0 >>> 32 - n;
  }

  random() {
    return ((this.bits(32) >>> 5) * 67108864 + (this.bits(32) >>> 6)) / 2 ** 53;
  }

  shuffle(list) {
    for (let i = list.length - 1; i > 0; i--) {
      const n = 32 - Math.clz32(i + 1);
      let j = this.bits(n);
      while (j > i) j = this.bits(n);
      [list[i], list[j]] = [list[j], list[i]];
    }
  }
}

// prompts.py
const MONTHS = "(?:mon|tues|wednes|thurs|fri|satur|sun)day|mon|tues?|wed|thu(?:rs?)?|fri|sat|sun|jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|" +
  "apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?";
const DATED = `${EDGE}(?:${MONTHS})${EDGE}`, NUMBERED = `0(?:st|nd|rd|th)?${EDGE}`;
const DATE = new RegExp(`(?:${EDGE}${NUMBERED}|${DATED})(?:[${SPACE}.,/\\-]{1,2}(?:the |of )?(?:${NUMBERED}|${DATED}))+`, "giu");
const CLOCK = new RegExp(`${EDGE}(0:0(?::0)?) ?[ap]\\.?m${EDGE}`, "giu"), DATED_ALL = new RegExp(DATED, "giu"), NUMBERED_ALL = new RegExp(NUMBERED, "giu");

function textOf(message) {
  const content = get(message, "content");
  if (typeof content === "string") return content;
  return Array.isArray(content) && content.every(p => isObject(p) && typeof get(p, "text") === "string") ? content.map(p => p.text).join("") : null;
}

/** [fixed part, message] of a request, or the reason why only the big AI can answer it. */
function split(request) {
  const messages = get(request, "messages"), n = get(request, "n"), model = get(request, "model");
  if (!Array.isArray(messages) || !messages.length || !messages.every(isObject)) return "not a chat";
  const texts = messages.map(textOf), several = n !== null && n !== 1 && n !== true, big = BIG_ONLY.filter(k => truthy(get(request, k)) || isObject(get(request, k)));
  if (typeof model === "string" && SEARCHES.test(model)) big.push("plugins");
  if (several || big.length || texts.includes(null) || !messages.every(m => ROLES.includes(get(m, "role")))) {
    if (big.some(k => TOOLS.includes(k)) || messages.some(m => ["tool", "function"].includes(get(m, "role")) || truthy(get(m, "tool_calls")))) return "tools";
    if (several) return "several answers";
    if (big.length && big.every(k => k === "logprobs" || k === "top_logprobs")) return "token probabilities";
    return big.length || texts.includes(null) ? "images or audio" : "not a chat";
  }
  const isSystem = m => m.role === "system" || m.role === "developer";
  const system = texts.filter((_, i) => isSystem(messages[i])), rest = texts.filter((_, i) => !isSystem(messages[i]));
  const line = rest.length ? rest[0].indexOf("\n") : -1;
  if (line > 0) {
    const first = rest[0].slice(0, line), more = rest[0].slice(line + 1);
    if (strip(more) && (strip(first).endsWith(":") || !system.length)) {
      system.push(first);
      rest[0] = more;
    }
  }
  const fixedPart = strip(system.join("\n"));
  return fixedPart ? [fixedPart, rest.join("\n")] : "no fixed prompt";
}

const undated = date => date.includes("0") && date.search(DATED_ALL) >= 0 ? date.replace(DATED_ALL, "0").replace(NUMBERED_ALL, "0") : date;
const groupId = (request, part) => canonical([part.replace(/\p{Nd}+/gu, "0").replace(DATE, undated).replace(CLOCK, "$1"), get(request, "model"), get(request, "response_format")]);
const messageKey = message => (strip(message).replace(NAME, " ").toLowerCase().match(/[\p{L}\p{Nl}\p{No}]+/gu) || []).join(" ") || message;

// guard.py
function same(a, b) {
  const [x, y] = [a, b].map(text => /[[{]/.test(text) ? parse(text) : null);
  if (typeof x === "object" && x && typeof y === "object" && y) return canonical(x) === canonical(y);
  const plain = text => casefold(joined(text).replace(/[.?! ]+$/, ""));
  return plain(a) === plain(b);
}

// logs.py
/** The text of a file in parts and with \n at the end of each line. Letters that are no UTF-8 become a question mark in a box. */
async function* textsOf(file, progress = () => {}) {
  const gz = file.name.endsWith(".gz"), decoder = new TextDecoder();
  let size = 0, carry = "";
  const counted = new TransformStream({ transform(chunk, to) { progress(Math.min(0.99, (size += chunk.length) / file.size)); to.enqueue(chunk); } });
  const reader = (gz ? file.stream().pipeThrough(counted).pipeThrough(new DecompressionStream("gzip")) : file.stream().pipeThrough(counted)).getReader();
  for (let done = false; !done;) {
    const chunk = await reader.read();
    done = chunk.done;
    let text = carry + (done ? decoder.decode() : decoder.decode(chunk.value, { stream: true }));
    carry = !done && text.endsWith("\r") ? "\r" : "";  // its \n may be in the next part
    if (carry) text = text.slice(0, -1);
    if (text) yield text.includes("\r") ? text.replace(/\r\n?/g, "\n") : text;
  }
}

async function* linesOf(texts) {
  let open = "";
  for await (const text of texts) {
    const parts = text.split("\n");
    parts[0] = open + parts[0];
    open = parts.pop();
    yield* parts;
  }
  if (open) yield open;
}

/** Where the JSON value that starts here ends, or -1 when the text ends before it. */
function endOf(text, at) {
  const first = text[at];
  if (first !== "{" && first !== "[" && first !== '"') {
    const rest = /[^\w.+-]|$/g;
    rest.lastIndex = at;
    return Math.max(at + 1, rest.exec(text).index);
  }
  let depth = 0, quoted = false;
  for (let i = at; i < text.length; i++) {
    const c = text.charCodeAt(i);
    if (quoted) {
      if (c === 92) i++;
      else if (c === 34) quoted = false;
    } else if (c === 34) quoted = true;
    else if (c === 123 || c === 91) depth++;
    else if (c === 125 || c === 93) depth--;
    if (!depth && !quoted) return i + 1;
  }
  return -1;
}

/** Yields the items of a JSON list, or the values that follow each other. Never holds the whole file. */
async function* valuesOf(texts) {
  let text = "", begun = false, wanted = 0;
  const take = function* (last) {
    let at = 0;
    if (!begun && strip(text)) {
      begun = true;
      at = text.length - lstrip(text).length;
      if (text[at] === "[") at++;
    }
    while (begun) {
      while (at < text.length && (text[at] === "," || text[at] === "]" || ONE_SPACE.test(text[at]))) at++;  // lines may follow the end of the list
      if (at === text.length) break;
      const end = endOf(text, at);
      if ((end < 0 || end === text.length) && !last) break;
      const value = end < 0 ? undefined : parse(text.slice(at, end));
      if (value === undefined) throw new SyntaxError("not JSON");
      at = end;
      yield value;
    }
    text = text.slice(at);
    wanted = 2 * text.length;  // twice as much for a value that did not fit
  };
  for await (const part of texts) {
    text += part;
    if (text.length > wanted) yield* take(false);
  }
  yield* take(true);
}

/** The list in an answer of an API, in a batch of Anthropic or in a line of OpenTelemetry, or null. */
function inside(record) {
  if (!isObject(record)) return null;
  const list = has(record, "messages") ? null : ["data", "requests"].map(k => get(record, k)).find(Array.isArray);
  if (list) return list;
  for (const [top, middle, last] of [["resourceSpans", "scopeSpans", "spans"], ["resourceLogs", "scopeLogs", "logRecords"]]) {
    if (!Array.isArray(get(record, top))) continue;
    try {
      const lists = (object, name) => {
        if (!isObject(object)) throw new TypeError();
        const found = either(get(object, name), []);
        if (typeof found !== "string" && typeof found !== "object") throw new TypeError();
        return typeof found === "string" ? [...found] : Array.isArray(found) ? found : Object.keys(found);
      };
      return record[top].flatMap(one => lists(one, middle)).flatMap(scope => lists(scope, last));
    } catch {
      return null;
    }
  }
  return null;
}
const items = record => inside(record) ?? [record];

/** Whether a file starts with the names of the columns of an export that promptjit knows. */
const isExport = head => !/^[[{]/.test(head) && [...csv(head.split("\n", 1)[0], ",", false, false)].slice(0, 1).some(row => row.some(name => COLUMNS.includes(name)));

/** Whether another object follows the first one on its line. */
function isJoined(head) {
  const end = head ? endOf(head, 0) : -1;
  return end > 0 && /^ *\{/.test(head.slice(end)) && parse(head.slice(0, end)) !== undefined;
}

/** Yields [where it is, the JSON value] of each line, or of each value in a file that is one list or has no value on a line of its own. */
async function* recordsOf(file, broken, progress) {
  let head = "", from = null;
  const texts = async function* () {
    yield* from[0];
    yield* { [Symbol.asyncIterator]: () => from[1] };
  };
  const open = async () => {
    from = [[], textsOf(file, progress)];
    for (let size = 0; size < HEAD;) {
      const part = await from[1].next();
      if (part.done) break;
      from[0].push(part.value);
      size += part.value.length;
    }
  };
  try {
    await open();
  } catch (error) {  // the file is cut off in its first part, so this part comes first and the error after it
    from[1] = async function* () { throw error; }();
  }
  head = lstrip(from[0].join("").slice(0, HEAD));
  try {
    if (head.startsWith("PAR1")) {
      broken.push(`${file.name}: a Parquet file. Choose JSONL in Langfuse. For LangSmith run: langsmith run export calls.jsonl --project NAME --run-type llm --full`);
      return;
    }
    if (isExport(head)) return yield* exported(file, texts(), broken);
    if (head[0] === "[" || new RegExp(`^\\{[${SPACE}]*\\n`).test(head) || isJoined(head)) {
      let number = 0;
      try {
        for await (const record of valuesOf(texts())) {
          number++;
          for (const item of items(record)) yield [`${file.name} item ${number}`, item];
        }
        return;
      } catch (error) {
        if (!(error instanceof SyntaxError)) throw error;
        if (number) {
          broken.push(`${file.name}: not JSON after item ${number.toLocaleString("en-US")}, so the rest of it is missing`);
          return;
        }
        await open();  // lines, and the first one is no JSON
      }
    }
    let number = 0;
    for await (const line of linesOf(texts())) {
      number++;
      if (!strip(line)) continue;
      const record = parse(line);
      if (record === undefined) broken.push(`${file.name} line ${number}: not JSON`);
      else for (const item of items(record)) yield [`${file.name} line ${number}`, item];
    }
  } catch (error) {
    if (!file.name.endsWith(".gz")) throw error;
    broken.push(`${file.name}: the file is damaged or cut off, so the rest of it is missing`);
  }
}

/** Yields [where it is, the row] of a CSV export. Its cells hold lists and objects as JSON. */
async function* exported(file, texts, broken) {
  const parts = [];
  for await (const text of texts) parts.push(text);
  let names = null;
  for (const row of csv(parts.join(""), ",", false, false)) {
    if (!names) names = row;
    else if (row.length) {
      if (names.includes("request_body")) {
        broken.push(`${file.name}: the CSV of Helicone has no answers. Export it as JSONL`);
        return;
      }
      const record = {};
      names.forEach((name, i) => { if (name && row[i]) record[name] = name === "input" || name === "output" ? row[i] : jsonIn(row[i]); });
      yield [`${file.name} line ${row.line}`, record];
    }
  }
}

const ofLangfuse = record => typeof get(record, "type") === "string" && (has(record, "trace_id") || has(record, "traceId")) && typeof get(record, "id") === "string";
const isSpan = record => has(record, "spanId") && (has(record, "startTimeUnixNano") || has(record, "eventName") || has(record, "observedTimeUnixNano"));

/** The name of what wrote a line that is not part of a batch. */
function kindOf(record) {
  return ofLangfuse(record) ? LANGFUSE : has(record, "run_type") ? LANGSMITH : isSpan(record) ? OPENTELEMETRY : has(record, "response_cost") && has(record, "messages") ? LITELLM :
    has(record, "request_body") ? HELICONE : isObject(get(of(get(record, "data")), "input")) ? OPENROUTER : OWN;
}

/** [the id of a call in its tool, the id of the step around it] */
function idsOf(kind, record) {
  if (kind === LANGFUSE) return [record.id, either(get(record, "parentObservationId"), get(record, "parent_observation_id"))];
  if (kind === LANGSMITH) return [either(get(record, "id"), get(record, "run_id")), get(record, "parent_run_id")];
  if (kind === OPENTELEMETRY) return [[get(record, "traceId"), record.spanId], truthy(get(record, "parentSpanId")) ? [get(record, "traceId"), record.parentSpanId] : null];
  if (kind === LITELLM && truthy(get(record, "id"))) return [[record.id, get(record, "startTime")], null];  // Ollama gives short ids again
  return [kind === HELICONE ? get(record, "response_id") : null, null];
}

/** The id of a reply that no other has, or null. */
function replyId(response) {
  const name = get(of(response), "id");
  return typeof name === "string" && sizeOf(name) >= UNIQUE ? name : null;
}

function why(record) {
  if (ofLangfuse(record)) return "a call without its messages";
  if (has(record, "bookmarked")) return "a trace. Export the observations of Langfuse in place of the traces";
  if (has(record, "run_type")) return "a call without its messages. Export it from LangSmith with --full";
  if (has(record, "request_body")) return "a call without its messages. Export from Helicone with --include-body";
  return ["chat.completion", "response"].includes(get(record, "object")) ? "a reply without its request" : null;
}

const made = call => ({ usage: null, cost: null, cached: [0, 0], reply: null, time: null, ...call });

/** {request, answer, usage: [in, out], cost, cached: [read, written], reply} of one line that is not part of a batch, or null. */
function callOf(record) {
  if (!isObject(record)) return null;
  if (has(record, "response_cost") && has(record, "messages")) {  // LiteLLM
    const status = has(record, "status") ? record.status : "success", response = get(record, "response");
    return made({ request: chat({ ...of(get(record, "model_parameters")), model: get(record, "model"), messages: record.messages }),
      answer: status === "success" ? answerOf(response) : null, usage: usageOf({ usage: record }), cost: dollarsIn(record.response_cost), cached: cachedIn(response),
      reply: get(record, "cache_hit") !== true ? replyId(response) : null });  // its own cache gives a reply again
  }
  if (ofLangfuse(record)) return generation(record);
  if (has(record, "run_type") || isSpan(record)) {
    const found = has(record, "run_type") ? runOf(record) : spanOf(record);
    if (!found || !found[0] && has(record, "run_type")) return null;
    const call = pair(found[0], found[1]);
    return { ...call, request: found[0] && call.request, reply: replyId({ id: found[2] }) };
  }
  if (has(record, "request_body")) {  // Helicone
    const body = record.request_body;
    return isObject(body) && (has(body, "messages") || has(body, "input")) ?
      { ...pair(body, get(record, "response_body")), usage: usageOf({ usage: record }), cost: dollarsIn(get(record, "cost")) } : null;
  }
  const data = get(record, "data");
  if (isObject(data) && isObject(get(data, "input")) && isObject(get(data, "output")))  // OpenRouter
    return made({ request: chat(data.input), answer: textIn(get(data.output, "completion")) });
  if (isObject(get(record, "request"))) return pair(record.request, get(record, "response"));
  if (!Array.isArray(get(record, "messages")) || !record.messages.length) return null;
  const { response, usage, ...others } = record, request = chat(others), last = request.messages.at(-1);
  if (has(record, "response")) return pair(request, response);
  const counted = { usage: usageOf(record), cost: costIn(record), cached: cachedIn(record) };
  if (!isObject(last) || get(last, "role") !== "assistant") return made({ request, answer: null, ...counted });
  return made({ request: { ...request, messages: request.messages.slice(0, -1) },
    answer: typeof get(last, "content") === "string" && !truthy(get(last, "tool_calls")) ? last.content : null, ...counted });
}

/** A call in Langfuse. Its exports write the names of the fields in two ways. */
function generation(record) {
  const field = name => has(record, name) ? record[name] : get(record, name.replace(/_(.)/g, (_, c) => c.toUpperCase()));
  const asked = jsonIn(get(record, "input"));
  let request, usage = null, cached = [0, 0];
  if (isObject(asked) && Array.isArray(get(asked, "messages"))) request = asked;
  else if (Array.isArray(asked) && asked.length) request = { messages: asked };
  else if (typeof asked === "string" && asked) request = { messages: [{ role: "user", content: asked }] };
  else return null;
  const counts = jsonIn(field("usage_details"));
  if (isObject(counts)) {
    const sum = test => Object.entries(counts).reduce((all, [k, v]) => Number.isInteger(v) && test(k) ? all + v : all, 0);
    usage = usageOf({ usage: { prompt_tokens: sum(k => k.includes("input")) || null, completion_tokens: sum(k => k.includes("output")) || null } });
    cached = [/cached|cache_read/, /cache_creation/].map(name => sum(k => k.includes("input") && name.test(k)));
  }
  const said = jsonIn(get(record, "output"));
  if (isObject(said) && truthy(get(said, "tool_calls")) && !truthy(get(request, "tools"))) request = { ...request, tools: said.tool_calls };
  const model = either(field("provided_model_name"), get(record, "model"), get(request, "model"));
  return made({ request: chat({ ...request, model }), answer: get(record, "level") !== "ERROR" ? textIn(get(record, "output")) : null,
    usage, cost: dollarsIn(field("total_cost")), cached });
}

function jsonIn(value) {
  const found = typeof value === "string" ? parse(value) : value;
  return typeof found === "object" && found ? found : value;
}

function cutThink(text) {
  if (typeof text !== "string") return text;
  const start = lstrip(text);
  if (!start.startsWith("<think>")) return text;
  const end = start.indexOf("</think>");
  return end < 0 ? null : lstrip(start.slice(end + 8));
}

/** The answer in what a tool kept of a reply: a text, a message or the whole reply. */
function textIn(output) {
  const found = jsonIn(output);
  if (isObject(found) && (has(found, "choices") || completion(found) !== found)) return answerOf(found);
  if (isObject(found) && get(found, "role") === "assistant") output = truthy(get(found, "tool_calls")) ? null : textOf(found);
  else if (isObject(output)) output = dumps(output);
  return typeof output === "string" ? cutThink(output) || null : null;
}

function pair(request, response) {
  const asked = isObject(request) ? chat(request, response) : {};
  if (typeof response === "string") return made({ request: isObject(request) ? chat(request) : {}, answer: cutThink(response) || null });
  return made({ request: asked, answer: answerOf(response), usage: usageOf(response), cost: costIn(response), cached: cachedIn(response), reply: replyId(response) });
}

/** A request in OpenAI's chat format. */
function chat(request, response = null) {
  request = { ...request };
  if (has(request, "input") && !has(request, "messages") && (!isObject(response) || has(response, "output"))) {  // responses.py
    const said = request.input, form = isObject(get(request, "text")) ? get(request.text, "format") : null;
    delete request.input;
    delete request.text;
    request.messages = typeof said === "string" ? [{ role: "user", content: said }] : said;
    if (!truthy(get(request, "instructions")) || !Array.isArray(said) && typeof said !== "string") delete request.instructions;
    if (isObject(form) && get(form, "type") === "json_schema") {
      const { type, ...schema } = form;
      request.response_format = { type, json_schema: schema };
    } else if (isObject(form) && get(form, "type") !== "text") request.response_format = form;
    if (has(request, "instructions")) {
      request.messages = [{ role: "system", content: request.instructions }, ...request.messages];
      delete request.instructions;
    }
  }
  for (const name of ["system", "instructions"]) {
    if (truthy(get(request, name)) && Array.isArray(get(request, "messages"))) {
      request.messages = [{ role: "system", content: request[name] }, ...request.messages];
      delete request[name];
    }
  }
  const form = get(of(get(request, "output_config")), "format");
  if (truthy(form)) request.response_format = form;
  return request;
}

/** A reply of Anthropic or of the Responses API as a chat completion. Any other comes back as it is. */
function completion(reply) {
  let parts, end, type = "text";
  if (Array.isArray(get(reply, "content")) && has(reply, "stop_reason")) {
    parts = reply.content;
    end = ENDS.get(reply.stop_reason) || "length";
  } else if (Array.isArray(get(reply, "output")) && has(reply, "status")) {
    parts = reply.output.filter(item => isObject(item) && get(item, "type") === "message" && Array.isArray(get(item, "content"))).flatMap(item => item.content);
    end = reply.status === "completed" ? "stop" : "length";
    type = "output_text";
  } else return reply;
  const content = parts.filter(p => isObject(p) && get(p, "type") === type).map(p => written(get(p, "text"))).join("");
  return { choices: [{ message: { content: content || null }, finish_reason: end }] };
}

/** The whole text answer of a reply, or null. */
function answerOf(response) {
  if (!isObject(response)) return null;
  const choices = get(completion(response), "choices"), choice = Array.isArray(choices) ? choices[0] : null;
  if (!isObject(choice) || !isObject(get(choice, "message"))) return null;
  const end = get(choice, "finish_reason"), answer = truthy(end) && end !== "length" && end !== "content_filter" ? cutThink(get(choice.message, "content")) : null;
  return typeof answer === "string" ? answer : null;
}

/** When a call started, in seconds since 1970, from the first field that holds a time. */
function timeOf(record) {
  if (!isObject(record)) return null;
  const values = isSpan(record) ? [spanTime(record)] : TIMES.map(name => get(record, name));
  for (const value of values) {
    let at;
    if (typeof value === "string") {
      const [, year, month, day, hour = 0, minute = 0, second = 0] = start(value, 19).match(/^(\d{4})-(\d\d)-(\d\d)(?:.(\d\d)(?::(\d\d)(?::(\d\d))?)?Z?)?$/su) || [];
      if (!year || hour > 23 || minute > 59 || second > 59 || new Date(Date.UTC(year, month - 1, day)).toISOString().slice(0, 10) !== `${year}-${month}-${day}`) continue;
      at = Date.UTC(year, month - 1, day, hour, minute, second) / 1000;
    } else if (typeof value === "number" && value > 1e9 && value < 1e13) at = value > 1e11 ? value / 1000 : value;
    else continue;
    return at >= OLDEST && at <= Date.now() / 1000 + DAY ? at : null;
  }
  return null;
}

function dollarsIn(value) {
  if (typeof value === "string") value = /^[+-]?(\d+\.?\d*|\.\d+)(e[+-]?\d+)?$/i.test(strip(value)) ? Number(strip(value)) : null;
  return isDollars(value) ? value : null;
}

/** The dollars in the usage of a reply, as OpenRouter reports them, or null. */
function costIn(response) {
  const usage = get(of(response), "usage");
  if (!isObject(usage) || !isDollars(get(usage, "cost"))) return null;
  const upstream = get(of(get(usage, "cost_details")), "upstream_inference_cost");
  return get(usage, "is_byok") === true && isDollars(upstream) ? usage.cost + upstream : usage.cost;
}

/** The usage of a reply with the names of OpenAI's chat format. */
function countsIn(response) {
  const usage = of(get(of(response), "usage"));
  if (!has(usage, "input_tokens")) return usage;
  const parts = [usage.input_tokens, ...["cache_read_input_tokens", "cache_creation_input_tokens"].map(k => either(get(usage, k), 0))];
  return { ...usage, prompt_tokens: parts.every(Number.isInteger) ? parts.reduce((a, b) => a + b) : null, completion_tokens: get(usage, "output_tokens"),
    prompt_tokens_details: get(usage, "input_tokens_details") };
}

function usageOf(response) {
  const usage = countsIn(response), tokens = [get(usage, "prompt_tokens"), get(usage, "completion_tokens")];
  return tokens.every(isCount) ? tokens : null;
}

/** [read, written]: the tokens in that came from the cache of the big AI and that went into it. */
function cachedIn(response) {
  const usage = countsIn(response), details = of(get(usage, "prompt_tokens_details")), prompt = get(usage, "prompt_tokens");
  const found = [either(get(details, "cached_tokens"), get(usage, "cache_read_input_tokens"), 0), either(get(details, "cache_write_tokens"), get(usage, "cache_creation_input_tokens"), 0)];
  return [...found, prompt].every(isCount) && found[0] + found[1] <= prompt ? found : [0, 0];
}

/** A number for a text that no other text has. The file is not kept to find the copies in it. */
function mark(...parts) {
  const text = canonical(parts);
  let a = 0xdeadbeef, b = 0x41c6ce57;
  for (let i = 0; i < text.length; i++) {
    const c = text.charCodeAt(i);
    a = Math.imul(a ^ c, 2654435761);
    b = Math.imul(b ^ c, 1597334677);
  }
  a = Math.imul(a ^ a >>> 16, 2246822507) ^ Math.imul(b ^ b >>> 13, 3266489909);
  b = Math.imul(b ^ b >>> 16, 2246822507) ^ Math.imul(a ^ a >>> 13, 3266489909);
  return 4294967296 * (2097151 & b) + (a >>> 0);
}

/** Yields the calls in the files. A call is counted once, also when two exports overlap, two tools logged it or two layers of one trace did. */
async function* callsOf(files, broken, left, progress) {
  const batch = new Map(), answers = new Map(), twice = new Map(), seen = new Set(), bare = new Map(), alike = new Map();
  const isNew = (kind, call, own = null, around = null) => {
    const ids = truthy(own) ? [mark(kind, own)] : [];
    if (call.reply) ids.push(mark(call.reply));
    if ([...ids, mark(kind, own, "around", call.answer), mark(kind, around, call.answer)].some(id => seen.has(id))) {
      add(left, COPY);
      return false;
    }
    for (const id of ids) seen.add(id);
    if (truthy(own)) seen.add(mark(kind, own, call.answer));
    if (truthy(around)) seen.add(mark(kind, around, "around", call.answer));
    // Not every tool keeps the id of a reply. Of the calls that look the same in two tools those of one tool count
    const messages = get(call.request, "messages"), text = mark(Array.isArray(messages) ? messages.filter(isObject).map(textOf) : null, call.answer, call.usage || []);
    if (!alike.has(kind)) alike.set(kind, new Map());
    add(alike.get(kind), text);
    if ([...alike].some(([name, other]) => name !== kind && alike.get(kind).get(text) <= (other.get(text) || 0))) {
      add(left, COPY);
      return false;
    }
    return true;
  };

  for (const [number, file] of files.entries()) {
    if (await isAmong(file, files.slice(0, number))) {
      add(left, FILE);
      continue;
    }
    for await (let [where, record] of recordsOf(file, broken, progress)) {
      if (!isObject(record)) {
        broken.push(`${where}: not a JSON object`);
        continue;
      }
      const id = get(record, "custom_id");
      if (typeof id === "string" && ["body", "params", "response", "error", "result"].some(k => has(record, k))) {
        const asked = has(record, "body") || has(record, "params"), held = asked ? batch : answers, text = JSON.stringify(record);
        if (!held.has(id)) held.set(id, [text, where]);
        else if (held.get(id)[0] !== text) add(twice, id, asked ? 1 : 0);
        else if (asked) add(left, COPY);
        continue;
      }
      if (isObject(get(record, "standard_logging_object"))) record = record.standard_logging_object;
      const kind = kindOf(record), step = kind === LANGFUSE && record.type !== "GENERATION" || kind === LANGSMITH && record.run_type !== "llm";
      const call = step ? null : callOf(record);
      if (step || !call && kind === OPENTELEMETRY) add(left, STEP);
      else if (call && !call.request) {  // an event may bring its messages
        const ids = [mark(kind, idsOf(kind, record)[0]), call.reply ? mark(call.reply) : null];
        bare.set(ids.join(), ids);
      } else if (!call) broken.push(`${where}: ${why(record) || "not a call of a kind promptjit knows"}`);
      else if (isNew(kind, call, ...idsOf(kind, record))) {
        // These tools write 0 for a model whose price they do not know
        if (call.cost === 0 && call.usage && call.usage.some(Boolean) && kind !== OWN && get(record, "cache_hit") !== true) call.cost = null;
        yield { ...call, kind, time: timeOf(record) ?? timeOf(get(record, "request")) ?? timeOf(get(record, "response")) };
      }
    }
  }
  const missing = [...bare.values()].filter(ids => !ids.some(id => seen.has(id))).length;
  if (missing) add(left, BARE, missing);
  for (const [id, [text]] of batch) {
    const record = JSON.parse(text), found = answers.has(id) ? JSON.parse(answers.get(id)[0]) : {}, response = get(found, "response"), result = get(found, "result");
    answers.delete(id);
    if (twice.has(id)) {
      add(left, TWICE, 1 + twice.get(id));
      continue;
    }
    const body = isObject(result) ? get(result, "message") : isObject(response) && get(response, "status_code") === 200 ? get(response, "body") : null;
    const call = pair(has(record, "body") ? record.body : get(record, "params"), body), kind = has(record, "body") ? OPENAI_BATCH : ANTHROPIC_BATCH;
    if (isNew(kind, call)) yield { ...call, kind, time: timeOf(body) };
  }
  for (const [, where] of answers.values()) broken.push(`${where}: a batch answer without its request. Give the batch input file too`);
}

/** Whether one of the other files holds the same bytes. */
async function isAmong(file, others) {
  for (const other of others.filter(o => o.size === file.size)) {
    const [a, b] = await Promise.all([file, other].map(async f => new Uint8Array(await f.arrayBuffer())));
    if (a.every((byte, i) => byte === b[i])) return true;
  }
  return false;
}

// traces.py
const ROLE_NAMES = new Map([["human", "user"], ["ai", "assistant"], ["model", "assistant"]]);
const ENDED = new Map([["end_turn", "stop"], ["stop_sequence", "stop"], ["STOP", "stop"]]);
const PARAMETERS = ["model", "tools", "functions", "response_format", "n", "logprobs", "top_logprobs", "modalities"];

/** [request, response, the id of the reply] of a run of LangSmith of the type llm. */
function runOf(record) {
  const at = (object, name) => of(get(object, name));
  const asked = at(record, "inputs"), said = at(record, "outputs"), extra = at(record, "extra"), known = at(extra, "invocation_params");
  const about = either(at(extra, "metadata"), at(record, "custom_metadata"));
  let request = { ...Object.fromEntries(PARAMETERS.filter(k => get(known, k) !== null).map(k => [k, known[k]])), ...asked };
  request.model = either(get(asked, "model"), get(known, "model"), get(about, "ls_model_name"));
  const messages = either(get(asked, "messages"), get(asked, "prompts"));
  if (Array.isArray(messages) && messages.length) {
    request.messages = (Array.isArray(messages[0]) ? messages[0] : has(asked, "prompts") ? messages.slice(0, 1) : messages).map(messageOf);
    delete request.prompts;
  } else if (!has(asked, "input")) request = null;

  let reply = { ...said }, name = either(get(said, "id"), get(at(said, "llm_output"), "id")), counted = either(at(said, "usage_metadata"), at(about, "usage_metadata"));
  if (Array.isArray(get(said, "generations"))) {
    let first = said.generations.length ? said.generations[0] : null;
    first = of(Array.isArray(first) && first.length ? first[0] : first);
    const inner = at(at(first, "message"), "kwargs"), aboutReply = at(inner, "response_metadata");
    const end = either(get(at(first, "generation_info"), "finish_reason"), get(aboutReply, "finish_reason"), get(aboutReply, "stop_reason"));
    reply = replyOf(messageOf(either(get(first, "message"), get(first, "text"))), end);
    name = either(name, get(aboutReply, "id"));
    counted = either(at(inner, "usage_metadata"), counted);
  } else if (!["choices", "stop_reason", "status"].some(k => has(said, k))) {  // a function of the app that calls a model by itself
    const list = get(said, "messages");
    reply = replyOf(messageOf(Array.isArray(list) && list.length ? list.at(-1) : has(said, "role") ? said : get(said, "output")), null);
  }
  withTools(request, reply);
  if (truthy(get(record, "error")) || get(record, "status") === "error") reply = {};
  const tokens = either(at(record, "token_usage"), record), details = at(counted, "input_token_details");
  reply.usage = tracedUsage(either(get(tokens, "prompt_tokens"), get(counted, "input_tokens")), either(get(tokens, "completion_tokens"), get(counted, "output_tokens")),
    get(details, "cache_read"), get(details, "cache_creation"), get(record, "total_cost") ?? get(at(record, "costs"), "total_cost"));
  return [request, reply, name];
}

/** [request, response, the id of the reply] of a span or an event of OpenTelemetry, or null if it is no call of a chat model. */
function spanOf(record) {
  const found = fieldsOf(get(record, "attributes")), inText = value => typeof value === "string" && /^[[{]/.test(value) ? parse(value) ?? value : value;
  const field = name => inText(get(found, `gen_ai.${name}`)), messages = field("input.messages"), prompt = field("prompt");
  const operation = has(found, "gen_ai.operation.name") ? found["gen_ai.operation.name"] : truthy(messages) || truthy(prompt) ? "chat" : null;
  if (!["chat", "text_completion", "generate_content"].includes(operation)) return null;
  let request = {};
  if (isObject(prompt)) request = prompt;  // OpenRouter
  else if (Array.isArray(either(prompt, messages))) request = { messages: either(messages, prompt).map(messageOf) };
  else if (typeof prompt === "string" && prompt) request = { messages: [{ role: "user", content: prompt }] };
  const system = field("system_instructions");
  if (truthy(system) && Array.isArray(get(request, "messages"))) request.messages = [messageOf({ role: "system", parts: system }), ...request.messages];
  if (truthy(request)) {
    request = { ...request, model: either(get(found, "gen_ai.request.model"), get(found, "gen_ai.response.model")) };
    if (truthy(get(found, "gen_ai.tool.definitions"))) request.tools = found["gen_ai.tool.definitions"];
  }

  let said = field("output.messages"), message;
  const ends = get(found, "gen_ai.response.finish_reasons");
  let end = Array.isArray(ends) && ends.length ? ends[0] : ends;
  if (Array.isArray(said) && said.length) {
    end = either(end, get(of(said[0]), "finish_reason"));
    message = messageOf(said[0]);
  } else {
    said = field("completion");
    message = isObject(said) ? { ...said, content: has(said, "completion") ? said.completion : get(said, "content") } : messageOf(said);
  }
  const failed = has(found, "error.type") || [2, "STATUS_CODE_ERROR"].includes(get(of(get(record, "status")), "code")), response = failed ? {} : replyOf(message, end);
  withTools(request, response);
  const first = (...names) => names.map(name => `gen_ai.${name}`).filter(name => has(found, name)).map(name => found[name])[0] ?? null;
  response.usage = tracedUsage(first("usage.input_tokens", "usage.prompt_tokens"), first("usage.output_tokens", "usage.completion_tokens"),
    first("usage.cache_read.input_tokens"), first("usage.cache_write.input_tokens", "usage.cache_creation.input_tokens"), first("usage.total_cost", "cost.total_cost"));
  return [truthy(request) ? request : null, response, get(found, "gen_ai.response.id")];
}

/** When a span or an event began in seconds since 1970, or null. */
function spanTime(record) {
  const name = ["startTimeUnixNano", "timeUnixNano", "observedTimeUnixNano"].find(k => /^\d+$/.test(String(get(record, k))) && Number(record[k]));
  return name ? Number(record[name]) / 1e9 : null;
}

/** A message of LangChain or of OpenTelemetry in the names of OpenAI. */
function messageOf(message) {
  if (typeof message === "string") return { role: "user", content: message };
  if (!isObject(message)) return { role: "user", content: null };
  const named = role => ROLE_NAMES.get(role) ?? role;
  if (!Array.isArray(get(message, "parts"))) {
    let inner = either(get(message, "kwargs"), get(message, "data"));
    if (!isObject(inner)) inner = message;
    const role = either(get(message, "role"), get(inner, "role"), get(inner, "type"), get(message, "type"));
    return { role: named(role), content: get(inner, "content"), ...(truthy(get(inner, "tool_calls")) ? { tool_calls: inner.tool_calls } : {}) };
  }
  const texts = [], tools = [];
  let role = get(message, "role");
  for (const part of message.parts) {
    const kind = get(of(part), "type");
    if (kind === "text") texts.push({ type: "text", text: get(part, "content") });
    else if (kind === "tool_call") tools.push(part);
    else if (kind === "tool_call_response") role = "tool";
    else if (kind !== "reasoning") texts.push({ type: kind });  // an image, a file or a sound
  }
  return { role: named(role), content: texts.every(t => typeof t.text === "string") ? texts.map(t => t.text).join("") : texts, ...(tools.length ? { tool_calls: tools } : {}) };
}

function replyOf(message, end) {
  let content = get(message, "content");
  if (Array.isArray(content)) content = content.filter(p => typeof p === "string" || isObject(p)).map(p => typeof p === "string" ? p : written(either(get(p, "text"), ""))).join("") || null;
  return { choices: [{ message: { ...message, content: truthy(get(message, "tool_calls")) ? null : content }, finish_reason: ENDED.get(end) ?? either(end, "stop") }] };
}

/** Marks a request whose answer calls a tool as one that had tools. */
function withTools(request, reply) {
  const choices = get(reply, "choices"), called = get(of(get(of(Array.isArray(choices) ? choices[0] : null), "message")), "tool_calls");
  if (truthy(request) && truthy(called) && !truthy(get(request, "tools"))) request.tools = called;
}

const tracedUsage = (prompt, said, read, wrote, cost) => ({ prompt_tokens: prompt, completion_tokens: said, prompt_tokens_details: { cached_tokens: read, cache_write_tokens: wrote }, cost: dollarsIn(cost) });

/** The attributes of a span as an object. */
const fieldsOf = attributes => Object.fromEntries((Array.isArray(attributes) ? attributes : []).filter(a => typeof get(of(a), "key") === "string").map(a => [a.key, valueOf(get(a, "value"))]));

/** {"intValue": "12"} as 12 */
function valueOf(value) {
  const [kind, inner] = Object.entries(of(value))[0] || [null, null];
  if (kind === "arrayValue") return isObject(inner) ? either(get(inner, "values"), []).map(valueOf) : null;
  if (kind === "kvlistValue") return isObject(inner) ? fieldsOf(get(inner, "values")) : null;
  return kind === "intValue" && /^-*\d+$/.test(String(inner)) ? Number(inner) : inner;
}

// forecast.py
const PRIMES = [];
for (let n = 2; PRIMES.length < 64; n++) if (PRIMES.every(p => n % p)) PRIMES.push(n);
const [ROOTS, CUBES] = [1 / 2, 1 / 3].map(power => PRIMES.map(p => p ** power % 1 * 2 ** 32 | 0));

/** The start of the SHA-256 of a text. The old answers are sorted by it, so that the forecast is the one of Python. */
function hash(text) {
  const bytes = new TextEncoder().encode(text.replace(/[\ud800-\udbff](?![\udc00-\udfff])|(?<![\ud800-\udbff])[\udc00-\udfff]/g, "?"));
  const data = new DataView(new ArrayBuffer((bytes.length + 72 >> 6) * 64)), state = ROOTS.slice(0, 8), w = new Int32Array(64);
  new Uint8Array(data.buffer).set(bytes);
  data.setUint8(bytes.length, 128);
  data.setUint32(data.byteLength - 4, bytes.length * 8);
  const turn = (x, n) => x >>> n | x << 32 - n;
  for (let at = 0; at < data.byteLength; at += 64) {
    let [a, b, c, d, e, f, g, h] = state;
    for (let i = 0; i < 64; i++) {
      w[i] = i < 16 ? data.getInt32(at + 4 * i) : w[i - 16] + w[i - 7] + (turn(w[i - 15], 7) ^ turn(w[i - 15], 18) ^ w[i - 15] >>> 3) + (turn(w[i - 2], 17) ^ turn(w[i - 2], 19) ^ w[i - 2] >>> 10);
      const x = h + (turn(e, 6) ^ turn(e, 11) ^ turn(e, 25)) + (e & f ^ ~e & g) + CUBES[i] + w[i] | 0, y = (turn(a, 2) ^ turn(a, 13) ^ turn(a, 22)) + (a & b ^ a & c ^ b & c) | 0;
      [h, g, f, e, d, c, b, a] = [g, f, e, d + x | 0, c, b, a, x + y | 0];
    }
    [a, b, c, d, e, f, g, h].forEach((x, i) => { state[i] = state[i] + x | 0; });
  }
  return state.slice(0, 2).map(x => (x >>> 0).toString(16).padStart(8, "0")).join("").slice(0, 12);
}

/** The words and pairs of words of each text as numbers, each with how often it is there. */
function featuresOf(texts) {
  const numbers = new Map();
  const rows = texts.map(text => {
    const words = (text.toLowerCase().match(/[\p{L}\p{Nl}\p{No}]+|\p{Nd}/gu) || []).slice(0, WORDS), counts = new Map();
    for (const word of [...words, ...words.slice(1).map((word, i) => `${words[i]} ${word}`)]) {
      if (!numbers.has(word)) numbers.set(word, numbers.size);
      add(counts, numbers.get(word));
    }
    return [...counts];
  });
  return [rows, numbers.size];
}

/** A softmax over tf-idf weights of words and pairs of words. rows: {features, label}. size: how many features there are. */
class Words {
  constructor(rows, size) {
    const seen = new Int32Array(size);
    for (const row of rows) for (const [word] of row.features) seen[word]++;
    this.rarity = new Float64Array(size);
    this.place = new Int32Array(size).fill(-1);
    this.labels = [...new Set(rows.map(row => row.label))].sort();
    const width = this.labels.length, index = new Map(this.labels.map((label, i) => [label, i]));
    let known = 0;
    seen.forEach((n, word) => {
      if (n < 2) return;
      this.rarity[word] = Math.log(rows.length / n) + 1;
      this.place[word] = width * known++;
    });
    this.start = new Float64Array(width);
    this.chances = new Float64Array(width);
    this.weights = new Float64Array(known * width);
    const { start, chances: error, weights } = this, order = new Random(0);
    const vectors = rows.map(row => [this.vector(row.features), index.get(row.label)]);
    for (let epoch = 0; epoch < EPOCHS; epoch++) {
      order.shuffle(vectors);
      const rate = RATE * (1 - epoch / EPOCHS);
      for (const [vector, right] of vectors) {
        this.look(vector);
        error[right] -= 1;
        for (let k = 0; k < vector.places.length; k++) {
          const step = rate * vector.values[k], at = vector.places[k];
          for (let i = 0; i < width; i++) weights[at + i] -= step * error[i];
        }
        for (let i = 0; i < width; i++) start[i] -= 0.1 * rate * error[i];
      }
    }
  }

  vector(features) {
    const known = features.filter(([word]) => this.place[word] >= 0), values = Float64Array.from(known, ([word, n]) => (1 + Math.log(n)) * this.rarity[word]);
    const length = Math.sqrt(sum(values.map(x => x * x))) || 1;
    return { places: Int32Array.from(known, ([word]) => this.place[word]), values: values.map(x => x / length) };
  }

  /** Puts the chance of each label into this.chances. */
  look({ places, values }) {
    const { chances, weights, start } = this, width = start.length;
    chances.set(start);
    for (let k = 0; k < places.length; k++) for (let i = 0, at = places[k], x = values[k]; i < width; i++) chances[i] += x * weights[at + i];
    let top = -Infinity;
    for (let i = 0; i < width; i++) if (chances[i] > top) top = chances[i];
    for (let i = 0; i < width; i++) chances[i] = Math.exp(chances[i] - top);
    const whole = sum(chances);
    for (let i = 0; i < width; i++) chances[i] /= whole;
  }

  /** [label, doubt] */
  answer(features) {
    this.look(this.vector(features));
    let best = 0;
    for (let i = 1; i < this.chances.length; i++) if (this.chances[i] > this.chances[best]) best = i;
    return [this.labels[best], 1 - this.chances[best]];
  }
}

/** The sum of a list with the small rests that each step loses, as Python has it since 3.12. */
function sum(values) {
  let all = 0, lost = 0;
  for (let i = 0; i < values.length; i++) {
    const x = values[i], next = all + x;
    lost += Math.abs(all) >= Math.abs(x) ? all - next + x : x - next + all;
    all = next;
  }
  return all + lost;
}

// engine.py
/** The highest doubt with few enough wrong answers up to it, or null. As Group.pick(). */
function pick(samples, aim) {
  const sorted = [...samples].sort((a, b) => a.doubt - b.doubt), from = Math.ceil(MIN_SHARE * sorted.length) - 1;
  let found = null, wrong = 0;
  sorted.forEach((s, i) => {
    wrong += s.wrong;
    if (i >= from && sorted[i + 1]?.doubt !== s.doubt && wrong / (i + 1) <= LIMIT * aim) found = s.doubt;
  });
  return found;
}

function chanceOfAtMost(k, n, p) {
  let log = n * Math.log1p(-p), total = 0;
  for (let i = 0; i <= Math.min(k, n); i++) {
    total += Math.exp(log);
    if (i < n) log += Math.log((n - i) / (i + 1)) + Math.log(p) - Math.log1p(-p);
  }
  return total;
}

/** Whether k wrong answers in n prove that the error is under the limit. As Tally.bound(). */
const proofs = new Map();
function proves(k, n) {
  if (k >= n) return false;
  const name = `${k} ${n}`;
  if (!proofs.has(name)) {
    let low = k / n, high = 1;
    for (let i = 0; i < 40; i++) {
      const middle = (low + high) / 2;
      if (chanceOfAtMost(k, n, middle) > RISK / CONFIRM.length) low = middle; else high = middle;
    }
    proofs.set(name, high <= LIMIT);
  }
  return proofs.get(name);
}

/** Whether a threshold passes the trial on these calls. As Group does it with new calls. */
function passes(calls, threshold) {
  let sure = 0, wrong = 0;
  return calls.some((call, i) => {
    if (call.doubt <= threshold) {
      sure++;
      wrong += call.wrong;
    }
    return CONFIRM.includes(i + 1) && proves(wrong, sure);
  });
}

/** One word model learns and plays the trial many times with the answers kept aside. */
function playTrials(learn, aside, size, seed) {
  const model = new Words(learn, size), rng = new Random(seed), sure = [], count = learn.length + aside.length;
  const picks = Math.min(Math.max(LEAST / 2, Math.min(MOST_HELD, Math.floor(count / 10))), Math.floor(aside.length / 2));
  const samples = aside.map(row => {
    const [guess, doubt] = model.answer(row.features);
    return { row, doubt, wrong: !same(guess, row.answer) };
  });
  let passed = 0;
  for (let trial = 0; trial < TRIALS; trial++) {
    rng.shuffle(samples);
    const first = samples.slice(0, picks), rest = samples.slice(picks);
    const strict = picks > LEAST / 2 ? pick(first, SURE_AIM) : null, threshold = strict ?? pick(first, AIM);
    // The trial needs more new messages than there are, so some come again and count as new
    const calls = Array.from({ length: CONFIRM.at(-1) }, () => rest[Math.floor(rng.random() * rest.length)]);
    if (threshold === null || !passes(calls, threshold)) continue;
    passed++;
    for (const s of rest) {
      if (s.doubt <= threshold) sure.push(s);
      else s.row.unsure = true;
    }
  }
  for (const { row, wrong } of sure) row[wrong ? "wrong" : "right"] = true;
  return { rest: aside.length - picks, passed, sure };
}

/** How much of a prompt a tiny AI could take, or null when old answers cannot tell. answers: Map of key -> [message, answer]. */
function forecast(answers, progress) {
  const found = [...answers].slice(-MOST);
  if (found.length < LEAST || new Set(found.map(([, [, answer]]) => strip(answer).toLowerCase())).size > found.length / REPEATS) return null;
  const [features, size] = featuresOf(found.map(([, [message]]) => message));
  const all = found.map(([key, [message, answer]], i) => ({ key: hash(key), message, answer, label: strip(answer), features: features[i] }));
  all.sort((a, b) => a.key < b.key ? -1 : a.key > b.key ? 1 : 0);
  const rng = new Random(1), held = Math.min(HELD, Math.floor(all.length / 5)), played = [], rows = [...all];
  const models = Math.min(MODELS[1], Math.max(MODELS[0], Math.floor(READ / all.length)));
  for (let i = 0; i < models; i++) {
    progress(i / models);
    if (i % 5 === 0) rng.shuffle(rows);
    const at = i % 5 * held;
    played.push(playTrials([...rows.slice(0, at), ...rows.slice(at + held)], rows.slice(at, at + held), size, i));
  }
  const shares = played.map(p => p.sure.length / TRIALS / p.rest).sort((a, b) => a - b), mean = sum(shares) / shares.length, out = Math.floor(shares.length / 10);
  const sure = played.flatMap(p => p.sure), passed = played.reduce((n, p) => n + p.passed, 0), wide = mean >= 0.01 ? MISS : 0, of = new Map(), wrong = new Map();
  for (const s of sure) {
    add(of, s.row.label);
    if (s.wrong) add(wrong, s.row.label);
  }
  const asked = 5 * held;
  return { asked, taken: Number(fixed(asked * mean, 0)), low: Math.max(0, Math.min(shares[out], mean - wide)), high: Math.min(1, Math.max(shares.at(-1 - out), mean + wide)),
    rate: sure.filter(s => s.wrong).length / Math.max(1, sure.length), rows: all,
    missed: mostCommon(wrong).filter(([label, n]) => n > MISSED * of.get(label) && n >= MISSED_LEAST * passed).map(([label, n]) => [label, n / of.get(label)]) };
}

/** [labels, answers that they need] when these answers are labels, or null. */
function answersNeeded(answers) {
  const found = new Map();
  for (const [, answer] of answers.values()) add(found, strip(answer).toLowerCase());
  const again = [...found.values()].reduce((all, n) => all + (n > 1 ? n : 0), 0);
  return found.size > 1 && found.size <= MOST / REPEATS && again >= LABELS * answers.size ? [found.size, REPEATS * found.size] : null;
}

// prices.py and savings.py
/** The name of a model in the list prices, or null. */
function nameOf(model) {
  if (typeof model !== "string" || model.endsWith(LIST.not)) return null;
  const name = model.replace(/^(openai|anthropic)\//, "").replace(/-(\d{4}-\d\d-\d\d|\d{8}|latest)$/, ""), known = name.startsWith("claude") ? name.replaceAll(".", "-") : name;
  return has(LIST.prices, known) ? known : null;
}

const priceOf = (price, [asked, said], [read, wrote] = [0, 0]) =>
  ((asked - read - wrote) * price.input + read * (price.read ?? price.input) + wrote * (price.write ?? price.input) + said * price.output) / 1e6;

/** [dollars, the price, guessed] of one call. The price is "log", "yours", {model} for the one of this model or its name in the list prices. */
function priced(call, price, own) {
  const messages = get(call.request, "messages"), model = get(call.request, "model"), name = nameOf(model);
  if (call.cost !== null) return [call.cost, "log", false];
  const mine = typeof model === "string" && own.get(model);
  if (mine) price = mine;
  if (!price && !name || !call.usage && call.answer === null || !Array.isArray(messages) || !messages.every(isObject)) return [null, null, false];
  const guessed = !call.usage, tokens = call.usage ||
    [messages.reduce((n, m) => n + sizeOf(textOf(m) || ""), 0), sizeOf(call.answer || "")].map(size => Math.ceil(size / CHARS));
  if (price) return [priceOf(price, tokens), mine ? `yours of ${model}` : "yours", guessed];
  if (tokens[0] > LIST.long) return [null, null, false];
  const [input, output, read] = LIST.prices[name], batch = call.kind === OPENAI_BATCH || call.kind === ANTHROPIC_BATCH;
  return [priceOf({ input, output, read: batch && name.startsWith("gpt-4") ? input : read, write: input * LIST.write }, tokens, call.cached) / (batch ? 2 : 1), name, guessed];
}

// check.py
const commas = text => text.replace(/\B(?<!\.\d*)(?=(\d{3})+(?!\d))/g, ",");
const count = (n, one, many = one + "s") => `${commas(String(n))} ${n === 1 ? one : many}`;
const list = parts => parts.length > 1 ? parts.slice(0, -1).join(", ") + " and " + parts.at(-1) : parts[0];
const dollars = value => value > 0 && value < 0.005 ? "less than $0.01" : "$" + commas(fixed(value, 2));
const priceText = value => "$" + (Number(value.toFixed(2)) === value ? value.toFixed(2) : Number(value.toPrecision(6)));
const spread = ([, low, high], whole) => share(low, whole) === share(high, whole) ? "" : `, range ${share(low, whole)} to ${share(high, whole)}`;
const quoted = text => /^[\w@%+=:,./-]+$/.test(text) ? text : `'${text.replaceAll("'", `'"'"'`)}'`;

/** Tries the busiest prompts. Returns what each gives, the calls and the dollars that could move as [mean, low, high] and rows to show. */
function tryPrompts(groups, progress) {
  const moved = [0, 0, 0], saved = [0, 0, 0], right = [], left = [], tried = groups.slice(0, TRIED);
  const prompts = tried.map((g, number) => {
    const f = forecast(g.answers, part => progress((number + part) / tried.length)), row = { name: g.name, calls: g.calls };
    if (!f) return { ...row, take: null, needed: answersNeeded(g.answers) };
    const part = f.taken / f.asked;
    [part, f.low, f.high].forEach((x, i) => {
      moved[i] += x * (g.calls - g.missing);
      saved[i] += x * g.answered;
    });
    right.push(f.rows.filter(r => r.right && !r.wrong));
    left.push(f.rows.filter(r => r.unsure && !r.right && !r.wrong));
    return { ...row, take: share(f.taken, f.asked), range: part ? `${fixed(100 * f.low, 0)}% to ${fixed(100 * f.high, 0)}%` : "", wrong: part ? fixed(100 * f.rate, 1) + "%" : "", asked: f.asked,
      moves: g.known ? dollars(part * g.answered) : "unknown", missed: f.missed.slice(0, 3).map(([label, x]) => `${fixed(100 * x, 0)}% of those with the answer "${start(label, 60)}"`) };
  });
  const some = lists => {  // one of each prompt in turn
    const found = [];
    for (let i = 0; found.length < ROWS && lists.some(rows => i < rows.length); i++) for (const rows of lists) if (i < rows.length) found.push(rows[i]);
    return found.slice(0, ROWS).map(({ message, answer }) => ({ message: message.slice(0, 300), answer: answer.slice(0, 100) }));
  };
  return { prompts, moved, saved, right: some(right), stays: some(left) };
}

/** Where the dollars come from, one text for each price that was used. */
function priceLines(used, price, own) {
  const isMine = name => name.startsWith("yours of "), listed = mostCommon(used).filter(([name]) => name && name !== "log" && name !== "yours" && !isMine(name)), lines = [];
  const yours = ({ input, output }) => `${priceText(input)} in and ${priceText(output)} out for one million tokens`;
  if (used.has("log")) lines.push(`the cost in your log for ${count(used.get("log"), "call")}`);
  if (used.has("yours")) lines.push(`yours for ${count(used.get("yours"), "call")}: ${yours(price)}`);
  for (const [name, n] of used) if (name && isMine(name)) lines.push(`yours of ${start(joined(name.slice(9)), 60)} for ${count(n, "call")}: ${yours(own.get(name.slice(9)))}`);
  for (const [name, n] of listed.slice(0, SHOWN)) {
    const [asked, said, read] = LIST.prices[name].map(priceText);
    lines.push(`list price of ${name} for ${count(n, "call")}: ${asked} in, ${read} from the cache and ${said} out for one million tokens`);
  }
  const rest = listed.slice(SHOWN);
  if (rest.length) lines.push(`list price of ${count(rest.length, "more model")} for ${count(rest.reduce((all, [, n]) => all + n, 0), "call")}`);
  if (listed.length) {
    lines.push(`The list prices are of ${LIST.date}. Calls that came in a batch count half.`);
    const age = (Date.now() - new Date(LIST.date + "T00:00")) / 1000 / DAY;
    if (age > OLD) lines.push(`They are ${commas(fixed(age, 0))} days old. Update promptjit or give the price of today with --price`);
  }
  return lines;
}

/** {price: {input, output} for all calls, own: [[model, such a price]], days} are what --price and --days say. */
async function checkLogs(files, { price = null, own: prices = [], days = null }, progress) {
  const groups = new Map(), broken = [], left = new Map(), reasons = new Map(), used = new Map(), unlisted = new Map(), whole = new Map(), kinds = new Map(), own = new Map(prices);
  let all = 0, cost = 0, costed = false, guessed = 0, first = null, last = null, timed = 0, asked = 0, cached = 0;
  for await (const call of callsOf(files, broken, left, progress)) {
    const [paid, source, guess] = priced(call, price, own), model = get(call.request, "model");
    all++;
    add(kinds, call.kind);
    cost += paid || 0;
    costed ||= paid !== null;
    guessed += guess;
    add(used, source);
    if (source === null && !price && typeof model === "string" && model && !nameOf(model)) {
      const name = start(joined(model), 60);
      add(unlisted, name);
      if (!whole.has(name)) whole.set(name, model);
    }
    if (source?.startsWith("yours") && call.usage) {
      asked += call.usage[0];
      cached += call.cached[0];
    }
    if (call.time !== null) {
      first = Math.min(call.time, first || call.time);
      last = Math.max(call.time, last || call.time);
      timed++;
    }
    const parts = split(call.request);
    if (typeof parts === "string") {
      add(reasons, parts);
      continue;
    }
    const [part, message] = parts, id = groupId(call.request, part);
    if (!groups.has(id)) groups.set(id, { part, model: typeof model === "string" ? model : null, calls: 0, keys: new Set(), known: false, missing: 0, answered: 0, answers: new Map() });
    const g = groups.get(id);
    g.calls++;
    g.known ||= paid !== null;
    if (call.answer === null) g.missing++;
    else {
      const key = messageKey(message);
      g.answered += paid || 0;
      g.keys.add(key);
      put(g.answers, key, [message, call.answer]);
      if (g.answers.size > MOST) g.answers.delete(g.answers.keys().next().value);
    }
  }
  const leftOut = mostCommon(left).map(([words, n]) => count(n, ...words));
  if (!all) {
    throw new Error(left.size && !broken.length ? `These files hold no call that counts, only ${list(leftOut)}.` :
      `No call could be read (${broken[0] || "the file is empty"}). Drop a log with one call as JSON on each line or a table saved as CSV.`);
  }
  progress(1);
  const ranked = [...groups.values()].sort((a, b) => b.calls - a.calls || b.keys.size - a.keys.size), models = new Set(ranked.map(g => g.model)).size > 1;
  for (const g of ranked) g.name = (models ? `${g.model ?? "None"}: ` : "") + (sizeOf(joined(g.part)) > 60 ? start(joined(g.part), 60) + "..." : joined(g.part));
  const ready = ranked.filter(g => g.keys.size >= LEAST), found = tryPrompts(ready, progress), { moved, saved } = found;
  if (days === null && timed >= 0.9 * all) days = (last - first) / DAY >= 1 ? (last - first) / DAY : null;

  const money = value => {
    if (days) value = value * 365 / days;
    return value < 100 ? dollars(value) : "$" + commas(fixed(value, 0));
  };
  const unit = days ? " a year" : " for this log";
  const time = days ? days < 1.5 ? "day" : `${commas(fixed(days, 0))} days` : "", less = saved.map(part => part * (1 - CHECK_RATE));
  const rows = [["calls", commas(String(all)) + (days ? ` in ${time === "day" ? "1 day" : time}` : "")],
    ["a tiny AI could take", moved[0] ? `${commas(fixed(moved[0], 0))} (${share(moved[0], all)}${spread(moved, all)})` : "none that this check could find yet"]];
  if (costed) {
    rows.push(["bill now", money(cost) + unit]);
    if (less[0]) rows.push(["bill then", `${money(cost - less[0])}${unit}, ${share(less[0], cost)} less${spread(less, cost)}`]);
    priceLines(used, price, own).forEach((text, i) => rows.push([i ? "" : "price", text]));
  }
  const notes = [], unknown = used.get(null) || 0;
  if (moved[0]) notes.push("The share is a forecast for the prompts tried above and all others count as zero. promptjit tests a tiny AI on new calls before it takes any.");
  if (costed && saved[0]) notes.push("The bill then still pays the big model for 10% of the moved calls to check the tiny AI. Your machine is not in it.");
  if (costed && days) notes.push(`A year assumes that every day is like the ${time} in this log.`);
  if (costed && unknown) notes.push(`The bill holds ${commas(String(all - unknown))} of the ${count(all, "call")}. For the ${unknown === 1 ? "other one" : `other ${commas(String(unknown))}`} no cost is known.`);
  if (unlisted.size) {
    const names = mostCommon(unlisted).slice(0, TRIED).map(([model, n]) => `${model} (${count(n, "call")})`);
    if (unlisted.size > TRIED) names.push(count(unlisted.size - TRIED, "more model"));
    notes.push(`promptjit knows no list price for ${list(names)} and does not guess one.`,
      `To add ${unlisted.size === 1 ? "it" : "one"} give your own price for one million tokens in and out: --price ${quoted(unlisted.keys().next().value)} 2.50 10`);
  }
  if (costed && asked && cached / asked >= 0.01) notes.push(`The big model read ${share(cached, asked)} of the tokens in from its cache, which costs less. They count at the full price here, so you pay less than this.`);

  const few = ranked.reduce((n, g) => n + (g.calls < FEW ? g.calls : 0), 0), inGroups = ranked.reduce((n, g) => n + g.calls, 0);
  return { kind: "log", all, rows, notes, ...found, broken, left: leftOut, kinds: mostCommon(kinds), guessed, take: moved[0] ? share(moved[0], all) : null, spread: spread(moved, all).slice(8),
    bill: costed ? { now: money(cost), then: less[0] ? money(cost - less[0]) : null, unit, less: share(less[0], cost), from: less.slice(1).map(part => [money(cost - part), share(part, cost)]) } : null,
    // What the visitor can add: the price of a model without one and the days when the log does not say them
    ask: { price: unlisted.size ? whole.get(mostCommon(unlisted)[0][0]) : !costed && !price && !own.size ? "" : null, days: !days },
    big: mostCommon(reasons).map(([reason, n]) => [n, `${commas(String(n))} ${WHY[reason][n === 1 ? 0 : 1]}`]), missing: ranked.reduce((n, g) => n + g.missing, 0),
    changing: few >= 20 && 2 * few > inGroups ? few : 0, ready: ready.length, most: Math.max(0, ...ranked.map(g => g.keys.size)), least: LEAST,
    groups: ranked.map(g => [g.calls, g.keys.size, g.name]) };
}

function put(answers, key, value) {
  answers.delete(key);  // the latest answer counts and goes last
  answers.set(key, value);
}

// records.py
async function textOfTable(file) {
  const data = new Uint8Array(await file.arrayBuffer()), starts = (...bytes) => bytes.every((byte, i) => data[i] === byte);
  if (starts(0x50, 0x4b, 3, 4) || starts(0xd0, 0xcf, 0x11, 0xe0))
    throw new Error(`${file.name} is a spreadsheet and not CSV. Open it, choose Save As and pick CSV UTF-8.`);
  let text;
  if (starts(0xff, 0xfe)) text = new TextDecoder("utf-16le").decode(data);
  else if (starts(0xfe, 0xff)) text = new TextDecoder("utf-16be").decode(data);
  else {
    try {
      text = new TextDecoder("utf-8", { fatal: true }).decode(data);
    } catch {
      text = new TextDecoder("windows-1252").decode(data).replace(/[\x81\x8d\x8f\x90\x9d]/g, "\ufffd");
    }
  }
  if (text.includes("\0")) throw new Error(`${file.name} is no text file. Save your spreadsheet as CSV UTF-8.`);
  return text;
}

/** The rows of a CSV file as csv.reader() gives them. strict: stop at quotes that do not match. skips: leave out the spaces after a separator. */
function* csv(text, separator, strict, skips = true) {
  const isEnd = c => c === "\r" || c === "\n" || c === undefined;
  for (let at = 0, number = 1, line = 0, lines = 0; at < text.length; number++) {
    const row = [];
    let more = !isEnd(text[at]);
    while (more) {
      while (skips && text[at] === " ") at++;
      let cell = "";
      if (text[at] === '"') {
        for (let open = true; open;) {
          const end = text.indexOf('"', ++at);
          if (end < 0 && strict) throw new Error(`Row ${number}: ${QUOTES}`);
          cell += text.slice(at, end < 0 ? text.length : end);
          at = end < 0 ? text.length : end + 1;
          open = text[at] === '"';
          if (open) cell += '"';
        }
        if (strict && !isEnd(text[at]) && text[at] !== separator) throw new Error(`Row ${number}: ${QUOTES}`);
      }
      const from = at;
      while (!isEnd(text[at]) && text[at] !== separator) at++;
      row.push(cell + text.slice(from, at));
      more = text[at] === separator;
      if (more) at++;
    }
    at += text[at] === "\r" && text[at + 1] === "\n" ? 2 : 1;
    for (; line < at; line++) if (text[line] === "\n") lines++;
    yield Object.assign(row, { line: Math.max(lines, number) });
  }
}

function header(text, separator) {
  for (const row of csv(text, separator, false)) if (row.some(strip)) return row.map(joined);
  return [];
}

/** The names of the columns and a function that yields [cells, why the row cannot be used or null] for the wanted ones. */
function tableIn(file, text) {
  if (strip(text).startsWith("{")) {
    const lines = text.split("\n").filter(strip).map(line => parse(line, true)).map(value => isObject(value) ? value : null);
    const names = [...new Set(lines.flatMap(value => Object.keys(value || {})))];
    if (names.includes("messages")) throw new Error(`${file.name} is a log that is not UTF-8. Save it as UTF-8.`);
    const cell = value => value === null ? "" : typeof value === "boolean" ? String(value) : typeof value === "string" ? strip(value.toWellFormed?.() ?? value) : null;
    return [names, function* (wanted) {
      for (const value of lines) {
        const cells = wanted.map(name => cell(get(value || {}, name)));
        yield [cells, value === null ? "not one whole JSON object on one line" : cells.includes(null) ? "a list or an object where a text belongs" : null];
      }
    }];
  }
  const names = [",", ";", "\t", "|"].map(s => [s, header(text, s)]).reduce((a, b) => b[1].length > a[1].length ? b : a);
  return [names[1], function* (wanted) {
    let begun = false;
    for (const row of csv(text, names[0], true)) {
      const texts = row.map(c => strip(c.replaceAll("\r\n", "\n")));
      if (begun) yield [wanted.map(name => texts[names[1].indexOf(name)] ?? ""), !texts.some(Boolean) ? "empty" :
        texts.slice(names[1].length).some(Boolean) ? "more cells than the header has columns" : null];
      begun ||= texts.some(Boolean);
    }
  }];
}

/** The columns with their first text and a guess which two hold the question and the answer. */
function guessed(names, rows) {
  const seen = names.map(() => []);
  let n = 0;
  for (const [cells] of rows(names)) {
    cells.forEach((c, i) => c && seen[i].push(c));
    if (++n === 1000) break;
  }
  const length = i => seen[i].reduce((sum, c) => sum + c.length, 0) / Math.max(1, seen[i].length), kinds = i => new Set(seen[i]).size;
  const order = [...names.keys()], named = (words, not) => order.find(i => i !== not && words.test(names[i]));
  const longest = not => order.filter(i => i !== not).reduce((a, b) => length(b) > length(a) ? b : a);
  const answer = named(/label|answer|categor|class|intent|topic|output|completion|reply|response|target/i);
  const question = named(/text|question|message|input|prompt|body|quer|review|comment|description/i, answer) ?? longest(answer);
  const few = order.filter(i => i !== question && kinds(i) > 1).sort((a, b) => kinds(a) - kinds(b))[0];
  return { names, first: seen.map(cells => cells[0] || ""), question: names[question], answer: names[answer ?? few ?? order.find(i => i !== question)] };
}

async function checkTable(file, question, answer, progress) {
  const [every, rows] = tableIn(file, await textOfTable(file)), names = every.filter((name, i) => name && every.indexOf(name) === every.lastIndexOf(name));
  if (names.length < 2) throw new Error(`${file.name} has ${names.length ? `one column, "${names[0]}"` : "no columns"}. ` +
    "The check needs two: the text and the answer that it got. Without old answers it cannot tell.");
  const columns = question ? { names, question, answer } : guessed(names, rows);
  if (!question && names.length > 2) return { kind: "columns", columns };
  const answers = new Map(), broken = [];
  let all = 0;
  for (const [[asked, said], bad] of rows([columns.question, columns.answer])) {
    all++;
    const reason = bad || (!asked ? "no question" : !said ? "no answer" : CELL_ERRORS.includes(asked) || CELL_ERRORS.includes(said) ? "an error of the spreadsheet such as #N/A" : null);
    if (reason) broken.push(reason);
    else put(answers, messageKey(asked), [asked, said]);
  }
  progress(1);
  const ready = answers.size >= LEAST ? 1 : 0, group = { name: file.name, calls: answers.size, missing: 0, answered: 0, known: false, answers };
  return { kind: "table", all: answers.size, ...tryPrompts(ready ? [group] : [], progress), broken, columns, read: all, ready, most: answers.size, least: LEAST };
}

/** Whether a file is a table of the user's own: none of its first lines holds a call and it is no JSON list and no export. */
async function isTable(file) {
  if (file.name.endsWith(".gz")) return false;
  const first = new Uint8Array(await file.slice(0, 2).arrayBuffer());
  if (first[0] === 0xff && first[1] === 0xfe || first[0] === 0xfe && first[1] === 0xff) return true;
  let looked = 0;
  for await (const line of linesOf(textsOf(file))) {
    const text = strip(line);
    if (!text) continue;
    if (!looked && (text[0] === "[" || text === "{" || text.startsWith("PAR1") || isExport(text) || isJoined(text))) return false;
    const record = text[0] === "{" ? parse(text) : null;
    if (isObject(record) && (has(record, "messages") || has(record, "custom_id") || has(record, "standard_logging_object") || inside(record) || why(record) ||
        kindOf(record) !== OWN || callOf(record))) return false;
    if (++looked === 20) break;
  }
  return looked > 0;
}

/** files: File objects. options: {question, answer} are the names of two columns, or nothing to guess them. The others are those of checkLogs().
 * progress: gets the part of the files that is read, then 1 and then the part of the word models that learned. */
return async function check(files, options = {}, progress = () => {}) {
  if (files.length === 1 && (options.question || await isTable(files[0]))) return checkTable(files[0], options.question, options.answer, progress);
  return checkLogs(files, options, progress);
};
}

if (typeof module === "object") module.exports = checker;
