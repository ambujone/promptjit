# Connect your app in five minutes

**After a few thousand calls you can stop paying a big AI for about half of your sorting work.** In our tests a tiny AI on a normal processor took over after 5,405 bank messages and 2,701 medical papers. From then on it answered 868 of 1,719 and 1,489 of 2,899. Between 2 and 3 of 100 of its answers differed from the big AI. [The test](results.md#test-of-the-word-model)

It fits a prompt that sorts messages into a few labels and comes thousands of times. Your own work gives your own number.

First [start promptjit](#start-promptjit). Then paste the lines for your app:

[OpenAI](#openai-in-python-and-node) · [Anthropic](#anthropic-in-python-and-node) · [Vercel AI SDK](#vercel-ai-sdk) · [LiteLLM](#litellm) · [LangChain](#langchain) · [LlamaIndex](#llamaindex) · [n8n](#n8n) · [curl](#curl)

| your app uses | what changes | a tiny AI can learn its calls |
|---|---|---|
| OpenAI in Python or Node | the address in the terminal | yes |
| Anthropic in Python or Node | the address in the terminal | yes |
| Vercel AI SDK | the address in the terminal | yes |
| LiteLLM | the address in the terminal | yes |
| LangChain | the address in the terminal | yes |
| LlamaIndex | the address in the terminal | yes |
| n8n | the address in the credential | yes |
| curl | the address | yes |

## Start promptjit

Install it with pip or with `brew install ambujone/tap/promptjit`:

```
pip install promptjit
```

Give the address and the model that you use now. For OpenAI:

```
promptjit new https://api.openai.com/v1 gpt-4o-mini
```

For Claude:

```
promptjit new https://api.anthropic.com/v1 claude-haiku-5-5
```

Put your real key in place of the dots:

```
export BIG_MODEL_API_KEY=...
```

Put this line after the first `{` of `my-config.json`. It lets a tiny AI learn:

```
"train": {},
```

Start it and leave it open:

```
promptjit my-config.json
```

Now change your app as below in a second terminal. promptjit sends your real key to the big AI, so the key in your app can be any text. Each program below asks for one label. Run it and then open http://127.0.0.1:8400. Your prompt is there.

## OpenAI in Python and Node

Set the address and start your app again. The code stays as it is unless it sets `base_url` or `api_key` itself:

```
export OPENAI_BASE_URL=http://127.0.0.1:8400/v1
export OPENAI_API_KEY=any
```

Python:

```python
from openai import OpenAI

client = OpenAI()
reply = client.chat.completions.create(model="gpt-4o-mini", messages=[
    {"role": "system", "content": "Sort the message into card, refund or delivery."},
    {"role": "user", "content": "I lost my card"}])
print(reply.choices[0].message.content)
```

Node:

```js
import OpenAI from "openai"

const client = new OpenAI()
const reply = await client.chat.completions.create({model: "gpt-4o-mini", messages: [
  {role: "system", content: "Sort the message into card, refund or delivery."},
  {role: "user", content: "I lost my card"}]})
console.log(reply.choices[0].message.content)
```

Does your code call `client.responses.create`? It needs the same two lines and a tiny AI can take those calls too. [What it takes](#the-responses-api)

## Anthropic in Python and Node

Your code stays as it is. Start promptjit with the line for Claude and your Anthropic key. Then start your app with the address in front. It has no `/v1` at the end:

```
ANTHROPIC_BASE_URL=http://127.0.0.1:8400 ANTHROPIC_API_KEY=any python3 app.py
```

`app.py` stands for your app. For Node it is `node app.js`.

Python:

```python
from anthropic import Anthropic

client = Anthropic()
reply = client.messages.create(model="claude-haiku-5-5", max_tokens=50,
    system="Sort the message into card, refund or delivery.",
    messages=[{"role": "user", "content": "I lost my card"}])
print(reply.content[0].text)
```

Node:

```js
import Anthropic from "@anthropic-ai/sdk"

const client = new Anthropic()
const reply = await client.messages.create({model: "claude-haiku-5-5", max_tokens: 50,
  system: "Sort the message into card, refund or delivery.",
  messages: [{role: "user", content: "I lost my card"}]})
console.log(reply.content[0].text)
```

[What a tiny AI can take from this client](../README.md#use-anthropics-client)

## Vercel AI SDK

```
export OPENAI_BASE_URL=http://127.0.0.1:8400/v1
export OPENAI_API_KEY=any
```

The code stays as it is. In AI SDK 6 and older `instructions` is called `system`.

```js
import { generateText } from "ai"
import { openai } from "@ai-sdk/openai"

const { text } = await generateText({
  model: openai("gpt-4o-mini"),
  instructions: "Sort the message into card, refund or delivery.",
  prompt: "I lost my card"})
console.log(text)
```

## LiteLLM

```
export OPENAI_BASE_URL=http://127.0.0.1:8400/v1
export OPENAI_API_KEY=any
```

```python
from litellm import completion

reply = completion(model="openai/gpt-4o-mini", messages=[
    {"role": "system", "content": "Sort the message into card, refund or delivery."},
    {"role": "user", "content": "I lost my card"}])
print(reply.choices[0].message.content)
```

Do you run LiteLLM's proxy? Then [change its config](../README.md#use-it-with-litellm) and no app changes.

## LangChain

```
export OPENAI_BASE_URL=http://127.0.0.1:8400/v1
export OPENAI_API_KEY=any
```

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o-mini")
reply = llm.invoke([("system", "Sort the message into card, refund or delivery."), ("human", "I lost my card")])
print(reply.text)
```

## LlamaIndex

LlamaIndex reads another name. With `OPENAI_BASE_URL` alone your calls go straight to OpenAI and miss promptjit.

```
export OPENAI_API_BASE=http://127.0.0.1:8400/v1
export OPENAI_API_KEY=any
```

```python
from llama_index.core.llms import ChatMessage
from llama_index.llms.openai import OpenAI

llm = OpenAI(model="gpt-4o-mini")
reply = llm.chat([ChatMessage(role="system", content="Sort the message into card, refund or delivery."),
                  ChatMessage(role="user", content="I lost my card")])
print(reply.message.content)
```

## n8n

1. Open your OpenAI credential. Set **Base URL** to `http://127.0.0.1:8400/v1` and **API Key** to `any`. For n8n in Docker take the two values below.
2. Put the prompt that stays the same in a system message and the text that changes in the user message.

### n8n in Docker

Give n8n a key of its own. Run this in the folder of `my-config.json`:

```
echo "n8n $(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')" > teams.txt
cat teams.txt
```

Put `"team_keys": "teams.txt",` after the first `{` of `my-config.json`. Press Ctrl-C in the first terminal and start promptjit there again, now open to the container. Your network can reach it too but each call needs the key:

```
promptjit my-config.json --host 0.0.0.0
```

In n8n the **Base URL** is `http://host.docker.internal:8400/v1`. The **API Key** is the long text after `n8n` in `teams.txt`. The dashboard asks for the same key. On Linux start the container of n8n with `--add-host=host.docker.internal:host-gateway`.

## curl

```
curl http://127.0.0.1:8400/v1/chat/completions -H "Content-Type: application/json" -d '{"model": "gpt-4o-mini", "messages": [
  {"role": "system", "content": "Sort the message into card, refund or delivery."},
  {"role": "user", "content": "I lost my card"}]}'
```

## The Responses API

The Vercel AI SDK and the **OpenAI Chat Model** node of n8n call `/v1/responses` by default. A tiny AI can take such a call when it has a system prompt and one text and wants a text back. You do not need to set `store`.

The big AI always answers calls with tools, pictures, several messages, `previous_response_id`, a `conversation` or `"store": true`. These calls count but are not logged.

**Does your app go on from an earlier answer by its id?** OpenAI knows only its own answers. So after the first such call, or after your app reads an answer again by its id, the big AI answers every call to `/v1/responses` that does not say `"store": false`. This stays so after a restart. The terminal and the dashboard say so. With `team_keys` it counts for that team only. When a call names an answer that the tiny AI gave before, promptjit sends the text of that answer in place of its id. Your app can also read the answer by its id. promptjit keeps the last 1,000 of them in memory until it stops. For an older one your app gets error 400 with the code `previous_response_not_found`, so no call is answered without its history. With `team_keys` a team can name only its own answers.

## What happens next

The big AI answers every call at first. After 300 different messages the tiny AI learns from its answers and takes a test on new calls. It gets work only when it passes. [How it decides](../README.md#how-it-decides)

**These work as before:** streams, tools, JSON answers, images, errors, the retries of your client and the headers of the big AI.

**These always go to the big AI:** calls with tools or images and calls with no fixed prompt.

**Do you want JSON answers from your tiny AI?** Train it [with frugl](../README.md#let-the-tiny-ai-take-over).

**An answer of the tiny AI looks a little different.** Its `model` starts with `promptjit/`. A stream brings it in one piece. It has no headers with rate limits.

**To go back** run `unset OPENAI_BASE_URL OPENAI_API_BASE`, set your real key again and start your app. In n8n set the old Base URL and key.

Each program on this page ran on 2026-12-25 with a small server in place of the big AI.
