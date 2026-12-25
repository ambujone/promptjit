# <img src="https://raw.githubusercontent.com/ambujone/promptjit/main/docs/favicon.svg" height="48" align="absmiddle" alt=""> promptjit

### Build an AI that you own

Think of a task you do with AI every day. Your own AI learns it and runs on your computer. No bill for each call. No company can switch it off. The hard tasks can still go to the big AI that you already use.

**promptjit is free and open source.** You can read it, change it and keep it.

**See how much of your work a tiny AI could take.** This reads [your old logs](#check-your-old-logs) on your computer and sends nothing anywhere. It takes about a minute and needs no GPU:

```
pip install promptjit
promptjit check calls.jsonl
```

You have no log at hand? `promptjit check --sample` shows it on made-up calls. There are [other ways to install it](#quickstarts).

[![Save 55% of the AI bill. Own the tiny AI. Rent the big one only for the hard work. promptjit is an add-on for frugl](https://raw.githubusercontent.com/ambujone/promptjit/main/docs/og.png)](https://ambujone.github.io/promptjit/)

**You could be losing $10,560 every year.** Do you send the same type of task to a big AI all day? With a bill of $2,000 a month that is what you could lose without promptjit.

**Put promptjit in between.** The easy tasks go to a tiny AI on your computer and the hard ones to the big AI that you already use. You own the tiny AI and rent the big one only for the hard work.

**[Quickstarts](#quickstarts)** · **[Questions before a pilot](#questions-before-a-pilot)** · **[See what you lose without it](https://ambujone.github.io/promptjit/#bill)** · [Watch the work move](https://ambujone.github.io/promptjit/#demo) · [Try it on Hugging Face](https://huggingface.co/spaces/ambuj1/cut-your-ai-bill) · [Check your old logs](#check-your-old-logs) · [Train it on your own records](#train-it-on-your-own-records) · [Use it with your app](#use-it-with-your-app) · [Run it for your team](https://github.com/ambujone/promptjit/blob/main/docs/production.md)

<img src="https://raw.githubusercontent.com/ambujone/frugl/main/docs/favicon.svg" height="24" align="absmiddle" alt=""> **promptjit is an add-on for [frugl](https://github.com/ambujone/frugl).** frugl trains your tiny AI and runs it on your computer. It trained all 1.2 billion weights of a Llama on a laptop with no fan. [See what else you can do with it](#meet-frugl).

[![tests](https://github.com/ambujone/promptjit/actions/workflows/tests.yml/badge.svg)](https://github.com/ambujone/promptjit/actions/workflows/tests.yml)

### See it on real work

| A team that | What the tiny AI took | How it went |
|---|---|---|
| sorts medical papers for research | **478 of 500 papers** | **The bill fell by 79%.** 480 right together and 473 with Claude Opus alone. **The tiny AI alone got 473 too.** [The test](https://github.com/ambujone/promptjit/blob/main/docs/research-lab.md) |
| types receipts | **124 of 187 receipts** | **The bill fell by 55%.** 167 right together and 169 with Claude Opus alone. [The test](https://github.com/ambujone/promptjit/blob/main/docs/results.md#test-on-receipts-with-a-real-bill) |
| sorts messages from bank customers | **859 of 1,000 messages** | 3.1% of its answers differed from an AI 60 times its size. [The test](https://github.com/ambujone/promptjit/blob/main/docs/results.md#test-on-messages-that-nobody-had-used-before) |
| sorts complaints about banks and loans | **304 of 600 complaints** | None of its answers differed from the big AI. [The test](https://github.com/ambujone/promptjit/blob/main/docs/more-tests.md#complaints-to-one-label) |

These are examples on real public data and not customers. The bills are one live run each at list price. Your own work gives your own number.

### What your own tiny AI gives you

- **A smaller bill.** You pay about $3,900 to sort a million medical papers with Claude Opus alone. With promptjit it is about $830. [The test](https://github.com/ambujone/promptjit/blob/main/docs/research-lab.md)
- **Room for a lot of work.** You can send it the job that comes thousands of times a day. The more of it repeats the more you save.
- **Quick answers.** You get a medical paper sorted in about 0.3 seconds on a MacBook Air. [The test](https://github.com/ambujone/promptjit/blob/main/docs/production.md#how-much-load-it-takes)
- **Your data at home.** You keep the tiny AI, your logs and your records on your own computer. Only the calls for the big AI leave it.
- **No internet needed.** You can run all of it in your own network with a big AI on your own server. [The guide](https://github.com/ambujone/promptjit/blob/main/docs/offline.md)

The $10,560 is an example: $2,000 a month for 12 months with 80% of it the same type of task and 55% saved on that part as in the receipts test. [Put in your own bill](https://ambujone.github.io/promptjit/#bill).

### Meet frugl

**Your tiny AI comes from [frugl](https://github.com/ambujone/frugl), a free programming language and compiler for building LLMs.** promptjit decides which calls your tiny AI gets. frugl does the rest and you can use it for much more:

- **Train a Llama on a laptop with no fan.** You can train all 1.2 billion weights of Llama 3.2 1B on a MacBook Air with 16 GB. frugl cut the training step from 15.40 GiB to 8.25 GiB. [The run](https://github.com/ambujone/frugl/blob/main/docs/guide.md#llama-32-1b-from-hugging-face)
- **Pay $0 a call for a million receipts.** Claude Opus costs about $9,000 for them at list price without discounts. A tiny AI on a laptop got 154 of 187 fully right and Opus got 169. [Check every answer](https://ambujone.github.io/frugl/receipts.html)
- **Go from 0 to 26 of 31 right in 8 minutes.** You give it a spreadsheet and click. It ran on 8 processor cores with no GPU. [Watch it](https://ambujone.github.io/frugl/app.html)
- **Teach an 8B model on a free GPU.** You can fine-tune Qwen3-8B on a free 16 GB cloud GPU. [How it fits](https://github.com/ambujone/frugl/blob/main/docs/guide.md#qlora)
- **Use 26% less GPU memory than PyTorch** for the same GPT-2 training step. [The test](https://github.com/ambujone/frugl/blob/main/docs/benchmarks.md#against-pytorch-on-a-tesla-t4)
- **Make an AI from nothing in 40 seconds** on a MacBook Air. Or [teach one in your browser now](https://ambujone.github.io/frugl/teach.html) with no login and no install.

```
brew install ambujone/tap/frugl
frugl app
```

**On this page:** [Meet frugl](#meet-frugl) · [Quickstarts](#quickstarts) · [Questions before a pilot](#questions-before-a-pilot) · [How it works](#how-it-works) · [Set it up](#use-it-with-your-app) · [Claude](#use-it-with-claude) · [LiteLLM](#use-it-with-litellm) · [Teams](#share-it-with-a-team) · [Docker](#run-it-in-docker) · [Approve and roll back](#control-which-model-serves) · [Savings](#what-it-saves) · [Privacy](#what-promptjit-keeps) · [Status and metrics](#status) · [Tests](https://github.com/ambujone/promptjit/blob/main/docs/results.md) · [Good to know](#good-to-know)

## Quickstarts

**Stop paying a big AI for easy work.** Pick what you want to do first. Install it once on a Mac or on Linux. It needs no GPU:

```
pip install promptjit
```

Or check your old logs with [Docker](#run-it-in-docker) and install nothing:

```
docker run --rm --network none -u "$(id -u)" -v "$PWD:/logs:ro" ghcr.io/ambujone/promptjit check /logs/calls.jsonl
```

If it prints a command to run again put the words from `check` on in place of those in the `docker` command.

Or use [Homebrew](https://brew.sh). It also works where `pip` is not found or says `externally-managed-environment`:

```
brew install ambujone/tap/promptjit
```

Without Homebrew use [uv](https://docs.astral.sh/uv/getting-started/installation/): `uv tool install promptjit`. Or clone this repo and write `python3 -m promptjit` where this page says `promptjit`. pip, uv and a clone need only Python 3.9 or newer.

### Watch 86% of the work leave the big AI

In this recorded test the tiny AI answered 259 of 300 bank messages after it took over. You need no key and no model. Start it and open http://127.0.0.1:8401:

```
promptjit demo
```

It replays [the test](https://github.com/ambujone/promptjit/blob/main/docs/results.md#result-of-a-real-run) through the real decision code. After those 300 messages a new topic comes. The big AI takes the work back until a new tiny AI has learned it. So the last screen shows 62%. Ctrl-C stops it.

![The dashboard in the middle of the replay](https://raw.githubusercontent.com/ambujone/promptjit/main/docs/dashboard.png)

### See how much of your bill you could save

**The bill fell by 79% for medical papers and by 55% for receipts** in our tests. What about your calls? This takes about a minute.

Do you keep logs of your calls? Your file needs [one call on each line](#check-your-old-logs). Exports of Langfuse, LangSmith, OpenTelemetry and LiteLLM and batch files of OpenAI and Anthropic work too:

```
promptjit check calls.jsonl
```

To try it without a log of your own use the made-up calls of a shop that come with promptjit:

```
promptjit check --sample
```

You see which prompts repeat, what they cost and how many of those calls a tiny AI could take. The result at the end says what you pay in a year now and what you would pay then. If your log has no costs `check` takes the list price of OpenAI and Anthropic. If it knows no price or finds no dates it prints the command to run again with your price and your number of days. Nothing is sent anywhere.

### Find out what you lose every month

With a bill of $2,000 a month you could be losing $10,560 every year. You have no logs? Put promptjit in front of your app and it finds them. Give the address and the name of the big AI that you use now:

```
promptjit new https://openrouter.ai/api/v1 openai/gpt-4o-mini
export BIG_MODEL_API_KEY=...
promptjit my-config.json
```

You see it work with one call. Send it from a second terminal:

```
curl http://127.0.0.1:8400/v1/chat/completions -H "Content-Type: application/json" -d '{"messages": [
  {"role": "system", "content": "Sort the message into card, refund or delivery."},
  {"role": "user", "content": "I lost my card"}]}'
```

Error 401 comes from the big AI. It means that your key is missing or wrong, also when OpenRouter says `Missing Authentication header`.

Then change one line in your app. With OpenAI's Python client it is the address:

```python
client = OpenAI(base_url="http://127.0.0.1:8400/v1", api_key="any")
```

**What is your app built with?** [This page](https://github.com/ambujone/promptjit/blob/main/docs/connect.md) has the lines to paste for OpenAI, Anthropic, the Vercel AI SDK, LiteLLM, LangChain, LlamaIndex, n8n and curl.

With Anthropic's client no code changes. Start your app with [its address](#use-anthropics-client). `app.py` stands for your app:

```
ANTHROPIC_BASE_URL=http://127.0.0.1:8400 ANTHROPIC_API_KEY=any python3 app.py
```

For this client make the config with Claude's own address: `promptjit new https://api.anthropic.com/v1 claude-opus-5-5`.

The big AI still answers every call. Open http://127.0.0.1:8400 to see the prompts that repeat. promptjit groups the calls by their system prompt, so send one with each call.

### Move half of the work with no GPU

**A tiny AI on the processor took 868 of 1,719 bank messages and 1,489 of 2,899 research papers** in our tests after it took over. Does your prompt sort messages, such as tickets into a few labels? Put this line after the first `{` of the `my-config.json` from above and start promptjit again:

```
"train": {},
```

After 300 different messages it learns from the answers of the big AI on your processor. It gets work only after it passes a test on new calls. [How it works and what it took in our run](#start-with-a-word-model).

### Own the tiny AI that does the easy work

**473 of 500 medical papers right for the tiny AI alone and 473 for Claude Opus alone.** The tiny AI runs on your computer and you pay nothing for its calls.

This one understands more. You need a Mac with Apple silicon or Linux with an NVIDIA GPU. frugl trains the tiny AI on your calls. It gets work only after it passes a test on new ones. [Set it up in five steps](#let-the-tiny-ai-take-over).

Do you have a spreadsheet with the right answers? [Train it on your own records](#train-it-on-your-own-records).

### Let your coding agent do it

This adds a [skill](https://github.com/ambujone/promptjit/blob/main/skills/find-repeated-llm-calls/SKILL.md) to Claude Code, Codex, Cursor and other coding agents. It needs Node.js.

```
npx skills add ambujone/promptjit
```

Then ask: "Which of my LLM calls repeat? The log is calls.jsonl." The agent runs the same check and explains the result. The check sends nothing anywhere but the company behind your agent gets what the agent reads. That is [this table](#check-your-old-logs) with the first 60 characters of each prompt and sometimes a few of its answers. The skill leaves out the messages.

## Questions before a pilot

Do you have to approve a pilot at your company? [This page](https://github.com/ambujone/promptjit/blob/main/docs/pilot.md) has a config that keeps the calls of one prompt only and lists what is up to you.

**Can I try it while the big AI still answers everything?** Yes. Start it with `--approve manual`. The big AI answers every call until you type `approve`. The dashboard shows when a tiny AI has passed its test.

```
promptjit my-config.json --approve manual
```

**Does the pilot cost extra calls to the big AI?** No. promptjit asks the big AI once for each call of your app, in the trial too. When it checks an answer of the tiny AI that is also one call for one call. Only a call that fails in [Claude's cached format](#use-it-with-claude) is sent again.

**How long until the first work moves?** It depends on your number of calls. In [our test on bank mail](https://github.com/ambujone/promptjit/blob/main/docs/results.md#word-models-in-many-orders) with 77 labels a word model took over after 4,959 to 6,020 calls in 10 of 13 orders. Import [your old logs](#check-your-old-logs) and the first move can come on the first day. With 4,000 old answers the word model took over after [351 to 653 new calls](https://github.com/ambujone/promptjit/blob/main/docs/results.md#a-start-with-old-answers) in all five orders of the same mail. It learns after the first 50 new calls and takes its test on the next ones.

**How much could it take?** [`check`](#check-your-old-logs) gives a forecast for each of your own prompts in about a minute. The dashboard then counts what you save.

**Does it answer as well as the big AI alone?** Run [your promptfoo tests](https://github.com/ambujone/promptjit/blob/main/docs/promptfoo.md) on both in five minutes.

**Which prompts fit?** Prompts that answer with one label out of a list, such as the kind of a mail. [This table](https://github.com/ambujone/promptjit/blob/main/docs/results.md#twelve-kinds-of-everyday-work) has twelve kinds of work and shows where it pays and where it does not. A word model learns them with no GPU from about ten answers for each label when the words of the message give the label away. With frugl and a GPU a tiny AI also learns [other answers](#let-the-tiny-ai-take-over), such as the fields of an invoice as JSON. When no tiny AI gets under your limit the big AI keeps the prompt.

**Who sees my data?** Only your computer and the big AI that you use now. promptjit sends nothing to us. It keeps the calls in `~/.promptjit` on your disk. It takes out the email addresses, phone numbers, card numbers and IBANs that it finds. Names and street addresses stay in. See [What promptjit keeps](#what-promptjit-keeps) and [SECURITY.md](https://github.com/ambujone/promptjit/blob/main/SECURITY.md).

**How do I keep a call out of it?** Send the header `X-Promptjit-Private: 1` with the call or put `"private": true` in its group. The big AI answers it and promptjit stores no text of it.

**How do I stop the tiny AI?** This sends all calls of a prompt to the big AI at once and needs no restart. `promptjit my-config.json models` shows the id:

```
promptjit my-config.json rollback ID --to big
```

Use this command and not the config: without `train` a tiny AI that serves goes on. One that is [paused](#how-it-decides) at that start stays paused and the start says which command brings it back.

**How do I take promptjit out?** Give your app its old address again. Nothing else in the app changed. Keep the address in the environment and no code changes at all: OpenAI's Python client reads `OPENAI_BASE_URL` and Anthropic's reads `ANTHROPIC_BASE_URL`. Then stop promptjit and delete everything that it kept:

```
promptjit my-config.json delete --all
rm -r ~/.promptjit
```

**What happens when promptjit dies?** Its log and the tiny AI are still there when it starts again. Until then your app gets connection errors, so let systemd, launchd or Docker start it. OpenAI's client tries again twice by itself. With [LiteLLM](#use-it-with-litellm) in front the calls go straight to the big AI in the meantime. [When something is down](https://github.com/ambujone/promptjit/blob/main/docs/production.md#when-something-is-down) lists the other cases.

**What if a new kind of message comes?** The tiny AI is unsure more often then. The big AI then answers all calls while promptjit compares the tiny AI on 150 new messages. If nothing changed it goes on. Else the big AI keeps the work until a new tiny AI has learned the new kind and passed the trial.

**What if the right answers change?** promptjit compares some answers of the tiny AI with the big AI and moves all calls back when too many differ. We changed every right answer of a prompt at once in [five orders of bank mail](https://github.com/ambujone/promptjit/blob/main/docs/results.md#the-pause-after-too-many-unsure-calls) and all calls were back at the big AI after 12 to 40 calls. The tiny AI had answered 300 calls before the change. In 1,000 [replays of such mail](https://github.com/ambujone/promptjit/blob/main/docs/results.md#a-sudden-change-after-many-calls) with 25,000 calls before the change it was 29 calls in the middle case, at most 51 in 95% of them and 155 in the worst one. If only some of the answers change it takes longer. Check answers yourself where a single wrong one does harm.

**Can several services use one promptjit?** Yes. Give them all the same address. Calls with the same system prompt and model count together and each other prompt is on its own. The big AI gets the key in `key_env` for all of them. With `"key_env": null` each service sends its own key. To tell them apart use [team keys](#share-it-with-a-team).

## How it works

1. **Your tiny AI takes a test on your calls.** Your app works as before. promptjit keeps the questions and the answers of the big AI and frugl trains a tiny AI on them. Then the tiny AI answers new calls next to the big one and your app does not see it.
2. **It passed. It takes over the work.** This happens only when the test shows that its error is under the limit that you set. Calls that it is not sure about still go to the big AI.
3. **New topic? The big AI gets it back.** Some answers of the tiny AI are compared with the big one. If too many are unsure or wrong all calls go back.
4. **It learns the new topic and returns.** promptjit trains a new tiny AI with the new calls. It has to pass the test again before it gets any work.

It works like a JIT in Java or JavaScript. The big model is the interpreter and the small model is the compiled code for the prompts that you send thousands of times.

For developers: promptjit is an open source LLM proxy. Your app talks to it as it talks to OpenAI's API.

promptjit uses the Python standard library and frugl, which trains and runs the small model. It needs no other Python package. If your prompt sorts messages the first tiny AI needs no frugl and no GPU: it is [a word model](#start-with-a-word-model).

## Check your old logs

If you keep logs of your calls to a big model you can see what promptjit would move before you set anything up. It needs no GPU and no config. Nothing is sent anywhere.

`calls.jsonl` is your own file with one call on each line:

```
{"messages": [{"role": "system", "content": "Sort the message."}, {"role": "user", "content": "I lost my card"}, {"role": "assistant", "content": "card_lost"}]}
```

To see what you pay add the model, the time and the tokens of each call:

```
{"model": "gpt-4o", "created": 1764547200, "usage": {"prompt_tokens": 420, "completion_tokens": 6}, "messages": [{"role": "system", "content": "Sort the message."}, {"role": "user", "content": "I lost my card"}, {"role": "assistant", "content": "card_lost"}]}
```

```
promptjit check calls.jsonl
```

```
Read 2,910 calls from 1 file: a log of requests and replies.

Prompts that repeat with the busiest first. Messages that differ only in numbers or names count once.
  calls  messages  tokens   spend  can train  prompt
  2,300     2,300    4.6M  $11.60        yes  You sort messages from bank customers into one intent. Rules...
    400       400    1.2M   $3.13    by hand  Pull the total and the date out of this receipt as JSON.
...
Only the big model can answer 210 calls (7%): 150 use tools and 60 have no fixed prompt.

Prompts that could train hold 93% of the calls and 96% of the spend.

How much of it could a tiny AI take? Trying it on your old answers. This can take a minute or two.
   could take       range  wrong  tried on  moves  prompt
          67%  51% to 83%   2.3%     2,300  $7.81  You sort messages from bank customers into one intent. Rules...
  cannot tell                                      Pull the total and the date out of this receipt as JSON.
...

The result:
  calls                 2,910 in 30 days
  a tiny AI could take  1,550 (53%, range 40% to 66%)
  bill now              $186 a year
  bill then             $101 a year, 46% less, range 35% to 57%
  price                 list price of gpt-4o for 2,910 calls: $2.50 in, $1.25 from the cache and $10.00 out for one million tokens
                        The list prices are of 2026-12-25. Calls that came in a batch count half.
  The share is a forecast for the prompts tried above and all others count as zero. promptjit tests a tiny AI on new calls before it takes any.
  The bill then still pays the big model for 10% of the moved calls to check the tiny AI. Your machine is not in it.
  A year assumes that every day is like the 30 days in this log.

Next put promptjit in front of your app and train on these answers. The big model answers every call until a tiny AI has passed its test:
  promptjit new https://api.openai.com/v1 gpt-4o
  promptjit my-config.json import calls.jsonl
```

That is a made-up log to show the output.

**Who is right?** In a terminal `check` also shows messages where the tiny AI was sure and your log says something else, at most three for each prompt. Sometimes the big AI was wrong. This one is from `promptjit check --sample`:

```
  6 messages of 320: Is this product review positive, negative or mixed? Reply wi...
    in your log   tiny AI  message
       positive  negative  No doubt, the travel mug as a gift: a waste of money.
```

It takes out what the [redaction](#what-promptjit-keeps) finds, but names stay in. When you save the output of your own log to a file or pipe it these messages are left out, so you can send the file to a colleague. It still holds the first 60 characters of each prompt. With Docker add `-t` after `docker run` to see the messages.

**The forecast** comes from a small word model in plain Python. It learns from four fifths of your old answers and plays the trial of promptjit 20 times on the fifth that it has not seen. `check` does this at least 5 times until each answer was tried. It needs no GPU and no download. A trial must prove that at most 5% are wrong and one that fails counts as 0%. The share is the mean of all trials. It works for short answers that repeat, such as labels. For free text and JSON it says that it cannot tell.

The range comes from ten public jobs. In 3 of 4 runs there the share that a word model then took was inside it. The share alone was 10.5 points off on average and once it was 55 points off. So plan with the low end of the range and let the trial on your own calls decide. The range of the result adds up the low ends and the high ends of your prompts. [The test](https://github.com/ambujone/promptjit/blob/main/docs/results.md#what-check-says-and-what-came) has each job. When one of your answers is rare, such as `urgent`, a small error can hide that the tiny AI misses it. `check` then prints a line about it.

`check` reads these logs and finds out the kind by itself. A file can be JSON or JSONL and may end with `.gz`:

| where your calls are | what to give |
|---|---|
| OpenAI | your own log of requests and replies, or the input and the output file of a batch. The Responses API works too |
| Anthropic | your own log of requests and replies, or the requests and the results of a batch |
| OpenRouter | your own log of requests and replies. It has the cost of each call |
| LiteLLM | the standard logging payload, as its S3 and GCS logs write it |
| Langfuse | an [export of the observations](https://langfuse.com/docs/api-and-data-platform/features/export-from-ui) as CSV, JSON or JSONL, from their table or [to a bucket](https://langfuse.com/docs/api-and-data-platform/features/export-to-blob-storage). Not the traces and not Parquet |
| LangSmith | the file that `langsmith run export calls.jsonl --project NAME --run-type llm --full` [writes](https://docs.langchain.com/langsmith/langsmith-cli) |
| OpenTelemetry | the file of a [collector](https://github.com/open-telemetry/opentelemetry-collector-contrib/tree/main/exporter/fileexporter) with spans or events that follow the [GenAI names](https://github.com/open-telemetry/semantic-conventions-genai). Your app has to record the messages: `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=span_only` turns that on in the newer libraries |
| Helicone | the file that `npx @helicone/export --include-body` writes, or a dataset as JSONL |

It groups the calls as the proxy does. For each prompt that repeats it shows the calls, the separate messages and whether there are enough answers to train. Tokens and spend are shown when the log has them. The spend is the cost that your tool counted or the `usage.cost` that OpenRouter puts in each reply. A cost of 0 that a tool wrote for a model it does not know counts as no cost. It also counts the calls that only the big model can answer because they use tools or images.

A call counts once. If two of your files hold the same call or two layers of a trace logged it `check` leaves the copy out. It says what kind of log it read and what it left out. Not every tool keeps the id of a reply. Then two tools logged the same call if its text, its answer and its tokens are the same.

A call without a cost counts at the list price of [OpenAI](https://developers.openai.com/api/docs/pricing) or [Anthropic](https://platform.claude.com/docs/en/about-claude/pricing). The result names each price that it used and its date. After 60 days it also says that the prices are old. Tokens from the cache count at their own price and a batch counts at half. A call with more than 100,000 tokens in has no list price here, because some models cost more then. If a model is not in the list `check` names it and leaves its calls out of the bill. Do you pay another price or use another model? Give the price in dollars for one million tokens in and out. With a name in front it counts for that model only and without one it takes the place of all list prices:

```
promptjit check --price my-model 0.20 0.80 calls.jsonl
promptjit check --price 2.50 10 calls.jsonl
```

A year needs to know how many days your log holds. `check` takes them from the times in it. If it has none or holds less than a day `check` never guesses. It prints the command to run again with your number of days, such as `--days 30`. Your own `--price` counts for batches and for tokens from the cache too, so give a lower one for a batch. If the big model read much of your input from its cache a line says so, because you then pay less than the sum. What a tiny AI could take comes from the forecast of your three busiest prompts that could train. The bill then has the calls in it that still go to the big model and its checks of the tiny AI. Your machine is not in it.

LangSmith, OpenTelemetry and Langfuse often do not keep the tools that a call had. `check` sees that a call used tools when its answer calls one. If your prompts have tools and often answer without them the real share is lower.

This is a forecast. The proof comes from the trial on new calls, which every tiny AI has to pass before it gets work.

To train on these answers load them with your config while promptjit is stopped:

```
promptjit my-config.json import calls.jsonl
```

The first training then does not wait for 2,000 new messages. It starts after the first 50 calls of a prompt. So import as many old answers as you have. Imported answers are only training data. They never count in the trial and the small model still has to prove itself on new calls. A call that is imported twice is kept once.

The file can also be one JSON list of such calls. `import` takes the same files as `check`. For a spreadsheet or a JSONL file of your own records see [Train it on your own records](#train-it-on-your-own-records).

### Check your own records

Do you have a spreadsheet with texts and their right labels? See how much of it a tiny AI could sort before you set anything up. `text` and `label` stand for the names at the top of your two columns:

```
promptjit check records.csv --question text --answer label
```

It needs 300 different texts or more and takes the [same files](#train-it-on-your-own-records) as `import`. On the 10,003 training rows of the public Banking77 data it said 81% of the messages with 1.7% wrong.

## Train it on your own records

Do you have a spreadsheet or a JSONL file with questions and the right answers, such as sorted tickets or typed receipts? The tiny AI can learn from it.

1. Set promptjit up. Do your records have short labels as answers? Then a [word model](#start-with-a-word-model) can learn them with no GPU. For other answers do steps 1 to 4 of [Let the tiny AI take over](#let-the-tiny-ai-take-over). Send one call of your app through promptjit and stop it with Ctrl-C. Now promptjit knows the prompt that goes with your records.
2. Save the spreadsheet as CSV. In Excel that is Save As and then CSV UTF-8.
3. Import it. `text` and `label` stand for the names at the top of your two columns. `import` uses the `my-config.json` in this folder. For another config write its name before `import`:

```
promptjit import records.csv --question text --answer label
```

4. Start promptjit again. With 300 records or more you can start the training yourself in a second terminal:

```
promptjit my-config.json train
```

With more than one prompt in the log add the name from your config, such as `train "bank messages"`.

Your records are training data and never count in the trial. The tiny AI still has to prove itself on new calls.

The import says how many rows it took. It leaves out rows without a question or an answer and names each kind with its row numbers. Correct them and import the file again. It also shows a row next to a call of your app. The two must look the same, because the tiny AI learns from the rows and then gets the calls. If your app puts words around the question write them too:

```
promptjit import records.csv --question "Message: {text}" --answer label
```

- A JSONL file works too, with one object on each line such as `{"text": "I lost my card", "label": "card_lost"}`. The names of its fields are the columns and the import names its lines. A value can be a text, a number, true or false. Lines with `messages` are calls and go in [without `--question`](#check-your-old-logs).
- `{text}` stands for the column. You can name several columns and `\n` starts a new line. When ten or more different calls in the log all have such words and the rows do not, nothing is imported.
- An answer in JSON can come from several columns: `--answer '{"shop": "{shop}", "total": {total}}'`.
- If the log holds more than one prompt add `--group` with the name from your config.
- If your app cannot send a call yet put its system prompt in a file and add `--system prompt.txt`. Run the same import again without `--system` once a call is in the log. It compares the two and takes no row twice.
- You can import a longer or corrected file later. The new answer to the same question counts.

Import answers that people or your own software wrote. promptjit cannot see if a big AI wrote them.

### Keep the big AI's answers out of the training

By default promptjit trains on your records and on the answers of the big AI. This setting keeps the answers of the big AI out:

```
"train": {"base": "~/models/Qwen3-0.6B", "learn_from": "own"}
```

The tiny AI then learns from your imported records alone. They also pick its threshold. The answers of the big AI are still logged and compared with those of the tiny AI in the trial and in the checks.

- An answer counts as wrong when it differs from the big AI, even if your record is right. If your records and the big AI often disagree the tiny AI does not pass its trial.
- After a move back the next training waits for 500 new records (`again_after`) and not for new calls. Import them and start promptjit again.
- Answers from old logs do not count as your own, because a log does not say who wrote them. The same holds for everything that you imported before this setting existed.
- A tiny AI that was trained before the change keeps its work. To stop it use `rollback --to big`.

## Use it with your app

See first [which of your calls repeat](#find-out-what-you-lose-every-month). When one repeats often start with a word model or add `groups` and `train` from [`examples/train.json`](https://github.com/ambujone/promptjit/blob/main/examples/train.json) to `my-config.json` and follow [the steps for frugl](#let-the-tiny-ai-take-over). The answers that promptjit kept until then count for the first training.

### Start with a word model

Does your prompt sort messages, such as tickets into a few labels? Then the first tiny AI needs no GPU, no frugl and no download. Put this line after the first `{` of `my-config.json` and start promptjit again:

```
"train": {},
```

After 300 different messages promptjit makes a word model from the answers of the big AI. It learns which words go with which label. That takes from a second to a minute in a process of its own, so your app does not wait. The answers of [old logs](#check-your-old-logs) count too.

- It has to pass the same test on new calls as every tiny AI. Then it answers the calls that it is sure of and the rest go to the big AI. The limit, the checks and the move back are the same.
- If it is not good enough yet the big AI goes on and promptjit tries again with twice the messages. A word model that serves stays until a new topic comes. To make a new one from all messages so far run `promptjit my-config.json train`. It then has to pass the test first and the big AI answers until it does.
- It fits short answers that come again and again. Each must come ten times on average. With 77 labels that is 770 messages. Prompts with free text or JSON answers never get one.
- It reads only words and pairs of words. A tiny AI that frugl trained understands more and takes more of the work. With a `base` model in `train` the word model comes first and the tiny AI from frugl takes its place once that is trained.
- A word model learns from the answers of the big model too. With `"train": {"learn_from": "own"}` it learns only from [your own records](#train-it-on-your-own-records).

In [one run on public data](https://github.com/ambujone/promptjit/blob/main/docs/results.md#test-of-the-word-model) with a limit of 5% word models answered 868 of 1,719 bank messages and 1,489 of 2,899 research papers after they took over. 2.2% and 2.7% of those differed from the big AI.

### Let the tiny AI take over

You need a Mac with Apple silicon or Linux with an NVIDIA GPU. The [recorded run](https://github.com/ambujone/promptjit/blob/main/docs/results.md#result-of-a-real-run) trained on Linux with an NVIDIA GPU and the one-time test of its models ran on a Mac. The steps below also ran from start to end on one of GitHub's Mac runners with a made-up big model: the small model was trained and in use after about 10 minutes and answered 191 of 200 calls after a restart. When a new kind of message came it handed the work back and trained again by itself. The same steps also ran on Ubuntu 24.04 with an NVIDIA T4, CUDA 13.0 and frugl 0.5.9, again with a made-up big model. The first training took 4 minutes and the second 5. Training used up to 4.3 GB of GPU memory and the small model answered 197 of 200 calls after a restart.

On Linux without an NVIDIA GPU or `nvcc` promptjit says so at the start and trains [a word model](#start-with-a-word-model) in place of frugl's.

1. Install frugl 0.5.8 or newer. Older versions do not give token probabilities. Without [Homebrew](https://brew.sh) you can [download it](https://ambujone.github.io/frugl/#install).

```
brew install ambujone/tap/frugl
```

It needs a C compiler. On a Mac run `xcode-select --install` if you have none. On Ubuntu or Debian run `sudo apt install build-essential`. Linux also needs NVIDIA's [CUDA toolkit](https://developer.nvidia.com/cuda-downloads). It is ready when `nvcc --version` prints a version. If the toolkit is installed and `nvcc` is not found run `export PATH="$PATH:/usr/local/cuda/bin"` first. NVIDIA's installer does not do that for you.

2. Download the base model (1.5 GB). promptjit can train Qwen3 models and was tested with this one.

```
mkdir -p ~/models/Qwen3-0.6B
for f in config.json generation_config.json tokenizer_config.json tokenizer.json model.safetensors; do
  curl -fL -o ~/models/Qwen3-0.6B/$f https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/$f
done
```

3. Get the example. This writes over a `my-config.json` that you have in this folder already.

```
curl -fsSL -o my-config.json https://raw.githubusercontent.com/ambujone/promptjit/main/examples/train.json
```

Open `my-config.json` and change these values:

| setting | your value |
|---|---|
| `base_url` and `model` | the address and the name of your big model, see the table below |
| `name` | any name for the work |
| `match` | some text from your system prompt |
| `small_system` | a short prompt for the small model. Delete the line to use your own system prompt |
| `frugl` | the full path of frugl if you downloaded it |

4. Set your key and start it.

```
export BIG_MODEL_API_KEY=...
promptjit my-config.json
```

5. Point your app at `http://127.0.0.1:8400/v1` and open the dashboard at http://127.0.0.1:8400.

Any API in OpenAI's chat format can be the big model, in the cloud or on your own server. It needs three settings:

| setting | meaning |
|---|---|
| `base_url` | the address before `/chat/completions`, for example `https://api.openai.com/v1` |
| `model` | the model for calls that name none |
| `key_env` | the environment variable with your key. With null the key that your app sends is passed on |

Check the terms of your AI provider before you train on its answers.

Add the price of your big model to see what promptjit saves. See [What it saves](#what-it-saves).

If you have a small model already start from [`examples/bank.json`](https://github.com/ambujone/promptjit/blob/main/examples/bank.json). Its `model` is the folder of your model and nothing is trained.

frugl uses the GPU of the Mac or the NVIDIA GPU. To choose yourself put `"--backend"` and `"metal"`, `"cuda"` or `"c"` (the processor alone) in `frugl_args` and in the `args` of `train`. On the GPU of a Mac training fits in half of the memory. Put `"--budget"` and a size such as `"12GiB"` in the `args` of `train` to change that.

### Use it with Claude

```
"big_model": {"base_url": "https://api.anthropic.com/v1", "model": "claude-opus-5-5", "key_env": "ANTHROPIC_API_KEY",
              "price": {"input": 4, "output": 20, "cache_read": 0.2, "cache_write": 5}}
```

Your app may use [Anthropic's client](#use-anthropics-client) or OpenAI's. Calls of both with the same system prompt and model teach one tiny AI. Calls that ask for a JSON schema do not mix, since the two clients write it in different ways.

These were the prices of Claude Opus 5.5 on 2026-12-21. Take the current ones from [Anthropic's page](https://platform.claude.com/docs/en/about-claude/pricing).

With OpenAI's client promptjit also turns on Claude's cache for you. Claude then reads the part of your prompt that repeats at a small part of the price. There is nothing to set and your app does not change. [In a live test](https://github.com/ambujone/promptjit/blob/main/docs/results.md#the-same-receipts-with-claudes-cache) 187 receipts cost $0.29 with 168 right. Claude Opus alone without the cache had cost $1.68 with 169 right.

OpenAI's format has no way to ask Claude for its cache. So promptjit sends such a call in Anthropic's own format and turns the answer back into OpenAI's format. It does this when all of these hold:

- The call has a system prompt that is long enough: 512 tokens for Claude Opus 5.5 and up to 4,096 for some older models.
- Calls with the same system prompt come often enough. The cache lives 5 minutes after the last use and writing to it costs a quarter more. The calls before it have to show that this pays, so the first call is never cached. A date or a name in the system prompt makes it a new prompt each time it changes.
- The call sets `max_tokens` and is plain text. Calls with tools, images, `thinking`, several parts in one system message or a cache mark of your own go out as your app sent them. Private calls do too.

If a call does not work in Anthropic's own format promptjit sends it again as your app sent it. Both can cost money when Claude did answer the first. The headers with your rate limits have Anthropic's names on a cached call.

### Use Anthropic's client

Start your app like this. `app.py` stands for your app:

```
ANTHROPIC_BASE_URL=http://127.0.0.1:8400 ANTHROPIC_API_KEY=any python3 app.py
```

Your app gets a tiny AI for its easy calls and its code stays as it is. The address has no `/v1` at the end. In code it is `Anthropic(base_url="http://127.0.0.1:8400")`. Do not `export` the address in a terminal where you use Claude Code. It reads the same name and would send its own calls through promptjit.

- **Every call to `/v1/messages` counts** toward `spend_per_day`. Calls with a system prompt that ask for text are logged and a tiny AI learns from them.
- **Easy calls come back as the same message or stream** that the client knows. The `model` starts with `promptjit/` and the `stop_reason` is `end_turn`.
- **Claude gets each call as your app sent it**, also when promptjit checks the tiny AI. Your cache marks and your beta headers go with it. Only [`plain_marks`](#keep-a-strangers-text-from-posing-as-a-system-message) changes a call.
- **Errors have Anthropic's shape**, so your `except` lines go on working. When the money of the day is spent the client raises at once.

Claude always answers a call with tools, images, documents, `thinking`, `stop_sequences`, `max_tokens` of 0 or a setting that promptjit does not know. These calls count but are not logged. The same holds for a conversation that sends thinking blocks back. Send only the text of the earlier answers and a tiny AI can take it. `thinking` that is `disabled` is no problem.

Token counts go to Claude too. promptjit does not count them. Send batches to Claude directly: their results come from Claude's own address, where a [team key](#share-it-with-a-team) does not work, and promptjit cannot delete a batch.

`base_url` of `big_model` has to be an API that knows `/messages`, such as Claude or OpenRouter.

### Use it with OpenRouter

[OpenRouter](https://openrouter.ai) can be the big model:

```
"big_model": {"base_url": "https://openrouter.ai/api/v1", "model": "openai/gpt-4o-mini", "key_env": "OPENROUTER_API_KEY"}
```

`model` is the id of a model on OpenRouter. OpenRouter puts the cost of each call in its reply. promptjit uses that cost for the savings and needs no `price`. With your own provider key (BYOK) OpenRouter's fee and the provider's cost are added. A few calls to a free model went through on 2026-12-21.

### Use it with Nexus

Nexus Auto on the Fireworks API:

```
"big_model": {"base_url": "https://api.fireworks.ai/inference/v1", "model": "auto", "key_env": "FIREWORKS_API_KEY",
              "headers": {"x-nexus-providers": "fireworks"}}
```

[`examples/nexus.json`](https://github.com/ambujone/promptjit/blob/main/examples/nexus.json) is a full config with no `train` part. Your app must send `auto` or no model. Leave room for thinking in `max_tokens`.

`headers` sends fixed headers with every call to the big model and its checks. They win over the app's same header. Do not put a key in `headers`. The `x-nexus-providers` header keeps Auto on open models. `/status` shows which models answered.

Auto has no `price`. Savings need one to show money. The example has no training.

### Keep a stranger's text from posing as a system message

Do you run your own AI server, such as Ollama? A line in an email or a receipt can hold the marks that start a system message, and some servers read them as real. See if yours does. It takes under a minute:

```
promptjit server-check http://127.0.0.1:11434/v1 qwen3:0.6b
```

Turn this on and your server gets them as plain text:

```
"big_model": {"base_url": "http://127.0.0.1:11434/v1", "model": "qwen3:0.6b", "key_env": "", "plain_marks": true}
```

`<|im_end|>` becomes `< |im_end|>` in every message that is not a reply of the AI, also in the results of tools. It works for chat calls, for Anthropic's client and for the Responses API. A text can still ask the AI for something else in plain words and the AI may follow it.

### Use it with LiteLLM

If your app calls a [LiteLLM](https://github.com/BerriAI/litellm) proxy you change only its `config.yaml`. Give the model a first route through promptjit and keep the direct one as the second:

```yaml
model_list:
  - model_name: gpt-4o-mini
    litellm_params:
      model: openai/gpt-4o-mini
      api_base: http://127.0.0.1:8400/v1
      api_key: os.environ/OPENAI_API_KEY
      order: 1
  - model_name: gpt-4o-mini
    litellm_params:
      model: openai/gpt-4o-mini
      api_key: os.environ/OPENAI_API_KEY
      order: 2
```

In the promptjit config set `"key_env": null`. promptjit then passes on the key that LiteLLM sends. With [team keys](#share-it-with-a-team) `api_key` of the first route must be a team key and `key_env` stays set. When promptjit is down LiteLLM sends the calls on the second route as before. [integrations/litellm](https://github.com/ambujone/promptjit/tree/main/integrations/litellm) has the details and a callback that takes the moved calls out of LiteLLM's spend.

## Share it with a team

This part sets up the keys. [Run promptjit for your team](https://github.com/ambujone/promptjit/blob/main/docs/production.md) has the rest: what to put in front, backups, upgrades, what your app sees when something is down, alerts and the measured load.

By default promptjit listens on 127.0.0.1 and needs no key. To share one promptjit give each team its own key in a file:

```
# team key
search  pj-search-replace-with-a-long-random-key
support pj-support-replace-with-a-long-random-key
ops     pj-ops-replace-with-a-long-random-key admin
```

Only a team with the word `admin` after its key may start a training, approve a model or roll one back. Without that word anywhere in the file every team may.

A key needs at least 16 characters. This prints a good one: `python3 -c "import secrets; print(secrets.token_urlsafe(24))"`. The file can also be JSON: `{"search": "pj-...", "ops": {"key": "pj-...", "admin": true}}`. promptjit keeps only a hash of each key. Add the file and the limits to the config:

```
"team_keys": "teams.txt",
"calls_per_minute": 600,
"spend_per_day": 50
```

`spend_per_day` needs the price of your big model. Add it to `big_model` in dollars for one million tokens, such as `"price": {"input": 2.5, "output": 10}`. Or leave `spend_per_day` out.

Then set the key of the big model and start promptjit on all addresses:

```
export BIG_MODEL_API_KEY=...
promptjit my-config.json --host 0.0.0.0
```

- Each app sends its team key as its API key, as `Authorization: Bearer KEY` or as `X-Api-Key: KEY`. Every route needs it: calls, `/status`, `/history`, `/metrics`, `/models`, `/train`, `/approve` and `/rollback`. Only two open without one: the dashboard page, which asks for a key, and `/healthz`, which shows no data. The commands `train`, `approve`, `rollback` and `models` take the key from `PROMPTJIT_KEY`.
- With team keys the big model needs its own key in `key_env` or `key_file`. A team key never goes on to the big model.
- The log notes the team of each call.
- Another team that asks for `/train`, `/approve` or `/rollback` gets error 403 with the code `admin_key_required`. The [audit log](#audit-log) notes who asked and who did it. Every team can still read the numbers of all teams.
- `calls_per_minute` is the most calls that one team may send in any minute. More get error 429 with `Retry-After`. Without team keys it counts all calls together.
- `spend_per_day` is the most dollars for the big model in one day (UTC). It needs the `price` of the big model for calls whose API reports no cost. Once it is reached a small model that serves still answers the calls that it is sure of. Every other call gets error 429 with the code `daily_spend_limit` until midnight UTC. Anthropic's client gets a `rate_limit_error`. Chat calls and their checks count toward it. Those that promptjit does not log, such as private calls and calls with tools, count until promptjit restarts. Other calls to the big model are not counted but stop too. While the big model works on a call the price of its prompt is held, so calls at the same time stop at the limit too. Their answers can pass it by a little.
- promptjit refuses `--host` beyond this computer without team keys. Add `--no-auth` only if anyone who reaches it may spend your big model.
- promptjit speaks plain HTTP. Put a server with TLS in front of it, such as [Caddy](https://caddyserver.com) with this Caddyfile:

```
promptjit.example.com {
    reverse_proxy 127.0.0.1:8400
}
```

With nginx it is `proxy_pass http://127.0.0.1:8400;` in a `location /` block of a server with TLS. Behind such a server promptjit can stay on 127.0.0.1 with team keys. nginx needs [a few more lines](https://github.com/ambujone/promptjit/blob/main/docs/production.md#what-to-put-in-front) for streamed and slow answers.

## Run it in Docker

You get the proxy, the dashboard and [word models](#start-with-a-word-model) that sort messages on your processor. Each release is published for amd64 and arm64 as `ghcr.io/ambujone/promptjit`, with its version such as `:0.4.0` and as `:latest`.

1. Make a folder with the config and a key for your app. `base_url` and `model` are the address and the name of the big AI that you use now:

```
mkdir -p config
cat > config/config.json <<'END'
{
  "train": {},
  "port": 8400,
  "team_keys": "teams.txt",
  "big_model": {"base_url": "https://openrouter.ai/api/v1", "model": "openai/gpt-4o-mini", "key_env": "BIG_MODEL_API_KEY"}
}
END
APP_KEY=pj-$(openssl rand -hex 24)
echo "my-app $APP_KEY" > config/teams.txt
echo "The key of your app: $APP_KEY"
```

2. Let only the container and you read the files, set the key of your big AI and start it. On Linux the files must belong to the user of the container. On a Mac they stay yours:

```
chmod 700 config && chmod 600 config/*
[ "$(uname)" = Darwin ] || sudo chown -R 10001 config
export BIG_MODEL_API_KEY=...
docker run -d --name promptjit --restart unless-stopped -p 127.0.0.1:8400:8400 \
  -v "$PWD/config:/config:ro" \
  -v promptjit-state:/home/promptjit/.promptjit \
  -e BIG_MODEL_API_KEY \
  ghcr.io/ambujone/promptjit
```

3. Send a first call:

```
curl http://127.0.0.1:8400/v1/chat/completions -H "Authorization: Bearer $APP_KEY" -H "Content-Type: application/json" -d '{"messages": [
  {"role": "system", "content": "Sort the message into card, refund or delivery."},
  {"role": "user", "content": "I lost my card"}]}'
```

4. Open http://127.0.0.1:8400 and put in the key of your app. In your app the address is `http://127.0.0.1:8400/v1` and the API key is the key of your app.

- The container listens on all its addresses, so it starts only with [team keys](#share-it-with-a-team). It runs as user 10001 and not as root.
- Only this computer reaches it. For other computers put a server with TLS in front as in [Share it with a team](#share-it-with-a-team).
- The volume `promptjit-state` keeps the log and the word models when the container is replaced. Docker starts promptjit again after a crash or a restart of the computer.
- `docker logs promptjit` shows what it says. Docker also asks `/healthz` every 30 seconds.
- A big AI on this computer has the address `http://host.docker.internal:PORT/v1`. On Linux add `--add-host host.docker.internal:host-gateway` to `docker run`.
- On Linux the files in `config` belong to the user of the container after step 2. Change them with `sudo`. Then run `docker restart promptjit`.
- Is the key of your big AI missing or wrong? Run `docker stop promptjit`, `docker rm promptjit` and then the `export` and the `docker run` of step 2 again. A restart does not take a new key. The volume keeps the log.
- Commands run inside it, for example `docker exec -e PROMPTJIT_KEY="$APP_KEY" promptjit python3 -m promptjit /config/config.json models`.
- Keep the port 8400. Leave out the `base` of `train` and the `model` of each group, because those need frugl.
- Take the `train` line out and the big AI answers every call. The dashboard then shows which prompts repeat.

The same image checks old logs with no network:

```
docker run --rm --network none -u "$(id -u)" -v "$PWD:/logs:ro" ghcr.io/ambujone/promptjit check /logs/calls.jsonl
```

To build the image yourself get this repo and write `promptjit` where the commands above say `ghcr.io/ambujone/promptjit`:

```
git clone https://github.com/ambujone/promptjit
cd promptjit
docker build -t promptjit .
```

A tiny AI that frugl trains [understands more](#let-the-tiny-ai-take-over). promptjit starts frugl itself, so frugl has to be where promptjit runs. Run promptjit on the host as in [Use it with your app](#use-it-with-your-app). Or build an image of your own with promptjit, frugl, a C compiler and the `ps` command. For an NVIDIA GPU start from an image with the CUDA toolkit because frugl needs `nvcc`. Run it with `--gpus all`. That needs NVIDIA's Container Toolkit on the host.

To run promptjit with no internet see [the offline guide](https://github.com/ambujone/promptjit/blob/main/docs/offline.md).

## How it trains

If the answers of a prompt are labels a [word model](#start-with-a-word-model) comes first. This part is about the training with frugl, which a word model does not hold up.

The training starts by itself when a group is hot, no model or only a word model may try and the big model has answered `after` separate messages (2,000). Messages from `import` count too. With [`"learn_from": "own"`](#keep-the-big-ais-answers-out-of-the-training) your own records alone count. You can also start it with 300 or more:

```
promptjit my-config.json train "bank messages"
```

The command talks to the promptjit that is running. These are the steps:

1. It takes the logged calls with the big model's answers and the imported ones. With `"learn_from": "own"` it takes your own records and nothing else. Answers that fail your check are left out.
2. It holds out every other one of the latest 300 new messages. A word model with 1,510 imported messages or more holds out a tenth as many as were imported, up to 400. Imported calls count as older than the live ones. Near-identical copies of a message stay on one side.
3. frugl trains on the rest for three rounds (LoRA with rank 16). The longest 1% of the calls are left out because they make every step slower.
4. The new model goes to a new folder in `~/.promptjit/models`. It answers the held-out messages and these pick the threshold. With more than 150 of them a stricter threshold comes first, so the trial is shorter. If none is strict enough the usual one is tried. If no threshold fits the model is refused and nothing changes.
5. The new model starts next to the old one and takes its place. The old server stops after the calls that it is answering. Then the shadow phase tests the new model on new messages.

One training runs at a time and the app is served meanwhile. After a move back the next training starts with 500 new messages (`again_after`). After a refused model it waits for twice as many messages as before. After an error it shows the reason on the dashboard and waits for your command. If you stop promptjit in the middle the training starts from zero next time.

`small_system` is a shorter system prompt for the small model, in training and later. A long list of rules makes each step slower and the small model learns the task from the answers. Without it the small model gets the same text as the big one.

Old model folders stay on the disk. Delete them when you do not need them. If you delete the one in use promptjit goes back to `model` from the config at the next start. A [rollback](#control-which-model-serves) needs the folder of the model that it goes back to.

## Control which model serves

By default a small model that passes its trial starts to serve at once. To decide yourself start promptjit like this:

```
promptjit my-config.json --approve manual
```

Or put `"approve": "manual"` in the config. A model that passes its trial then waits and the big model answers. It keeps waiting after a restart in the default mode. Start it with:

```
promptjit my-config.json approve "bank messages"
```

To go back to the model that served before:

```
promptjit my-config.json rollback "bank messages"
```

It serves at once with the threshold from its own trial and the live checks go on as before. `--to 2` goes back to version 2 and `--to big` sends all calls to the big model. After a move to the big model the next model waits for `approve` even without `--approve manual`. If the check, the limit or `small_system` changed since the model served it must pass a new trial first. A training that is running goes on and its model then takes the place of the one that serves and starts its own trial.

Each model gets a version number and old models stay on the disk. This lists them:

```
promptjit my-config.json models
```

Each version has a report as JSON and as a short model card in Markdown. A trained model has `report.json` and `report.md` in its folder. A model from the config has them in `~/.promptjit/reports`. The report holds:

- for a trained model how many examples it got, how many of them were imported or your own records, the SHA-256 of the training set and how many held-out messages differ from the known answer
- the trial: the calls it was sure about, the wrong ones, the error rate and its upper bound at 98.75% confidence next to your limit
- when it was approved, when it started and stopped serving, why it stopped and the checked error at that point

If a report cannot be written promptjit prints why and tries again at the next change of the group.

These commands talk to the promptjit that runs. `POST /approve` with `{"group": "name or id"}` does the same as the command. `POST /rollback` also takes `"to"` with a version number or `"big"`. `GET /models` lists the versions. With [team keys](#share-it-with-a-team) all three need a key. If a team is marked `admin` only its key can approve or roll back. A [private](#what-promptjit-keeps) group is never approved or rolled back and gets an error instead.

### Audit log

`~/.promptjit/audit.jsonl` gets one line for each approval, rollback, training started by hand, trained model, change of phase and [delete](#what-promptjit-keeps). At the start it also gets a line if the settings changed. An approval, a rollback and a training started by hand name the team whose key was used. A team that asked for one and is not an [admin](#share-it-with-a-team) gets a line with the event `refused`. A settings line holds the settings that decide which model serves, who may call and which teams are admins but never a key. The texts in it are [redacted](#what-promptjit-keeps), so a change inside a redacted value gets no line. Each line holds the SHA-256 of the line before it. This checks the chain:

```
promptjit my-config.json audit verify
```

It names each line that does not follow the one before it. The line before was changed or lines were removed or added there. It also prints the hash of the last line. Keep that hash on another system and give it to a later check:

```
promptjit my-config.json audit verify HASH
```

Without such a hash the chain cannot show that the last line was changed or that lines at the end were removed. Someone who can write the file can also write a whole new chain. Send the lines to a SIEM or another system if you need proof.

If the line of an approval, a rollback, a training started by hand or a delete cannot be written the command fails and nothing changes. A call never waits for the audit log. If the line of an automatic change cannot be written promptjit prints why and writes it once it can. The line keeps the time of the change.

## How it decides

**Group.** Calls with the same system prompt, model and answer format are one group. Numbers and English dates in the prompt may differ, such as `Thursday, December 24, 2026, 3:45 PM`. So a prompt that says what day it is keeps its tiny AI the next day. A group is hot after 50 calls. Keep names and documents out of the system prompt and in the user message. Else each one makes a new group and none gets hot.

**Guard.** Every local answer must pass your check. It can be a list of allowed answers, a JSON schema or a Python function:

```
"check": {"allowed": ["card_lost", "refund"]}
"check": {"schema": {"type": "object", "required": ["kind"], "properties": {"kind": {"type": "string"}}}}
"check": {"python": "checks.py"}
```

The Python file may define `check(messages, answer)` and `same(messages, small, big)`. The schema check knows `type`, `enum`, `required`, `properties`, `additionalProperties` and `items`. It stops at the start if the schema uses anything else. Without a check the answer must have a shape that the big model has used, such as the same JSON keys.

**What counts as wrong.** An answer is wrong when it differs from the big model's answer. Your `same` function can decide that instead. The big model can be wrong too. This number does not tell you how often the small model is right. Set `limit` to about twice the share of calls on which your big model errs by chance. With a limit of that share itself [no small model passed in our test](https://github.com/ambujone/promptjit/blob/main/docs/results.md#when-the-big-ai-is-wrong-too).

**Shadow phase.** The app still gets the big model's answers and the small model answers next to it.

- The tokens' probabilities say how sure the small model is. 150 messages pick a threshold for that. Calls below it stay with the big model. A model that promptjit trained has its threshold from the held-out messages and skips this step.
- New messages then test the threshold after 150, 300, 600 and 1,200 of them. The small model takes over when the upper bound of its error is under the limit. The 5% risk of a wrong takeover is split over the four tests. Each new model gets its own 5%.
- Near-identical messages count once. They match after removing case, numbers, names and punctuation. Messages from the training, the held-out ones and imported ones are no proof when they come again.

**Live phase.** The small model answers the calls it is sure about. A random 10% of them also go to the big model to compare. It is 3% once these checks prove that the error is under your limit, so a good tiny AI costs you less over time. From the 300th call on these 3% are spread evenly, with 17 to 50 answers of the small model from one check to the next. The big model answers the unsure calls anyway, so from then on they are compared too and that costs nothing. 150 of them show how many usually differ. When more differ later the next 5 answers of the small model are checked. All calls move back when one of these happens:

- Too many calls are unsure. This is a running score and needs no checks. It can also happen by chance, so this one is a pause first: the big model answers all calls and the small one answers 150 new messages next to it, or 600 calls when they repeat. It goes on if it is about as sure as in its trial and its error is under the limit. Else the calls stay with the big model. A call that your app repeats because the big model failed counts once.
- Too many answers are ones that the small model never gave in its trial. A new kind of message often gets them. This is a second running score. It counts only short answers such as labels and is off for free text.
- Too many of the last 20 checks are wrong: 5 for a limit of 5% and 7 for 10%. After one wrong check the next 5 local answers are checked too and after two close together the next 20.
- The checked error is over the limit. This is looked at every 100 checks.

**When the small model is busy.** frugl answers one call at a time and the others wait in line. A call waits as long as the small model would still answer before the big model usually does. That is the median time of the big model's last 20 answers in the group. Else the big model answers it at once. A call with no other call before it always goes to the small model. In the shadow phase the same rule decides which calls the small model answers next to the big one.

For work with no hurry such as jobs at night put `"no_hurry": true` in the group. Then every call waits for the small model.

### Keep the rare cases with the big AI

Does a missed rare case do harm, such as one fraud in 200 messages? Put `"keep_rare": true` in the group of that prompt and far fewer of them get lost:

```
"groups": [{"match": "Sort the payment", "keep_rare": true}]
```

promptjit finds the rare answers by itself. An answer is rare when it comes less than half as often as it would if all came equally often. The big AI then gets each call that looks like one, also when the tiny AI would call it a common one. In [our test on seven public jobs](https://github.com/ambujone/promptjit/blob/main/docs/results.md#with-keep_rare) the tiny AI lost 53% of the spam without it and 1.2% with it when one message in 100 was spam. On five jobs at most 1.6% of the rare messages were lost. On toxic comments it was 3.1% and on tweets with hate 6.4%.

The dashboard and `/status` say what it found, such as `fraud: 70 seen, 8 missed, so calls that look like one stay with the big AI. A few can still slip through.` Each message counts there as seen by a tiny AI that had not learned from it. "Missed" also counts guesses that it was not sure of.

- It costs savings. The tiny AI took from 9% to 140% of the calls that it takes without it. It took the least where rare messages look like common ones, such as hate in tweets.
- It is no promise. If not one case may be lost use `"private": true` and the big AI answers every call. With fewer than 39 cases of a kind promptjit is more careful and says that it saw too few.
- A kind that never came before the training is unknown to it.
- It works with [word models](#start-with-a-word-model). frugl trains no tiny AI for such a group.
- The training takes longer, because five more word models learn to count the misses. It may take up to 30 minutes in place of 10.
- For a word model that serves already run `promptjit my-config.json train` after the change. Until the new one has passed its test the big AI answers every call.

A model that was moved back or refused does not try again. With a `train` part promptjit trains a new one. Without `train` put a new model in the folder and restart promptjit.

The limit holds on average over checked calls and not for each answer.

## What it saves

The dashboard shows an estimate of the money that promptjit saves. It takes the cost of each call from the big model's API when the API reports it, as [OpenRouter](#use-it-with-openrouter) does. For other APIs set the price of your big model. Without a price or a cost the dashboard shows the calls and tokens only. There are no default prices.

```
"big_model": {"base_url": "...", "model": "...", "key_env": "...", "price": {"input": 2.5, "output": 10}},
"local_cost_per_hour": 0.4
```

`price` is in dollars for one million tokens. One price applies to all calls. Add `cache_read` if your provider takes less for the part of a prompt that it reads from its cache and `cache_write` if it takes more to write it. Without them those tokens count at the price of `input`. `local_cost_per_hour` is what an hour of the small model costs you, such as the rent of a GPU or the power of your computer. Without it your machine counts as free and the dashboard says so.

This is how it counts:

- promptjit logs the tokens of every call from the model's `usage`. A stream has them when your app asks for them with `stream_options` or when it is a cached call to [Claude](#use-it-with-claude). Else they are counted from the text at about four characters for each token and marked as guessed.
- A call costs what its API reported. Other calls cost their tokens at your price. Without a price they cost as much as an average call with a reported cost.
- A local answer saves what an average call of the same prompt cost at the big model.
- "Saved by the tiny AI" and "Saved by caching" are two numbers and are never added up. If the big model would have read a part of the prompt from its cache then a local answer saves only the lower price of that part. So nothing is counted twice.
- The checks of local answers go to the big model. They count as spending and not as savings.
- Your machine costs its price for each hour that the small model answered calls, answered next to the big model in the trial or trained. Hours without calls are not counted. If you rent a GPU for promptjit alone you pay for those hours too.
- The cost of 1,000 calls now counts the calls since the last change of phase, after 100 of them. A training is paid once and is left out of it.
- The pay back is the number of calls at the current rate until the savings cover all costs so far.

If it saves nothing or loses money the dashboard says so. Every number is an estimate.

### Send one page to others

This makes one page on the last 30 days for somebody who has never heard of promptjit:

```
promptjit my-config.json report
```

It writes `report.html`. Open it in a browser, print it or send it. To choose the name add it, for example `report march.html`. It needs no server and loads nothing. It works while promptjit runs. It shows:

- the money that the tiny AI saved and the share of the calls that it took
- how many of its checked answers differed from the big AI, next to your limit
- what it could take next, from a quick try on your answers of the last 30 days

The savings are those of these 30 days. Set the list price of your big AI in `price` to see dollars. The page shows that price. If you set `local_cost_per_hour` the page takes off your computer and all trainings so far.

Calls with tools or images, private calls and calls without a fixed prompt are not counted. The page holds no prompt, no answer and no key. It does not name your big AI. It holds the names of your `groups`. A prompt without a name is called "Prompt 1". In Docker this puts it into your folder:

```
docker exec promptjit python3 -m promptjit /config/config.json report /tmp/report.html
docker cp promptjit:/tmp/report.html .
```

## What promptjit keeps

promptjit keeps the calls of each group in `~/.promptjit/calls.db` to train the small model and to show the numbers. The text of the calls and the models stay until you delete them. `--keep-days` and `delete --person` below are optional and off until you use them. Only your user can read the file. Your API key is never written there.

**Redaction.** Before a call is written promptjit replaces these with placeholders such as `[EMAIL_1]`. This is on by default.

| found | not found |
|---|---|
| email addresses | addresses with letters such as ä in the domain |
| phone numbers: 9 to 15 digits in one piece or split by spaces, hyphens or brackets | shorter numbers and numbers split by dots or slashes |
| card numbers with a right check digit in the groups that cards use | card numbers with a typing error or in other groups |
| IBANs in capitals with a right check number | IBANs in small letters |

It looks for patterns and does not understand the text. Names, street addresses, birth dates and passwords stay unless you add a pattern for them. It can miss a value that is written in an unusual way. Other long numbers such as an order number of 10 digits are taken for phone numbers and replaced too.

Dates and times such as `2026-12-18 14:46:23`, `18-12-2026 14:30` or `18 Dec 2026` stay. A phone number next to a date is still found. When it starts or ends with digits that look like a part of the date a few of its digits can stay.

Only text is redacted. A number in the request that is not text stays, such as a `user_id` of 5551234567 without quotes in `metadata`.

**The big model still gets the original text.** Redaction is only for what promptjit keeps and for the small model.

The small model learns from the redacted calls. It also gets each new call redacted. So it sees the same kind of text that it learned from. When its answer holds a placeholder promptjit puts back the value from that call before your app gets it.

You can add your own patterns. Write a name in capitals and a regular expression on each line of a file:

```
# our customer numbers
ACCOUNT ACC-\d{9}
```

```
"redact": {"patterns": "redact.txt"}
```

`"redact": false` turns redaction off for new calls. `"built_in": false` next to `patterns` uses only your own patterns. `match` is looked for in the redacted system prompt.

An answer in JSON that holds such a long number without quotes is no longer JSON after the redaction. The default check still accepts it. A `schema` or your own Python check may not and then leaves it out of the training. If your answers are like that use only your own patterns.

Your own Python check sees the original text when your app calls and the redacted text when promptjit prepares a training.

**Private calls.** A call with the header `X-Promptjit-Private: 1` goes to the big model and promptjit keeps no text of it. The same holds for every call of a group with `"private": true`. They are never trained on. They count toward `spend_per_day` until promptjit restarts. `/status` shows their number since the start as `private_calls`. Calls that were logged before you made a group private stay until you delete them. `import` leaves out the calls of private groups. The header is not passed on to the big model.

**Old calls.** With `--keep-days 30` the text of calls older than 30 days is removed at the start and then once a day. Their counts, tokens, costs and team names stay. So the savings do not change. `"keep_days": 30` in the config does the same. Your imports are removed too, 30 days after the import. You can import your own records again but not the same old log.

```
promptjit my-config.json --keep-days 30
```

A tiny AI that promptjit trained goes with the oldest call that it learned from. The big AI answers until a new one has passed its trial. So that this does not happen each day a training uses only the calls of the last half of the days, here 15, and all imports. The new tiny AI then lasts at least 15 days, or until the imports in it are too old.

This costs savings. In [a simulation](https://github.com/ambujone/promptjit/blob/main/tests/measure_expiry.py) of a very easy prompt over 90 days with 30 days kept a tiny AI answered 93% of 400 calls a day and 65% of 100 calls a day after day 30. With 20 calls a day it was 16%, because a word model needs 300 separate messages from those 15 days. A training with frugl starts at 2,000. For a prompt with few calls keep more days or no expiry.

A model that your config names in `groups` or as `train.base` stays.

**Delete.** Stop promptjit first.

```
promptjit my-config.json delete --before 2026-12-01       # the text of the calls before that day
promptjit my-config.json delete --group "bank messages"   # all of one group, the models trained for it and their reports
promptjit my-config.json delete --person "Ada Lovelace"   # the text of all calls that hold this name
promptjit my-config.json delete --all                     # all calls, groups, trained models and reports
```

`--person` takes a name, a customer number or any other text. It says how many calls and imported records hold it and asks before it deletes. `--yes` deletes without the question. Upper and lower case count as the same. A part of a word counts too, so look at the number of calls first. A text of 1 or 2 characters is refused. It finds only what is written like this. Run it again for each other way to write the person, such as the last name alone. An email address or a phone number is not in the log because of the redaction, so search for the name. A tiny AI that may have learned from such a call is deleted too. The big AI answers until promptjit has trained a new one from the calls that are left. That takes 300 of them for a word model. What it does not reach is in [SECURITY.md](https://github.com/ambujone/promptjit/blob/main/SECURITY.md#remove-one-person).

`--group` and `--before` together remove the text of one group's calls before that day. A group is named as in the config or by its id from `/status`. Calls of today that are deleted with their counts, as with `--group` or `--all`, no longer count toward `spend_per_day`.

The [audit log](#audit-log) stays and gets a line for each `delete`, so its chain stays whole. It holds no messages or answers. It still names the ids of the deleted groups, the folders of their models and the redacted settings of that time. If you want that gone too delete `audit.jsonl` while promptjit is stopped. The next start begins a new chain. A model folder that you brought yourself also stays.

promptjit overwrites the removed text in the file. It empties the SQLite journal too. If another program reads the file at that time the journal can keep the text and promptjit says so. promptjit cannot remove copies in backups or disk snapshots.

These stay after `--before` or `--keep-days`:

- A short hash of the words of each message. It lets promptjit count near copies once. It could confirm a guess of what a short message said.
- The system prompt of each group after redaction. The first line of a user's message counts as part of it when it ends with a colon or when there is no system prompt. It is kept in this way only once the group is hot and ten different messages began with it or when a `match` of your config needs it.
- The names of the fields in the JSON answers of the big model after redaction. The default check compares them.
- The short answers that the small model gave in its trial and how often, after redaction. They show when a new kind of message comes.
- After `--before` the models that promptjit trained. `--keep-days` removes them as said above. A model keeps what it learned from calls that were removed later. The file of a [word model](#start-with-a-word-model) even lists the words and pairs of words that came in two or more messages, after redaction. `delete --group` and `delete --all` remove the models too. `delete --person` removes those that may have learned from the person.

During a training the calls that it uses are in `~/.promptjit/training`. promptjit removes that folder when the training ends.

## Status

The dashboard is at http://127.0.0.1:8400. `GET /status` returns the same state as JSON. Read it as often as you like. `GET /history` adds the points of the charts.

| field | meaning |
|---|---|
| `time`, `hot_after` | the time now and the calls that make a group hot |
| `refused` | what to check when the big model refused the last call with error 401 or 404, else null |
| `linked` | the `teams` whose apps go on from earlier answers by their id and a `note` on what that means, or null |
| `ungrouped_calls` | calls since the start that have no fixed prompt or need more than one plain text, such as tools, images or several answers. They always go to the big model |
| `changing_prompts` | `calls` whose system prompt is hardly ever used again and a `note` on what to change, or `null`. It shows when these are more than half of the calls |
| `private_calls` | calls since the start that were private. They always go to the big model and nothing else of them is kept |
| `local_servers` | for each model folder: `running` and the `last_line` that frugl printed, or that it is too old |
| `groups` | one entry for each prompt, the busiest at the top |
| `savings` | the estimate for all groups together, with the `price` and `local_cost_per_hour` from the config. See below |

Each group has:

| field | meaning |
|---|---|
| `id`, `name`, `model` | the name from the config or the start of the prompt. It is `no system prompt` when there is none and fewer than ten different messages began with the same line. The model folder or null |
| `model_kind` | `words` for a [word model](#start-with-a-word-model), `frugl` for one that frugl runs or null |
| `phase` | `cold` (few calls), `waiting` (hot but no model may try), `shadow`, `pending` (passed its trial and waits for `approve`) or `live` |
| `version` | the version of the model. See [Control which model serves](#control-which-model-serves) |
| `limit` | the error limit, such as 0.05 |
| `calls`, `local`, `big` | all calls, those the small model answered and the rest |
| `unsure_share` | share of calls the small model was not sure about. Null if there are none |
| `checked_error` | null, or `calls` compared, `separate` messages among them, `wrong`, the error `rate` and its upper 95% `bound` |
| `takeover_proof` | the same numbers at the moment it took over. Its bound is stricter than 95% |
| `shadow_progress` | in the shadow phase: the `step` (`pick` or `confirm`), `separate` messages so far, how many it `need`s and all `calls` |
| `wrong_means` | what counts as wrong for this group |
| `rare` | with `keep_rare` a sentence for each of up to three rare answers that a word model misses most. Else empty. See [Keep the rare cases](#keep-the-rare-cases-with-the-big-ai) |
| `training` | null without a `train` part. Else see the table below |
| `moves` | each change of phase with `time`, `call` number, `phase` and `reason` |
| `savings` | the estimate for this group. See below |

`training` has these fields. Those that do not apply yet are null:

| field | meaning |
|---|---|
| `state` | `collecting`, `queued`, `preparing`, `training`, `testing` (the held-out messages), `swapped in`, `refused`, `failed` or `stopped` |
| `answers`, `need` | separate messages that the big model answered (imported ones count) and how many start the next training. With `"learn_from": "own"` both count your own records. `need` is null while one runs and after an error |
| `learn_from` | `all` or `own` as in the config |
| `kind` | which training this is: `words` for a word model or `frugl` |
| `words_need` | how many separate messages start the next word model. Null while a training runs and while a word model may try or serves |
| `started`, `ended` | times of the last training |
| `examples`, `context` | calls it trains on and the tokens that each may have |
| `step`, `steps`, `loss` | progress. frugl reports it about 20 times |
| `seconds_left` | an estimate for the training step alone |
| `held_out` | `calls` asked and `wrong` answers among them, sure or not |
| `error` | why it failed or why no word model fits |

`POST /train` with `{"group": "name or id"}` does the same as the command.

`savings` has these fields. Each one is an estimate:

| field | meaning |
|---|---|
| `calls`, `moved` | all calls and those that the small model answered |
| `big_tokens` | the big model's `calls` with their `input` and `output` tokens, checks included. `cache_read` and `cache_write` are the input tokens that it read from its cache and wrote to it. Those of `guessed` calls were counted from the text. Not in the total |
| `api_costs` | the calls of the big model whose cost came from its API. Not in the total |
| `local_hours`, `training_hours` | the hours that the small model answered calls and trained |
| `money` | null when there is neither a price nor a cost from the API. Else the fields below, in dollars |
| `says` | the result in one sentence |

| `money` field | meaning |
|---|---|
| `big` | paid to the big model for its answers |
| `checks` | paid to the big model for checks of local answers |
| `avoided` | what the local answers would have cost at the big model with its cache |
| `machine` | the cost of your machine for answers and training |
| `saved` | what the small model saved: `avoided` minus `checks` and `machine`. Below 0 it lost money |
| `saved_by_caching` | what the cache of the big model took off `big` and `checks`. It is not part of `saved`. Null without `cache_read` in the price |
| `per_1000_before` | the cost of 1,000 calls with the big model alone |
| `per_1000_now` | the cost of 1,000 calls since call `now_since`, the last change of phase. Null before 100 of them |
| `calls_to_pay_back` | the calls at the current rate until `saved` reaches 0. It is 0 when it has and null when the current rate saves nothing |

The total has the first six fields of `money` only. The cost of 1,000 calls and the pay back belong to each group alone.

`rate` is the larger one of two: wrong calls out of all and wrong messages out of the separate ones. In the live phase the bound starts high because few answers are checked yet.

`GET /healthz` answers 200 when promptjit can write its folder and 503 with the problem when it cannot. `GET /metrics` gives these numbers in the text format of Prometheus:

| metric | meaning |
|---|---|
| `promptjit_calls_total` | logged calls by `route`: `small`, `big` or `fallback`. A fallback went to the big model in the live phase because the small model was unsure, failed the check or did not answer |
| `promptjit_ungrouped_calls_total` | `ungrouped_calls` of `/status` |
| `promptjit_big_model_errors_total` | logged calls that the big model answered with a status other than 200 or did not answer |
| `promptjit_small_model_seconds` | a histogram of the seconds that the small model took for each answer that it served |
| `promptjit_phase` | 1 for the `phase` of the group |
| `promptjit_error_limit` | the `limit` |
| `promptjit_checked_calls`, `promptjit_checked_error_rate`, `promptjit_checked_error_bound` | `calls`, `rate` and `bound` of `checked_error` |
| `promptjit_unsure_share` | `unsure_share` |
| `promptjit_moved_back_total` | how often all calls of the group went back to the big model. A [pause](#how-it-decides) counts only when it ends with that |
| `promptjit_paused_total` | how often the big model took over all calls to compare the small one again. See [How it decides](#how-it-decides) |
| `promptjit_training_state` | 1 for the `state` of the last training |
| `promptjit_big_model_tokens_total` | the big model's tokens by `kind`: `input` or `output` |
| `promptjit_big_model_cached_tokens_total` | the input tokens that the big model read from its cache or wrote to it by `kind`: `read` or `write` |
| `promptjit_big_model_spend_dollars` | `big` and `checks` of `money` by `kind`: `answers` or `checks` |
| `promptjit_spend_avoided_dollars`, `promptjit_machine_dollars`, `promptjit_saved_dollars` | `avoided`, `machine` and `saved` of `money` |
| `promptjit_saved_by_caching_dollars` | `saved_by_caching` of `money` |

The numbers of a group have the labels `group` (its id) and `name` (from the config). There is no prompt text in them. The calls are counted from the log and so include those from before a restart. The dollars are only there with a price or a cost from the API. With team keys Prometheus needs one of them as its bearer token. `/healthz` needs none.

## Try the rules without a model

```
python3 -m promptjit.replay ~/.promptjit/calls.db   # your own logged calls
python3 -m tests.measure                            # bad models on purpose and recorded answers of a real one, about ten minutes
python3 -m unittest                                 # the tests, about four minutes
python3 -m tests.make_site                          # the recorded results of the web page in docs/, after a change of the rules
```

The recorded answers come from a Qwen3-0.6B that was trained with frugl to sort bank messages. [What 200 random orders of them show](https://github.com/ambujone/promptjit/blob/main/docs/limits.md#replays-of-the-rules).

## Good to know

- The log in `~/.promptjit/calls.db` holds your prompts and answers after redaction. See [What promptjit keeps](#what-promptjit-keeps). Your API key is never sent to the small model.
- Without team keys every program on your computer can use promptjit. See [Share it with a team](#share-it-with-a-team).
- Does a missed rare case do harm, such as one fraud among a thousand payments? The limit counts all answers of a prompt together, so [a rare label can be wrong more often](https://github.com/ambujone/promptjit/blob/main/docs/results.md#errors-for-each-label). Put [`"keep_rare": true`](#keep-the-rare-cases-with-the-big-ai) in the group of that prompt. If not one may be missed put `"private": true` there and the big AI answers every call.

[All limits](https://github.com/ambujone/promptjit/blob/main/docs/limits.md) has the details for planning.

[SECURITY.md](https://github.com/ambujone/promptjit/blob/main/SECURITY.md) says what promptjit stores, what leaves your machine and what is up to you.

## Prior work

frugl is a programming language and compiler for training and running LLMs, by the same author. promptjit uses it to train and run the small model. The trained model behind the recorded answers and the alarm levels come from a test made on 2026-12-15, before this repository.

promptjit builds on a known idea: the calls that a small model is sure of go to the small model. These projects cover parts of it:

- [Mikan](https://github.com/mikan-research/mikan) trains from API logs, sends unsure calls to the API and watches for drift. It is the closest one.
- [taskdistill](https://github.com/B0yko/taskdistill) trains on your machine and keeps the sure calls local.
- AgentJIT tells a similar JIT story with a shadow phase, a 95% bound and a move back. It builds code and not a model.
- Experiential and Grad turn gateway traffic into small models.
- GuardedCascade routes calls inside an error limit.
- OpenPipe, Program-as-Weights (arXiv 2607.02512), llm-distiller and agentjit cover other parts.

The replay on the dashboard comes from [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets) (CC BY 4.0). The messages and answers are left out of `promptjit/demo.jsonl`.

The older recorded results come from [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets) (CC BY 4.0), the Qwen3-30B answers published by [Mikan](https://huggingface.co/datasets/mikan-research/banking77-distill) (CC BY 4.0) and [CLINC150](https://github.com/clinc/oos-eval) (CC BY 3.0). The messages are left out and 120 were translated to Spanish.

## Contributing

[CONTRIBUTING.md](https://github.com/ambujone/promptjit/blob/main/CONTRIBUTING.md) says how to run the tests and what a pull request needs. Questions go in [Discussions](https://github.com/ambujone/promptjit/discussions). Report security problems as [SECURITY.md](https://github.com/ambujone/promptjit/blob/main/SECURITY.md) says.

## License

[MIT](https://github.com/ambujone/promptjit/blob/main/LICENSE), the same as frugl.
