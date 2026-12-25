---
name: find-repeated-llm-calls
description: Reads logs of old LLM API calls on this computer and shows which prompts repeat, how many calls, tokens and dollars each one takes and which have enough answers to fine-tune a small model. Use when the user wants to lower LLM API costs, asks what their OpenAI, Anthropic, OpenRouter or LiteLLM calls are spent on, wants to replace repeated calls to a big model with a small model they own, or has a JSONL file of chat completions to look through.
license: MIT
compatibility: Needs Python 3.9 or newer and git. No GPU, no API key and no pip packages.
---

# Find repeated LLM calls

`promptjit check` groups old calls by their fixed prompt. It only reads the files you give it and it sends nothing anywhere.

## Before you run it

- Find out which log files the user means. Ask if it is not clear.
- Tell the user that you will see the output, which has the first 60 characters of each fixed prompt and sometimes a few of its answers. If they do not want that, give them the command to run themselves.
- Do not open the log files to look around. They can hold private messages and keys. If you need the format read the field names only.

## Run it

Use the promptjit folder if the user has one. If not, tell them that you will download it from GitHub into a temporary folder:

```
git clone --depth 1 https://github.com/ambujone/promptjit
```

Run this inside the promptjit folder with the full path of each log file:

```
python3 -m promptjit check /full/path/calls.jsonl | cat
```

Keep the `| cat`. In a terminal `check` also shows messages of customers and the pipe leaves them out. The user can run it without `| cat` to see them.

A call without a cost counts at the list price of OpenAI or Anthropic. If the result has no bill or the user pays another price, ask what their big model costs in dollars for one million tokens in and out. Never guess a price. Then run it again:

```
python3 -m promptjit check --price IN OUT /full/path/calls.jsonl | cat
```

## Formats it reads

One JSON object per line. A file that ends with `.gz` works too.

- OpenAI chat: `{"messages": [...], "response": {...}}`, `{"request": {...}, "response": {...}}` or `messages` that end with the assistant's answer
- the same with requests and replies of the Claude API or of OpenAI's Responses API
- a batch of OpenAI or Anthropic: give the file of requests and the file of results together
- LiteLLM: the standard logging payload
- Langfuse: an export of the observations as JSONL, JSON or CSV
- LangSmith: the file that `langsmith run export calls.jsonl --project NAME --run-type llm --full` writes
- OpenTelemetry: the file of a collector with spans or events that hold the messages
- Helicone: the file that `npx @helicone/export --include-body` writes

If most lines could not be read, the log has another format. Offer to write a small script that turns each call into one line like this in a temporary folder:

```json
{"model": "name", "messages": [{"role": "system", "content": "the fixed prompt"}, {"role": "user", "content": "the message"}], "response": {"choices": [{"message": {"role": "assistant", "content": "the answer"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 60, "completion_tokens": 4}}}
```

- Show the user the script before you run it and never change the original file.
- Keep the system prompt of each call as it was, because calls are grouped by it.
- Write `"finish_reason": "stop"` only for an answer that ended by itself. Any other answer counts as cut off.
- Leave `usage` out if the log has no token counts.
- Keep `tools` and images if a call has them, so that it is counted as one for the big model.

## Read the result

| column | meaning |
|---|---|
| calls | all calls with this prompt |
| messages | separate messages. Near copies count once |
| can train | `yes`: 2,000 or more separate messages with an answer. `by hand`: 300 to 1,999. `not yet`: fewer. With `"train": {}` in the config a word model starts to train by itself at 300 |

"Only the big model can answer" counts the calls that use tools or images or have no fixed prompt. promptjit leaves those with the big model.

## Tell the user

1. Which prompts repeat most and their share of the calls. Add the spend if the output has it. Call it an estimate if it comes from a list price or from `--price`.
2. Which of them have enough answers to train and which do not.
3. The result at the end: the calls, the share that a tiny AI could take, the bill now and then, the price that it used and the lines below it with what is not in it. If they ask for `--price` or `--days` ask the user for the numbers and never guess. The 2.50, 10 and 30 in that command are only examples.
4. The limits: the spend in the table is what these calls cost and not what the user would save. The forecast under "How much of it could a tiny AI take?" was tried on old answers with a simple word model. Give its share and its error together and call it a forecast. If a line says that it got many calls with one answer wrong, say so first. "cannot tell" is no bad news: it means that the answers are not short labels. Only a trial on new calls is proof.

If nothing repeats or no prompt has enough answers, say so plainly and stop there. If a prompt has far more calls than separate messages, the same messages come again and again. Say that a cache of answers may help more than a small model. First look for a line about calls with no whole answer, because those are not in the messages column.

## If the user wants to go on

Stop here unless they ask for more. For short answers that repeat, such as labels, promptjit trains a word model on any computer with no GPU. Other answers need frugl and a Mac with Apple silicon or Linux with an NVIDIA GPU. Some providers do not allow training on their answers, so the user has to check the terms of their big model first. Then follow "Use it with your app" in the promptjit README.
