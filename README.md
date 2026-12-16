# promptjit

A JIT compiler for LLM calls that runs on your own computer.

Most apps with an AI feature send the same few prompts thousands of times. promptjit is a local proxy that watches for them. Your app changes its base URL and nothing else. Every call starts at the big model. When a prompt repeats, a small model of your own is tried next to it. The small model takes over while its checked error stays inside a limit that you set. When your inputs change the calls move back to the big model by themselves.

It works like a JIT in Java or JavaScript. The big model is the interpreter. The small model is the compiled code. A guard checks each local answer and a failed guard sends the call back to the big model.

It uses the Python standard library and [frugl](https://github.com/ambujone/frugl). There is nothing to install with pip.

**State of the project:** the proxy, the error limit and the move back work. promptjit does not train the small model yet. You give it a model folder.

## Run it

You need Python 3.9 or newer, a Mac and a `frugl` built from its main branch. The token probabilities that promptjit needs came after frugl 0.5.7. Linux is not tested yet.

1. Copy `examples/bank.json` and fill in your own values. `big_model` is the API that your app uses now. `match` is some text from your system prompt. `model` is the folder of your small model.
2. Set your key and start it:

```
export BIG_MODEL_API_KEY=...
python3 -m promptjit my-config.json
```

3. Point your app at `http://127.0.0.1:8400/v1`.

Any API in OpenAI's chat format can be the big model, in the cloud or on your own server. It needs three settings:

| setting | meaning |
|---|---|
| `base_url` | the address before `/chat/completions`, for example `https://api.openai.com/v1` or `https://api.fireworks.ai/inference/v1` |
| `model` | the model for calls that name none |
| `key_env` | the environment variable with your key. With null the key that your app sends is passed on |

Without a `groups` entry promptjit passes calls on, logs them and shows which prompts repeat.

## How it decides

**Group.** Calls with the same system prompt, model and answer format are one group. Numbers in the prompt may differ. A group is hot after 50 calls.

**Guard.** Every local answer must pass your check. It can be a list of allowed answers, a JSON schema or a Python function:

```
"check": {"allowed": ["card_lost", "refund"]}
"check": {"schema": {"type": "object", "required": ["kind"], "properties": {"kind": {"type": "string"}}}}
"check": {"python": "checks.py"}
```

The Python file may define `check(messages, answer)` and `same(messages, small, big)`. The schema check knows `type`, `enum`, `required`, `properties`, `additionalProperties` and `items`. It stops at the start if the schema uses anything else. Without a check the answer must have a shape that the big model has used, such as the same JSON keys.

**What counts as wrong.** An answer is wrong when it differs from the big model's answer. Your `same` function can decide that instead. The big model can be wrong too. This number does not tell you how often the small model is right.

**Shadow phase.** The app still gets the big model's answers and the small model answers next to it.

- The tokens' probabilities say how sure the small model is. 150 messages pick a threshold for that. Calls below it stay with the big model.
- New messages then test the threshold after 150, 300, 600 and 1,200 of them. The small model takes over when the upper bound of its error is under the limit. The 5% risk of a wrong takeover is split over the four tests.
- Near-identical messages count once. They match after removing case, numbers, names and punctuation.

**Live phase.** The small model answers the calls it is sure about. A random 10% of them also go to the big model to compare. All calls move back when one of these happens:

- Too many calls are unsure. This is a running score and needs no checks.
- 5 of the last 20 checks are wrong. After one wrong check the next 20 local answers are checked too.
- The checked error is over the limit. This is looked at every 100 checks.

A model that was moved back or refused does not try again. Put a new model in the folder and restart promptjit.

The limit holds on average over checked calls and not for each answer.

## Status

`GET /status` returns JSON. Read it as often as you like.

| field | meaning |
|---|---|
| `time`, `hot_after` | the time now and the calls that make a group hot |
| `ungrouped_calls` | calls since the start that have no fixed prompt or need tools, images or several answers. They always go to the big model |
| `local_servers` | for each model folder: `running` and the `last_line` that frugl printed |
| `groups` | one entry for each prompt, the busiest at the top |

Each group has:

| field | meaning |
|---|---|
| `id`, `name`, `model` | the name from the config, or the start of the prompt, and the model folder or null |
| `phase` | `cold` (few calls), `waiting` (hot but no model may try), `shadow` or `live` |
| `limit` | the error limit, such as 0.05 |
| `calls`, `local`, `big` | all calls, those the small model answered and the rest |
| `unsure_share` | share of calls the small model was not sure about, or null |
| `checked_error` | null, or `calls` compared, `separate` messages among them, `wrong`, the error `rate` and its upper 95% `bound` |
| `takeover_proof` | the same numbers at the moment it took over. Its bound is stricter than 95% |
| `shadow_progress` | in the shadow phase: the `step` (`pick` or `confirm`), `separate` messages so far, how many it `need`s and all `calls` |
| `wrong_means` | what counts as wrong for this group |
| `moves` | each change of phase with `time`, `call` number, `phase` and `reason` |

`rate` is the larger one of two: wrong calls out of all and wrong messages out of the separate ones. In the live phase the bound starts high because few answers are checked yet.

## Try the rules without a model

```
python3 -m promptjit.replay ~/.promptjit/calls.db   # your own logged calls
python3 -m tests.measure                            # bad models on purpose and recorded answers of a real one
python3 -m unittest                                 # the tests, about a minute
```

`tests/data/bank_recorded.jsonl` holds the results of a Qwen3-0.6B that was trained with frugl to sort bank messages. In 200 random orders of them:

- It took over in 132, after 750 shadow calls (median). In the other 68 its error could not be shown to be under 5%.
- It then kept 82.5% of calls and 2.2% of those differed from the big model (medians). None of the 132 was over 5%.
- New kinds of question were noticed after 9 calls (median) and always within 100.
- With half of the calls in Spanish it noticed within 100 calls in 81.6% of runs.
- With nothing changed it moved back by mistake within 300 calls in 4.2% of runs and within 2,000 calls in 24.4%.

The alarm levels were picked on these same messages with another model, so expect other numbers on your data.

## Limits

- `frugl serve` runs one call at a time. When more than four wait the rest go to the big model.
- An error that grows slowly is noticed late. A model that goes from 3% to 10% wrong while sure of itself needs about 170 calls (median) and often more.
- The alarm levels were measured with a limit of 5%. The config takes 1% to 20%.
- The small model always answers with temperature 0.
- The log in `~/.promptjit/calls.db` holds your prompts and answers. Only your user can read the file. Your API key is never written there and never sent to the small model.
- promptjit listens on 127.0.0.1 and has no password. Every program on your computer can use it.

## Prior work

frugl is a small language and compiler for training and running models, by the same author. promptjit uses it to run the small model. The trained model behind the recorded answers and the alarm levels come from a test made on 2026-12-15, before this repository.

Other projects cover parts of the same idea:

- [Mikan](https://github.com/mikan-research/mikan) trains from API logs, sends unsure calls to the API and watches for drift. It is the closest one.
- [taskdistill](https://github.com/B0yko/taskdistill) trains on your machine and keeps the sure calls local.
- AgentJIT tells a similar JIT story with a shadow phase, a 95% bound and a move back. It builds code and not a model.
- Experiential and Grad turn gateway traffic into small models.
- GuardedCascade routes calls inside an error limit.
- OpenPipe, Program-as-Weights (arXiv 2607.02512), llm-distiller and agentjit cover other parts.

The recorded results come from [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets) (CC BY 4.0), the Qwen3-30B answers published by [Mikan](https://huggingface.co/datasets/mikan-research/banking77-distill) (CC BY 4.0) and [CLINC150](https://github.com/clinc/oos-eval) (CC BY 3.0). The messages are left out and 120 were translated to Spanish.

## License

MIT or Apache-2.0, at your option. The same as frugl.
