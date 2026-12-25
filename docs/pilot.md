# Approve a pilot

For the person who has to say yes before a team puts promptjit in front of a prompt. It answers what the [README](../README.md#questions-before-a-pilot) and [SECURITY.md](../SECURITY.md) leave open and says what you have to decide yourself.

## A config for one prompt

First see if it is worth it: [`promptjit check`](../README.md#check-your-old-logs) reads your old calls and says what you pay for the prompt in a year.

This config keeps the calls of one prompt and no other. A person has to approve each tiny AI.

```json
{
  "big_model": {"base_url": "https://api.openai.com/v1", "model": "gpt-4o-mini", "key_env": "BIG_MODEL_API_KEY",
                "price": {"input": 0.15, "output": 0.6}},
  "train": {},
  "approve": "manual",
  "team_keys": "teams.txt",
  "groups": [
    {"name": "pilot", "match": "words from the system prompt of the pilot"},
    {"name": "everything else", "match": "", "private": true}
  ]
}
```

The first group that fits counts, so the last one must stay last. Make [`teams.txt`](../README.md#share-it-with-a-team) with one `admin`. Put in the [price](../README.md#what-it-saves) on your bill. Without it you see calls but no dollars. Then start it [in Docker](../README.md#run-it-in-docker) or [on a machine](production.md).

- **Give promptjit a key of its own at the big AI and send it only the calls of the pilot.** Then you can compare its numbers with the bill.
- **Keep the system prompt as it is for the two weeks.** A date in it may change. A new text is a new prompt: the tiny AI stops and a new one needs 300 messages, a trial and your approval. If the words of `match` are gone the pilot ends without a message and only `private_calls` in `/status` grows.
- **Look at the dashboard each day.** Nobody gets a message when a tiny AI waits for approval. To get one use the [alerts](production.md#what-to-watch).

Two things are optional and off until you use them. `"keep_days": 90` in the config removes the text of calls after 90 days with each tiny AI that learned from it, which [costs savings](../README.md#what-promptjit-keeps) because the big AI answers until a new one has passed its trial. `delete --person` removes one person when you type it.

## Answers

| question | answer |
|---|---|
| Can we store one prompt only? | Yes, with the config above. The big AI answers all other calls and promptjit keeps only how many there were, in memory. Calls with tools or images are never stored. |
| Can the app tell who answered? | Yes. `model` in the answer starts with `promptjit/` when it came from a tiny AI. `calls.db` holds the model and the team of each stored call. |
| Can a team turn on a tiny AI by itself? | No. Without the admin key `/approve`, `/train` and `/rollback` give error 403 and the audit log gets a line. |
| Can the teams read the prompts of others? | No route of promptjit shows messages or answers. `/status` shows each team the counts of all groups and the start of the system prompt of a group without a name. So give each group a name. |
| What can a team key do at the big AI? | Any GET or POST below `/v1/` goes there with the key in `key_env`. So a team can also read what the big AI stores for that key, such as files. Give promptjit a key of its own that may do no more than the pilot needs. |
| What limits the cost? | Nothing in the config above. Add [`calls_per_minute` and `spend_per_day`](../README.md#share-it-with-a-team). |
| Who can read the files? | The user that runs promptjit and root. promptjit makes the folder with mode 700 but does not change one that is there already. The files are not encrypted, so use an encrypted disk. |
| Can we remove one customer? | Yes, with [`delete --person`](../SECURITY.md#remove-one-person) while promptjit is stopped. It finds what is written as you type it. Clean your backups yourself. |
| How do we stop at once? | `rollback pilot --to big` with the admin key sends all calls to the big AI and needs no restart. If it asks for an id the prompt was edited or is used with two models. Run it for each id. The calls are still stored. To take promptjit out give the app its old address again. |
| Where does the package come from? | From the public repository. PyPI names the workflow that built [each file](https://pypi.org/project/promptjit/#files). promptjit needs no other Python package. |

## The numbers for your decision

They are on the dashboard and in `/status`. They count from the start, so save them on the first day and once a week:

```
curl -fsS -H "Authorization: Bearer $PROMPTJIT_KEY" http://127.0.0.1:8400/status > status-$(date +%F).json
```

| question | where in `/status` |
|---|---|
| How many calls moved? | `savings`: `moved` out of `calls` |
| What did it save? | `savings.money`: `saved`. The checks are taken off. Your machine is only with [`local_cost_per_hour`](../README.md#what-it-saves) and your own hours are not |
| How often was the tiny AI wrong? | `checked_error` of each group. It says how often its answers differ from the big AI and not how often they are right. `promptjit my-config.json models` shows the trial |
| What went wrong? | `moves` of each group with the times and reasons |
| Does it fit the bill? | `big_tokens` in the `savings` of each group: the calls and tokens that the provider bills for the key of promptjit. Add the groups up |

In a rehearsal with made-up apps on 2026-12-25 the log of promptjit held all answers that the provider billed for the pilot except those from half a day with a full disk. Calls that promptjit does not log are missing too, such as private ones. After a restore the numbers go on from the backup.

## What the code cannot answer

Decide these before the start:

- **The law.** Names and street addresses stay in the log. Whether you may keep them, what your privacy notice says and whether the works council has a say is up to you. Your own [patterns](../README.md#what-promptjit-keeps) can take out customer numbers.
- **The terms of the big AI.** Ask the provider if you may train on its answers.
- **The harm of a wrong answer.** A tiny AI may be wrong as often as your `limit` allows, 5% by default, and a change of the right answers is noticed only after some calls. Choose a prompt where a person sees the result.
- **Who looks after it.** One person maintains promptjit, before version 1.0 and with no paid support. We know of no outside security review. Name who reads the dashboard, who holds the admin key and who updates it.
- **A stop of promptjit.** There is no second one that takes over. [Production](production.md#when-something-is-down) shows what the app sees and how LiteLLM can stand in.
