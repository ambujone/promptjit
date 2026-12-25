# Security

## Report a problem

Report security problems in private and not in a public issue. Email the maintainer at the address on the [@ambujone](https://github.com/ambujone) GitHub profile. Say what you ran and what happened but leave out API keys and private prompts. You will get a reply within a week.

Fixes go to the main branch. The reporter is named in the fix unless they ask not to be.

A way to make promptjit store, send or answer more than this page says is a problem worth reporting.

## What promptjit stores and where

promptjit keeps everything in one folder on your disk. It is `~/.promptjit` unless the config sets `state_dir`. In the Docker image it is the volume at `/home/promptjit/.promptjit`.

| file | what it holds |
|---|---|
| `calls.db` | Every call that promptjit logged, from OpenAI's client or from Anthropic's: the request with its prompts and the answer after [redaction](README.md#what-promptjit-keeps), the model that answered, the team whose key it carried, the status, the token counts (with those that the big model read from its cache or wrote to it) and the cost. When the small model failed on a call, its note holds why, such as the first 200 characters of the error of `frugl serve`, after the same redaction. Both answers of each comparison of the small and the big model. The records that you imported from a spreadsheet or a JSONL file after the same redaction, marked as your own. The state of each group and the points of the dashboard's charts. A private call is not logged. |
| `calls.db-wal`, `calls.db-shm` | SQLite's working files of the same log. They hold the latest calls too. |
| `models/` | The small models that promptjit trained. They learned from your prompts and answers. Deleting calls from the log with `delete --before` does not remove what a model learned from them. `--keep-days` and `delete --person` are optional and off until you use them. `--keep-days` also deletes each model that learned from a call older than that, unless your config names its folder in `groups` or as `train.base`. A word model is a text file, `words.jsonl`, that only your user can read. It lists the answers and every word or pair of words that came in two or more messages after redaction. Names are in it too when they came twice. With `keep_rare` its first line and `rare.json` next to it hold the rare answers with how often they came and were missed. `delete --group` and `delete --all` remove the models. `delete --person` removes those that may have learned from the person. |
| `audit.jsonl` | One line for each approval, rollback, new model, change of phase, `delete` and change of the settings with the team that asked. The line of `delete --person` holds the number of calls but not the text that you searched for. One line for each time that a team asked for a change that only an admin may make. The settings lines hold your `groups` from the config after redaction, such as the text in `match`, `small_system` and the allowed answers. They hold no key. No line holds a message or an answer. `delete` does not remove this file but adds a line to it. |
| `reports/` | A report on each small model that you brought. The models that promptjit trained have theirs in their own folder. A report names the group and holds counts, error rates and times but no messages. With `keep_rare` it also holds up to three rare answers. A group without a name in the config is named by the first 80 characters of its prompt after redaction. `delete` removes the reports of the groups that it deletes. |
| `training/` | The prompts and answers of a training while it runs. It is removed when the training ends and at the next start. |
| `lock`, `frugl-*.pid` | The lock that stops a second promptjit on the same folder and the process ids of the frugl programs that promptjit started. |

`promptjit my-config.json report` writes a page to send to others. It goes to `report.html` where you run the command and not to this folder. It holds counts, dollars, error rates, dates, the price from your config and the names of your groups. It holds no prompt, no answer and no key. A group without a name is called "Prompt 1" and not by its prompt.

promptjit creates the folder so that only your user can open it and the log so that only your user can read it. If the folder exists already promptjit does not change who can open it.

Your API key for the big model is never written to the folder. promptjit reads it from the environment variable in `key_env` or from `key_file`. It sends it only to the big model and to the address that you give to `server-check`. The programs that it starts to train and run small models do not get it.

Team keys are in the file that `team_keys` names. promptjit does not copy them to its folder and keeps only a hash of each in memory. It does not check who can read that file.

### Remove one person

`promptjit my-config.json delete --person "Ada Lovelace"` works on the folder above while promptjit is stopped. It removes:

- the prompt, the answer, the note and both answers of each comparison of every call or imported record that holds the text, with the hash of the message and the mark of the import
- a whole group with all its calls and counts if the system prompt of each call that still has its text holds what you search for. The question says how many calls that are
- every small model that promptjit trained in a group after such a call came in, with its report. A word model goes too if its list holds two words of the name next to each other. For a name of one word it is that word. A call that only the small model answered taught it nothing, so such a call alone removes no model
- the answers and field names with the text in the state of each group
- each file in `reports/` that holds the text. promptjit writes it again when that model changes
- what is left of a training that was cut off and model folders that belong to no group

The time, the model, the team, the token counts and the cost of each call stay. Then it writes `calls.db` anew and empties its journal, so their free space holds nothing of it.

A text under 3 characters is refused. The command does not reach:

- calls about the person that do not hold the text as you wrote it: another spelling, a nickname, a typo or a name inside a web address, where a space is written as `%20`. An email address, a phone number, a card number or an IBAN was replaced by a placeholder before the call was stored, so a search for it finds nothing
- a model that learned from a call whose text was removed before by `--before`, unless its word list gives it away as above. promptjit can no longer see who was in that call. `delete --group` removes the model
- `audit.jsonl`. It holds no message but the settings of your config. The command says so if the text is in it. It also names the models that were deleted
- your config and a small model that you brought yourself. If your config names a model that promptjit trained in `groups` or as `train.base` and it has to go, the command deletes nothing and asks you to take it out first
- your own names of groups. The report of a model that stays can hold one. The command names each such file
- the files that you imported. An import of the same file brings the person back, so clean the file first
- the big AI provider. It got the calls and keeps them by its own terms. Ask it to delete them
- backups, snapshots of the disk, the logs of your app and of other proxies and what a program can recover from the free space of the disk

## What leaves the machine

- The calls that promptjit passes on to the big model at `base_url`. Your key and the other headers that your app sent go with them. A call of Anthropic's client or of OpenAI's Responses API goes on byte for byte unless `plain_marks` is on or the call names an answer of the small model by its id. Such a call gets the text of that answer and of the call before it. This copy stays in memory for the last 1,000 answers, with the personal data in it, until promptjit stops. The call log keeps its redacted copy as usual. The ids are random and with `team_keys` a team gets only its own answers. With `plain_marks` the names of special tokens in a message get a space, so the call differs from the app's there. A team key does not. The fixed `headers` of `big_model` go with every call, also the checks, and win over the same header of the app. No key belongs in them and promptjit refuses `Authorization` there.
- When the big model is `api.anthropic.com` a call may go there in Anthropic's own format with a mark that asks Claude to cache the system prompt. It holds the same text as the app's call and the same key. Anthropic keeps the cached prompt [for at least 5 minutes after its last use](https://platform.claude.com/docs/en/build-with-claude/prompt-caching#data-retention) and only in memory. If this form does not work the app's call goes out too. A private call is never sent this way. To know which system prompts repeat promptjit keeps a hash of each in memory.
- About 10% of the answers of the small model, as a copy of the app's call to the big model to check them. It is 3% once these checks prove that the error is under your limit. After a wrong answer the next 5 are checked and after two close together the next 20. Once the error is proved the next 5 are also checked when the two models begin to differ more often on the unsure calls.

- `promptjit server-check ADDRESS MODEL`, when you run it, sends short made-up texts to the address that you type. The key in `BIG_MODEL_API_KEY` goes with them if it is set.

Nothing else. promptjit sends no usage data and does not look for updates. The small model runs on this machine through `frugl serve`, which listens on 127.0.0.1 only. A word model runs inside promptjit. Its training gets the messages through a pipe and writes no copy of them to the disk. Training runs on this machine too. Without a `train` part in the config promptjit trains nothing. A small model that it trained before goes on until you [stop it](README.md#questions-before-a-pilot). The dashboard links to the promptjit and frugl web pages but loads nothing from them.

The web page in `docs/check/` does the check of `promptjit check` in a browser tab. Your browser gets the page from the web server, which sees that visit as any other. After that the page sends nothing and stores nothing, and a rule in it makes the browser block its requests. Your calls and the prices that you type are in the memory of the tab until you close it.

You download frugl and the base model yourself once. See [the offline guide](docs/offline.md) for a machine with no internet.

## What the routes show

| route | holds |
|---|---|
| `/v1/...` | The answers to your app. One of the small model has the header `X-Promptjit-Answer: small`. |
| `/` | The dashboard page. It loads its numbers from `/history`. |
| `/status`, `/history` | Counts, error rates, spend and the name of each group. A group without a name in the config is named by the first 80 characters of its system prompt. When a message brings its own first line as the prompt that line is shown only once ten different messages began with it. |
| `/metrics` | Counts, error rates and spend for each group. A group is named by its id and by its name from the config. No prompt text. |
| `/models` | The versions of each group's small model with their folders, trial numbers and times. The group is named as in `/status`. |
| `/train`, `/approve`, `/rollback` | No data. They start a training and change which model serves. |
| `/healthz` | Whether promptjit can write its folder. No other data. |

By default promptjit listens on 127.0.0.1 and has no password. Every program on the computer can use all routes. It refuses the calls of web pages from other sites. It listens to other computers only with `--host` and then needs `team_keys` or `--no-auth`. With `--no-auth` on a network a web page that someone there opens can read `/status` and spend your key too.

With team keys every route needs one except the dashboard page and `/healthz`. The page holds no data and asks for a key. Each team can read the numbers of all groups. Only a team that is marked `admin` in the key file can start a training, approve a model and roll one back. If no team is marked every team can. The audit log names the team that did it and each team that was refused. See [Share it with a team](README.md#share-it-with-a-team).

## Text from strangers

Text from strangers can contain hidden commands that fool a small AI. A stranger can also send many messages with one odd word and the same right answer. A word model then gives that answer to other messages with the word until the checks move the work back. Keep the mistake limit low for such text and check important answers.

## Your duties

promptjit is software that you run yourself. There is no promptjit service and so no SOC 2, ISO 27001 or HIPAA report for it. These parts are up to you:

| what | why | how |
|---|---|---|
| TLS | promptjit speaks plain HTTP. | Put a proxy with TLS in front when apps on other computers have to reach it. nginx, Caddy and Envoy can do it. Keep promptjit itself where only that proxy can reach it. |
| Disk encryption | The log and the models hold your prompts and answers in plain files. | Keep the folder on an encrypted disk or volume. FileVault, LUKS and encrypted cloud volumes work. |
| Backups | The log is the training data and the proof of each model. | Stop promptjit and copy the whole folder with its file times. See [Backup and restore](docs/production.md#backup-and-restore). A backup holds the same prompts. Protect it in the same way. |
| The key | Whoever has it can spend money at the big model. | Keep it in the environment or in a `key_file` that only your user can read. |
| The audit log | Its chain of hashes shows a changed line. Someone who can write the file can still write a whole new chain. | Copy the lines or the last hash to another system. See [Audit log](README.md#audit-log). |
| Core files | If your system writes core files a crash writes the memory of promptjit with the key and the latest prompts to the disk. `delete` does not reach that file. | Turn them off for promptjit, such as with `ulimit -c 0`. |
| Team keys | Whoever has one can spend through promptjit and read `/status`. An admin key also changes which model serves. Without an admin every key does. | Mark one team as `admin`. Use long random keys and let only promptjit's user read the file. After a change restart promptjit. Do not use `--no-auth` on a network. Set `calls_per_minute` and `spend_per_day`. |
| Data protection law | The log may hold personal data of your users. Redaction finds patterns such as email addresses and phone numbers but no names or street addresses. | Decide what may be sent through promptjit. Mark calls as private, remove old text and the models that learned from it with `--keep-days` and delete calls with `delete`. See [What promptjit keeps](README.md#what-promptjit-keeps). |

## Terms of the big model

Check the terms of your AI provider before you train on its answers.
