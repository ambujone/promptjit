# Contributing to promptjit

Bug reports, test results, fixes and new features are all welcome. promptjit has one maintainer for now, so this page explains what makes a change easy to review and merge.

## Ways to help

- **Report a bug.** A wrong takeover, a call that got lost, a wrong number on the dashboard and a confusing error message are all bugs.
- **Try it on your own logs.** `promptjit check calls.jsonl` reads old calls on your computer and sends nothing anywhere. Results from other kinds of work help even when promptjit says no.
- **Fix something.** Issues labeled `good first issue` are small. Leave a comment on the issue before you start so that two people do not do the same work.

Questions go in [Discussions](https://github.com/ambujone/promptjit/discussions) so that issues stay for bugs and planned work.

Open an issue first for anything bigger, such as a new phase, a change of the rules that decide who answers or support for another API. Then we can agree on the design before you write the code.

Never put API keys or private prompts in an issue, a test or a pull request. Security problems go to the address in [SECURITY.md](SECURITY.md).

## Run the tests

You need Python 3.9 or newer and nothing else. The tests need no GPU, no API key and no model.

```sh
python3 -m unittest                          # all tests, about four minutes
python3 -m unittest tests.test_engine        # one file
```

Run one full test run at a time. The tests open many local connections and two runs at once can use up the network ports of a Mac. CI runs them in 4 processes with `python3 -m tests.parallel`, which takes about a minute there.

GitHub runs the tests on Python 3.9 and 3.13 for every pull request. It also builds the Docker image and starts it.

The other tests use `tests/fake_frugl.py` in place of frugl. When frugl is installed, `tests/test_frugl.py` trains and serves a tiny model with it in a few seconds. GitHub runs it with the latest release of frugl. If you change how promptjit reads or writes frugl's text, such as `recipe()` in `train.py`, run it.

If you change the rules in `engine.py`, also run `python3 -m tests.measure`. It tries bad models on purpose and takes about ten minutes. Then run `python3 -m tests.make_site`, which writes the recorded results of the web page again.

If you change `docs/index.html` or its scripts, run `python3 -m tests.make_space`. It writes the Hugging Face Space in `spaces/demo/` from them.

`docs/check/check.js` does the work of `promptjit check` in a browser tab. If you change `logs.py`, `traces.py`, `prompts.py`, `check.py`, `records.py`, `forecast.py` or the trial in `engine.py` make the same change there. `tests/test_check_page.py` compares both on 200 random logs. It needs Node.js and is left out without it. After a change of `prices.py` or `sample.jsonl` run `python3 -m tests.make_site`.

`python3 -m tests.load` measures how much time promptjit adds to a call, with a made-up big AI that costs nothing. It takes about a minute. Add `--stream` for streamed replies.

## Where things live

| file in `promptjit/` | what it does |
|---|---|
| `proxy.py` | the HTTP proxy between your app and the big model |
| `engine.py` | the rules that decide who answers. No files, no clock and no threads |
| `guard.py` | the check that every answer of the small model must pass |
| `prompts.py` | groups calls by their prompt |
| `store.py` | the log of calls and the saved state in SQLite |
| `access.py` | team keys and limits |
| `versions.py` | the versions of each small model and their reports |
| `audit.py` | the audit log and the check of its chain |
| `big.py` | calls to the big model |
| `claude.py` | calls to Claude in Anthropic's own format, so that it caches the prompt |
| `messages.py` | calls of Anthropic's client, read as OpenAI's format and answered in their own |
| `responses.py` | the same for calls of OpenAI's Responses API |
| `local.py` | starts and stops the small model with `frugl serve` |
| `train.py` | trains a small model with frugl |
| `words.py`, `forecast.py` | the word model, which needs no frugl, and the forecast from old answers |
| `logs.py`, `traces.py`, `prices.py`, `check.py` | read old logs and say if promptjit could help |
| `records.py` | reads your own records from a spreadsheet or a JSONL file |
| `savings.py` | tokens and the estimate of the money |
| `ops.py` | `/healthz` and `/metrics` |
| `dashboard.html` | the dashboard |
| `report.py`, `report.html` | the page on the last 30 days that you can send to others |
| `replay.py`, `demo.py` | run the rules on recorded calls |

## What a good pull request looks like

- **One change per pull request.** A fix and an unrelated cleanup are two pull requests.
- **A test.** A bug fix comes with a test that fails without the fix.
- **No new dependencies.** promptjit uses only the Python standard library.
- **The rules stay pure.** `engine.py` has no I/O, so the proxy and the replay run the same code.
- **The app never waits for promptjit to be right.** When something goes wrong the big model answers.
- **Docs that match.** If you change a number or an output that the README quotes, change it there too. If promptjit stores or sends something new, add it to [SECURITY.md](SECURITY.md).
- **Numbers that were measured.** Say where and how. A result on data that was used to pick a setting is no proof for that setting.

## Commits

Make small commits that each do one thing and pass the tests. They stay separate on `main`, so a single one can be reverted. The subject says what the change does, as in `git log`:

```
Stop calling the big model once the spend of the day is reached
```

The body says why when the subject does not.

## AI tools

You may use AI tools. You are responsible for every line you submit: you should understand it, be able to explain it in review and have run the tests. Pull requests that look generated and untested will be closed.

## Review

I try to reply to issues and pull requests within a few days. If there is no reply for a week, a comment is welcome. When a review asks for changes, push new commits to the same branch.

A pull request is merged only when the tests have passed on its last commit. If a change on `main` breaks the tests it is reverted first and comes back later with a fix.

## Release

Before each release compare the table in `promptjit/prices.py` with the two pages named at its top. Correct the prices, add new models and set `DATE` to that day, also when no price changed. `check` prints this date next to the bill.

## License

promptjit is licensed under the [MIT license](LICENSE). Unless you say otherwise, any contribution you submit is licensed the same way with no additional terms.

Only submit code that you wrote or have the right to submit. If you port code from another project, its license must allow use in an MIT project and its notice stays with the code. Say in the pull request and in the code where it came from.
