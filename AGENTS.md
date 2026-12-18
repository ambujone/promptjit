# Notes for coding agents

Follow [CONTRIBUTING.md](CONTRIBUTING.md). The rules that matter most:

- No new dependencies. promptjit uses only the Python standard library and runs on Python 3.9.
- `promptjit/engine.py` stays pure: no I/O, no clock and no threads.
- When something goes wrong the big model answers. A change must never lose a call of the app.
- Before you finish, run `python3 -m unittest`. Run one full test run at a time.
- Never put API keys or private prompts in code, tests or issues.
- If promptjit stores or sends something new, add it to `SECURITY.md`.

The person who opens the pull request is responsible for every line in it.
