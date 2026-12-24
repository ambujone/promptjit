# Test promptjit with promptfoo

Run the [promptfoo](https://github.com/promptfoo/promptfoo) tests that you already have on the big AI alone and on promptjit. In five minutes you see both scores side by side and which tests your tiny AI answered. Your app and your dashboard go on as before. You need Node.js and the `my-config.json` of your promptjit. `promptjit my-config.json models` must say `live`. Before that the big AI answers every test and the table says nothing about the tiny AI.

**1. Start a copy of your promptjit** in the folder of `my-config.json`. The first one can go on. Set the key of your big AI as before with `export BIG_MODEL_API_KEY=...` or the name that you have in `key_env`:
```
umask 077
python3 - <<'END'
import json, os, sqlite3
config = {k: v for k, v in json.load(open("my-config.json")).items() if k not in ("train", "keep_days", "team_keys", "calls_per_minute")}
old, new = (os.path.expanduser(f) for f in (config.get("state_dir", "~/.promptjit"), "~/.promptjit-test"))
os.makedirs(new, exist_ok=True)
sqlite3.connect(f"{old}/calls.db").backup(sqlite3.connect(f"{new}/calls.db"))
json.dump(dict(config, port=8402, state_dir=new), open("test-config.json", "w"), indent=2)
END
promptjit test-config.json
```
The copy goes on running until Ctrl-C. It listens on this computer only and needs no team key. Its note about a small model that was trained before is normal. These steps do not work for a promptjit in Docker, because its log is inside a volume.

**2. Save this as `promptfooconfig.yaml`** in the same folder and change the lines with a comment. The model and the system prompt must be the same as in your app, or the tiny AI gets no test. `tests.csv` has your tests with the columns `text` and `label`. If you have a config already add the second provider, the assert with `tiny AI` and `evaluateOptions`.
```yaml
prompts:  # put in the system prompt of your app
  - '[{"role": "system", "content": "Sort the message into card, refund or delivery."}, {"role": "user", "content": "{{text}}"}]'
providers:
  - id: openai:chat:openai/gpt-4o-mini  # your model after openai:chat:
    label: big AI alone
    config: {apiBaseUrl: "https://openrouter.ai/api/v1", apiKeyEnvar: BIG_MODEL_API_KEY, temperature: 0}  # your address and the name of your key
  - id: openai:chat:openai/gpt-4o-mini  # the same model
    label: promptjit
    config: {apiBaseUrl: "http://127.0.0.1:8402/v1", apiKeyEnvar: BIG_MODEL_API_KEY, temperature: 0}  # the name of your key
defaultTest:
  assert:
    - {type: equals, value: "{{label}}"}
    - {type: javascript, metric: tiny AI, weight: 0, value: "context.metadata?.http?.headers?.['x-promptjit-answer'] === 'small'"}
evaluateOptions: {cache: false}  # else promptfoo shows its old answers again
tests: file://tests.csv
```
**3. Run it** in a second terminal in the same folder with the key set there too. The first word turns off the usage data of promptfoo. It is normal that promptfoo ends with code 100 when a test fails:
```
PROMPTFOO_DISABLE_TELEMETRY=1 npx promptfoo@0.128.0 eval --no-share --no-write --no-table -o results.html -o results.json
python3 - <<'END'
import json
for p in json.load(open("results.json"))["results"]["prompts"]:
    m = p["metrics"]
    print(p["provider"], m["testPassCount"], "right", m["testFailCount"] + m["testErrorCount"], "wrong", m["namedScores"].get("tiny AI", 0), "by the tiny AI")
END
```
Our run on 2026-12-24 had 100 public [bank messages](https://github.com/PolyAI-LDN/task-specific-datasets) with ten labels, a word model and a made-up big AI that is wrong on about 1%:
```
big AI alone 98 right 2 wrong 0 by the tiny AI
promptjit 100 right 0 wrong 66 by the tiny AI
```
**How to read it.** promptjit is as good on your tests when it has as many right as the big AI alone. `results.html` shows each test: `FAIL` under promptjit with `tiny AI 1.00` is a mistake of the tiny AI and with `0.00` one of the big AI. If the tiny AI answered none, the model or the system prompt differs from your app.

**Use new messages.** Those that your app has sent before are too easy. 66 right answers in a row show an error under 4.4% and more of them show a lower one.

**4. Clean up.** Stop the copy with Ctrl-C and run `rm -r ~/.promptjit-test test-config.json`. The folder and the `results` files hold your prompts. For a new test do step 1 again.

- **Why a copy?** At its usual address promptjit takes tests for calls of your app. The tiny AI would learn from them and the dashboard would count them as savings. With `X-Promptjit-Private: 1` the big AI answers all tests, so they show nothing.
- Tools, JSON mode and 20 calls at once work. A word model leaves tools and JSON to the big AI. `openai:chat` of promptfoo cannot read a stream, also without promptjit.
