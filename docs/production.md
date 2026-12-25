# Run promptjit for your team

Your whole team can use one promptjit. This page helps you to keep it safe and running: what to put in front, what to back up, what your app sees when something is down and which numbers to watch.

[In front](#what-to-put-in-front) · [Backup](#backup-and-restore) · [Upgrade](#upgrade) · [When something is down](#when-something-is-down) · [Alerts](#what-to-watch) · [Load](#how-much-load-it-takes) · [Plan for](#what-to-plan-for)

## Before you start

- Run it as a user of its own on one machine with an encrypted disk. Let systemd, launchd or Docker start it again when it ends.
- Give each team a key and mark one of them as `admin`. Only that key can then train, approve and roll back. See [Share it with a team](../README.md#share-it-with-a-team).
- Set `calls_per_minute` and `spend_per_day`.
- Start with `"approve": "manual"` if a person has to say yes before a small model serves.
- Decide what may be logged. See [What promptjit keeps](../README.md#what-promptjit-keeps) and [SECURITY.md](../SECURITY.md).

## What to put in front

**TLS.** promptjit speaks plain HTTP. Keep it on 127.0.0.1 and put Caddy, nginx or your load balancer in front. The Caddyfile is in [Share it with a team](../README.md#share-it-with-a-team). nginx needs these lines so that streamed answers arrive at once, slow answers are not cut and the app can tell when a stream broke off. We have not run them:

```
location / {
    proxy_pass http://127.0.0.1:8400;
    proxy_http_version 1.1;
    proxy_buffering off;
    proxy_read_timeout 150s;
}
```

**Logins, retries and another provider.** promptjit has none of these. LiteLLM's proxy has them. Put it between your apps and promptjit and give the model two routes as in [Use it with LiteLLM](../README.md#use-it-with-litellm): first through promptjit and then straight to the big model. For another provider add a model and name it as the fallback:

```yaml
model_list:
  # the two routes of gpt-4o-mini from the README and then:
  - model_name: other-provider
    litellm_params:
      model: anthropic/claude-opus-5-5
      api_key: os.environ/ANTHROPIC_API_KEY
litellm_settings:
  fallbacks: [{"gpt-4o-mini": ["other-provider"]}]
```

We tried this on 2026-12-21 with LiteLLM 1.113.3 and made-up models:

| what stopped | what the app got |
|---|---|
| promptjit, before the call | the answer of the direct route |
| promptjit, during a call | the answer of the direct route. The big model was asked twice |
| promptjit, during a streamed answer | the first part and then an error |
| promptjit's big model and the direct route | the answer of the other provider |

LiteLLM keeps limits of its own. `spend_per_day` and `calls_per_minute` of promptjit do not stop the calls on the direct route.

**Without LiteLLM** your app needs a switch of its own: the address of the big model and its key, for the time that promptjit is down. Let it also ask again when a connection fails. The clients of OpenAI and Anthropic do that. curl needs `--retry 5 --retry-all-errors`.

## Backup and restore

Everything is in the state folder, `~/.promptjit` unless `state_dir` says otherwise. Back up your config, the key file and the file with your patterns too. They are not in that folder.

The easy way is to stop promptjit and copy the whole folder. This makes a copy while it runs:

```
umask 077
mkdir ~/promptjit-backup
python3 -c "import sqlite3, sys; a, b = map(sqlite3.connect, sys.argv[1:]); a.backup(b)" ~/.promptjit/calls.db ~/promptjit-backup/calls.db
cp -Rp ~/.promptjit/audit.jsonl ~/.promptjit/models ~/.promptjit/reports ~/promptjit-backup
```

`cp` names `models` or `reports` when you have none yet. Do not copy `calls.db` alone with `cp` while promptjit runs. The latest calls are in `calls.db-wal`.

To restore stop promptjit and put the copy in the same place:

```
mv ~/.promptjit ~/.promptjit-old
cp -Rp ~/promptjit-backup ~/.promptjit
promptjit my-config.json audit verify
promptjit my-config.json
```

Then `promptjit my-config.json models` shows which version serves.

- **Keep the exact file times of the models.** promptjit knows a model by its path, its size and its time down to the nanosecond. If one of them changes the model counts as new and has to pass its trial again. The big model answers until then. `cp -Rp` kept the times on a Mac. `cp -R`, `tar` and the Mac's `rsync -a` did not.
- **Keep the same path.** In another folder promptjit does not find the models that it trained. The big model answers and promptjit trains again.

We tested both kinds of copy on a Mac with a trained stand-in model: it served again at once, the log was whole and `audit verify` found no gap.

**In Docker** this makes the copy while promptjit runs:

```
mkdir -m 700 backup
docker run --rm -u 0 --volumes-from promptjit -v "$PWD/backup:/backup" -w /home/promptjit/.promptjit --entrypoint sh ghcr.io/ambujone/promptjit -ec '
  umask 077
  python3 -c "import sqlite3; sqlite3.connect(\"calls.db\").backup(sqlite3.connect(\"/backup/calls.db\"))"
  cp -Rp audit.jsonl models /backup'
```

And this restores it:

```
docker stop promptjit
docker run --rm -u 0 --volumes-from promptjit -v "$PWD/backup:/backup:ro" -w /home/promptjit/.promptjit --entrypoint sh ghcr.io/ambujone/promptjit -ec '
  mkdir old
  mv calls.db* audit.jsonl models old
  cp -Rp /backup/calls.db /backup/audit.jsonl /backup/models .
  chown -R 10001 calls.db audit.jsonl models'
docker start promptjit
```

The folder `old` in the volume holds what was there before. We ran both on Linux with a word model that served. It served again at once.

A backup holds your prompts and answers. Protect it like the folder. `delete` does not reach it.

## Upgrade

1. Read what changed in the [commits](https://github.com/ambujone/promptjit/commits/main).
2. Stop promptjit and make a backup.
3. Get the new version with `pip install --upgrade promptjit`, `brew upgrade promptjit`, `uv tool upgrade promptjit`, `git pull` or `docker pull ghcr.io/ambujone/promptjit`.
4. Start it. Your small models and the answers that you collected go on. `/healthz` must say `"ok": true`. `models` must show the version that served before.

Version 0.3.10 and older cut the calls that run when they stop. OpenAI's client asks again by itself but a stream that has begun breaks. So update from them when few calls run.

To go back stop it, restore the backup and start the old version. It also starts without the backup and keeps the new calls. Then a prompt with a date in words, such as `24 December`, loses its small model and the big model answers it. Note the version or the commit that you run so that you can.

A stop gives the running calls up to 8 seconds to end while new ones wait. See the next part. promptjit was back in under a second with a small log and in 2 seconds with 300,000 calls in it. A small model needs a few seconds more and the big model answers until then.

## When something is down

promptjit does not repeat a call that failed. Your client or LiteLLM has to. OpenAI's Python client tries again twice by default.

| what happens | what the app sees |
|---|---|
| **The big model refuses connections** | Error 502 at once. In our test calls worked again as soon as it was back. A small model that serves still answers the calls that it is sure of, without checks. |
| **The big model does not answer** | Error 504 after `timeout` of `big_model` (120 seconds by default). |
| **The big model answers with an error such as 429** | The same error with its headers. |
| **The big model breaks off a streamed answer** | The first part and then a broken connection, as without promptjit. |
| **The small model stops** | Nothing. The big model answers and promptjit starts the small one again. In our test it answered again about 4 seconds after we killed it and no call failed. |
| **The small model hangs** | The call waits `local_timeout` (20 seconds by default) and then goes to the big model. |
| **The small model is busy** | The call waits while the small model would still answer before the big model usually does. Else the big model answers at once. |
| **promptjit gets SIGTERM** | The running calls get up to 8 seconds to end. New ones wait and then lose their connection, so the client has to ask again. A running call that takes longer breaks off. With no running call promptjit ends at once. In our test it was stopped with six calls and a stream open and all seven got their whole answer. With a call and a stream that never end it was gone after 8.5 seconds. Ctrl-C does the same and a second Ctrl-C stops at once. A check of the small model counts as a running call. OpenAI's Python client asked again by itself and got its answer from the promptjit that had started again. |
| **promptjit is killed or crashes** | Running calls break off and new ones are refused. The log keeps the calls that ended before. The next start stops small models that were left running. |
| **The disk is full** | The big model answers. The call is not logged and `/healthz` gives 503. |
| **The spend of the day is reached** | Error 429 until midnight UTC. A small model that serves still answers the calls that it is sure of. |

## What to watch

`GET /healthz` needs no key and says if promptjit can write its folder. It does not ask the big model. `GET /metrics` is for Prometheus and needs a team key. Give Prometheus a key of its own that is not an admin:

```yaml
scrape_configs:
  - job_name: promptjit
    authorization:
      credentials_file: /etc/prometheus/promptjit-key
    static_configs:
      - targets: ["127.0.0.1:8400"]
```

Example rules. The numbers are a start and not measured on real traffic:

```yaml
groups:
  - name: promptjit
    rules:
      - alert: PromptjitDown
        expr: up{job="promptjit"} == 0
        for: 1m
      - alert: BigModelErrors  # more than 5% of its calls
        expr: >
          sum by (group, name) (rate(promptjit_big_model_errors_total[5m]))
          / sum by (group, name) (rate(promptjit_calls_total{route=~"big|fallback"}[5m])) > 0.05
        for: 5m
      - alert: SmallModelSilent  # it should serve but the big model gets everything
        expr: >
          sum by (group, name) (rate(promptjit_calls_total{route="small"}[10m])) == 0
          and sum by (group, name) (rate(promptjit_calls_total{route="fallback"}[10m])) > 0
        for: 10m
      - alert: MovedBack  # all calls of a prompt went back to the big model
        expr: increase(promptjit_moved_back_total[15m]) > 0
      - alert: Paused  # the big model answers all calls until 150 new messages or 600 calls show if anything changed
        expr: increase(promptjit_paused_total[15m]) > 0
      - alert: SmallModelWrong
        expr: promptjit_checked_error_rate > promptjit_error_limit and promptjit_checked_calls >= 100
      - alert: WaitsForApproval
        expr: promptjit_phase{phase="pending"} == 1
        for: 1h
      - alert: TrainingFailed
        expr: promptjit_training_state{state="failed"} == 1
      - alert: BigModelSpend  # dollars in one day, needs a price or a cost from the API
        expr: sum(delta(promptjit_big_model_spend_dollars[1d])) > 50
```

`Paused` ends by itself while `train` is in the config. The big model answers all calls while promptjit looks if the work changed and the small one goes on if it did not. Without `train` a pause at the start of promptjit stays until you run the `rollback` command that the start shows. `MovedBack` is no fault. It means that the work changed and that your bill goes up until a new small model is ready.

The metrics do not hold the time that the big model takes. They also leave out errors of private calls and of calls without a fixed prompt or with tools. Watch those in your app or in LiteLLM.

## How much load it takes

Measured on 2026-12-21 on a MacBook Air with M4 and 16 GB and Python 3.9. A made-up big model on the same machine answers after 300 ms. All calls start at the same moment. Each number is the median of the middle one of three runs and no call failed.

| calls at once | promptjit adds to a whole answer | promptjit adds to the first piece of a stream |
|---|---|---|
| 1 | 1 ms | 1 ms |
| 10 | 4 ms | 5 ms |
| 50 | 15 ms | 16 ms |
| 100 | 27 ms | 40 ms |
| 200 | 96 ms | 67 ms |

At 200 at once it passed on about 490 whole answers a second. The numbers move from run to run: at 200 an earlier run added 64 ms and 26 ms. Measure your own machine in about a minute for each:

```
python3 -m tests.load
python3 -m tests.load --stream
```

**One cost is not in the table.** promptjit opens a new connection to the big model for each call. Your app's client keeps its connections open. From the same laptop a new connection to OpenAI or Anthropic took about 0.12 to 0.15 seconds. Expect your calls to the big model to take that much longer, less from a data center near them.

**The small model runs one call at a time.** In a test on the same laptop Qwen3-0.6B sorted medical papers of about 1,700 characters into five kinds. The made-up big model answered after 1 second:

| calls at once | answered by the small model | its median time | the rest |
|---|---|---|---|
| 1 | about 3 a second | 0.3 s | 3 of 48 calls went to the big model because it was unsure |
| 4 | about 3 a second | 1.0 s | 3 of 96 calls went to the big model |
| 8 | about 3 a second | 1.2 s | 108 of 192 calls went to the big model because the small one was busy or unsure |

No call failed. In this test up to four calls waited for the small model and the others went to the big model at once. So with more than about 3 calls a second of this work the small model takes only a part of it and you save less. A call that the small model is not sure about takes the time of both.

Now a call waits as long as the small model would still answer before the big model usually does, so a slow big model leaves more calls to the small one. With the stand-in small model of the tests at 0.1 s a call and a made-up big model of 1 s all 8 of 8 calls at once got the small model. Before 4 went to the big model. A group with `"no_hurry": true` lets every call wait, for work such as jobs at night.

The log grew by about 1.7 KB for each call with a prompt of 1,200 characters.

## What to plan for

- **One promptjit for each state folder.** Two cannot share a log and no second one takes over by itself. The direct route stands in for it.
- **A stop waits 8 seconds at most.** Longer calls break off as described above. Docker kills a container 10 seconds after `docker stop`.
- **The small model runs one call at a time.** Each trained prompt runs its own.
- **No connection is kept open to the big model.**
- **No single sign-on and no users.** There are team keys and one mark for admins. Every team can read the numbers of all teams. A new key needs a restart.
- **No retries and no second provider** in promptjit itself.
- **No SOC 2, ISO 27001 or HIPAA report.** You run it yourself.
- **The version is before 1.0.** Settings and the log can change. One person maintains it and there is no paid support.
- **Load was measured on one laptop with a made-up big model** and not over weeks of real traffic.
