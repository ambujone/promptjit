"""python3 -m promptjit config.json [--host HOST] [--no-auth] [--keep-days N] [--approve manual]
       python3 -m promptjit config.json train [GROUP] | approve [GROUP] | rollback [GROUP] [--to VERSION|big] | models
       python3 -m promptjit config.json report [FILE.html]
       python3 -m promptjit config.json import FILE... | audit verify [HASH]
       python3 -m promptjit [config.json] import RECORDS --question COLUMN --answer COLUMN [--group GROUP | --system FILE]
       python3 -m promptjit config.json delete --all | delete [--group GROUP] [--before YYYY-MM-DD]
       python3 -m promptjit config.json delete --person TEXT [--yes]
       python3 -m promptjit check [--price [MODEL] IN OUT] [--days N] FILE... | --sample | RECORDS --question COLUMN --answer COLUMN
       python3 -m promptjit new ADDRESS MODEL
       python3 -m promptjit server-check ADDRESS MODEL
       python3 -m promptjit demo [PORT]
       python3 -m promptjit --version
"""
import collections
import contextlib
import errno
import glob
import http.client
import json
import math
import os
import re
import shutil
import signal
import sqlite3
import sys
import time

from . import COMMAND, __version__, check, demo, prompts, records, report, spoof, versions
from .access import Access, loopback, read_keys
from .audit import Audit, verify
from .big import Big, read_key
from .engine import Group
from .erase import holder, listed, scrub
from .guard import Guard
from .local import Local, stop_leftovers
from .logs import plain, read
from .proxy import Proxy, Settings, serve
from .redact import Redactor, read_patterns
from .store import Store
from .train import AFTER, LATEST, Trainer, clean
from .words import WordModel, WordTrainer

KEYS = {"port", "state_dir", "big_model", "frugl", "frugl_args", "local_timeout", "hot_after", "limit", "groups", "train", "local_cost_per_hour",
        "team_keys", "calls_per_minute", "spend_per_day", "redact", "keep_days", "approve"}
BIG_KEYS = {"base_url", "model", "key_env", "key_file", "timeout", "price", "headers", "plain_marks"}
USAGE = "usage: " + __doc__.replace("python3 -m promptjit", COMMAND)
START = f"""You can move the work that repeats from a big AI to a tiny AI on your own computer. Start with one of these:

  {COMMAND} check --sample       see how much of a job a tiny AI could take, on the made-up calls of a shop
  {COMMAND} check calls.jsonl    see it for your own old calls. Nothing is sent anywhere
  {COMMAND} demo                 watch a tiny AI take over 86% of the work in a recorded run
  {COMMAND} new ADDRESS MODEL    put promptjit in front of your app

The guide: https://github.com/ambujone/promptjit#quickstarts

"""
GROUP_KEYS = {"name", "match", "model", "limit", "check", "small_system", "private", "no_hurry", "keep_rare"}
TRAIN_KEYS = {"base", "after", "again_after", "args", "learn_from"}
STOP = 8  # seconds that running calls get at a stop. Docker kills after 10
CONFIG = "my-config.json"  # the config that `new` writes and that `import` takes when none is named
LARGE = 20e6  # bytes of old logs that take more than a few seconds to read
CUDA = "/usr/local/cuda/bin"  # where NVIDIA's installer puts nvcc. It does not add the folder to the PATH


def known(found, keys, where):
    if set(found) - keys:
        raise ValueError(f"{where} has unknown settings: {', '.join(sorted(set(found) - keys))}")


def limit_of(value):
    if not 0.01 <= value <= 0.2:
        raise ValueError("limit must be from 0.01 to 0.2")
    return value


def number(text):
    try:
        return math.isfinite(float(text))
    except ValueError:
        return False


def money(value, what):
    """A price that the user set. There is no default, since no price would be right for everyone."""
    if type(value) not in (int, float) or value < 0:
        raise ValueError(f"{what} must be a number of dollars, 0 or more")
    return value


def price_of(big):
    """The big model's price in dollars for one million tokens, or None."""
    price = big.get("price")
    if price is None:
        return None
    if not isinstance(price, dict) or not {"input", "output"} <= set(price) <= {"input", "output", "cache_read", "cache_write"}:
        raise ValueError('big_model.price needs "input" and "output", the dollars for one million tokens. '
                         'It may have "cache_read" and "cache_write" too')
    return {k: money(v, f"big_model.price.{k}") for k, v in price.items()}


def headers_of(big):
    """Fixed headers for every call to the big model. They win over the same header of the app."""
    headers = big.get("headers", {})
    if not isinstance(headers, dict) or not all(isinstance(k, str) and k and isinstance(v, str) for k, v in headers.items()):
        raise ValueError("big_model.headers must be an object of header names and text values")
    if any(k.lower() == "authorization" for k in headers):
        raise ValueError("big_model.headers must not hold Authorization. Put your key in key_env or key_file")
    return headers


def days_of(value):
    """The days that calls keep their text."""
    if type(value) not in (int, str) or not str(value).isdigit() or int(value) < 1:
        raise ValueError("keep_days must be a whole number of days, 1 or more")
    return int(value)


def after_of(config):
    """The separate messages that start a training: the one with frugl, or that of a word model when there is no base model."""
    train = config.get("train")
    return LATEST if train is not None and "base" not in train else (train or {}).get("after", AFTER)


def flag_of(group, key):
    """A setting of a group that is true or false, such as private for a group whose calls are not logged."""
    if type(group.get(key, False)) is not bool:
        raise ValueError(f"{key} of a group must be true or false")
    return group.get(key, False)


def redactor_of(config, folder):
    """redact: true (the default), false or {"patterns": FILE, "built_in": true}."""
    value = config.get("redact", True)
    if isinstance(value, bool):
        return Redactor(built_in=value)
    if not isinstance(value, dict):
        raise ValueError('redact must be true, false or {"patterns": "a file"}')
    known(value, {"patterns", "built_in"}, "redact")
    patterns = read_patterns(os.path.join(folder, os.path.expanduser(value["patterns"]))) if "patterns" in value else []
    return Redactor(patterns, bool(value.get("built_in", True)))


def check_match(config, redactor):
    """Stops when redaction would hide the `match` of a group. No call would fit it, so those of a private group would be stored."""
    for group in config.get("groups", []):
        if redactor.start().text(group.get("match", "")) != group.get("match", ""):
            raise ValueError(f"the match {group['match']!r} of a group holds a value that promptjit takes out of each prompt before it looks. "
                             "Use other words of the system prompt")


def approve_of(config):
    """True when a model that passed its trial waits for `approve`."""
    mode = config.get("approve", "auto")
    if mode not in ("auto", "manual"):
        raise ValueError('approve must be "auto" or "manual"')
    return mode == "manual"


def own_only(config):
    """True when a model may learn from the user's own records only and from no answer of the big model."""
    learn = (config.get("train") or {}).get("learn_from", "all")
    if learn not in ("all", "own"):
        raise ValueError('learn_from must be "all" or "own"')
    return learn == "own"


def check_of(group, folder):
    """The check of a group as written in the config, with the full path of a Python file."""
    check = group.get("check")
    return {"python": os.path.join(folder, os.path.expanduser(check["python"]))} if check and "python" in check else check


def policy(config, manual, redactor):
    """The settings that decide which model serves and who may call, for the audit log. They hold no key and their text is redacted."""
    big, hidden = config.get("big_model", {}), redactor.start()
    return dict(approve="manual" if manual else "auto", limit=config.get("limit", 0.05), hot_after=config.get("hot_after", 50),
                **{k: config.get(k) for k in ("team_keys", "calls_per_minute", "spend_per_day", "redact", "keep_days")},
                big_model={k: big.get(k) for k in ("base_url", "model")},
                groups=[{k: hidden.request(g.get(k)) for k in sorted(GROUP_KEYS)} for g in config.get("groups", [])],
                train=config.get("train") and {k: v for k, v in config["train"].items() if k != "args"})


def on_gpu(args):
    """frugl's arguments with the GPU of this computer, unless they name a backend."""
    gpu = {"darwin": "metal", "linux": "cuda"}.get(sys.platform)
    return args if gpu is None or "--backend" in args else ["--backend", gpu, *args]


def no_frugl(config):
    """Why frugl cannot train on this computer, or None if it can or is not asked to."""
    train = config.get("train")
    if not isinstance(train, dict) or "base" not in train or "cuda" not in on_gpu(train.get("args", [])):
        return None
    if not shutil.which("nvidia-smi") and not glob.glob("/dev/nvidia*") and not glob.glob("/dev/nvhost*"):  # nvhost: a Jetson
        return "there is no NVIDIA GPU here"
    if shutil.which("nvcc"):
        return None
    if shutil.which("nvcc", path=CUDA):
        return f'nvcc is not on the PATH (run export PATH="$PATH:{CUDA}" and start again)'
    return "there is no nvcc on the PATH, which comes with NVIDIA's CUDA toolkit"


def words_only(config):
    """The config without the training with frugl. A word model still learns."""
    return dict(config, train={k: v for k, v in config["train"].items() if k not in ("base", "after", "args")})


def base_of(config, folder):
    """The full path of the base model that the config names, or None."""
    base = (config.get("train") or {}).get("base")
    return base and os.path.realpath(os.path.join(folder, os.path.expanduser(base)))


def build(config, folder, admins=(), base=None):
    """Returns the proxy with its local servers started. Paths in the config are relative to `folder`. admins: for the audit log.

    base: the base model of the config, which stays also when this computer cannot train with it.
    """
    path = lambda p: os.path.join(folder, os.path.expanduser(p))
    known(config, KEYS, "the config")
    big = config.get("big_model", {})
    known(big, BIG_KEYS, "big_model")
    missing = [k for k in ("base_url", "model", "key_env") if k not in big]
    if missing:
        raise ValueError(f"big_model in the config needs {', '.join(missing)}")
    if type(big.get("plain_marks", False)) is not bool:
        raise ValueError("plain_marks of big_model must be true or false")
    if big["base_url"].startswith("https://api.example.com"):
        raise ValueError("base_url in the config is still the made-up one of the example. "
                         "Set it to the address of your big model, such as https://api.openai.com/v1")
    key_env, price, fixed = big["key_env"], price_of(big), headers_of(big)
    hourly = config.get("local_cost_per_hour")
    hourly = hourly if hourly is None else money(hourly, "local_cost_per_hour")
    key = read_key(key_env, path(big["key_file"]) if big.get("key_file") else None)
    if config.get("team_keys") and not key:
        raise ValueError("team_keys needs the big model's key in key_env or key_file, so that no team key goes on to the big model" +
                         (f". {key_env} is not set here. Run export {key_env}=... and start again" if key_env else ""))
    spend = config.get("spend_per_day")
    if spend is not None and (type(spend) not in (int, float) or spend <= 0):
        raise ValueError("spend_per_day must be a number of dollars, more than 0")
    if spend is not None and price is None:
        raise ValueError("spend_per_day needs big_model.price for the calls whose API reports no cost. Add the dollars for one million tokens "
                         'to big_model, such as "price": {"input": 2.5, "output": 10}')
    redactor, keep_days = redactor_of(config, folder), config.get("keep_days")
    check_match(config, redactor)
    keep_days = keep_days if keep_days is None else days_of(keep_days)
    state_dir, limit, manual = state_dir_of(config, folder), limit_of(config.get("limit", 0.05)), approve_of(config)
    frugl, settings, own = config.get("frugl", "frugl"), [], own_only(config)
    if os.sep in frugl:
        frugl = path(frugl)
    if not shutil.which(frugl) and ("base" in (config.get("train") or {}) or any(g.get("model") for g in config.get("groups", []))):
        raise ValueError(f"there is no program {frugl}. Install it with: brew install ambujone/tap/frugl. "
                         "Or set \"frugl\" in the config to the full path of the one that you downloaded")
    try:
        store = Store(state_dir)
    except ValueError as e:
        raise ValueError(f'{e}. Stop it first or set "state_dir" in this config to another folder') from None
    stop_leftovers(state_dir)
    clean(state_dir)  # it holds prompts, so it goes also when this config trains nothing
    for group in config.get("groups", []):
        known(group, GROUP_KEYS, "a group")
        check, model = check_of(group, folder), group.get("model")
        if model and not os.path.isdir(path(model)):
            raise ValueError(f"no model folder {path(model)}")
        if model and flag_of(group, "keep_rare"):
            raise ValueError("keep_rare works only with the word models that promptjit makes, so take model out of that group")
        settings.append(Settings(group.get("name"), group["match"], limit_of(group.get("limit", limit)), Guard(check),
                                 model and os.path.realpath(path(model)), check, group.get("small_system"), flag_of(group, "private"),
                                 flag_of(group, "no_hurry"), flag_of(group, "keep_rare")))
    train, trainer = config.get("train"), None
    if train is not None:
        known(train, TRAIN_KEYS, "train")
        if "base" not in train and {"after", "args"} & set(train):
            raise ValueError('after and args of train are for frugl and need "base", the folder of a base model')
    if train and "base" in train:
        if train.get("after", LATEST) < LATEST:
            raise ValueError(f"train needs at least {LATEST} messages, after is too small")
        if not os.path.isfile(os.path.join(path(train["base"]), "tokenizer.json")):
            raise ValueError(f"no base model in {path(train['base'])}. Step 2 of \"Let the tiny AI take over\" in the README downloads it. "
                             "Without train in the config promptjit starts with no model")
        if not any(name.endswith(".safetensors") for name in os.listdir(path(train["base"]))):
            raise ValueError(f"the base model in {path(train['base'])} has no weights. Download its model.safetensors too, as in step 2 of "
                             "\"Let the tiny AI take over\" in the README")
        trainer = Trainer(frugl, os.path.realpath(path(train["base"])), on_gpu(train.get("args", [])), state_dir, [key_env or ""])

    def new_local(folder):
        if WordModel.is_in(folder):
            return WordModel(folder)
        return Local(frugl, folder, on_gpu(config.get("frugl_args", [])), state_dir, config.get("local_timeout", 20), [key_env or ""])
    upstream = Big(big["base_url"], key, big.get("timeout", 120), fixed, big.get("plain_marks", False))
    proxy = Proxy(upstream, store, settings, Settings(None, "", limit, Guard(), None, None), new_local, config.get("hot_after", 50),
                  big["model"], trainer, None if train is None else (after_of(config), train.get("again_after", 500)), price=price, hourly=hourly,
                  spend_per_day=spend, redactor=redactor, keep_days=keep_days, state_dir=state_dir, manual=manual, own=own,
                  base=base or base_of(config, folder),
                  word_trainer=None if train is None else WordTrainer(state_dir, [key_env or ""]))
    proxy.note_settings(dict(policy(config, manual, redactor), **({"admins": admins} if admins else {})))
    return proxy


def warnings_of(config):
    """What would go wrong later without a word now."""
    big = config["big_model"]
    key_env = big["key_env"]
    if key_env and not os.environ.get(key_env) and not big.get("key_file"):
        yield f"{key_env} is not set here, so the big model gets the key that your app sends. To use your own set it and start again"
    small = "base" in (config.get("train") or {}) or any(g.get("model") for g in config.get("groups", []))
    if small and "cuda" in on_gpu(config.get("frugl_args", [])) and not shutil.which("nvcc"):
        if shutil.which("nvcc", path=CUDA):
            yield f'nvcc is in {CUDA} but that folder is not on the PATH. Stop promptjit, run export PATH="$PATH:{CUDA}" and start it again'
        else:
            yield "there is no nvcc on the PATH. It comes with NVIDIA's CUDA toolkit and frugl needs it for the GPU. A word model needs none"


def access_of(config, folder, host, no_auth):
    """Who may use promptjit. Beyond this computer it needs team keys or --no-auth."""
    keys, rate = config.get("team_keys"), config.get("calls_per_minute")
    if rate is not None and (type(rate) is not int or rate < 1):
        raise ValueError("calls_per_minute must be a whole number, 1 or more")
    if keys and no_auth:
        raise ValueError("--no-auth lets anyone in and does not go with team_keys")
    if not keys and not no_auth and not loopback(host):
        raise ValueError(f"--host {host} lets other computers in. Set team_keys in the config so that each call needs a key. "
                         "Or add --no-auth to let anyone who reaches it spend your big model")
    keys, admins = read_keys(os.path.join(folder, os.path.expanduser(keys))) if keys else (None, ())
    return Access(keys, loopback(host) and not keys, rate, admins)


def state_dir_of(config, folder):
    return os.path.join(folder, os.path.expanduser(config.get("state_dir", "~/.promptjit")))


def import_files(config, folder, args):
    """import FILE... for old logs, or import FILE --question COLUMN --answer COLUMN for a CSV or JSONL file of the user's own."""
    known(config, KEYS, "the config")
    paths, asked, rest = [], {}, iter(args)
    for arg in rest:
        if not arg.startswith("--"):
            paths.append(arg)
        elif arg in ("--question", "--answer", "--group", "--system"):
            asked[arg[2:]] = next(rest, "")
            if not asked[arg[2:]]:
                raise ValueError(f"{arg} needs a value")
        else:
            raise ValueError(f"import does not know {arg}")
    if not asked and not any(plain(p) for p in paths):
        return import_logs(config, folder, paths)
    if len(paths) != 1:
        raise ValueError("import takes one file of your own records at a time")
    if not {"question", "answer"} <= set(asked):
        names = ", ".join(n for n in records.columns(paths[0])[3] if n)
        raise ValueError(f"say which columns to learn from with --question COLUMN and --answer COLUMN. {paths[0]} has: {names}")
    if {"group", "system"} <= set(asked):
        raise ValueError("give --group or --system and not both")
    return import_records(config, folder, paths[0], asked)


def import_records(config, folder, path, asked):
    """Loads the rows of a CSV or JSONL file into the call log as the user's own records."""
    system = None
    if "system" in asked:
        with open(asked["system"], encoding="utf-8-sig") as f:
            system = f.read().rstrip("\n")
        if not system.strip():
            raise ValueError(f"{asked['system']} is empty")

    def settings_of(fixed):
        group = next((g for g in config.get("groups", []) if g.get("match", "") in fixed), {})
        return group.get("name"), Guard(check_of(group, folder)), flag_of(group, "private")
    own, after, redactor = own_only(config), after_of(config), redactor_of(config, folder)
    check_match(config, redactor)
    store = store_to_import(config, folder)
    try:
        added = records.load(store, path, asked["question"], asked["answer"], system, asked.get("group"), config.get("big_model", {}).get("model"),
                             redactor, settings_of, own, after)
    finally:
        store.close()
    if added:
        next_steps(config)


def store_to_import(config, folder):
    try:
        return Store(state_dir_of(config, folder))
    except ValueError as e:
        raise ValueError(f"{e}. Stop it first and then import") from None


def import_logs(config, folder, paths):
    """Loads the answers in old logs into the call log, so that the first training can use them."""
    groups = config.get("groups", [])
    group_of = lambda fixed: next((g for g in groups if g.get("match", "") in fixed), {})
    broken, left, private, redactor = [], collections.Counter(), [0], redactor_of(config, folder)
    check_match(config, redactor)
    store = store_to_import(config, folder)
    try:
        say_if_large(paths)
        calls = kept(read(paths, broken, left), redactor, lambda fixed: flag_of(group_of(fixed), "private"), private)
        added = check.load(store, calls, config.get("big_model", {}).get("model"), lambda fixed: group_of(fixed).get("name"),
                           after_of(config), own=own_only(config), left=left)
    finally:
        store.close()
    for line in broken:
        print(f"could not read {line}")
    if private[0]:
        print(f"Left out {check.count(private[0], 'call')} of private groups.")
    if added and own_only(config):
        print('No training uses these answers. learn_from is "own" and a log does not say who wrote them. They only show how the big model answers.')
    elif added:
        next_steps(config)


def next_steps(config):
    """What to do after an import."""
    train = config.get("train")
    if train is None:
        print('To train on them add "train": {}, after the first { of the config. A word model then learns from them with no GPU. '
              'It fits short answers such as labels.\n'
              'For other answers follow "Let the tiny AI take over" in the README.')
        return
    print(f"Start promptjit. A group trains by itself once it has {after_of(config):,} separate messages and the big model "
          f"answered {config.get('hot_after', 50)} new calls of it.")
    print(f"To train one now: {COMMAND} {sys.argv[1]} train GROUP")
    print("The small model still has to pass the trial on new calls before it answers any.")


def kept(calls, redactor, is_private, private):
    """The calls redacted as the proxy keeps them. Those of private groups are left out and counted in private[0]."""
    for call in calls:
        hidden = redactor.start()
        request = hidden.request(call.request)
        parts = prompts.split(request)
        if parts and is_private(parts[0]):
            private[0] += 1
            continue
        yield call._replace(request=request, answer=hidden.text(call.answer))


def delete(config, folder, args):
    """delete --all, or delete --group G and --before YYYY-MM-DD, one or both.

    A date removes the text of the calls before it and keeps their counts. A group alone removes all of it, every version of the
    model that promptjit trained for it and their reports. --all removes all calls, groups, trained models and reports.
    The audit log stays and gets a line first, so nothing is deleted without one.
    """
    if args[:1] == ["--person"] and len(args) >= 2 and args[2:] in ([], ["--yes"]):
        return delete_person(config, folder, args[1], bool(args[2:]))
    options = dict(zip(args[::2], args[1::2]))
    if args == ["--all"]:
        options = {}
    elif len(args) % 2 or not options or set(options) - {"--group", "--before"}:
        raise ValueError("delete needs --all, or --person TEXT with or without --yes, or --group G and --before YYYY-MM-DD, one or both")
    before = options.get("--before")
    if before is not None:
        try:
            before = time.mktime(time.strptime(before, "%Y-%m-%d"))
        except ValueError:
            raise ValueError("--before needs a date such as 2026-12-31") from None
    state_dir, store = store_to_delete(config, folder)
    try:
        groups = None if "--group" not in options else groups_of(store, config, options["--group"])
        Audit(os.path.join(state_dir, "audit.jsonl")).write("delete", groups=groups and sorted(groups), before=options.get("--before"))
        if before is not None:
            found = store.forget(before, groups)
            print(f"Removed the text of {check.count(found, 'call')} from before {options['--before']}. Their counts stay.")
            return
        states = store.groups()
        found = store.delete(groups)
    finally:
        store.close()
    folders = trained_folders(config, os.path.join(state_dir, "models"), groups, states)
    remove_files(state_dir, folders, groups)
    what = "all groups" if groups is None else f"{check.count(len(groups), 'group')}"
    print(f"Deleted {check.count(found, 'call')} of {what} and {check.count(len(folders), 'trained model')}.")


def store_to_delete(config, folder):
    """(state_dir, its Store)"""
    state_dir = state_dir_of(config, folder)
    try:
        return state_dir, Store(state_dir)
    except ValueError as e:
        raise ValueError(f"{e}. Stop it first and then delete") from None


def remove_files(state_dir, folders, groups):
    """Removes a training that was cut off, these folders of models and the reports of these groups. None stands for all groups."""
    for path in [os.path.join(state_dir, "training")] + folders:
        if os.path.isdir(path):
            shutil.rmtree(path)
    reports = os.path.join(state_dir, "reports")  # of the models from the config. The others have theirs in their folder
    for file in os.listdir(reports) if os.path.isdir(reports) else []:
        if groups is None or file.rpartition("-v")[0] in groups:
            os.remove(os.path.join(reports, file))


def delete_person(config, folder, person, sure):
    """delete --person TEXT: removes the text of every call that holds it and every model that may have learned from one. sure: without a question.

    A group is deleted as a whole when the system prompt of all its calls holds it. The counts of the other calls stay. The
    text goes last, so after a stop in the middle the same command still finds what is left.
    """
    holds, now = holder(person), time.time()
    state_dir, store = store_to_delete(config, folder)
    try:
        found, states = store.find(holds), store.groups()
        for name, state in states.items():
            state.setdefault("versions", [])  # an older promptjit kept none
            other = holds(state["fixed"]) and store.request_without(name, found.get(name, {}))
            if other:  # calls of one group differ in the numbers of their prompt
                state.update(fixed=prompts.split(json.loads(other))[0], no_line=False)
        whole = [name for name, state in states.items() if holds(state["fixed"])]
        gone, scrubbed = {path for name in whole for path in made_for(config, state_dir, name, states)}, []
        for name in set(states) - set(whole):
            state, first = states[name], min(found.get(name, {}).values(), default=math.inf)
            learned = {path for path, made in made_for(config, state_dir, name, states).items()
                       if first < math.inf and made >= first or listed(path, person, holds)}
            if scrub(state, holds):
                scrubbed.append(name)
            if learned:
                gone |= learned
                group = Group.load(state["group"])
                learned = {v["folder"] for v in state["versions"] if here(os.path.join(state_dir, "models"), v) in learned} | learned
                if versions.retire(state["versions"], group, state["trained"], learned, "it may have learned from a call that was deleted", now):
                    state.update(trained=None, training=None, word_training=None, before_wait=0)  # the next training starts with what is left
                state["group"] = vars(group)
        calls = [call for name in found for call in found[name]]
        models = os.path.join(state_dir, "models")
        # A folder that promptjit made for a group that it no longer knows, such as one from before the state folder moved
        lost = {path for path in trained_folders(config, models, None, states) if versions.MADE.search(path)}
        lost -= {path for name in states for path in made_for(config, state_dir, name, states)}
        gone |= {path for path in lost if (calls or listed(path, person, holds)) and os.path.realpath(path) not in brought(states)}
        used = [model for model in [*(g.get("model") for g in config.get("groups", [])), (config.get("train") or {}).get("base")] if model
                and os.path.realpath(os.path.join(folder, os.path.expanduser(model))) in map(os.path.realpath, gone)]
        if used:
            raise ValueError(f"the model {used[0]} in your config may have learned from these calls. Take it out of the config and run this again. "
                             "Nothing was deleted")
        print(f"Found {check.count(len(calls), 'call')} in {check.count(len(found), 'prompt')}.")
        if whole:
            print(f"{check.count(len(whole), 'system prompt holds', 'system prompts hold')} it too. "
                  f"{check.count(store.size(whole), 'call')} with such a prompt will be deleted with their counts.")
        if gone:
            print(f"{check.count(len(gone), 'tiny AI', 'tiny AIs')} may have learned from these calls and will be deleted. The big AI answers until "
                  "promptjit has trained a new one from what is left.")
        if redactor_of(config, folder).start().text(person) != person:
            print("Note: promptjit puts a placeholder in place of such a value before it stores a call. So it cannot find the calls that held it. "
                  "Run this again with the name and all else that your prompts say about the person.")
        reports = [path for path in glob.glob(os.path.join(glob.escape(state_dir), "reports", "*")) if in_file(path, holds)]
        some = bool(calls or whole or gone or scrubbed or reports)
        if some and not sure and not agreed():
            return print("Nothing was deleted.")
        Audit(os.path.join(state_dir, "audit.jsonl")).write("delete", groups=sorted({*found, *whole, *scrubbed}), before=None, person=True, calls=len(calls))
        for name in set(states) - set(whole):
            store.save(name, states[name])
        remove_files(state_dir, sorted(gone), whole)
        for path in filter(os.path.exists, reports):  # promptjit writes one again when its model changes
            os.remove(path)
        if whole:
            store.delete(whole)
        store.erase(calls, {name: state for name, state in states.items() if name not in whole})
    finally:
        store.close()
    if some:
        print(f"Removed the text of {check.count(len(calls), 'call')} and {check.count(len(gone), 'tiny AI', 'tiny AIs')}.")
    for name in ("audit.jsonl", os.path.join("models", "*", "report.*")):
        for path in glob.glob(os.path.join(glob.escape(state_dir), name)):
            if in_file(path, holds):
                print(f"Note: {path} still holds it, because your config or the name of a folder does. Delete it yourself if it has to go.")


def in_file(path, holds):
    with open(path, encoding="utf-8", errors="replace") as f:
        return any(map(holds, f))


def agreed():
    try:
        return input("Delete them? This cannot be undone. [y/N] ").strip().lower() in ("y", "yes")
    except (EOFError, KeyboardInterrupt, RuntimeError):  # Python raises the last one when there is no input at all
        print("\nNobody said yes. Add --yes to delete without the question.")


def made_for(config, state_dir, name, states):
    """{folder: when it was made} of the models that promptjit trained for a group. An infinite time stands for one that nobody knows."""
    state, models = states[name], os.path.join(state_dir, "models")
    made = {here(models, v): v["made"] for v in state.get("versions", []) if v["source"] == "trained"}  # also one that another group uses
    known = trained_folders(config, models, {name: prompt_name(config, state["fixed"]) or name}, states)
    known = {path for path in known if os.path.realpath(path) not in brought(states)}
    return {path: made.get(path, math.inf) for path in {*known, *filter(os.path.isdir, made)}}


def here(models, version):
    """The folder of a version that promptjit trained, also when the state folder had another path then."""
    return os.path.join(models, os.path.basename(version["folder"]))


def brought(states):
    """The folders of the models that the user brought."""
    return {os.path.realpath(v["folder"]) for state in states.values() for v in state.get("versions", []) if v["source"] == "config"}


def trained_folders(config, models, groups, states):
    """The folders in `models` of all versions that promptjit trained for these groups. None stands for all groups."""
    found = os.listdir(models) if os.path.isdir(models) else []
    if groups is None:
        return sorted(os.path.join(models, f) for f in found if os.path.isdir(os.path.join(models, f)))
    slug = lambda name: re.sub(r"\W+", "-", name)
    names = {slug(n) for n in groups.values()}
    others = {slug(g["name"]) for g in config.get("groups", []) if g.get("name")} - names
    folders, used = set(), set()  # used: by groups that stay
    for name, state in states.items():
        known = {state.get("trained")} | {v["folder"] for v in state.get("versions", [])}
        (folders if name in groups else used).update(os.path.join(models, os.path.basename(f)) for f in known
                                                      if f and os.path.realpath(os.path.dirname(f)) == os.path.realpath(models))
    for f in found:  # a folder that no state names, such as one of a training that failed
        name = versions.MADE.sub("", f)  # older promptjits gave the folder no version
        if name in names or name not in others and re.sub(r"-v\d+$", "", name) in names:
            folders.add(os.path.join(models, f))
    return sorted(f for f in folders - used if os.path.isdir(f))


def prompt_name(config, fixed):
    """The name that the config gives the group of this system prompt, or None."""
    return next((g.get("name") for g in config.get("groups", []) if g.get("match", "") in fixed), None)


def write_report(config, folder, file="report.html"):
    """report [FILE]: writes one HTML page on the last 30 days that opens without a server. When it fails the file stays as it was."""
    known(config, KEYS, "the config")
    if not file.endswith(".html"):
        raise ValueError(f"the page needs a name that ends with .html and not {file}")
    hourly = config.get("local_cost_per_hour")
    page = report.make(state_dir_of(config, folder), lambda fixed: prompt_name(config, fixed), price_of(config.get("big_model", {})),
                       hourly if hourly is None else money(hourly, "local_cost_per_hour"), print)
    part = f"{file}.part"
    try:
        with open(part, "w", encoding="utf-8", errors="replace") as f:
            f.write(page)
        os.replace(part, file)
    except OSError as e:
        if os.path.isfile(part):
            os.remove(part)
        raise ValueError(f"cannot write {file}: {e.strerror}") from None
    print(f"Wrote {os.path.abspath(file)}. Open it in a browser, print it or send it.")


def groups_of(store, config, wanted):
    """{id: name} of the logged groups with the id `wanted` or the name `wanted` in the config."""
    fixed = {name: state["fixed"] for name, state in store.groups().items()}
    fixed.update({name: prompts.split(json.loads(request))[0] for name, request in store.imported_groups().items()})
    named = lambda text: prompt_name(config, text)
    found = {name: named(text) or name for name, text in fixed.items() if wanted in (name, named(text))}
    if not found:
        raise ValueError(f"no group {wanted}, give one id or name of: {', '.join(fixed) or 'none logged'}")
    return found


def say_if_large(paths):
    size = sum(os.path.getsize(path) for path in paths)
    if size >= LARGE:
        print(f"Reading {size / 1e6:,.0f} MB. This can take a minute.", flush=True)


def check_logs(args):
    """check [--price [MODEL] IN OUT] [--days N] FILE... or --sample: IN and OUT are the dollars for one million tokens of all models or of
    MODEL, N the days that the log holds.

    check RECORDS --question COLUMN --answer COLUMN tries the user's own records.
    """
    if {"--question", "--answer"} & set(args):
        return check_records(args)
    price = days = None
    own = {}
    while "--price" in args:
        at = args.index("--price")
        given = args[at + 1:at + 4]
        try:
            named = not number(given[0])
            found = {k: money(float(v), "--price") for k, v in zip(("input", "output"), (given[named], given[named + 1]))}
        except (IndexError, ValueError):
            raise ValueError("--price needs two numbers, the dollars for one million tokens in and out, such as --price 2.50 10. "
                             "For one model give its name first, such as --price my-model 2.50 10") from None
        if named:
            own[given[0]] = found
        else:
            price = found
        args = args[:at] + args[at + 3 + named:]
    if "--days" in args:
        at = args.index("--days")
        try:
            days = float(args[at + 1])
        except (IndexError, ValueError):
            days = 0
        if not 0 < days < float("inf"):
            raise ValueError("--days needs the number of days that your log holds, such as --days 30")
        args = args[:at] + args[at + 2:]
    if args == ["--sample"]:
        args = [check.SAMPLE]
    elif "--sample" in args:
        raise ValueError("--sample takes no file")
    unknown = [arg for arg in args if arg.startswith("--")]
    if unknown:
        raise ValueError(f"check does not know {unknown[0]}")
    if not args:
        raise ValueError(f"give a file with old calls, such as: {COMMAND} check calls.jsonl. Or try made-up calls: {COMMAND} check --sample")
    broken, left = [], collections.Counter()
    say_if_large(args)
    check.check(read(args, broken, left), broken, args, price, days=days, left=left, own=own)


def check_records(args):
    paths, asked, rest = [], {}, iter(args)
    for arg in rest:
        if arg in ("--question", "--answer"):
            asked[arg] = next(rest, "")
        else:
            paths.append(arg)
    if len(paths) != 1 or paths[0].startswith("--") or not all(asked.get(k) for k in ("--question", "--answer")):
        raise ValueError(f"give one file of your own records and its two columns, such as: {COMMAND} check records.csv --question text --answer label")
    records.check(paths[0], asked["--question"], asked["--answer"])


def new(args):
    """new ADDRESS MODEL: writes the first config. The big model answers every call until training is set up."""
    if len(args) != 2 or not args[0].startswith(("http://", "https://")):
        raise ValueError(f"give the address and the name of your big model, such as: {COMMAND} new https://openrouter.ai/api/v1 openai/gpt-4o-mini")
    address = args[0].rstrip("/").removesuffix("/chat/completions")
    config = dict(port=8400, big_model=dict(base_url=address, model=args[1], key_env="BIG_MODEL_API_KEY"))
    try:
        with open(CONFIG, "x") as f:
            f.write(json.dumps(config, indent=2) + "\n")
    except FileExistsError:
        raise ValueError("my-config.json is here already. Change it by hand or move it away first") from None
    except PermissionError:
        raise ValueError(f"{CONFIG} cannot be written in this folder. Run it in a folder of your own") from None
    print(f"Wrote my-config.json. Now set your key and start promptjit:\n\n  export BIG_MODEL_API_KEY=...\n  {COMMAND} my-config.json\n\n"
          "Then point your app at http://127.0.0.1:8400/v1")


def server_check(args):
    """server-check ADDRESS MODEL: can a stranger's text pose as a system message on this server?"""
    if len(args) != 2 or not args[0].startswith(("http://", "https://")):
        raise ValueError(f"give the address of the server and the name of a model, such as: {COMMAND} server-check http://127.0.0.1:11434/v1 qwen3:0.6b")
    found = spoof.run(args[0].rstrip("/").removesuffix("/chat/completions"), args[1], read_key("BIG_MODEL_API_KEY", None))
    real = [mark for mark, verdict in found.items() if verdict == "real"]
    if not real:
        print(f"None of the {len(found)} marks that this check knows became a real one. A text can still ask the AI for something else in plain words.")
        return
    print(f"A stranger's text can pose as a system message here. The server reads these as real marks:\n\n  {'  '.join(real)}\n\n"
          "To get them to your server as plain text put promptjit in front of it with \"plain_marks\": true in big_model.\n"
          "A text can still ask the AI for something else in plain words.")
    sys.exit(1)


def ask(host, port, method, path, value=None):
    """Asks the running promptjit and returns its reply. A promptjit with team keys needs one in PROMPTJIT_KEY."""
    host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    connection = http.client.HTTPConnection(host, port, timeout=10)
    key = os.environ.get("PROMPTJIT_KEY")
    try:
        connection.request(method, path, None if value is None else json.dumps(value), {"Authorization": f"Bearer {key}"} if key else {})
        reply = json.loads(connection.getresponse().read())
    except OSError:
        sys.exit(f"promptjit: nothing runs on port {port}, start promptjit first")
    if reply.get("error", {}).get("code") == "invalid_api_key":
        sys.exit("promptjit: this promptjit needs a team key. Put one in the environment as PROMPTJIT_KEY")
    if reply.get("error", {}).get("code") == "admin_key_required":
        sys.exit(f"promptjit: {reply['error']['message']}. Put the key of such a team in the environment as PROMPTJIT_KEY")
    if "error" in reply:
        sys.exit(f"promptjit: {reply['error']['message']}")
    return reply


def control(host, port, command, args):
    """train, approve, rollback and models talk to the promptjit that runs."""
    if command == "train":
        reply = ask(host, port, "POST", "/train", dict(group=(args or [None])[0]))
        return print(f"training of group {reply['group']} is queued, see /status")
    if command == "approve":
        reply = ask(host, port, "POST", "/approve", dict(group=(args or [None])[0]))
        return print(f"version {reply['version']} of group {reply['group']} serves now")
    if command == "rollback":
        to = None
        if "--to" in args:
            at = args.index("--to")
            to, args = (args + [""])[at + 1], args[:at] + args[at + 2:]
            if to != "big" and not to.isdigit():
                sys.exit("promptjit: --to needs a version number or big")
            to = to if to == "big" else int(to)
        reply = ask(host, port, "POST", "/rollback", dict(group=(args or [None])[0], to=to))
        if reply["version"] == "big":
            says = "the big model answers all calls. The next model waits for approve"
        elif reply["phase"] == "live":
            says = f"version {reply['version']} serves now"
        else:
            says = f"the settings changed since version {reply['version']} served, so it starts a new trial"
        return print(f"group {reply['group']}: {says}")
    for group in ask(host, port, "GET", "/models")["groups"]:
        print(f"{group['name']} ({group['id']}): {group['phase']}" + (f", version {group['version']}" if group["version"] else "") +
              (", the next model waits for approval" if group["held"] else ""))
        for v in group["versions"]:
            trial = v["trial"]
            proof = f"trial {100 * trial['rate']:.1f}% wrong, bound {100 * trial['bound']:.1f}%, limit {100 * trial['limit']:g}%" if trial else "no trial passed"
            print(f"  version {v['version']}: {v['status']}, made {time.strftime('%Y-%m-%d %H:%M', time.localtime(v['made']))}, {proof}")
            print(f"    {v['folder']}" + (f"\n    report {v['report']}.md" if v["report"] else ""))


def check_audit(config, folder, args):
    """audit verify [HASH]: shows if a line of the audit log was changed, added or removed."""
    if args[:1] != ["verify"] or len(args) > 2:
        sys.exit(USAGE)
    path = os.path.join(state_dir_of(config, folder), "audit.jsonl")
    lines, last, problems = verify(path, (args[1:] or [None])[0])
    for problem in problems:
        print(problem)
    print(f"{lines} lines. The hash of the last one is {last}")
    if problems:
        sys.exit(1)
    print("The chain is whole. Keep the hash elsewhere and give it to a later verify to show that no line at the end was removed.")


def options(args):
    """Takes --host HOST, --no-auth, --keep-days N and --approve MODE out of the arguments.

    Returns (args, host, no_auth, keep_days, mode).
    """
    rest, host, no_auth, keep_days, mode = [], "127.0.0.1", False, None, None
    it = iter(args)
    for arg in it:
        if arg == "--host":
            host = next(it, None)
            if not host:
                sys.exit("promptjit: --host needs an address, such as 0.0.0.0 for all")
        elif arg == "--no-auth":
            no_auth = True
        elif arg == "--keep-days":
            keep_days = next(it, "")
        elif arg == "--approve":
            mode = next(it, "")
        else:
            rest.append(arg)
    return rest, host, no_auth, keep_days, mode


def main():
    if sys.argv[1:2] == ["import"]:
        sys.argv.insert(1, CONFIG)
    args, host, no_auth, keep_days, mode = sys.argv[1:], "127.0.0.1", False, None, None
    if args[:1] == ["help"] or {"--help", "-h"} & set(args):
        return print(START + USAGE, end="")
    if not args:
        sys.exit(START + f"All commands: {COMMAND} --help")
    if args == ["--version"]:
        return print(f"promptjit {__version__}")
    if args[:1] == ["demo"]:
        return demo.main(args[1:])
    if args[:1] not in (["check"], ["server-check"]):
        args, host, no_auth, keep_days, mode = options(args)
    command = args[0] if args[:1] in (["check"], ["new"], ["server-check"]) else (args[1:2] or [None])[0]
    fits = {None: len(args) == 1, "train": len(args) <= 3, "approve": len(args) <= 3, "rollback": len(args) <= 5, "models": len(args) == 2,
            "report": len(args) <= 3, "import": len(args) >= 3, "audit": len(args) >= 3, "delete": len(args) >= 3, "check": True, "new": True, "server-check": True}
    if args and args[0].endswith(".json") and command not in fits:
        sys.exit(f"promptjit: there is no command {command}\n{USAGE}")
    if not args or args[0].startswith("-") or not fits.get(command) or mode is not None and command:
        sys.exit(USAGE)
    try:
        if args[0] == "check":
            try:
                check_logs(args[1:])
                sys.stdout.flush()
            except BrokenPipeError:  # the reader, such as head, had enough
                os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
            return
        if args[0] == "new":
            return new(args[1:])
        if args[0] == "server-check":
            return server_check(args[1:])
        with open(args[0]) as f:
            try:
                config = json.load(f)
            except json.JSONDecodeError as e:
                raise ValueError(f"{args[0]} is not JSON: {e}") from None
        folder = os.path.dirname(os.path.abspath(args[0]))
        whole, why = config, no_frugl(config)  # whole: with the base model, which stays also when nothing here can train with it
        if why:  # a training with frugl would fail after the calls are collected
            config = words_only(config)
        if command == "import":
            return import_files(config, folder, args[2:])
        if command == "audit":
            return check_audit(config, folder, args[2:])
        if command == "report":
            return write_report(config, folder, *args[2:])
        if command == "delete":
            return delete(whole, folder, args[2:])
        if command:
            return control(host, config.get("port", 8400), command, args[2:])
        if keep_days is not None:
            config["keep_days"] = keep_days
        if mode is not None:
            config["approve"] = mode
        access = access_of(config, folder, host, no_auth)
        proxy = build(config, folder, access.admins, base_of(whole, folder))
    except FileNotFoundError as e:
        sys.exit(f"promptjit: there is no file {e.filename}" + (
            f". Go to its folder, name your config before the command or make one with: {COMMAND} new ADDRESS MODEL" if e.filename == CONFIG else
            f". Give the path of your own log. Or try made-up calls: {COMMAND} check --sample" if command == "check" else ""))
    except IsADirectoryError as e:
        sys.exit(f"promptjit: {e.filename} is a folder. Give a file in it")
    except (OSError, ValueError, KeyError, sqlite3.Error) as e:
        sys.exit(f"promptjit: {e if not isinstance(e, KeyError) else f'the config has no {e}'}")
    try:
        server = serve(proxy, config.get("port", 8400), host, access)
    except OSError as e:
        proxy.close()
        if e.errno == errno.EADDRINUSE:
            sys.exit(f"promptjit: port {config.get('port', 8400)} is taken by another program. Stop it or set \"port\" in {args[0]} to another "
                     "number, such as 8402")
        sys.exit(f"promptjit: {e}")

    # An exception raised in the handler itself can land in a callback of Python, which drops it. So the handler takes a note of the signal
    stopped = []
    for number in (signal.SIGTERM, signal.SIGINT):
        signal.signal(number, lambda number, _: stopped.append(number))

    def at_once():
        """Whether a Ctrl-C came after the signal that began the stop. A second SIGTERM may be a copy of the first."""
        return stopped.count(signal.SIGINT) > (signal.SIGTERM not in stopped)

    def stop():
        if stopped:
            raise KeyboardInterrupt
    server.service_actions = stop
    where = f"[{host}]" if ":" in host else host
    here = "127.0.0.1" if host in ("0.0.0.0", "::") else where  # a browser cannot open every address at once
    print(f"promptjit at http://{where}:{server.server_port}/v1, dashboard at http://{here}:{server.server_port}, Ctrl-C stops it", flush=True)
    if access.keys:
        print(f"Each call needs the key of a team in {config['team_keys']}", flush=True)
        print(f"Only these may train, approve and roll back: {', '.join(access.admins)}" if access.admins else
              "Every team may train, approve and roll back. To limit that put the word admin after a key", flush=True)
    if why:
        print(f"Note: {why}, so frugl trains nothing. A word model learns instead. It fits short answers such as labels", flush=True)
    if "train" not in config:  # taking it out stops the trainings alone
        for group, name in proxy.serving().items():
            print(f"Note: a small model that was trained before still answers calls of \"{' '.join(name.split())[:60]}\". To stop it run: "
                  f"{COMMAND} {args[0]} rollback {group} --to big", flush=True)
        for group, (name, version) in proxy.kept_paused().items():
            print(f"Note: the small model for \"{' '.join(name.split())[:60]}\" is paused and stays so. The big model answers all calls. "
                  f"To use the small one again run: {COMMAND} {args[0]} rollback {group} --to {version}", flush=True)
    for warning in warnings_of(config):
        print(f"Note: {warning}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        proxy.finish(STOP, at_once)  # new calls wait in the queue of the socket, and their clients ask again once it closes
        signal.signal(signal.SIGINT, signal.default_int_handler)
        server.server_close()
        proxy.close()
    with contextlib.suppress(OSError):
        sys.stdout.flush()
    os._exit(0)  # Python would wait for the thread of a check that the big model never answers


if __name__ == "__main__":
    main()
