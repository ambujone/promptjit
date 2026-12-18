"""python3 -m promptjit config.json [--host HOST] [--no-auth] [--keep-days N] [train [group] | import FILE...]
       python3 -m promptjit config.json delete --all | delete [--group GROUP] [--before YYYY-MM-DD]
       python3 -m promptjit check [--price IN OUT] FILE...
"""
import http.client
import json
import os
import re
import shutil
import signal
import sys
import time

from . import check, prompts
from .access import Access, loopback, read_keys
from .big import Big, read_key
from .guard import Guard
from .local import Local, stop_leftovers
from .logs import Call, read
from .proxy import Proxy, Settings, serve
from .redact import Redactor, read_patterns
from .store import Store
from .train import AFTER, LATEST, Trainer

KEYS = {"port", "state_dir", "big_model", "frugl", "frugl_args", "local_timeout", "hot_after", "limit", "groups", "train", "local_cost_per_hour",
        "team_keys", "calls_per_minute", "spend_per_day", "redact", "keep_days", "approve"}
BIG_KEYS = {"base_url", "model", "key_env", "key_file", "timeout", "price"}
GROUP_KEYS = {"name", "match", "model", "limit", "check", "small_system", "private"}
TRAIN_KEYS = {"base", "after", "again_after", "args"}


def known(found, keys, where):
    if set(found) - keys:
        raise ValueError(f"{where} has unknown settings: {', '.join(sorted(set(found) - keys))}")


def limit_of(value):
    if not 0.01 <= value <= 0.2:
        raise ValueError("limit must be from 0.01 to 0.2")
    return value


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
    if not isinstance(price, dict) or set(price) != {"input", "output"}:
        raise ValueError('big_model.price needs "input" and "output", the dollars for one million tokens')
    return {k: money(v, f"big_model.price.{k}") for k, v in price.items()}


def days_of(value):
    """The days that calls keep their text."""
    if type(value) not in (int, str) or not str(value).isdigit() or int(value) < 1:
        raise ValueError("keep_days must be a whole number of days, 1 or more")
    return int(value)


def private_of(group):
    """True for a group whose calls are not logged."""
    if type(group.get("private", False)) is not bool:
        raise ValueError("private of a group must be true or false")
    return group.get("private", False)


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


def approve_of(config):
    """True when a model that passed its trial waits for `approve`."""
    mode = config.get("approve", "auto")
    if mode not in ("auto", "manual"):
        raise ValueError('approve must be "auto" or "manual"')
    return mode == "manual"


def policy(config, manual):
    """The settings that decide which model serves and who may call, for the audit log. They hold no key."""
    big = config.get("big_model", {})
    return dict(approve="manual" if manual else "auto", limit=config.get("limit", 0.05), hot_after=config.get("hot_after", 50),
                **{k: config.get(k) for k in ("team_keys", "calls_per_minute", "spend_per_day", "redact", "keep_days")},
                big_model={k: big.get(k) for k in ("base_url", "model")},
                groups=[{k: g.get(k) for k in sorted(GROUP_KEYS)} for g in config.get("groups", [])],
                train={k: v for k, v in (config.get("train") or {}).items() if k != "args"} or None)


def build(config, folder):
    """Returns the proxy with its local servers started. Paths in the config are relative to `folder`."""
    path = lambda p: os.path.join(folder, os.path.expanduser(p))
    known(config, KEYS, "the config")
    big = config.get("big_model", {})
    known(big, BIG_KEYS, "big_model")
    missing = [k for k in ("base_url", "model", "key_env") if k not in big]
    if missing:
        raise ValueError(f"big_model in the config needs {', '.join(missing)}")
    key_env, price = big["key_env"], price_of(big)
    hourly = config.get("local_cost_per_hour")
    hourly = hourly if hourly is None else money(hourly, "local_cost_per_hour")
    key = read_key(key_env, path(big["key_file"]) if big.get("key_file") else None)
    if config.get("team_keys") and not key:
        raise ValueError("team_keys needs the big model's key in key_env or key_file, so that no team key goes on to the big model")
    spend = config.get("spend_per_day")
    if spend is not None and (type(spend) not in (int, float) or spend <= 0):
        raise ValueError("spend_per_day must be a number of dollars, more than 0")
    if spend is not None and price is None:
        raise ValueError("spend_per_day needs big_model.price for the calls whose API reports no cost")
    redactor, keep_days = redactor_of(config, folder), config.get("keep_days")
    keep_days = keep_days if keep_days is None else days_of(keep_days)
    state_dir, limit, manual = state_dir_of(config, folder), limit_of(config.get("limit", 0.05)), approve_of(config)
    frugl, settings = config.get("frugl", "frugl"), []
    if os.sep in frugl:
        frugl = path(frugl)
    if not shutil.which(frugl) and (config.get("train") or any(g.get("model") for g in config.get("groups", []))):
        raise ValueError(f"there is no program {frugl}. Set \"frugl\" in the config to the full path of frugl")
    store = Store(state_dir)
    stop_leftovers(state_dir)
    metal = ["--backend", "metal"] if sys.platform == "darwin" else []
    for group in config.get("groups", []):
        known(group, GROUP_KEYS, "a group")
        check, model = group.get("check"), group.get("model")
        if check and "python" in check:
            check = {"python": path(check["python"])}
        if model and not os.path.isdir(path(model)):
            raise ValueError(f"no model folder {path(model)}")
        settings.append(Settings(group.get("name"), group["match"], limit_of(group.get("limit", limit)), Guard(check),
                                 model and os.path.realpath(path(model)), check, group.get("small_system"), private_of(group)))
    train, trainer = config.get("train"), None
    if train is not None:
        known(train, TRAIN_KEYS, "train")
        if train.get("after", LATEST) < LATEST:
            raise ValueError(f"train needs at least {LATEST} messages, after is too small")
        if not os.path.isfile(os.path.join(path(train["base"]), "tokenizer.json")):
            raise ValueError(f"no model folder {path(train['base'])}")
        trainer = Trainer(frugl, os.path.realpath(path(train["base"])), train.get("args", metal), state_dir, [key_env or ""])

    def new_local(folder):
        return Local(frugl, folder, config.get("frugl_args", metal), state_dir, config.get("local_timeout", 20), [key_env or ""])
    upstream = Big(big["base_url"], key, big.get("timeout", 120))
    proxy = Proxy(upstream, store, settings, Settings(None, "", limit, Guard(), None, None), new_local, config.get("hot_after", 50),
                  big["model"], trainer, (train.get("after", AFTER), train.get("again_after", 500)) if train else None, price=price, hourly=hourly,
                  spend_per_day=spend, redactor=redactor, keep_days=keep_days, state_dir=state_dir, manual=manual)
    proxy.note_settings(policy(config, manual))
    return proxy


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
    keys = keys and read_keys(os.path.join(folder, os.path.expanduser(keys)))
    return Access(keys or None, loopback(host) and not keys, rate)


def state_dir_of(config, folder):
    return os.path.join(folder, os.path.expanduser(config.get("state_dir", "~/.promptjit")))


def import_logs(config, folder, paths):
    """Loads the answers in old logs into the call log, so that the first training can use them."""
    known(config, KEYS, "the config")
    groups = config.get("groups", [])
    group_of = lambda fixed: next((g for g in groups if g.get("match", "") in fixed), {})
    broken, private, train, redactor = [], [0], config.get("train"), redactor_of(config, folder)
    try:
        store = Store(state_dir_of(config, folder))
    except ValueError as e:
        raise ValueError(f"{e}. Stop it first and then import") from None
    try:
        calls = kept(read(paths, broken), redactor, lambda fixed: private_of(group_of(fixed)), private)
        added = check.load(store, calls, config.get("big_model", {}).get("model"), lambda fixed: group_of(fixed).get("name"),
                           (train or {}).get("after", AFTER))
    finally:
        store.close()
    for line in broken:
        print(f"could not read {line}")
    if private[0]:
        print(f"Left out {check.count(private[0], 'call')} of private groups.")
    if not added:
        return
    if train is None:
        print("Add a train part to the config so that promptjit can train on them.")
        return
    print(f"Start promptjit. A group trains by itself once it has {train.get('after', AFTER):,} separate messages and the big model "
          f"answered {config.get('hot_after', 50)} new calls of it.")
    print(f"To train one now: python3 -m promptjit {sys.argv[1]} train GROUP")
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
        yield Call(request, hidden.text(call.answer), call.usage, call.cost)


def delete(config, folder, args):
    """delete --all, or delete --group G and --before YYYY-MM-DD, one or both.

    A date removes the text of the calls before it and keeps their counts. A group alone removes all of it and the models that
    promptjit trained for it. --all removes all calls, groups and trained models.
    """
    options = dict(zip(args[::2], args[1::2]))
    if args == ["--all"]:
        options = {}
    elif len(args) % 2 or not options or set(options) - {"--group", "--before"}:
        raise ValueError("delete needs --all, or --group G and --before YYYY-MM-DD, one or both")
    before = options.get("--before")
    if before is not None:
        try:
            before = time.mktime(time.strptime(before, "%Y-%m-%d"))
        except ValueError:
            raise ValueError("--before needs a date such as 2026-12-31") from None
    state_dir = state_dir_of(config, folder)
    try:
        store = Store(state_dir)
    except ValueError as e:
        raise ValueError(f"{e}. Stop it first and then delete") from None
    try:
        groups = None if "--group" not in options else groups_of(store, config, options["--group"])
        if before is not None:
            found = store.forget(before, groups)
            print(f"Removed the text of {check.count(found, 'call')} from before {options['--before']}. Their counts stay.")
            return
        states = store.groups()
        found = store.delete(groups)
    finally:
        store.close()
    models = os.path.join(state_dir, "models")
    names = None if groups is None else {re.sub(r"\W+", "-", n) for n in groups.values()}
    folders = [os.path.join(models, f) for f in (os.listdir(models) if os.path.isdir(models) else [])
               if names is None or re.sub(r"-\d{8}-\d{6}(\.part)?$", "", f) in names]
    trained = {name: state.get("trained") for name, state in states.items()}
    folders += [t for name, t in trained.items() if (groups is None or name in groups) and t and os.path.dirname(t) == models]
    used = {t for name, t in trained.items() if groups is not None and name not in groups}  # by groups that stay
    folders = sorted(f for f in set(folders) - used if os.path.isdir(f))
    for path in [os.path.join(state_dir, "training")] + folders:
        if os.path.isdir(path):
            shutil.rmtree(path)
    what = "all groups" if groups is None else f"{check.count(len(groups), 'group')}"
    print(f"Deleted {check.count(found, 'call')} of {what} and {check.count(len(folders), 'trained model')}.")


def groups_of(store, config, wanted):
    """{id: name} of the logged groups with the id `wanted` or the name `wanted` in the config."""
    fixed = {name: state["fixed"] for name, state in store.groups().items()}
    fixed.update({name: prompts.split(json.loads(request))[0] for name, request in store.imported_groups().items()})
    named = lambda text: next((g.get("name") for g in config.get("groups", []) if g.get("match", "") in text), None)
    found = {name: named(text) or name for name, text in fixed.items() if wanted in (name, named(text))}
    if not found:
        raise ValueError(f"no group {wanted}, give one id or name of: {', '.join(fixed) or 'none logged'}")
    return found


def check_logs(args):
    """check [--price IN OUT] FILE...: IN and OUT are the dollars for one million tokens."""
    price = None
    if args[:1] == ["--price"]:
        try:
            price = dict(input=float(args[1]), output=float(args[2]))
        except (IndexError, ValueError):
            raise ValueError("--price needs two numbers: the dollars for one million tokens in and out") from None
        price, args = {k: money(v, "--price") for k, v in price.items()}, args[3:]
    if not args:
        raise ValueError("give the log files to check")
    broken = []
    check.check(read(args, broken), broken, args, price)


def ask_to_train(host, port, group):
    """Tells the running promptjit to start a training. A promptjit with team keys needs one in PROMPTJIT_KEY."""
    host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    connection = http.client.HTTPConnection(host, port, timeout=10)
    key = os.environ.get("PROMPTJIT_KEY")
    try:
        connection.request("POST", "/train", json.dumps(dict(group=group)), {"Authorization": f"Bearer {key}"} if key else {})
        reply = json.loads(connection.getresponse().read())
    except OSError:
        sys.exit(f"promptjit: nothing runs on port {port}, start promptjit first")
    if reply.get("error", {}).get("code") == "invalid_api_key":
        sys.exit("promptjit: this promptjit needs a team key. Put one in the environment as PROMPTJIT_KEY")
    if "error" in reply:
        sys.exit(f"promptjit: {reply['error']['message']}")
    print(f"training of group {reply['group']} is queued, see /status")


def options(args):
    """Takes --host HOST, --no-auth and --keep-days N out of the arguments. Returns (args, host, no_auth, keep_days)."""
    rest, host, no_auth, keep_days = [], "127.0.0.1", False, None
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
        else:
            rest.append(arg)
    return rest, host, no_auth, keep_days


def main():
    args, host, no_auth, keep_days = sys.argv[1:], "127.0.0.1", False, None
    if args[:1] != ["check"]:
        args, host, no_auth, keep_days = options(args)
    command = "check" if args[:1] == ["check"] else (args[1:2] or [None])[0]
    fits = {None: len(args) == 1, "train": len(args) <= 3, "import": len(args) >= 3, "delete": len(args) >= 3, "check": len(args) >= 2}
    if not args or args[0].startswith("-") or not fits.get(command):
        sys.exit(f"usage: {__doc__}")
    try:
        if args[0] == "check":
            return check_logs(args[1:])
        with open(args[0]) as f:
            config = json.load(f)
        folder = os.path.dirname(os.path.abspath(args[0]))
        if command == "import":
            return import_logs(config, folder, args[2:])
        if command == "train":
            return ask_to_train(host, config.get("port", 8400), (args[2:] or [None])[0])
        if command == "delete":
            return delete(config, folder, args[2:])
        if keep_days is not None:
            config["keep_days"] = keep_days
        access = access_of(config, folder, host, no_auth)
        proxy = build(config, folder)
    except (OSError, ValueError, KeyError) as e:
        sys.exit(f"promptjit: {e if not isinstance(e, KeyError) else f'the config has no {e}'}")
    try:
        server = serve(proxy, config.get("port", 8400), host, access)
    except OSError as e:
        proxy.close()
        sys.exit(f"promptjit: {e}")

    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    where = f"[{host}]" if ":" in host else host
    print(f"promptjit at http://{where}:{server.server_port}/v1, state at /status, Ctrl-C stops it", flush=True)
    if access.keys:
        print(f"Each call needs the key of one of the {len(access.keys)} teams in {config['team_keys']}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        proxy.close()


if __name__ == "__main__":
    main()
