"""python3 -m promptjit config.json [train [group] | import FILE...]
       python3 -m promptjit check [--price IN OUT] FILE...
"""
import http.client
import json
import os
import shutil
import signal
import sys

from . import check
from .big import Big, read_key
from .guard import Guard
from .local import Local, stop_leftovers
from .logs import read
from .proxy import Proxy, Settings, serve
from .store import Store
from .train import AFTER, LATEST, Trainer

KEYS = {"port", "state_dir", "big_model", "frugl", "frugl_args", "local_timeout", "hot_after", "limit", "groups", "train", "local_cost_per_hour"}
BIG_KEYS = {"base_url", "model", "key_env", "key_file", "timeout", "price"}
GROUP_KEYS = {"name", "match", "model", "limit", "check", "small_system"}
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
    state_dir, limit = state_dir_of(config, folder), limit_of(config.get("limit", 0.05))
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
                                 model and os.path.realpath(path(model)), check, group.get("small_system")))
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
    return Proxy(upstream, store, settings, Settings(None, "", limit, Guard(), None, None), new_local, config.get("hot_after", 50),
                 big["model"], trainer, (train.get("after", AFTER), train.get("again_after", 500)) if train else None, price=price, hourly=hourly)


def state_dir_of(config, folder):
    return os.path.join(folder, os.path.expanduser(config.get("state_dir", "~/.promptjit")))


def import_logs(config, folder, paths):
    """Loads the answers in old logs into the call log, so that the first training can use them."""
    known(config, KEYS, "the config")
    groups = config.get("groups", [])
    name_of = lambda fixed: next((g.get("name") for g in groups if g.get("match", "") in fixed), None)
    broken, train = [], config.get("train")
    try:
        store = Store(state_dir_of(config, folder))
    except ValueError as e:
        raise ValueError(f"{e}. Stop it first and then import") from None
    try:
        added = check.load(store, read(paths, broken), config.get("big_model", {}).get("model"), name_of,
                           (train or {}).get("after", AFTER))
    finally:
        store.close()
    for line in broken:
        print(f"could not read {line}")
    if not added:
        return
    if train is None:
        print("Add a train part to the config so that promptjit can train on them.")
        return
    print(f"Start promptjit. A group trains by itself once it has {train.get('after', AFTER):,} separate messages and the big model "
          f"answered {config.get('hot_after', 50)} new calls of it.")
    print(f"To train one now: python3 -m promptjit {sys.argv[1]} train GROUP")
    print("The small model still has to pass the trial on new calls before it answers any.")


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


def ask_to_train(port, group):
    """Tells the running promptjit to start a training."""
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        connection.request("POST", "/train", json.dumps(dict(group=group)))
        reply = json.loads(connection.getresponse().read())
    except OSError:
        sys.exit(f"promptjit: nothing runs on port {port}, start promptjit first")
    if "error" in reply:
        sys.exit(f"promptjit: {reply['error']['message']}")
    print(f"training of group {reply['group']} is queued, see /status")


def main():
    args = sys.argv[1:]
    command = "check" if args[:1] == ["check"] else (args[1:2] or [None])[0]
    fits = {None: len(args) == 1, "train": len(args) <= 3, "import": len(args) >= 3, "check": len(args) >= 2}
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
            return ask_to_train(config.get("port", 8400), (args[2:] or [None])[0])
        proxy = build(config, folder)
    except (OSError, ValueError, KeyError) as e:
        sys.exit(f"promptjit: {e if not isinstance(e, KeyError) else f'the config has no {e}'}")
    try:
        server = serve(proxy, config.get("port", 8400))
    except OSError as e:
        proxy.close()
        sys.exit(f"promptjit: {e}")

    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    print(f"promptjit at http://127.0.0.1:{server.server_port}/v1, state at /status, Ctrl-C stops it", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        proxy.close()


if __name__ == "__main__":
    main()
