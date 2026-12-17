"""python3 -m promptjit config.json [train [group]]"""
import http.client
import json
import os
import shutil
import signal
import sys

from .big import Big, read_key
from .guard import Guard
from .local import Local, stop_leftovers
from .proxy import Proxy, Settings, serve
from .store import Store
from .train import LATEST, Trainer

KEYS = {"port", "state_dir", "big_model", "frugl", "frugl_args", "local_timeout", "hot_after", "limit", "groups", "train"}
BIG_KEYS = {"base_url", "model", "key_env", "key_file", "timeout"}
GROUP_KEYS = {"name", "match", "model", "limit", "check", "small_system"}
TRAIN_KEYS = {"base", "after", "again_after", "args"}


def known(found, keys, where):
    if set(found) - keys:
        raise ValueError(f"{where} has unknown settings: {', '.join(sorted(set(found) - keys))}")


def limit_of(value):
    if not 0.01 <= value <= 0.2:
        raise ValueError("limit must be from 0.01 to 0.2")
    return value


def build(config, folder):
    """Returns the proxy with its local servers started. Paths in the config are relative to `folder`."""
    path = lambda p: os.path.join(folder, os.path.expanduser(p))
    known(config, KEYS, "the config")
    big = config.get("big_model", {})
    known(big, BIG_KEYS, "big_model")
    missing = [k for k in ("base_url", "model", "key_env") if k not in big]
    if missing:
        raise ValueError(f"big_model in the config needs {', '.join(missing)}")
    key_env = big["key_env"]
    key = read_key(key_env, path(big["key_file"]) if big.get("key_file") else None)
    state_dir, limit = path(config.get("state_dir", "~/.promptjit")), limit_of(config.get("limit", 0.05))
    frugl, settings = config.get("frugl", "frugl"), []
    if os.sep in frugl:
        frugl = path(frugl)
    if not shutil.which(frugl) and (config.get("train") or any(g.get("model") for g in config.get("groups", []))):
        raise ValueError(f"there is no program {frugl}. Set \"frugl\" in the config to the path of the frugl that you built")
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
                 big["model"], trainer, (train.get("after", 2000), train.get("again_after", 500)) if train else None)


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
    if len(sys.argv) < 2 or sys.argv[1].startswith("-") or len(sys.argv) > 4 or sys.argv[2:3] not in ([], ["train"]):
        sys.exit(f"usage: {__doc__}")
    try:
        with open(sys.argv[1]) as f:
            config = json.load(f)
        if len(sys.argv) > 2:
            return ask_to_train(config.get("port", 8400), (sys.argv[3:] or [None])[0])
        proxy = build(config, os.path.dirname(os.path.abspath(sys.argv[1])))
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
