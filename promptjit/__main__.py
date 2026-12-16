"""python3 -m promptjit config.json"""
import json
import os
import signal
import sys

from .big import Big, read_key
from .guard import Guard
from .local import Local
from .proxy import Proxy, Settings, serve
from .store import Store

KEYS = {"port", "state_dir", "big_model", "frugl", "frugl_args", "local_timeout", "hot_after", "limit", "groups"}
BIG_KEYS = {"base_url", "model", "key_env", "key_file", "timeout"}
GROUP_KEYS = {"name", "match", "model", "limit", "check"}


def known(found, keys, where):
    if set(found) - keys:
        raise ValueError(f"{where} has unknown settings: {', '.join(sorted(set(found) - keys))}")


def limit_of(value):
    if not 0.01 <= value <= 0.2:
        raise ValueError("limit must be from 0.01 to 0.2")
    return value


def build(config, folder):
    """Returns (proxy, local servers). Paths in the config are relative to `folder`."""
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
    store = Store(state_dir)
    locals_, settings = {}, []
    for group in config.get("groups", []):
        known(group, GROUP_KEYS, "a group")
        check, model = group.get("check"), group.get("model")
        if check and "python" in check:
            check = {"python": path(check["python"])}
        if model and model not in locals_:
            if not os.path.isdir(path(model)):
                raise ValueError(f"no model folder {path(model)}")
            args = config.get("frugl_args", ["--backend", "metal"] if sys.platform == "darwin" else [])
            locals_[model] = Local(config.get("frugl", "frugl"), path(model), args, state_dir, config.get("local_timeout", 20), [key_env or ""])
        settings.append(Settings(group.get("name"), group["match"], limit_of(group.get("limit", limit)),
                                 Guard(check), locals_.get(model), check))
    default = Settings(None, "", limit, Guard(), None, None)
    upstream = Big(big["base_url"], key, big.get("timeout", 120))
    return Proxy(upstream, store, settings, default, config.get("hot_after", 50), big["model"]), list(locals_.values())


def main():
    if len(sys.argv) != 2 or sys.argv[1].startswith("-"):
        sys.exit(f"usage: {__doc__}")
    try:
        with open(sys.argv[1]) as f:
            config = json.load(f)
        proxy, servers = build(config, os.path.dirname(os.path.abspath(sys.argv[1])))
        server = serve(proxy, config.get("port", 8400))
    except (OSError, ValueError, KeyError) as e:
        sys.exit(f"promptjit: {e if not isinstance(e, KeyError) else f'a group has no {e}'}")

    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    for local in servers:
        local.start()
    print(f"promptjit at http://127.0.0.1:{server.server_port}/v1, state at /status, Ctrl-C stops it", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for local in servers:
            local.stop()
        server.server_close()
        proxy.close()


if __name__ == "__main__":
    main()
