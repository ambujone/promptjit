# Run promptjit with no internet

promptjit makes no outside calls except to the big model that you set. On a machine with no way out the big model has to run in your own network too. Everything else can be copied in once.

## What to copy in

1. **promptjit.** Clone this repository or download its zip on another machine. It is Python and needs nothing from pip. The machine needs Python 3.9 or newer.
2. **frugl 0.5.8 or newer**, to train and run the small model. Download the archive for the machine and `SHA256SUMS` from [frugl's releases](https://github.com/ambujone/frugl/releases): `frugl-linux-x86_64.tar.gz` for Linux or `frugl-macos-arm64.tar.gz` for a Mac with Apple silicon. Check it with `sha256sum -c --ignore-missing SHA256SUMS` (`shasum -a 256` on a Mac). frugl also needs a C compiler on the machine and for an NVIDIA GPU the CUDA toolkit with `nvcc`. See [how to install frugl](https://github.com/ambujone/frugl/blob/main/docs/guide.md#install).
3. **The base model.** Download the five files of step 2 in [Use it with your app](../README.md#use-it-with-your-app) and copy the folder.
4. **Old logs**, if you want to [check or import them](../README.md#check-your-old-logs).

To use Docker build the image on a machine with internet and the same kind of processor. Then copy it as a file:

```
docker build -t promptjit .
docker save promptjit -o promptjit.tar
```

Then on the machine with no internet:

```
docker load -i promptjit.tar
```

## Point it at a big model in your network

Any server with OpenAI's chat API can be the big model. vLLM, the `llama-server` of llama.cpp and Ollama have one. We have not tried each of them with promptjit. Set its address in the config:

```
"big_model": {"base_url": "http://10.0.0.5:8000/v1", "model": "the model's name on that server", "key_env": null}
```

`base_url` is the address before `/chat/completions`. With `key_env` null promptjit passes on the key that your app sends. A server that needs no key works that way too. If the server needs a key of its own set `key_env` to the environment variable that holds it.

A model on your own server has no price per call. Set `price` to what a million tokens cost you to see the savings. Without it the dashboard shows calls and tokens only. See [What it saves](../README.md#what-it-saves).

With [team keys](../README.md#share-it-with-a-team) `key_env` cannot be null because a team key never goes on to the big model. If the server needs no key put any word in that environment variable. Inside Docker 127.0.0.1 is the container itself. Give the server's address in your network.

## Check that nothing else goes out

Start promptjit with a firewall that lets it reach the big model only and send a few calls. Or list its connections while it runs:

```
lsof -i -n -P -a -p "$(pgrep -f 'promptjit my-config.json')"
```

You should see the port where your app connects, the connections to the big model and those to frugl on 127.0.0.1.

## What needs the internet in the other guides

- `brew install` and the model download in the README. Use the copies from above.
- The demo at ambujone.github.io. `python3 -m promptjit.demo` runs the same replay on your machine.
- The links on the dashboard to the promptjit and frugl web pages. They are links only and the page loads nothing from them.
