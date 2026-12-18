# promptjit with LiteLLM

[LiteLLM](https://github.com/BerriAI/litellm)'s proxy keeps routing your calls as before. promptjit becomes the first route of one model. The calls that repeat move to a small model that you own and the rest go to the big model. Your app does not change.

## Set it up

1. Set the big model in your promptjit config. With `"key_env": null` promptjit passes on the key that LiteLLM sends, so your key stays in LiteLLM's config.

```
"big_model": {"base_url": "https://api.openai.com/v1", "model": "gpt-4o-mini", "key_env": null}
```

2. Give the model two routes in LiteLLM's `config.yaml`. LiteLLM tries `order: 1` first and uses `order: 2` when promptjit does not answer.

```yaml
model_list:
  - model_name: gpt-4o-mini
    litellm_params:
      model: openai/gpt-4o-mini
      api_base: http://127.0.0.1:8400/v1
      api_key: os.environ/OPENAI_API_KEY
      order: 1
  - model_name: gpt-4o-mini
    litellm_params:
      model: openai/gpt-4o-mini
      api_key: os.environ/OPENAI_API_KEY
      order: 2
```

3. Start promptjit and then LiteLLM. Your app keeps calling LiteLLM with its own keys.

```
python3 -m promptjit my-config.json
litellm --config config.yaml
```

The dashboard of promptjit is at http://127.0.0.1:8400 as before.

## Correct spend in LiteLLM

LiteLLM prices every answer from promptjit as if the big model gave it. `promptjit_litellm.py` is a callback that sets the cost of the small model's answers to 0 and tags them `promptjit`. LiteLLM's spend and budgets then follow what the big model's API bills and you can see the moved calls by tag. Add it to `config.yaml`:

```yaml
litellm_settings:
  callbacks: promptjit_litellm.spend
```

LiteLLM has to find the file. Start it with this folder on the path:

```
PYTHONPATH=/path/to/promptjit/integrations/litellm litellm --config config.yaml
```

promptjit also sends about one in ten of the small model's answers to the big model to check them. These calls go from promptjit to the big model and LiteLLM does not see them. The dashboard of promptjit counts them.

The test checks the cost in the log record that LiteLLM's spend tracking reads. It did not run with LiteLLM's database.

## When promptjit is down

LiteLLM cannot reach promptjit and sends the call on the `order: 2` route. The app gets the big model's answer as before. LiteLLM may then skip promptjit for a few seconds (its cooldown).

An error of the big model, such as 429, comes back through promptjit unchanged. LiteLLM treats it as it would without promptjit: it may try the second route and it waits before it uses the route again.

## What else to know

- Streaming works on both routes. LiteLLM puts its own model name in each reply. An answer of the small model keeps the id `promptjit-N`.
- promptjit is one more route to LiteLLM, so its keys, budgets, retries and logs work as for any route. promptjit never writes the key that LiteLLM sends to disk.
- promptjit answers programs on its own computer only. Run LiteLLM on the same machine. In Docker that needs the host network.
- promptjit calls the big model itself, so the big model needs an API in OpenAI's chat format.
- This was tested with LiteLLM 1.114.0. That release does not start without the package `a2a-sdk` ([LiteLLM #59330](https://github.com/BerriAI/litellm/issues/59330)). Install it with `pip install a2a-sdk`.

## Test it

The test starts LiteLLM's proxy, promptjit and a made-up big model on your computer. It needs no key and no GPU.

```
pip install 'litellm[proxy]'
python -m unittest tests.test_litellm
```

## Why a route and not a callback

LiteLLM has three places where promptjit could sit. Only a route lets promptjit keep its limit on mistakes.

- A logging callback sees each call after the big model answered. It could collect training data but could never move a call.
- A hook before the call can return a fixed answer. Streams and token counts are lost and promptjit would not see the big model's answers that it needs for the trial and the checks.
- As a route promptjit sees every call and every answer of that model. The trial and the live checks work as they do without LiteLLM. The setup is a few lines of config and uses LiteLLM's own order of routes when promptjit is down.
