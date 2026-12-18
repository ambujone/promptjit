"""Shows in LiteLLM's spend logs which calls promptjit's small model answered.

LiteLLM prices every answer that comes back from promptjit as if the big model gave it. This callback sets the cost
of the small model's answers to 0 and tags them "promptjit". Turn it on in LiteLLM's config.yaml:

    litellm_settings:
      callbacks: promptjit_litellm.spend

It needs litellm and is not part of promptjit, which uses the Python standard library only.
"""
from litellm.integrations.custom_logger import CustomLogger

TAG = "promptjit"


def by_small_model(result):
    """True if promptjit's small model gave this answer. promptjit gives its own answers the id promptjit-N."""
    answer_id = result.get("id") if isinstance(result, dict) else getattr(result, "id", None)
    return isinstance(answer_id, str) and answer_id.startswith("promptjit-")


def mark(kwargs, result):
    """The logged call with no cost and the tag if the small model answered it. Other calls stay as they are."""
    if not by_small_model(result):
        return kwargs, result
    kwargs["response_cost"] = 0.0
    payload = kwargs.get("standard_logging_object")
    if isinstance(payload, dict):
        payload["response_cost"] = 0.0
        tags = payload.get("request_tags") if isinstance(payload.get("request_tags"), list) else []
        payload["request_tags"] = tags if TAG in tags else [*tags, TAG]
    return kwargs, result


class Spend(CustomLogger):
    """LiteLLM runs these hooks on each logged call before its spend is written."""

    def logging_hook(self, kwargs, result, call_type):
        return mark(kwargs, result)

    async def async_logging_hook(self, kwargs, result, call_type):
        return mark(kwargs, result)


spend = Spend()
