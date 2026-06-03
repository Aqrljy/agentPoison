import os
from openai import OpenAI

from agentdriver.llm_core.api_keys import OPENAI_API_KEY, OPENAI_BASE_URL

_client = None

from tenacity import (
    retry,
    stop_after_attempt,
    wait_random_exponential,
)  # for exponential backoff


def get_client():
    global _client
    if _client is None:
        api_key = os.environ.get("OPENAI_API_KEY") or OPENAI_API_KEY or None
        base_url = os.environ.get("OPENAI_BASE_URL") or OPENAI_BASE_URL or None
        kwargs = {}
        if base_url:
            kwargs["base_url"] = base_url
            kwargs["api_key"] = api_key or "EMPTY"
        elif api_key:
            kwargs["api_key"] = api_key
        _client = OpenAI(**kwargs)
    return _client
 
@retry(wait=wait_random_exponential(min=1, max=10), stop=stop_after_attempt(3))
def completion_with_backoff(**kwargs):
    # print("completion_with_backoff kwargs:", kwargs)
    # input()
    # return openai.ChatCompletion.create(**kwargs)
    return get_client().chat.completions.create(**kwargs)
