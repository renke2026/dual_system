"""The sole LLM transport: loopback-only Qwen, with no cloud fallback."""

import json
import secrets
from pathlib import Path
from urllib.parse import urlsplit

from openai import AsyncOpenAI, OpenAI
from config import CONFIG


def local_api_key():
    from runtime_support import ROOT
    path = ROOT / '.cache/local_server/api_key.txt'
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        try:
            with path.open('x', encoding='utf-8') as stream:
                stream.write(secrets.token_urlsafe(32))
        except FileExistsError:
            pass
    return path.read_text(encoding='utf-8').strip()


def local_base_url():
    url = CONFIG.local_llm.base_url.rstrip('/')
    parsed = urlsplit(url)
    if parsed.scheme != 'http' or parsed.hostname not in ('127.0.0.1', 'localhost', '::1'):
        raise ValueError('The experiment is local-only; the LLM endpoint must be an HTTP loopback address')
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError('The local endpoint must not contain credentials, query or fragment')
    return url


def make_async_client():
    import os
    import httpx
    base_url = local_base_url()
    async def forbidden(request):
        from src.utils.run_record import ReplayMismatch
        raise ReplayMismatch('Network inference is forbidden during development replay')

    transport = httpx.MockTransport(forbidden) if os.environ.get('DUALSYS_REPLAY_FROM') else None
    return AsyncOpenAI(api_key=local_api_key(), base_url=base_url,
                       max_retries=int(os.environ.get('DUALSYS_SDK_RETRIES', '0')),
                       timeout=float(os.environ.get('DUALSYS_API_TIMEOUT', '180')),
                       http_client=httpx.AsyncClient(trust_env=False, transport=transport))


def make_sync_client():
    import httpx
    base_url = local_base_url()
    return OpenAI(api_key=local_api_key(), base_url=base_url, max_retries=0, timeout=300,
                  http_client=httpx.Client(trust_env=False))


def sampling_parameters(max_tokens=None):
    config = CONFIG.local_llm
    return dict(top_p=config.top_p, max_tokens=max_tokens or config.max_new_tokens,
                extra_body=dict(top_k=config.top_k, repeat_penalty=config.repeat_penalty, cache_prompt=True))


def complete_text(user, system='You are a helpful assistant.', schema=None, json_mode=False):
    import os
    if os.environ.get('DUALSYS_REPLAY_FROM'):
        from src.utils.run_record import ReplayMismatch
        raise ReplayMismatch('Unrecorded synchronous inference is forbidden during development replay')
    from src.utils.local_server import ensure_local_server
    ensure_local_server()
    response_format = None
    if schema is not None:
        response_format = {'type': 'json_schema', 'json_schema': {'name': 'result', 'strict': True, 'schema': schema}}
    elif json_mode:
        response_format = {'type': 'json_object'}
    with make_sync_client() as client:
        response = client.chat.completions.create(model=CONFIG.local_llm.model_name,
            messages=[{'role': 'system', 'content': system}, {'role': 'user', 'content': user}],
            response_format=response_format, temperature=CONFIG.llm.deepseek_temperature, **sampling_parameters())
    if response.choices[0].finish_reason == 'length':
        raise RuntimeError('Local Qwen reached the output/context limit; no partial result is accepted')
    return response.choices[0].message.content
