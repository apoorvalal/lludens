from __future__ import annotations

from urllib.parse import urlsplit

import httpx
from llm.default_plugins.openai_models import Chat
from pydantic import ConfigDict


class LlamaCppModel(Chat):
    """A llama-server chat model addressed by URL and server-side model ID."""

    needs_key = None

    class Options(Chat.Options):
        # llama-server also accepts sampler and chat-template options of its own.
        model_config = ConfigDict(extra="allow")
        reasoning_enabled: bool | None = None
        chat_template_kwargs: dict[str, object] | None = None

    def __init__(self, model_id: str, base_url: str, *, api_key: str | None = None):
        url = urlsplit(base_url)
        if url.scheme not in {"http", "https"} or not url.hostname:
            raise ValueError("base_url must be an absolute HTTP or HTTPS URL.")
        path = url.path.rstrip("/")
        if not path.endswith("/chat/completions"):
            path = (path or "/v1") + "/chat/completions"
        self.chat_url = url._replace(path=path).geturl()
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        super().__init__(model_id, can_stream=False, vision=True, audio=True)

    def execute(self, prompt, stream, response, conversation=None, key=None):
        body = self.build_kwargs(prompt, stream=False)
        reasoning = body.pop("reasoning_enabled", None)
        if reasoning is not None:
            body["chat_template_kwargs"] = {
                "enable_thinking": reasoning,
                **body.get("chat_template_kwargs", {}),
            }
        body.update(
            model=self.model_id,
            messages=self.build_messages(prompt, conversation, prompt.options.image_detail),
            stream=False,
        )
        reply = httpx.post(self.chat_url, json=body, headers=self._headers, timeout=600)
        reply.raise_for_status()
        completion = reply.json()
        response.response_json = completion
        usage = completion.get("usage") or {}
        response.set_usage(input=usage.get("prompt_tokens"), output=usage.get("completion_tokens"))
        # A reasoning model can exhaust its token budget before producing a final answer.
        yield completion["choices"][0]["message"].get("content") or ""
