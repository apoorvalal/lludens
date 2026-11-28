# `lludens`: LLMs that play economics games

Thin wrapper around `llm` library to simulate economic games between LLMs.
The `TotreLLM` class is an economic agent that accepts a system prompt and keeps track of its own history of interactions.

Setup:

1. install `llm`
2. install plugins for models you want access to (e.g. anthropic, gemini, ollama)
3. supply api keys when relevant 
4. install `lludens` from this repo (`uv pip install git+{url}`)

Examples currently include a repeated Prisoner's Dilemma - see `notebooks/basic.ipynb`.

## Play through llama.cpp

Give each player the model ID served by its `llama-server` and its API address. The two players can use different servers or different model IDs on the same server.

```python
from lludens import LlamaCppModel
from lludens.km2026 import LLMPolicy, run_match

inkling = LlamaCppModel("inkling-2-mini-iq4-nl", "http://127.0.0.1:8081/v1")
gpt_oss = LlamaCppModel("gpt-oss-20b", "http://127.0.0.1:8082/v1")
rounds = run_match(
    "sim",
    10,
    LLMPolicy(inkling, temperature=0, max_tokens=512),
    LLMPolicy(gpt_oss, temperature=0, max_tokens=512),
)
```

`LlamaCppModel` also works with `TotreLLM` and `run_llm_sweep`. A bare host uses `/v1/chat/completions`. You can also supply an API base with a proxy prefix or the full chat completions URL. For a server started with `--api-key`, pass its bearer token as `api_key`. The server lists its model IDs at `/v1/models`.

For the command-line runner, sample configuration, and round records, see the [repeated PD experiment](repeated_pd_variations/README.md#inkling-and-gpt-oss).

Inkling and GPT-OSS also played with a 50% chance of another round, including games where they could talk before choosing. [Unknown-horizon experiment](repeated_pd_variations/random_continuation.md)
