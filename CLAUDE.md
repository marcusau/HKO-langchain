# CLAUDE.md

Guidance for Claude Code when working in this repository.

## Project overview

A LangChain study project. The main service is a **Hong Kong Observatory (HKO) weather assistant**: a LangChain agent that answers weather questions by calling the HKO Open Data API through a tool.

- Language: Python >= 3.13, managed with `uv` (`pyproject.toml`, `uv.lock`)
- LLM access: OpenRouter, through an OpenAI-compatible client
- HKO API: free, no API key needed

## Hard rules

1. **LangChain only. Do NOT use LangGraph.**
   - Mainly use langchain over langgraph
   - Do not build `StateGraph`, nodes, edges, or custom graphs.
   - Use LangChain's own API surface: `langchain.agents.create_agent`, `langchain.agents.middleware`, `langchain.tools.tool`, `langchain.chat_models.init_chat_model`, `langchain_core`, `langchain_openai`, `langchain_openrouter`.
   - If a task seems to need LangGraph, stop and ask the user instead of adding it.
2. **Do not change code unless asked.** When the user asks for an opinion or review, answer only.
3. **Never print or commit secrets.** `.env` holds the API keys and is git-ignored.


## Architecture

The HKO service is split into small layers. Keep LangChain code out of the HTTP layer.

| File | Role |
| --- | --- |
| `config.toml` | All non-secret settings: `[llm]` (base_url, model, temperature), `[agent]` (keep_turns, system_prompt), `[hko]` (weather_url, timeout_seconds, default_lang), `[langsmith]` (tracing). Never put secrets here. |
| `config.py` | The only module that reads `config.toml` and `.env`. Validates them with pydantic (unknown keys are rejected) and exposes a frozen `settings` object. Other modules do `from config import settings`; they never read files or `os.environ` themselves. |
| `hko_client.py` | Plain `requests` client using `settings.hko`. `fetch_hko(data_type, lang)` returns JSON and raises `requests.RequestException` on failure. **No LangChain code here.** |
| `hko_tools.py` | LangChain tool `get_hk_weather` (`@tool`). Wraps `fetch_hko`, returns a JSON string with `ensure_ascii=False`. On request errors it returns an error string for the model instead of raising. |

### HKO tool: `get_hk_weather(data_type, lang)`

`data_type` is one of:

- `rhrread`: current temperature, humidity, rainfall and UV by district
- `flw`: local forecast for today and tomorrow
- `fnd`: nine-day forecast
- `warnsum`: summary of weather warnings in force
- `warningInfo`: full text of warnings in force
- `swt`: special weather tips

`lang` is `en`, `tc` (Traditional Chinese) or `sc` (Simplified Chinese). The model should match the user's language. An empty response from a warning dataset means no warning is in force.

When adding a tool, follow the same pattern: a thin `@tool` wrapper in `hko_tools.py`, with the HTTP logic in `hko_client.py`. The docstring is what the model sees, so keep each argument documented.

### Agent behavior

- System prompt (`[agent] system_prompt`): for any Hong Kong weather question, call `get_hk_weather` and answer only from the data it returns.
- `keep_recent` is a `@wrap_model_call` middleware. It trims what the model sees to the last `keep_turns` turns (default 2: **previous turn plus the current turn**). It cuts by `human` message boundaries, not by message count, so a tool-using turn is never split (an `AIMessage` with `tool_calls` must stay with its `ToolMessage`). The stored history stays complete.
- Conversations are separated by `config = {"configurable": {"thread_id": ...}}`.

## Configuration

Non-secret settings go in `config.toml`; secrets go in `.env`. Both are loaded only by `config.py`.

`.env` (loaded with `load_dotenv(override=True)`):

- `OPENROUTER_API_KEY` (required), `TAVILY_API_KEY` (optional). Held as `SecretStr`; call `.get_secret_value()` only where the key is passed to a client.
- `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT` (optional): read directly from the environment by the LangSmith SDK, not part of `Settings`.
- `.env` holds only these keys (see `.env.example`). Model, base URL and every other setting come only from `config.toml`; there is no `.env` override.
- `config.py` sets `LANGSMITH_TRACING` from `[langsmith] tracing` **after** `load_dotenv`, because `override=True` would otherwise reset it.

## Commands

```bash
uv sync                  # install dependencies
uv run ruff check .      # lint
```

## Code style

- Format and lint with `ruff`. Sort imports with `isort`.
- Keep modules small and single-purpose. Write short comments that explain *why*, not *what*.
- Prefer returning error text from tools over raising, so the model can explain the failure to the user.
