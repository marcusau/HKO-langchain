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
| `config.toml` | All non-secret settings: `[llm]` (base_url, model, temperature, timeout_seconds, max_retries), `[agent]` (keep_turns, max_model_calls), `[hko]` (weather_url, timeout_seconds, rhrread_cache_ttl_seconds, default_lang), `[logging]` (level), `[langsmith]` (tracing). Never put secrets here. |
| `system_prompt.txt` | The agent's system prompt. `config.py` loads it into `settings.agent.system_prompt`. |
| `config.py` | The only module that reads `config.toml`, `system_prompt.txt` and `.env`. Validates them with pydantic (unknown keys are rejected) and exposes a frozen `settings` object. Other modules do `from config import settings`; they never read files or `os.environ` themselves. |
| `hko_client.py` | Plain `requests` client using `settings.hko`. `fetch_hko(data_type, lang)` returns JSON and raises `requests.RequestException` on failure. `rhrread` responses are cached in memory per language for `rhrread_cache_ttl_seconds` (0 disables it); other datasets are always fetched. **No LangChain code here.** |
| `hko_format.py` | Pure functions that trim raw HKO JSON into short text for the model. `slim(data_type, data)` is the entry point; `DATASETS` maps each `data_type` to a `Dataset(slim, empty_message)`. Access is strict (`data["key"]`), so a format change raises `KeyError`/`TypeError`; `.get()` only for genuinely optional fields, each with a comment. Only trim and lay out, never interpret (e.g. no "will it rain?" keyword checks). **No HTTP or LangChain code here.** |
| `hko_tools.py` | LangChain tools (`@tool`). `get_available_stations` lists the exact station and district names. `get_hk_weather` calls `fetch_hko`, then `slim`, and returns the trimmed text. On request errors it returns an error string. If `slim` raises (HKO format changed), it logs `hko_format_unexpected` and returns `RAW_FALLBACK_NOTE` plus the raw JSON (`ensure_ascii=False`), so the model can still answer. |
| `logging_config.py` | `configure_logging()` sets up structlog once at startup, writing to stderr so stdout holds only the answer. `Timer` measures `duration_ms`. |
| `main.py` | CLI entry point: builds the model, middleware and agent, asks one question and streams the answer. |

### HKO tool: `get_hk_weather(data_type, lang, days, date, stations)`

`data_type` is one of:

- `rhrread`: current temperature, humidity, rainfall and UV by district
- `flw`: local forecast for today and tomorrow
- `fnd`: nine-day forecast
- `warnsum`: summary of weather warnings in force
- `warningInfo`: full text of warnings in force
- `swt`: special weather tips

`lang` is `en`, `tc` (Traditional Chinese) or `sc` (Simplified Chinese). The model should match the user's language. An empty response from a warning or tips dataset (`{}` or `{"swt": []}`) means nothing is in force; `slim` turns it into that dataset's `empty_message`.

Optional filters, rejected with an error string when used with another `data_type`:

- `days` (1-9) or `date` (`YYYYMMDD`): `fnd` only, never both.
- `stations`: `rhrread` only. Names must match HKO's exactly, so the model calls `get_available_stations` first, with the same `lang`.

When adding a tool, follow the same pattern: a thin `@tool` wrapper in `hko_tools.py`, with the HTTP logic in `hko_client.py` and any trimming in `hko_format.py`. The docstring is what the model sees, so keep each argument documented.

When adding a `data_type`: save real `en` and `tc` responses to `tests/fixtures/<dataType>_<lang>.json` first, write the slim function from the real shape, add it to `DATASETS`, and add tests that assert actual values.

### Tests

- `tests/fixtures/`: real HKO responses (see its `README.md` for dates and gaps). `warningInfo`, `swt` and the `rhrread` UV reading have no real non-empty sample yet; their tests use assumed shapes and say so. Replace them with real fixtures when a warning or tip is in force.
- Tests are offline: `test_hko_tools.py` replaces `fetch_hko` with `monkeypatch` and calls `get_hk_weather.func`, not `.invoke()`, so nothing is traced to LangSmith.
- `tests/conftest.py` sets a placeholder `OPENROUTER_API_KEY` so `config.py` imports without a `.env`.

### Agent behavior

- System prompt (`system_prompt.txt`): for any Hong Kong weather question, use the HKO tools, answer only from the data they return, and credit the Observatory with the update time.
- Middleware order matters, outermost first: `ModelCallLimitMiddleware` (raises after `max_model_calls` model calls per question), `hong_kong_prompt` (adds today's Hong Kong date), `keep_recent`, `log_model_call` (last, so it counts the trimmed messages).
- LLM timeout and retries come from `[llm]` and are handled by the OpenAI client. Do not add `ModelRetryMiddleware` on top; the attempts would multiply.
- `keep_recent` is a `@wrap_model_call` middleware. It trims what the model sees to the last `keep_turns` turns (default 2: **previous turn plus the current turn**). It cuts by `human` message boundaries, not by message count, so a tool-using turn is never split (an `AIMessage` with `tool_calls` must stay with its `ToolMessage`). The stored history stays complete.
- Conversations are separated by `config = {"configurable": {"thread_id": ...}}`.

### Logging

- Use `structlog.get_logger()`, not the standard `logging` module, whose lines miss the timestamp, `request_id` and `thread_id`.
- `main.py` binds `thread_id` (one conversation) and `request_id` (one question) with `bound_contextvars`, so every log line inside carries both.
- Log short snake_case event names with key-value fields. Never log API keys, prompts, answers or the question text (only its length). Tool parameters go to `DEBUG`.
- `model_call_completed` includes token counts. `None` means the provider sent no usage; do not turn it into 0. `stream_usage=True` is needed because it is off by default with a custom `base_url`.
- In tests, check log events with `structlog.testing.capture_logs`; `caplog` does not see structlog output.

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
uv run pytest            # offline tests (fixtures in tests/fixtures, no network or LLM)
```

## Code style

- Format and lint with `ruff`. Sort imports with `isort`.
- Keep modules small and single-purpose. Write short comments that explain *why*, not *what*.
- Prefer returning error text from tools over raising, so the model can explain the failure to the user.
