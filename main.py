from langchain.agents import create_agent
from langchain.agents.middleware import wrap_model_call
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.memory import InMemorySaver

from config import settings
from hko_tools import get_hk_weather


@wrap_model_call
def keep_recent(request, handler):
    # Keep the last `keep_turns` turns (default: previous + current). Cut by turns,
    # not by message count, because a turn that uses tools has a variable number of messages.
    keep_turns = settings.agent.keep_turns
    turn_starts = [i for i, m in enumerate(request.messages) if m.type == "human"]
    start = turn_starts[-keep_turns] if len(turn_starts) >= keep_turns else 0
    return handler(request.override(messages=request.messages[start:]))


chat_llm = init_chat_model(
    settings.llm.model,  # OpenRouter's model slug
    model_provider="openai",  # use the OpenAI-compatible client
    base_url=settings.llm.base_url,
    api_key=settings.openrouter_api_key.get_secret_value(),
    temperature=settings.llm.temperature,
)

agent = create_agent(
    chat_llm,
    tools=[get_hk_weather],
    system_prompt=settings.agent.system_prompt,
    middleware=[keep_recent],
    checkpointer=InMemorySaver(),
)


def main() -> None:
    config = {"configurable": {"thread_id": "abc123"}}
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "Hi, my name is Marcus"}]}, config
    )
    print(result["messages"][-1].content, "\n")

    question = "What's the weather in Hong Kong now? Any warnings?"
    result = agent.invoke({"messages": [{"role": "user", "content": question}]}, config)
    print(result["messages"][-1].content, "\n")

    # full stored history
    for msg in agent.get_state(config).values["messages"]:
        print(f"{msg.type}: {msg.content}")


# Guarded so other modules can import `agent` without triggering LLM calls.
if __name__ == "__main__":
    main()
