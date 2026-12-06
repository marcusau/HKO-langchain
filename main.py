import os

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_model_call
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.memory import InMemorySaver

from hko_tools import get_hk_weather

load_dotenv(override=True)

# Turn off LangSmith tracing for this script. Must come after load_dotenv,
# which would otherwise overwrite these with the values in .env.
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGSMITH_TRACING_V2"] = "false"

OPENROUTER_API_KEY = os.environ["OPENROUTER_API_KEY"]
OPENROUTER_BASE_URL = os.environ["OPENROUTER_BASE_URL"]
OPENROUTER_MODEL = os.environ["OPENROUTER_MODEL"]

TAVILY_API_KEY = os.environ["TAVILY_API_KEY"]


@wrap_model_call
def keep_recent(request, handler):
    # Keep the previous turn + the current one. Cut by turns, not by message count,
    # because a turn that uses tools has a variable number of messages.
    turn_starts = [i for i, m in enumerate(request.messages) if m.type == "human"]
    start = turn_starts[-2] if len(turn_starts) >= 2 else 0
    return handler(request.override(messages=request.messages[start:]))


chat_llm = init_chat_model(
    OPENROUTER_MODEL,  # OpenRouter's model slug
    model_provider="openai",  # use the OpenAI-compatible client
    base_url=OPENROUTER_BASE_URL,
    api_key=OPENROUTER_API_KEY,
    temperature=1.0,
)

agent = create_agent(
    chat_llm,
    tools=[get_hk_weather],
    system_prompt=(
        "You are a helpful assistant. For any question about Hong Kong weather, "
        "call get_hk_weather and answer only from the data it returns."
    ),
    middleware=[keep_recent],
    checkpointer=InMemorySaver(),
)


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
