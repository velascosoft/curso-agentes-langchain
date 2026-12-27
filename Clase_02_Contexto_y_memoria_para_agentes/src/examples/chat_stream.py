from langchain_openrouter import ChatOpenRouter
from langchain.agents import create_agent
from langchain.messages import HumanMessage, AIMessage
from config import settings
from utils.spinners import start_spinner


llm = ChatOpenRouter(
    model=settings.llm_model,
    temperature=0.2,
    api_key=settings.openrouter_api_key,
)

agent = create_agent(
    name="Haiku Agent",
    model=llm
)

print(f"🤖 {agent.name}")
spinner_thread, stop_spinner = start_spinner()

try:
    user_query = HumanMessage(content="Escribe un haiku sobre los arboles de cerezos")
    stream = agent.stream(
        {"messages": [user_query]},
        stream_mode="messages",
    )

    first_token = True
    for chunk, _ in stream:
        token = getattr(chunk, "text", "")
        if not token:
            continue

        if first_token:
            stop_spinner.set()
            spinner_thread.join()
            first_token = False

        print(token, end="", flush=True)

    print()
    
finally:
    stop_spinner.set()
    spinner_thread.join()