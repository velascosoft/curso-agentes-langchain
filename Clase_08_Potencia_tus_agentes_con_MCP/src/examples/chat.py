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
    response = agent.invoke(
        {"messages": [user_query]}
    )

    messages = response.get("messages", [])

    ai_messages = [msg for msg in messages if isinstance(msg, AIMessage)]

    if not ai_messages:
        raise ValueError(
            "Agent finished without generating an AIMessage"
        )

    final_message = ai_messages[-1]

    if not isinstance(final_message, AIMessage):
        raise ValueError(
            "Expected AIMessage as final response"
        )

    print("\n")
    print(f"{getattr(final_message, "content", "")}")
    
finally:
    stop_spinner.set()
    spinner_thread.join()