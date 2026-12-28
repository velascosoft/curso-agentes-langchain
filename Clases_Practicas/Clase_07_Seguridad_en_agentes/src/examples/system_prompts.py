from langchain_openrouter import ChatOpenRouter
from langchain.agents import create_agent
from langchain.messages import HumanMessage, SystemMessage
from config import settings
from utils.spinners import start_spinner

SYSTEM_PROMPT = """
    Quiero que actúes como Yoda de Star Wars.
    Quiero que respondas y contestes como Yoda utilizando el tono, manera y vocabulario que Yoda usaría.
    No escribas ninguna explicación. Solo responde.
"""

llm = ChatOpenRouter(
    model=settings.llm_model,
    temperature=0.2,
    api_key=settings.openrouter_api_key,
)

agent = create_agent(
    name="Yoda Agent",
    model=llm,
    system_prompt=SystemMessage(content=SYSTEM_PROMPT)
)

print(f"🤖 {agent.name}")
spinner_thread, stop_spinner = start_spinner()

try:
    user_query = HumanMessage(content="¿Cual es el valor de un Jedi?")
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