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
    name="Query Agent",
    model=llm
)

print(f"🤖 {agent.name}")

history_messages = []

while True:
    try:
        user_input = input("Tú: ").strip()
        
        if user_input.lower() in ("exit", "quit"):
            print("¡Hasta pronto!")
            break

        if not user_input:
            continue
        
        user_query = HumanMessage(content=user_input)
        
        history_messages.append(user_query)

        spinner_thread, stop_spinner = start_spinner()

        try:
            stream = agent.stream(
                {"messages": history_messages},
                stream_mode="messages",
            )

            first_token = True
            agent_response = ""
            for chunk, _ in stream:
                token = getattr(chunk, "text", "")
                if not token:
                    continue

                if first_token:
                    stop_spinner.set()
                    spinner_thread.join()
                    first_token = False

                print(token, end="", flush=True)
                agent_response += token

            print()
            history_messages.append(AIMessage(content=agent_response))
            
        finally:
            stop_spinner.set()
            spinner_thread.join()
            
    except (KeyboardInterrupt, EOFError):
        print("\nAgente: ¡Hasta pronto!")
        break