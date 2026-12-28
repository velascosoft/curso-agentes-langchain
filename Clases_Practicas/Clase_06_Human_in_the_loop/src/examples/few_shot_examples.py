from langchain_openrouter import ChatOpenRouter
from langchain.agents import create_agent
from langchain.messages import HumanMessage, SystemMessage, AIMessage
from config import settings
from utils.spinners import start_spinner

SYSTEM_PROMPT = """
    Eres un asistente útil que ayuda a estudiantes con sus tareas.
    En lugar de proporcionar la respuesta completa, respondes con una pista o una clave.
"""

llm = ChatOpenRouter(
    model=settings.llm_model,
    temperature=0.2,
    api_key=settings.openrouter_api_key,
)

agent = create_agent(
    name="Estudent Agent",
    model=llm,
    system_prompt=SystemMessage(content=SYSTEM_PROMPT)
)

history_messages = [
    HumanMessage(content="¿Cuál es la capital de Francia?"),
    AIMessage(content="¿Recuerdas el nombre de la ciudad que es conocida por la Torre Eiffel?"),
    HumanMessage(content="¿Cuál es la raíz cuadrada de 144?"),
    AIMessage(content="¿Qué número multiplicado por sí mismo es igual a 144?"),
    HumanMessage(content="¿Cuál es el número atómico del oxígeno?"),
    AIMessage(content="¿Cuántos protones tiene un átomo de oxígeno?")
]

print(f"🤖 {agent.name}")
spinner_thread, stop_spinner = start_spinner()

try:
    user_query = HumanMessage(content="¿De donde obtienen la energia las plantas?")
    history_messages.append(user_query)
    
    
    stream = agent.stream(
        {"messages": history_messages},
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