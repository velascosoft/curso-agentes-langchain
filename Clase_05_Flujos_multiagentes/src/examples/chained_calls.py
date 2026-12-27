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
    name="Editor Agent",
    model=llm
)

def get_ai_message(messages):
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

    return getattr(final_message, "content", "")


print(f"🤖 {agent.name}")
spinner_thread, stop_spinner = start_spinner()

try:
        
    response = agent.invoke(
        {"messages": [HumanMessage(content="Explica cómo funcionan los LLM en un solo párrafo.")]}
    )
    
    messages = response.get("messages", [])
    
    explanation = get_ai_message(messages)
    
    print("Explicación: \n")
    print(explanation)
    
    response = agent.invoke(
        {"messages": [HumanMessage(content=f"""
                                    "Eres un editor. Revisa la explicación y proporciona comentarios detallados sobre claridad, coherencia "
                                    "y cautivación (pero no la edites tú mismo):"
                                    
                                    {explanation}
                                   """)
                    ]}
    )
        
    messages = response.get("messages", [])
    
    feedback = get_ai_message(messages)
    print("\nRetroalimentación: \n")
    print(feedback)
    print("\n\n")
    
    stream = agent.stream(
        {"messages": [HumanMessage(content=f"""
                                    "Revisa el artículo utilizando los siguientes comentarios, pero mantenlo a un solo párrafo."
                                     Explicación: {explanation}
                                     
                                     Comentarios: {feedback}"
                                    """)
                    ]},
        stream_mode="messages"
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