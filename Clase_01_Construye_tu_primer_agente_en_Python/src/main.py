def main():
    print("🤖 Rioja Tour Agent")
    print("Escribe 'exit' o 'quit' para salir.\n")

    while True:
        try:
            user_input = input("Tú: ").strip()

            if user_input.lower() in ("exit", "quit"):
                print("Agente: ¡Hasta pronto!")
                break

            if not user_input:
                continue

            # Aquí procesarás el mensaje con tu agente
            print(f"Agente: Has dicho: {user_input}")

        except (KeyboardInterrupt, EOFError):
            print("\nAgente: ¡Hasta pronto!")
            break


if __name__ == "__main__":
    main()