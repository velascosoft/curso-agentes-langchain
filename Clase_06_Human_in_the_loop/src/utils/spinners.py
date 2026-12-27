import sys
import threading

BRAILLE_FRAMES = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
ASCII_FRAMES = ["|", "/", "-", "\\"]


def _resolve_frames() -> list[str]:
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    try:
        BRAILLE_FRAMES[0].encode(encoding)
    except (UnicodeEncodeError, LookupError):
        return ASCII_FRAMES
    return BRAILLE_FRAMES


SPINNER_FRAMES = _resolve_frames()


def show_spinner(stop_event: threading.Event):
    """Muestra un spinner en la terminal hasta que stop_event se active."""
    i = 0
    while not stop_event.is_set():
        frame = SPINNER_FRAMES[i % len(SPINNER_FRAMES)]
        print(f"\r{frame}", end="", flush=True)
        i += 1
        stop_event.wait(0.08)
    # Limpia el frame del spinner para que el siguiente texto empiece en la columna 0
    print(f"\r{' ' * len(SPINNER_FRAMES[0])}\r", end="", flush=True)


def start_spinner() -> tuple[threading.Thread, threading.Event]:
    """Crea y arranca un spinner independiente.

    Devuelve (spinner_thread, stop_spinner): el hilo que dibuja el spinner y el
    Event que hay que activar para detenerlo.
    """
    stop_event = threading.Event()
    spinner_thread = threading.Thread(
        target=show_spinner,
        args=(stop_event,),
        daemon=True,
    )
    spinner_thread.start()
    return spinner_thread, stop_event
