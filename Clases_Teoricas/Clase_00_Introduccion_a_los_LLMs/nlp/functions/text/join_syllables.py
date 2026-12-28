import string
import re

def join_syllables(text):
    """
    Une las sílabas generadas para reconstruir palabras legibles en español.
    Elimina los espacios entre sílabas consecutivas pero preserva los espacios
    y la puntuación real.
    """
    # Separamos los tokens
    tokens = text.split()
    resultado = []
    palabra_actual = ""

    for token in tokens:
        # Si es un signo de puntuación común, consolidamos la palabra anterior y agregamos el signo
        if token in string.punctuation or token in ['...', '..']:
            if palabra_actual:
                resultado.append(palabra_actual)
                palabra_actual = ""
            resultado.append(token)
        else:
            # Unimos las sílabas de forma consecutiva (en un modelo real se pueden usar reglas o un diccionario)
            # Por simplicidad para esta demo, las unimos. Si quieres separar palabras basándote en un diccionario
            # o reglas, puedes refinarlo aquí. Vamos a simular la unión básica:
            palabra_actual += token

    if palabra_actual:
        resultado.append(palabra_actual)

    # Unimos el texto final con espacios, pero pegamos los signos de puntuación como corresponde
    texto_unido = " ".join(resultado)
    texto_unido = re.sub(r"\s+([,.;:!?%…])", r"\1", texto_unido)
    texto_unido = re.sub(r"([¡¿])\s+", r"\1", texto_unido)

    return texto_unido