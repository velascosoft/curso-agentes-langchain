import numpy as np
import re

from nlp.functions import softmax

class TextGenerator():

    def __init__(self, model, tokenizer=None):
        self.model = model
        self.tokenizer = tokenizer

    def gen_text(
        self,
        prompt,
        length=15,
        temperature=0.7,
        top_k=20,
        random_seed=42,
        context_weight=0.7,
        repetition_penalty=0.15,
        recent_window=3,
        include_prompt=True
    ):
        """Genera una continuación utilizando el contexto vectorial del prompt."""

        if length < 1:
            raise ValueError("length debe ser mayor que cero.")

        if temperature <= 0:
            raise ValueError("temperature debe ser mayor que cero.")

        if top_k < 1:
            raise ValueError("top_k debe ser al menos 1.")

        if not 0 <= context_weight <= 1:
            raise ValueError("context_weight debe estar entre 0 y 1.")

        if repetition_penalty < 0:
            raise ValueError("repetition_penalty no puede ser negativo.")

        if recent_window < 0:
            raise ValueError("recent_window no puede ser negativo.")

        # Procesamiento del prompt usando el tokenizador de la clase si está definido
        if isinstance(prompt, str):
            if self.tokenizer is not None:
                prompt_words = self.tokenizer.tokenize([prompt])[0]
            else:
                prompt_words = re.findall(
                    r"\w+",
                    prompt.lower(),
                    flags=re.UNICODE,
                )
        else:
            prompt_words = [
                str(word).lower()
                for word in prompt
            ]

        if not prompt_words:
            raise ValueError("El prompt no contiene palabras válidas.")

        known_prompt_words = [
            word for word in prompt_words
            if word in self.model.vocab
        ]

        if not known_prompt_words:
            raise ValueError(
                "Ninguna palabra del prompt está en el vocabulario."
            )

        # Obtener los embeddings de todas las palabras conocidas
        prompt_word_vectors = np.stack([
            self.model.get_word_vector(word)
            for word in known_prompt_words
        ])

        # El promedio representa el contexto inicial del prompt
        prompt_context_vector = prompt_word_vectors.mean(axis=0)

        # Inicializar el estado de generación
        current_context_vector = prompt_context_vector.copy()
        generated_words = []
        rng = np.random.default_rng(random_seed)

        # Mantener el estado de evaluación del modelo
        self.model.eval()

        for _ in range(length):

            # Buscar palabras cercanas al contexto actual
            candidate_words = self.model._get_most_similar([current_context_vector],
                top_n=min(
                    len(self.model.vocab),
                    max(top_k * 5, top_k),
                )
            )

            if not candidate_words:
                break

            candidate_names = [
                word for word, _ in candidate_words
            ]

            candidate_similarities = np.array([similarity for _, similarity in candidate_words],
                dtype=np.float64,
            )

            # Penalizar repeticiones recientes
            recent_words = set(
                generated_words[-recent_window:]
                if recent_window > 0 else []
            )

            # Evitar palabras ya generadas recientemente,
            # siempre que queden alternativas.
            alternative_indices = [
                index
                for index, word in enumerate(candidate_names)
                if word not in recent_words
            ]

            if alternative_indices:
                candidate_names = [
                    candidate_names[index]
                    for index in alternative_indices
                ]
                candidate_similarities = candidate_similarities[
                    alternative_indices
                ]

            # Penalización suave para palabras presentes en el prompt
            # o repetidas anteriormente, sin prohibirlas por completo.
            seen_words = set(prompt_words + generated_words)

            candidate_similarities = candidate_similarities.copy()

            for index, word in enumerate(candidate_names):
                if word in seen_words:
                    candidate_similarities[index] -= repetition_penalty

            # Limitar la selección a los top_k candidatos
            top_indices = np.argsort(
                candidate_similarities
            )[::-1][:top_k]

            selected_candidate_words = [
                candidate_names[index]
                for index in top_indices
            ]

            selected_similarities = candidate_similarities[
                top_indices
            ]

            candidate_probabilities = softmax(selected_similarities, temperature=temperature)

            # Seleccionar la siguiente palabra
            next_word = str(
                rng.choice(
                    selected_candidate_words,
                    p=candidate_probabilities,
                )
            )

            generated_words.append(next_word)

            # Actualizar el contexto sin olvidar el prompt
            next_word_vector = self.model.get_word_vector(
                next_word
            )

            current_context_vector = (
                context_weight * prompt_context_vector
                + (1 - context_weight) * next_word_vector
            )

        # Construir el texto de salida
        continuation = " ".join(generated_words)

        if include_prompt:
            return " ".join(prompt_words + generated_words)

        return continuation