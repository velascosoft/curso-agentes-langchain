from collections import Counter

class TokenMapper():

    SPECIAL_TOKENS = [
        "<pad>",
        "<unk>",
        "<bos>",
        "<eos>"
    ]

    def __init__(
        self,
        documents,
        include_special_tokens: bool = True,
        keep_sequence_order: bool = False,
        min_frequency: int = 1
    ):

        if min_frequency < 1:
            raise ValueError("min_frequency debe ser al menos 1")

        documents = list(documents)

        frequencies = Counter(
            token
            for document in documents
            for token in document
        )

        if keep_sequence_order:
            tokens = list(dict.fromkeys(
                token
                for document in documents
                for token in document
                if frequencies[token] >= min_frequency
            ))

        else:
            tokens = sorted(
                token
                for token, frequency in frequencies.items()
                if frequency >= min_frequency
            )

        self.tokens = [
            token for token in tokens
            if token not in self.SPECIAL_TOKENS
        ]

        if include_special_tokens:
            self.tokens = self.SPECIAL_TOKENS + self.tokens

        self.token_to_index = {
            token: idx
            for idx, token in enumerate(self.tokens)
        }

        self.index_to_token = {
            idx: token
            for idx, token in enumerate(self.tokens)
        }

        self.include_special_tokens = include_special_tokens

        if include_special_tokens:
            self.unk_id = self.token_to_index["<unk>"]
            self.pad_id = self.token_to_index["<pad>"]
            self.bos_id = self.token_to_index["<bos>"]
            self.eos_id = self.token_to_index["<eos>"]


    def map_to_index(self, tokens):
        """Convierte una secuencia de tokens en una lista de IDs."""
        if not tokens:
            return []

        # Si ya son enteros (ej. si se ejecuta la celda más de una vez), no borrar los datos
        if isinstance(tokens[0], (int,)):
            return list(tokens)

        if self.include_special_tokens:
            ids = [
                self.token_to_index.get(token, self.unk_id)
                for token in tokens
            ]

        else:
            ids = [
                self.token_to_index[token]
                for token in tokens
                if token in self.token_to_index
            ]

        if self.include_special_tokens:

            ids.insert(0, self.bos_id)
            ids.append(self.eos_id)

        return ids

    def map_to_token(self, ids):
        """Convierte IDs en texto, restaurando espacios y puntuación."""
        tokens = [
            self.index_to_token.get(int(idx), "<unk>")
            for idx in ids
        ]

        return tokens