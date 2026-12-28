import re

class WordTokenizer():

    def __init__(self):
        self.pattern = re.compile(r"\w+|[^\w\s]", re.UNICODE)

    def tokenize(self, documents, min_frequency: int | None = None):
        """
        Separa palabras, números y signos de puntuación
        """
        tokens = [
            self.pattern.findall(doc)
            for doc in documents
        ]

        if min_frequency:
            if min_frequency < 0:
                raise ValueError("min_frequency debe ser al menos 1")
            

        return tokens