import re

from pyphen import Pyphen

class SyllableTokenizer():

    def __init__(self, language="es"):
        self.dic = Pyphen(lang=language)

    def tokenize(self, documents):
        """
        Separa palabras, números y signos de puntuación
        """
        tokenized_documents = []
        
        for doc in documents:
            tokens = re.findall(r"\w+|[^\w\s]", doc, re.UNICODE)

            doc_tokens = []

            for token in tokens:
                if token.isalpha():
                    syllables = self.dic.inserted(token.lower()).split("-")
                    doc_tokens.extend(syllables)
                else:
                    doc_tokens.append(token)

            tokenized_documents.append(doc_tokens)

        return tokenized_documents