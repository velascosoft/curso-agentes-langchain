import spacy
import re
import unicodedata
import string

from typing import Callable, Iterable
from nltk.corpus import stopwords

class DocumentsCleaner():

    def __init__(self):
        self.nlp = spacy.load("es_core_news_sm", disable=["ner", "parser"])

    @staticmethod
    def _transform(
        documents: Iterable[str],
        function: Callable[[str], str],
        *,
        discard_empty: bool = False
    ) -> list[str]:
        """Aplica una transformación y devuelve una nueva lista."""
        result = [function(document) for document in documents]
        return [doc for doc in result if doc] if discard_empty else result

    def delete_init_final_chars(self, documents):
        """Elimina espacios al inicio y al final y descarta documentos vacíos."""
        return self._transform(
            documents, str.strip, discard_empty=True
        )

    def to_lower_case(self, documents):
        """Convierte los documentos a minúsculas."""
        return self._transform(documents, str.lower)

    def delete_accents(self, documents):
        """Elimina los diacríticos de los documentos."""
        def remove(text):
            return unicodedata.normalize('NFKD', text).encode('ASCII', 'ignore').decode('utf-8')

        return self._transform(documents, remove)

    def remove_punctuation(self, documents):
        """Elimina todos los signos de puntuación estándar."""
        table = str.maketrans('', '', string.punctuation)
        return self._transform(documents, lambda doc: doc.translate(table))

    def normalize_multiple_spaces(self, documents):
        """Reduce los espacios consecutivos a uno solo."""
        return self._transform(
            documents,
            lambda document: re.sub(r'\s+', ' ', document).strip())

    def conserve_documents_with_than_words(self, documents, n=5):
        """Conserva documentos con más de n palabras."""
        return [
            document
            for document in documents
            if document and len(document.split()) > n
        ]

    def filter_rgx(self, documents, rgx):
        """Descarta documentos que coinciden con el patrón
        o que tienen menos de dos líneas.
        """
        pattern = re.compile(rgx)

        return [
            document
            for document in documents
            if not pattern.match(document)
            and len(document.split('\n')) >= 2
        ]

    def normalize_urls_and_emails(self, documents, replace_with_tag=True):
        """Elimina URLs y correos o los reemplaza por etiquetas genéricas."""
        url_pattern = re.compile(r'https?://\S+|www\.\S+')
        email_pattern = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b')

        def clean(text):
            text = url_pattern.sub('[URL]' if replace_with_tag else '', text)
            return email_pattern.sub('[EMAIL]' if replace_with_tag else '', text)

        return self._transform(documents, clean)

    def normalize_numbers(self, documents):
        """Reemplaza cualquier secuencia numérica por la palabra o etiqueta [NUM]."""
        return self._transform(documents, lambda doc: re.sub(r'\d+', '[NUM]', doc))

    def remove_stopwords(self, documents, language='spanish'):
        """Elimina palabras vacías (stopwords) del idioma especificado."""
        stop_words = set(stopwords.words(language))
        def clean(text):
            return ' '.join([word for word in text.split() if word.lower() not in stop_words])
        return self._transform(documents, clean)

    def lemmatize(self, documents):
        """Convierte las palabras de los documentos a su lema base."""
        def clean(text):
            doc = self.nlp(text)
            return ' '.join([token.lemma_ for token in doc])
        return self._transform(documents, clean)