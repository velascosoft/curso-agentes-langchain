import pandas as pd
import numpy as np
import seaborn as sns

from matplotlib import pyplot as plt
from collections import Counter

class DocumentStatistics():

    def __init__(self, documents, tokens):
        sns.set_theme(style="whitegrid")
        
        plt.figure(figsize=(10, 5))

        df = pd.DataFrame({
            "documento": documents,
            "tokens": tokens
        })

        df["num_tokens"] = df["tokens"].apply(len)

        df["num_palabras"] = df["tokens"].apply(
            lambda tokens: sum(token.isalnum() for token in tokens)
        )

        df["num_tokens_unicos"] = df["tokens"].apply(
            lambda tokens: len(set(tokens))
        )

        df["diversidad_lexica"] = np.where(
            df["num_palabras"] > 0,
            df["num_tokens_unicos"] / df["num_palabras"],
            0
        )

        all_tokens = [
            token
            for tokens in df["tokens"]
            for token in tokens
        ]

        
        self.frequencies = Counter(all_tokens)
        self.token_frequencies = Counter(
            token
            for token in self.frequencies
            if token.isalpha()
        )

        self.total_docs = len(df)
        self.total_tokens = len(all_tokens)
        self.vocab_size = len(self.frequencies)

        self.df = df

    def print_statistics(self, most_common: int=15):
        
        print("=== ESTADÍSTICAS GENERALES ===")
        print(f"Total de frases: {self.total_docs:,}")
        print(f"Total de tokens: {self.total_tokens:,}")
        print(f"Tamaño del vocabulario: {self.vocab_size:,}")
        print(f"Promedio de tokens por frase: {self.df['num_tokens'].mean():.2f}")
        print(f"Mediana de tokens por frase: {self.df['num_tokens'].median():.2f}")
        print(f"Promedio de palabras por frase: {self.df['num_palabras'].mean():.2f}")
        print(f"Promedio de diversidad léxica: {self.df['diversidad_lexica'].mean():.4f}")

        top_tokens = pd.DataFrame(
            self.frequencies.most_common(most_common),
            columns=["token", "frecuencia"]
        )

        print("\n=== 15 TOKENS MÁS FRECUENTES ===")
        print(top_tokens.to_string(index=False))

        print("\n=== RESUMEN DE LOS DOCUMENTOS ===")
        print(
            self.df[[
                "num_tokens",
                "num_palabras",
                "num_tokens_unicos",
                "diversidad_lexica"
            ]].describe().round(3)
        )

    def show_distribution(self):
        sns.histplot(
            data=self.df,
            x="num_palabras",
            bins=30,
            kde=True,
            color="steelblue"
        )

        plt.title("Distribución de palabras por frases")
        plt.xlabel("Cantidad de palabras")
        plt.ylabel("Cantidad de frases")
        plt.tight_layout()
        plt.show()

    def show_top_tokens(self, most_common: int=20):
        top_tokens = pd.DataFrame(
            self.token_frequencies.most_common(most_common),
            columns=["palabra", "frecuencia"]
        ).sort_values("frecuencia", ascending=False)

        sns.barplot(
            data=top_tokens,
            x="frecuencia",
            y="palabra",
            color="steelblue"
        )

        plt.title(f"{most_common} palabras más frecuentes")
        plt.xlabel("Frecuencia")
        plt.ylabel("Palabra")
        plt.tight_layout()
        plt.show()


    def show_vocabulary_frequency(self):
        frecuencies_df = pd.DataFrame({
            "palabra": list(self.token_frequencies.keys()),
            "frecuencia": list(self.token_frequencies.values())
        })

        sns.histplot(
            data=frecuencies_df,
            x="frecuencia",
            bins=40,
            color="darkorange"
        )

        plt.title("Distribución de frecuencias del vocabulario")
        plt.xlabel("Cantidad de apariciones de cada palabra")
        plt.ylabel("Cantidad de palabras distintas")
        plt.tight_layout()
        plt.show()

    def show_variability_sentences(self):

        sns.boxplot(
            data=self.df,
            x="num_palabras",
            color="mediumpurple"
        )

        plt.title("Variabilidad de la longitud de las frases")
        plt.xlabel("Cantidad de palabras por frase")
        plt.tight_layout()
        plt.show()