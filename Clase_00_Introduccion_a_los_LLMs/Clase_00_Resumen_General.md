# Clase 00 — Resumen general: de las reglas lingüísticas a GPT-2

> Documento de cierre de la Clase 00. Resume **qué problema resuelve cada técnica, cómo funciona matemáticamente, cómo está implementada y qué la diferencia de las demás**, siguiendo el recorrido de los nueve notebooks del curso.

**Recorrido completo:**

```
Reglas lingüísticas → One-Hot → Bag of Words → TF-IDF / LSA → Cadenas de Markov
→ Word2Vec → RNN / LSTM / GRU → Transformer encoder (BERT) → Transformer decoder (GPT-2)
```

La pregunta que guía toda la clase es siempre la misma: **¿cómo representamos el lenguaje y cómo aprendemos/estimamos la probabilidad del siguiente token a partir de su contexto?** Cada técnica responde con un formalismo distinto y, al hacerlo, deja una limitación que motiva el siguiente salto.

---

## Índice

1. [Mapa general de la clase](#1-mapa-general-de-la-clase)
2. [Arquitectura común de código](#2-arquitectura-común-de-código)
3. [Técnicas simbólicas y de conteo](#3-técnicas-simbólicas-y-de-conteo)
   - [3.1 Reglas lingüísticas (`00_0`)](#31-reglas-lingüísticas-00_0)
   - [3.2 One-Hot Encoding (`00_1`)](#32-one-hot-encoding-00_1)
   - [3.3 Bag of Words (`00_2`)](#33-bag-of-words-00_2)
   - [3.4 TF-IDF y LSA (`00_3`)](#34-tf-idf-y-lsa-00_3)
4. [Modelos probabilísticos y embeddings estáticos](#4-modelos-probabilísticos-y-embeddings-estáticos)
   - [4.1 Cadenas de Markov y n-gramas (`00_4`)](#41-cadenas-de-markov-y-n-gramas-00_4)
   - [4.2 Word2Vec con negative sampling (`00_5`)](#42-word2vec-con-negative-sampling-00_5)
5. [Modelos neuronales contextuales](#5-modelos-neuronales-contextuales)
   - [5.1 RNN, LSTM y GRU (`00_6`)](#51-rnn-lstm-y-gru-00_6)
   - [5.2 Transformer encoder-only: BERT (`00_7`)](#52-transformer-encoder-only-bert-00_7)
   - [5.3 Transformer decoder-only: GPT-2 (`00_8`)](#53-transformer-decoder-only-gpt-2-00_8)
6. [Comparativa general](#6-comparativa-general)
7. [Contratos de datos, collators y entrenamiento](#7-contratos-de-datos-collators-y-entrenamiento)
8. [Guía práctica: qué técnica usar según el objetivo](#8-guía-práctica-qué-técnica-usar-según-el-objetivo)
9. [Glosario](#9-glosario)
10. [Cómo recorrer la clase](#10-cómo-recorrer-la-clase)

---

## 1. Mapa general de la clase

| Notebook | Técnica / modelo | ¿Qué produce? | ¿Qué aprende de los datos? | Aporte principal | Limitación que deja |
|---|---|---|---|---|---|
| `00_0` | Reglas lingüísticas | Tokens, categorías POS, stems, temas | Nada: todo son diccionarios y reglas escritas a mano | Base simbólica transparente | No se adapta, ambigüedad, reglas frágiles |
| `00_1` | One-Hot | Un vector binario por palabra | Nada: solo identidad del token | Primer paso a representación vectorial | Vectores ortogonales: similitud 0 entre palabras |
| `00_2` | Bag of Words | Matriz documento × palabra con conteos | Frecuencias absolutas del corpus | Vectoriza documentos completos | Ignora orden; sinónimos no se parecen; vectores idénticos para palabras homogéneas |
| `00_3` | TF-IDF + LSA | Matriz TF-IDF dispersa y proyección densa (SVD) | Frecuencia e importancia de términos; temas latentes | Pondera términos distintivos y descubre temas | Sigue siendo bolsa de palabras; sin contexto ni orden; vocabulario rígido |
| `00_4` | Cadena de Markov / n-gramas | Matriz de transición entre tokens | Conteos de transiciones locales | Modela orden y permite **generar** token a token | Memoria corta, explosión de estados, no generaliza semánticamente |
| `00_5` | Word2Vec (Skip-gram + Negative Sampling) | Embeddings densos por palabra | Coocurrencias locales en ventana | Vectores semánticos aprendidos; analogías | Un único vector por palabra (no contextual) |
| `00_6` | RNN / LSTM / GRU | Secuencia de estados ocultos y logits | Peso de transiciones y embeddings | Modela secuencia con memoria; LM neuronal | Procesamiento secuencial, cuello de botella en `h_t`, dependencias largas |
| `00_7` | Transformer encoder-only (BERT) | Vectores contextuales por token | Relaciones bidireccionales, MLM y NSP | Contexto bidireccional con atención paralelizable | No es un modelo generativo; requiere fine-tuning o cabezas |
| `00_8` | Transformer decoder-only (GPT-2) | Distribución del siguiente token y texto generado | Predicción autorregresiva con máscara causal | LM generativo moderno desde cero | Costo cuadrático en `L`; necesita datos y compute; sin KV cache en la versión didáctica |

**Dos ejes de evolución:**

1. **Representación:** reglas/diccionarios → vectores dispersos por conteo (One-Hot, BoW, TF-IDF) → vectores densos estáticos (Word2Vec) → representaciones densas **contextuales** (BERT, GPT-2).
2. **Modelado del orden:** bolsas sin orden → ventanas locales exactas (Markov, Word2Vec) → estado recurrente (RNN/LSTM/GRU) → atención sobre toda la secuencia (Transformers).

---

## 2. Arquitectura común de código

Todos los notebooks reutilizan la misma librería `nlp` y el mismo pipeline de trabajo:

```
Corpus → DocumentsCleaner → Tokenizer (WordTokenizer / WordPiece / BPE)
→ TokenMapper → split train/val → Dataset iterable + Collator
→ Modelo (NLPModel / NLPAutoregresiveModel) → Loss + Optimizer + Scheduler
→ Trainer (NLPModelTrainer) → Query (NLPModelQuery) + visualizaciones
```

### Piezas clave

- **`Corpus` y `DocumentsCleaner`**: cargan el corpus (por ejemplo `spanish_corpus_500mb.jsonl`) y aplican normalización configurable: minúsculas, quitar caracteres extremos, normalizar espacios/números/URLs/correos, descartar documentos cortos, eliminar acentos.
- **Tokenizadores**:
  - `WordTokenizer`: tokenización por palabras para BoW, TF-IDF, Markov, Word2Vec y RNN.
  - WordPiece (entrenado en `00_7`): subpalabras con vocabulario de 30.000 tokens para BERT.
  - Byte-Level BPE (entrenado en `00_8`): fusiones sobre bytes con vocabulario de 8.192 tokens para GPT-2, sin tokens `[UNK]`.
- **`TokenMapper`**: diccionario bidireccional `token_to_index` / `index_to_token`; gestiona tokens especiales (`<pad>`, `<unk>`, `<bos>`, `<eos>` o `[PAD]`, `[CLS]`, `[SEP]`, `[MASK]`, `<|endoftext|>`), vocabulario mínimo por frecuencia y `pad_id`.
- **`Dataset` iterable (`IterableDataset`)**: genera ejemplos **sobre la marcha** (ventanas, pares centro-contexto, pares NSP, etc.), con buffer de mezcla y reparto entre workers, para no materializar el corpus completo en memoria.
- **Collator (`collate_fn`)**: convierte la lista de ejemplos en un batch de tensores `torch.long` con padding dinámico y, en Word2Vec, además muestrea negativos. Es la frontera entre "ejemplo del dataset" y "contrato de entrada del modelo".
- **Modelos**: heredan de `NLPModel` o `NLPAutoregresiveModel` y exponen `feature_matrix` para inspeccionar embeddings. Los modelos de lenguaje (`RNNLanguageModel`, `GPT2LMHeadModel`, `Word2Vector`) implementan generación autorregresiva o expuesta mediante `generate_tokens`.
- **Entrenamiento**: `NLPModelTrainer` centraliza validaciones, early stopping, historial y métricas; cada modelo tiene su trainer (`RNNLanguageModelTrainer`, `BERTTrainer`, `GPT2Trainer`, `Word2VectorTrainer`) que define el loop de pérdida/optimización.
- **Evaluación y visualización**: pérdida, perplejidad (`exp(loss)`), accuracy, norma de gradientes, learning rate, embeddings proyectados con PCA, matrices de atención y estadísticas de similitud (`nlp.functions.metrics`).

---

## 3. Técnicas simbólicas y de conteo

### 3.1 Reglas lingüísticas (`00_0`)

**Idea:** el conocimiento lingüístico se escribe explícitamente como reglas, diccionarios y expresiones regulares. No hay parámetros aprendidos.

**Pipeline implementado:**

```
texto crudo → normalización → tokenización regex → stopwords
→ stemming (Snowball español) → etiquetado POS por reglas
→ sintagmas nominales (patrones POS) → categorización temática
→ separación silábica y métrica
```

**Qué hace cada regla:**

- **Stopwords:** filtra palabras vacías usando una lista de NLTK adaptada al corpus sin tildes.
- **Stemming:** reduce variantes morfológicas con `SnowballStemmer("spanish")`.
- **POS tagging:** asigna categoría gramatical con léxicos de palabras funcionales, listas de verbos frecuentes, sufijos y heurísticas contextuales simples (por ejemplo, después de un pronombre suele venir un verbo).
- **Sintagmas nominales:** patrones como `DET ADJ? SUST` o `SUST ADJ`.
- **Categorización temática:** diccionarios de palabras clave por tema, comparando *stems*.
- **Sílabas:** tokenizador silábico por reglas para métrica.

**Por qué existe y por qué no alcanza:**

- **Ventajas:** transparente, explicable, sin datos de entrenamiento, útil para normalización, extracción exacta, validaciones y sistemas interpretables.
- **Limitaciones:**
  - ambigüedad y contexto (`"que"`, `"el"`, `"cantar"` pueden cumplir varias funciones);
  - explosión de reglas y excepciones morfológicas;
  - no aprende de los datos: una palabra o error nuevo requiere una regla nueva;
  - frágil ante sinónimos, variantes, errores de tipeo, ironía;
  - poca semántica: una lista de palabras clave no entiende relaciones entre conceptos.

> **Salto:** en lugar de programar reglas, representar el texto con vectores y dejar que los patrones emerjan de los datos.

---

### 3.2 One-Hot Encoding (`00_1`)

**Idea:** cada palabra del vocabulario $V = \{w_1,\dots,w_N\}$ se representa con un vector de dimensión $N$ con un único `1` en su posición:

$$\mathbf{e}(w_i) = [0,\dots,0,1,0,\dots,0] \in \mathbb{R}^N$$

**Propiedades:**

- Codifica **identidad**, no frecuencia ni significado.
- Dos palabras distintas tienen producto punto $0$, por lo que:

$$\text{SimilitudCoseno}(\mathbf{e}(w_i), \mathbf{e}(w_j)) = \frac{\mathbf{e}(w_i)\cdot \mathbf{e}(w_j)}{\|\mathbf{e}(w_i)\|\|\mathbf{e}(w_j)\|} = 0$$

- Todos los vectores tienen la misma norma ($1$) y son ortogonales entre sí.

**Por qué se usa y por qué se abandona:** es la forma más simple de convertir tokens en tensores y la base conceptual de los embeddings. Pero la **ortogonalidad total** implica que `"cantar"` y `"guitarra"` son tan distintas como cualquier par de palabras: no hay semántica ni generalización. Además la dimensión crece con el vocabulario.

---

### 3.3 Bag of Words (`00_2`)

**Idea:** representar cada **documento** como un vector de frecuencias absolutas sobre el vocabulario, ignorando el orden:

$$f_{i,j} = \text{count}(w_j, d_i), \qquad \mathbf{v}_i = [f_{i,1},\dots,f_{i,N}] \in \mathbb{R}^N$$

La matriz completa $\mathbf{X} \in \mathbb{R}^{M \times N}$ (documentos × vocabulario) es la **matriz de términos-documentos**.

**Ventajas:** simple, interpretable, funciona bien como baseline en clasificación o recuperación. Permite consultar tanto el vector de un documento (mezcla de palabras) como el de una palabra (frecuencia por documento).

**Limitaciones:**

1. **Pérdida del orden y la sintaxis:** `"el perro muerde al hombre"` y `"el hombre muerde al perro"` producen el mismo vector.
2. **Ortogonalidad y falta de semántica:** palabras sinónimas o morfológicamente emparentadas no tienen cercanía implícita.
3. **Vectores idénticos:** dos palabras distintas que aparecen la misma cantidad de veces en los mismos documentos tienen exactamente el mismo vector y similitud coseno `1.0` (el notebook lo demuestra agrupando columnas idénticas).
4. **Dispersión y dimensión:** una dimensión por palabra del vocabulario, con la mayoría de celdas en cero.

---

### 3.4 TF-IDF y LSA (`00_3`)

#### TF-IDF

Pondera cada término según su importancia en un documento **relativa a todo el corpus**:

$$TF(t,d) = \frac{\text{count}(t,d)}{\sum_{t' \in d} \text{count}(t',d)}$$

$$IDF(t,D) = \log\left(\frac{1+M}{1+\left|\{d \in D : t \in d\}\right|}\right) + 1$$

$$TF\text{-}IDF(t,d,D) = TF(t,d) \times IDF(t,D)$$

- El **TF** mide presencia local en el documento.
- El **IDF** baja el peso de palabras que aparecen en casi todos los documentos (stopwords) y sube el de términos distintivos.
- El **logaritmo** comprime diferencias extremas y el `+1` evita divisiones por cero y puntajes nulos.
- Un TF-IDF alto combina **alta frecuencia en el documento** con **baja frecuencia en el corpus**.

**Limitaciones:** depende de coocurrencia exacta; sinónimos tienen similitud `0`; no detecta orden/sintaxis; vocabulario rígido (palabras fuera de vocabulario quedan sin representación); matriz enorme y dispersa (~99% de ceros en el corpus de ejemplo).

#### LSA (Latent Semantic Analysis)

Sobre la matriz TF-IDF dispersa se aplica un **SVD truncado**:

$$\mathbf{X}_{M \times N} \approx \mathbf{U}_{M \times k}\,\boldsymbol{\Sigma}_{k \times k}\,\mathbf{V}^\top_{k \times N}$$

- $\mathbf{U}\boldsymbol{\Sigma}$ da una representación **densa** de cada documento en $k$ dimensiones latentes ("temas").
- $\mathbf{V}^\top$ representa cada palabra en ese mismo espacio.
- La proyección **suaviza** la coincidencia exacta: documentos o palabras pueden parecerse por compartir patrones de coocurrencia aunque no usen los mismos términos.

**Resultado ilustrativo del notebook:** `santos`–`dios` sube de `0.105` a `0.484`; `cantar`–`historia` de `0.221` a `0.579`; `cielo`–`dios` pasa de `0` a `0.122` tras proyectar con 50 componentes latentes.

**Compromisos:**

- `k` (componentes) es un hiperparámetro: pocos mezclan temas, demasiados reducen la compresión y el filtrado de ruido.
- Sigue siendo un modelo de **bolsa de palabras**: no entiende orden, sintaxis ni sinónimos fuera de las coocurrencias observadas.
- Los temas latentes son menos interpretables que palabras individuales.
- LSA es una transformación estática sobre todo el corpus; no modela contexto por aparición.

> **Salto:** aprender representaciones densas directamente de los datos, con un objetivo de predicción de contexto, en lugar de factorizar una matriz de conteos. Eso es **Word2Vec**.

---

## 4. Modelos probabilísticos y embeddings estáticos

### 4.1 Cadenas de Markov y n-gramas (`00_4`)

**Idea:** modelar la probabilidad del siguiente token dado un contexto local de $n$ tokens previos:

$$P(W_t = w_j \mid W_{t-n},\dots,W_{t-1}) = \frac{\text{count}(W_{t-n},\dots,W_{t-1},w_j)}{\sum_{w \in S}\text{count}(W_{t-n},\dots,W_{t-1},w)}$$

Cada fila de la **matriz de transición** $\mathbf{P}$ corresponde a un contexto y sus probabilidades suman $1$. Para orden $n=1$ son bigramas (pares); para $n=2$, trigramas.

**Cómo genera texto:**

1. Se ubica el contexto actual.
2. Se lee su fila de probabilidades de transición.
3. Se muestrea el siguiente token (directamente o con **temperatura** y **`top_k`**).
4. Se actualiza el contexto y se repite.

**Temperatura y `top_k`:**

- $T < 1$: distribución más picuda, texto más repetitivo/conservador.
- $T > 1$: distribución más plana, más diversidad y más errores.
- `top_k`: limita los candidatos a los $k$ más probables antes de muestrear (`top_k=1` es greedy).

Estos mismos controles reaparecen en RNN y GPT-2: el muestreo de un LM es el mismo problema en todas las escalas.

**Modulación con IDF:** una cadena pura tiende a quedar atrapada en palabras frecuentes (`de`, `la`, `que`, `el`). Se re-ponderan las transiciones por la rareza del destino:

$$P_{\text{IDF}}(w_j \mid \text{contexto}) = \frac{P(w_j \mid \text{contexto})\,\text{IDF}(w_j)^\gamma}{\sum_k P(w_k \mid \text{contexto})\,\text{IDF}(w_k)^\gamma}$$

- $\gamma = 0$: cadena estándar.
- $\gamma = 1$: sesgo proporcional a la especificidad del término.
- $\gamma > 1$: sesgo fuerte hacia términos distintivos.

**Limitaciones:**

- **Memoria corta:** solo ve las últimas $n$ palabras; no recuerda tema, sujeto ni dependencias largas.
- **Explosión de estados:** al pasar de $n=1$ a $n=3$ los contextos únicos crecen enormemente y la matriz queda casi vacía.
- **Contextos no vistos:** si el contexto no apareció en el corpus no hay distribución aprendida (se necesitan *smoothing*, *backoff*, interpolación).
- **Sin generalización semántica:** `"gaucho"` y `"criollo"` son estados distintos salvo que compartan contextos exactos.
- **Bucles y repeticiones:** sin representación global del discurso.
- **Sin criterio de finalización aprendido.**

> **Salto:** en lugar de contar contextos exactos, aprender **vectores densos** donde palabras con usos similares queden cerca: **Word2Vec**.

---

### 4.2 Word2Vec con negative sampling (`00_5`)

**Idea (Skip-gram):** una palabra se define por sus compañeras de contexto. Para cada palabra central $w_I$ y cada palabra de contexto $w_O$ dentro de una ventana de tamaño $c$, se maximiza:

$$\mathcal{L} = \frac{1}{T}\sum_{t=1}^{T}\sum_{\substack{-c \le j \le c \\ j \neq 0}} \log P(w_{t+j}\mid w_t)$$

La probabilidad completa con softmax sería:

$$P(w_O \mid w_I) = \frac{\exp(\mathbf{v}'^\top_{w_O}\mathbf{v}_{w_I})}{\sum_{w=1}^{|V|}\exp(\mathbf{v}'^\top_{w}\mathbf{v}_{w_I})}$$

Pero el denominador suma sobre **todo el vocabulario** en cada paso, lo que es prohibitivamente caro. **Negative sampling** evita esa suma: por cada par positivo sortea $k$ palabras "negativas" (que no son contexto real) y resuelve un problema de clasificación binaria con sigmoide:

$$\mathcal{L}_{NS} = \log\sigma(\mathbf{v}'^\top_{w_O}\mathbf{v}_{w_I}) + \sum_{i=1}^{k}\log\sigma(-\mathbf{v}'^\top_{w_i}\mathbf{v}_{w_I}),\qquad w_i \sim P_n(w)$$

- El primer término **atrae** centro y contexto real.
- El segundo **repele** el centro de cada negativo.
- En código se minimiza el negativo de esta expresión (`NegativeSamplingLoss`), con `logsigmoid` y `torch.bmm` para los productos contra todos los negativos del batch.

**Cómo se implementa en el notebook:**

- **`Word2VectorDataset`**: recorre documentos, arma pares `(centro, contexto)` en ventanas (`window=5`, ventana dinámica opcional), los mezcla por bloques y **ya entrega mini-batches** `(B, 2)`. Por eso el `DataLoader` usa `batch_size=None`.
- **`Word2Vector`**: tiene **dos matrices de embeddings**, `center_embeddings` y `context_embeddings`. El `feature_matrix` expuesto usa la central.
- **`NegativeSamplingCollator`**: recibe los pares, sortea negativos con
  $$P_n(w) \propto \text{freq}(w)^{0.75}$$
  (el `0.75` suaviza el dominio de las palabras ultra-frecuentes) y **rechaza por remuestreo** que un negativo sea igual al centro o al contexto positivo. Devuelve `(centers, positives, negatives)`.
- **`Word2VectorTrainer`**: entrena con esa pérdida; luego el notebook inspecciona vecinos, estadísticas de los espacios, mapas de similitud, analogías y proyecciones PCA.

**Por qué importa:**

- Los embeddings son **densos, de baja dimensión y aprendidos** de datos; palabras con contextos similares quedan cerca.
- Surgen propiedades geométricas como:

$$\text{Rey} - \text{Hombre} + \text{Mujer} \approx \text{Reina}$$

- A diferencia de BoW/TF-IDF, la similitud no depende de compartir términos exactos, sino de haber sido usados en contextos parecidos.

**Limitación clave:** cada palabra tiene **un único vector**, sin importar el contexto en que aparece. `"banco"` (asiento) y `"banco"` (entidad financiera) comparten el mismo vector, y el orden dentro de la ventana se pierde. Eso motiva modelos **contextuales**.

---

## 5. Modelos neuronales contextuales

### 5.1 RNN, LSTM y GRU (`00_6`)

**Objetivo:** modelar la secuencia como probabilidad condicional del siguiente token:

$$P(w_1,\dots,w_T) = \prod_{t=1}^{T} P(w_t \mid w_1,\dots,w_{t-1})$$

La RNN resume el prefijo en un **estado oculto** $h_t$ y predice el siguiente token:

$$x_t = E[w_t] \in \mathbb{R}^{d_{emb}}$$

$$h_t = \tanh(W_x x_t + W_h h_{t-1} + b_h)$$

$$z_t = W_o h_t + b_o, \qquad \hat{p}_t = \operatorname{softmax}(z_t)$$

**Entrenamiento:**

- **Teacher forcing:** en cada posición se alimenta el token real $w_t$ (no el predicho) y se entrena a predecir $w_{t+1}$. El dataset arma ventanas de `seq_len + 1` y el collator devuelve `(input_ids, target_ids)` con `input=tokens[:-1]`, `target=tokens[1:]`, alineados posición a posición.
- **Pérdida:** entropía cruzada promedio (ignorando `pad_id`).
- **Perplejidad:** $\text{PPL} = \exp(\mathcal{L})$; mide cuántas opciones igualmente probables baraja el modelo en promedio (un modelo uniforme sobre $V$ tokens da pérdida $\ln V$ y PPL $V$).

**BPTT y problemas de gradiente:** al desplegar la recurrencia y compartir pesos, el gradiente respecto a $W_h$ es un producto de muchos Jacobianos. Si las normas son menores que 1 se desvanece (**vanishing**); si son mayores que 1 explota (**exploding**). Se mitiga con **gradient clipping** (`clip_grad_norm_(..., 1.0)`); para el olvido de largo plazo se usan compuertas.

**LSTM:** mantiene estado de celda $c_t$ y tres compuertas:

$$f_t = \sigma(W_f[h_{t-1},x_t]+b_f),\quad i_t = \sigma(W_i[h_{t-1},x_t]+b_i)$$
$$\tilde{c}_t = \tanh(W_c[h_{t-1},x_t]+b_c),\quad o_t = \sigma(W_o[h_{t-1},x_t]+b_o)$$
$$c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t,\qquad h_t = o_t \odot \tanh(c_t)$$

La conexión aditiva de $c_t$ permite que el gradiente fluya más fácilmente por el tiempo.

**GRU:** versión más liviana con dos compuertas (actualización $z_t$ y reset $r_t$), sin estado de celda separado:

$$\tilde{h}_t = \tanh(W_h[r_t \odot h_{t-1}, x_t] + b_h),\qquad h_t = (1-z_t)\odot h_{t-1} + z_t \odot \tilde{h}_t$$

El notebook implementa las tres variantes con `cell_type ∈ {"rnn", "lstm", "gru"}` en `RNNLanguageModel`, y usa una configuración didáctica (`embedding_dim=128`, `hidden_dim=256`, `num_layers=1`, `TRAIN_STEPS=400`).

**Generación:** autorregresiva: prompt → distribución del siguiente token → temperatura → `top_k` → muestreo → agregar token → repetir hasta `max_new_tokens` o `<eos>`.

**Limitaciones:**

- **Procesamiento secuencial:** $h_t$ depende de $h_{t-1}$; no se paraleliza a lo largo de la secuencia en inferencia.
- **Cuello de botella:** todo el pasado debe caber en un vector de dimensión fija $d_h$.
- **Dependencias largas:** LSTM/GRU mejoran, pero siguen sufriendo con distancias grandes.
- **BPTT costoso** y contexto limitado.

> **Salto:** reemplazar la recurrencia por **self-attention**, donde cada token mira directamente a cualquier otro en un solo paso. Nace el **Transformer**.

---

### 5.2 Transformer encoder-only: BERT (`00_7`)

**Idea:** BERT (*Bidirectional Encoder Representations from Transformers*) toma solo el **encoder** del Transformer original. Lee la secuencia completa en ambas direcciones y produce una representación **contextual** por token: el vector de `"banco"` cambia según la oración.

#### Self-attention: Query, Key, Value

Cada token $x_i$ se proyecta con tres matrices aprendidas:

$$q_i = W_Q x_i, \qquad k_i = W_K x_i, \qquad v_i = W_V x_i$$

Se compara la consulta con todas las llaves, se escala y se aplica softmax para obtener pesos $\alpha_{ij}$, y la salida es una suma ponderada de los Values:

$$s_{ij} = \frac{q_i^\top k_j}{\sqrt{d_k}},\qquad \alpha_{ij} = \operatorname{softmax}_j(s_{ij}),\qquad z_i = \sum_j \alpha_{ij} v_j$$

En forma matricial:

$$\operatorname{Attention}(Q,K,V) = \operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)V$$

donde $M$ es la máscara de padding (`0` para tokens válidos, `-1e9` para `[PAD]`), que impide que el padding reciba atención.

**¿Por qué escalar por $\sqrt{d_k}$?** Si $q$ y $k$ tienen componentes con varianza $\approx 1$, el producto punto tiene varianza $\approx d_k$. Sin escalar, los scores crecen con la dimensión, el softmax se satura y los gradientes se vuelven diminutos.

**Multi-Head Attention:** en lugar de una sola atención, se divide $d_{model}$ en $H$ cabezas de dimensión $d_k = d_{model}/H$; cada cabeza aprende sus proyecciones y patrones distintos; luego se concatenan y se proyectan con $W_O$:

$$\operatorname{MultiHead}(X) = \operatorname{Concat}(\operatorname{head}_1,\dots,\operatorname{head}_H)\,W_O$$

Cada cabeza produce una matriz $(L\times L)$ de pesos: una puede mirar el token anterior, otra relaciones gramaticales, otra `[CLS]`, etc.

**Bloque encoder** (implementación del notebook, con LayerNorm posterior a la suma residual):

$$A = \operatorname{MultiHead}(X,X,X,M)$$
$$H_1 = \operatorname{LayerNorm}(X + \operatorname{Dropout}(A))$$
$$\operatorname{FFN}(u) = W_2\,\operatorname{GELU}(W_1 u + b_1) + b_2$$
$$H_2 = \operatorname{LayerNorm}(H_1 + \operatorname{Dropout}(\operatorname{FFN}(H_1)))$$

La dimensión interna de la FFN es $4\,d_{model}$. Las conexiones residuales facilitan el flujo del gradiente en redes profundas.

#### Embeddings de entrada

La entrada de BERT es la suma de tres embeddings:

$$x_i = E^{tok}[token_i] + E^{seg}[segmento_i] + PE_i$$

- **Token:** embedding aprendido por token del vocabulario WordPiece (30.000 tokens).
- **Segmento:** embedding aprendido con 3 valores (`0` padding, `1` oración A, `2` oración B).
- **Posición:** en esta implementación, codificación sinusoidal fija (seno/coseno) para dar noción de orden.

#### Pre-entrenamiento: MLM + NSP

BERT no predice "la siguiente palabra"; se preentrena con dos objetivos simultáneos:

**1. Masked Language Model (MLM):** se selecciona ~15% de los tokens (palabras completas y luego sus subpalabras WordPiece) y:

- 80% se reemplaza por `[MASK]`,
- 10% por un token aleatorio del vocabulario,
- 10% se deja igual.

En esas posiciones se predice el token original usando la salida contextual $h_i$:

$$\mathcal{L}_{MLM} = -\sum_{i\in \mathcal{M}} \log p_\theta(w_i \mid \tilde{X})$$

Las posiciones no enmascaradas y los `[PAD]` se ignoran (`ignore_index=pad_id`). Por eso el `bert_label` tiene el token original solo donde se enmascaró y `pad_id` en el resto.

**2. Next Sentence Prediction (NSP):** se toma la representación del token `[CLS]`, que resume la secuencia, y se clasifica si la oración B sigue realmente a la A:

$$\mathcal{L}_{NSP} = -\log p_\theta(y \mid A,B)$$

En el dataset, el 50% de los pares son consecutivos ($y=1$) y el 50% son aleatorios ($y=0$). El par se arma como:

```
[CLS] oración A [SEP] oración B [SEP]
segmento: 1 ... 1        2 ... 2
```

La pérdida total es:

$$\mathcal{L} = \mathcal{L}_{MLM} + \mathcal{L}_{NSP}$$

⚠️ **Detalle clave:** `BERTLoss` usa dos `NLLLoss` separadas: la de MLM con `ignore_index=pad_id` y la de NSP **sin** ignorar la clase `0`, porque `0` es la etiqueta válida "no es la siguiente oración".

**Implementación didáctica:** `BERT` (embeddings + `EncoderLayer` apilados), `BERTLM` (BERT + `MaskedLanguageModel` + `NextSentencePrediction`), `BERTLoss`, `BERTTrainer`. Configuración del notebook: `d_model=128`, `n_layers=2`, `heads=4`, `max_len=64`, vocabulario WordPiece de 30.000, 500 pasos, `Adam` con `ScheduledOptim` (warmup + decaimiento inverso de raíz cuadrada).

**Para qué sirve el modelo entrenado:**

- Representaciones contextuales (`BERTEmbeddingQuery`).
- Rellenar tokens enmascarados (MLM): pedirle al modelo distribuciones en posiciones `[MASK]`.
- Predecir si dos oraciones son consecutivas (NSP).
- Como encoder base para fine-tuning en clasificación, NER, question answering, etc.

**Limitación:** BERT es un encoder bidireccional, no un modelo de lenguaje generativo; no genera texto token a token de forma natural y en la práctica suele fine-tunearse para una tarea.

---

### 5.3 Transformer decoder-only: GPT-2 (`00_8`)

**Idea:** GPT-2 (*Generative Pre-trained Transformer 2*) se queda con el **decoder** del Transformer y lo simplifica:

- **Decoder-only:** sin encoder ni cross-attention; la atención es siempre self-attention.
- **Máscara causal:** cada token solo puede mirar tokens anteriores y a sí mismo.
- **Objetivo único:** predecir el siguiente token. Sin MLM ni NSP.
- **Pre-LayerNorm:** normaliza antes de cada subcapa.
- **Embeddings posicionales aprendidos** (a diferencia del seno/coseno fijo de BERT).
- **Tokenizador Byte-Level BPE** entrenado desde cero.
- **Weight tying:** la cabeza de lenguaje comparte pesos con los embeddings de tokens.

#### Modelado autorregresivo

$$P(w_1,\dots,w_T) = \prod_{t=1}^T P(w_t \mid w_1,\dots,w_{t-1})$$

Los logits y la pérdida son:

$$z_t = W_{LM} h_{final,t} + b_{LM},\qquad \hat{p}_t = \operatorname{softmax}(z_t)$$

$$\mathcal{L} = -\frac{1}{N}\sum_{t=1}^{N}\log \hat{p}_t(w_{t+1}),\qquad \text{PPL} = \exp(\mathcal{L})$$

Con vocabulario $V=8192$, un modelo al azar tiene pérdida $\ln(8192)\approx 9.01$ y perplejidad $8192$.

#### Self-attention causal

Es la misma atención escalada por producto punto que en BERT, con una máscara triangular inferior:

$$M_{ij} = \begin{cases}0 & \text{si } j \le i\\ -\infty & \text{si } j > i\end{cases}$$

$$S = \frac{QK^\top}{\sqrt{d_k}} + M,\qquad \alpha_{ij} = \operatorname{softmax}_j(S_{ij}),\qquad z_i = \sum_j \alpha_{ij} v_j$$

En el código la máscara es `torch.tril(torch.ones(max_len, max_len))` y se reemplaza `-∞` por `-1e9`; además se combina con una máscara de padding de keys para que los tokens `<|pad|>` no reciban atención. **La máscara causal garantiza que durante el entrenamiento el modelo no vea el futuro** y permite entrenar en paralelo todas las posiciones.

**Multi-Head Attention:** las proyecciones $Q, K, V$ se hacen juntas en una sola capa `c_attn` ($d_{model}\to 3d_{model}$), se separan en cabezas y se concatenan tras la atención, con proyección final `c_proj`.

#### Bloque decoder con pre-LayerNorm

$$a = \operatorname{MultiHead}(\operatorname{LayerNorm}(x))$$
$$h = x + \operatorname{Dropout}(a)$$
$$f = \operatorname{FFN}(\operatorname{LayerNorm}(h))$$
$$y = h + \operatorname{Dropout}(f)$$

La FFN usa **GELU** y dimensión interna $4\,d_{model}$; al final de todos los bloques se aplica un `LayerNorm` final. En la configuración didáctica: `d_model=192`, `n_layers=4`, `heads=6` ($d_k=32$), `d_ff=768`, `max_len=128`, `dropout=0.1`.

#### Cabeza de lenguaje y weight tying

Se proyecta la salida final al vocabulario con `lm_head = nn.Linear(d_model, vocab_size, bias=False)`, pero **su peso es el mismo objeto** que el embedding de tokens:

```python
self.lm_head.weight = self.token_embedding.weight
```

Esto reduce casi a la mitad los parámetros ligados al vocabulario y suele mejorar la generalización, porque la misma representación sirve para "leer" tokens de entrada y "escribir" tokens de salida.

#### Tokenización Byte-Level BPE

Se entrena un `Tokenizer` de `tokenizers` con:

- modelo **BPE**,
- pre-tokenizador y decoder **ByteLevel**,
- `vocab_size=8192`, `min_frequency=2`,
- `special_tokens=["<|pad|>", "<|endoftext|>"]` (con IDs 0 y 1),
- `initial_alphabet=ByteLevel.alphabet()` para cubrir todos los bytes y evitar `[UNK]`.

El corpus se tokeniza en ventanas de `SEQ_LEN + 1`; el dataset arma `input_ids = chunk[:-1]` y `target_ids = chunk[1:]`, exactamente el mismo contrato de LM que la RNN. El `GPT2TextDataset` agrega `<|endoftext|>` entre documentos, concatena tokens en un buffer y mezcla con `shuffle_buffer_size`.

#### Generación autorregresiva y sampling

1. Tokenizar el prompt.
2. Pasar el contexto (truncado a `max_len`) por el modelo.
3. Tomar los logits de la última posición.
4. Aplicar temperatura, `top_k`, `top_p` y `repetition_penalty`.
5. Muestrear un token y agregarlo al contexto; repetir hasta `max_new_tokens` o `<|endoftext|>`.

**Temperatura:** $p_\tau(w) = \operatorname{softmax}(z/\tau)$. $\tau<1$ afila (conservador, repetitivo); $\tau>1$ aplana (diverso, más errores).

**Top-k:** conserva los $k$ logits más altos, descarta el resto y renormaliza.

**Top-p (nucleus sampling):** ordena por probabilidad y conserva el conjunto más pequeño cuya probabilidad acumulada supera $p$ (por ejemplo `0.9`); el tamaño del conjunto se adapta a la confianza del modelo.

**Repetition penalty:** penaliza los tokens que ya aparecieron en el contexto dividiendo su logit (o multiplicándolo si es negativo) para evitar bucles.

> Nota didáctica: en cada paso el notebook vuelve a pasar todo el contexto por el modelo; una implementación de producción usaría una **KV cache** para no recalcular tokens anteriores.

**Entrenamiento:** `AdamW` con `betas=(0.9, 0.95)`, `weight_decay=0.01`, `lr=1e-3`, scheduler de **warmup lineal + cosine decay** (`get_cosine_schedule_with_warmup`), gradient clipping `1.0`, 1200 pasos, configuración pequeña (`d_model=192`, 4 capas). El warmup evita pasos iniciales inestables con pesos aleatorios; el decaimiento coseno estabiliza la convergencia final.

**Qué se puede inspeccionar:** la máscara causal (siempre triangular inferior), la atención antes/después de entrenar por cabeza, la entropía de la atención, la evolución de los embeddings con PCA y el efecto de la temperatura en la distribución del siguiente token.

---

## 6. Comparativa general

### 6.1 ¿Cómo representa cada modelo una palabra o un texto?

| Técnica | Vector de una palabra | ¿Depende del contexto? | ¿Denso? | ¿Aprendido de datos? |
|---|---|---|---|---|
| Reglas | No vectoriza | — | — | No |
| One-Hot | $N$ dimensiones, un solo 1 | No | No (disperso) | No |
| BoW | Frecuencia en cada documento | No | No | No (conteo) |
| TF-IDF | Peso por documento | No | No | No (estadística) |
| LSA | $k$ componentes latentes | No | Sí | Parcial (SVD del corpus) |
| Word2Vec | $d$ dimensiones (p. ej. 50) | No (un vector fijo) | Sí | Sí (self-supervised) |
| RNN/LSTM/GRU | Embedding + estado contextual | Sí (estado oculto) | Sí | Sí |
| BERT | $d_{model}$ contextual bidireccional | Sí (toda la oración) | Sí | Sí (MLM + NSP) |
| GPT-2 | $d_{model}$ contextual causal | Sí (solo pasado) | Sí | Sí (next-token) |

### 6.2 Diferencias clave entre los modelos neuronales

| Aspecto | RNN / LSTM / GRU | BERT | GPT-2 |
|---|---|---|---|
| Arquitectura | Recurrencia | Transformer **encoder-only** | Transformer **decoder-only** |
| Dirección del contexto | Pasado (unidireccional causal) | Bidireccional (ve izquierda y derecha) | Pasado + presente (máscara causal) |
| Mecanismo de memoria | Estado oculto $h_t$ recurrente | Self-attention completa multicabeza | Self-attention causal multicabeza |
| Paralelización | Secuencial (BPTT) | Paralela sobre la secuencia | Paralela sobre la secuencia |
| Tokenizador típico | Palabras (WordTokenizer en el curso) | WordPiece (30k) | Byte-Level BPE (8192 en el curso) |
| Posición | Orden implícito por recurrencia | Seno/coseno fijo | Embeddings de posición aprendidos |
| Normalización | — | LayerNorm posterior a la subcapa | **Pre-LayerNorm** |
| Objetivo de entrenamiento | Next-token | **MLM + NSP** | Next-token |
| ¿Genera texto? | Sí (autorregresivo) | No de forma natural (sí rellenar `[MASK]`) | Sí (autorregresivo) |
| Uso principal | LM secuencial / secuencias | Representaciones, clasificación, QA | Generación / LM |
| Config didáctica | emb 128, hidden 256, 1 capa | $d=128$, 2 capas, 4 cabezas, 500 pasos | $d=192$, 4 capas, 6 cabezas, 1200 pasos |

### 6.3 La cadena de limitaciones resueltas

1. **Reglas:** útil e interpretable, pero rígida y sin aprendizaje. → **One-Hot** convierte palabras en vectores.
2. **One-Hot:** identidad sin semántica; todo es ortogonal. → **BoW / TF-IDF** representan documentos y frecuencias.
3. **BoW / TF-IDF:** ignoran orden y semántica; matrices dispersas. → **LSA** reduce dimensión y descubre temas latentes.
4. **LSA:** sigue siendo bolsa de palabras y estática. → **Markov** modela orden y generación, pero con conteos locales exactos.
5. **Markov:** contextos no vistos, poca memoria y semántica nula. → **Word2Vec** aprende vectores densos de coocurrencias.
6. **Word2Vec:** un vector fijo por palabra, sin polisemia contextual. → **RNN/LSTM** procesan secuencias con estado oculto.
7. **RNN:** cuello de botella secuencial y dependencias largas deficitarias. → **Transformer** reemplaza la recurrencia por atención.
8. **BERT:** representaciones contextuales ricas, pero no generativo. → **GPT-2** usa la misma familia de bloques en modo decoder causal para generar token a token.

---

## 7. Contratos de datos, collators y entrenamiento

Un **collator** convierte la lista de ejemplos del dataset en un batch de tensores `torch.long` que el modelo y la pérdida esperan. El contrato cambia según la tarea:

| Modelo | Dataset devuelve | Collator | Batch resultante | Motivo |
|---|---|---|---|---|
| **RNN/LSTM** | `(input_ids, target_ids)` de longitud `seq_len` | `LanguageModelCollator` | `(input_ids, target_ids)` `(B, L)` con `pad_id` | LM causal; loss `CrossEntropyLoss(ignore_index=pad_id)` |
| **GPT-2** | `(input_ids, target_ids)` de ventanas BPE | `LanguageModelCollator` (idéntico) | `(input_ids, target_ids)` `(B, L)` | Mismo objetivo next-token; las máscaras se arman en el modelo |
| **BERT** | dict `{bert_input, bert_label, segment_label, is_next}` | `BERTCollator` | dict: 3 tensores `(B, L)` + `is_next` `(B,)` | MLM alineado por posición + NSP a nivel de secuencia; cada campo tiene su padding (`pad_id`, `pad_id`, `0`) |
| **Word2Vec** | batch de pares `(B, 2)` ya armado | `NegativeSamplingCollator` | `(centers B, positives B, negatives B×K)` | No hay secuencias: muestrea negativos con `freq^0.75` y evita colisiones |

**Métricas y evaluación habituales:**

- **Pérdida (cross-entropy)** y **perplejidad** para modelos de lenguaje: $\text{PPL} = \exp(\mathcal{L})$.
- **Accuracy** de predicción de tokens (ignorando padding) en RNN y GPT-2; en BERT, accuracy de MLM en posiciones enmascaradas y accuracy de NSP.
- **Norma de gradientes** y **learning rate** para diagnosticar estabilidad.
- **Similitud del coseno** y visualizaciones PCA para inspeccionar embeddings.
- **Entropía de atención** y matrices de pesos para interpretar qué mira cada cabeza.

---

## 8. Guía práctica: qué técnica usar según el objetivo

| Objetivo | Técnica razonable | Por qué |
|---|---|---|
| Sistema interpretable, reglas de negocio, extracción exacta | Reglas / regex (+ normalización) | Transparente, sin entrenamiento, controlable |
| Baseline rápido de clasificación de textos cortos | TF-IDF + modelo clásico (regresión lineal, SVM) | Barato, eficaz, interpretable |
| Descubrir temas o buscar documentos similares | TF-IDF + LSA / similitud coseno | Captura coocurrencia global sin GPU |
| Similitud semántica de palabras, vecinos, analogías | Word2Vec (o embeddings preentrenados) | Vectores densos con semántica aprendida |
| Generar texto simple / entender modelado del lenguaje | Cadena de Markov o n-gramas | Muy simple, sin entrenamiento neuronal; baseline |
| Modelar secuencias cortas con orden y memoria | RNN / LSTM / GRU | Compacto, online, procesa paso a paso |
| Embeddings contextuales bidireccionales, clasificación, QA, fill-mask | BERT (encoder) | Ve toda la oración y aprende representaciones contextuales |
| Generación autoregresiva de texto, completar prompts | GPT-2 (decoder) | Objetivo next-token + máscara causal + sampling |
| Entender la mecánica moderna de LLMs | GPT-2 didáctico | Implementa desde cero atención causal, weight tying, BPE y sampling |

**Regla general:** si la tarea es **comprender/etiquetar** y importa el contexto completo, se usan arquitecturas encoder como BERT; si la tarea es **generar** o completar texto, se usan decoder autorregresivos como GPT-2; si el contexto es local y los recursos son escasos, Word2Vec, n-gramas o RNN siguen siendo opciones válidas y didácticamente útiles.

---

## 9. Glosario

- **Token:** unidad mínima de texto (palabra, subpalabra, byte o símbolo) que el modelo manipula.
- **Vocabulario ($V$):** conjunto de tokens conocidos; su tamaño determina la dimensión de la salida softmax.
- **Embedding:** vector denso aprendido asociado a un token (o posición/segmento).
- **Contextual vs. estático:** un embedding contextual cambia según la secuencia (BERT, GPT-2, RNN); uno estático es siempre el mismo vector por palabra (Word2Vec).
- **LM autorregresivo:** modelo que factoriza la probabilidad de una secuencia como producto de probabilidades del siguiente token dado el prefijo.
- **Teacher forcing:** durante entrenamiento se usa el token real anterior como entrada en lugar del predicho.
- **Perplejidad:** $\exp(\text{loss})$; menos es mejor. Un modelo uniforme sobre $V$ da PPL $=V$.
- **Self-attention:** cada token pondera a todos los tokens de la secuencia (o del pasado, si es causal) usando Query, Key y Value.
- **Multi-Head Attention:** varias cabezas de atención en paralelo con proyecciones propias.
- **Máscara causal:** máscara triangular que impide atender posiciones futuras.
- **Padding y `ignore_index`:** relleno para batches de distinta longitud; la pérdida ignora esas posiciones.
- **Negative sampling:** técnica de Word2Vec que entrena con unos pocos negativos en lugar de normalizar sobre todo el vocabulario.
- **Weight tying:** compartir la matriz de embeddings de tokens con la matriz de la cabeza de salida del LM.
- **MLM / NSP:** objetivos de preentrenamiento de BERT (predecir tokens enmascarados / predecir si dos oraciones son consecutivas).
- **Top-k / Top-p / Temperatura / Repetition penalty:** controles de muestreo que modifican la distribución antes de elegir el siguiente token.
- **BPE / WordPiece:** algoritmos de tokenización en subpalabras.
- **LSA:** análisis semántico latente; proyección de la matriz TF-IDF con SVD truncado.

---

## 10. Cómo recorrer la clase

**Orden recomendado de notebooks:**

1. [`Clase_00_0_Introduccion_a_los_LLMs_Reglas_Linguisticas.ipynb`](Clase_00_0_Introduccion_a_los_LLMs_Reglas_Linguisticas.ipynb) — el enfoque simbólico y sus límites.
2. [`Clase_00_1_Introduccion_a_los_LLMs_One_Hot_Encoding.ipynb`](Clase_00_1_Introduccion_a_los_LLMs_One_Hot_Encoding.ipynb) — representación vectorial básica.
3. [`Clase_00_2_Introduccion_a_los_LLMs_Bag_Of_Words.ipynb`](Clase_00_2_Introduccion_a_los_LLMs_Bag_Of_Words.ipynb) — conteo de términos en documentos.
4. [`Clase_00_3_Introduccion_a_los_LLMs_TF_IDF.ipynb`](Clase_00_3_Introduccion_a_los_LLMs_TF_IDF.ipynb) — ponderación de términos y LSA.
5. [`Clase_00_4_Introduccion_a_los_LLMs_Cadenas_Markov.ipynb`](Clase_00_4_Introduccion_a_los_LLMs_Cadenas_Markov.ipynb) — modelo generativo probabilístico simple.
6. [`Clase_00_5_Introduccion_a_los_LLMs_Word_2_Vec.ipynb`](Clase_00_5_Introduccion_a_los_LLMs_Word_2_Vec.ipynb) — embeddings densos aprendidos.
7. [`Clase_00_6_Introduccion_a_los_LLMs_RNN_LSTM.ipynb`](Clase_00_6_Introduccion_a_los_LLMs_RNN_LSTM.ipynb) — redes recurrentes para secuencias.
8. [`Clase_00_7_Introduccion_a_los_LLMs_Transformers_BERT.ipynb`](Clase_00_7_Introduccion_a_los_LLMs_Transformers_BERT.ipynb) — atención y Transformer encoder.
9. [`Clase_00_8_Introduccion_a_los_LLMs_GPT2.ipynb`](Clase_00_8_Introduccion_a_los_LLMs_GPT2.ipynb) — Transformer decoder generativo.

**Preparación del entorno (desde la carpeta de la clase):**

```bash
cd Clase_00_Introduccion_a_los_LLMs
make setup        # instala dependencias y recursos de nlp con uv
```

Luego abrir los notebooks en VS Code/Jupyter y seleccionar el kernel del entorno `.venv` del proyecto. Los notebooks de Word2Vec, RNN, BERT y GPT-2 usan el corpus `spanish_corpus_500mb.jsonl`; conviene ejecutarlos con GPU disponible (o en CPU con configuraciones reducidas) y sin kernels viejos ocupando VRAM.

**Cierre:** la Clase 00 construye de forma progresiva la intuición y la implementación del procesamiento del lenguaje natural moderno: desde reglas escritas a mano hasta un GPT-2 que aprende a predecir el siguiente token con atención causal. Ese recorrido deja sentadas las bases para las siguientes clases, donde los LLM se usan como componentes de agentes, herramientas y flujos de trabajo.
