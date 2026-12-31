# Embeddings: turning text into vectors

## 1. Purpose

An embedding model turns a text into a list of numbers, called a vector. Texts
about the same thing get similar vectors, so the search can find an article by
its meaning and not only by its words. This module contains two such models
behind the same interface: one runs on the laptop, the other on Azure.

It turns text into vectors. It does not store them or search them.

## 2. Architecture

```
question -> embed_query    -> one vector
chunks   -> embed_passages -> one vector per chunk, in the same order
```

| | Local | Azure |
|---|---|---|
| Class | `LocalEmbedder` | `AzureEmbedder` |
| Model | `multilingual-e5-base` | `text-embedding-3-large` |
| Numbers in each vector | 768 | 3,072 |
| Runs on | the laptop CPU | Azure |
| Cost | none | per token |
| Tested with | the real model | simulated answers |

### Decisions

**Who adds the labels that E5 needs?**
The embedder. E5 expects `query: ` before a question and `passage: ` before an
indexed text. Rejected: leaving it to the code that calls it, where a forgotten
label gives worse results and no error.

**What happens to a text that is too long?**
The local embedder fails. Rejected: the default of the library, which cuts the
text at 512 tokens without saying so.

**How long are the vectors?**
Always length 1. The similarity of two texts is then a simple product of their
vectors. Rejected: raw vectors, whose length would affect the order of results.

**Which version of the local model?**
One exact commit of its repository, written in `config.toml`. Rejected: the
latest, which can change under a published result.

**Where is the downloaded model kept?**
In `data/models/`, inside the project folder and ignored by git. Rejected: inside
the container, where it is lost when the container is recreated; a Docker volume,
which needs a change in the image so that its user can write to it.

**How is the cost of Azure known?**
The embedder adds up the tokens that Azure reports in each answer. Rejected:
estimating them with the tokenizer of another model.

## 3. Interfaces

| To do this | Use |
|---|---|
| Time the local model over the whole law | `python -m ragdemo.embedding`, inside `dev` |
| Load the local model | `load_local_embedder(model, revision)` |
| Use Azure | `AzureEmbedder(client, model, dimension)` |
| Build the chunks named in the configuration | `configured_chunks(config, count_tokens)` |

Both embedders have `dimension`, `model_id`, `embed_query` and `embed_passages`,
as `ports.py` requires. The Azure one also has `tokens_used`.

Conditions:

- `embed_passages` returns one vector per text, in the order received. An empty
  list gives an empty list.
- `LocalEmbedder` raises `ValueError` if a text is over the limit, before running
  the model.
- `AzureEmbedder` raises `ValueError` if a vector is missing or has the wrong
  number of values.
- The vectors of the two models cannot be mixed or compared.

## 4. Build log

1. **The model was going to be lost.** Downloads lived inside the container. They
   were moved to the project folder before downloading 1.1 GB.
2. **The model had no fixed version.** The tokenizer was already being downloaded
   without one. Both now use the same commit.
3. **First trial with the real model.** A question in Spanish about the fine for a
   prohibited practice was compared with four passages. Article 99(3), in Spanish
   and in English, came before the two unrelated ones.
4. **The Azure tests needed a different library.** The rest of the project uses
   `httpx`, but the OpenAI library now uses `httpx2`. The simulated server is
   written with that one.
5. **Two commands needed the same chunks.** The code that prepares them from the
   configuration moved to `chunking/corpus.py`.

## 5. Code walkthrough

### `embedding/local.py`

```python
        return self._embed([QUERY_PREFIX + text])[0]
```

The model works with lists. A single question is sent as a list of one, and `[0]`
takes its only vector.

```python
        vectors = self._model.encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        )
        return [[float(number) for number in vector] for vector in vectors]
```

`normalize_embeddings=True` gives every vector length 1. The model returns NumPy
numbers, and the last line turns them into ordinary Python ones, which is what
the interface promises.

```python
        encoded = self._model.tokenizer(texts, truncation=False, verbose=False)
        for text, tokens in zip(texts, encoded["input_ids"], strict=True):
```

This counts the tokens of each text. `truncation=False` is essential: otherwise
the count would never go over the limit. `verbose=False` hides a warning about
long texts, because the next lines raise an error for them. `strict=True` fails
if the two lists have different lengths.

`LocalEmbedder` receives a model that is already loaded, so the tests can give it
a small stand-in. `load_local_embedder` loads the real one.

### `embedding/azure.py`

```python
        for batch in batched(texts, TEXTS_PER_REQUEST):
            vectors += self._request(list(batch))
```

`batched`, new in Python 3.12, cuts a list into groups. The last one can be
smaller.

```python
        items = sorted(response.data, key=lambda item: item.index)
        if [item.index for item in items] != list(range(len(texts))):
```

Each vector comes with the position of its text. They are sorted by it, and the
positions must be exactly 0, 1, 2 and so on. A missing or repeated vector fails
here. Without this check, a chunk could get the vector of another one.

The class receives the `OpenAI` client already built, so it contains no address
and no key.

### `embedding/__main__.py`

It loads the model, runs it once without measuring, because the first run is
slower, and then times each language.

### The tests

There are 13, and none downloads anything. The local ones use a stand-in where a
word counts as a token. The Azure ones run the real OpenAI library against a
simulated server, which can shuffle the answer, lose a vector or return the wrong
size.

## 6. Results

Local model, on the CPU of the laptop, with 8 threads. Measured once, on
2026-12-29.

| | Spanish | English | Both |
|---|---|---|---|
| Chunks | 1,039 | 1,039 | 2,078 |
| Tokens | 166,158 | 144,421 | 310,579 |
| Time | 140.7 s | 117.2 s | 257.9 s |
| Chunks per second | 7.4 | 8.9 | 8.1 |
| Tokens per second | 1,181 | 1,232 | 1,204 |

Loading the model takes 3.4 s. Spanish takes longer mainly because it has more
tokens: the speed per token is almost the same.

**Azure: an estimate, not a measurement.** At 0.143 US dollars per million tokens,
a third-party figure seen in December 2026, those 310,579 tokens would cost about
0.044 dollars. Azure counts tokens with its own tokenizer, so the real number will
differ.

## 7. Interview questions

**Why are there two methods instead of one?**

Because E5 was trained with a different label for questions and for passages, and
the Azure model uses none. If there were one method, whoever calls it would have
to remember the label. Forgetting it gives no error, only worse results. With two
methods, each model does what it needs and the rest of the system does not know.

**What does it cost to change the embedding model?**

Every vector has to be computed again, because vectors from two models cannot be
compared. On my laptop that is 4 minutes and 18 seconds for the whole law in two
languages. On Azure it would be a few cents. So the cost is not the problem. The
problem is mixing vectors from two models by accident, and that is why each
embedder declares its model and its dimension.

**How do you know that the Azure version works, if you never called Azure?**

I know that it handles the answers correctly, and I do not claim more. The tests
run the real OpenAI library against a simulated server, with shuffled, incomplete
and wrong answers. They do not prove anything about permissions, usage limits,
speed or the real bill. That is written as an open item.

## 8. Points to defend

- The embedder adds the labels, so nobody can forget them.
- A text that is too long fails instead of being cut in silence.
- The model is fixed to one exact version.
- Both models have the same interface, and the rest of the system does not know
  which one it uses.
- The tokens charged by Azure are counted, not estimated.
- The Azure answer is checked before it is used.

## 9. Open items and state handed over

### Open

- The Azure embedder has never called Azure. Its cost and speed are not measured.
- Nothing reads `provider` in `config.toml` yet, so the embedder is chosen in the
  code. Nothing builds the Azure client either.
- `httpx2` is imported in a test but is not listed in `requirements.in`. It is
  installed and pinned because `openai` needs it.
- The time was measured once. The GPU of the laptop was tried later: 19.6 s in Spanish
  and 14.6 s in English, between 7 and 8 times faster, with the same ranking.

### State handed over

`load_local_embedder` gives a working embedder of 768 dimensions.
`configured_chunks` gives the 2,078 chunks. The vectors are not stored anywhere.
