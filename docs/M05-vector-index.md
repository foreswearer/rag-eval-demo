# Vector index and search: finding the law by meaning

## 1. Purpose

The embedding model turns each chunk of the law into a vector. This module keeps
those vectors in Qdrant, a database made for vectors, and searches them. A
question becomes a vector too, and the search returns the chunks closest to it.

It finds passages. It does not write an answer.

## 2. Architecture

```
chunks   -> vectors -> Qdrant, one collection per language
question -> vector  -> compared with every vector -> the closest chunks, in order
```

A **collection** is what Qdrant calls a table. Each record in it is a **point**,
with three parts: an identifier, the vector, and the **payload**, which here is
the whole chunk with its text and citation.

In mathematical terms, the index of one language is a matrix X of 1,039 rows and
768 columns, one unit vector per row. The question is a unit vector q. The search
calculates Xq, which gives the cosine between the question and each chunk, and
keeps the highest values.

### Decisions

**How do we know that an index is up to date?**
Suppose the law is amended, the chunks are rebuilt and nobody stores the vectors
again. The search would still return results that look right, but they would quote
the old law. To prevent this, the name of each collection ends in a hash of its
contents: the chunks, the exact version of the model, the dimension and the way of
comparing vectors. Before searching, the program calculates the name that corresponds
to the current law and model. If anything has changed, no collection has that name
and the search fails.
Rejected: a fixed name, where the old index would answer with no error.

**What happens if the index is already stored?**
Nothing is calculated. The command can be repeated at any time, and storing both
languages takes more than 4 minutes on the laptop. Rejected: calculating
everything on every run.

**What happens if storing is interrupted?**
The collection would exist with the right name but only part of the law. So the
program also counts the records. If any are missing, it deletes the collection and
stores it again, and the search refuses to use it. Rejected: checking only that
the collection exists.

**What is stored next to each vector?**
The whole chunk. A vector cannot be turned back into its text, so the result of a
search has to bring the text and the citation with it. Rejected: only the
identifier, which needs a second place to look up every result.

**How does Qdrant compare the vectors?**
With the cosine, comparing the question with every chunk. Qdrant normalises the
vectors itself, so the result is right whichever model they come from. Rejected:
the dot product, which is only the cosine if every model returns unit vectors.
Also rejected: an approximate search, which saves time with millions of vectors
but can miss results. Here there are 1,039 per language.

**Why a vector database for a thousand chunks?**
Not for speed: a matrix in memory would be enough. Qdrant keeps the vectors, the
text and the citation together on disk, and it can be inspected in a browser at
`http://localhost:6333/dashboard`. Rejected: files written by hand, which would
need their own code for all of that.

**One collection or one per language?**
One per language. A search in Spanish only sees Spanish text. Rejected: a single
collection with a filter, where forgetting the filter would mix the two.

## 3. Interfaces

| To do this | Use |
|---|---|
| Store the law | `python -m ragdemo.indexing`, inside `dev` |
| Search it | `python -m ragdemo.retrieval "question" --language en --top 5` |
| Store one language from code | `store_index(client, chunks, embedder)` |
| Search from code | `DenseRetriever(client, embedder, chunks).retrieve(query, language, top_k)` |
| Load the configured model | `configured_embedder(config)` |

Conditions:

- `index_name` raises `ValueError` if the chunks are in more than one language, or
  if there are none.
- `store_index` returns the name of the index and whether it is new. It raises
  `RuntimeError` if Qdrant does not hold every chunk at the end.
- `DenseRetriever` raises `LookupError` when it is created if an index is missing
  or incomplete.
- `retrieve` returns at most `top_k` results, best first, numbered from 1.

## 4. Build log

1. **The name of the index came first.** Without it, nothing that is stored can be
   trusted later.
2. **Storing was tested on a real Qdrant server** as well as in memory, with
   invented vectors of 768 and 3,072 dimensions.
3. **The first real search went wrong.** Section 6 describes it.
4. **A review found an assumption that was not checked.** The index used the dot
   product and relied on every model returning unit vectors. Nothing checked that
   for the Azure model. It was changed to the cosine.
5. **Two commands needed the same model.** The code that chooses it from the
   configuration moved to `embedding/configured.py`.
6. **The name of the index did not cover the change to the cosine.** An external
   review noticed it on 2026-12-31. An index stored before that change kept the same
   name, so the search would have gone on using it. The name and the index now take the distance from the
   same constant, `DISTANCE`, and both languages were stored again. The question about
   creditworthiness gave the same positions as before.

## 5. Code walkthrough

### `indexing/names.py`

```python
    raw = json.dumps(contents, ensure_ascii=False, sort_keys=True).encode("utf-8")
    fingerprint = hashlib.sha256(raw).hexdigest()[:12]
```

A hash works on bytes, so the contents are first written as JSON. `sort_keys=True`
fixes the order of the fields, so the same contents always give the same bytes.
SHA-256 gives 64 characters. The first 12 are enough to tell a few indexes apart.

```python
    model = model_id.rpartition("/")[2].partition("@")[0]
```

`rpartition` cuts at the last `/` and `partition` at the first `@`. What remains is
the short name of the model, so that a person can read the name of the index.

### `indexing/store.py`

```python
    return str(uuid5(NAMESPACE_URL, chunk.chunk_id))
```

Qdrant only accepts numbers or UUIDs as identifiers. `uuid5` calculates a UUID from
a text, always the same one for the same text. `NAMESPACE_URL` is a constant that
the function requires, and any fixed value would do.

```python
    vectors = embedder.embed_passages([chunk.embedding_text for chunk in chunks])
    client.delete_collection(name)
    client.create_collection(...)
```

The order matters. The slow part, calculating the vectors, comes before touching
Qdrant, so an interruption there leaves nothing half done. Deleting a collection
that does not exist is not an error.

```python
        batch_size=POINTS_PER_REQUEST,
        wait=True,
```

Qdrant rejects a request over 32 MB, so the records go in groups of 128.
`wait=True` makes each request finish only when the records are stored. Without it,
the count that follows could be too low.

### `retrieval/dense.py`

```python
    references = tuple(payload["cross_references"])
    return Chunk(**{**payload, "cross_references": references})
```

The payload comes back as a dictionary with the fields of a chunk. `**` passes each
one as an argument. JSON has no tuples, so the references return as a list and are
converted, which makes the chunk equal to the original one.

```python
            search_params=SearchParams(exact=True),
```

This asks Qdrant to compare the question with every vector, even if it has built a
structure for approximate search.

```python
            for rank, point in enumerate(found, start=1)
```

Qdrant returns the results in order but does not number them. `enumerate` adds the
position, starting at 1.

### The tests

There are 15: 7 for the names, 4 for storing and 4 for searching. Qdrant runs in
memory, without its server, and a stand-in replaces the model. They check, among
other things, that an index cut short is repaired and that an outdated one is
rejected.

## 6. Results

| | Spanish | English |
|---|---|---|
| Records stored | 1,039 | 1,039 |
| Size of the vectors, calculated | 3.2 MB | 3.2 MB |

**One question, asked in two ways.** Both were asked in Spanish on 2026-12-30 and
are translated here. The passage that answers them is Annex III, point 5, which
covers creditworthiness. Recital 58 explains the reason for it.

| Question | Annex III, point 5 | Recital 58 |
|---|---|---|
| Can my bank use AI to decide who gets a loan? | position 68 | position 6 |
| Is an AI system to evaluate a person's creditworthiness high risk? | position 19 | position 1 |

With the first question, the best result was Article 91(5), which is about
providers of AI models handing over information. It has nothing to do with loans.

What is known:

- The Spanish word for "loan" does not appear in any chunk. The law speaks of
  creditworthiness and credit scores.
- The scores are very close together. The first result had 0.849 and position 68
  had 0.819, so a small difference moves a chunk many places.

What is only a hypothesis: Annex III, point 5 covers four subjects in a single
vector (public benefits, credit, insurance and emergency calls), and that may
weaken each of them.

Nothing was changed because of this. One question does not measure a search, and
adjusting the system to it could make others worse.

## 7. Interview questions

**Why do you use a vector database for a thousand chunks?**

Not for speed. With a thousand vectors, multiplying a matrix would be enough, and
that is why the search is exact. I use it because it keeps the vectors, the text and
the citation together on disk, and because I can look inside it. If this had
millions of chunks, I would allow approximate search and measure how many results
it misses.

**How do you make sure that you never search an old version of the law?**

The name of each index contains a hash of the chunks, the model version, the
dimension and the way of comparing vectors. The search calculates the name it needs and asks for it. If the
law or the model has changed, that index does not exist and the search stops. It
does not detect a change in my own embedding code, such as a different label before each
text. In that case I have to rebuild the index myself.

**Does the search work well?**

I have one real banking question where it did not. I asked whether a bank can use AI
to decide who gets a loan, and the right passage came in position 68. When I used
the words of the law, it rose to 19. So the model did not connect everyday language
with legal language well enough. I kept the question as a test case instead of
adjusting the system to it, because one example is not a measurement.

## 8. Points to defend

- An outdated index is an error, not a wrong citation.
- Storing can be repeated safely, and it repairs an index that was cut short.
- The search is exact because the size allows it.
- The cosine does not depend on what each model returns.
- A failure of the search is published, not hidden.

## 9. Open items and state handed over

### Open

- The fingerprint does not cover the embedding code.
- An index is accepted if its number of records is right. Their contents are not
  compared.
- Old indexes stay in Qdrant until someone deletes them.
- Searching needs every chunk, to calculate the name of the index. This makes the
  start slower.
- The fields of each chunk are stored, but the search has no filters.
- Whether splitting Annex III, point 5 would improve its position is not tested.

### State handed over

`DenseRetriever` returns the closest chunks to a question, in either language. Both
indexes are stored in the Qdrant volume of Docker.
