# Fusion: joining the two searches

## 1. Purpose

The word search and the vector search fail in different places. This module joins
their results into one list, using only the position of each chunk in each search.
The method is called **Reciprocal Rank Fusion**.

It does not search the law itself. It asks the two searches and combines what they
return, so it cannot recover a passage that neither of them hands over.

## 2. Architecture

```
question -> word search   -> its best 100 --+
                                            +-> points by position -> best 20
question -> vector search -> its best 100 --+
```

A chunk gets `1 / (k + position)` points from each list that contains it, and the
points are added. With k = 60:

| Chunk | By words | By vectors | Points |
|---|---|---|---|
| Good in both lists | 10 | 1 | 1/70 + 1/61 = 0.0307 |
| Decent in both lists | 7 | 19 | 1/67 + 1/79 = 0.0276 |
| First in one, missing from the other | 1 | none | 1/61 = 0.0164 |

"Reciprocal" means "one divided by". The k sets how much first place is worth: with
k = 0 it is worth 10 times more than tenth place, and with k = 60 only 1.15 times
more. The value 60 comes from the paper that proposed the method (Cormack, Clarke and
Büttcher, 2009). It has not been adjusted to this law.

### Decisions

**How do we join two lists whose scores cannot be compared?**
The score of the word search has no maximum and changes with each question. The
cosine of the vector search is never above 1. Adding them would let the word search
decide almost everything. Both could be converted to the same scale first, but the
conversion depends on the highest and lowest score of each question, so one unusual
score changes all the others. A position means the same in both lists, so only the
positions are used. The cost is that the distance between two results is lost: a
clear first place and a narrow one count the same.

**How many chunks should each search hand over?**
We want 20 at the end, so the obvious option is to ask each search for 20. But a chunk
that is 25th in both lists would be lost, although both searches consider it quite
good. Asking for all 1,039 loses nothing, but brings the whole law out of Qdrant for
every question. The choice is 100. It has a cost that was not foreseen: it also lets
in chunks that are mediocre in both lists. One that is 60th in both gets 0.0167
points, more than one that is 10th by vectors only (0.0143). Section 6 measures this.

**What happens when two chunks get the same points?**
With positions, ties are normal: third and seventh gives the same as seventh and
third. If nothing is decided, the chunk that the program read first goes first, so one
of the searches wins every tie without anyone having chosen it. The order of the law
would be neutral, but the fusion would need the full list of chunks only for that. So
the identifier of the chunk decides, compared as text. The cost is that the order is
arbitrary: `art_10` goes before `art_2`.

**What if someone asks for more results than each search hands over?**
Asking for 200 results with 100 from each search could return 130 with no warning. It
is an error instead. The cost is that whoever wants more has to raise the depth first.

## 3. Interfaces

| To do this | Use |
|---|---|
| Search with the fusion | `python -m ragdemo.retrieval "question" --language en` |
| Use only one search | the same command with `--by vectors` or `--by words` |
| Search from code | `FusedRetriever([words, vectors], k, depth).retrieve(query, language, top_k)` |
| Join lists that already exist | `fuse(rankings, k, top_k)` |

`FusedRetriever` has the same interface as the two searches that it joins. The rest of
the program can use any of the three without knowing which one it is.

Conditions:

- `top_k` cannot be greater than `depth`.
- Results are numbered from 1, best first. There may be fewer than `top_k` if the
  searches return few chunks.
- With two searches, the score is never above `2 / (k + 1)`, which is 0.0328 with
  k = 60. It only serves to order the results of one question.
- An empty list from one search leaves the order of the other as it was.

The values are in `config.toml`: `fusion_k = 60` and `fusion_depth = 100`. They are
checked before searching, and a value that does not fit is an error. `provider` in the
same section says which search the command uses when it gets no `--by`.

## 4. Build log

1. **The function that joins the lists**, with invented lists in its tests.
2. **The search that asks both and joins them.**
3. **The command.** `--by both` is now the default. Before, it was the vector search.
4. **A comparison on the two questions already known.** The fusion lost the right
   passage in one of them, and asking for 20 did better than asking for 100. That
   showed that the argument for 100 was incomplete.
5. **A larger comparison, on 260 cases**, because two questions are not enough to
   choose a number. The rule to decide was written before seeing the results.

One mistake was found on the way: a value calculated by hand in a test had too few
decimals, and the test failed until it was corrected.

## 5. Code walkthrough

### `retrieval/fusion.py`

```python
    for ranking in rankings:
        for hit in ranking:
            chunk_id = hit.chunk.chunk_id
            chunks[chunk_id] = hit.chunk
            points[chunk_id] = points.get(chunk_id, 0.0) + 1 / (k + hit.rank)
```

`points` goes from the identifier of a chunk to its points so far. `get(chunk_id, 0.0)`
returns zero the first time a chunk appears, so the second list adds to what the first
one gave. `hit.score` is never read. `chunks` keeps each chunk, to return it at the end.

```python
    best = sorted(points, key=lambda chunk_id: (-points[chunk_id], chunk_id))
```

This sorts by two values: first the points, from high to low because of the minus sign,
and then the identifier, which decides the ties.

### `retrieval/fused.py`

```python
        rankings = [
            search.retrieve(query, language, self._depth) for search in self._searches
        ]
        return fuse(rankings, self._k, top_k)
```

Each search is asked for `self._depth` chunks, not for `top_k`. With `top_k` the program
would still work and nobody would see an error, so two tests watch this line.

The class receives any objects that behave like a search. This pattern is called
**Composite**: an object made of parts that is used like any one of them. It is also
why the tests need neither the model nor Qdrant.

### `retrieval/__main__.py`

`word_search` and `vector_search` build one search each. `build_retriever` uses one of
them or both, so a search by words still needs neither Qdrant nor the model.

### The tests

There are 11: 7 for the function and 4 for the search. The points of two chunks are
calculated by hand. Others check that the scores of the searches do not count, that
swapping the two lists changes nothing in a tie, and that a chunk below the results
asked for can still win.

Four mistakes were put on purpose into each of the two files, and the tests caught
all eight.

## 6. Results

Measured on 2026-12-31 on the laptop.

### Two known questions

Position of Annex III, point 5, the passage that answers both:

| Question | Words | Vectors | Fusion, 20 each | Fusion, 100 each |
|---|---|---|---|---|
| Creditworthiness, Spanish | 7 | 19 | 4 | 5 |
| Creditworthiness, English | 1 | 2 | 1 | 1 |
| Loan, Spanish | 380 | 44 | not found | 86 |
| Loan, English | 509 | 10 | 19 | 29 |

When both searches work, the fusion helps or does no harm. When one is lost, it drags
the other down. The law never says "loan", so the word search returns noise, and its
positions count as much as those of the vectors. In English the vector search had the
annex in position 10, and the fusion takes it out of the first 20.

### 260 cases taken from the law

Each case is a sentence that cites another paragraph of the law. The sentence, without
the citation, is the question. The cited paragraph is the right answer.

- The citations were extracted separately in Spanish and in English, and only those
  found in both were used: 130, of 136 and 131.
- Every article, annex, paragraph and point number was removed from the question.
- Sentences that cite more than two paragraphs were left out.
- The paragraph that the question comes from was removed from the results.

Percentage of cases with the cited paragraph in the first 5, 10 and 20 results:

| | Spanish, 5 | 10 | 20 | English, 5 | 10 | 20 |
|---|---|---|---|---|---|---|
| Words | 22.3 | 33.1 | 42.3 | 23.8 | 33.1 | 45.4 |
| Vectors | 27.7 | 39.2 | 52.3 | 23.8 | 32.3 | 46.9 |
| Fusion, 20 each | 26.9 | 38.5 | 52.3 | 29.2 | 35.4 | 48.5 |
| Fusion, 50 each | 27.7 | 34.6 | 46.2 | 30.8 | 37.7 | 45.4 |
| Fusion, 100 each | 27.7 | 34.6 | 47.7 | 30.8 | 37.7 | 46.2 |
| Fusion, all | 27.7 | 34.6 | 48.5 | 30.8 | 37.7 | 46.9 |

Differences in the first 20, over both languages:

| Fusion with 100 against | Finds, and the other does not | Loses | Difference in points | 95% interval |
|---|---|---|---|---|
| Fusion with 20 | 9 | 18 | -3.5 | -7.3 to +0.4 |
| Words | 20 | 12 | +3.1 | -2.0 to +8.1 |
| Vectors | 20 | 27 | -2.7 | -8.8 to +3.2 |

The interval comes from repeating the calculation 5,000 times with passages drawn at
random (bootstrap). All the cases from one passage are drawn together, in both
languages, because they are not independent.

What this says:

- **The fusion has not been shown to improve on the vector search alone.** The interval
  includes zero, so it could help or harm.
- **The difference between 20 and 100 is not proven either.** The rule, written before
  the test, was to keep 100 if the interval included zero. It does, by a small margin,
  and the data lean towards 20.
- These questions are written in the language of the law. They say nothing about
  questions in everyday words, which is where the fusion failed above.

### The same comparison without 11 bad cases

A later look at the cases found two defects, and 11 of the 130 citations were removed:

- **8 closing sentences that ask nothing**, such as "Those implementing acts shall be
  adopted in accordance with the examination procedure referred to in". The sentence is
  the same whatever the subject.
- **3 citations of another law**, such as "Article 12(1) of that Regulation", which had
  been taken for this one.

Both rules look only at the text of the sentence, never at the position of the answer.
But the rules were written after seeing some positions, and the removed cases were
nearly all failures, so the percentages go up. With the 238 cases left:

| | Spanish, 5 | 10 | 20 | English, 5 | 10 | 20 |
|---|---|---|---|---|---|---|
| Words | 24.4 | 36.1 | 46.2 | 26.1 | 36.1 | 49.6 |
| Vectors | 29.4 | 37.0 | 49.6 | 26.1 | 35.3 | 49.6 |
| Fusion, 20 each | 28.6 | 40.3 | 49.6 | 31.9 | 38.7 | 52.9 |
| Fusion, 50 each | 30.3 | 37.8 | 48.7 | 33.6 | 40.3 | 48.7 |
| Fusion, 100 each | 30.3 | 37.8 | 51.3 | 33.6 | 40.3 | 49.6 |
| Fusion, all | 30.3 | 37.8 | 52.1 | 33.6 | 40.3 | 50.4 |

| Fusion with 100 against | Finds, and the other does not | Loses | Difference in points | 95% interval |
|---|---|---|---|---|
| Fusion with 20 | 8 | 10 | -0.8 | -4.4 to +2.5 |
| Words | 18 | 12 | +2.5 | -2.9 to +7.9 |
| Vectors | 19 | 17 | +0.8 | -5.3 to +6.7 |

The conclusions are the same: no difference is proven. But the data no longer lean
towards 20 or against the fusion. Most of that came from the bad cases.

### Is the cited paragraph a good answer?

I judged 15 of the 119 citations, drawn at random, without seeing where the search had
placed each paragraph. I read a one-line summary of each side, written by an AI
assistant, with the full text one click away.

| Answer | Citations | Percentage | 95% interval |
|---|---|---|---|
| Yes | 8 | 53% | 30% to 75% |
| Partly | 5 | 33% | 15% to 58% |
| No | 2 | 13% | 4% to 38% |

The limit was set before the review: with 20% or more of "no", these cases would not be
used to decide on a reranker. They pass, but with 15 citations the interval does not
exclude a real value above 20%. No case was removed because of these answers. They are in
`results/citation_review.json`.

So these cases compare options, and a percentage of 50% does not mean that half of the
answers are wrong. To calculate the numbers again: `python -m ragdemo.evaluation`. Every case, with the position of its paragraph in
each search, is in `results/citations.json`.

### Time

Median of 40 searches, asking for 20 results:

| Search | Time |
|---|---|
| Words | 0.9 ms |
| Vectors | 34.9 ms |
| Fusion, 100 each | 35.1 ms |

## 7. Interview questions

**Why do you combine positions and not scores?**

Because the scores are on different scales, and the scale of BM25 changes with each
question. I would have to normalise them, and then one unusual score would move all the
others. A position means the same in both lists. What I lose is the distance between
results, and I accept that.

**Does the fusion improve the search?**

I have not been able to show it. On 238 cases taken from the citations of the law, it
finds about as many as the vector search alone in the first 20, and the interval
includes zero. I published it as it is. I keep the fusion as a hypothesis, because
those cases use the language of the law, and each search can still be used alone.

**When does it do harm?**

When one of the two searches is lost. I have a real example: a question about loans, a
word that the law never uses. The vector search had the right passage in position 10,
and the fusion moved it to 29, because the noise from the word search counts the same
as a good result.

## 8. Points to defend

- The function only sees positions, so either search can change without touching it.
- Ties are common with positions, so they are decided explicitly, by a rule that
  favours neither search.
- The combined search has the same interface as its parts, so comparing them means
  changing one argument.
- The rule to choose between 20 and 100 was written before the test.
- The result is published although it does not favour the fusion.

## 9. Open items and state handed over

### Open

- Whether the fusion improves on the vector search alone is not known.
- Whether each search should hand over 20 or 100 is not settled. Without the bad cases,
  the data do not lean towards either.
- Both searches count the same. Giving more weight to one has not been tried.
- k has the usual value, not adjusted to this law.
- The 260 cases have been used to look at the choice between 20 and 100, so they are
  not a clean test of that choice.
- Only 15 of the 119 citations have been judged by hand, and by one person.

### State handed over

There are three retrievers with the same interface: `DenseRetriever`, by meaning,
`SparseRetriever`, by words, and `FusedRetriever`, which joins them and is the default.
