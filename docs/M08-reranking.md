# Reranking: a second model that reads the question with each chunk

## 1. Purpose

The search hands over chunks in an order that is only approximate. A reranker reads the
first ones again, together with the question, and puts them in a new order.

This module builds one and measures if it is worth having. **The answer is no: neither of
the three models tested improves the results, so the search works without one.** The code
stays, switched off, because the measurement can be repeated with other models.

## 2. Architecture

```
question -> fusion -> its first 50 --+
                                     +-> the model scores each pair -> the best 5
question ----------------------------+
```

The vector search never sees the question and a chunk together: each one becomes a vector
on its own. A **cross-encoder** reads both as one text and gives a score. That can be more
precise, but nothing can be prepared in advance: the model has to run once for each chunk
and each question.

### Decisions

**How many chunks should the reranker read?**
It can only move up what it receives. The cited paragraph is in the first 5 of the fusion
in 32% of the test cases, in the first 20 in 50%, in the first 50 in 67% and in the first
100 in 78%. With 20, even a perfect reranker stops at 50%. With 100 it takes twice as long
as with 50 and reads more chunks that look right and are not. The choice is to read 50 and
hand over 5. The result for 20 comes for free, because each score depends on one chunk.

**Which models should be compared?**
They have to read Spanish and English, allow commercial use and run on a laptop. GTE
multilingual has 306 million parameters and reads long texts. mMiniLM has 118 million and
reads 512 tokens, question included. Jina v2 was left out by its licence. BGE v2 m3, with
568 million, was going to be a reference, but its run was stopped before the end because
it could not meet the time limit. The cost is not knowing how a larger model would do.
Qwen3 Reranker, with 596 million, was added a day later, after seeing the other results. It
is a language model: the score is how much more it leans towards "yes" than "no" when asked
if the chunk answers the question.

**When does a reranker stay?**
If the results are seen first, some table always gives a reason to keep it. So the rule
was committed in `4845a2c`, before measuring:

1. The measure is the cited paragraph in the first 5, over the 238 cases.
2. The 95% interval of the improvement must be entirely above zero.
3. At most 2 seconds in 95 of every 100 questions, on each device where it is used.
4. If both pass, the fast one stays, unless the other is clearly better.

The cost is that a real improvement of less than about 6 points would be rejected.

**Which score is used to sort?**
The library usually squeezes the score between 0 and 1. Two very good chunks with 20 and
25 points would both become 1.0 and could not be told apart. The original score is used.
The cost is that a score means nothing on its own: it only sorts the chunks of one question.

**What happens if the text does not fit in the model?**
mMiniLM cuts it, and a warning says how many texts were cut. Failing would leave a long
question without an answer. The cost is that the end of a long chunk is not read.

**Where do the models run?**
On the CPU by default, and on an Intel GPU if the environment says so. If the GPU is asked
for and missing, the program fails: changing to the CPU in silence would publish CPU times
as GPU times. The cost is a second list of versions, which a test compares with the first.

## 3. Interfaces

| To do this | Use |
|---|---|
| Search with a reranker | `python -m ragdemo.retrieval "question" --language en --rerank minilm` |
| Measure the models again | `python -m ragdemo.evaluation.reranking` |
| Only time them, on a few cases | the same command with `--times-only 40` |
| Rerank from code | `configured_reranker(config, name).rerank(query, hits, top_k)` |

`PassthroughReranker` has the same interface and changes nothing. It is the control: what
the search does without a reranker. It is the value of `provider` in `config.toml`.

## 4. Build log

1. The test cases of the fusion became a command in the repository, and 11 bad cases were
   removed. The [fusion document](M07-fusion.md) describes it.
2. The GPU of the laptop was added. It turns the law into vectors 7 to 8 times faster than
   the CPU, with the same ranking in the 476 positions compared.
3. The rerankers were built and the rule was written.
4. The first measurement was lost. The laptop was suspended several times, the results
   were only saved at the end, and the errors were hidden.
5. The second one saves after each model and prints how it is going. Texts are filled up to
   multiples of 64 tokens, so that the GPU works with a few fixed lengths. mMiniLM went
   from 11.80 s to 1.26 s in 95 of every 100 questions. Several things changed at once, so
   how much each one helped is not known.

## 5. Code walkthrough

### `reranking/cross_encoder.py`

`rerank` makes one pair for each chunk, asks the model for the scores and sorts:

```python
scored.sort(key=lambda hit: -hit.score)
```

Python keeps the previous order when two scores are equal, so the fusion decides the ties.

`activation_fn=torch.nn.Identity()` asks for the original score. `Identity` is a function
that returns what it receives.

`pad_to_multiple_of` fills the texts with empty tokens up to a multiple of 64. The model
ignores them.

`dtype=torch.float32` loads the numbers of the model in full precision. GTE is stored in
half precision, which not every CPU runs well.

`count_too_long` counts the tokens of each pair without cutting them, to know how many
would not fit.

### `evaluation/reranking.py`

`gather` prepares the 50 chunks of each case once, so every model reads the same ones.

`rank_after` finds the position of the cited paragraph as if only the first 20 or 50 had
been read. The model does not have to run again.

`run_model` first runs a few cases without timing them, because the first texts of each
length are slower.

`difference_interval` repeats the comparison 5,000 times with cases drawn at random. The
cases of one passage are drawn together, because they are not independent.

### `device.py`

It reads the variable `RAGDEMO_DEVICE`. The device is not in `config.toml` because it
belongs to the machine, and the configuration describes the pipeline.

### The tests

A stand-in replaces the model: its score is a number written in the text, so the right
order is known. The whole measurement was also rehearsed with two tiny models with random
weights. They made the results clearly worse, as a model that knows nothing should.

## 6. Results

Measured on 2026-12-31, and Qwen on 2027-01-01, on a laptop with an Intel Core Ultra 7 258V and its Arc 140V GPU,
over 238 cases, 119 in each language.

### Quality

Percentage of cases with the cited paragraph in the first results. nDCG@10 gives more
points the higher it is among the first 10.

| | First 1 | First 3 | First 5 | First 10 | nDCG@10 |
|---|---|---|---|---|---|
| Without reranker | 9.7 | 22.7 | **31.9** | 39.1 | 0.233 |
| mMiniLM, reads 20 | 9.7 | 19.3 | 26.1 | 36.6 | 0.214 |
| mMiniLM, reads 50 | 8.8 | 18.5 | 23.9 | 33.6 | 0.199 |
| GTE, reads 20 | 11.3 | 23.1 | 30.7 | 41.2 | 0.247 |
| GTE, reads 50 | 10.1 | 21.8 | 29.8 | 40.3 | 0.236 |
| Qwen, reads 20 | 12.2 | 21.8 | 29.8 | 38.2 | 0.239 |
| Qwen, reads 50 | 11.8 | 23.1 | 29.8 | 39.1 | 0.241 |

Difference with the search alone, in the first 5:

| | Points | 95% interval |
|---|---|---|
| mMiniLM, reads 50 | -8.0 | -14.7 to -1.7 |
| GTE, reads 50 | -2.1 | -7.6 to +3.1 |
| Qwen, reads 50 | -2.1 | -8.0 to +3.4 |

First 5 by language:

| | Spanish | English |
|---|---|---|
| Without reranker | 30.3 | 33.6 |
| mMiniLM, reads 50 | 21.0 | 26.9 |
| GTE, reads 50 | 26.1 | 33.6 |
| Qwen, reads 50 | 29.4 | 30.3 |

### Time for one question, 50 chunks

| | Device | Half of the questions | 95 of 100 | Cases |
|---|---|---|---|---|
| mMiniLM | GPU | 0.94 s | 1.26 s | 238 |
| GTE | GPU | 4.55 s | 5.82 s | 238 |
| Qwen | GPU | 4.54 s | 6.25 s | 238 |
| mMiniLM | CPU | 4.80 s | 5.95 s | 48 |

Qwen runs with its numbers in half precision, as it is stored, and the others in full
precision, so their times do not compare the models alone. The laptop was paused once during
the Qwen run.

GTE on the CPU was stopped after 20 cases, with a median of 20 s, because it already failed
on the GPU. The search without a reranker takes 0.035 s.

### The rule, applied

| | Improves the results | At most 2 s |
|---|---|---|
| mMiniLM | no, it makes them worse | only on the GPU |
| GTE | not shown | no |
| Qwen | not shown | no |

**None passes, so the search has no reranker.**

### What this does not say

- The questions are sentences of the law without their citation, not questions of a
  person. In one real question, "Can my bank use AI to decide who gets a loan?", GTE moved
  the right passage, Annex III, point 5, from position 29 to 3. One question proves nothing.
- The cited paragraph is not always the best answer. A model that puts a better one first
  is counted as wrong. In the manual review, 7 of 15 citations were not a full answer.
- With 238 cases, a difference of 2 points like that of GTE cannot be told from chance.
- Three models were measured. The result is about them and this law, not about rerankers.

### A reason to doubt this result

The 15 citations reviewed by hand give 30 cases, 15 in each language. Cases with the cited
paragraph in the first 5, by the answer given in the review:

| The cited paragraph was | Cases | Without reranker | mMiniLM | GTE | Qwen |
|---|---|---|---|---|---|
| A good answer | 16 | 3 | 6 | 6 | 6 |
| Partly | 10 | 6 | 4 | 6 | 4 |
| Not an answer | 4 | 2 | 0 | 1 | 0 |

Where the case was good, all the models did better than the search. This fits with a test that
punishes them unfairly. But there are very few cases, and this was looked at after knowing
the result, so it is a reason to measure again with better questions, not evidence.

## 7. Interview questions

**Why does your system have no reranker, if everyone uses one?**

Because I measured three and none earned its place. The fast one put the right paragraph
in the first 5 less often, 24% against 32%, and the interval is entirely below zero. The
two better ones showed no improvement and took about 6 seconds. I had written the rule before
measuring, so I could not talk myself into keeping it.

**Why would a model that reads both texts do worse than a simple search?**

I know that it does, but I have not proved why. mMiniLM was trained with web questions
translated by a machine, and my test uses sentences of a law, so it may not suit them. My
test also counts a mistake when the model prefers a better paragraph than the cited one.
In the few cases that I had judged as good, the models did better than the search. That
is a clue, not proof, and only questions written by people would settle it.

**What would make you change your mind?**

Real questions, with their answers marked by a person, and the same rule. In my one loan
question the larger model did very well. If that were repeated in many, quality would no
longer be the problem, and I would have to solve the time: a better GPU, or fewer chunks.

## 8. Points to defend

- The rule that decides was committed before the results.
- The most that any reranker could reach was calculated before building one.
- The control has the same interface as the real thing, so removing the reranker is one
  word in the configuration.
- The measurement was tested with a model that knew nothing, and it detected the damage.
- The time was measured on the CPU too, because not everyone has a GPU.
- A negative result is published with the same detail as a positive one.

## 9. Open items and state handed over

### Open

- Whether a reranker helps with questions written by people is not known.
- Why mMiniLM makes the results worse is not known.
- BGE v2 m3 was not measured.
- The rerankers were chosen and measured on the same development cases as the fusion.

### State handed over

The search hands over the first 5 chunks of the fusion. `--rerank` adds a model to one
search, and `provider` in the section `reranker` of `config.toml` adds it to all.
