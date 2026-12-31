# Word search: finding the law by its words

## 1. Purpose

The vector search compares meaning, and it can miss a passage that contains the
exact words of the question. This module searches by words: it gives a score to
each chunk of the law according to the words it shares with the question. The
formula is called **BM25**.

It knows nothing about meaning. "Loan" and "credit" are unrelated words for it.

## 2. Architecture

```
chunks   -> words -> counts of each word, one index per language
question -> words -> BM25 score of each chunk that shares a word -> best first
```

The score of a chunk is a sum over the words of the question. Each word adds
**weight x gain**:

- **Weight, how rare the word is.** With N chunks, of which n contain the word:
  `ln(1 + (N - n + 0.5) / (n + 0.5))`. In the English law, "creditworthiness"
  weighs about 6 and "the" about 0.02.
- **Gain, how often the chunk repeats the word.** With f repetitions:
  `f * (k1 + 1) / (f + brake)`. In a chunk of average length, one repetition gives
  1.00, two give 1.38 and twenty give 2.08. It never reaches 2.2.
- **Brake, how long the chunk is.** `k1 * (1 - b + b * length / average length)`.
  A long chunk contains more words by chance, so each repetition is worth less.

The values are k1 = 1.2 and b = 0.75. They are the usual ones and have not been
adjusted to this law.

### Decisions

**Do we write BM25 or use one that exists?**
Libraries and search engines already have it, and Qdrant can do it too. Using one
would be less code to maintain, and in a production system that would be the first
option. But the purpose of this project is to show how the search works, and a
library hides the part worth explaining. So it is written here, in about 20 lines.
The cost is that its correctness has to be proven, which is the job of the tests.

**What counts as a word?**
A word is only found if it is written the same in the question and in the law. If
each side were cut in its own way, matches would be lost with no error. So both go
through one function, with these rules:

- Capitals are ignored.
- Accents are removed, because people leave them out when they type. Keeping them
  would mean finding nothing for those words.
- The letter "ñ" is kept. It is a letter of its own, not an accented "n". Without
  it, the Spanish word for a fingernail becomes the word for "a", which is
  everywhere. No word of this law has that problem, but another Spanish text would.
- A hyphen separates words. The English law writes "high-risk" in about a third of
  its chunks and almost never "high risk", and a person may type either.
- Common words such as "the" stay. Their weight is almost zero, so a list of words
  to delete would add work and could delete one that matters, such as "not".

The cost of these simple rules is that "system" and "systems" are different words.
Cutting the endings would join them, but it can also join unrelated words. That
needs evaluation questions to decide, and there are none yet.

**Where do we keep the counts?**
They could be saved to a file, which avoids counting again. But if the law changed
and nobody updated the file, the search would use old counts with no error.
Counting both languages takes 0.1 seconds, so it is done every time the program
starts. The cost is that tenth of a second.

**Do we count both languages together?**
The weight of a word depends on how many chunks contain it. A Spanish word present
in a third of the Spanish chunks would be in only a sixth of all of them, and would
look rarer than it is. Numbers are in both languages and would not change in the
same way, so the balance between words would be distorted. Each language is counted
on its own. The cost is a second index, which is negligible at this size.

**What if a word is in almost every chunk?**
The original formula has no "1 +" inside the logarithm. There, a word present in
more than half of the chunks gets a negative weight, so a chunk would lose points
for containing it. With the "1 +", the weight is never negative.

**What if two chunks have the same score?**
One has to go first, and if that could vary, the same question could find a passage
one day and miss it the next. The one that comes first in the law wins. That does
not mean it is better, only that the result can be repeated.

**What if no word matches?**
The search returns an empty list. Filling it with chunks that score zero would show
arbitrary paragraphs as if they were results. The cost is that whoever uses the
search has to accept a short or empty list.

## 3. Interfaces

| To do this | Use |
|---|---|
| Search the law by words | `python -m ragdemo.retrieval "question" --language en --by words` |
| Search from code | `SparseRetriever(chunks, k1, b).retrieve(query, language, top_k)` |
| Cut a text into words | `split_words(text)` |
| Count the words of some texts | `build_word_index(texts)` |
| Score texts from their counts | `bm25_scores(index, words, k1, b)` |

`SparseRetriever` has the same interface as the vector search, `DenseRetriever`. The
rest of the program can use either without knowing which one it is.

Conditions:

- `retrieve` returns at most `top_k` results, best first, numbered from 1. It
  returns fewer if few chunks share a word with the question.
- The words counted are those of the title and the text, the same content that is
  turned into vectors.
- The scores have no fixed maximum. They cannot be compared with the cosine, or
  between two different questions.
- The search by words needs neither Qdrant nor the embedding model. The command
  still loads the tokenizer, to build the chunks.

## 4. Build log

1. **The words.** Each rule was checked against the text of the law before writing
   any code.
2. **The counts**, organised by word.
3. **The formula**, separate from the search, so that it can be tested with short
   invented texts.
4. **The search and its command.**
5. **An external review of the code** suggested four changes:
   - The name of the vector index did not cover the way of comparing vectors.
     Correct, and fixed. The [vector index document](M05-vector-index.md) explains it.
   - A word repeated in the question counts each time. That is standard BM25. It is
     now documented and tested.
   - "ñ" was being turned into "n". First rejected, because it changes nothing in
     this law. Then accepted, because it would be wrong in other Spanish texts.
   - Calculate the average length once instead of in every question. Rejected: it
     takes about 4 microseconds.

## 5. Code walkthrough

### `retrieval/words.py`

```python
WORD = re.compile(r"[^\W_]+")
```

`\W` is anything that is not a letter, a digit or an underscore. `[^\W_]` turns that
around and also excludes the underscore, so it means "a letter or a digit". The `+`
takes as many as there are together. Anything else ends the word.

```python
    separated = unicodedata.normalize("NFD", text.lower())
    separated = separated.replace("n\u0303", "ñ")
    plain = "".join(c for c in separated if not unicodedata.combining(c))
```

NFD writes each accented letter as two characters: the letter and its accent. The
second line joins "n" and its tilde again, so "ñ" is one character and survives. The
third drops every accent that is still on its own.

### `retrieval/word_index.py`

```python
    appearances: dict[str, dict[int, int]]
    lengths: tuple[int, ...]
```

This is an **inverted index**, like the one at the back of a book: from the word to
the places where it appears. `"risk": {0: 2, 2: 1}` means that "risk" appears twice
in text 0 and once in text 2. The number of texts that contain a word is the size of
its inner dictionary, so it does not need to be stored.

```python
        for word, times in Counter(words).items():
            appearances.setdefault(word, {})[position] = times
```

`Counter` counts how many times each word is repeated in one text. `setdefault`
creates an empty dictionary the first time a word is seen and returns the existing
one afterwards.

### `retrieval/bm25.py`

```python
    for word in question:
        found = index.appearances.get(word, {})
        weight = rarity(len(found), texts)
        for position, times in found.items():
            relative_length = index.lengths[position] * texts / total_words
            brake = k1 * (1 - b + b * relative_length)
            gain = times * (k1 + 1) / (times + brake)
            scores[position] = scores.get(position, 0.0) + weight * gain
```

A word that is not in the law gives an empty dictionary, so it adds nothing and
causes no error. The average length is `total_words / texts`, so `relative_length` is
the length of the chunk divided by the average. Only the chunks that contain a word
of the question are visited.

### `retrieval/sparse.py`

```python
        best = sorted(scores, key=lambda position: (-scores[position], position))
```

This sorts by two values: first the score, from high to low because of the minus
sign, and then the position in the law, from first to last.

### `retrieval/__main__.py`

`build_retriever` creates the search that `--by` asks for. If it is by words, it
returns before connecting to Qdrant or loading the model.

### The tests

There are 28: 11 for the words, 4 for the counts, 7 for the formula and 6 for the
search. Three of them matter most:

- One score is calculated by hand, step by step, in the comments of the test.
- Others check properties that hold for any text: a rarer word weighs more, each
  repetition adds less than the one before, and a longer text scores less.
- The counts of the whole law are used to rebuild every chunk, in both languages,
  and no word is lost or invented.

Three mistakes were put into the formula on purpose, and the tests caught them all.

## 6. Results

Measured on 2026-12-31 on the laptop.

| What | Value |
|---|---|
| Counting the words of the 2,078 chunks | 0.115 s |
| One search | 1.3 to 2.2 ms |

**Two questions, both searches.** They were asked in Spanish, with the same wording in
both searches, and are translated here. The passage that answers them is Annex III,
point 5. Recital 58 explains the reason for it. It is split into two chunks, and the
table shows the better one.

| Question | Passage | By words | By vectors |
|---|---|---|---|
| Is an AI system to evaluate a person's creditworthiness high risk? | Annex III, point 5 | 7 | 19 |
| | Recital 58 | 10 | 1 |
| Can my bank use AI to decide who gets a loan? | Annex III, point 5 | 380 | 44 |
| | Recital 58 | 16 | 3 |

In English, the search by words puts Annex III, point 5 in position 1 for the first
question and in position 509 for the second.

What is known:

- The law does not contain the word "loan", in either language. The search by words
  cannot find what the question asks for.
- Neither search is better in every case. By words, the annex rises in the first
  question and sinks in the second. Recital 58 is always higher by vectors.
- The wording matters. With a slightly different version of the loan question, the
  vector search had put the annex in position 68 instead of 44.

Two questions show how each search fails. They do not measure quality.

## 7. Interview questions

**Why did you write BM25 yourself?**

Because this project has to show that I understand the search, and a library would
hide it. In production I would start with the one in the platform, such as Qdrant or
Azure AI Search, and I would only replace it if a measurement justified maintaining
my own code.

**How do you know that it is correct?**

One score is calculated by hand in the tests. The rest check the properties that
define the formula, so they hold for any text. I also broke the formula on purpose
in three ways, and the tests failed each time. I have not compared it with another
implementation.

**If you have vectors, why do you need a search by words?**

Because they fail in different places. When the question uses the words of the law,
the search by words put the right annex in position 7 and the vectors in 19. When it
says "loan", a word that the law never uses, it fell to 380 and the vectors gave 44.
Those are two examples, not a measurement, but they show why it makes sense to have
both.

## 8. Points to defend

- The question and the law go through the same function, so they cannot be cut
  differently.
- Each rule for cutting words was checked against the real text.
- The counts are never out of date, because they are made again at each start.
- The formula is proven by its properties and by one value calculated by hand.
- The weakness with singular and plural is known and published.

## 9. Open items and state handed over

### Open

- "System" and "systems" are different words. Whether joining them helps is not
  measured.
- k1 and b have the usual values, not adjusted to this law.
- The formula has not been compared with another implementation, such as the one in
  Qdrant.

### State handed over

There are two searches with the same interface: `DenseRetriever`, by meaning, and
`SparseRetriever`, by words.
