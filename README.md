# RAG Chatbot — CS50P + CS50AI

A chatbot that answers questions about
Harvard's CS50P (Python) and CS50AI
(Artificial Intelligence) using the
courses' own lecture notes.

RAG means Retrieval-Augmented Generation:
the chatbot first retrieves the most
relevant passages from the notes, then
answers from those passages, instead of
answering from memory alone.

## Techniques
Dual-retriever Retrieval-Augmented Generation over 1,049 lecture-note chunks: a TF-IDF baseline benchmarked head-to-head against dense semantic retrieval (all-MiniLM-L6-v2 embeddings + FAISS cosine similarity) — embeddings won 10/10 test questions. Grounded generation with a cosine trust threshold that refuses out-of-scope questions instead of hallucinating, source-labelled passages, and a local LLM (Qwen2.5-0.5B) running on CPU.

## How it works

1. `fetch_notes.py` downloads the public
   lecture notes for CS50P (10 weeks) and
   CS50AI (7 lectures) into `docs/`.
2. `chunk_notes.py` splits the notes into
   short passages (at most 500 characters)
   and saves them as `chunks.json`.
   Each chunk keeps its source lecture.
3. `retriever.py` builds a TF-IDF index
   over the chunks (the same tf-idf from
   CS50AI Lecture 6). Given a question,
   it returns the top 3 passages, with a
   bonus for chunks whose section heading
   names a word from the question (so a
   "Minimax" section beats a passage that
   only mentions minimax to contrast it
   with something else). A match only
   counts when the question shares a word
   with the passage and most of the
   question's words exist in the notes at
   all, so off-topic questions are refused.
4. `generator.py` writes a short answer
   from the retrieved passages only, using
   a small local model (Qwen2.5-0.5B-
   Instruct, about 1 GB) running on the
   CPU. Each passage is labelled with its
   source lecture, and the model is told
   to use the passage that directly
   answers the question. If the model
   replies with fewer than 6 words, the
   labelled template answer is used
   instead. If the model cannot load at
   all, a plain template quotes the best
   passage instead and says so.
5. `chat.py` is the chat loop: ask a
   question, read the generated answer,
   then see the passages it came from.
6. `embedding_retriever.py` is retriever
   version 2 (added 2026-12-03). Instead
   of counting shared words, a small
   embedding model (all-MiniLM-L6-v2)
   turns each chunk into a vector of 384
   numbers, and FAISS finds the chunks
   whose vectors point the same way as
   the question (cosine similarity). It
   keeps the same heading bonus, and its
   trust gate uses the raw cosine score:
   real questions about the notes score
   0.51 and up, the off-topic test
   question scores 0.26, and the gate
   sits at 0.35. Run the chat with
   `--embeddings` to use it; the TF-IDF
   retriever stays the default, and
   `compare_retrievers.py` runs both
   over the same ten test questions
   (results in `TESTS.md`).

## How to run

```bash
git clone https://github.com/peterwong7/rag-chatbot.git
cd rag-chatbot
python -m venv venv
venv/bin/pip install -r requirements.txt
venv/bin/pip install torch --index-url \
  https://download.pytorch.org/whl/cpu
```

Download the answer model (Qwen2.5-0.5B-
Instruct, about 954 MB) from Hugging Face
(repo `Qwen/Qwen2.5-0.5B-Instruct`) into
`models/Qwen2.5-0.5B-Instruct/`, so the
folder holds `config.json`,
`model.safetensors`, and the tokenizer
files. Then:

```bash
venv/bin/python chat.py
```

For the embedding retriever, build its
index once (about 3 minutes; it is saved
in `index/` and reused after that), then
run the chat with the flag:

```bash
venv/bin/python build_index.py
venv/bin/python chat.py --embeddings
```

Type `quit` to stop. The first run loads
the answer model, which takes about 18
seconds; answers take a few seconds each
on a normal laptop CPU.

## Project files

- `fetch_notes.py` — downloads the notes
- `chunk_notes.py` — splits notes into
  chunks, writes `chunks.json`
- `retriever.py` — TF-IDF search over
  the chunks, with the trust rule
- `embedding_retriever.py` — version 2:
  embedding search (all-MiniLM-L6-v2 +
  FAISS), same interface as `retriever.py`
- `build_index.py` — builds the FAISS
  index in `index/` for the embedding
  retriever
- `compare_retrievers.py` — runs the ten
  test questions through both retrievers
  and prints the top passages side by side
- `generator.py` — writes answers from
  passages (small local model, or a
  template fallback)
- `chat.py` — command-line chat loop
- `test_step2.py` — runs the test
  questions through the full pipeline
- `test_step3.py` — same test set, run
  again after the minimax fix
- `.gitignore` — keeps `venv/`,
  `models/` and `__pycache__/` out of
  the repo
- `docs/` — the lecture notes, one file
  per week or lecture (17 files), plus
  `glossary.txt` for terms the notes
  never name (tf-idf, cross-entropy,
  word embedding)
- `chunks.json` — 1049 passages, each
  with source lecture and section
- `models/` — the local answer model
  (Qwen2.5-0.5B-Instruct, about 1 GB)
- `TESTS.md` — test questions and results
- `requirements.txt` — scikit-learn,
  transformers, sentence-transformers,
  faiss-cpu (torch comes from the CPU
  index, see above)

## What it can answer

Anything covered by the CS50P and CS50AI
lecture notes: Python (functions, lists,
loops, files, classes, testing) and AI
(search, minimax, knowledge, uncertainty,
optimization, machine learning, neural
networks, language).

It cannot answer questions outside the
notes. See `TESTS.md` for what was tested,
including two misses and why they happened.

## Limits (honest)

- Step 1 had two misses, both fixed in
  step 2. "What is tf-idf?" failed because
  the notes never use the term, so a short
  glossary was added to the knowledge base.
  "What is the capital of France?" matched
  on one shared word, so a match now only
  counts when most of the question's words
  exist in the notes at all.
- Step 2 had one miss, fixed in step 3.
  "How does minimax work?" copied a
  passage about local search that only
  mentioned minimax by contrast, so
  retrieval now boosts sections whose
  heading names a question word, and the
  generator is told to use the passage
  that directly answers the question.
- The answer model is small (0.5 billion
  parameters), so answers are short and
  plain, and it varies a little from run
  to run. It is told to use only the
  retrieved passages, and to say "I don't
  know from the notes" when they do not
  cover the question. A reply shorter
  than 6 words falls back to the labelled
  template answer.
- The model takes about 18 seconds to
  load and 3 to 17 seconds per answer on
  this machine's CPU. The `venv/` folder
  is about 1.4 GB and `models/` about
  954 MB; neither is in the repo (see
  `.gitignore`), so setup downloads them
  again.

## Next steps

- Step 3: the minimax fix, plus the repo
  prepared for GitHub (`.gitignore`,
  setup steps, first commit).
- Version 2 (2026-12-03): the embedding
  retriever described above. On the ten
  test questions it matched TF-IDF on
  seven and returned a cleaner top 3 on
  three (tf-idf, define a function, word
  embedding), and it still refuses the
  off-topic question. See `TESTS.md`.
- Possible next step: a hybrid retriever
  that combines the TF-IDF and embedding
  rankings.
