"""Embedding retriever over the notes
chunks.

Version 2 of the retriever. Instead of
counting shared words (TF-IDF), a small
language model (all-MiniLM-L6-v2) turns
every chunk into a vector of 384 numbers.
A question is encoded the same way, and
the chunks whose vectors point the same
way (cosine similarity, searched with
FAISS) are the answer.

This finds passages that mean the same
thing as the question even when they use
different words. It can also be fooled
the other way: two passages can sound
alike without one answering the other,
so the trust gate below still matters.

The vectors are built once and saved
in the index/ folder. Run build_index.py
to rebuild them after the notes change.

Same interface as the TF-IDF retriever:
search(question) -> [(score, chunk)],
trusted(question, score, chunk),
content_words(text), chunks.

Run: python embedding_retriever.py
     "your question"
"""

import os
import re
import sys

import faiss
from sentence_transformers import (
    SentenceTransformer,
)

BASE = os.path.dirname(
    os.path.abspath(__file__)
)
INDEX_DIR = os.path.join(BASE, "index")
INDEX_FILE = os.path.join(
    INDEX_DIR, "chunks.faiss"
)

MODEL_NAME = (
    "sentence-transformers/all-MiniLM-L6-v2"
)

# Trust gate on the raw cosine similarity
# (without the heading bonus). Set from
# the comparison run in TESTS.md: the
# ten real questions' top hits score
# 0.51 and up, while the off-topic test
# question ("What is the capital of
# France?") tops out at 0.26.
MIN_COSINE = 0.35
# Bonus per question word found in a
# chunk's section heading. Same idea as
# the TF-IDF retriever.
HEADING_BOOST = 0.15

STOP_WORDS = set("""
a an the is are was were be been do does
did how what why when where who which in
on of to for with and or it its this that
""".split())


def load_chunks():
    import json
    path = os.path.join(BASE, "chunks.json")
    with open(path) as f:
        return json.load(f)


def words_of(text):
    """Lowercase word tokens."""
    return re.findall(r"[a-z0-9]+",
                      text.lower())


class EmbeddingRetriever:
    def __init__(self, chunks):
        self.chunks = chunks
        self.model = SentenceTransformer(
            MODEL_NAME
        )
        self.index = self._load_or_build()

    def _build(self):
        texts = [c["text"] for c in self.chunks]
        vectors = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        index = faiss.IndexFlatIP(
            vectors.shape[1]
        )
        index.add(vectors)
        return index

    def _load_or_build(self):
        if os.path.exists(INDEX_FILE):
            index = faiss.read_index(INDEX_FILE)
            if index.ntotal == len(self.chunks):
                return index
        index = self._build()
        os.makedirs(INDEX_DIR, exist_ok=True)
        faiss.write_index(index, INDEX_FILE)
        return index

    def content_words(self, text):
        """Words that count, minus stop
        words. Same idea as the TF-IDF
        retriever's analyzer."""
        return [w for w in words_of(text)
                if w not in STOP_WORDS]

    def heading_boost(self, question, chunk):
        """Bonus when the question names
        a section. Same rule as the
        TF-IDF retriever."""
        words = set(self.content_words(
            question
        ))
        head = words_of(chunk["section"])
        hits = 0
        for w in words:
            for h in head:
                if h == w or h.startswith(w) \
                        or w.startswith(h):
                    hits += 1
                    break
        return HEADING_BOOST * hits

    def trusted(self, question, score, chunk):
        """Is the top hit really an answer?

        Embeddings always find *something*
        similar, so the gate is the raw
        cosine score of this chunk --
        without the heading bonus, which
        is only a ranking aid. An off-topic
        question ("What is the capital of
        France?") scores far below any
        real question about the notes.
        """
        try:
            i = next(
                i for i, c in
                enumerate(self.chunks)
                if c is chunk
            )
        except StopIteration:
            return False
        query = self.model.encode(
            [question],
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        vector = self.index.reconstruct(i)
        raw = float(query @ vector)
        return raw >= MIN_COSINE

    def search(self, question, top_n=3):
        """Return top_n chunks with scores.

        FAISS returns more candidates than
        asked for, the heading bonus is
        added, and the list is re-sorted,
        so the bonus can change the order.
        """
        query = self.model.encode(
            [question],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        fetch = min(
            top_n * 10, len(self.chunks)
        )
        sims, ids = self.index.search(
            query, fetch
        )
        scored = []
        for sim, i in zip(sims[0], ids[0]):
            chunk = self.chunks[int(i)]
            score = float(sim) + \
                self.heading_boost(question,
                                   chunk)
            scored.append((score, chunk))
        scored.sort(key=lambda p: p[0],
                    reverse=True)
        return scored[:top_n]


def main():
    chunks = load_chunks()
    finder = EmbeddingRetriever(chunks)
    question = " ".join(sys.argv[1:])
    for score, chunk in finder.search(
            question):
        print("%.3f" % score, chunk["source"],
              "-", chunk["section"])
        print(chunk["text"])
        print()


if __name__ == "__main__":
    main()
