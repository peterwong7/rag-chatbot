"""Compare the two retrievers on the
same ten test questions from TESTS.md.

For each question, print the top 3
passages from the TF-IDF retriever and
from the embedding retriever, with
scores, plus whether each retriever's
trust gate accepts its own top hit.
Question 7 is off-topic on purpose:
both retrievers should refuse it.

This prints the evidence only. The
verdicts (right / partly right / wrong)
are written into TESTS.md by a person
reading the passages, the same way the
earlier rounds were judged.

Run: python compare_retrievers.py
"""

from embedding_retriever import (
    EmbeddingRetriever,
)
from retriever import Retriever, load_chunks

QUESTIONS = [
    "What is a list in Python?",
    "How does minimax work?",
    "What is a neural network?",
    "What is tf-idf?",
    "How do you define a function?",
    "What is breadth-first search?",
    "What is the capital of France?",
    "What is backpropagation?",
    "What is a word embedding?",
    "How do I open a file in Python?",
]


def show(label, finder, question):
    results = finder.search(question)
    score, chunk = results[0]
    ok = finder.trusted(question, score,
                        chunk)
    print("  %s (trusted: %s)"
          % (label, ok))
    for score, chunk in results:
        print("    %.3f  %s - %s"
              % (score, chunk["source"],
                 chunk["section"]))
        text = " ".join(
            chunk["text"].split()
        )
        print("      %s..." % text[:110])
    print()


def main():
    chunks = load_chunks()
    print("Loaded", len(chunks), "chunks.")
    print("Building TF-IDF retriever...")
    tfidf = Retriever(chunks)
    print("Building embedding retriever...")
    embed = EmbeddingRetriever(chunks)
    print()
    for n, q in enumerate(QUESTIONS, 1):
        print("%d. %s" % (n, q))
        show("TF-IDF", tfidf, q)
        show("Embeddings", embed, q)


if __name__ == "__main__":
    main()
