"""Chat loop for the RAG chatbot.

Ask a question about CS50P or CS50AI.
The retriever finds the most relevant
passages from the lecture notes, and the
generator writes a short answer from those
passages, citing the sources underneath.

If nothing in the notes matches well, it
says so instead of guessing.

Run: python chat.py [--check]
     [--embeddings]
Type quit to stop.

With --check, each answer is also run
through the failure-mode checker
(project 3), which prints any failure
modes it finds underneath the answer.
The checker reads the TF-IDF retriever,
so checking always uses a TF-IDF finder
even when answers use embeddings.
Without the flag, nothing changes.

With --embeddings, passages are found
by the embedding retriever (version 2:
all-MiniLM-L6-v2 vectors searched with
FAISS) instead of TF-IDF. See
embedding_retriever.py and TESTS.md
for how the two compare.
"""

import os
import sys

from generator import Generator, UNKNOWN
from retriever import Retriever, load_chunks


def show(score, chunk, rank):
    print()
    print("Passage %d (score %.3f)" % (rank, score))
    print("From:", chunk["source"],
          "-", chunk["section"])
    print(chunk["text"])


def show_check(finder, question, text):
    """Run the failure-mode checker on
    a generated answer and print the
    flags. The checker lives in the
    failure-checker project, so it is
    only imported when asked for."""
    here = os.path.dirname(
        os.path.abspath(__file__)
    )
    sys.path.insert(0, os.path.join(
        here, "..", "failure-checker"
    ))
    from checker import check_answer
    result = check_answer(
        finder, question, text
    )
    print()
    print("Failure-mode check:")
    for item in result["sentences"]:
        print('  "%s"' % item["sentence"])
        print("  Verdict: %s"
              % item["verdict"])
        for name, (why, chunk) in \
                item["flags"].items():
            print("  Flag: %s -- %s"
                  % (name, why))
    if result["missing_parts"]:
        for part in result["missing_parts"]:
            print('  Missing: "%s"' % part)


def answer(finder, gen, question,
           do_check=False, check_finder=None):
    results = finder.search(question)
    score, chunk = results[0]
    if not finder.trusted(question, score, chunk):
        print(UNKNOWN)
        return
    passages = [c for _, c in results]
    text = gen.generate(question, passages)
    print()
    print("Answer:")
    print(text)
    if do_check:
        show_check(check_finder or finder,
                   question, text)
    print()
    print("Passages used:")
    for rank, (score, chunk) in enumerate(results, 1):
        show(score, chunk, rank)


def main():
    do_check = "--check" in sys.argv
    use_embed = "--embeddings" in sys.argv
    chunks = load_chunks()
    check_finder = None
    if use_embed:
        from embedding_retriever import (
            EmbeddingRetriever,
        )
        finder = EmbeddingRetriever(chunks)
        print("Retriever: embeddings (FAISS)")
        if do_check:
            # The checker reads the TF-IDF
            # retriever, so it gets its own.
            check_finder = Retriever(chunks)
    else:
        finder = Retriever(chunks)
        print("Retriever: TF-IDF")
    print("RAG chatbot: CS50P + CS50AI notes")
    print("Ask a question, or type quit.")
    print("Loaded", len(chunks), "passages.")
    print("Loading the answer model...")
    gen = Generator()
    print("Answer mode:", gen.mode)
    while True:
        question = input("\nAsk: ").strip()
        if question.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        if not question:
            continue
        answer(finder, gen, question,
               do_check, check_finder)


if __name__ == "__main__":
    main()
