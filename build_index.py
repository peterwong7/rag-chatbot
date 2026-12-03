"""Build the FAISS index for the
embedding retriever.

Encodes every chunk in chunks.json with
all-MiniLM-L6-v2 and saves the vectors
as a FAISS index in the index/ folder.
The embedding retriever also builds it
on first use; this script exists so the
build is one explicit step, and so it
can be rebuilt after the notes change.

Run: python build_index.py
"""

import os
import time

import faiss

from embedding_retriever import (
    INDEX_DIR,
    INDEX_FILE,
    EmbeddingRetriever,
    load_chunks,
)


def main():
    chunks = load_chunks()
    start = time.time()
    finder = EmbeddingRetriever(chunks)
    # EmbeddingRetriever loads a matching
    # saved index instead of building, so
    # force a fresh build and save it.
    index = finder._build()
    os.makedirs(INDEX_DIR, exist_ok=True)
    faiss.write_index(index, INDEX_FILE)
    print("Chunks indexed:", index.ntotal)
    print("Vector size:", index.d)
    print("Saved to:", INDEX_FILE)
    print("Seconds: %.1f"
          % (time.time() - start))


if __name__ == "__main__":
    main()
