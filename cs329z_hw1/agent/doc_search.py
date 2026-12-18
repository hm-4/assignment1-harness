from dataclasses import dataclass

from cs329z_hw1.pipelines.bm25 import BM25Index, build_bm25, search_bm25
from cs329z_hw1.tokens import CHARS_PER_TOKEN, count_tokens
from cs329z_hw1.types import DocWindow, SearchResult


SNIPPET_MAX_TOKENS = 150

WINDOW_TARGET_TOKENS = 500
WINDOW_MAX_TOKENS = 1500


@dataclass
class DocIndex:
    bm25: BM25Index
    docs: list[dict]
    by_id: dict[str, dict]
    line_indexes: dict[str, BM25Index]


def build_doc_index(docs: list[dict]) -> DocIndex:

    texts = [doc["text"] for doc in docs]

    by_id = {doc["doc_id"]: doc for doc in docs}

    line_indexes = {}

    for doc in docs:
        lines = doc["text"].splitlines()

        line_indexes[doc["doc_id"]] = build_bm25(lines)

    return DocIndex(
        bm25=build_bm25(texts),
        docs=docs,
        by_id=by_id,
        line_indexes=line_indexes,
    )

def make_snippet(index: DocIndex, doc_id: str, query: str) -> str:

    line_index = index.line_indexes[doc_id]

    matches = search_bm25(line_index, query, 1)

    if not matches:
        return ""

    position, score = matches[0]

    lines = index.by_id[doc_id]["text"].splitlines()

    snippet = f"Line {position + 1}:\n{lines[position]}"

    if count_tokens(snippet) > SNIPPET_MAX_TOKENS:
        return snippet[:SNIPPET_MAX_TOKENS * CHARS_PER_TOKEN]

    for line in lines[position + 1:]:

        candidate = snippet + "\n" + line

        if count_tokens(candidate) > SNIPPET_MAX_TOKENS:
            break

        snippet = candidate

    return snippet.rstrip()

def search_docs(
    index: DocIndex,
    query: str,
    k: int = 5
) -> list[SearchResult]:

    matches = search_bm25(index.bm25, query, k)

    results: list[SearchResult] = []

    for position, score in matches:

        doc = index.docs[position]

        doc_id = doc["doc_id"]

        snippet = make_snippet(index, doc_id, query)

        results.append({
            "doc_id": doc_id,
            "title": doc["title"],
            "snippet": snippet,
        })

    return results


def read_doc(
    index: DocIndex,
    doc_id: str,
    start_line: int = 1,
) -> DocWindow:

    if doc_id not in index.by_id:
        raise ValueError(f"Unknown document ID: {doc_id}")

    lines = index.by_id[doc_id]["text"].splitlines()

    total_lines = len(lines)

    if not 1 <= start_line <= total_lines:
        raise ValueError(
            f"start_line must be between 1 and {total_lines}."
        )

    end_line = start_line

    text = lines[start_line - 1]

    if count_tokens(text) > WINDOW_MAX_TOKENS:
        raise ValueError(
            f"Line {start_line} exceeds the window limit."
        )

    while end_line < total_lines:

        candidate = text + "\n" + lines[end_line]

        if count_tokens(candidate) > WINDOW_TARGET_TOKENS:
            break

        text = candidate

        end_line += 1

    return {
        "doc_id": doc_id,
        "start_line": start_line,
        "end_line": end_line,
        "total_lines": total_lines,
        "text": text,
    }