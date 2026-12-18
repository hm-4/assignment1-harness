from collections import Counter
from dataclasses import dataclass
from heapq import nsmallest
from math import log1p

from cs329z_hw1.tokenizer import tokenize


K1 = 1.5
B = 0.75


@dataclass
class BM25Index:
    postings: dict[str, list[tuple[int, int]]]
    doc_lengths: list[int]
    avgdl: float


def build_bm25(docs: list[str]) -> BM25Index:
    postings: dict[str, list[tuple[int, int]]] = {}
    doc_lengths: list[int] = []
    total_tokens = 0

    for doc_id, doc in enumerate(docs):
        tokens = tokenize(doc)
        length = len(tokens)
        doc_lengths.append(length)
        total_tokens += length

        for term, count in Counter(tokens).items():
            postings.setdefault(term, []).append((doc_id, count))

    avgdl = total_tokens / len(doc_lengths) if doc_lengths else 0.0
    return BM25Index(postings=postings, doc_lengths=doc_lengths, avgdl=avgdl)


def search_bm25(index: BM25Index, query: str, k: int) -> list[tuple[int, float]]:
    if k <= 0:
        return []

    scores: dict[int, float] = {}
    num_docs = len(index.doc_lengths)
    query_terms = dict.fromkeys(tokenize(query))

    for term in query_terms:
        matches = index.postings.get(term)
        if not matches:
            continue

        num_matching = len(matches)
        idf = log1p((num_docs - num_matching + 0.5) / (num_matching + 0.5))

        for doc_id, count in matches:
            length = index.doc_lengths[doc_id]
            length_penalty = K1 * (1 - B + B * length / index.avgdl)
            contribution = idf * count * (K1 + 1) / (count + length_penalty)
            scores[doc_id] = scores.get(doc_id, 0.0) + contribution

    return nsmallest(k, scores.items(), key=lambda pair: (-pair[1], pair[0]))