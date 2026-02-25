from __future__ import annotations

import argparse
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import zvec
from dotenv import load_dotenv


CONFIG_DIR = Path("datasets")
DB_ROOT = Path("tmp/corpora")
VECTOR_FIELD = "embedding"


@dataclass(frozen=True)
class CorpusDoc:
    id: str
    text: str
    lang: str


@dataclass(frozen=True)
class CorpusQuery:
    id: str
    text: str
    expected_doc_ids: list[str]
    topk: int
    direction: str


@dataclass(frozen=True)
class CorpusConfig:
    name: str
    description: str
    docs: list[CorpusDoc]
    queries: list[CorpusQuery]
    source_file: Path


@dataclass(frozen=True)
class CorpusResult:
    name: str
    passed: int
    total: int


def require_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing `{name}`. Please set it in .env based on .env.example")
    return value


def embedding_endpoint(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/embeddings"):
        return base
    if base.endswith("/v1"):
        return f"{base}/embeddings"
    return f"{base}/v1/embeddings"


def batched(items: list[str], size: int) -> list[list[str]]:
    if size <= 0:
        raise ValueError("Batch size must be greater than 0")
    return [items[i : i + size] for i in range(0, len(items), size)]


def embed_texts(
    texts: list[str],
    *,
    base_url: str,
    api_key: str,
    model: str,
    batch_size: int = 32,
) -> list[list[float]]:
    if not texts:
        return []

    url = embedding_endpoint(base_url)
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    vectors: list[list[float]] = []

    try:
        with httpx.Client(timeout=90.0) as client:
            for chunk in batched(texts, batch_size):
                payload = {
                    "model": model,
                    "input": chunk,
                }
                response = client.post(url, headers=headers, json=payload)
                response.raise_for_status()
                body = response.json()
                data = body.get("data")
                if not isinstance(data, list):
                    raise RuntimeError(f"Unexpected embedding response: {body}")
                ordered = sorted(data, key=lambda item: int(item.get("index", 0)))
                chunk_vectors = [item["embedding"] for item in ordered]
                if len(chunk_vectors) != len(chunk):
                    raise RuntimeError(
                        f"Expected {len(chunk)} embeddings, but received {len(chunk_vectors)}"
                    )
                vectors.extend(chunk_vectors)
    except httpx.HTTPStatusError as exc:
        detail = exc.response.text[:300]
        raise RuntimeError(
            f"Embedding API failed with {exc.response.status_code}: {detail}"
        ) from exc
    except httpx.HTTPError as exc:
        raise RuntimeError(f"Embedding API request failed: {exc}") from exc
    except (TypeError, KeyError, ValueError) as exc:
        raise RuntimeError("Unexpected embedding response format") from exc

    return vectors


def parse_doc(raw: dict[str, Any], source_file: Path, index: int) -> CorpusDoc:
    try:
        doc_id = str(raw["id"]).strip()
        text = str(raw["text"]).strip()
    except KeyError as exc:
        raise RuntimeError(
            f"{source_file}: docs[{index}] must include `id` and `text`"
        ) from exc

    if not doc_id or not text:
        raise RuntimeError(f"{source_file}: docs[{index}] has empty `id` or `text`")

    lang = str(raw.get("lang", "zh")).strip() or "zh"
    return CorpusDoc(id=doc_id, text=text, lang=lang)


def parse_query(
    raw: dict[str, Any], source_file: Path, index: int, default_topk: int
) -> CorpusQuery:
    try:
        query_id = str(raw["id"]).strip()
        text = str(raw["text"]).strip()
    except KeyError as exc:
        raise RuntimeError(
            f"{source_file}: queries[{index}] must include `id` and `text`"
        ) from exc

    if not query_id or not text:
        raise RuntimeError(f"{source_file}: queries[{index}] has empty `id` or `text`")

    expected_raw = raw.get("expected_doc_ids", [])
    if isinstance(expected_raw, list):
        expected_doc_ids = [str(item).strip() for item in expected_raw if str(item).strip()]
    else:
        raise RuntimeError(f"{source_file}: queries[{index}].expected_doc_ids must be a list")

    topk = int(raw.get("topk", default_topk))
    if topk <= 0:
        raise RuntimeError(f"{source_file}: queries[{index}].topk must be greater than 0")

    direction = str(raw.get("direction", "unknown")).strip() or "unknown"
    return CorpusQuery(
        id=query_id,
        text=text,
        expected_doc_ids=expected_doc_ids,
        topk=topk,
        direction=direction,
    )


def load_corpus(path: Path, default_topk: int) -> CorpusConfig:
    raw = json.loads(path.read_text(encoding="utf-8"))
    name = str(raw.get("name", path.stem)).strip() or path.stem
    description = str(raw.get("description", "")).strip()

    docs_raw = raw.get("docs")
    queries_raw = raw.get("queries")
    if not isinstance(docs_raw, list) or not docs_raw:
        raise RuntimeError(f"{path}: `docs` must be a non-empty list")
    if not isinstance(queries_raw, list) or not queries_raw:
        raise RuntimeError(f"{path}: `queries` must be a non-empty list")

    docs = [parse_doc(item, path, i) for i, item in enumerate(docs_raw)]
    queries = [parse_query(item, path, i, default_topk) for i, item in enumerate(queries_raw)]

    doc_ids = {doc.id for doc in docs}
    if len(doc_ids) != len(docs):
        raise RuntimeError(f"{path}: duplicated doc id found in docs")

    for query in queries:
        for expected_id in query.expected_doc_ids:
            if expected_id not in doc_ids:
                raise RuntimeError(
                    f"{path}: query `{query.id}` references unknown doc id `{expected_id}`"
                )

    return CorpusConfig(
        name=name,
        description=description,
        docs=docs,
        queries=queries,
        source_file=path,
    )


def load_corpora(config_dir: Path, pattern: str, default_topk: int) -> list[CorpusConfig]:
    if not config_dir.exists():
        raise RuntimeError(f"Config directory not found: {config_dir}")

    files = sorted(config_dir.glob(pattern))
    if not files:
        raise RuntimeError(f"No dataset files found: {config_dir}/{pattern}")

    return [load_corpus(path, default_topk) for path in files]


def safe_collection_name(name: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in name.lower())
    return cleaned.strip("_") or "corpus"


def prepare_collection(corpus: CorpusConfig, dimension: int) -> zvec.Collection:
    path = DB_ROOT / f"{corpus.source_file.stem}.zvec"
    if path.exists():
        shutil.rmtree(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    schema = zvec.CollectionSchema(
        name=safe_collection_name(corpus.name),
        fields=[
            zvec.FieldSchema(name="text", data_type=zvec.DataType.STRING),
            zvec.FieldSchema(name="lang", data_type=zvec.DataType.STRING),
        ],
        vectors=[
            zvec.VectorSchema(
                name=VECTOR_FIELD,
                data_type=zvec.DataType.VECTOR_FP32,
                dimension=dimension,
            ),
        ],
    )
    return zvec.create_and_open(str(path), schema)


def print_query_result(
    query: CorpusQuery, result_ids: list[str], hits: bool, top_result_text: str
) -> None:
    mark = "PASS" if hits else "FAIL"
    expected = ", ".join(query.expected_doc_ids) if query.expected_doc_ids else "(none)"
    got = ", ".join(result_ids) if result_ids else "(none)"
    print(f"  [{mark}] {query.id} | {query.direction}")
    print(f"    query: {query.text}")
    print(f"    expected: {expected}")
    print(f"    got top{query.topk}: {got}")
    if top_result_text:
        print(f"    top1 text: {top_result_text}")


def run_corpus(
    corpus: CorpusConfig,
    *,
    base_url: str,
    api_key: str,
    model: str,
    batch_size: int,
) -> CorpusResult:
    print(f"\n=== Corpus: {corpus.name} ({corpus.source_file.name}) ===")
    if corpus.description:
        print(f"Description: {corpus.description}")
    print(f"Docs: {len(corpus.docs)}, Queries: {len(corpus.queries)}")

    doc_texts = [doc.text for doc in corpus.docs]
    doc_vectors = embed_texts(
        doc_texts,
        base_url=base_url,
        api_key=api_key,
        model=model,
        batch_size=batch_size,
    )
    dimension = len(doc_vectors[0])
    if dimension <= 0:
        raise RuntimeError(f"{corpus.source_file}: embedding dimension must be greater than 0")

    collection = prepare_collection(corpus, dimension)
    docs: list[zvec.Doc] = []
    for i, doc in enumerate(corpus.docs):
        docs.append(
            zvec.Doc(
                id=doc.id,
                fields={"text": doc.text, "lang": doc.lang},
                vectors={VECTOR_FIELD: doc_vectors[i]},
            )
        )
    collection.insert(docs)

    query_texts = [query.text for query in corpus.queries]
    query_vectors = embed_texts(
        query_texts,
        base_url=base_url,
        api_key=api_key,
        model=model,
        batch_size=batch_size,
    )

    passed = 0
    for query, query_vector in zip(corpus.queries, query_vectors):
        results = collection.query(
            vectors=zvec.VectorQuery(VECTOR_FIELD, vector=query_vector),
            topk=query.topk,
            output_fields=["text", "lang"],
        )
        result_ids = [doc.id for doc in results]
        hits = True
        if query.expected_doc_ids:
            hits = any(doc_id in result_ids for doc_id in query.expected_doc_ids)
        if hits:
            passed += 1

        top_result_text = ""
        if results and results[0].fields:
            top_result_text = str(results[0].fields.get("text", ""))[:100]
        print_query_result(query, result_ids, hits, top_result_text)

    print(f"Corpus hit rate: {passed}/{len(corpus.queries)}")
    return CorpusResult(name=corpus.name, passed=passed, total=len(corpus.queries))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run retrieval evaluation with JSON corpora and embedding API."
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=CONFIG_DIR,
        help="Directory containing corpus JSON files",
    )
    parser.add_argument(
        "--pattern",
        default="*.json",
        help="Glob pattern for dataset files inside --config-dir",
    )
    parser.add_argument(
        "--default-topk",
        type=int,
        default=3,
        help="Default top-k when a query item does not provide topk",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for embedding API requests",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    load_dotenv()
    base_url = require_env("AI_BASE_URL")
    api_key = require_env("AI_API_KEY")
    model = os.getenv("EMBEDDING_MODEL_NAME", "Qwen/Qwen3-Embedding-0.6B").strip()
    if not model:
        raise RuntimeError("`EMBEDDING_MODEL_NAME` cannot be empty")

    corpora = load_corpora(args.config_dir, args.pattern, args.default_topk)
    print(f"Model: {model}")
    print(f"Loaded corpora: {len(corpora)} from {args.config_dir}")

    results = [
        run_corpus(
            corpus,
            base_url=base_url,
            api_key=api_key,
            model=model,
            batch_size=args.batch_size,
        )
        for corpus in corpora
    ]

    total_queries = sum(result.total for result in results)
    total_passed = sum(result.passed for result in results)
    print("\n=== Overall Summary ===")
    for result in results:
        print(f"{result.name}: {result.passed}/{result.total}")
    print(f"Total hit rate: {total_passed}/{total_queries}")


if __name__ == "__main__":
    main()
