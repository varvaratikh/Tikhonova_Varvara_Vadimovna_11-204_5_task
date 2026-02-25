from __future__ import annotations

import argparse
import inspect
import math
import pickle
import re
import sys
import time
from collections import Counter, defaultdict, namedtuple
from pathlib import Path
from typing import Any


TOKEN_RE = re.compile(r"[A-Za-zА-Яа-яЁё]+(?:-[A-Za-zА-Яа-яЁё]+)?")
ZERO_TFIDF_LITERAL = "0.000000000000"


def resolve_path(path_str: str, base_dir: Path) -> Path:
    path = Path(path_str).expanduser()
    if path.is_absolute():
        return path
    return (base_dir / path).resolve()


def patch_inspect_getargspec() -> None:
    if hasattr(inspect, "getargspec"):
        return

    ArgSpec = namedtuple("ArgSpec", "args varargs keywords defaults")

    def getargspec(func):
        spec = inspect.getfullargspec(func)
        return ArgSpec(spec.args, spec.varargs, spec.varkw, spec.defaults)

    inspect.getargspec = getargspec


def find_and_attach_local_pymorphy2_paths(project_root: Path) -> None:
    parent = project_root.parent
    for site_packages in parent.glob("*/.venv/lib/python*/site-packages"):
        if (site_packages / "pymorphy2").exists():
            sys.path.append(str(site_packages))


def get_morph_analyzer(project_root: Path) -> Any | None:
    patch_inspect_getargspec()

    try:
        import pymorphy3

        return pymorphy3.MorphAnalyzer()
    except Exception:
        pass

    try:
        import pymorphy2

        return pymorphy2.MorphAnalyzer()
    except Exception:
        pass

    find_and_attach_local_pymorphy2_paths(project_root)

    try:
        import pymorphy2

        return pymorphy2.MorphAnalyzer()
    except Exception:
        return None


def normalize_term(term: str, morph: Any | None, lemma_cache: dict[str, str]) -> str:
    token = term.lower()
    cached = lemma_cache.get(token)
    if cached is not None:
        return cached

    lemma = token
    if morph is not None:
        try:
            lemma = morph.parse(token)[0].normal_form.lower()
        except Exception:
            lemma = token

    lemma_cache[token] = lemma
    return lemma


def tokenize_query(query: str) -> list[str]:
    return [match.group(0).lower() for match in TOKEN_RE.finditer(query)]


def load_doc_url_map(index_path: Path) -> dict[str, str]:
    doc_urls: dict[str, str] = {}
    if not index_path.exists():
        return doc_urls

    for line in index_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        stripped = line.strip()
        if not stripped:
            continue

        parts = stripped.split(maxsplit=1)
        if len(parts) < 2:
            continue
        doc_urls[parts[0]] = parts[1].strip()

    return doc_urls


def load_inverted_index(index_path: Path) -> dict[str, tuple[str, ...]]:
    inverted_index: dict[str, tuple[str, ...]] = {}
    if not index_path.exists():
        return inverted_index

    for line in index_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        lemma = parts[0]
        docs = tuple(parts[1:]) if len(parts) > 1 else ()
        inverted_index[lemma] = docs

    return inverted_index


def build_vector_index(
    tfidf_dir: Path,
) -> tuple[dict[str, list[tuple[str, float]]], dict[str, float], dict[str, float], list[str]]:
    if not tfidf_dir.exists():
        raise FileNotFoundError(f"Не найдена директория TF-IDF: {tfidf_dir}")

    doc_files = sorted(tfidf_dir.glob("*.txt"))
    if not doc_files:
        raise RuntimeError(f"В директории нет файлов *.txt: {tfidf_dir}")

    postings: dict[str, list[tuple[str, float]]] = defaultdict(list)
    idf_values: dict[str, float] = {}
    doc_norm_squares: defaultdict[str, float] = defaultdict(float)
    doc_ids: list[str] = []

    for doc_path in doc_files:
        doc_id = doc_path.stem
        doc_ids.append(doc_id)

        with doc_path.open("r", encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                parts = line.split()
                if len(parts) != 3:
                    continue

                term, idf_str, tfidf_str = parts

                if term not in idf_values:
                    try:
                        idf_values[term] = float(idf_str)
                    except ValueError:
                        continue

                if tfidf_str == ZERO_TFIDF_LITERAL:
                    continue

                try:
                    weight = float(tfidf_str)
                except ValueError:
                    continue

                if weight == 0.0:
                    continue

                postings[term].append((doc_id, weight))
                doc_norm_squares[doc_id] += weight * weight

    doc_norms = {
        doc_id: math.sqrt(doc_norm_squares.get(doc_id, 0.0))
        for doc_id in doc_ids
    }
    return dict(postings), idf_values, doc_norms, doc_ids


def load_or_build_vector_index(
    tfidf_dir: Path,
    cache_path: Path | None,
    rebuild_cache: bool,
) -> tuple[dict[str, list[tuple[str, float]]], dict[str, float], dict[str, float], list[str], bool]:
    if cache_path is not None and cache_path.exists() and not rebuild_cache:
        try:
            with cache_path.open("rb") as handle:
                data = pickle.load(handle)

            postings = data["postings"]
            idf_values = data["idf_values"]
            doc_norms = data["doc_norms"]
            doc_ids = data["doc_ids"]
            return postings, idf_values, doc_norms, doc_ids, True
        except Exception:
            pass

    postings, idf_values, doc_norms, doc_ids = build_vector_index(tfidf_dir)

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "postings": postings,
            "idf_values": idf_values,
            "doc_norms": doc_norms,
            "doc_ids": doc_ids,
        }
        with cache_path.open("wb") as handle:
            pickle.dump(data, handle, protocol=pickle.HIGHEST_PROTOCOL)

    return postings, idf_values, doc_norms, doc_ids, False


def collect_candidate_docs(
    query_terms: set[str],
    boolean_index: dict[str, tuple[str, ...]],
    vector_postings: dict[str, list[tuple[str, float]]],
) -> tuple[set[str], str]:
    from_boolean: set[str] = set()

    for term in query_terms:
        from_boolean.update(boolean_index.get(term, ()))

    if from_boolean:
        return from_boolean, "boolean-index"

    from_vector: set[str] = set()
    for term in query_terms:
        for doc_id, _ in vector_postings.get(term, ()):
            from_vector.add(doc_id)

    return from_vector, "vector-index"


def build_query_vector(
    query: str,
    morph: Any | None,
    lemma_cache: dict[str, str],
    idf_values: dict[str, float],
    use_lemmatization: bool,
) -> tuple[list[str], list[str], dict[str, float], float]:
    tokens = tokenize_query(query)
    if use_lemmatization:
        normalized = [normalize_term(token, morph, lemma_cache) for token in tokens]
    else:
        normalized = tokens

    known_terms = [term for term in normalized if term in idf_values]
    if not known_terms:
        return tokens, normalized, {}, 0.0

    counts = Counter(known_terms)
    total = sum(counts.values())
    query_weights: dict[str, float] = {}

    for term, count in counts.items():
        tf = count / total
        query_weights[term] = tf * idf_values[term]

    query_norm = math.sqrt(sum(weight * weight for weight in query_weights.values()))
    return tokens, normalized, query_weights, query_norm


def cosine_search(
    query_weights: dict[str, float],
    query_norm: float,
    postings: dict[str, list[tuple[str, float]]],
    doc_norms: dict[str, float],
    candidate_docs: set[str],
    top_k: int,
    min_score: float,
) -> list[tuple[str, float]]:
    if query_norm == 0.0 or not query_weights or not candidate_docs:
        return []

    dot_products: defaultdict[str, float] = defaultdict(float)

    for term, query_weight in query_weights.items():
        for doc_id, doc_weight in postings.get(term, ()):
            if doc_id not in candidate_docs:
                continue
            dot_products[doc_id] += query_weight * doc_weight

    results: list[tuple[str, float]] = []
    for doc_id, dot in dot_products.items():
        doc_norm = doc_norms.get(doc_id, 0.0)
        if doc_norm <= 0.0:
            continue
        score = dot / (query_norm * doc_norm)
        if score >= min_score:
            results.append((doc_id, score))

    results.sort(key=lambda item: (-item[1], item[0]))
    return results[:top_k]


def print_results(
    query: str,
    tokens: list[str],
    normalized: list[str],
    query_weights: dict[str, float],
    results: list[tuple[str, float]],
    doc_urls: dict[str, str],
    candidate_source: str,
    use_lemmatization: bool,
) -> None:
    print(f"\nЗапрос: {query}")
    print("Токены:", " ".join(tokens) if tokens else "-")
    if use_lemmatization:
        print("Леммы:", " ".join(normalized) if normalized else "-")
    print(
        "Термы в векторе запроса:",
        " ".join(sorted(query_weights)) if query_weights else "-",
    )
    print(f"Кандидаты взяты из: {candidate_source}")

    if not results:
        print("Совпадений с ненулевой косинусной близостью не найдено.")
        return

    print(f"Найдено документов: {len(results)}")
    for rank, (doc_id, score) in enumerate(results, start=1):
        url = doc_urls.get(doc_id, "URL не найден")
        print(f"{rank:>2}. {doc_id} | score={score:.6f} | {url}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Векторный поиск (cosine similarity) по TF-IDF-индексу.",
    )
    parser.add_argument(
        "--tfidf-dir",
        default="./lemmas_tfidf",
        help="Директория с файлами TF-IDF по документам",
    )
    parser.add_argument(
        "--inverted-index-file",
        default="./inverted_index.txt",
        help="Файл инвертированного индекса для отбора кандидатов.",
    )
    parser.add_argument(
        "--doc-index-file",
        default="./index.txt",
        help="Файл соответствия doc_id -> URL",
    )
    parser.add_argument(
        "--cache-file",
        default=".cache/vector_index.pkl",
        help="Файл кеша векторного индекса (pickle).",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Не использовать кеш индекса.",
    )
    parser.add_argument(
        "--rebuild-cache",
        action="store_true",
        help="Игнорировать существующий кеш и пересобрать индекс.",
    )
    parser.add_argument(
        "--query",
        default=None,
        help="Строка запроса. Если не указана, включается интерактивный режим.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Сколько документов вернуть.",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=0.0,
        help="Минимальный порог cosine similarity.",
    )
    parser.add_argument(
        "--no-lemmatize",
        action="store_true",
        help="Отключить лемматизацию запроса.",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    tfidf_dir = resolve_path(args.tfidf_dir, project_root)
    inverted_index_path = resolve_path(args.inverted_index_file, project_root)
    doc_index_path = resolve_path(args.doc_index_file, project_root)

    cache_path: Path | None = None
    if not args.no_cache:
        cache_path = resolve_path(args.cache_file, project_root)

    started = time.perf_counter()
    postings, idf_values, doc_norms, doc_ids, loaded_from_cache = load_or_build_vector_index(
        tfidf_dir=tfidf_dir,
        cache_path=cache_path,
        rebuild_cache=args.rebuild_cache,
    )
    duration = time.perf_counter() - started

    boolean_index = load_inverted_index(inverted_index_path)
    doc_urls = load_doc_url_map(doc_index_path)

    print(f"Документов в векторном индексе: {len(doc_ids)}")
    print(f"Термов в словаре TF-IDF: {len(idf_values)}")
    print(f"Постингов (терм -> doc,weight): {sum(len(v) for v in postings.values())}")
    print(f"Загрузка boolean-индекса: {len(boolean_index)} лемм")
    print(
        f"Индекс {'загружен из кеша' if loaded_from_cache else 'построен из TF-IDF файлов'} "
        f"за {duration:.2f} сек."
    )

    use_lemmatization = not args.no_lemmatize
    morph = None if args.no_lemmatize else get_morph_analyzer(project_root)
    lemma_cache: dict[str, str] = {}
    if use_lemmatization and morph is None:
        print("Внимание: pymorphy не найден, используется поиск без морфоанализа.")
        use_lemmatization = False

    def run_single_query(query: str) -> None:
        tokens, normalized, query_weights, query_norm = build_query_vector(
            query=query,
            morph=morph,
            lemma_cache=lemma_cache,
            idf_values=idf_values,
            use_lemmatization=use_lemmatization,
        )

        if not tokens:
            print("\nПустой запрос: не найдено ни одного токена.")
            return

        if not query_weights or query_norm == 0.0:
            print_results(
                query=query,
                tokens=tokens,
                normalized=normalized,
                query_weights=query_weights,
                results=[],
                doc_urls=doc_urls,
                candidate_source="n/a",
                use_lemmatization=use_lemmatization,
            )
            return

        candidate_docs, candidate_source = collect_candidate_docs(
            query_terms=set(query_weights),
            boolean_index=boolean_index,
            vector_postings=postings,
        )
        results = cosine_search(
            query_weights=query_weights,
            query_norm=query_norm,
            postings=postings,
            doc_norms=doc_norms,
            candidate_docs=candidate_docs,
            top_k=max(1, args.top_k),
            min_score=max(0.0, args.min_score),
        )
        print_results(
            query=query,
            tokens=tokens,
            normalized=normalized,
            query_weights=query_weights,
            results=results,
            doc_urls=doc_urls,
            candidate_source=candidate_source,
            use_lemmatization=use_lemmatization,
        )

    if args.query is not None:
        run_single_query(args.query.strip())
        return

    while True:
        user_query = input("\nВведите запрос (Enter для выхода): ").strip()
        if not user_query:
            break
        run_single_query(user_query)


if __name__ == "__main__":
    main()
