from __future__ import annotations

import argparse
import html
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from vector_search import (
    build_query_vector,
    collect_candidate_docs,
    cosine_search,
    get_morph_analyzer,
    load_doc_url_map,
    load_inverted_index,
    load_or_build_vector_index,
    resolve_path,
)


TOP_K_RESULTS = 10
MIN_SCORE = 0.0


@dataclass(frozen=True)
class SearchHit:
    rank: int
    doc_id: str
    score: float
    url: str


@dataclass(frozen=True)
class SearchResponse:
    query: str
    tokens: list[str]
    normalized: list[str]
    candidate_source: str
    warning: str | None
    hits: list[SearchHit]


class VectorSearchWebService:
    def __init__(
        self,
        project_root: Path,
        tfidf_dir: Path,
        inverted_index_path: Path,
        doc_index_path: Path,
        cache_path: Path | None,
        rebuild_cache: bool,
        no_lemmatize: bool,
    ) -> None:
        started = time.perf_counter()
        self.postings, self.idf_values, self.doc_norms, self.doc_ids, loaded_from_cache = (
            load_or_build_vector_index(
                tfidf_dir=tfidf_dir,
                cache_path=cache_path,
                rebuild_cache=rebuild_cache,
            )
        )
        self.index_load_time = time.perf_counter() - started
        self.loaded_from_cache = loaded_from_cache

        self.boolean_index = load_inverted_index(inverted_index_path)
        self.doc_urls = load_doc_url_map(doc_index_path)

        self.use_lemmatization = not no_lemmatize
        self.morph = None if no_lemmatize else get_morph_analyzer(project_root)
        self.lemma_cache: dict[str, str] = {}
        if self.use_lemmatization and self.morph is None:
            self.use_lemmatization = False

    def search(self, query: str) -> SearchResponse:
        user_query = query.strip()
        if not user_query:
            return SearchResponse(
                query=query,
                tokens=[],
                normalized=[],
                candidate_source="n/a",
                warning="Пустой запрос.",
                hits=[],
            )

        tokens, normalized, query_weights, query_norm = build_query_vector(
            query=user_query,
            morph=self.morph,
            lemma_cache=self.lemma_cache,
            idf_values=self.idf_values,
            use_lemmatization=self.use_lemmatization,
        )
        if not tokens:
            return SearchResponse(
                query=query,
                tokens=[],
                normalized=[],
                candidate_source="n/a",
                warning="В запросе не найдено слов для поиска.",
                hits=[],
            )

        if not query_weights or query_norm == 0.0:
            return SearchResponse(
                query=query,
                tokens=tokens,
                normalized=normalized,
                candidate_source="n/a",
                warning="Слова запроса отсутствуют в словаре индекса.",
                hits=[],
            )

        candidate_docs, candidate_source = collect_candidate_docs(
            query_terms=set(query_weights),
            boolean_index=self.boolean_index,
            vector_postings=self.postings,
        )
        ranked_docs = cosine_search(
            query_weights=query_weights,
            query_norm=query_norm,
            postings=self.postings,
            doc_norms=self.doc_norms,
            candidate_docs=candidate_docs,
            top_k=TOP_K_RESULTS,
            min_score=MIN_SCORE,
        )
        hits = [
            SearchHit(
                rank=index + 1,
                doc_id=doc_id,
                score=score,
                url=self.doc_urls.get(doc_id, "URL не найден"),
            )
            for index, (doc_id, score) in enumerate(ranked_docs)
        ]
        return SearchResponse(
            query=query,
            tokens=tokens,
            normalized=normalized,
            candidate_source=candidate_source,
            warning=None if hits else "Релевантные документы не найдены.",
            hits=hits,
        )


def safe_link(url: str) -> str:
    escaped = html.escape(url, quote=True)
    if url.startswith("http://") or url.startswith("https://"):
        return (
            f'<a href="{escaped}" target="_blank" rel="noopener noreferrer">{escaped}</a>'
        )
    return escaped


def render_page(service: VectorSearchWebService, query: str, result: SearchResponse | None) -> str:
    stats = (
        f"Документов: {len(service.doc_ids)} | "
        f"Термов: {len(service.idf_values)} | "
        f"Индекс: {'из кеша' if service.loaded_from_cache else 'из TF-IDF файлов'} "
        f"за {service.index_load_time:.2f} c"
    )

    details_html = ""
    table_html = ""
    warning_html = ""
    query_html = ""

    if result is not None:
        tokens = " ".join(result.tokens) if result.tokens else "-"
        lemmas = (
            " ".join(result.normalized)
            if service.use_lemmatization and result.normalized
            else "-"
        )
        source_label = {
            "boolean-index": "inverted_index.txt",
            "vector-index": "TF-IDF postings",
            "n/a": "-",
        }.get(result.candidate_source, result.candidate_source)
        query_html = (
            f'<p class="query-line">Запрос: '
            f'<span>{html.escape(result.query.strip() or query.strip())}</span></p>'
        )
        details_html = (
            '<section class="meta-grid">'
            f'<article class="meta-card"><p class="meta-label">Токены</p><p class="meta-value">'
            f"{html.escape(tokens)}</p></article>"
            f'<article class="meta-card"><p class="meta-label">Леммы</p><p class="meta-value">'
            f"{html.escape(lemmas)}</p></article>"
            f'<article class="meta-card"><p class="meta-label">Источник кандидатов</p><p class="meta-value">'
            f"{html.escape(source_label)}</p></article>"
            f'<article class="meta-card"><p class="meta-label">Режим выдачи</p><p class="meta-value">'
            f"Ранжированный топ-{TOP_K_RESULTS}</p></article>"
            "</section>"
        )

        if result.warning:
            warning_html = f'<p class="warning-banner">{html.escape(result.warning)}</p>'

        if result.hits:
            rows = []
            for hit in result.hits:
                rows.append(
                    "<tr class='result-row'>"
                    f"<td class='rank-cell'>{hit.rank}</td>"
                    f"<td><code>{html.escape(hit.doc_id)}</code></td>"
                    f"<td class='score-cell'>{hit.score:.6f}</td>"
                    f"<td class='url-cell'>{safe_link(hit.url)}</td>"
                    "</tr>"
                )
            table_html = (
                '<section class="results-block">'
                f'<h2 class="results-title">Найдено документов: {len(result.hits)}</h2>'
                '<div class="table-wrap">'
                "<table>"
                "<thead><tr><th>Позиция</th><th>Doc ID</th><th>Score</th><th>URL</th></tr></thead>"
                f"<tbody>{''.join(rows)}</tbody>"
                "</table>"
                "</div>"
                "</section>"
            )

    return f"""<!DOCTYPE html>
<html lang="ru">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Vector Search</title>
  <style>
    :root {{
      --bg-a: #dff1ff;
      --bg-b: #fff5dd;
      --bg-c: #eafbe0;
      --ink: #1a2a3d;
      --muted: #50627d;
      --line: #d6dee8;
      --paper: #ffffff;
      --accent-a: #1453d2;
      --accent-b: #f87a3c;
      --chip: #edf4ff;
      --warning-bg: #ffe8dc;
      --warning-text: #8a2f00;
    }}
    * {{
      box-sizing: border-box;
    }}
    body {{
      margin: 0;
      font-family: "Space Grotesk", "Trebuchet MS", "Segoe UI", sans-serif;
      color: var(--ink);
      background: linear-gradient(135deg, var(--bg-a) 0%, var(--bg-b) 52%, var(--bg-c) 100%);
      min-height: 100vh;
    }}
    .bg-orb {{
      position: fixed;
      z-index: 0;
      border-radius: 50%;
      filter: blur(1px);
      opacity: 0.45;
      pointer-events: none;
    }}
    .orb-left {{
      width: 260px;
      height: 260px;
      background: #b8d6ff;
      top: -80px;
      left: -70px;
    }}
    .orb-right {{
      width: 340px;
      height: 340px;
      background: #ffe1b2;
      bottom: -120px;
      right: -110px;
    }}
    .page {{
      position: relative;
      z-index: 1;
      max-width: 1120px;
      margin: 0 auto;
      padding: 24px 18px 48px;
    }}
    .hero {{
      background: var(--paper);
      border: 1px solid var(--line);
      border-radius: 22px;
      padding: 24px 24px 20px;
      box-shadow: 0 18px 48px rgba(22, 45, 86, 0.11);
      animation: rise 420ms ease-out;
    }}
    h1 {{
      margin: 0;
      font-size: clamp(28px, 4vw, 44px);
      letter-spacing: 0.02em;
      line-height: 1;
    }}
    .subtitle {{
      margin: 10px 0 14px;
      color: var(--muted);
      font-size: 15px;
      max-width: 760px;
    }}
    .stats-chip {{
      display: inline-flex;
      align-items: center;
      border: 1px solid #c8d8ee;
      background: var(--chip);
      border-radius: 999px;
      padding: 8px 12px;
      color: var(--muted);
      font-size: 13px;
      margin-bottom: 16px;
      line-height: 1.3;
    }}
    .search-shell {{
      display: flex;
      gap: 12px;
      flex-wrap: wrap;
      background: #fffdf9;
      border: 2px solid #dce6f5;
      border-radius: 14px;
      padding: 10px;
    }}
    input[type="text"] {{
      flex: 1;
      min-width: 240px;
      border: 0;
      border-radius: 10px;
      background: #ffffff;
      padding: 13px 14px;
      font-size: 16px;
      color: var(--ink);
      outline: none;
    }}
    input[type="text"]::placeholder {{
      color: #8392a8;
    }}
    input[type="text"]:focus {{
      box-shadow: inset 0 0 0 2px #a8c6ff;
    }}
    button {{
      border: 0;
      border-radius: 11px;
      background: linear-gradient(120deg, var(--accent-a), var(--accent-b));
      color: #fff;
      padding: 12px 18px;
      font-size: 15px;
      font-weight: 700;
      cursor: pointer;
      transition: transform 120ms ease, box-shadow 120ms ease;
    }}
    button:hover {{
      transform: translateY(-1px);
      box-shadow: 0 10px 22px rgba(20, 83, 210, 0.28);
    }}
    .query-line {{
      margin: 14px 0 2px;
      font-size: 15px;
      color: #3d4d65;
    }}
    .query-line span {{
      display: inline-block;
      margin-left: 6px;
      font-weight: 700;
      color: var(--ink);
    }}
    .meta-grid {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 12px;
      margin-top: 14px;
      animation: rise 520ms ease-out;
    }}
    .meta-card {{
      border: 1px solid var(--line);
      background: #fffdfa;
      border-radius: 14px;
      padding: 12px;
    }}
    .meta-label {{
      margin: 0 0 8px;
      color: var(--muted);
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.06em;
    }}
    .meta-value {{
      margin: 0;
      font-size: 14px;
      line-height: 1.45;
      word-break: break-word;
    }}
    .warning-banner {{
      margin: 14px 0 2px;
      border: 1px solid #ffc7a8;
      background: var(--warning-bg);
      color: var(--warning-text);
      border-radius: 12px;
      padding: 10px 12px;
      font-size: 14px;
      font-weight: 700;
    }}
    .results-block {{
      margin-top: 16px;
      animation: rise 680ms ease-out;
    }}
    .results-title {{
      margin: 0 0 10px;
      font-size: 20px;
    }}
    .table-wrap {{
      border: 1px solid var(--line);
      border-radius: 14px;
      overflow: auto;
      background: #ffffff;
    }}
    table {{
      width: 100%;
      border-collapse: separate;
      border-spacing: 0;
      min-width: 640px;
      font-size: 14px;
    }}
    th, td {{
      padding: 11px 12px;
      text-align: left;
      vertical-align: top;
      border-bottom: 1px solid #e8edf4;
    }}
    th {{
      background: #eff5ff;
      color: #2d3b52;
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      position: sticky;
      top: 0;
      z-index: 1;
    }}
    tbody tr:last-child td {{
      border-bottom: 0;
    }}
    .result-row:hover td {{
      background: #fafcff;
    }}
    .rank-cell {{
      font-weight: 700;
      color: #214a87;
      width: 88px;
    }}
    .score-cell {{
      font-variant-numeric: tabular-nums;
      font-weight: 700;
      color: #153f7c;
      width: 150px;
    }}
    .url-cell {{
      word-break: break-word;
    }}
    code {{
      background: #f1f6ff;
      border: 1px solid #d6e4fb;
      border-radius: 8px;
      padding: 2px 7px;
      font-family: "JetBrains Mono", "Fira Code", "Consolas", monospace;
      font-size: 13px;
    }}
    a {{
      color: #0f57bc;
      text-decoration: none;
    }}
    a:hover {{
      text-decoration: underline;
    }}
    @keyframes rise {{
      from {{
        opacity: 0;
        transform: translateY(10px);
      }}
      to {{
        opacity: 1;
        transform: translateY(0);
      }}
    }}
    @media (max-width: 860px) {{
      .meta-grid {{
        grid-template-columns: 1fr;
      }}
      .hero {{
        padding: 20px 16px;
        border-radius: 16px;
      }}
      .search-shell {{
        padding: 8px;
      }}
      button {{
        width: 100%;
      }}
      input[type="text"] {{
        min-width: 100%;
      }}
      .stats-chip {{
        border-radius: 12px;
      }}
    }}
  </style>
</head>
<body>
  <div class="bg-orb orb-left"></div>
  <div class="bg-orb orb-right"></div>
  <main class="page">
    <section class="hero">
      <h1>Vector Search</h1>
      <p class="subtitle">WEB-интерфейс с ранжированием по cosine similarity и выводом топ-10 результатов по запросу.</p>
      <p class="stats-chip">{html.escape(stats)}</p>
      <form class="search-shell" method="post" action="/search">
        <input type="text" name="query" placeholder="Например: москва история культура" value="{html.escape(query)}">
        <button type="submit">Найти</button>
      </form>
      {query_html}
      {warning_html}
      {details_html}
      {table_html}
    </section>
  </main>
</body>
</html>"""


def make_handler(service: VectorSearchWebService):
    class SearchHandler(BaseHTTPRequestHandler):
        def _send_html(self, body: str, status: int = 200) -> None:
            payload = body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path != "/":
                self._send_html("<h1>404 Not Found</h1>", status=404)
                return
            self._send_html(render_page(service, query="", result=None))

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            if path != "/search":
                self._send_html("<h1>404 Not Found</h1>", status=404)
                return

            content_length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(content_length).decode("utf-8", errors="ignore")
            query = parse_qs(body).get("query", [""])[0]
            result = service.search(query)
            self._send_html(render_page(service, query=query, result=result))

        def log_message(self, format: str, *args) -> None:
            return

    return SearchHandler


def main() -> None:
    parser = argparse.ArgumentParser(
        description="WEB-интерфейс для векторного поиска по построенному индексу.",
    )
    parser.add_argument(
        "--tfidf-dir",
        default="./lemmas_tfidf",
        help="Директория с файлами TF-IDF по документам.",
    )
    parser.add_argument(
        "--inverted-index-file",
        default="./inverted_index.txt",
        help="Файл инвертированного индекса по леммам.",
    )
    parser.add_argument(
        "--doc-index-file",
        default="./index.txt",
        help="Файл соответствия doc_id -> URL.",
    )
    parser.add_argument(
        "--cache-file",
        default=".cache/vector_index.pkl",
        help="Файл кеша векторного индекса.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Отключить кеширование индекса.",
    )
    parser.add_argument(
        "--rebuild-cache",
        action="store_true",
        help="Пересобрать кеш индекса.",
    )
    parser.add_argument(
        "--no-lemmatize",
        action="store_true",
        help="Отключить лемматизацию запроса.",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Хост для запуска web-сервера.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Порт для запуска web-сервера.",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    tfidf_dir = resolve_path(args.tfidf_dir, project_root)
    inverted_index_path = resolve_path(args.inverted_index_file, project_root)
    doc_index_path = resolve_path(args.doc_index_file, project_root)
    cache_path = None if args.no_cache else resolve_path(args.cache_file, project_root)

    service = VectorSearchWebService(
        project_root=project_root,
        tfidf_dir=tfidf_dir,
        inverted_index_path=inverted_index_path,
        doc_index_path=doc_index_path,
        cache_path=cache_path,
        rebuild_cache=args.rebuild_cache,
        no_lemmatize=args.no_lemmatize,
    )

    server = ThreadingHTTPServer((args.host, args.port), make_handler(service))
    print(f"Сервер запущен: http://{args.host}:{args.port}")
    print(f"Документов: {len(service.doc_ids)}")
    print(f"Термов в словаре: {len(service.idf_values)}")
    if service.use_lemmatization:
        print("Лемматизация запроса: включена")
    else:
        print("Лемматизация запроса: выключена")
    print(f"Вывод результатов: топ-{TOP_K_RESULTS}")
    server.serve_forever()


if __name__ == "__main__":
    main()
