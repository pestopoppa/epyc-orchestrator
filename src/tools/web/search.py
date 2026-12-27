#!/usr/bin/env python3
"""Web search tool for knowledge retrieval.

Provides web search functionality with:
- SearXNG as primary backend (self-hosted JSON API, no scraping)
- DuckDuckGo/Brave as fallback (HTML scraping, used when SearXNG unavailable)
- Source registry filtering for trusted results
- Result summarization
"""

from __future__ import annotations

import html
import itertools
import json
import logging
import os
import re
from typing import Any
from urllib.parse import quote, quote_plus, urlencode, urlsplit

import threading
import time
import urllib.request

from src.tool_registry import Tool, ToolCategory, ToolRegistry
from src.tools.base import safe_execute
from src.tools.web.trajectory_capture import CAPTURE_PATH_ENV, capture_search, searxng_result

logger = logging.getLogger(__name__)

# Feature flag: use SearXNG as default search backend (SX-6)
_SEARXNG_DEFAULT = os.environ.get("ORCHESTRATOR_SEARXNG_DEFAULT", "1") == "1"
_SEARXNG_URL = os.environ.get("SEARXNG_URL", "http://localhost:8888")
_DEFAULT_SEARXNG_ENGINES = "google cse,yandex"
_BLOCKED_SEARCH_DOMAINS = frozenset({
    "pornhub.com", "xvideos.com", "xnxx.com", "xhamster.com", "redtube.com",
    "youporn.com", "chaturbate.com", "onlyfans.com", "bloxfruitsvalues.gg",
    "wowhead.com", "tube8.com", "spankbang.com", "rule34.xxx",
})


def searxng_query_params(query: str) -> dict[str, str | int]:
    configured = os.environ.get("SEARXNG_ENGINES", _DEFAULT_SEARXNG_ENGINES)
    engines = [name for name in (entry.strip() for entry in configured.split(","))
               if name and name.casefold() != "bing"]
    return {
        "q": query,
        "format": "json",
        "engines": ",".join(engines) or _DEFAULT_SEARXNG_ENGINES,
        "safesearch": 1,
    }


def is_clean_searxng_result(item: dict[str, Any]) -> bool:
    if item.get("engine") == "bing" or set(item.get("engines") or []) <= {"bing"}:
        return False
    try:
        host = (urlsplit(item.get("url") or "").hostname or "").rstrip(".")
    except ValueError:
        return False
    return bool(host) and not any(
        host == domain or host.endswith("." + domain) for domain in _BLOCKED_SEARCH_DOMAINS
    )


_QUERY_STOPWORDS = {
    "about",
    "after",
    "and",
    "are",
    "current",
    "for",
    "from",
    "how",
    "latest",
    "new",
    "news",
    "notes",
    "now",
    "of",
    "on",
    "or",
    "release",
    "the",
    "to",
    "what",
    "when",
    "where",
    "with",
}

# Rate limiter: minimum seconds between DDG requests to avoid bot detection
_DDG_MIN_INTERVAL = 2.0
_ddg_last_request: float = 0.0
_ddg_lock = threading.Lock()


def _search_duckduckgo(
    query: str,
    max_results: int = 5,
) -> list[dict[str, str]]:
    """Search DuckDuckGo and return results.

    Uses the DuckDuckGo HTML interface (no API key required).
    Rate-limited to avoid bot detection.

    Args:
        query: Search query.
        max_results: Maximum number of results.

    Returns:
        List of result dicts with title, url, snippet.
    """
    import subprocess

    # Rate limit: wait if we've searched recently
    global _ddg_last_request
    with _ddg_lock:
        elapsed = time.time() - _ddg_last_request
        if elapsed < _DDG_MIN_INTERVAL:
            time.sleep(_DDG_MIN_INTERVAL - elapsed)
        _ddg_last_request = time.time()

    encoded_query = quote_plus(query)

    # Try multiple search engines with fallback
    engines = [
        ("ddg", f"https://html.duckduckgo.com/html/?q={encoded_query}"),
        ("brave", f"https://search.brave.com/search?q={encoded_query}&source=web"),
    ]

    html = None
    engine_used = None
    for engine_name, url in engines:
        try:
            result = subprocess.run(
                [
                    "curl", "-s", "-L", "--max-time", "15", "--compressed",
                    "-H", "User-Agent: Mozilla/5.0 (X11; Linux x86_64; rv:128.0) Gecko/20100101 Firefox/128.0",
                    "-H", "Accept: text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                    "-H", "Accept-Language: en-US,en;q=0.5",
                    url,
                ],
                capture_output=True,
                timeout=20,
            )
            fetched = result.stdout.decode("utf-8", errors="replace")
            if result.returncode != 0 and not fetched.strip():
                continue  # try next engine (only skip if no output at all)
            # Check if we got real results (not a bot challenge page)
            if "result__a" in fetched or "snippet" in fetched:
                html = fetched
                engine_used = engine_name
                break
        except (subprocess.TimeoutExpired, FileNotFoundError):
            continue

    if html is None:
        raise Exception("All search engines failed or rate-limited")

    # Parse results from HTML — engine-specific parsers
    from urllib.parse import unquote
    results = []

    if engine_used == "ddg":
        result_blocks = re.split(r'<div[^>]*class="[^"]*web-result[^"]*"', html)
        for block in result_blocks[1:]:
            if len(results) >= max_results:
                break
            link_match = re.search(
                r'<a[^>]*class="result__a"[^>]*href="([^"]*)"[^>]*>(.*?)</a>',
                block, re.DOTALL,
            )
            if not link_match:
                continue
            raw_url = link_match.group(1)
            title = re.sub(r'<[^>]+>', '', link_match.group(2)).strip()
            snippet_match = re.search(
                r'class="result__snippet"[^>]*>(.*?)</(?:a|span|div)',
                block, re.DOTALL,
            )
            snippet = re.sub(r'<[^>]+>', '', snippet_match.group(1)).strip() if snippet_match else ""
            if "uddg=" in raw_url:
                uddg_match = re.search(r"uddg=([^&]+)", raw_url)
                if uddg_match:
                    raw_url = unquote(uddg_match.group(1))
            elif raw_url.startswith("//"):
                raw_url = "https:" + raw_url
            if raw_url and title:
                results.append({"title": title, "url": raw_url, "snippet": snippet})

    elif engine_used == "brave":
        # Brave search HTML parser
        result_blocks = re.split(r'<div[^>]*class="snippet[^"]*"', html)
        for block in result_blocks[1:]:
            if len(results) >= max_results:
                break
            link_match = re.search(r'<a[^>]*href="(https?://[^"]+)"[^>]*>(.*?)</a>', block, re.DOTALL)
            if not link_match:
                continue
            raw_url = link_match.group(1)
            title = re.sub(r'<[^>]+>', '', link_match.group(2)).strip()
            snippet_match = re.search(r'class="snippet-content[^"]*"[^>]*>(.*?)</p', block, re.DOTALL)
            snippet = re.sub(r'<[^>]+>', '', snippet_match.group(1)).strip() if snippet_match else ""
            if raw_url and title and "brave.com" not in raw_url:
                results.append({"title": title, "url": raw_url, "snippet": snippet})

    logger.debug("Search engine=%s, results=%d", engine_used, len(results))
    return results


def _search_searxng(
    query: str,
    max_results: int = 5,
) -> list[dict[str, Any]]:
    """Search via self-hosted SearXNG JSON API.

    Returns structured results with multi-engine provenance. Requires
    SearXNG container running on _SEARXNG_URL with JSON format enabled.

    Args:
        query: Search query.
        max_results: Maximum number of results.

    Returns:
        List of result dicts with title, url, snippet, score, engines.
    """
    params = searxng_query_params(query)
    url = f"{_SEARXNG_URL}/search?{urlencode(params)}"

    req = urllib.request.Request(url, headers={
        "Accept": "application/json",
    })

    capture_path = os.environ.get(CAPTURE_PATH_ENV)
    results = []
    try:
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            raise Exception(f"SearXNG request failed: {e}")

        # SX-4: Log unresponsive engines for telemetry
        unresponsive = data.get("unresponsive_engines", [])
        if unresponsive:
            engine_names = [
                entry[0] if isinstance(entry, list) else str(entry) for entry in unresponsive
            ]
            logger.info(
                "searxng unresponsive_engines: %s (query=%r)",
                ", ".join(engine_names), query,
            )

        clean_hits = filter(is_clean_searxng_result, data.get("results") or [])
        results = [searxng_result(item) for item in itertools.islice(clean_hits, max(0, max_results))]
        logger.debug(
            "SearXNG search: results=%d, unresponsive=%d, query=%r",
            len(results), len(unresponsive), query,
        )
        return results
    finally:
        if capture_path:
            capture_search(capture_path, query, results)


def _search_wikipedia_api(query: str, max_results: int = 5) -> list[dict[str, str]]:
    """Search Wikipedia's public API, enriching the first two hits if possible."""
    endpoint = "https://en.wikipedia.org/w/api.php"

    def fetch(params: dict[str, Any], timeout: int) -> dict[str, Any]:
        request = urllib.request.Request(
            f"{endpoint}?{urlencode(params)}", headers={"User-Agent": "epyc-orchestrator/1.0"},
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    data = fetch({"action": "query", "list": "search", "srsearch": query,
                  "format": "json", "srlimit": max_results}, 8)
    hits = data.get("query", {}).get("search", [])[:max_results]
    results = []
    for hit in hits:
        title = hit.get("title", "")
        if not title:
            continue
        snippet = html.unescape(re.sub(r"<[^>]+>", "", hit.get("snippet", ""))).strip()
        url = f"https://en.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}"
        results.append({"title": title, "url": url, "snippet": snippet})

    pageids = [str(hit["pageid"]) for hit in hits[:2] if hit.get("pageid") and hit.get("title")]
    if pageids:
        try:
            data = fetch({"action": "query", "prop": "extracts", "exintro": 1,
                          "explaintext": 1, "exchars": 700, "pageids": "|".join(pageids),
                          "format": "json"}, 6)
            pages = data.get("query", {}).get("pages", {})
            intros = {page.get("title"): page.get("extract", "").strip()
                      for page in pages.values()}
            for result in results[:2]:
                intro = intros.get(result["title"], "")
                if len(intro) > len(result["snippet"]):
                    result["snippet"] = intro
        except Exception as exc:
            logger.debug("Wikipedia extract enrichment failed: %s", exc)
    return results


def _query_terms(query: str) -> set[str]:
    """Return non-trivial query terms for coarse search-result sanity checks."""
    terms: set[str] = set()
    for token in re.findall(r"[a-z0-9]+", query.lower()):
        if len(token) < 3 or token in _QUERY_STOPWORDS:
            continue
        terms.add(token)
    return terms


def _result_relevance_score(query_terms: set[str], result: dict[str, Any]) -> int:
    haystack = " ".join(
        str(result.get(key, "")).lower()
        for key in ("title", "url", "snippet")
    )
    return sum(1 for term in query_terms if term in haystack)


def _results_pass_relevance_guard(query: str, results: list[dict[str, Any]]) -> bool:
    """Reject obviously off-topic search result sets so fallback can run.

    SearXNG can return HTTP-200 JSON backed by a degraded single engine while the
    results are unrelated to the query. This guard is intentionally coarse: it
    catches zero/near-zero lexical overlap, then lets downstream fetch/synthesis
    handle normal quality ranking.
    """
    terms = _query_terms(query)
    if not terms:
        return True

    scores = [_result_relevance_score(terms, result) for result in results]
    if len(terms) <= 2:
        return max(scores, default=0) >= 1
    return max(scores, default=0) >= 2 or sum(score >= 1 for score in scores) >= 2


_QUERY_PREAMBLE_RE = re.compile(
    r"^\s*(?:please\s+)?use\s+(?:the\s+)?web\s+search(?:\s+tool)?\s+to\s+"
    r"(?:(?:find|look\s+up|search\s+for|check|determine)\s+)?",
    re.IGNORECASE,
)
_LONG_QUERY_TERMS = 12


def _shape_query(query: str) -> str:
    """Condense a long natural-language prompt into a keyword query (SX-6).

    Strips an instruction preamble ("Use web search to find ...") and, when the
    remainder is still long, keeps only the non-stopword terms. Returns the
    original query when nothing would change.
    """
    shaped = _QUERY_PREAMBLE_RE.sub("", query).strip().rstrip("?.! ")
    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9.\-']*", shaped)
    if len(tokens) > _LONG_QUERY_TERMS:
        kept = [t for t in tokens if t.lower() not in _QUERY_STOPWORDS and len(t) > 2]
        if kept:
            shaped = " ".join(kept)
    return shaped if shaped and shaped != query else query


def _searxng_attempt(search_query: str, max_results: int):
    result = safe_execute(
        _search_searxng,
        search_query,
        max_results=max_results,
        timeout_seconds=15,
    )
    if not result.success:
        logger.warning("SearXNG failed (%s), falling back to DDG", result.error)
        return result, None
    searx_results = result.data or []
    if not searx_results:
        logger.warning("SearXNG returned no results, falling back to DDG")
        return result, None
    if not _results_pass_relevance_guard(search_query, searx_results):
        logger.warning("SearXNG low-relevance result set, falling back to DDG")
        return result, None
    return result, searx_results


def web_search(
    query: str,
    max_results: int = 5,
    domain_filter: str | None = None,
) -> dict[str, Any]:
    """Search the web for information.

    Args:
        query: Search query.
        max_results: Maximum number of results to return.
        domain_filter: Optional domain to filter results (e.g., "docs.python.org").

    Returns:
        Dict with results list and metadata.
    """
    # Add domain filter to query if specified
    search_query = query
    if domain_filter:
        search_query = f"site:{domain_filter} {query}"

    # SX-6: Use SearXNG when enabled, fall back to DDG HTML scraping
    if _SEARXNG_DEFAULT:
        result, searx_results = _searxng_attempt(search_query, max_results)
        if searx_results is None and result.success:
            # SX-6: engines can miss long prompts; retry once with a shaped query.
            shaped = _shape_query(search_query)
            if shaped != search_query:
                logger.info("SearXNG retry with shaped query %r", shaped)
                result, searx_results = _searxng_attempt(shaped, max_results)
        if searx_results:
            return {
                "success": True,
                "results": searx_results,
                "query": query,
                "result_count": len(searx_results),
                "elapsed_ms": result.elapsed_ms,
                "backend": "searxng",
            }
        # SearXNG failed or was low-quality - fall through to DDG as fallback

    result = safe_execute(
        _search_duckduckgo,
        search_query,
        max_results=max_results,
        timeout_seconds=20,
    )

    fallback_results = (result.data or []) if result.success else []
    if not fallback_results or not _results_pass_relevance_guard(search_query, fallback_results):
        result = safe_execute(
            _search_wikipedia_api, search_query, max_results=max_results, timeout_seconds=16,
        )
        fallback_results = (result.data or []) if result.success else []
        backend = "wikipedia_api"
    else:
        backend = "duckduckgo"

    if not fallback_results or not _results_pass_relevance_guard(search_query, fallback_results):
        return {
            "success": False,
            "error": "No relevant search results from configured search backends",
            "query": query,
            "result_count": 0,
            "backend": backend,
            "elapsed_ms": result.elapsed_ms,
        }

    return {
        "success": True,
        "results": fallback_results,
        "query": query,
        "result_count": len(fallback_results),
        "elapsed_ms": result.elapsed_ms,
        "backend": backend,
    }


def register_search_tool(registry: ToolRegistry) -> int:
    """Register the web_search tool.

    Args:
        registry: ToolRegistry to register with.

    Returns:
        Number of tools registered (1).
    """
    tool = Tool(
        name="web_search",
        description="Search the web for information",
        category=ToolCategory.WEB,
        parameters={
            "query": {
                "type": "string",
                "description": "Search query",
                "required": True,
            },
            "max_results": {
                "type": "integer",
                "description": "Maximum number of results (default 5)",
                "required": False,
            },
            "domain_filter": {
                "type": "string",
                "description": "Filter results to specific domain",
                "required": False,
            },
        },
        handler=web_search,
        side_effects=["read_only"],
    )

    registry.register_tool(tool)
    return 1
