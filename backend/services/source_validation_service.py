"""Source verification, URL validation, and staleness detection for market intelligence."""

from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlparse


def is_valid_http_url(url: Any) -> bool:
    """Return True if url is a valid http/https URL."""
    if not isinstance(url, str) or not url.strip():
        return False
    parsed = urlparse(url.strip())
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def check_staleness(date_str: Any, stale_after_days: int = 180) -> dict[str, Any]:
    """Evaluate whether a publication/reporting date appears stale relative to today."""
    if not isinstance(date_str, str) or not date_str.strip():
        return {"is_stale": None, "note": "Publication date unavailable"}

    cleaned = date_str.strip()
    for fmt in ("%Y-%m-%d", "%Y-%m", "%d-%m-%Y", "%B %d, %Y", "%b %d, %Y", "%d %b %Y"):
        try:
            dt = datetime.strptime(cleaned, fmt).replace(tzinfo=timezone.utc)
            age_days = (datetime.now(timezone.utc) - dt).days
            return {
                "is_stale": age_days > stale_after_days,
                "age_days": age_days,
                "note": f"Published {age_days} days ago" if age_days >= 0 else "Dated in future/projected",
            }
        except ValueError:
            continue

    return {"is_stale": None, "note": "Unparsed date format"}


def extract_grounding_sources(response: Any) -> tuple[list[dict[str, str]], list[str]]:
    """Extract verified grounding URLs and search queries from a GenAI response."""
    sources: list[dict[str, str]] = []
    queries: list[str] = []

    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return sources, queries

    grounding_meta = getattr(candidates[0], "grounding_metadata", None)
    if not grounding_meta:
        return sources, queries

    web_queries = getattr(grounding_meta, "web_search_queries", None) or []
    queries = [str(q) for q in web_queries if q]

    chunks = getattr(grounding_meta, "grounding_chunks", None) or []
    seen_urls: set[str] = set()
    for chunk in chunks:
        web = getattr(chunk, "web", None)
        if not web:
            continue
        uri = getattr(web, "uri", None) or ""
        title = getattr(web, "title", None) or "Web Source"
        if is_valid_http_url(uri) and uri not in seen_urls:
            seen_urls.add(uri)
            sources.append({"title": str(title), "url": str(uri)})

    return sources, queries


def validate_and_enrich_sources(
    cited_sources: list[dict[str, Any]],
    grounding_sources: list[dict[str, str]],
) -> list[dict[str, Any]]:
    """Cross-check cited sources against grounding URLs and flag unverified/stale entries."""
    grounding_urls = {s["url"] for s in grounding_sources if is_valid_http_url(s.get("url"))}
    grounding_domains = {urlparse(u).netloc.lower() for u in grounding_urls}

    validated: list[dict[str, Any]] = []
    seen_keys: set[str] = set()

    for src in cited_sources or []:
        if not isinstance(src, dict):
            continue
        name = str(src.get("source_name") or src.get("title") or "Unknown Source").strip()
        url = str(src.get("url") or "").strip()
        pub_date = str(src.get("published_date") or src.get("date") or "Unavailable").strip()

        valid_url = is_valid_http_url(url)
        domain = urlparse(url).netloc.lower() if valid_url else ""
        is_grounded = valid_url and (url in grounding_urls or domain in grounding_domains)
        staleness = check_staleness(pub_date)

        key = f"{name}|{url}"
        if key in seen_keys:
            continue
        seen_keys.add(key)

        validated.append(
            {
                "source_name": name,
                "url": url if valid_url else None,
                "published_date": pub_date,
                "verified": bool(is_grounded),
                "verification_status": "verified_via_grounding" if is_grounded else "unverified",
                "is_stale": staleness["is_stale"],
                "staleness_note": staleness["note"],
            }
        )

    # Also include grounding sources not explicitly listed in cited_sources
    existing_urls = {v["url"] for v in validated if v.get("url")}
    for gs in grounding_sources:
        if gs["url"] not in existing_urls:
            validated.append(
                {
                    "source_name": gs["title"],
                    "url": gs["url"],
                    "published_date": "See source page",
                    "verified": True,
                    "verification_status": "verified_via_grounding",
                    "is_stale": None,
                    "staleness_note": "Retrieved via Google Search grounding",
                }
            )

    return validated
