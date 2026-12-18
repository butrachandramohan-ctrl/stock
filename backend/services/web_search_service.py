"""Dedicated web search, Google News RSS, and webpage/PDF content retrieval service."""

import io
import logging
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Any, Optional
from urllib.parse import quote_plus

import requests
from bs4 import BeautifulSoup

logger = logging.getLogger("research_pipeline")

USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"


def search_google_news_rss(query: str, max_items: int = 8) -> list[dict[str, Any]]:
    """Retrieve recent news items with real URLs and publication dates via Google News RSS."""
    logger.info("[Stage 1 - Search Query (News RSS)]: %s", query)
    url = f"https://news.google.com/rss/search?q={quote_plus(query)}&hl=en-IN&gl=IN&ceid=IN:en"
    try:
        resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=12)
        if resp.status_code != 200:
            logger.warning("[Stage 2 - News RSS Status]: HTTP %s", resp.status_code)
            return []
        root = ET.fromstring(resp.content)
    except (requests.RequestException, ET.ParseError) as exc:
        logger.warning("[Stage 2 - News RSS Error]: %s", type(exc).__name__)
        return []

    items: list[dict[str, Any]] = []
    for item in root.findall("./channel/item")[:max_items]:
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        pub_date = (item.findtext("pubDate") or "").strip()
        source_el = item.find("source")
        source_name = (source_el.text or "Financial News").strip() if source_el is not None else "Financial News"
        if title and link.startswith("http"):
            items.append(
                {
                    "headline": title,
                    "source_url": link,
                    "published_date": pub_date,
                    "source_name": source_name,
                }
            )
    logger.info("[Stage 2 - News RSS Results Returned]: %d items", len(items))
    return items


def search_duckduckgo(query: str, max_results: int = 6) -> list[dict[str, str]]:
    """Perform a live web search via DuckDuckGo HTML endpoint and return titles + URLs."""
    logger.info("[Stage 1 - Search Query (Web)]: %s", query)
    try:
        resp = requests.post(
            "https://html.duckduckgo.com/html/",
            data={"q": query},
            headers={"User-Agent": USER_AGENT},
            timeout=15,
        )
        if resp.status_code not in (200, 202):
            logger.warning("[Stage 2 - Web Search Status]: HTTP %s", resp.status_code)
            return []
    except requests.RequestException as exc:
        logger.warning("[Stage 2 - Web Search Error]: %s", type(exc).__name__)
        return []

    soup = BeautifulSoup(resp.text, "html.parser")
    results: list[dict[str, str]] = []
    for a in soup.select("a.result__a")[:max_results]:
        href = (a.get("href") or "").strip()
        title = " ".join(a.text.split())
        if href.startswith("http") and title:
            results.append({"title": title, "url": href})

    logger.info("[Stage 2 - Web Search Results Returned]: %d URLs", len(results))
    return results


def fetch_url_content(url: str, max_chars: int = 6000) -> Optional[dict[str, Any]]:
    """Fetch a webpage or PDF URL and extract clean readable text."""
    if not url or not url.startswith("http"):
        return None
    try:
        resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=15)
        if resp.status_code != 200:
            return None
        ctype = (resp.headers.get("content-type") or "").lower()
        retrieved_at = datetime.now(timezone.utc).isoformat()

        if "application/pdf" in ctype or url.lower().endswith(".pdf"):
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(resp.content))
            pages_text = []
            for page in reader.pages[:6]:
                pages_text.append(page.extract_text() or "")
            text = " ".join(" ".join(pages_text).split())[:max_chars]
            logger.info("[Stage 4 - PDF Extracted]: %s (%d chars)", url, len(text))
            return {
                "url": url,
                "title": url.split("/")[-1] or "PDF Document",
                "content_type": "pdf",
                "excerpt": text,
                "retrieved_at": retrieved_at,
            }

        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "noscript", "header", "footer"]):
            tag.decompose()
        title = soup.title.text.strip() if soup.title else url
        text = " ".join(soup.get_text(" ").split())[:max_chars]
        logger.info("[Stage 4 - Webpage Extracted]: %s (%d chars)", url, len(text))
        return {
            "url": url,
            "title": title,
            "content_type": "html",
            "excerpt": text,
            "retrieved_at": retrieved_at,
        }
    except Exception as exc:
        logger.warning("[Stage 4 - Fetch Failed]: %s (%s)", url, type(exc).__name__)
        return None


def retrieve_company_web_evidence(
    company_name: str,
    ticker: str = "",
    bse_code: str = "",
    exchange: str = "",
    industry: str = "",
) -> dict[str, Any]:
    """Run targeted web & news searches and fetch excerpts for the selected company."""
    ident = f"{company_name} {ticker} {bse_code}".strip()
    news_items = search_google_news_rss(f"{company_name} {ticker}".strip(), max_items=6)
    web_results = search_duckduckgo(f"{ident} {exchange} quarterly results financial statements", max_results=6)

    retrieved_urls = [r["url"] for r in web_results] + [n["source_url"] for n in news_items]
    logger.info("[Stage 3 - Source URLs Retrieved]: %d URLs", len(retrieved_urls))

    extracted_pages: list[dict[str, Any]] = []
    for res in web_results[:3]:
        page = fetch_url_content(res["url"], max_chars=3500)
        if page and page.get("excerpt"):
            extracted_pages.append(page)

    return {
        "news_items": news_items,
        "web_results": web_results,
        "extracted_pages": extracted_pages,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
    }
