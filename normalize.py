"""
Нормализация parsed_data.json в единый плоский формат.

Преобразует вложенную структуру (сайт → страницы) в плоский список
документов с унифицированной схемой для B2C тур-платформы.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse


ROOT = Path(__file__).parent
INPUT_FILE = ROOT / "parsed_data.json"
OUTPUT_FILE = ROOT / "unified_data.json"

MIN_TEXT_LEN = 80  # минимальная длина текста, чтобы считать документ полезным


def doc_id(url: str) -> str:
    return hashlib.sha1(url.encode("utf-8")).hexdigest()[:16]


def domain_of(url: str) -> str:
    return urlparse(url).netloc.lower().removeprefix("www.")


def detect_language(text: str | None, declared: str | None) -> str:
    """Грубое определение языка: по html lang, либо по доле кириллицы."""
    if declared:
        d = declared.lower()
        if d.startswith("ru"):
            return "ru"
        if d.startswith("ky") or d.startswith("kg"):
            return "ky"
        if d.startswith("en"):
            return "en"
        return d.split("-")[0]
    if not text:
        return "unknown"
    sample = text[:2000]
    letters = [c for c in sample if c.isalpha()]
    if not letters:
        return "unknown"
    cyr = sum(1 for c in letters if "Ѐ" <= c <= "ӿ")
    ratio = cyr / len(letters)
    if ratio > 0.5:
        return "ru"
    if ratio > 0.05:
        return "mixed"
    return "en"


def clean_text(text: str | None) -> str:
    if not text:
        return ""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def word_count(text: str) -> int:
    return len(re.findall(r"\w+", text, flags=re.UNICODE))


def summary_from(text: str, desc: str | None, limit: int = 280) -> str:
    """Берём meta description, если есть; иначе первые предложения text."""
    if desc:
        d = desc.strip()
        if len(d) >= 40:
            return d[:limit]
    if not text:
        return ""
    # первые предложения
    snippet = re.split(r"(?<=[.!?])\s+", text, maxsplit=6)
    out = ""
    for s in snippet:
        if len(out) + len(s) + 1 > limit:
            break
        out = f"{out} {s}".strip()
    return out or text[:limit]


def normalize() -> None:
    with INPUT_FILE.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    seen_urls: set[str] = set()
    documents: list[dict] = []

    stats = {
        "sites_total": len(raw.get("sites", [])),
        "pages_total": 0,
        "pages_with_text": 0,
        "pages_skipped_no_text": 0,
        "pages_skipped_duplicate": 0,
        "pages_skipped_short": 0,
        "pages_with_error": 0,
    }

    for site in raw.get("sites", []):
        source = {
            "name": site["name"],
            "site_url": site["url"],
            "category": site["category"],
            "domain": domain_of(site["url"]),
            "description": site.get("description", ""),
        }

        for page in site.get("pages", []):
            stats["pages_total"] += 1

            if page.get("error") or not page.get("status") or page.get("status") >= 400:
                stats["pages_with_error"] += 1
                continue

            url = page["url"]
            if url in seen_urls:
                stats["pages_skipped_duplicate"] += 1
                continue
            seen_urls.add(url)

            text = clean_text(page.get("text"))
            if not text:
                stats["pages_skipped_no_text"] += 1
                continue
            if len(text) < MIN_TEXT_LEN:
                stats["pages_skipped_short"] += 1
                continue

            stats["pages_with_text"] += 1

            title = (page.get("title") or "").strip() or None
            description = (page.get("description") or "").strip() or None
            headings = [h for h in (page.get("headings") or []) if h]
            images = page.get("images") or []
            language = detect_language(text, page.get("language"))
            wc = word_count(text)

            doc = {
                "id": doc_id(url),
                "url": url,
                "source": source,
                "title": title,
                "summary": summary_from(text, description),
                "description": description,
                "language": language,
                "headings": headings,
                "content": text,
                "content_length": len(text),
                "word_count": wc,
                "images": images,
                "scraped_at": now,
            }
            documents.append(doc)

    # группировка по категории — удобно для платформы
    by_category: dict[str, int] = {}
    by_source: dict[str, int] = {}
    by_language: dict[str, int] = {}
    for d in documents:
        by_category[d["source"]["category"]] = by_category.get(d["source"]["category"], 0) + 1
        by_source[d["source"]["name"]] = by_source.get(d["source"]["name"], 0) + 1
        by_language[d["language"]] = by_language.get(d["language"], 0) + 1

    payload = {
        "schema_version": "1.0",
        "country": raw.get("country", "Kyrgyzstan"),
        "generated_at": now,
        "source_file": INPUT_FILE.name,
        "stats": {
            **stats,
            "documents_total": len(documents),
            "by_category": by_category,
            "by_source": by_source,
            "by_language": by_language,
        },
        "documents": documents,
    }

    with OUTPUT_FILE.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"Written {OUTPUT_FILE.name}: {len(documents)} documents")
    print(f"  by category: {by_category}")
    print(f"  by language: {by_language}")
    print(f"  stats: {stats}")


if __name__ == "__main__":
    normalize()
