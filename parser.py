"""
Парсер туристических сайтов Кыргызстана.

Читает список сайтов из kyrgyzstan_tourism_sites.json, обходит каждый сайт
(главная + внутренние страницы до заданного лимита), извлекает контент
и сохраняет в parsed_data.json.

Для kettiktours.com (SPA на Vite/React) обычный HTML-парсер бесполезен —
для него предусмотрен отдельный сборщик через публичный JSON-API,
который автоматически выбирается по домену.
"""

from __future__ import annotations

import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, asdict
from pathlib import Path
from urllib.parse import urljoin, urlparse, urldefrag

import httpx
import trafilatura
from bs4 import BeautifulSoup


ROOT = Path(__file__).parent
SOURCE_FILE = ROOT / "kyrgyzstan_tourism_sites.json"
OUTPUT_FILE = ROOT / "parsed_data.json"

# Параметры обхода
MAX_PAGES_PER_SITE = 25          # максимум страниц с одного домена
REQUEST_TIMEOUT = 20              # секунд на запрос
REQUEST_DELAY = 0.4               # пауза между запросами одного сайта
MAX_CONTENT_LEN = 20_000          # обрезать текст страницы до N символов
CONCURRENT_SITES = 4              # сколько сайтов парсим параллельно

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)

HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "ru,en;q=0.9",
}

# Расширения, которые не имеет смысла парсить
SKIP_EXTS = re.compile(
    r"\.(pdf|zip|rar|7z|doc|docx|xls|xlsx|ppt|pptx|jpg|jpeg|png|gif|webp|svg|"
    r"mp4|mp3|avi|mov|webm|ico|css|js|woff2?|ttf|eot)(\?|$)",
    re.IGNORECASE,
)


@dataclass
class PageData:
    url: str
    status: int | None = None
    title: str | None = None
    description: str | None = None
    keywords: str | None = None
    language: str | None = None
    headings: list[str] = field(default_factory=list)
    text: str | None = None
    images: list[str] = field(default_factory=list)
    internal_links: list[str] = field(default_factory=list)
    error: str | None = None


@dataclass
class SiteResult:
    name: str
    url: str
    category: str
    description: str
    pages: list[PageData] = field(default_factory=list)
    error: str | None = None


def same_domain(a: str, b: str) -> bool:
    ha = urlparse(a).netloc.lower().removeprefix("www.")
    hb = urlparse(b).netloc.lower().removeprefix("www.")
    return ha == hb


def normalize_url(base: str, href: str) -> str | None:
    if not href:
        return None
    href = href.strip()
    if href.startswith(("mailto:", "tel:", "javascript:", "#")):
        return None
    absolute = urljoin(base, href)
    absolute, _ = urldefrag(absolute)
    if SKIP_EXTS.search(absolute):
        return None
    scheme = urlparse(absolute).scheme
    if scheme not in ("http", "https"):
        return None
    return absolute


def extract_meta(soup: BeautifulSoup, key: str) -> str | None:
    tag = soup.find("meta", attrs={"name": key}) or soup.find(
        "meta", attrs={"property": key}
    )
    if tag and tag.get("content"):
        return tag["content"].strip()
    return None


def parse_page(url: str, html: str, status: int) -> PageData:
    page = PageData(url=url, status=status)
    soup = BeautifulSoup(html, "lxml")

    if soup.title and soup.title.string:
        page.title = soup.title.string.strip()

    page.description = extract_meta(soup, "description") or extract_meta(
        soup, "og:description"
    )
    page.keywords = extract_meta(soup, "keywords")

    html_tag = soup.find("html")
    if html_tag and html_tag.get("lang"):
        page.language = html_tag["lang"].strip()

    page.headings = [
        h.get_text(" ", strip=True)
        for h in soup.find_all(["h1", "h2", "h3"])
        if h.get_text(strip=True)
    ][:50]

    text = trafilatura.extract(
        html,
        include_comments=False,
        include_tables=True,
        favor_precision=False,
        no_fallback=False,
    )
    if text:
        page.text = text[:MAX_CONTENT_LEN]

    imgs: list[str] = []
    for img in soup.find_all("img"):
        src = img.get("src") or img.get("data-src")
        if not src:
            continue
        abs_src = urljoin(url, src)
        if abs_src not in imgs:
            imgs.append(abs_src)
        if len(imgs) >= 30:
            break
    page.images = imgs

    internal: list[str] = []
    seen: set[str] = set()
    for a in soup.find_all("a", href=True):
        nu = normalize_url(url, a["href"])
        if not nu or not same_domain(url, nu) or nu in seen:
            continue
        seen.add(nu)
        internal.append(nu)
        if len(internal) >= 100:
            break
    page.internal_links = internal

    return page


def crawl_site(client: httpx.Client, site: dict, category: str) -> SiteResult:
    result = SiteResult(
        name=site["name"],
        url=site["url"],
        category=category,
        description=site.get("description", ""),
    )

    try:
        to_visit: list[str] = [site["url"]]
        visited: set[str] = set()

        while to_visit and len(result.pages) < MAX_PAGES_PER_SITE:
            url = to_visit.pop(0)
            if url in visited:
                continue
            visited.add(url)

            try:
                r = client.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT, follow_redirects=True)
                ctype = r.headers.get("content-type", "")
                if "html" not in ctype.lower():
                    result.pages.append(
                        PageData(url=url, status=r.status_code, error=f"non-html: {ctype}")
                    )
                    continue
                page = parse_page(str(r.url), r.text, r.status_code)
                result.pages.append(page)

                # добавляем в очередь обхода
                for link in page.internal_links:
                    if link not in visited and link not in to_visit:
                        to_visit.append(link)
            except Exception as e:
                result.pages.append(PageData(url=url, error=f"{type(e).__name__}: {e}"))

            time.sleep(REQUEST_DELAY)

    except Exception as e:
        result.error = f"{type(e).__name__}: {e}"

    return result


# === Kettik Tours: SPA, поэтому ходим в публичный JSON-API ===

KETTIK_DOMAIN = "kettiktours.com"
KETTIK_API = "https://kettiktours.com/api"
KETTIK_LANGS = ("ru", "en")
KETTIK_HEADERS = {**HEADERS, "Accept": "application/json"}


def _kettik_html_to_text(s: str | None) -> str:
    if not s:
        return ""
    txt = BeautifulSoup(s, "lxml").get_text("\n", strip=True)
    txt = re.sub(r"\n{3,}", "\n\n", txt)
    return txt.strip()


def _kettik_join(parts: list[str]) -> str:
    return "\n\n".join(p for p in (x.strip() if x else "" for x in parts) if p)


def _kettik_get(client: httpx.Client, path: str, lang: str) -> object:
    r = client.get(
        KETTIK_API + path,
        headers={**KETTIK_HEADERS, "Accept-Language": lang},
        timeout=30,
    )
    r.raise_for_status()
    return r.json()


def _kettik_main(client: httpx.Client) -> PageData:
    parts: list[str] = []
    headings: list[str] = []
    images: list[str] = []

    for lang in KETTIK_LANGS:
        try:
            banner = _kettik_get(client, "/v1/main/page/banner/", lang)
            if isinstance(banner, dict):
                if banner.get("title"):
                    headings.append(banner["title"])
                parts += [banner.get("title") or "", banner.get("subtitle") or ""]
                if banner.get("image"):
                    images.append(banner["image"])
        except Exception:
            pass

    try:
        contacts = _kettik_get(client, "/v1/main/page/contacts/", "ru")
        if isinstance(contacts, dict):
            c_lines = []
            for k in ("phone", "email", "whatsapp", "telegram", "instagram",
                      "open_time", "close_time", "map"):
                if contacts.get(k):
                    c_lines.append(f"{k}: {contacts[k]}")
            if c_lines:
                parts.append("Контакты:\n" + "\n".join(c_lines))
    except Exception:
        pass

    return PageData(
        url="https://kettiktours.com/",
        status=200,
        title="Kettik Tours — главная",
        description="Туроператор по Кыргызстану — главная страница, контакты",
        language="ru",
        headings=headings,
        text=_kettik_join(parts) or None,
        images=images,
    )


def _kettik_about(client: httpx.Client) -> PageData:
    parts: list[str] = []
    headings: list[str] = []
    images: list[str] = []

    for lang in KETTIK_LANGS:
        try:
            history = _kettik_get(client, "/v1/about/us/history/", lang)
            if isinstance(history, dict):
                if history.get("title"):
                    headings.append(history["title"])
                parts += [history.get("title") or "", _kettik_html_to_text(history.get("text"))]
        except Exception:
            pass

    try:
        digits = _kettik_get(client, "/v1/about/us/in/digits/", "ru")
        if isinstance(digits, dict):
            d_lines = []
            for k, v in digits.items():
                if k == "background_image":
                    if v:
                        images.append(v)
                    continue
                if v not in (None, ""):
                    d_lines.append(f"{k}: {v}")
            if d_lines:
                parts.append("Цифры:\n" + "\n".join(d_lines))
    except Exception:
        pass

    for lang in KETTIK_LANGS:
        try:
            teams = _kettik_get(client, "/v1/about/us/teams/", lang)
            if isinstance(teams, list):
                t_lines = []
                for member in teams:
                    name = member.get("name") or ""
                    duty = member.get("duty") or ""
                    text = _kettik_html_to_text(member.get("text"))
                    img = member.get("image")
                    if img:
                        images.append(img)
                    block = " — ".join(x for x in [name, duty] if x)
                    if text:
                        block = f"{block}\n{text}" if block else text
                    if block:
                        t_lines.append(block)
                if t_lines:
                    parts.append(f"Команда ({lang}):\n" + "\n\n".join(t_lines))
        except Exception:
            pass

    return PageData(
        url="https://kettiktours.com/about",
        status=200,
        title="О компании — Kettik Tours",
        description="История компании, команда, ключевые цифры",
        language="ru",
        headings=headings,
        text=_kettik_join(parts) or None,
        images=list(dict.fromkeys(images))[:30],
    )


def _kettik_privacy(client: httpx.Client) -> PageData:
    parts: list[str] = []
    for lang in KETTIK_LANGS:
        try:
            privacy = _kettik_get(client, "/v1/about/us/privacy/", lang)
            if isinstance(privacy, list) and privacy:
                parts.append(_kettik_html_to_text(privacy[0].get("text")))
        except Exception:
            pass

    return PageData(
        url="https://kettiktours.com/privacy",
        status=200,
        title="Политика конфиденциальности — Kettik Tours",
        description="Политика конфиденциальности",
        language="ru",
        headings=["Политика конфиденциальности"],
        text=_kettik_join(parts) or None,
    )


def _kettik_gallery(client: httpx.Client) -> PageData:
    parts: list[str] = []
    images: list[str] = []
    headings: list[str] = []

    for lang in KETTIK_LANGS:
        try:
            places = _kettik_get(client, "/v1/gallary/place/", lang)
            if isinstance(places, list):
                p_lines = []
                for place in places:
                    name = place.get("name") or ""
                    if name:
                        if lang == "ru":
                            headings.append(name)
                        p_lines.append(name)
                    for img in place.get("images") or []:
                        url = img.get("image") if isinstance(img, dict) else img
                        if url:
                            images.append(url)
                if p_lines:
                    parts.append(f"Места ({lang}):\n" + "\n".join(p_lines))
        except Exception:
            pass

    return PageData(
        url="https://kettiktours.com/gallery",
        status=200,
        title="Галерея — Kettik Tours",
        description="Места и фотогалерея туров",
        language="ru",
        headings=headings,
        text=_kettik_join(parts) or None,
        images=list(dict.fromkeys(images))[:30],
    )


def _kettik_kyrgyzstan(client: httpx.Client) -> list[PageData]:
    pages: list[PageData] = []

    region_parts: list[str] = []
    region_headings: list[str] = []
    for lang in KETTIK_LANGS:
        try:
            regions = _kettik_get(client, "/v1/kyrgyzstan/regions", lang)
            if isinstance(regions, list):
                lines = []
                for reg in regions:
                    name = reg.get("name") or ""
                    text = _kettik_html_to_text(reg.get("text"))
                    if name and lang == "ru":
                        region_headings.append(name)
                    block = name + ("\n" + text if text else "")
                    if block.strip():
                        lines.append(block)
                if lines:
                    region_parts.append(f"Регионы ({lang}):\n\n" + "\n\n".join(lines))
        except Exception:
            pass

    pages.append(
        PageData(
            url="https://kettiktours.com/kyrgyzstan",
            status=200,
            title="Кыргызстан — Kettik Tours",
            description="Регионы Кыргызстана и обзорные статьи",
            language="ru",
            headings=region_headings,
            text=_kettik_join(region_parts) or None,
        )
    )

    article_records: dict[str, dict] = {}
    for lang in KETTIK_LANGS:
        try:
            data = _kettik_get(client, "/v1/kyrgyzstan/articles/?limit=100&offset=1", lang)
            if not isinstance(data, dict):
                continue
            for art in data.get("results") or []:
                aid = str(art.get("id"))
                rec = article_records.setdefault(aid, {"image": art.get("image"), "data": {}})
                rec["data"][lang] = art
        except Exception:
            pass

    for aid, rec in article_records.items():
        ru = rec["data"].get("ru") or {}
        en = rec["data"].get("en") or {}
        title_ru = ru.get("title") or en.get("title") or "Статья"
        a_parts: list[str] = []
        if ru.get("title"):
            a_parts.append(ru["title"])
        if ru.get("text"):
            a_parts.append(_kettik_html_to_text(ru["text"]))
        if en.get("title") and en.get("title") != ru.get("title"):
            a_parts.append(en["title"])
        if en.get("text") and en.get("text") != ru.get("text"):
            a_parts.append(_kettik_html_to_text(en["text"]))
        extra = ru.get("extra") or en.get("extra")
        if extra:
            a_parts.append(
                _kettik_html_to_text(extra) if isinstance(extra, str)
                else json.dumps(extra, ensure_ascii=False)
            )

        images = [rec["image"]] if rec["image"] else []

        pages.append(
            PageData(
                url=f"https://kettiktours.com/kyrgyzstan/article/{aid}",
                status=200,
                title=f"{title_ru} — Kettik Tours",
                description=title_ru,
                language="ru",
                headings=[title_ru],
                text=_kettik_join(a_parts) or None,
                images=images,
            )
        )

    return pages


def _kettik_tours(client: httpx.Client) -> list[PageData]:
    pages: list[PageData] = []

    list_parts_per_lang: dict[str, list[str]] = {}
    tour_ids: list[str] = []
    list_images: list[str] = []
    for lang in KETTIK_LANGS:
        try:
            data = _kettik_get(client, "/v1/tours/?limit=100&offset=0", lang)
            if not isinstance(data, dict):
                continue
            lines = []
            for t in data.get("results") or []:
                tid = str(t.get("id"))
                if lang == "ru" and tid not in tour_ids:
                    tour_ids.append(tid)
                title = t.get("title") or ""
                price = t.get("price")
                cur = t.get("currency") or ""
                line = title
                if price:
                    line = f"{line} — {price} {cur}".strip()
                if line:
                    lines.append(line)
                if lang == "ru" and t.get("image"):
                    list_images.append(t["image"])
            if lines:
                list_parts_per_lang[lang] = lines
        except Exception:
            pass

    list_parts = []
    for lang, lines in list_parts_per_lang.items():
        list_parts.append(f"Туры ({lang}):\n" + "\n".join(lines))

    pages.append(
        PageData(
            url="https://kettiktours.com/tours",
            status=200,
            title="Все туры — Kettik Tours",
            description="Список всех туров с ценами",
            language="ru",
            headings=list_parts_per_lang.get("ru", [])[:20],
            text=_kettik_join(list_parts) or None,
            images=list(dict.fromkeys(list_images))[:30],
        )
    )

    faq_parts = []
    faq_headings: list[str] = []
    for lang in KETTIK_LANGS:
        try:
            faq = _kettik_get(client, "/v1/tours/faq", lang)
            if isinstance(faq, list):
                qa = []
                for it in faq:
                    q = (it.get("question") or "").strip()
                    a = _kettik_html_to_text(it.get("answer"))
                    if not (q or a):
                        continue
                    if lang == "ru" and q:
                        faq_headings.append(q)
                    qa.append(f"Q: {q}\nA: {a}".strip())
                if qa:
                    faq_parts.append(f"FAQ ({lang}):\n\n" + "\n\n".join(qa))
        except Exception:
            pass
    if faq_parts:
        pages.append(
            PageData(
                url="https://kettiktours.com/tours#faq",
                status=200,
                title="FAQ — Kettik Tours",
                description="Часто задаваемые вопросы про туры",
                language="ru",
                headings=faq_headings,
                text=_kettik_join(faq_parts) or None,
            )
        )

    for tid in tour_ids:
        per_lang: dict[str, dict] = {}
        for lang in KETTIK_LANGS:
            try:
                per_lang[lang] = _kettik_get(client, f"/v1/tours/{tid}", lang)
            except Exception:
                pass
        ru = per_lang.get("ru") or {}
        en = per_lang.get("en") or {}
        title = ru.get("title") or en.get("title") or "Тур"

        t_parts: list[str] = []
        meta_lines = []
        if ru.get("price"):
            meta_lines.append(f"Цена: {ru.get('price')} {ru.get('currency') or ''}".strip())
        if ru.get("duration"):
            meta_lines.append(f"Длительность: {ru.get('duration')} дн.")
        if ru.get("difficulty"):
            meta_lines.append(f"Сложность: {ru.get('difficulty')}")
        if ru.get("type"):
            meta_lines.append(f"Тип: {ru.get('type')}")
        if meta_lines:
            t_parts.append("\n".join(meta_lines))

        for lang in ("ru", "en"):
            d = per_lang.get(lang)
            if not d:
                continue
            section = []
            section.append(f"{d.get('title') or ''} ({lang})".strip())
            adv = [a.get("title") for a in (d.get("advantages") or []) if a.get("title")]
            disadv = [a.get("title") for a in (d.get("disadvantages") or []) if a.get("title")]
            if adv:
                section.append("Включено: " + "; ".join(adv))
            if disadv:
                section.append("Не включено: " + "; ".join(disadv))
            programs = d.get("programs") or []
            if programs:
                prog_lines = []
                for p in programs:
                    day = p.get("day")
                    text = _kettik_html_to_text(p.get("text"))
                    if day or text:
                        prog_lines.append(f"День {day}:\n{text}".strip())
                if prog_lines:
                    section.append("Программа:\n\n" + "\n\n".join(prog_lines))
            living = d.get("living_places") or []
            if living:
                lp = []
                for lp_item in living:
                    if isinstance(lp_item, dict):
                        nm = lp_item.get("name") or lp_item.get("title") or ""
                        tx = _kettik_html_to_text(
                            lp_item.get("text") or lp_item.get("description")
                        )
                        block = (nm + ("\n" + tx if tx else "")).strip()
                        if block:
                            lp.append(block)
                if lp:
                    section.append("Места проживания:\n" + "\n".join(lp))
            go_dates = d.get("go_dates") or []
            if go_dates:
                gd = []
                for gd_item in go_dates:
                    if isinstance(gd_item, dict):
                        gd.append(json.dumps(gd_item, ensure_ascii=False))
                    else:
                        gd.append(str(gd_item))
                if gd:
                    section.append("Даты: " + "; ".join(gd))
            block = _kettik_join(section)
            if block:
                t_parts.append(block)

        images: list[str] = []
        if ru.get("image"):
            images.append(ru["image"])
        for img in (ru.get("images") or [])[:10]:
            url = img.get("image") if isinstance(img, dict) else img
            if url:
                images.append(url)

        pages.append(
            PageData(
                url=f"https://kettiktours.com/tour/{tid}",
                status=200,
                title=f"{title} — Kettik Tours",
                description=f"{title}: программа, цена, включено/не включено",
                language="ru",
                headings=[title],
                text=_kettik_join(t_parts) or None,
                images=list(dict.fromkeys(images))[:30],
            )
        )

    return pages


def crawl_kettik(client: httpx.Client, site: dict, category: str) -> SiteResult:
    """Специальный сборщик для kettiktours.com — ходит в публичный JSON-API."""
    result = SiteResult(
        name=site["name"],
        url=site["url"],
        category=category,
        description=site.get("description", ""),
    )
    try:
        result.pages.append(_kettik_main(client))
        result.pages.append(_kettik_about(client))
        result.pages.append(_kettik_privacy(client))
        result.pages.append(_kettik_gallery(client))
        result.pages.extend(_kettik_kyrgyzstan(client))
        result.pages.extend(_kettik_tours(client))
    except Exception as e:
        result.error = f"{type(e).__name__}: {e}"
    return result


def crawl_dispatch(client: httpx.Client, site: dict, category: str) -> SiteResult:
    """Выбирает сборщик по домену: специальный для SPA-сайтов, общий по умолчанию."""
    domain = urlparse(site["url"]).netloc.lower().removeprefix("www.")
    if domain == KETTIK_DOMAIN:
        return crawl_kettik(client, site, category)
    return crawl_site(client, site, category)


def load_sources() -> list[tuple[str, dict]]:
    with SOURCE_FILE.open("r", encoding="utf-8") as f:
        src = json.load(f)
    items: list[tuple[str, dict]] = []
    for category, sites in src["categories"].items():
        for site in sites:
            items.append((category, site))
    return items


def save_results(results: list[SiteResult]) -> None:
    payload = {
        "country": "Kyrgyzstan",
        "source": str(SOURCE_FILE.name),
        "max_pages_per_site": MAX_PAGES_PER_SITE,
        "sites": [asdict(r) for r in results],
    }
    with OUTPUT_FILE.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def main() -> None:
    items = load_sources()
    print(f"Loaded {len(items)} sites", flush=True)

    results: list[SiteResult] = []

    def worker(entry: tuple[str, dict]) -> SiteResult:
        category, site = entry
        with httpx.Client(http2=False, verify=True, follow_redirects=True) as client:
            print(f"[start ] {site['name']} — {site['url']}", flush=True)
            res = crawl_dispatch(client, site, category)
            pages_ok = sum(1 for p in res.pages if p.text)
            print(
                f"[done  ] {site['name']}: {len(res.pages)} pages "
                f"({pages_ok} with text) err={res.error}",
                flush=True,
            )
            return res

    with ThreadPoolExecutor(max_workers=CONCURRENT_SITES) as ex:
        futures = {ex.submit(worker, item): item for item in items}
        for fut in as_completed(futures):
            try:
                results.append(fut.result())
            except Exception as e:
                category, site = futures[fut]
                results.append(
                    SiteResult(
                        name=site["name"],
                        url=site["url"],
                        category=category,
                        description=site.get("description", ""),
                        error=f"{type(e).__name__}: {e}",
                    )
                )
            # инкрементальное сохранение — на случай, если упадём
            save_results(results)

    save_results(results)
    total_pages = sum(len(r.pages) for r in results)
    total_text = sum(1 for r in results for p in r.pages if p.text)
    print(
        f"\nSaved to {OUTPUT_FILE.name}: {len(results)} sites, "
        f"{total_pages} pages, {total_text} with text",
        flush=True,
    )


if __name__ == "__main__":
    sys.exit(main() or 0)
