"""Live information for JARVIS: web search, page reading, news and weather.

Uses free sources that need no account. Everything returned from here is
untrusted text: it is only ever shown to a model that has no tools.
"""
from __future__ import annotations

import asyncio
import ipaddress
import locale
import logging
import re
import socket
import subprocess
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from html.parser import HTMLParser
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urljoin, urlsplit

import httpx

logger = logging.getLogger(__name__)

USER_AGENT = "JARVIS-desktop/3.14 (personal assistant)"
MAX_PAGE_BYTES = 1_500_000
MAX_CONTEXT_CHARS = 5500


@dataclass
class Result:
    title: str
    url: str
    snippet: str = ""

    @property
    def domain(self) -> str:
        return (urlsplit(self.url).hostname or "").removeprefix("www.")


def _client(timeout: float = 6.0) -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=timeout, headers={"User-Agent": USER_AGENT}, trust_env=False)


async def _get(client: httpx.AsyncClient, url: str, **kwargs: Any) -> httpx.Response:
    """GET with one retry, for the occasional dropped connection or busy server."""
    try:
        response = await client.get(url, **kwargs)
        if response.status_code < 500:
            return response
    except httpx.TransportError:
        pass
    await asyncio.sleep(0.4)
    return await client.get(url, **kwargs)


# --- Safe page reading ---------------------------------------------------

class UnsafeURLError(ValueError):
    pass


def _is_public(address: str) -> bool:
    return ipaddress.ip_address(address.split("%")[0]).is_global


async def assert_public_url(url: str) -> None:
    """Refuse anything that could reach this Mac or the local network."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise UnsafeURLError("Only public web addresses can be read.")
    if parts.username or parts.password or parts.port not in (None, 80, 443):
        raise UnsafeURLError("That address uses credentials or an unusual port.")
    try:
        infos = await asyncio.get_running_loop().getaddrinfo(parts.hostname, None, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise UnsafeURLError("That address could not be resolved.") from exc
    if not infos or not all(_is_public(info[4][0]) for info in infos):
        raise UnsafeURLError("Private and local addresses are not allowed.")


class _TextExtractor(HTMLParser):
    SKIP = {"script", "style", "nav", "footer", "header", "aside", "form", "svg", "noscript", "button", "select"}
    BLOCK = {"p", "div", "li", "tr", "br", "h1", "h2", "h3", "h4", "section", "article", "table"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.depth = 0
        self.parts: List[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.depth += 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.depth:
            self.depth -= 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.depth:
            self.parts.append(data)


def extract_text(html: str) -> str:
    parser = _TextExtractor()
    parser.feed(html)
    lines = (" ".join(line.split()) for line in "".join(parser.parts).split("\n"))
    # Short lines are almost always menus, buttons and captions.
    return "\n".join(line for line in lines if len(line) >= 40)


async def fetch_page(url: str, timeout: float = 5.0) -> str:
    """Download one public page and return its readable text."""
    async with _client(timeout) as client:
        for _ in range(4):
            await assert_public_url(url)
            async with client.stream("GET", url) as response:
                stream = response.extensions.get("network_stream")
                peer = stream.get_extra_info("server_addr") if stream else None
                if peer and not _is_public(peer[0]):
                    raise UnsafeURLError("Private and local addresses are not allowed.")
                if response.is_redirect:
                    url = urljoin(url, response.headers.get("location", ""))
                    continue
                response.raise_for_status()
                kind = response.headers.get("content-type", "")
                if "text/html" not in kind and "text/plain" not in kind:
                    raise ValueError("That page is not readable text.")
                body = bytearray()
                async for chunk in response.aiter_bytes():
                    body.extend(chunk)
                    if len(body) >= MAX_PAGE_BYTES:
                        break
                text = bytes(body).decode(response.encoding or "utf-8", errors="replace")
                return extract_text(text) if "html" in kind else text
    raise ValueError("Too many redirects.")


# --- Search sources -------------------------------------------------------

class _DuckParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: List[Result] = []
        self._field: Optional[str] = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        classes = (attrs.get("class") or "").split()
        if tag == "a" and "result__a" in classes:
            href = attrs.get("href") or ""
            target = parse_qs(urlsplit(href).query).get("uddg", [href])[0]
            self.results.append(Result(title="", url=target))
            self._field = "title"
        elif tag == "a" and "result__snippet" in classes and self.results:
            self._field = "snippet"

    def handle_endtag(self, tag):
        if tag == "a":
            self._field = None

    def handle_data(self, data):
        if self._field and self.results:
            current = self.results[-1]
            setattr(current, self._field, getattr(current, self._field) + data)


def parse_duckduckgo(html: str) -> List[Result]:
    parser = _DuckParser()
    parser.feed(html)
    # Links back to duckduckgo.com are advertisements.
    return [r for r in parser.results
            if r.url.startswith("http") and not r.domain.endswith("duckduckgo.com")]


def parse_rss(xml: str) -> List[Result]:
    results = []
    for item in ET.fromstring(xml).iter("item"):
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        date = (item.findtext("pubDate") or "")[:16]
        description = re.sub(r"<[^>]+>", " ", item.findtext("description") or "")
        if title and link.startswith("http"):
            results.append(Result(title, link, f"{date} {' '.join(description.split())[:200]}".strip()))
    return results


async def web_search(query: str, limit: int = 5) -> List[Result]:
    """DuckDuckGo first; Bing's RSS feed if it returns nothing."""
    async with _client() as client:
        try:
            response = await client.get("https://html.duckduckgo.com/html/", params={"q": query})
            if response.status_code == 200:
                results = parse_duckduckgo(response.text)
                if results:
                    return results[:limit]
        except httpx.HTTPError as exc:
            logger.info("DuckDuckGo search failed: %s", type(exc).__name__)
        try:
            response = await client.get("https://www.bing.com/search", params={"format": "rss", "q": query})
            response.raise_for_status()
            return parse_rss(response.text)[:limit]
        except (httpx.HTTPError, ET.ParseError) as exc:
            logger.info("Bing search failed: %s", type(exc).__name__)
    return []


@lru_cache(maxsize=1)
def news_region() -> str:
    """Two-letter region from the Mac's locale setting, defaulting to US."""
    try:
        value = subprocess.run(["/usr/bin/defaults", "read", "-g", "AppleLocale"],
                               capture_output=True, text=True, timeout=2).stdout
    except (OSError, subprocess.SubprocessError):
        value = locale.getlocale()[0] or ""
    match = re.search(r"_([A-Z]{2})", value)
    return match.group(1) if match else "US"


async def news_search(query: str = "", limit: int = 8) -> List[Result]:
    region = news_region()
    params = {"hl": f"en-{region}", "gl": region, "ceid": f"{region}:en"}
    url = "https://news.google.com/rss"
    if query:
        url += "/search"
        params["q"] = query
    async with _client() as client:
        try:
            response = await client.get(url, params=params, follow_redirects=True)
            response.raise_for_status()
            # Section pages such as "Live Cricket Score" are not stories.
            stories = [r for r in parse_rss(response.text)
                       if len(r.title.rpartition(" - ")[0].split(" | ")[0].split()) >= 5]
            return stories[:limit]
        except (httpx.HTTPError, ET.ParseError) as exc:
            logger.info("News search failed: %s", type(exc).__name__)
            return []


async def wikipedia_search(query: str) -> List[Result]:
    params = {"action": "query", "format": "json", "generator": "search", "gsrsearch": query,
              "gsrlimit": 2, "prop": "extracts", "exintro": 1, "explaintext": 1}
    async with _client() as client:
        try:
            response = await client.get("https://en.wikipedia.org/w/api.php", params=params)
            response.raise_for_status()
            pages = response.json().get("query", {}).get("pages", {})
        except (httpx.HTTPError, ValueError) as exc:
            logger.info("Wikipedia search failed: %s", type(exc).__name__)
            return []
    ordered = sorted(pages.values(), key=lambda p: p.get("index", 99))
    return [Result(p["title"], f"https://en.wikipedia.org/?curid={p['pageid']}", p.get("extract", "")[:900])
            for p in ordered]


# --- Research: gather evidence for one question ----------------------------

_STOPWORDS = set("a an the is are was were of in on for to and or what who when where which how "
                 "latest current today me tell about please does did do has have will".split())


def best_passages(text: str, query: str, count: int = 2, size: int = 420) -> List[str]:
    """Pick the parts of a page that share the most words with the question."""
    words = {w for w in re.findall(r"\w+", query.lower()) if w not in _STOPWORDS}
    passages, current = [], ""
    for line in text.split("\n"):
        current = f"{current} {line}".strip()
        if len(current) >= size * 0.6:
            passages.append(current[:size])
            current = ""
    if current:
        passages.append(current[:size])
    scored = []
    for position, passage in enumerate(passages[:80]):
        found = words & set(re.findall(r"\w+", passage.lower()))
        if found:
            score = len(found) + (0.5 if re.search(r"\b20\d\d\b|\d", passage) else 0) - position * 0.01
            scored.append((score, passage))
    return [p for _, p in sorted(scored, reverse=True)[:count]]


_MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"


def age_note(background: List[Result], today: Optional[date] = None) -> str:
    """Small models subtract dates badly, so work the age out for them."""
    today = today or date.today()
    for item in background:
        match = re.search(rf"\bborn[^)\n]{{0,60}}?(?:({_MONTHS}) (\d{{1,2}}), (\d{{4}})|(\d{{1,2}}) ({_MONTHS}) (\d{{4}}))",
                          item.snippet)
        if not match or re.search(r"\bdied\b|\d{4}\s*[–-]\s*(?:\w+ )?\d{1,2},? \d{4}", item.snippet[:200]):
            continue
        month = match.group(1) or match.group(5)
        day, year = int(match.group(2) or match.group(4)), int(match.group(3) or match.group(6))
        born = date(year, _MONTHS.split("|").index(month) + 1, day)
        age = today.year - born.year - ((today.month, today.day) < (born.month, born.day))
        return f"Checked calculation: {item.title} was born on {day} {month} {year} and is {age} years old today."
    return ""


async def gather(queries: List[str]) -> Tuple[str, List[Dict[str, str]]]:
    """Search, read the best pages and return (evidence text, sources)."""
    query = queries[0]
    found = await asyncio.gather(*(web_search(q) for q in queries[:2]), wikipedia_search(query))
    background = found[-1]
    results, seen = [], set()
    for group in zip(*(g + [None] * 5 for g in found[:-1])):
        for item in group:
            if item and item.url not in seen:
                seen.add(item.url)
                results.append(item)

    async def read(item: Result) -> str:
        try:
            return await asyncio.wait_for(fetch_page(item.url, 4.0), 4.5)
        except (Exception, asyncio.TimeoutError) as exc:  # one bad page must not stop the answer
            logger.info("Could not read %s: %s", item.domain, type(exc).__name__)
            return ""

    pages = await asyncio.gather(*(read(r) for r in results[:3]))

    blocks, sources = [], []

    def add(item: Result, body: str) -> None:
        sources.append({"title": item.title.strip()[:120], "url": item.url, "domain": item.domain})
        blocks.append(f"[{len(sources)}] {item.domain}: {item.title.strip()}\n{body.strip()}")

    for index, item in enumerate(results[:5]):
        extra = best_passages(pages[index], query) if index < len(pages) else []
        add(item, "\n".join([item.snippet[:300], *extra]))
    for item in background[:1]:
        add(item, item.snippet)
    evidence = ""
    if re.search(r"\bhow old\b|\bage\b", query, re.I) and (note := age_note(background)):
        evidence = note + "\n\n"
    for block in blocks:
        if len(evidence) + len(block) > MAX_CONTEXT_CHARS:
            block = block[: max(0, MAX_CONTEXT_CHARS - len(evidence))]
        evidence += block + "\n\n"
        if len(evidence) >= MAX_CONTEXT_CHARS:
            break
    return evidence.strip(), sources[:5]


# --- Weather ----------------------------------------------------------------

_WEATHER_CODES = {
    0: "clear", 1: "mostly clear", 2: "partly cloudy", 3: "overcast", 45: "foggy", 48: "foggy",
    51: "drizzling lightly", 53: "drizzling", 55: "drizzling heavily", 61: "raining lightly",
    63: "raining", 65: "raining heavily", 71: "snowing lightly", 73: "snowing", 75: "snowing heavily",
    80: "showery", 81: "showery", 82: "seeing heavy showers", 95: "thundery", 96: "thundery with hail",
    99: "thundery with hail",
}


async def weather(city: str, tomorrow: bool = False) -> Dict[str, Any]:
    """A spoken forecast for a named place, from Open-Meteo."""
    async with _client() as client:
        try:
            geo = await _get(client, "https://geocoding-api.open-meteo.com/v1/search",
                                   params={"name": city, "count": 1})
            geo.raise_for_status()
            places = geo.json().get("results") or []
            if not places:
                return {"success": False, "error": f"I could not find a place called {city}."}
            place = places[0]
            response = await _get(client, "https://api.open-meteo.com/v1/forecast", params={
                "latitude": place["latitude"], "longitude": place["longitude"], "timezone": "auto",
                "current": "temperature_2m,apparent_temperature,weather_code",
                "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                "forecast_days": 2,
            })
            response.raise_for_status()
            data = response.json()
            day = 1 if tomorrow else 0
            daily = data["daily"]
            high = round(daily["temperature_2m_max"][day])
            low = round(daily["temperature_2m_min"][day])
            rain = daily["precipitation_probability_max"][day]
            name = place["name"]
            if tomorrow:
                sky = _WEATHER_CODES.get(daily["weather_code"][1], "changeable")
                text = f"Tomorrow in {name} looks {sky}, with a high of {high} degrees and a low of {low}."
            else:
                now = data["current"]
                sky = _WEATHER_CODES.get(now["weather_code"], "changeable")
                text = (f"In {name} it is {round(now['temperature_2m'])} degrees and {sky}, "
                        f"feeling like {round(now['apparent_temperature'])}. "
                        f"Today's high is {high} and the low {low}.")
            if rain is not None:
                text += f" Chance of rain, {rain} percent."
            source = {"title": f"Open-Meteo forecast for {name}", "url": "https://open-meteo.com/",
                      "domain": "open-meteo.com"}
            return {"success": True, "text": text, "sources": [source]}
        except (httpx.HTTPError, KeyError, ValueError, IndexError) as exc:
            logger.info("Weather lookup failed: %s", type(exc).__name__)
            return {"success": False, "error": "The weather service did not answer."}
