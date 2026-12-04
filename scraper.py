import re
from urllib.parse import urljoin, urldefrag, urlparse

import requests
from bs4 import BeautifulSoup

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}
REQUEST_TIMEOUT = 25


def download_page(url):
    """Download a webpage and parse its HTML."""
    response = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    return BeautifulSoup(response.content, "html.parser")


def fetch_website_contents(url):
    """Return the title and readable text of a webpage."""
    soup = download_page(url)

    title = (
        soup.title.get_text(" ", strip=True)
        if soup.title
        else "No title found"
    )

    if soup.body:
        for unwanted in soup.body(
            ["script", "style", "img", "input", "noscript", "svg"]
        ):
            unwanted.decompose()
        text = soup.body.get_text(separator="\n", strip=True)
    else:
        text = soup.get_text(separator="\n", strip=True)

    text = re.sub(r"\n{3,}", "\n\n", text)
    return f"Page title: {title}\n\n{text}"


def fetch_website_links(url):
    """Return unique absolute HTTP/HTTPS links found on the webpage."""
    soup = download_page(url)
    links = []
    seen = set()

    for anchor in soup.find_all("a", href=True):
        absolute_url = urljoin(url, anchor["href"].strip())
        absolute_url, _ = urldefrag(absolute_url)

        parsed = urlparse(absolute_url)
        if parsed.scheme not in ("http", "https"):
            continue

        if absolute_url not in seen:
            seen.add(absolute_url)
            links.append(absolute_url)

    return links
