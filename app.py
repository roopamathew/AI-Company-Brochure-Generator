"""
AI Company Brochure Generator
-----------------------------
Follows the course's brochure workflow:
1. Fetch website links.
2. Select relevant links from URL keywords (no extra LLM call).
3. Fetch homepage and selected pages.
4. Generate a Markdown brochure using streaming output.
5. Save the complete brochure as a ready-to-use Markdown file.

The brochure is streamed progressively to the terminal as new text arrives.
"""

import re
import sys
from urllib.parse import urljoin, urlparse, urldefrag

import requests
from bs4 import BeautifulSoup
from openai import OpenAI
from rich.console import Console


# --------------------------- Configuration ---------------------------

OLLAMA_BASE_URL = "http://localhost:11434/v1"
MODEL = "llama3.2:latest"

REQUEST_TIMEOUT = 20
MAX_PAGE_CHARS = 2800
MAX_RELEVANT_LINKS = 3
MAX_TOTAL_SOURCE_CHARS = 9000

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}

ai = OpenAI(base_url=OLLAMA_BASE_URL, api_key="ollama")
console = Console()


# --------------------------- Website scraping ---------------------------

def validate_url(url):
    """Ensure the URL has a valid HTTP or HTTPS address."""
    url = url.strip()

    if not urlparse(url).scheme:
        url = "https://" + url

    parsed = urlparse(url)

    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("Enter a valid website URL, e.g. https://www.example.com")

    return url


def download_page(url):
    """Download a webpage and parse its HTML."""
    response = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    return BeautifulSoup(response.content, "html.parser")


def fetch_website_contents(url, max_chars=MAX_PAGE_CHARS):
    """
    Return the title and readable text of a webpage.
    Unnecessary HTML elements are removed before extracting text.
    """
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
    return f"Page title: {title}\n\n{text}"[:max_chars]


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


def get_internal_links(homepage_url, links):
    """Keep links belonging to the homepage's domain."""
    homepage_host = urlparse(homepage_url).netloc.lower().removeprefix("www.")
    internal = []

    for link in links:
        host = urlparse(link).netloc.lower().removeprefix("www.")
        if host == homepage_host:
            internal.append(link)

    return internal


# --------------------------- LLM functions ---------------------------

def ask_ai(messages, temperature=0.2):
    """Send a normal, non-streaming request to local Ollama."""
    response = ai.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=temperature,
    )
    return response.choices[0].message.content or ""


def select_relevant_links(url, links):
    """
    Select likely useful company pages using URL keywords.

    This step intentionally does not call the LLM. It avoids spending a slow
    local-model request merely to classify URLs. Ollama is reserved for writing
    the actual brochure.
    """
    if not links:
        return []

    priorities = {
        "about": 10,
        "company": 9,
        "who-we-are": 9,
        "products": 8,
        "services": 8,
        "solutions": 8,
        "industries": 7,
        "leadership": 6,
        "careers": 5,
        "sustainability": 5,
        "investors": 5,
        "contact": 3,
    }

    ranked = []
    for link in links:
        lower_link = link.lower()
        score = max(
            (weight for keyword, weight in priorities.items() if keyword in lower_link),
            default=0,
        )
        if score:
            ranked.append((score, link))

    ranked.sort(key=lambda item: item[0], reverse=True)
    return [link for _, link in ranked[:MAX_RELEVANT_LINKS]]


def fetch_page_and_all_relevant_links(url):
    """
    Fetch the homepage and the relevant pages selected from URL keywords.
    Returns combined website content for brochure generation.
    """
    console.print("\n[cyan]Fetching homepage contents...[/cyan]")
    homepage_content = fetch_website_contents(url)

    console.print("[cyan]Finding website links...[/cyan]")
    all_links = fetch_website_links(url)
    internal_links = get_internal_links(url, all_links)

    console.print("[cyan]Selecting relevant company pages...[/cyan]")
    relevant_links = select_relevant_links(url, internal_links)

    all_content = [f"HOME PAGE: {url}\n{homepage_content}"]

    console.print(
        f"[cyan]Fetching {len(relevant_links)} selected pages...[/cyan]"
    )

    for link in relevant_links:
        try:
            page_content = fetch_website_contents(link)
            all_content.append(f"\n\nPAGE: {link}\n{page_content}")
            console.print(f"[dim]Fetched: {link}[/dim]")
        except requests.RequestException as error:
            console.print(f"[yellow]Could not fetch {link}: {error}[/yellow]")

    combined = "\n".join(all_content)[:MAX_TOTAL_SOURCE_CHARS]
    return combined, relevant_links


# --------------------------- Brochure prompts ---------------------------

def get_brochure_user_prompt(company_name, url, website_content):
    """Prepare a concise, token-efficient prompt for brochure generation."""
    return (
        f"Create a polished company brochure for {company_name}.\n"
        f"Official website: {url}\n\n"
        "Write in Markdown, using a clear title, short sections, concise "
        "paragraphs and useful bullet points. Include only sections supported "
        "by the supplied source: company overview, products/services, industries "
        "served, strengths, and contact details.\n\n"
        "IMPORTANT: Write each section ONCE. Do not repeat the introduction, "
        "headings, sentences, or bullet points. Do not repeat the same company "
        "description in multiple sections. Keep the brochure concise and useful. "
        "Do not invent facts, figures, customers, awards or certifications. "
        "Omit information that is not present. Return only the finished brochure "
        "in Markdown, not a preamble or explanation.\n\n"
        f"WEBSITE SOURCE MATERIAL:\n{website_content[:MAX_TOTAL_SOURCE_CHARS]}"
    )


def create_brochure_messages(company_name, url, website_content):
    """Build the system and user messages for brochure generation."""
    brochure_system_prompt = (
        "You are an expert corporate brochure writer. "
        "Create accurate, engaging, professional company brochures in Markdown. "
        "Use only information supported by the supplied website content. "
        "Never invent missing facts. Keep the brochure well organized, readable "
        "and suitable for external audiences."
    )

    return [
        {"role": "system", "content": brochure_system_prompt},
        {
            "role": "user",
            "content": get_brochure_user_prompt(
                company_name, url, website_content
            ),
        },
    ]


# --------------------------- Streaming brochure generation ---------------------------

def stream_brochure(company_name, url, website_content):
    """
    Stream the brochure directly to the terminal, one arriving text chunk
    at a time. A maximum output length prevents endless/repetitive generation.
    """
    messages = create_brochure_messages(company_name, url, website_content)

    console.print(
        "\n[bold green]Generating brochure (maximum 1,000 tokens)...[/bold green]\n"
    )

    stream = ai.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=0.2,
        max_tokens=1000,
        stream=True,
    )

    accumulated_brochure = ""

    # Print only newly received text. Do not redraw the whole brochure repeatedly.
    for chunk in stream:
        if not chunk.choices:
            continue

        new_text = chunk.choices[0].delta.content or ""
        if new_text:
            accumulated_brochure += new_text
            sys.stdout.write(new_text)
            sys.stdout.flush()

    sys.stdout.write("\n")
    sys.stdout.flush()
    return accumulated_brochure


# --------------------------- Save brochure ---------------------------

def save_brochure(company_name, url, brochure, relevant_links):
    """Save the completed brochure in Markdown format."""
    safe_name = re.sub(
        r"[^a-zA-Z0-9_-]+",
        "_",
        company_name.strip()
    ).strip("_").lower()

    filename = f"{safe_name or 'company'}_brochure.md"

    with open(filename, "w", encoding="utf-8") as file:
        file.write(brochure.strip())
        file.write("\n\n---\n")
        file.write(f"Official website: {url}\n")

        if relevant_links:
            file.write("\nPages consulted:\n")
            for link in relevant_links:
                file.write(f"- {link}\n")

    return filename


# --------------------------- Main program ---------------------------

def main():
    console.print(
        "\n[bold cyan]AI COMPANY BROCHURE GENERATOR[/bold cyan]"
    )
    console.print(f"[dim]Local model: {MODEL}[/dim]")

    company_name = input("\nEnter company name: ").strip()
    if not company_name:
        console.print("[red]Company name is required.[/red]")
        return

    raw_url = input("Enter official company website URL: ").strip()
    if not raw_url:
        console.print("[red]Website URL is required.[/red]")
        return

    try:
        url = validate_url(raw_url)

        website_content, relevant_links = fetch_page_and_all_relevant_links(url)

        brochure = stream_brochure(
            company_name,
            url,
            website_content,
        )

        if not brochure.strip():
            raise RuntimeError("The model returned an empty brochure.")

        filename = save_brochure(
            company_name,
            url,
            brochure,
            relevant_links,
        )

        console.print(
            f"\n[bold green]Brochure saved successfully: {filename}[/bold green]"
        )
        console.print(
            "[dim]Open the .md file in VS Code or GitHub to view the complete "
            "formatted brochure.[/dim]"
        )

    except requests.RequestException as error:
        console.print(f"\n[bold red]Website request failed:[/bold red] {error}")
    except Exception as error:
        console.print(f"\n[bold red]Application error:[/bold red] {error}")
        console.print(
            "[yellow]Check that Ollama is running and "
            f"'{MODEL}' appears in `ollama list`.[/yellow]"
        )


if __name__ == "__main__":
    main()
