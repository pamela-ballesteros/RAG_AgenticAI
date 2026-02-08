import os
import time
import json
import string
import argparse
import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

INDEX_URL_TEMPLATE = "https://medlineplus.gov/ency/encyclopedia_{}.htm"
BASE = "https://medlineplus.gov"

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

def fetch(url: str) -> str:
    r = requests.get(url, timeout=25, headers=HEADERS)
    r.raise_for_status()
    return r.text

def parse_article_links(index_html: str):
    soup = BeautifulSoup(index_html, "lxml")
    urls = set()

    for a in soup.find_all("a", href=True):
        href = a["href"].strip()

        # relative like "article/000409.htm"
        if href.startswith("article/") and href.endswith(".htm"):
            urls.add(f"{BASE}/ency/{href}")

        # absolute-ish like "/ency/article/000409.htm"
        if href.startswith("/ency/article/") and href.endswith(".htm"):
            urls.add(f"{BASE}{href}")

        # full absolute
        if href.startswith("https://medlineplus.gov/ency/article/") and href.endswith(".htm"):
            urls.add(href)

    urls = sorted(urls)
    return urls

def main(letters: str = string.ascii_uppercase, limit=None, sleep_sec=0.4):
    os.makedirs("data/raw_html", exist_ok=True)

    all_urls = set()
    letters = [c.upper() for c in letters if c.isalpha()]

    print(f"[1/3] Fetching index pages for letters: {''.join(letters)}")
    for c in letters:
        index_url = INDEX_URL_TEMPLATE.format(c)
        try:
            index_html = fetch(index_url)
            urls = parse_article_links(index_html)
            all_urls.update(urls)
        except Exception as e:
            print(f"Failed index {index_url} | {e}")

    urls = sorted(all_urls)
    print(f"[2/3] Parsed {len(urls)} unique article URLs. Sample: {urls[:5]}")

    # Save full URL list
    with open("data/article_urls.json", "w", encoding="utf-8") as f:
        json.dump(urls, f, indent=2)

    if limit is not None:
        urls = urls[:limit]
    print(f"[3/3] Downloading {len(urls)} pages into data/raw_html ...")

    downloaded = 0
    for url in tqdm(urls, desc="Downloading"):
        fname = url.split("/")[-1]
        out_path = os.path.join("data/raw_html", fname)

        if os.path.exists(out_path) and os.path.getsize(out_path) > 2000:
            continue

        try:
            html = fetch(url)
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(html)
            downloaded += 1
            time.sleep(sleep_sec)
        except Exception as e:
            print(f"Failed: {url} | {e}")

    print(f"Done. Newly downloaded: {downloaded}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Scrape MedlinePlus encyclopedia pages.")
    parser.add_argument("--letters", default=string.ascii_uppercase, help="Letters to scrape, e.g. ABC or M")
    parser.add_argument("--limit", type=int, default=None, help="Optional max number of pages")
    parser.add_argument("--sleep", type=float, default=0.4, help="Sleep seconds between requests")
    args = parser.parse_args()

    main(letters=args.letters, limit=args.limit, sleep_sec=args.sleep)
