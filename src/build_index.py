import os, json
from bs4 import BeautifulSoup
from utils import clean_whitespace

RAW_DIR = "data/raw_html"
OUT_FILE = "data/cleaned_jsonl/articles.jsonl"

def extract_text(html: str):
    soup = BeautifulSoup(html, "lxml")

    # title
    title = soup.title.get_text(" ", strip=True) if soup.title else "Untitled"

    # remove scripts/styles/nav
    for tag in soup(["script", "style", "noscript", "header", "footer"]):
        tag.decompose()

    text = soup.get_text("\n", strip=True)
    text = clean_whitespace(text)

    return title, text

def main():
    os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)
    files = [fn for fn in os.listdir(RAW_DIR) if fn.endswith(".htm") or fn.endswith(".html")]
    print(f"Found {len(files)} raw HTML files")

    with open(OUT_FILE, "w", encoding="utf-8") as out:
        for fn in files:
            path = os.path.join(RAW_DIR, fn)
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                html = f.read()

            title, text = extract_text(html)
            url = f"https://medlineplus.gov/ency/article/{fn.replace('.html','.htm')}"
            rec = {"id": fn, "title": title, "url": url, "text": text}
            out.write(json.dumps(rec) + "\n")

    print(f"Wrote: {OUT_FILE}")

if __name__ == "__main__":
    main()
