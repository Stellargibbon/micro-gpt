"""
build_corpus.py - download a batch of Project Gutenberg books, strip the
boilerplate, concatenate into one corpus file. Run once: it caches each book
so re-running only fetches what's missing. Point b8 at `corpus.txt`.
"""
import pathlib
import urllib.request

HERE = pathlib.Path(__file__).parent

BOOKS = {
    2701:  "Moby-Dick",
    1342:  "Pride and Prejudice",
    76:    "Huckleberry Finn",
    84:    "Frankenstein",
    345:   "Dracula",
    11:    "Alice in Wonderland",
    1661:  "Sherlock Holmes",
    2600:  "A Tale of Two Cities",
    120:   "Treasure Island",
}

def fetch(book_id):
    cache = HERE / f"raw_{book_id}.txt"
    if cache.exists() and cache.stat().st_size > 1000:
        return cache.read_text(encoding="utf-8", errors="ignore")
    for url in (f"https://www.gutenberg.org/files/{book_id}/{book_id}-0.txt",
                f"https://www.gutenberg.org/files/{book_id}/{book_id}.txt",
                f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt"):
        try:
            print(f"  fetch {book_id} <- {url}")
            urllib.request.urlretrieve(url, cache)
            return cache.read_text(encoding="utf-8", errors="ignore")
        except Exception as e:
            print(f"    failed: {e}")
    raise RuntimeError(f"could not fetch book {book_id}")

def strip(raw):
    s = raw.find("*** START OF")
    e = raw.find("*** END OF")
    if s != -1 and e != -1:
        return raw[s:e]
    return raw

def main():
    pieces = []
    for bid, name in BOOKS.items():
        print(f"[{name}]")
        txt = strip(fetch(bid))
        pieces.append(txt)
        print(f"  kept {len(txt):,} chars")
    corpus = "\n\n".join(pieces)
    out = HERE / "corpus.txt"
    out.write_text(corpus, encoding="utf-8")
    print(f"\n wrote {out}  {len(corpus):,} chars  {len(set(corpus))} unique")

if __name__ == "__main__":
    main()