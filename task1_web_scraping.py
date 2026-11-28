"""
CodeAlpha Data Analytics Internship - TASK 1: Web Scraping
===========================================================
Scrapes the practice site https://books.toscrape.com (built for scraping
practice) and builds a custom dataset of ~1000 books:

    title, category, price_gbp, rating (1-5), in_stock, product_url

How it works
  1. Open the home page and read the list of book categories.
  2. For each category, walk through every page (follow the "next" button).
  3. For each book card, parse the HTML with BeautifulSoup.
  4. Save everything to data/books.csv

Run:  python task1_web_scraping.py
"""

import re
import sys
import time
from pathlib import Path
from urllib.parse import urljoin

import pandas as pd
import requests
from bs4 import BeautifulSoup

BASE_URL = "https://books.toscrape.com/"
OUT_FILE = Path("data/books.csv")
DELAY = 0.3  # seconds between requests - be polite to the server

RATING_MAP = {"One": 1, "Two": 2, "Three": 3, "Four": 4, "Five": 5}
HEADERS = {"User-Agent": "Mozilla/5.0 (CodeAlpha internship learning project)"}


def get_soup(session: requests.Session, url: str) -> BeautifulSoup:
    """Download a page and return it as a BeautifulSoup object."""
    resp = session.get(url, headers=HEADERS, timeout=20)
    resp.raise_for_status()
    resp.encoding = "utf-8"  # avoids the 'Â£' encoding problem
    return BeautifulSoup(resp.text, "html.parser")


def get_categories(soup: BeautifulSoup) -> list[tuple[str, str]]:
    """Return [(category_name, category_url), ...] from the sidebar."""
    links = soup.select("div.side_categories ul li ul li a")
    return [(a.get_text(strip=True), urljoin(BASE_URL, a["href"])) for a in links]


def parse_book(card, page_url: str, category: str) -> dict:
    """Turn one <article class='product_pod'> into a dictionary."""
    link = card.h3.a
    price_text = card.select_one("p.price_color").get_text(strip=True)
    price = float(re.sub(r"[^\d.]", "", price_text))  # '£51.77' -> 51.77

    rating_word = card.select_one("p.star-rating")["class"][1]  # e.g. 'Three'
    availability = card.select_one("p.availability").get_text(strip=True)

    return {
        "title": link["title"],
        "category": category,
        "price_gbp": price,
        "rating": RATING_MAP.get(rating_word),
        "in_stock": "in stock" in availability.lower(),
        "product_url": urljoin(page_url, link["href"]),
    }


def scrape_category(session, name: str, url: str) -> list[dict]:
    """Scrape every page of one category."""
    books = []
    while url:
        soup = get_soup(session, url)
        for card in soup.select("article.product_pod"):
            books.append(parse_book(card, url, name))
        nxt = soup.select_one("li.next a")  # pagination
        url = urljoin(url, nxt["href"]) if nxt else None
        time.sleep(DELAY)
    return books


def main() -> None:
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    session = requests.Session()

    try:
        home = get_soup(session, BASE_URL)
    except requests.RequestException as exc:
        sys.exit(f"Could not reach {BASE_URL}: {exc}\nCheck your internet connection.")

    categories = get_categories(home)
    # The first sidebar link is 'Books' (all books) - skip it to avoid duplicates
    categories = [c for c in categories if c[0].lower() != "books"]
    print(f"Found {len(categories)} categories")

    all_books = []
    for i, (name, url) in enumerate(categories, 1):
        books = scrape_category(session, name, url)
        all_books.extend(books)
        print(f"[{i:>2}/{len(categories)}] {name:<22} {len(books):>4} books")

    df = pd.DataFrame(all_books).drop_duplicates(subset="product_url")
    df.to_csv(OUT_FILE, index=False, encoding="utf-8")
    print(f"\nSaved {len(df)} books to {OUT_FILE}")
    print(df.head())


if __name__ == "__main__":
    main()
