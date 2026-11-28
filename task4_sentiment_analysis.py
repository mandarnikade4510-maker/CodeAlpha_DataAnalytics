"""
CodeAlpha Data Analytics Internship - TASK 4: Sentiment Analysis
================================================================
Classifies text as Positive / Negative / Neutral using VADER (a lexicon-based
NLP model) and detects simple emotions with a keyword lexicon.

Default data : ~100 quotes scraped from https://quotes.toscrape.com
Your own data: python task4_sentiment_analysis.py --input reviews.csv --text-col review
               (works for Amazon reviews, tweets, news headlines, etc.)

Outputs: data/sentiment_results.csv, outputs/figures/sentiment_*.png

Install:  pip install vaderSentiment
"""

import argparse
import re
import time
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import requests
import seaborn as sns
from bs4 import BeautifulSoup
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

FIG_DIR = Path("outputs/figures")
OUT_CSV = Path("data/sentiment_results.csv")
HEADERS = {"User-Agent": "Mozilla/5.0 (CodeAlpha internship learning project)"}

# Small emotion lexicon (a mini version of the idea behind NRC Emotion Lexicon).
# Extend these lists to improve coverage.
EMOTIONS = {
    "joy": {"love", "happy", "happiness", "joy", "laugh", "smile", "delight",
            "beautiful", "wonderful", "enjoy", "fun", "celebrate", "good", "great"},
    "sadness": {"sad", "cry", "tears", "lonely", "grief", "loss", "pain",
                "sorrow", "miss", "lost", "suffer", "death", "dark"},
    "anger": {"hate", "angry", "rage", "fury", "war", "fight", "destroy",
              "enemy", "cruel", "violence", "kill"},
    "fear": {"fear", "afraid", "scared", "terror", "danger", "worry", "panic",
             "anxious", "doubt", "risk"},
    "trust": {"trust", "faith", "honest", "truth", "loyal", "believe", "friend",
              "friendship", "hope", "confidence", "reliable"},
}


# ---------------------------------------------------------------- data loading
def scrape_quotes(pages: int = 10) -> pd.DataFrame:
    """Scrape quote text, author and tags from quotes.toscrape.com."""
    rows = []
    for n in range(1, pages + 1):
        url = f"https://quotes.toscrape.com/page/{n}/"
        resp = requests.get(url, headers=HEADERS, timeout=20)
        resp.raise_for_status()
        resp.encoding = "utf-8"
        soup = BeautifulSoup(resp.text, "html.parser")
        for q in soup.select("div.quote"):
            rows.append({
                "text": q.select_one("span.text").get_text(strip=True).strip("\u201c\u201d\""),
                "author": q.select_one("small.author").get_text(strip=True),
                "tags": ",".join(t.get_text() for t in q.select("a.tag")),
            })
        time.sleep(0.3)
    print(f"Scraped {len(rows)} quotes")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- analysis
def clean_text(text: str) -> str:
    text = re.sub(r"http\S+|@\w+", " ", str(text))   # remove links and mentions
    return re.sub(r"\s+", " ", text).strip()


def label_from_compound(score: float) -> str:
    """Standard VADER thresholds."""
    if score >= 0.05:
        return "Positive"
    if score <= -0.05:
        return "Negative"
    return "Neutral"


def detect_emotions(text: str) -> list[str]:
    words = set(re.findall(r"[a-z']+", text.lower()))
    return [emo for emo, vocab in EMOTIONS.items() if words & vocab]


def analyse(df: pd.DataFrame, text_col: str) -> pd.DataFrame:
    sia = SentimentIntensityAnalyzer()
    df = df.copy()
    df["clean_text"] = df[text_col].map(clean_text)
    scores = df["clean_text"].map(sia.polarity_scores)
    df["compound"] = scores.map(lambda s: s["compound"])
    df["sentiment"] = df["compound"].map(label_from_compound)
    df["emotions"] = df["clean_text"].map(lambda t: ", ".join(detect_emotions(t)))
    return df


# ---------------------------------------------------------------- charts
def make_charts(df: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    order = ["Positive", "Neutral", "Negative"]
    colors = {"Positive": "#2ca02c", "Neutral": "#999999", "Negative": "#d62728"}

    # 1. Sentiment split
    fig, ax = plt.subplots(figsize=(6, 5))
    counts = df["sentiment"].value_counts().reindex(order).fillna(0)
    ax.bar(counts.index, counts.values, color=[colors[k] for k in counts.index])
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{int(v)} ({v / len(df) * 100:.0f}%)", ha="center", va="bottom")
    ax.set_title("Overall sentiment")
    ax.set_ylabel("Number of texts")
    fig.savefig(FIG_DIR / "sentiment_1_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Score histogram
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(df["compound"], bins=25, kde=True, color="#3b528b", ax=ax)
    ax.axvline(0, color="black", ls="--")
    ax.set_title("Distribution of sentiment scores (-1 = very negative, +1 = very positive)")
    ax.set_xlabel("VADER compound score")
    fig.savefig(FIG_DIR / "sentiment_2_scores.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. Emotions
    emo = Counter(e for row in df["emotions"] for e in row.split(", ") if e)
    if emo:
        fig, ax = plt.subplots(figsize=(7, 5))
        s = pd.Series(emo).sort_values()
        ax.barh(s.index, s.values, color=sns.color_palette("viridis", len(s)))
        ax.set_title("Emotions detected (keyword lexicon)")
        ax.set_xlabel("Number of texts")
        fig.savefig(FIG_DIR / "sentiment_3_emotions.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # 4. Most positive / negative authors (only for the quotes dataset)
    if "author" in df.columns:
        g = df.groupby("author")["compound"].agg(["mean", "count"]).query("count >= 3")
        if len(g) >= 4:
            g = g.sort_values("mean")
            pick = pd.concat([g.head(5), g.tail(5)])
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.barh(pick.index, pick["mean"],
                    color=["#d62728" if v < 0 else "#2ca02c" for v in pick["mean"]])
            ax.set_title("Authors with the most negative / positive quotes (min 3 quotes)")
            ax.set_xlabel("Average sentiment score")
            fig.savefig(FIG_DIR / "sentiment_4_authors.png", dpi=150, bbox_inches="tight")
            plt.close(fig)

    # 5. Sentiment by tag (quotes dataset)
    if "tags" in df.columns:
        tagged = df.assign(tag=df["tags"].str.split(",")).explode("tag")
        tagged = tagged[tagged["tag"].fillna("") != ""]
        g = tagged.groupby("tag")["compound"].agg(["mean", "count"]).query("count >= 4")
        if len(g) >= 3:
            g = g.sort_values("mean")
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.barh(g.index, g["mean"],
                    color=["#d62728" if v < 0 else "#2ca02c" for v in g["mean"]])
            ax.set_title("Average sentiment by tag (min 4 quotes)")
            ax.set_xlabel("Average sentiment score")
            fig.savefig(FIG_DIR / "sentiment_5_tags.png", dpi=150, bbox_inches="tight")
            plt.close(fig)
    print("Charts saved in", FIG_DIR)


# ---------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", help="CSV file with your own text data")
    parser.add_argument("--text-col", default="text", help="column holding the text")
    args = parser.parse_args()

    df = pd.read_csv(args.input) if args.input else scrape_quotes()
    result = analyse(df, args.text_col)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUT_CSV, index=False)

    print("\nSentiment counts:")
    print(result["sentiment"].value_counts().to_string())
    print(f"\nAverage compound score: {result['compound'].mean():.3f}")
    print("\nMost positive:")
    print(result.nlargest(3, "compound")[[args.text_col if args.input else "text", "compound"]].to_string(index=False))
    print("\nMost negative:")
    print(result.nsmallest(3, "compound")[[args.text_col if args.input else "text", "compound"]].to_string(index=False))

    make_charts(result)
    print("Saved results ->", OUT_CSV)


if __name__ == "__main__":
    main()
