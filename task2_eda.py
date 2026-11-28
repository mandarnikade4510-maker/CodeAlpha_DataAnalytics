"""
CodeAlpha Data Analytics Internship - TASK 2: Exploratory Data Analysis (EDA)
=============================================================================
Input : data/books.csv   (created by task1_web_scraping.py)
Output: outputs/eda_report.txt, data/books_clean.csv

Follows the steps in the task sheet:
  1. Ask meaningful questions BEFORE analysing
  2. Explore structure, variables and data types
  3. Identify trends, patterns and anomalies
  4. Test hypotheses with statistics
  5. Detect data-quality problems
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

IN_FILE = Path("data/books.csv")
CLEAN_FILE = Path("data/books_clean.csv")
REPORT = Path("outputs/eda_report.txt")

lines: list[str] = []


def say(text: str = "") -> None:
    """Print and also store in the report."""
    print(text)
    lines.append(text)


def section(title: str) -> None:
    say("\n" + "=" * 70)
    say(title)
    say("=" * 70)


def main() -> None:
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(IN_FILE)

    # ------------------------------------------------------------------
    section("1. QUESTIONS WE WANT TO ANSWER")
    questions = [
        "Q1. How are book prices distributed? Are there outliers?",
        "Q2. Which categories are the most / least expensive?",
        "Q3. Is a higher price associated with a higher rating?",
        "Q4. Do average prices differ significantly between categories?",
        "Q5. Which categories have the best ratings?",
        "Q6. Is the data clean (missing values, duplicates, wrong types)?",
    ]
    for q in questions:
        say(q)

    # ------------------------------------------------------------------
    section("2. DATA STRUCTURE")
    say(f"Rows: {df.shape[0]}   Columns: {df.shape[1]}")
    say("\nColumn data types:")
    say(df.dtypes.to_string())
    say("\nFirst 5 rows:")
    say(df.head().to_string())

    # ------------------------------------------------------------------
    section("3. DATA QUALITY CHECKS")
    missing = df.isna().sum()
    say("Missing values per column:")
    say(missing.to_string())
    say(f"\nDuplicate rows: {df.duplicated().sum()}")
    say(f"Duplicate titles: {df['title'].duplicated().sum()} "
        "(same title can legitimately appear in different categories)")
    say(f"Prices <= 0: {(df['price_gbp'] <= 0).sum()}")
    say(f"Ratings outside 1-5: {(~df['rating'].between(1, 5)).sum()}")

    # Clean: drop exact duplicates and invalid rows
    clean = df.drop_duplicates().copy()
    clean = clean[(clean["price_gbp"] > 0) & clean["rating"].between(1, 5)]
    clean["title_length"] = clean["title"].str.len()
    say(f"\nRows after cleaning: {len(clean)}")

    # ------------------------------------------------------------------
    section("4. DESCRIPTIVE STATISTICS")
    say(clean[["price_gbp", "rating", "title_length"]].describe().round(2).to_string())
    say(f"\nSkewness of price: {clean['price_gbp'].skew():.2f}")
    say(f"Books in stock: {clean['in_stock'].mean() * 100:.1f}%")

    say("\nRating distribution (count):")
    say(clean["rating"].value_counts().sort_index().to_string())

    # ------------------------------------------------------------------
    section("5. OUTLIERS IN PRICE (IQR method)")
    q1, q3 = clean["price_gbp"].quantile([0.25, 0.75])
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    outliers = clean[(clean["price_gbp"] < low) | (clean["price_gbp"] > high)]
    say(f"Q1={q1:.2f}  Q3={q3:.2f}  IQR={iqr:.2f}  fences=({low:.2f}, {high:.2f})")
    say(f"Outliers found: {len(outliers)}")

    # ------------------------------------------------------------------
    section("6. CATEGORY ANALYSIS")
    cat = (
        clean.groupby("category")
        .agg(books=("title", "count"),
             avg_price=("price_gbp", "mean"),
             avg_rating=("rating", "mean"))
        .round(2)
        .sort_values("avg_price", ascending=False)
    )
    say("Top 5 most expensive categories (avg price):")
    say(cat.head(5).to_string())
    say("\nTop 5 cheapest categories:")
    say(cat.tail(5).to_string())
    say("\nTop 5 best-rated categories (min 10 books):")
    say(cat[cat["books"] >= 10].sort_values("avg_rating", ascending=False)
        .head(5).to_string())

    # ------------------------------------------------------------------
    section("7. HYPOTHESIS TESTS")

    # H1: price and rating are correlated (Spearman - works for ordinal data)
    rho, p = stats.spearmanr(clean["price_gbp"], clean["rating"])
    say("H1: Price is correlated with rating")
    say(f"   Spearman rho = {rho:.3f}, p-value = {p:.4f}")
    say("   -> " + ("Significant correlation." if p < 0.05
                    else "No significant correlation (fail to reject H0)."))

    # H2: mean price differs between categories (Kruskal-Wallis, non-parametric)
    groups = [g["price_gbp"].values for _, g in clean.groupby("category")
              if len(g) >= 5]
    h, p2 = stats.kruskal(*groups)
    say("\nH2: Prices differ between categories")
    say(f"   Kruskal-Wallis H = {h:.2f}, p-value = {p2:.4f}")
    say("   -> " + ("Prices DO differ by category." if p2 < 0.05
                    else "No significant difference."))

    # H3: in-stock books cost the same as out-of-stock ones
    if clean["in_stock"].nunique() == 2:
        a = clean.loc[clean["in_stock"], "price_gbp"]
        b = clean.loc[~clean["in_stock"], "price_gbp"]
        u, p3 = stats.mannwhitneyu(a, b)
        say("\nH3: In-stock vs out-of-stock books have different prices")
        say(f"   Mann-Whitney U = {u:.0f}, p-value = {p3:.4f}")
    else:
        say("\nH3 skipped: all books have the same stock status.")

    # ------------------------------------------------------------------
    section("8. KEY FINDINGS (edit these after you read your own results!)")
    say(f"- The dataset has {len(clean)} books across {clean['category'].nunique()} categories.")
    say(f"- Average price is GBP {clean['price_gbp'].mean():.2f}; "
        f"median GBP {clean['price_gbp'].median():.2f}.")
    say(f"- Most common rating: {clean['rating'].mode()[0]} stars.")
    say(f"- Most expensive category: {cat.index[0]} (GBP {cat.iloc[0]['avg_price']}).")
    say(f"- Price vs rating Spearman rho = {rho:.2f} "
        f"({'weak/no' if abs(rho) < 0.3 else 'notable'} relationship).")

    clean.to_csv(CLEAN_FILE, index=False)
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved cleaned data -> {CLEAN_FILE}\nSaved report      -> {REPORT}")


if __name__ == "__main__":
    main()
