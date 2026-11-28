"""
CodeAlpha Data Analytics Internship - TASK 3: Data Visualization
================================================================
Input : data/books_clean.csv  (created by task2_eda.py)
Output: outputs/figures/*.png  (7 charts + 1 combined dashboard)

Uses Matplotlib + Seaborn. Each chart answers one question and has a
clear title that states the insight.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # lets the script run without a display
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

IN_FILE = Path("data/books_clean.csv")
FIG_DIR = Path("outputs/figures")

sns.set_theme(style="whitegrid", palette="viridis", font_scale=1.0)
plt.rcParams["figure.dpi"] = 110
plt.rcParams["savefig.bbox"] = "tight"


def save(fig, name: str) -> None:
    fig.savefig(FIG_DIR / name, dpi=150)
    plt.close(fig)
    print(f"saved {FIG_DIR / name}")


def price_distribution(df, ax=None):
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(df["price_gbp"], bins=30, kde=True, color="#3b528b", ax=ax)
    ax.axvline(df["price_gbp"].median(), color="red", ls="--",
               label=f"Median £{df['price_gbp'].median():.2f}")
    ax.set_title("Distribution of book prices")
    ax.set_xlabel("Price (£)")
    ax.set_ylabel("Number of books")
    ax.legend()
    if standalone:
        save(fig, "01_price_distribution.png")


def rating_counts(df, ax=None):
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(7, 5))
    counts = df["rating"].value_counts().sort_index()
    sns.barplot(x=counts.index, y=counts.values, ax=ax, hue=counts.index,
                legend=False, palette="viridis")
    for i, v in enumerate(counts.values):
        ax.text(i, v, str(v), ha="center", va="bottom")
    ax.set_title("How many books at each star rating?")
    ax.set_xlabel("Star rating")
    ax.set_ylabel("Number of books")
    if standalone:
        save(fig, "02_rating_counts.png")


def top_categories(df, ax=None):
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(9, 6))
    top = df["category"].value_counts().head(10).sort_values()
    ax.barh(top.index, top.values, color=sns.color_palette("viridis", len(top)))
    ax.set_title("Top 10 categories by number of books")
    ax.set_xlabel("Number of books")
    if standalone:
        save(fig, "03_top_categories.png")


def price_by_category(df, ax=None):
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(9, 6))
    g = (df.groupby("category")["price_gbp"].agg(["mean", "count"])
           .query("count >= 10").sort_values("mean").tail(10))
    ax.barh(g.index, g["mean"], color=sns.color_palette("magma", len(g)))
    ax.set_title("Most expensive categories (avg price, min 10 books)")
    ax.set_xlabel("Average price (£)")
    if standalone:
        save(fig, "04_avg_price_by_category.png")


def price_by_rating(df, ax=None):
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=df, x="rating", y="price_gbp", hue="rating",
                legend=False, palette="viridis", ax=ax)
    ax.set_title("Price by star rating")
    ax.set_xlabel("Star rating")
    ax.set_ylabel("Price (£)")
    if standalone:
        save(fig, "05_price_by_rating_boxplot.png")


def category_rating_heatmap(df):
    top = df["category"].value_counts().head(12).index
    pivot = (df[df["category"].isin(top)]
             .pivot_table(index="category", columns="rating",
                          values="title", aggfunc="count", fill_value=0))
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(pivot, annot=True, fmt="d", cmap="YlGnBu", ax=ax)
    ax.set_title("Rating mix inside the 12 biggest categories")
    ax.set_xlabel("Star rating")
    ax.set_ylabel("")
    save(fig, "06_category_rating_heatmap.png")


def price_vs_title_length(df):
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(data=df, x="title_length", y="price_gbp", hue="rating",
                    palette="viridis", alpha=0.6, ax=ax)
    ax.set_title("Title length vs price")
    ax.set_xlabel("Title length (characters)")
    ax.set_ylabel("Price (£)")
    save(fig, "07_title_length_vs_price.png")


def dashboard(df):
    fig, axes = plt.subplots(2, 3, figsize=(20, 11))
    price_distribution(df, axes[0, 0])
    rating_counts(df, axes[0, 1])
    price_by_rating(df, axes[0, 2])
    top_categories(df, axes[1, 0])
    price_by_category(df, axes[1, 1])

    # KPI panel
    ax = axes[1, 2]
    ax.axis("off")
    kpis = [
        ("Total books", f"{len(df):,}"),
        ("Categories", f"{df['category'].nunique()}"),
        ("Average price", f"£{df['price_gbp'].mean():.2f}"),
        ("Average rating", f"{df['rating'].mean():.2f} / 5"),
        ("In stock", f"{df['in_stock'].mean() * 100:.0f}%"),
    ]
    for i, (label, value) in enumerate(kpis):
        y = 0.9 - i * 0.18
        ax.text(0.05, y, value, fontsize=26, fontweight="bold", color="#3b528b")
        ax.text(0.05, y - 0.07, label, fontsize=12, color="gray")
    ax.set_title("Key numbers")

    fig.suptitle("Books to Scrape - Dashboard", fontsize=22, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save(fig, "00_dashboard.png")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(IN_FILE)

    price_distribution(df)
    rating_counts(df)
    top_categories(df)
    price_by_category(df)
    price_by_rating(df)
    category_rating_heatmap(df)
    price_vs_title_length(df)
    dashboard(df)
    print("\nAll charts saved in", FIG_DIR)


if __name__ == "__main__":
    main()
