# CodeAlpha Data Analytics Internship - Month 1

**Intern:** YOUR NAME
**LinkedIn video:** PASTE YOUR LINKEDIN POST LINK HERE

This project completes all four Data Analytics tasks. Tasks 1 to 3 use one
dataset of books scraped from a practice website. Task 4 analyses the sentiment
of scraped quotes.

**Tools used:** Python, requests, BeautifulSoup, pandas, SciPy, Matplotlib,
Seaborn, VADER sentiment.

## Project files

| Task | File | What it produces |
|------|------|------------------|
| 1. Web Scraping | `task1_web_scraping.py` | `data/books.csv` |
| 2. Exploratory Data Analysis | `task2_eda.py` | `outputs/eda_report.txt`, `data/books_clean.csv` |
| 3. Data Visualization | `task3_visualization.py` | charts in `outputs/figures/` |
| 4. Sentiment Analysis | `task4_sentiment_analysis.py` | `data/sentiment_results.csv` and sentiment charts |

## How to run

```bash
pip install -r requirements.txt
python task1_web_scraping.py
python task2_eda.py
python task3_visualization.py
python task4_sentiment_analysis.py
```

---

## Task 1: Web Scraping

**Goal:** Build a custom dataset from a public website.

**What I did:** I used Python with `requests` and `BeautifulSoup` to scrape
https://books.toscrape.com. The script opens every category, follows the
"next page" links, and reads each book's title, category, price, star rating
and stock status.

**Result:** A dataset of **1,000 books across 50 categories**, saved as
`data/books.csv`.

**Note:** Some category names are odd, such as "Default" (152 books) and
"Add a comment" (67 books). This comes from how the website labels its books.

---

## Task 2: Exploratory Data Analysis (EDA)

**Questions I asked:**
1. How are prices distributed, and are there outliers?
2. Which categories are the most and least expensive?
3. Is a higher price linked to a higher rating?
4. Do average prices differ between categories?
5. Is the data clean?

**Findings:**
- **Data quality:** The data is clean. There are no missing values, no duplicate
  rows, no invalid prices and no invalid ratings.
- **Price:** The average price is **£35.07** and the median is **£35.98**.
  Prices range from £10.00 to £59.99. The skewness is -0.04, so prices are
  spread almost symmetrically. No outliers were found (IQR method).
- **Ratings:** The ratings are spread fairly evenly: 1 star = 226 books,
  2 stars = 196, 3 stars = 203, 4 stars = 179, 5 stars = 196.
- **Price vs rating:** There is no relationship. Spearman correlation = 0.029
  and p-value = 0.36, which is not significant.
- **Price by category:** Average prices do not differ significantly between
  categories (Kruskal-Wallis p-value = 0.95).
- **Best-rated category:** Among categories with at least 10 books, Poetry has
  the highest average rating (3.53).
- **Small categories:** Many categories have only 1 to 3 books, for example
  Suspense and Crime. Their averages are not reliable, so I do not draw
  conclusions from them.
- **Stock:** All 1,000 books are in stock, so the stock comparison test was
  skipped.

**Limitation:** The website is a practice site, and its ratings and prices
look randomly assigned. This explains why price and rating are not related.

---

## Task 3: Data Visualization

### Dashboard
![Dashboard](outputs/figures/00_dashboard.png)

The dashboard combines the main charts and key numbers on one page.

### Insights from each chart

**1. Price distribution** (`01_price_distribution.png`)
Book prices run from £10 to £60 and are spread across the whole range. The
mean (£35.07) and median (£35.98) are close, so there is no group of unusually
cheap or expensive books.

![Price distribution](outputs/figures/01_price_distribution.png)

**2. Rating counts** (`02_rating_counts.png`)
All five star ratings have similar counts (179 to 226). 1 star is slightly
the most common, but there is no strong preference for high or low ratings.

![Rating counts](outputs/figures/02_rating_counts.png)

**3. Top categories** (`03_top_categories.png`)
A few categories hold most of the books. The 10 largest categories contain
668 of the 1,000 books (67%), led by Default (152), Nonfiction (110) and
Sequential Art (75).

![Top categories](outputs/figures/03_top_categories.png)

**4. Average price by category** (`04_avg_price_by_category.png`)
This chart only includes categories with at least 10 books, so the averages
are reliable. The averages are fairly close to each other, which matches the
statistical test showing no significant price difference between categories.

![Average price by category](outputs/figures/04_avg_price_by_category.png)

**5. Price by rating** (`05_price_by_rating_boxplot.png`)
The boxes for each star rating sit at similar heights. A higher rating does
not mean a higher price, which matches the correlation of 0.029.

![Price by rating](outputs/figures/05_price_by_rating_boxplot.png)

**6. Category and rating heatmap** (`06_category_rating_heatmap.png`)
This shows how many books each large category has at each star rating. Darker
cells mean more books, and larger categories naturally have darker cells.
No category is dominated by only high or only low ratings.

![Category rating heatmap](outputs/figures/06_category_rating_heatmap.png)

**7. Title length vs price** (`07_title_length_vs_price.png`)
Each dot is one book. Title length ranges from 2 to 204 characters, and the
dots form a cloud with no clear trend, so title length does not help predict
price.

![Title length vs price](outputs/figures/07_title_length_vs_price.png)

---

## Task 4: Sentiment Analysis

**Goal:** Classify text as positive, negative or neutral.

**What I did:** I scraped 100 quotes from https://quotes.toscrape.com and
scored each one with VADER, a lexicon-based NLP tool. The score (compound)
goes from -1 (very negative) to +1 (very positive). A score of 0.05 or above
is positive, -0.05 or below is negative, and anything in between is neutral.
I also used a small emotion word list to detect joy, sadness, anger, fear and
trust.

**Results:**

| Sentiment | Number of quotes |
|-----------|------------------|
| Positive  | 50 |
| Negative  | 29 |
| Neutral   | 21 |

The average score is **0.188**, so the quotes lean slightly positive overall.

![Sentiment distribution](outputs/figures/sentiment_1_distribution.png)
![Sentiment scores](outputs/figures/sentiment_2_scores.png)
![Emotions](outputs/figures/sentiment_3_emotions.png)
![Authors](outputs/figures/sentiment_4_authors.png)
![Tags](outputs/figures/sentiment_5_tags.png)

**Limitation:** VADER matches words and does not understand context.
For example, "To love at all is to be vulnerable..." is a warning about
heartbreak, but it scored 0.95 because it contains words like "love". And
"The fear of death follows from the fear of life..." is a philosophical
thought, but it scored -0.92 because of the words "fear" and "death".
A machine-learning model could handle context better.

---

## Conclusion

- I built a 1,000-book dataset by scraping, cleaned it, and analysed it.
- Price, rating and category are statistically independent in this dataset.
- Visualizations showed how books are spread across prices, ratings and
  categories.
- Sentiment analysis showed the quotes lean positive, and also showed the
  limits of word-based methods.
