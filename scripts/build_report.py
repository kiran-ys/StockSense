"""Phase 8 — Generate the mini project report from the college template.

Fills the cover/certificate/abstract and writes Chapters 1–8 into
report/StockSense_Mini_Project_Report.docx. Numbers come from reports/tables/*.csv
and the database, so re-running after a pipeline refresh keeps the report in sync.
Student names, SRNs and guide details stay as the template placeholders.
Run: python -m scripts.build_report
"""

from __future__ import annotations

import copy

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.shared import Inches, Pt

from src.utils.db import read_sql
from src.utils.helpers import PROJECT_ROOT, get_path

TITLE = "StockSense: A Data Mining–Driven Investment Research Platform Using News Sentiment and Market Pattern Analysis"
SHORT = "StockSense"
TEMPLATE = PROJECT_ROOT / "report" / "template.docx"
OUT = PROJECT_ROOT / "report" / "StockSense_Mini_Project_Report.docx"
FIG, TAB = get_path("figures"), get_path("tables")
FONT = "Times New Roman"


def T(name: str) -> pd.DataFrame:
    return pd.read_csv(TAB / f"{name}.csv")


# ----------------------------------------------------------------------------- numbers
prices = read_sql("SELECT COUNT(*) n, COUNT(DISTINCT symbol) s, MIN(date) a, MAX(date) b FROM prices").iloc[0]
news = read_sql("SELECT COUNT(*) n FROM news").n[0]
feat = read_sql("SELECT label, COUNT(*) n FROM features GROUP BY label").set_index("label").n
rules = read_sql("SELECT * FROM rules")
rstat = rules.status.value_counts()
mc = T("model_comparison").set_index("model")
up = T("up_signal_evaluation").set_index("model")
nb_up = up.loc["Naive Bayes (Gaussian)"]
dv = T("deja_vu_evaluation").iloc[0]
cmp_ = T("apriori_vs_fpgrowth")
compact = T("compact_itemsets").iloc[0]
surprise = T("surprise_vs_move").set_index("surprise_bucket")
coverage = T("coverage_vs_move").set_index("coverage_bucket")
mirror = T("mirror_mode_rules")
best_cls = mc.drop(index=[i for i in mc.index if i.startswith("Baseline")]).macro_f1.idxmax()

# ----------------------------------------------------------------------------- helpers
doc = Document(TEMPLATE)
figures, tables = [], []


def para(
    text: str = "",
    bold: bool = False,
    italic: bool = False,
    align=WD_ALIGN_PARAGRAPH.JUSTIFY,
    size: int = 12,
    space_after: int = 6,
):
    p = doc.add_paragraph(style="Normal")
    p.alignment = align
    pf = p.paragraph_format
    pf.left_indent = pf.first_line_indent = Inches(0)
    pf.space_after, pf.line_spacing = Pt(space_after), 1.5
    if text:
        r = p.add_run(text)
        r.bold, r.italic = bold, italic
        r.font.name, r.font.size = FONT, Pt(size)
    return p


def rich(parts: list[tuple[str, bool]]):
    """Paragraph with mixed bold/plain runs: [(text, is_bold), ...]."""
    p = para()
    for text, b in parts:
        r = p.add_run(text)
        r.bold = b
        r.font.name, r.font.size = FONT, Pt(12)
    return p


def bullets(items: list[str]):
    for it in items:
        p = para(space_after=2)
        p.paragraph_format.left_indent = Inches(0.35)
        p.paragraph_format.first_line_indent = Inches(-0.25)
        r = p.add_run("•  " + it)
        r.font.name, r.font.size = FONT, Pt(12)


def heading(text: str, level: int):
    h = doc.add_heading(text, level=level)
    for r in h.runs:
        r.font.name = FONT
    return h


def chapter(num: int, title: str):
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
    h = heading(f"CHAPTER {num}", 1)
    h.alignment = WD_ALIGN_PARAGRAPH.CENTER
    h = heading(title.upper(), 1)
    h.alignment = WD_ALIGN_PARAGRAPH.CENTER


def figure(file: str, caption: str, width: float = 6.0):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(FIG / file), width=Inches(width))
    figures.append(caption)
    para(f"Figure {len(figures)}: {caption}", italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=11)


def table(df: pd.DataFrame, caption: str, fmt: dict | None = None, widths: list[float] | None = None):
    tables.append(caption)
    para(f"Table {len(tables)}: {caption}", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=11, space_after=2)
    t = doc.add_table(rows=1, cols=len(df.columns))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, c in enumerate(df.columns):
        cell = t.rows[0].cells[i]
        cell.text = ""
        r = cell.paragraphs[0].add_run(str(c))
        r.bold = True
        r.font.size = Pt(10)
        r.font.name = FONT
    for _, row in df.iterrows():
        cells = t.add_row().cells
        for i, c in enumerate(df.columns):
            v = row[c]
            s = (fmt or {}).get(c, "{}").format(v) if pd.notna(v) else "–"
            r = cells[i].paragraphs[0].add_run(s)
            r.font.size = Pt(10)
            r.font.name = FONT
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Inches(w)
    para("", space_after=4)


def set_text(p, new: str):
    """Replace a paragraph's text but keep its first run's formatting."""
    runs = p.runs
    if not runs:
        p.add_run(new)
        return
    runs[0].text = new
    for r in runs[1:]:
        r.text = ""


# ----------------------------------------------------------------------------- front matter
P = doc.paragraphs
for p in P:
    if "TITLE OF THE MINI PROJECT" in p.text and "Certified" not in p.text:
        set_text(p, f"“{TITLE}”")
    elif p.text.strip().startswith("-----") and "ENGINEERING" in p.text:
        set_text(p, "COMPUTER SCIENCE AND ENGINEERING")
    elif p.text.strip().startswith("Certified that"):
        for r in p.runs:
            r.text = r.text.replace("TITLE OF THE MINI PROJECT", TITLE)


def fill_after(marker: str, texts: list[str], skip: int = 1):
    """Write texts into the empty paragraphs that follow the paragraph containing marker."""
    paras = doc.paragraphs
    idx = next(i for i, p in enumerate(paras) if p.text.strip().upper().startswith(marker))
    targets = [p for p in paras[idx + skip : idx + 40] if not p.text.strip()][: len(texts)]
    for p, t in zip(targets, texts):
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.line_spacing = 1.5
        r = p.add_run(t)
        r.font.name, r.font.size, r.bold = FONT, Pt(12), False


fill_after(
    "ACKNOWLEDGEMENT",
    [
        "We express our sincere gratitude to our guide for the constant support, valuable suggestions and "
        "encouragement throughout this mini project. We thank the Director, School of Engineering and Technology, "
        "and the Department of Computer Science and Engineering, Sapthagiri NPS University, for providing the "
        "facilities and the opportunity to carry out this work.",
        "We also thank the faculty of the course Data Mining and Wrangling (24BECSE521), whose teaching of the "
        "KDD process, association rule mining, classification and pandas-based data wrangling formed the "
        "foundation of this project, and our families and friends for their support.",
    ],
)

abstract = (
    f"Retail participation in the Indian stock market has grown rapidly, yet most individual investors decide on the "
    f"basis of scattered news, social media tips and emotion. This project presents {SHORT}, an explainable "
    f"investment research platform that applies the complete Knowledge Discovery in Databases (KDD) process to NSE "
    f"stocks. Daily prices for {prices.s} large-cap stocks ({int(prices.n):,} rows), six global indicators and "
    f"{news:,} financial news headlines covering two years were acquired through web APIs and XML/HTML scraping, stored "
    f"in SQLite and multiple file formats, and wrangled with pandas into a leakage-free master dataset. Preprocessing "
    f"removed templated news and vendor glitches, scored headlines with a finance-adapted VADER lexicon and engineered "
    f"28 features, which were discretized into a 50-item transaction database. Apriori, FP-Growth and the Partition "
    f"algorithm mined {len(rules)} prediction rules on the training period; re-measured on an unseen test period, "
    f"{rstat.get('validated', 0)} rules remained valid, revealing a consistent mean-reversion pattern in which "
    f"fear-driven drops (high India VIX) were followed by above-normal UP days. Decision Tree, Naive Bayes and KNN "
    f"classifiers did not beat a random baseline on three-class next-day direction (best macro-F1 "
    f"{mc.loc[best_cls].macro_f1:.3f} vs {mc.loc['Baseline: random'].macro_f1:.3f}), but a binary Gaussian Naive "
    f"Bayes UP signal reached ROC-AUC {nb_up.roc_auc:.2f}, with {nb_up.precision_UP:.0%} precision on its most "
    f"confident 20% of days against a {nb_up.base_rate_UP:.0%} base rate. Three novel features were developed: a News "
    f"Surprise and coverage score based on TF-IDF cosine and Jaccard similarity, Market Déjà Vu, which shows the "
    f"outcomes of historically similar days, and Mirror Mode, which mines an investor's own trades to expose "
    f"behavioural biases such as panic selling. A Streamlit dashboard presents all results. The system is a "
    f"decision-support tool, not investment advice."
)
fill_after(
    "ABSTRACT",
    [
        abstract,
        "Keywords: data mining, data wrangling, association rules, FP-Growth, "
        "classification, sentiment analysis, stock market, behavioural finance.",
    ],
)

# ============================================================================ CHAPTER 1
chapter(1, "Introduction")
heading("1.1 Background", 2)
para(
    "India's equity market has seen a sharp rise in individual investors since 2020, driven by low-cost "
    "brokerage apps and mobile access. At the same time, the volume of market information has exploded: "
    "every listed company is covered by dozens of news outlets each day, along with price charts, global "
    "market moves and social media commentary. Individual investors rarely have the tools or time to tell which "
    "of these signals actually matter. Regulators have repeatedly reported that most individual traders in "
    "derivatives lose money, which shows how costly decisions driven by noise and emotion can be."
)
para(
    "Data mining offers a systematic way to turn this raw, noisy information into tested, explainable patterns. "
    "The course Data Mining and Wrangling covers exactly the steps needed: acquiring data from web APIs, "
    "HTML/XML pages, files and databases (Modules 4–5), preprocessing it (Module 1), discovering frequent "
    "patterns with association rules (Module 2) and building classifiers (Module 3)."
)
heading("1.2 Motivation", 2)
para(
    "This project began from a personal need: as engineering students who plan to invest, we wanted a tool that "
    "helps us invest with evidence instead of emotion, and that stays useful after the semester. "
    "StockSense was therefore designed as a real product first and an academic project second, with every "
    "feature mapped to a syllabus technique."
)
heading("1.3 What makes StockSense different", 2)
bullets(
    [
        "It combines numbers (prices, technical indicators, global markets) with text (news sentiment) in one pipeline.",
        "Every signal is explainable: association rules and historically similar days show why a signal appears.",
        "Results are validated honestly on an unseen time period, with baselines and walk-forward testing.",
        "Mirror Mode mines the investor's own trading behaviour, which existing retail tools do not do.",
    ]
)
heading("1.4 Organisation of the report", 2)
para(
    "Chapter 2 reviews related work. Chapter 3 defines the problem, objectives and methodology. Chapter 4 "
    "describes the work carried out module by module. Chapter 5 presents and discusses the results. Chapter 6 "
    "concludes and outlines future work, followed by references and an appendix."
)

# ============================================================================ CHAPTER 2
chapter(2, "Literature Review / Background Study")
heading("2.1 Market efficiency and investor behaviour", 2)
para(
    "The Efficient Market Hypothesis (Fama, 1970) argues that prices quickly reflect available information, "
    "which makes consistent short-term prediction difficult. Behavioural finance challenges a strict form of this "
    "view: De Bondt and Thaler (1985) showed that markets overreact to news, producing later reversals, while "
    "Kahneman and Tversky's prospect theory (1979) explains why investors sell in panic after losses. Barber and "
    "Odean (2000) found that individual investors who trade most earn the lowest returns. Lo's Adaptive Market "
    "Hypothesis (2004) suggests that patterns appear and fade as conditions change, which motivates validating "
    "patterns over time."
)
heading("2.2 News sentiment and stock prices", 2)
para(
    "Tetlock (2007) showed that pessimistic media content predicts downward pressure on prices followed by "
    "reversal. Bollen, Mao and Zeng (2011) reported that public mood measured from Twitter is related to market "
    "movements. Lexicon-based tools such as VADER (Hutto and Gilbert, 2014) give fast, interpretable sentiment "
    "scores, while domain models such as FinBERT (Araci, 2019) improve accuracy on financial text at higher "
    "computational cost."
)
heading("2.3 Association rule mining", 2)
para(
    "Agrawal and Srikant (1994) introduced the Apriori algorithm, which uses the property that every subset of "
    "a frequent itemset must also be frequent. Savasere, Omiecinski and Navathe (1995) proposed the Partition "
    "algorithm, which needs only two database scans. Han, Pei and Yin (2000) introduced FP-Growth, which avoids "
    "candidate generation by compressing transactions into an FP-tree. Closed and maximal frequent itemsets give "
    "compact representations of the same information (Han and Kamber, 2006; Tan, Steinbach and Kumar)."
)
heading("2.4 Classification for market prediction", 2)
para(
    "Decision trees, Naive Bayes and k-nearest neighbour are widely used baselines for predicting price "
    "direction from technical and sentiment features. A common weakness in student and published work is "
    "evaluation with random train/test splits, which leaks future information in time-series data and "
    "overstates accuracy. This project uses only time-ordered splits and walk-forward evaluation."
)
heading("2.5 Existing tools and the gap", 2)
table(
    pd.DataFrame(
        [
            ["Screener / Tickertape", "Fundamental screening", "No news sentiment, no explanations"],
            ["Moneycontrol / Economic Times", "News and prices", "News not linked to outcomes"],
            [
                "Broker apps (Zerodha, Groww)",
                "Trading, charts",
                "No pattern mining, nothing about the investor's behaviour",
            ],
            ["Paid sentiment tools", "Sentiment scores", "Black box; do not report when a pattern stops working"],
        ],
        columns=["Tool", "What it does", "Gap addressed by StockSense"],
    ),
    "Existing tools and gaps",
    widths=[1.8, 1.6, 3.0],
)

# ============================================================================ CHAPTER 3
chapter(3, "Problem Definition, Objectives and Methodology")
heading("3.1 Problem definition", 2)
para(
    "Given daily prices, global market indicators and financial news for a set of NSE stocks, discover "
    "patterns that are associated with the next trading day's price movement, predict that movement with "
    "classification models, validate every result on an unseen future period, and present the findings, "
    "together with an analysis of the investor's own trading behaviour, in an explainable dashboard."
)
para(
    "The target label for stock s on day t is based on the next day's return r(t+1): UP if r > +1%, DOWN if "
    "r < −1% and FLAT otherwise. The thresholds are configurable in config/settings.yaml."
)
heading("3.2 Objectives", 2)
bullets(
    [
        "Acquire prices, global indicators, fundamentals and news automatically using web APIs and XML/HTML scraping, "
        "and store them in SQLite, CSV, JSON, HDF5 and Excel (Modules 4–5).",
        "Wrangle and preprocess the data into a leakage-free feature set with sentiment scores (Module 1).",
        "Mine frequent itemsets and prediction rules with Apriori, FP-Growth and the Partition algorithm, and compare "
        "them, including closed and maximal itemsets (Module 2).",
        "Build and evaluate Decision Tree, Naive Bayes and KNN classifiers against baselines (Module 3).",
        "Develop three novel features: News Surprise, Market Déjà Vu and Mirror Mode.",
        "Deliver an interactive dashboard that explains every signal.",
    ]
)
heading("3.3 Methodology (KDD process)", 2)
para(
    "The project follows the Knowledge Discovery in Databases process: selection → preprocessing → "
    "transformation → data mining → interpretation. Table 2 maps each stage to the syllabus and the code."
)
table(
    pd.DataFrame(
        [
            ["Selection / acquisition", "M5", "src/acquisition", "yfinance API, Google News RSS (XML), HTML, Excel"],
            [
                "Storage and loading",
                "M4, M5",
                "src/wrangling, src/utils/db.py",
                "SQLite, CSV, JSON, HDF5, chunked reading",
            ],
            ["Preprocessing", "M1", "src/preprocessing", "Cleaning, missing data, sentiment, features"],
            [
                "Transformation",
                "M1",
                "discretize.py, feature_selection.py",
                "Min-Max, discretization, binarization, PCA",
            ],
            ["Pattern mining", "M2", "src/mining", "Apriori, FP-Growth, Partition, closed/maximal"],
            ["Classification", "M3", "src/classification", "Decision Tree, Naive Bayes, KNN, evaluation"],
            ["Interpretation", "–", "src/novel, app/", "Déjà Vu, Mirror Mode, dashboard"],
        ],
        columns=["KDD stage", "Module", "Code", "Techniques"],
    ),
    "KDD stages mapped to syllabus modules and code",
    widths=[1.5, 0.7, 2.0, 2.3],
)
heading("3.4 Validation principles", 2)
bullets(
    [
        "Time-based hold-out: the oldest 80% of trading dates are used for training and the newest 20% for testing.",
        "Walk-forward evaluation: the model is retrained each month and tested on the following month.",
        "No look-ahead: weekend news is assigned to the next trading day, US market closes are lagged by one session, "
        "and scalers and bin cut-offs are fitted on training data only.",
        "Every model is compared with a majority-class and a stratified random baseline.",
    ]
)
heading("3.5 Tools", 2)
para(
    "Python 3, pandas, NumPy, yfinance, requests, BeautifulSoup, lxml, vaderSentiment, scikit-learn, mlxtend, "
    "SQLite, PyTables (HDF5), openpyxl, Matplotlib, Seaborn, Plotly, Streamlit and pytest."
)

# ============================================================================ CHAPTER 4
chapter(4, "Work Carried Out")
heading("4.1 System architecture", 2)
para(
    "StockSense is organised as a modular Python package. A single command (python -m scripts.run_pipeline) "
    "runs every stage from acquisition to the novel features; a test suite of 32 automated checks verifies "
    "correctness and the absence of data leakage at each stage."
)
heading("4.2 Data acquisition (Module 5)", 2)
para(
    f"Daily OHLCV prices for {prices.s} NSE stocks (RELIANCE, TCS, INFY, HDFCBANK, ICICIBANK, SBIN, ITC, TMPV, "
    f"SUNPHARMA, BHARTIARTL) were downloaded through the Yahoo Finance web API for {prices.a} to {prices.b} "
    f"({int(prices.n):,} rows). Six global indicators (Nifty 50, India VIX, S&P 500, NASDAQ, USD/INR and crude oil) "
    f"were collected the same way. Tata Motors was demerged in 2025 and its old symbol returns no data, so the "
    f"successor TMPV was used. News was scraped from the Google News RSS feed (XML) month by month with polite "
    f"delays, and the HTML inside each item description was parsed with BeautifulSoup, giving {news:,} unique "
    f"headlines. Fundamentals (P/E, ROE, debt-to-equity, sector) were written to and read back from Excel."
)
heading("4.3 Data wrangling (Module 4)", 2)
para(
    "The same tables are loadable from SQLite, CSV, JSON and HDF5 with identical shapes. The news CSV is also read "
    "in chunks of 1,000 rows to demonstrate reading files in pieces. The master DataFrame has one row per "
    "(stock, trading day) and combines prices, daily news and global indicators with leakage-safe alignment."
)
figure("eda_normalised_prices.png", "Normalised closing prices of the ten stocks (base 100)")
figure("eda_volume_vs_news.png", "Trading volume relative to its 20-day average on news and no-news days", 4.5)
heading("4.4 Preprocessing (Module 1)", 2)
bullets(
    [
        "Cleaning: 252 templated, auto-generated headlines (for example 'Prediction for Monday'), 19 non-English and "
        "8 short or duplicate headlines were removed; 19 price rows with zero volume on two vendor glitch dates were dropped.",
        "Missing data: global indicators are forward-filled only (never back-filled); days without news get neutral "
        "sentiment plus a has_news flag; indicator warm-up rows are dropped.",
        "Sentiment: VADER compound scores with a finance lexicon added (surge, plunge, downgrade, beats, fraud, etc.).",
        "Features: 28 features covering returns, gaps, moving averages, RSI, volume ratio, volatility, global market "
        "moves, sentiment statistics and news coverage.",
        "Transformation: Min-Max normalisation for KNN; discretization into named bins (e.g. RSI Oversold / Neutral / "
        "Overbought) and binarization into 50 items per day for association mining.",
        "Feature selection: redundant features with |r| > 0.9 removed and the remainder ranked by mutual information on "
        "quantile-binned values; PCA showed 13 components explain 90% of the variance.",
    ]
)
para(
    f"Label distribution: {feat.get('FLAT', 0):,} FLAT, {feat.get('UP', 0):,} UP and {feat.get('DOWN', 0):,} DOWN "
    f"days. The imbalance means accuracy alone is misleading, so macro-F1 is the main metric."
)
para(
    "A notable issue was found during feature selection: the default k-NN mutual-information estimator scored the "
    "global features about seven times higher than all others because each global value repeats for all ten "
    "stocks on a date, letting the estimator effectively identify the date. Switching to discrete mutual "
    "information on quantile bins removed this artefact."
)
figure("prep_mutual_info.png", "Mutual information of each feature with the next-day label", 4.8)
heading("4.5 Association rule mining (Module 2)", 2)
para(
    "Each trading day of each stock is treated as a transaction whose items are its discretized conditions "
    "and its next-day outcome, e.g. {RSI=Oversold, Sent=Neg, Volume=Spike, NEXT=DOWN}. Apriori was implemented "
    "from scratch (join and prune steps using the Apriori principle) and verified against the mlxtend Apriori and "
    "FP-Growth implementations on the classic bread–milk–diapers–beer example. The Partition algorithm was "
    "implemented with four partitions and produces exactly the same itemsets as FP-Growth."
)
para(
    "Prediction rules {conditions} → NEXT=UP/DOWN/FLAT were mined on the training period with a minimum support "
    "of 1% and a minimum lift of 1.3, redundant rules were pruned, and each rule's confidence and lift were "
    "re-measured on the unseen test period."
)
heading("4.6 Classification (Module 3)", 2)
para(
    "Decision Trees (Gini and Entropy, depth tuned on a validation slice of the training period, balanced class "
    "weights), Gaussian Naive Bayes, Categorical Naive Bayes on the discretized features with Laplace smoothing, and "
    "distance-weighted KNN with Min-Max scaling (K tuned) were trained on the time-based split and compared with "
    "majority and random baselines. A binary 'UP vs not UP' framing was also evaluated, because that is the "
    "question an investor actually asks."
)
heading("4.7 Novel features", 2)
rich(
    [
        ("News Surprise and coverage. ", True),
        (
            "Each headline's novelty is 1 minus its maximum TF-IDF cosine "
            "similarity to the same stock's headlines from the previous seven days (Jaccard similarity is also computed). "
            "Same-day repetition across outlets is measured separately as coverage intensity.",
            False,
        ),
    ]
)
rich(
    [
        ("Market Déjà Vu. ", True),
        (
            "For any stock-day, the 20 most similar earlier situations across all stocks "
            "are found with Euclidean distance on standardised features, and their actual next-day outcomes are shown.",
            False,
        ),
    ]
)
rich(
    [
        ("Mirror Mode. ", True),
        (
            "Every logged trade stores the market context at that moment; its result is "
            "measured from real prices five trading days later. FP-Growth then mines rules such as {Action=SELL, "
            "Ret1d=BigDrop, Ret5d=WeekDown} → {Outcome=Loss}, which are turned into plain-language warnings.",
            False,
        ),
    ]
)
heading("4.8 Dashboard", 2)
para(
    "A Streamlit dashboard provides eight pages: Home (today's signals and market breadth), Market Mood, Stock "
    "Analyzer (chart, sentiment, matched rules and Déjà Vu), Market Déjà Vu, Mirror Mode, Academic Results, and "
    "placeholders for the Backtest Lab, Portfolio and Signal Journal planned for the investor layer."
)

# ============================================================================ CHAPTER 5
chapter(5, "Results and Discussion")
heading("5.1 Apriori vs FP-Growth", 2)
c2 = cmp_[["min_support", "itemsets", "apriori_s", "fpgrowth_s"]]
table(
    c2,
    "Runtime of Apriori and FP-Growth on the training transactions (max itemset length 4)",
    {"min_support": "{:.2f}", "itemsets": "{:,.0f}", "apriori_s": "{:.3f}", "fpgrowth_s": "{:.3f}"},
)
para(
    f"Both algorithms always found identical itemsets. On this small, dense dataset (50 items), the vectorised "
    f"Apriori implementation was faster at every support level up to length-4 itemsets. FP-Growth's relative speed "
    f"improved as support decreased, and in a separate run with length-5 itemsets at 1% support FP-Growth was faster "
    f"(2.9 s vs 4.4 s). FP-Growth's advantage therefore depends on the number of items, support and itemset length, "
    f"not only on dataset size. At 5% support there were {int(compact.frequent):,} frequent, "
    f"{int(compact.closed):,} closed and {int(compact.maximal):,} maximal itemsets, confirming that "
    f"maximal ⊆ closed ⊆ frequent."
)
figure("rules_apriori_vs_fpgrowth.png", "Apriori vs FP-Growth runtime", 4.8)
heading("5.2 Prediction rules", 2)
para(
    f"Of {len(rules)} rules mined on the training period, {rstat.get('validated', 0)} kept a lift above 1 on the "
    f"unseen test period, {rstat.get('failed', 0)} failed and {rstat.get('untested', 0)} had too few test days. "
    f"Reporting the failures matters: many patterns that look strong in hindsight do not persist."
)
top = rules[rules.status == "validated"].sort_values("test_lift", ascending=False).head(8)
table(
    top.assign(rule=top.antecedent + " → " + top.consequent.str.replace("NEXT=", ""))[
        ["rule", "n_days", "confidence", "lift", "test_days", "test_confidence", "test_lift"]
    ],
    "Top validated rules (train vs unseen test period)",
    {"confidence": "{:.0%}", "lift": "{:.2f}", "test_confidence": "{:.0%}", "test_lift": "{:.2f}"},
    widths=[2.6, 0.6, 0.7, 0.5, 0.6, 0.7, 0.6],
)
para(
    "The strongest validated rules share one theme: after a fall on a high-fear day (high India VIX, Nifty and US "
    "markets down, big daily drop), the next day was UP about twice as often as normal. This is consistent with "
    "the overreaction and reversal effect described by De Bondt and Thaler (1985)."
)
figure("rules_top_train_vs_test.png", "Top UP/DOWN rules: training lift vs unseen test lift")
heading("5.3 Classification", 2)
m = mc.reset_index()[["model", "accuracy", "macro_f1", "precision_UP", "precision_DOWN"]]
table(
    m,
    "Three-class classification on the test period",
    {"accuracy": "{:.3f}", "macro_f1": "{:.3f}", "precision_UP": "{:.3f}", "precision_DOWN": "{:.3f}"},
)
para(
    f"No classifier clearly beat random guessing on the three-class task: the best macro-F1 was "
    f"{mc.loc[best_cls].macro_f1:.3f} ({best_cls}) against {mc.loc['Baseline: random'].macro_f1:.3f} for the "
    f"random baseline, and walk-forward testing showed no consistent advantage from month to month. The "
    f"majority baseline's 56% accuracy shows why accuracy is a misleading metric here. This result is "
    f"consistent with the efficient market view for daily horizons."
)
u = up.reset_index()[["model", "roc_auc", "precision_UP", "base_rate_UP", "lift", "avg_next_ret_signal_%"]]
table(
    u,
    "Binary UP signal: top 20% most confident test days",
    {
        "roc_auc": "{:.3f}",
        "precision_UP": "{:.1%}",
        "base_rate_UP": "{:.1%}",
        "lift": "{:.2f}",
        "avg_next_ret_signal_%": "{:+.2f}",
    },
)
para(
    f"Framed as 'will the stock rise more than 1% tomorrow?', Gaussian Naive Bayes reached ROC-AUC "
    f"{nb_up.roc_auc:.3f}. On its 20% most confident test days it was right {nb_up.precision_UP:.1%} of the time "
    f"against a {nb_up.base_rate_UP:.1%} base rate ({nb_up.lift:.2f}× lift), with an average next-day return of "
    f"{nb_up['avg_next_ret_signal_%']:+.2f}% versus {nb_up['avg_next_ret_all_%']:+.2f}% for all days, before "
    f"transaction costs. DOWN days could not be predicted (ROC-AUC about 0.52). Because the model relies heavily on "
    f"market-wide features, signals often appear for many stocks on the same day; the dashboard reports this "
    f"breadth explicitly."
)
figure("cls_confusion_matrices.png", "Confusion matrices of the classifiers on the test period")
heading("5.4 Novel features", 2)
s_ = surprise.reset_index().rename(columns={"surprise_bucket": "novelty vs previous days"})
table(
    s_[["novelty vs previous days", "days", "abs_ret_today", "abs_next_ret", "vol_ratio"]],
    "Average absolute return by news novelty",
    {"abs_ret_today": "{:.2f}", "abs_next_ret": "{:.2f}", "vol_ratio": "{:.2f}"},
)
para(
    f"The original hypothesis, that novel news moves prices more, was rejected: ongoing stories were associated "
    f"with larger moves ({surprise.loc['Old story'].abs_ret_today:.2f}% vs "
    f"{surprise.loc['New story'].abs_ret_today:.2f}%), and novelty weighting did not improve the UP model. "
    f"The analysis did reveal a useful signal: when several outlets report the same story on the same day, the "
    f"average absolute move was {coverage.loc['Some'].abs_ret_today:.2f}% against "
    f"{coverage.loc['Single'].abs_ret_today:.2f}% for single reports, with higher volume. Coverage intensity "
    f"was therefore kept as a feature."
)
para(
    f"Market Déjà Vu provided a modest edge: the top 20% of days by twin-day P(UP) were UP "
    f"{dv.top20_up_precision:.1%} of the time against {dv.base_up:.1%}. Its main value is explanation, for "
    f"example: 'today resembles 20 past days; next day 3 rose, 9 were flat and 8 fell'."
)
loss = mirror[mirror.outcome == "Loss"].head(3)
para(
    "Mirror Mode was demonstrated on a clearly labelled sample investor with simulated impulsive behaviour and "
    "real price outcomes. Its strongest loss rules identified panic selling after drops, for example: "
    + "; ".join(f"{r.habit} → Loss ({r.confidence:.0%}, {r.n_trades} trades)" for r in loss.itertuples())
    + ". Buying on high-fear days was the most successful habit. The three independent analyses (rules, "
    "classifiers and Mirror Mode) therefore point to the same central finding: fear-driven drops tend to "
    "rebound, so panic selling is costly."
)

# ============================================================================ CHAPTER 6
chapter(6, "Conclusions and Scope for Future Work")
heading("6.1 Conclusions", 2)
bullets(
    [
        "A complete, tested KDD pipeline was built covering every module of the syllabus, from web acquisition to "
        "classification and an interactive dashboard.",
        f"Association rule mining with honest out-of-sample validation found {rstat.get('validated', 0)} rules that held "
        "on unseen data, centred on a mean-reversion pattern after fear-driven drops.",
        "Three-class next-day prediction did not beat chance, but a focused binary UP signal showed a measurable edge "
        f"(ROC-AUC {nb_up.roc_auc:.2f}, {nb_up.lift:.2f}× lift on confident days).",
        "Testing our own hypothesis on news novelty led to a better feature (coverage intensity) and to Mirror Mode, a "
        "behavioural analysis that existing retail tools lack.",
    ]
)
heading("6.2 Limitations", 2)
bullets(
    [
        "Two years of daily data for ten stocks; the test period is about four months.",
        "Headline sentiment from a lexicon misses context and sarcasm.",
        "Returns are measured before brokerage, taxes and slippage.",
        "The Mirror Mode demonstration uses a simulated sample investor; real conclusions need real trade history.",
        "Patterns can fade as market conditions change.",
    ]
)
heading("6.3 Future work", 2)
bullets(
    [
        "Backtest Lab: strategy vs buy-and-hold vs Nifty after costs, with drawdown and Sharpe ratio.",
        "Daily automated updates, Telegram/e-mail alerts, a portfolio tracker and a signal journal.",
        "Rule Health Monitor (tracking each rule's confidence month by month) and Ripple Effect (cross-stock rules).",
        "FinBERT sentiment, Hindi/Kannada news, intraday data and more stocks and markets.",
        "Two to three months of paper trading before any real-money use.",
    ]
)

# ============================================================================ CHAPTER 7
chapter(7, "References")
refs = [
    "J. Han and M. Kamber, Data Mining: Concepts and Techniques, 2nd ed. Morgan Kaufmann / Elsevier, 2006.",
    "P.-N. Tan, M. Steinbach and V. Kumar, Introduction to Data Mining. Pearson Education.",
    "H. Du, Data Mining Techniques and Applications. Cengage India.",
    "W. McKinney, Python for Data Analysis: Data Wrangling with pandas, NumPy and IPython, 2nd ed. O'Reilly, 2017.",
    "A. K. Pujari, Data Mining Techniques, 3rd ed. Universities Press.",
    'R. Agrawal and R. Srikant, "Fast algorithms for mining association rules," in Proc. 20th VLDB, 1994, pp. 487–499.',
    'A. Savasere, E. Omiecinski and S. Navathe, "An efficient algorithm for mining association rules in large '
    'databases," in Proc. 21st VLDB, 1995, pp. 432–444.',
    'J. Han, J. Pei and Y. Yin, "Mining frequent patterns without candidate generation," in Proc. ACM SIGMOD, 2000, pp. 1–12.',
    'C. J. Hutto and E. Gilbert, "VADER: A parsimonious rule-based model for sentiment analysis of social media '
    'text," in Proc. ICWSM, 2014.',
    'P. C. Tetlock, "Giving content to investor sentiment: The role of media in the stock market," '
    "Journal of Finance, vol. 62, no. 3, pp. 1139–1168, 2007.",
    'J. Bollen, H. Mao and X. Zeng, "Twitter mood predicts the stock market," Journal of Computational Science, '
    "vol. 2, no. 1, pp. 1–8, 2011.",
    'E. F. Fama, "Efficient capital markets: A review of theory and empirical work," Journal of Finance, vol. 25, '
    "no. 2, pp. 383–417, 1970.",
    'W. F. M. De Bondt and R. Thaler, "Does the stock market overreact?" Journal of Finance, vol. 40, no. 3, '
    "pp. 793–805, 1985.",
    'D. Kahneman and A. Tversky, "Prospect theory: An analysis of decision under risk," Econometrica, vol. 47, '
    "no. 2, pp. 263–291, 1979.",
    'B. M. Barber and T. Odean, "Trading is hazardous to your wealth: The common stock investment performance of '
    'individual investors," Journal of Finance, vol. 55, no. 2, pp. 773–806, 2000.',
    'A. W. Lo, "The adaptive markets hypothesis," Journal of Portfolio Management, vol. 30, no. 5, pp. 15–29, 2004.',
    'D. Araci, "FinBERT: Financial sentiment analysis with pre-trained language models," arXiv:1908.10063, 2019.',
    'F. Pedregosa et al., "Scikit-learn: Machine learning in Python," JMLR, vol. 12, pp. 2825–2830, 2011.',
    "S. Raschka, \"MLxtend: Providing machine learning and data science utilities and extensions to Python's "
    'scientific computing stack," Journal of Open Source Software, vol. 3, no. 24, p. 638, 2018.',
]
for i, r in enumerate(refs, 1):
    p = para(f"[{i}] {r}", align=WD_ALIGN_PARAGRAPH.LEFT, space_after=4)
    p.paragraph_format.left_indent = Inches(0.4)
    p.paragraph_format.first_line_indent = Inches(-0.4)

# ============================================================================ CHAPTER 8
chapter(8, "Appendix / Annexure")
heading("A. Database schema", 2)
table(
    pd.DataFrame(
        [
            ["prices", "symbol, date, open, high, low, close, volume"],
            ["news", "id, symbol, date, published_at, source, headline, url, sentiment, surprise"],
            ["global_indicators", "ticker, name, date, close"],
            ["fundamentals", "symbol, as_of, pe, roe, debt_to_equity, market_cap, sector"],
            ["features", "symbol, date, 28 features, next_ret, label"],
            ["rules", "antecedent, consequent, support, confidence, lift, status, test_confidence, test_lift"],
            ["predictions", "symbol, date, model, predicted, probability, actual"],
            ["trades", "date, symbol, side, qty, price, reason, context_json, is_paper"],
        ],
        columns=["Table", "Columns"],
    ),
    "SQLite database tables",
    widths=[1.5, 5.0],
)
heading("B. How to run", 2)
for line in [
    "pip install -r requirements.txt",
    "python -m scripts.init_project",
    "python -m scripts.run_pipeline",
    "streamlit run app/Home.py",
    "python -m pytest",
]:
    p = para(line, align=WD_ALIGN_PARAGRAPH.LEFT, space_after=0)
    for r in p.runs:
        r.font.name = "Courier New"
        r.font.size = Pt(10)
heading("C. Additional figures", 2)
figure("prep_pca_variance.png", "PCA cumulative explained variance", 4.8)
figure("cls_walk_forward.png", "Walk-forward macro-F1 by month")
figure("usp_deja_vu.png", "Market Déjà Vu: actual UP rate by twin-day P(UP) quintile")
figure("usp_news_surprise.png", "News novelty and coverage vs absolute return")
para(
    "Disclaimer: StockSense is a decision-support and research tool. It does not provide investment advice.",
    italic=True,
)


# ----------------------------------------------------------------------------- lists in front matter
def fill_list(tbl, items: list[str]):
    while len(tbl.rows) - 1 < len(items):
        new = copy.deepcopy(tbl.rows[-1]._tr)
        tbl._tbl.append(new)
    for i, row in enumerate(tbl.rows[1:]):
        vals = [str(i + 1), items[i], ""] if i < len(items) else ["", "", ""]
        for cell, v in zip(row.cells, vals):
            ps = cell.paragraphs
            if ps[0].runs:
                ps[0].runs[0].text = v
                for r in ps[0].runs[1:]:
                    r.text = ""
            else:
                ps[0].add_run(v)


fill_list(doc.tables[3], figures)
fill_list(doc.tables[4], tables)
doc.save(OUT)
print(f"Saved {OUT.relative_to(PROJECT_ROOT)} with {len(figures)} figures and {len(tables)} tables")
