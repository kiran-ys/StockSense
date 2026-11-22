"""Generates notebooks/01_EDA.ipynb (run once; then open and execute in Jupyter)."""

import nbformat as nbf

from src.utils.helpers import PROJECT_ROOT

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md(
        "# StockSense — 01 Exploratory Data Analysis\n"
        "Milestone 2.3 · Module 4 (pandas) · Figures are saved to `reports/figures/` for the report."
    ),
    code(
        "import os, sys\n"
        "ROOT = os.path.abspath('..'); sys.path.insert(0, ROOT); os.chdir(ROOT)\n"
        "import pandas as pd, matplotlib.pyplot as plt, seaborn as sns\n"
        "from src.wrangling.loaders import load_table, load_prices_indexed, close_series, read_in_chunks\n"
        "from src.wrangling.merger import build_master\n"
        "sns.set_theme(style='whitegrid'); FIG = 'reports/figures/'; os.makedirs(FIG, exist_ok=True)"
    ),
    md("## 1. Loading the same data from four formats (SQL, CSV, JSON, HDF5)"),
    code(
        "shapes = {src: load_table('prices', src).shape for src in ['sql','csv','json','h5']}\n"
        "pd.DataFrame(shapes, index=['rows','cols']).T"
    ),
    md("## 2. pandas objects: Series, DataFrame, MultiIndex"),
    code("tcs = close_series('TCS'); print(type(tcs)); tcs.tail()"),
    code("px = load_prices_indexed(); print(px.index.names); px.loc['INFY'].tail(3)"),
    md("## 3. Reading a file in pieces (chunksize)"),
    code("read_in_chunks('news', chunksize=1000)"),
    md("## 4. Master dataset"),
    code("master = build_master(save=False)\nmaster.info()\nmaster.describe().T.round(2)"),
    code("master.isna().sum().loc[lambda s: s > 0]"),
    md("## 5. Normalised closing prices (base = 100)"),
    code(
        "closes = master.pivot(index='date', columns='symbol', values='close')\n"
        "norm = closes / closes.iloc[0] * 100\n"
        "ax = norm.plot(figsize=(12,6), lw=1.2, title='Normalised closing price (base 100)')\n"
        "ax.set_ylabel('Index'); plt.legend(ncol=5, fontsize=8); plt.tight_layout()\n"
        "plt.savefig(FIG+'eda_normalised_prices.png', dpi=150); plt.show()"
    ),
    md("## 6. Daily return distribution"),
    code(
        "rets = closes.pct_change().mul(100)\n"
        "ax = rets.plot(kind='box', figsize=(12,5), title='Daily return % by stock'); ax.set_ylabel('%')\n"
        "plt.tight_layout(); plt.savefig(FIG+'eda_return_boxplot.png', dpi=150); plt.show()\n"
        "rets.describe().T.round(2)"
    ),
    md("## 7. News coverage"),
    code(
        "nc = master.groupby('symbol').agg(headlines=('news_count','sum'),\n"
        "    days_with_news=('news_count', lambda s: (s>0).mean()*100)).sort_values('headlines')\n"
        "fig, ax = plt.subplots(1, 2, figsize=(13,4.5))\n"
        "nc['headlines'].plot.barh(ax=ax[0], title='Total headlines')\n"
        "nc['days_with_news'].plot.barh(ax=ax[1], color='tab:orange', title='% trading days with news')\n"
        "plt.tight_layout(); plt.savefig(FIG+'eda_news_coverage.png', dpi=150); plt.show(); nc.round(1)"
    ),
    code(
        "monthly = master.set_index('date').groupby('symbol')['news_count'].resample('ME').sum().unstack(0)\n"
        "monthly.sum(axis=1).plot(figsize=(12,4), title='Headlines per month (all stocks)')\n"
        "plt.tight_layout(); plt.savefig(FIG+'eda_news_per_month.png', dpi=150); plt.show()"
    ),
    md("## 8. Volume vs news: do busy news days trade more?"),
    code(
        "m = master.copy()\n"
        "m['vol_ratio'] = m.volume / m.groupby('symbol').volume.transform(lambda v: v.rolling(20, min_periods=5).mean())\n"
        "m['has_news'] = m.news_count.gt(0).map({True:'News day', False:'No news'})\n"
        "ax = sns.boxplot(data=m, x='has_news', y='vol_ratio', showfliers=False)\n"
        "ax.set(title='Volume / 20-day average', xlabel='', ylabel='ratio')\n"
        "plt.tight_layout(); plt.savefig(FIG+'eda_volume_vs_news.png', dpi=150); plt.show()\n"
        "m.groupby('has_news').vol_ratio.median().round(3)"
    ),
    md("## 9. Correlation of daily returns (stocks + global)"),
    code(
        "g = master.drop_duplicates('date').set_index('date')[['nifty50','india_vix','sp500','nasdaq','usd_inr','crude_oil']]\n"
        "allret = pd.concat([rets, g.pct_change().mul(100)], axis=1)\n"
        "plt.figure(figsize=(11,9)); sns.heatmap(allret.corr(), cmap='RdBu_r', center=0, annot=True, fmt='.2f', annot_kws={'size':7})\n"
        "plt.title('Correlation of daily returns'); plt.tight_layout()\n"
        "plt.savefig(FIG+'eda_return_correlation.png', dpi=150); plt.show()"
    ),
    md(
        "## 10. Key observations\n"
        "*Fill in after running — e.g. which stocks co-move, whether news days have higher volume, "
        "how previous-day US moves relate to Nifty.*"
    ),
]
nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, PROJECT_ROOT / "notebooks" / "01_EDA.ipynb")
print("written")
