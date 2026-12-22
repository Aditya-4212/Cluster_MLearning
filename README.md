# ML Clustering Studio

A step-by-step Streamlit app for unsupervised clustering. Upload a CSV, explore it, clean it, engineer features, train a clustering model, review the results, and download the outputs.

## Steps

1. **Load Data**: upload a CSV (max 50 MB) or load the sample dataset.
2. **EDA**: summary statistics, distributions, correlations, outliers, and categorical counts.
3. **Cleaning**: imputation (Mean, Median, KNN, or drop rows), outlier handling, column selection, and scaling.
4. **Feature Engineering**: add ratio or interaction features, review low-variance features, and check PCA.
5. **Clustering**: train one algorithm with your own settings, or run AutoML over a set of configurations.
6. **Results**: cluster map, sizes, profiles, heatmap, elbow and silhouette charts, and downloads (clustered CSV, model, metrics, summary, Markdown report).
7. **Learn**: short notes on clustering concepts and a glossary.

## Algorithms

| Algorithm      | Level        | Good for                                   |
|----------------|--------------|--------------------------------------------|
| KMeans         | Beginner     | Round groups of similar size, K known      |
| DBSCAN         | Intermediate | Irregular shapes, noise, unknown K         |
| Agglomerative  | Intermediate | Small to medium data, comparing several K  |

AutoML tries KMeans (K = 2 to your chosen maximum), Agglomerative (K = 2 to 5 with three linkages), and DBSCAN (five epsilon values), and keeps the best silhouette score.

## Project layout

```
app.py                 entry point: page setup, sidebar, step router
config/settings.py     colours, chart theme, step names, algorithm notes, session defaults
config/theme.py        minimal CSS
components/ui.py       shared UI helpers (sections, explanations, metrics, recovery)
pipeline/steps.py      one function per step, plus model building and AutoML
utils/data.py          loading, imputation, outliers, scaling, encoding, feature helpers
utils/metrics.py       silhouette, Davies-Bouldin, Calinski-Harabasz
utils/charts.py        Plotly figure builders
tests/                 automated tests
```

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Run the tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests cover data loading and cleaning, metrics, every algorithm, the AutoML scoring rules, and the full app flow (load, clean, features, cluster, results, learn).

## Notes

- Session state carries results from one step to the next. Changing an earlier step clears the results built from it.
- The model download (`.joblib`) contains the fitted estimator only. To score new raw data, apply the same scaler and encoder first.
- Requires Python 3.12 (see `runtime.txt`).
- Limits (set in `config/settings.py`, so they are easy to change):
  - Text columns with more than 50 different values are refused, because one-hot encoding them would be too large.
  - Agglomerative clustering is limited to 10,000 rows, because its memory use grows with the square of the row count.
  - t-SNE is replaced by PCA above 5,000 rows, because it is slow on large data.
  - The elbow and silhouette sweeps use a random sample above 5,000 rows, and the silhouette score is estimated on a sample above 10,000 rows.
- Columns with no values at all are left out in the Clean step, with a notice.
- The Clean step's scaler is the default for the Cluster step; the scaler actually used is recorded in the report.
