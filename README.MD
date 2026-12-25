# HDB Resale Price Predictor

Predicting Singapore HDB resale flat prices from public transaction data, and testing how much the distance to the nearest MRT/LRT station improves the predictions.

The best model, XGBoost with the distance feature, has a mean absolute error (MAE) of about $33,300 and an R2 of 0.950 on 2026 sales it was not trained on.

## Results

Models are trained on sales from January 2017 to December 2025 (222,066 rows) and tested on January to November 2026 (23,576 rows).

| Model | MAE without distance | MAE with distance | Change | R2 without | R2 with |
|---|---|---|---|---|---|
| Linear Regression | $56,432 | $51,077 | -9.5% | 0.886 | 0.904 |
| Random Forest | $42,166 | $37,930 | -10.0% | 0.919 | 0.931 |
| XGBoost | $37,934 | $33,263 | -12.3% | 0.937 | 0.950 |

## Findings

- **Distance to a station improves every model**, cutting MAE by 9.5% to 12.3%.
- **Its correlation with price is weak (-0.11)**, because flat size, town and lease drown it out. The effect is clearer once those are accounted for.
- **Each extra 100 m from a station goes with a price about 1.3% lower** in the linear model, with the other features held fixed. This is an association, not proof of cause.
- **Floor area, town and remaining lease matter most** to XGBoost. Distance ranks fifth of eight features.

Permutation importance shuffles one feature in the test set and measures how much the MAE of the trained model rises:

| Feature | Increase in MAE when shuffled |
|---|---|
| Floor area | $100,293 |
| Town | $76,581 |
| Remaining lease | $72,846 |
| Flat type | $44,059 |
| Distance to MRT/LRT | $18,775 |
| Storey | $17,244 |
| Flat model | $9,102 |
| Months since 2017 | $0 |

Months since 2017 scores zero because every test sale is later than the training data, and tree models cannot tell those months apart. It does not mean time is unimportant.

## Notebook

`hdb-resale-price-predictor.ipynb` covers:

1. **Feature engineering:** converts sale month, remaining lease and storey range into numbers, and adds the distance to the nearest station.
2. **Exploratory analysis:** price distribution, price over time, and price against floor area, town, lease, storey and distance, plus a correlation heatmap.
3. **Baseline models:** Linear Regression (on log price), Random Forest and XGBoost without the distance feature.
4. **Models with distance:** the same models, data split and settings with the distance feature added.
5. **Comparison:** scores before and after, linear regression coefficients and permutation importance.

## Distance feature

`mrt_distance.py` calculates `dist_mrt_m`, the straight-line distance in metres from each flat to the nearest MRT or LRT station open in the month of sale. A 2018 sale is not credited with a station that opened in 2024.

- **Run as a script**, it looks up station and address coordinates with the [OneMap](https://www.onemap.gov.sg/) search API and saves them to `data/`. All 9,778 unique addresses were matched on block and street.
- **Imported in the notebook**, `add_mrt_distance(df)` calculates distances from the saved coordinates without calling OneMap.

Station opening dates are listed by hand in the script, so new stations need to be added there.

## Data

| File | Contents |
|---|---|
| `data/Resale flat prices based on registration date from Jan-2017 onwards.csv` | 245,642 resale transactions, January 2017 to November 2026, from [data.gov.sg](https://data.gov.sg/datasets/d_8b84c4ee58e3cfc0ece0d773c8ca6abc/view) |
| `data/address_coords.csv` | Coordinates of each block, from OneMap |
| `data/stations.csv` | Coordinates and opening dates of MRT/LRT stations |

## Setup

Developed with Python 3.14.

```
pip install numpy pandas matplotlib seaborn scikit-learn xgboost requests notebook
jupyter notebook hdb-resale-price-predictor.ipynb
```

An API token is only needed to look up new addresses or rebuild the coordinate files. Add it to `.env`, then run the script:

```
ONEMAP_TOKEN=your_token
```

```
python mrt_distance.py
```

A full rebuild takes about 45 minutes because requests are limited to about four per second. It skips addresses it already has and can be resumed if interrupted.

## Limitations

- Distance is a straight line, not a walking route.
- Random Forest and XGBoost cannot project a price trend beyond their training data, so they need retraining as new sales come in.
- The 2026 test set was used to compare models with and without the feature. There is no separate validation set.
- Ten Mile Junction LRT, closed in January 2019, is not in OneMap and is left out.
- Schools, malls and distance to the city centre are not included.
