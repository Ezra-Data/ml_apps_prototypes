# Big Mart Sales Prediction

A Streamlit web app that predicts the sales of a product at a store outlet, using an XGBoost regression model.

## What it does

You enter details about a product and the outlet that sells it, and the app returns the predicted item outlet sales.

**Product inputs:** item identifier, item type, fat content, weight, visibility and MRP (price).

**Outlet inputs:** outlet identifier, establishment year, size, location type and outlet type.

## How it works

1. The model was trained in a notebook on the Big Mart sales dataset (`Train1.csv`).
2. Missing item weights were filled with the mean, and missing outlet sizes with the most common size for each outlet type.
3. Text columns were converted to numbers with one `LabelEncoder` per column.
4. An `XGBRegressor` was trained, and the model and encoders were saved with `pickle`.
5. The app loads those two files, encodes the user's answers the same way, and calls `model.predict()`.

## Files

| File | Purpose |
|---|---|
| `app.py` | The Streamlit app |
| `requirements.txt` | Python libraries and the versions the model was trained with |
| `bigmart_model.pkl` | The trained XGBoost model |
| `bigmart_encoders.pkl` | The saved label encoders, one per text column |

## Run it locally

Use Python 3.11 so the pinned library versions install without compiling.

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501`.

## Deploy on Streamlit Community Cloud

1. Push this folder to a GitHub repository.
2. On share.streamlit.io, click **Create app** and select the repository.
3. Set the main file path to `bigmart_app/app.py` (or `app.py` if this folder is the repo root).
4. Under **Advanced settings**, choose Python 3.11, then click **Deploy**.

## Notes

- The library versions in `requirements.txt` must match the ones used to train the model, because pickle files can fail to load or behave differently on other versions.
- The model uses `Item_Identifier` as an input, so it can only handle products it saw during training.
- Predictions are estimates from a machine learning model, not guarantees.
