# T-Shirt Size Predictor (KNN) - Streamlit Project
By M Venkat Naik | Bytexl | LinkedIn

Predicts T-shirt size (S, M, L) from Height and Weight using K Nearest Neighbour (scikit-learn).

## Files
- `app.py` - Streamlit app
- `tshirt_data.csv` - sample dataset (21 rows)
- `requirements.txt` - dependencies
- `.streamlit/config.toml` - maroon and black theme

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud (free)
1. Push this folder to a GitHub repository.
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **New app**, choose the repo and branch, set the main file to `app.py`.
4. Click **Deploy**. You get a public URL to share on LinkedIn.

## How it works
1. Pick Height, Weight and K in the sidebar.
2. KNN finds the K closest people in the dataset (Euclidean distance).
3. The size most of them wear is the prediction.
4. The Model metrics tab shows accuracy, precision, recall, F1 and the confusion matrix.
