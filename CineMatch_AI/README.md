# CineMatch AI
Movie recommendation and analytics (Streamlit, scikit-learn, SQLite).

## Run
    pip install -r requirements.txt
    streamlit run app.py
The first run downloads MovieLens Latest Small (https://grouplens.org/datasets/movielens/) into `dataset/`.
Tests: `python -m pytest`

## Deploy
Push this folder to GitHub, open https://share.streamlit.io, pick the repository and `app.py`.
Note: the SQLite file is temporary on Streamlit Cloud and can reset on restart.

## Limits
Profiles are names only, with no authentication. Uploads are inspected, not used for training.
