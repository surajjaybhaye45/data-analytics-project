"""Data, models, evaluation and SQLite storage."""
import io, sqlite3, time, zipfile, urllib.request
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset"
URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"

def load():
    """Load MovieLens, downloading it on first run."""
    if not (DATA / "ratings.csv").exists():
        DATA.mkdir(exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(URL, timeout=60).read())) as z:
            for n in ("movies", "ratings", "tags", "links"):
                (DATA / f"{n}.csv").write_bytes(z.read(f"ml-latest-small/{n}.csv"))
    return clean(*(pd.read_csv(DATA / f"{n}.csv") for n in ("movies", "ratings", "tags")))

def clean(movies, ratings, tags):
    movies = movies.drop_duplicates("movieId").reset_index(drop=True)
    ratings = ratings.dropna().drop_duplicates(["userId", "movieId"])
    ratings = ratings[ratings.rating.between(0.5, 5) & ratings.movieId.isin(movies.movieId)]
    movies["year"] = movies.title.str.extract(r"\((\d{4})\)\s*$")[0].astype("float")
    movies["genres"] = movies.genres.replace("(no genres listed)", "")
    text = tags.dropna(subset=["tag"]).groupby("movieId").tag.apply(" ".join)
    movies["tags"] = movies.movieId.map(text).fillna("")
    stats = ratings.groupby("movieId").rating.agg(count="count", mean="mean")
    movies = movies.join(stats, on="movieId").fillna({"count": 0, "mean": 0})
    return movies, ratings

def scale(x):
    return (x - x.min()) / (np.ptp(x) or 1)

class Recommender:
    def __init__(self, movies, ratings, k=40, factors=30):
        self.movies, self.k = movies, k
        self.ids = movies.movieId.to_numpy()
        self.index = {m: i for i, m in enumerate(self.ids)}
        docs = movies.genres.str.replace("|", " ") + " " + movies.tags
        self.X = TfidfVectorizer().fit_transform(docs)
        users = ratings.userId.astype("category")
        R = np.zeros((len(users.cat.categories), len(movies)))
        R[users.cat.codes, ratings.movieId.map(self.index)] = ratings.rating
        self.users, self.R, self.mask = list(users.cat.categories), R, R > 0
        self.mean = R.sum(1) / self.mask.sum(1).clip(1)
        self.res = np.where(self.mask, R - self.mean[:, None], 0)
        self.unit = normalize(self.res)
        self.item = normalize(self.res.T)
        self.svd = TruncatedSVD(min(factors, min(R.shape) - 1), random_state=42).fit(self.res)

    def content(self, i):
        return (self.X @ self.X[i].T).toarray().ravel()

    def collab(self, i):
        return np.clip(self.item @ self.item[i], 0, 1)

    def profile(self, liked):
        """Rating vector from {movieId: rating}."""
        v = np.zeros(len(self.ids))
        for m, r in liked.items():
            if m in self.index:
                v[self.index[m]] = r
        return v

    def predict(self, v, method="SVD"):
        seen = v > 0
        mean = v[seen].mean()
        res = np.where(seen, v - mean, 0)
        if method == "SVD":
            out = self.svd.inverse_transform(self.svd.transform(res[None]))[0]
        else:
            sim = self.unit @ normalize(res[None])[0]
            top = np.argsort(sim)[::-1][:self.k]
            w = np.clip(sim[top], 0, None)
            out = w @ self.res[top] / (w @ self.mask[top] + 1)
        return np.clip(mean + out, 0.5, 5)

    def content_user(self, v):
        liked = np.where(v > 0, v - 2.5, 0)
        return self.X @ (self.X.T @ liked)

def evaluate(movies, ratings, alpha=0.5, n_users=200):
    """Per-user 80/20 hold-out; models only see the training rows."""
    test = ratings.groupby("userId").sample(frac=0.2, random_state=42)
    train = ratings.drop(test.index)
    model = Recommender(movies, train)
    sample = test.userId.drop_duplicates()
    sample = sample.sample(min(n_users, len(sample)), random_state=1)
    rows = []
    for name in ("Content", "KNN", "SVD", "Hybrid"):
        start, errors, rank = time.perf_counter(), [], []
        for u in sample:
            t = test[test.userId == u]
            past = train[train.userId == u]
            v = model.profile(dict(zip(past.movieId, past.rating)))
            if not v.any():
                continue
            if name == "Content":
                s = model.content_user(v)
            elif name == "Hybrid":
                s = alpha * scale(model.content_user(v)) + (1 - alpha) * scale(model.predict(v))
            else:
                s = model.predict(v, name)
                errors += list(s[t.movieId.map(model.index)] - t.rating)
            relevant = set(t[t.rating >= 4].movieId.map(model.index))
            if relevant:
                top = np.argsort(np.where(v > 0, -np.inf, s))[::-1][:10]
                hit = np.array([i in relevant for i in top])
                disc = 1 / np.log2(np.arange(2, len(top) + 2))
                rank.append((hit.mean(), hit.sum() / len(relevant),
                             (hit * disc).sum() / disc[:len(relevant)].sum()))
        e = np.array(errors)
        p, r, g = np.mean(rank, axis=0) if rank else (np.nan,) * 3
        rows.append({"Model": name, "RMSE": np.sqrt((e**2).mean()) if len(e) else np.nan,
                     "MAE": np.abs(e).mean() if len(e) else np.nan, "Precision@10": p,
                     "Recall@10": r, "NDCG@10": g, "Seconds": time.perf_counter() - start})
    return pd.DataFrame(rows)

def db(sql, args=(), path=ROOT / "cinematch.db"):
    con = sqlite3.connect(path)
    try:
        with con:
            con.execute("CREATE TABLE IF NOT EXISTS ratings(user TEXT, movie INT, rating REAL CHECK(rating BETWEEN 0.5 AND 5), PRIMARY KEY(user,movie))")
            con.execute("CREATE TABLE IF NOT EXISTS watchlist(user TEXT, movie INT, watched INT DEFAULT 0, PRIMARY KEY(user,movie))")
            return con.execute(sql, args).fetchall()
    finally:
        con.close()
