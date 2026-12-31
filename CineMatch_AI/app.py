import numpy as np, pandas as pd, plotly.express as px, streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import silhouette_score
from src import core

st.set_page_config("CineMatch AI", layout="wide")
st.markdown("""<style>.stApp{background:radial-gradient(circle at 80% 0,#21194a,#080B14 45%)}
[data-testid=stMetric]{background:#171F30;border-left:3px solid #8B5CF6;padding:14px;border-radius:8px}
h1{font-size:2.8rem!important}</style>""", unsafe_allow_html=True)
px.defaults.template = "plotly_dark"
px.defaults.color_discrete_sequence = ["#8B5CF6", "#06B6D4", "#F59E0B", "#10B981"]

data = st.cache_data(core.load, show_spinner="Loading MovieLens")
try:
    movies, ratings = data()
except Exception as e:
    st.error(f"Could not load data ({e}). Put the MovieLens CSV files in the dataset folder.")
    st.stop()
model = st.cache_resource(lambda: core.Recommender(movies, ratings))()
title = dict(zip(movies.movieId, movies.title))
genres = movies.assign(genre=movies.genres.str.split("|")).explode("genre").query("genre != ''")

page = st.sidebar.radio("CineMatch AI", ["Home", "Explore", "Recommendations", "Profile and watchlist",
                                        "Analytics", "Model performance", "Dataset"])
user = st.sidebar.text_input("Profile name", "guest").strip() or "guest"
mine = dict(core.db("SELECT movie,rating FROM ratings WHERE user=?", (user,)))

def table(df):
    st.dataframe(df, hide_index=True, use_container_width=True)

def chart(fig, note=""):
    st.plotly_chart(fig, use_container_width=True)
    if note: st.caption(note)

def pick():
    return st.selectbox("Movie", movies.movieId, format_func=title.get)

if page == "Home":
    st.title("Discover your next favourite movie")
    st.write("Recommendations powered by machine learning and data analytics.")
    for col, (k, v) in zip(st.columns(4), {"Movies": len(movies), "Users": ratings.userId.nunique(),
            "Ratings": len(ratings), "Average rating": round(ratings.rating.mean(), 2)}.items()):
        col.metric(k, v)
    st.subheader("Top rated (at least 50 ratings)")
    table(movies[movies["count"] >= 50].nlargest(10, "mean")[["title", "genres", "mean", "count"]])

elif page == "Explore":
    q = st.text_input("Search titles")
    g = st.multiselect("Genres", sorted(genres.genre.unique()))
    order = st.selectbox("Sort by", ["count", "mean", "title"])
    found = movies[movies.title.str.contains(q, case=False, regex=False)]
    for x in g: found = found[found.genres.str.contains(x, regex=False)]
    table(found.sort_values(order, ascending=order == "title")[["title", "genres", "year", "mean", "count"]].head(100))
    m = pick()
    r = st.slider("Your rating", 0.5, 5.0, 4.0, 0.5)
    a, b = st.columns(2)
    if a.button("Save rating"):
        core.db("INSERT OR REPLACE INTO ratings VALUES(?,?,?)", (user, int(m), r)); st.success("Rating saved")
    if b.button("Add to watchlist"):
        core.db("INSERT OR IGNORE INTO watchlist(user,movie) VALUES(?,?)", (user, int(m))); st.success("Added to watchlist")

elif page == "Recommendations":
    method = st.radio("Method", ["Content", "Collaborative (item KNN)", "Hybrid", "For my ratings (SVD)"], horizontal=True)
    n = st.slider("How many", 5, 20, 10)
    if method.startswith("For"):
        if len(mine) < 3:
            st.info("Rate at least 3 movies on the Explore page first."); st.stop()
        v = model.profile(mine)
        score = np.where(v > 0, -np.inf, model.predict(v))
        why = lambda i: "Predicted from patterns in your ratings"
    else:
        i0 = model.index[pick()]
        c, k = model.content(i0), model.collab(i0)
        a = st.slider("Content weight (alpha)", 0.0, 1.0, 0.5) if method == "Hybrid" else float(method == "Content")
        score = a * c + (1 - a) * k
        score[i0] = -np.inf
        base = set(movies.genres[i0].split("|"))
        def why(i):
            shared = ", ".join(sorted(base & set(movies.genres[i].split("|")) - {""})) or "none"
            return f"Content {c[i]:.0%}, rating similarity {k[i]:.0%}. Shared genres: {shared}"
    top = np.argsort(score)[::-1][:n]
    for rank, i in enumerate(top, 1):
        with st.container(border=True):
            st.markdown(f"**{rank}. {movies.title[i]}**  \n{movies.genres[i].replace('|', ', ')}")
            st.caption(f"Score {score[i]:.2f}. {why(i)}")

elif page == "Profile and watchlist":
    st.subheader("Your ratings")
    table(pd.DataFrame({"Movie": [title.get(m) for m in mine], "Rating": list(mine.values())}))
    st.subheader("Watchlist")
    saved = core.db("SELECT movie,watched FROM watchlist WHERE user=?", (user,))
    if not saved: st.info("Your watchlist is empty. Add movies from Explore.")
    for m, w in saved:
        a, b, c = st.columns([6, 2, 1])
        a.write(title.get(m, m))
        now = b.checkbox("Watched", bool(w), key=f"w{m}")
        if now != bool(w): core.db("UPDATE watchlist SET watched=? WHERE user=? AND movie=?", (int(now), user, m))
        if c.button("Remove", key=f"d{m}"):
            core.db("DELETE FROM watchlist WHERE user=? AND movie=?", (user, m)); st.rerun()

elif page == "Analytics":
    pickg = st.multiselect("Genres", sorted(genres.genre.unique()))
    g = genres[genres.genre.isin(pickg)] if pickg else genres
    mv = movies[movies.movieId.isin(g.movieId)]
    rt = ratings[ratings.movieId.isin(g.movieId)]
    s = rt.rating.describe()
    s["mode"], s["median"], s["variance"] = rt.rating.mode().iloc[0], rt.rating.median(), rt.rating.var()
    table(s.to_frame("rating").T)
    counts = g.genre.value_counts().reset_index()
    top = mv.nlargest(10, "count")
    chart(px.bar(top, x="count", y="title", title="Most rated movies"), f"{top.title.iloc[0]} has the most ratings ({int(top['count'].iloc[0])}).")
    chart(px.pie(counts, names="genre", values="count", hole=.5, title="Genre share"))
    chart(px.bar(counts, x="genre", y="count", title="Movies per genre"), f"{counts.genre[0]} is the most common genre ({counts['count'][0]} movies).")
    chart(px.histogram(rt, x="rating", title="Rating distribution"), f"{(rt.rating >= 4).mean():.0%} of ratings are 4 or higher.")
    chart(px.line(mv.year.value_counts().sort_index(), title="Releases by year"))
    chart(px.imshow(mv[["year", "count", "mean"]].corr(), text_auto=".2f", title="Correlation"))
    chart(px.box(rt.merge(g[["movieId", "genre"]]), x="genre", y="rating", title="Ratings by genre"))
    chart(px.scatter(mv, x="count", y="mean", hover_name="title", title="Rating count vs average"))
    chart(px.violin(rt, y="rating", box=True, title="Rating spread"))
    chart(px.histogram(rt.userId.value_counts(), title="Ratings per user"))

    st.subheader("K-Means clusters (genres and tags, all movies)")
    k = st.slider("Clusters", 2, 12, 6)
    Z = TruncatedSVD(min(10, model.X.shape[1] - 1), random_state=42).fit_transform(model.X)
    fits = {j: KMeans(j, n_init=4, random_state=42).fit(Z) for j in range(2, 13)}
    lab = fits[k].labels_
    st.metric("Silhouette score", f"{silhouette_score(Z, lab, sample_size=min(3000, len(Z)), random_state=1):.3f}")
    chart(px.line(x=list(fits), y=[f.inertia_ for f in fits.values()], title="Elbow method", labels={"x": "k", "y": "Inertia"}))
    chart(px.scatter(x=Z[:, 0], y=Z[:, 1], color=lab.astype(str), hover_name=movies.title, title="Clusters"))
    table(genres.assign(cluster=lab[genres.index]).groupby("cluster").genre.agg(lambda x: ", ".join(x.value_counts().head(3).index)).reset_index())

elif page == "Model performance":
    st.write("Each user's ratings are split 80/20. Ranking metrics treat held-out ratings of 4+ as relevant, on up to 200 users. RMSE and MAE apply only to models that predict ratings.")
    alpha = st.slider("Hybrid content weight", 0.0, 1.0, 0.5)
    if st.button("Run evaluation"):
        res = st.cache_data(core.evaluate)(movies, ratings, alpha)
        table(res)
        chart(px.bar(res, x="Model", y=["Precision@10", "Recall@10", "NDCG@10"], barmode="group"))
        st.success(f"Highest NDCG@10 on this split: {res.loc[res['NDCG@10'].idxmax(), 'Model']}")

else:
    up = st.file_uploader("Inspect a CSV (ratings columns: userId, movieId, rating)", type="csv")
    try:
        df = pd.read_csv(up) if up else ratings
        if up and (miss := {"userId", "movieId", "rating"} - set(df.columns)):
            st.warning(f"Not a ratings file. Missing: {', '.join(miss)}")
        st.write(f"{len(df)} rows, {int(df.isna().sum().sum())} missing values, {int(df.duplicated().sum())} duplicates")
        table(df.head(100)); table(df.describe().reset_index())
        st.download_button("Download cleaned CSV", df.drop_duplicates().dropna().to_csv(index=False), "cleaned.csv")
    except Exception as e:
        st.error(f"Could not read this file: {e}")
