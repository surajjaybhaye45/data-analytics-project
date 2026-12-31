"""Uses a tiny made-up fixture to check the code, never for results."""
import numpy as np, pandas as pd
from streamlit.testing.v1 import AppTest
from src import core

def fixture():
    rng = np.random.default_rng(0)
    g = ["Action", "Comedy", "Drama|Romance"]
    m = pd.DataFrame({"movieId": range(60), "title": [f"T{i} (2000)" for i in range(60)], "genres": [g[i % 3] for i in range(60)]})
    r = pd.DataFrame([(u, i, rng.integers(1, 11) / 2) for u in range(40) for i in rng.choice(60, 25, replace=False)], columns=["userId", "movieId", "rating"])
    return core.clean(m, r, pd.DataFrame({"movieId": [1], "tag": ["fun"]}))

def test_models():
    res = core.evaluate(*fixture())
    assert len(res) == 4 and res["NDCG@10"].between(0, 1).all()

def test_db(tmp_path):
    p = tmp_path / "t.db"
    core.db("INSERT INTO watchlist(user,movie) VALUES('a',1)", path=p)
    assert core.db("SELECT movie FROM watchlist", path=p) == [(1,)]

def test_pages(monkeypatch):
    data = fixture()
    monkeypatch.setattr(core, "load", lambda: data)
    at = AppTest.from_file("../app.py", default_timeout=90).run()
    for page in at.sidebar.radio[0].options:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, page
