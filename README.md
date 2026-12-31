<div align="center">

# 🎬 CineMatch AI

### Intelligent Movie Recommendation and Data Analytics System Using Machine Learning

*Discover your next favourite movie, and understand why it was recommended.*

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-Database-003B57?style=for-the-badge&logo=sqlite&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-Charts-8B5CF6?style=for-the-badge&logo=plotly&logoColor=white)

[Overview](#-overview) •
[Features](#-features) •
[Architecture](#-system-architecture) •
[Algorithms](#-machine-learning-algorithms) •
[Setup](#-getting-started) •
[Deploy](#-deployment)

</div>

---

## 📚 Table of Contents

1. [Overview](#-overview)
2. [Problem Statement and Objectives](#-problem-statement-and-objectives)
3. [Features](#-features)
4. [Technology Stack](#-technology-stack)
5. [Dataset](#-dataset)
6. [System Architecture](#-system-architecture)
7. [Data Preprocessing](#-data-preprocessing)
8. [Machine Learning Algorithms](#-machine-learning-algorithms)
9. [Model Evaluation](#-model-evaluation)
10. [Analytics and Visualizations](#-analytics-and-visualizations)
11. [Database Design](#-database-design)
12. [Project Structure](#-project-structure)
13. [Getting Started](#-getting-started)
14. [User Guide](#-user-guide)
15. [Testing](#-testing)
16. [Deployment](#-deployment)
17. [Limitations and Future Scope](#-limitations-and-future-scope)
18. [Academic Information](#-academic-information)

---

## 🌟 Overview

With thousands of films to choose from, picking one can take longer than watching it. **CineMatch AI** is a web application that studies movie information and user ratings, then suggests films you are likely to enjoy.

It combines two things in one place:

| 🍿 Movie discovery | 📊 Data science dashboard |
|---|---|
| Search, filter and rate movies | Statistics and interactive charts |
| Get recommendations with reasons | Clustering of similar movies |
| Keep a personal watchlist | Side-by-side model comparison |

> [!TIP]
> New here? Open **Recommendations**, pick a movie you love, and choose **Hybrid**.

---

## 🎯 Problem Statement and Objectives

**Problem.** Manual searching and filtering do not learn what a viewer likes, so users spend considerable time finding suitable movies.

**Solution.** Use Machine Learning and Data Analytics to rank movies by content similarity and rating behaviour.

| # | Objective | How it is met |
|:-:|---|---|
| 1 | Analyze a real-world dataset | MovieLens Latest Small |
| 2 | Find patterns in ratings and genres | EDA and statistics |
| 3 | Build several recommenders | Content, KNN, SVD, Hybrid |
| 4 | Compare them fairly | Hold-out evaluation |
| 5 | Explain recommendations | Shared genres and similarity scores |
| 6 | Let users interact | Ratings, watchlist, CSV inspection |

---

## ✨ Features

| Page | What you can do |
|---|---|
| 🏠 **Home** | See totals, average rating and top-rated movies |
| 🔍 **Explore** | Search by title, filter by genre, sort, rate and save |
| 🤖 **Recommendations** | Choose from four methods and get 5 to 20 results |
| 👤 **Profile and watchlist** | Review ratings, mark movies watched, remove them |
| 📊 **Analytics** | Filter by genre, read statistics, explore charts and clusters |
| 🧪 **Model performance** | Run the evaluation and compare models |
| 🗂️ **Dataset** | Inspect a CSV, find missing values and duplicates, download a cleaned copy |

---

## 🛠 Technology Stack

| Layer | Technology | Purpose |
|---|---|---|
| 🐍 Language | Python | Application logic |
| 🖥️ Interface | Streamlit | Web pages and widgets |
| 🧮 Data | Pandas, NumPy | Cleaning and matrix operations |
| 🧠 Machine Learning | scikit-learn | TF-IDF, SVD, K-Means |
| 📈 Visualization | Plotly | Interactive charts |
| 💾 Storage | SQLite | Ratings and watchlist |
| ✅ Testing | pytest, Streamlit AppTest | Automated checks |

### 🎨 Theme

| Role | Colour |
|---|---|
| Background | ![#080B14](https://img.shields.io/badge/%23080B14-080B14?style=flat-square) |
| Secondary background | ![#111827](https://img.shields.io/badge/%23111827-111827?style=flat-square) |
| Primary accent | ![#8B5CF6](https://img.shields.io/badge/%238B5CF6-8B5CF6?style=flat-square) |
| Secondary accent | ![#06B6D4](https://img.shields.io/badge/%2306B6D4-06B6D4?style=flat-square) |
| Highlight | ![#F59E0B](https://img.shields.io/badge/%23F59E0B-F59E0B?style=flat-square) |

---

## 🗃 Dataset

**Source:** [MovieLens Latest Small](https://grouplens.org/datasets/movielens/) by GroupLens Research.

| Item | Published size (approx.) |
|---|--:|
| 🎞️ Movies | 9,742 |
| ⭐ Ratings | 100,836 |
| 👥 Users | 610 |
| 🏷️ Tags | 3,683 |

| File | Main columns | Used for |
|---|---|---|
| `movies.csv` | movieId, title, genres | Content features |
| `ratings.csv` | userId, movieId, rating, timestamp | Collaborative filtering |
| `tags.csv` | userId, movieId, tag, timestamp | Content features |
| `links.csv` | movieId, imdbId, tmdbId | Downloaded for future poster support |

The app downloads these files automatically on its first run.

---

## 🏗 System Architecture

```mermaid
flowchart TB
    U(["👤 User"]) --> UI["🖥️ Streamlit interface<br/>app.py"]
    UI --> CORE["⚙️ Core logic<br/>src/core.py"]
    CORE --> LOAD["📥 Load and clean"]
    LOAD --> DATA[("🗃️ MovieLens CSV")]
    CORE --> REC["🧠 Recommenders"]
    CORE --> EVAL["🧪 Evaluation"]
    CORE --> DB[("💾 SQLite")]
    UI --> VIZ["📊 Plotly charts and K-Means"]

    classDef ui fill:#8B5CF6,stroke:#fff,color:#fff
    classDef logic fill:#06B6D4,stroke:#fff,color:#000
    classDef store fill:#F59E0B,stroke:#fff,color:#000
    class UI,VIZ ui
    class CORE,LOAD,REC,EVAL logic
    class DATA,DB store
```

### 🔄 How a recommendation is made

```mermaid
sequenceDiagram
    actor User
    participant App as Streamlit app
    participant Model as Recommender
    User->>App: Pick a movie and a method
    App->>Model: Request similarity scores
    Model-->>App: Content and rating similarity
    App->>App: Blend, rank, remove the chosen movie
    App-->>User: Ranked list with reasons
```

---

## 🧹 Data Preprocessing

| Step | Action |
|:-:|---|
| 1 | Remove duplicate movies by `movieId` |
| 2 | Drop rating rows with missing values |
| 3 | Keep one rating per user and movie |
| 4 | Keep ratings from 0.5 to 5 for known movies |
| 5 | Extract the release year from the title |
| 6 | Replace "(no genres listed)" with an empty value |
| 7 | Combine all tags of each movie into one text |
| 8 | Compute rating count and mean for each movie |

**Feature engineering** produces `year`, `tags`, `count`, `mean`, a TF-IDF matrix and a user-item rating matrix.

---

## 🧠 Machine Learning Algorithms

| Algorithm | Learns from | Strength | Weakness |
|---|---|---|---|
| 🟣 Content-Based | Genres and tags | Works for movies with no ratings | Suggests similar things only |
| 🔵 KNN Collaborative | Ratings of similar users or movies | Finds surprising links | Struggles with little data |
| 🟠 SVD | Hidden rating patterns | Compact and predicts ratings | Hard to explain |
| 🟢 Hybrid | Both content and ratings | Balances the two | Needs a weight to be chosen |
| ⚪ K-Means | Content features | Groups similar movies | Number of clusters is chosen by us |

### 1️⃣ Content-Based Filtering

Genres and tags become **TF-IDF** vectors, which give rare words more weight. Movies are compared with **cosine similarity**:

$$\text{sim}(A,B)=\frac{A\cdot B}{\lVert A\rVert\,\lVert B\rVert}$$

### 2️⃣ Collaborative Filtering

Each user's average is first subtracted from their ratings, so strict and generous raters can be compared.

- **Item-based** (movie recommendations): compares movies by the pattern of ratings they received.
- **User-based KNN** (evaluation): predicts a rating from the 40 most similar users.

$$\hat r_{ui}=\bar r_u+\frac{\sum_{v} s_{uv}\,(r_{vi}-\bar r_v)}{\sum_{v} s_{uv}+1}$$

Here the sums run over neighbours who rated movie *i*. The `+1` pulls weakly supported predictions towards the user's average.

### 3️⃣ Matrix Factorization with SVD

The centred user-item matrix is compressed into up to **30 hidden factors** with `TruncatedSVD`:

$$R_c \approx U\,\Sigma\,V^{T}$$

Unrated cells are treated as zero, meaning "the user's average". This is used in the **For my ratings** method, after you rate at least 3 movies.

### 4️⃣ Hybrid Recommendation

$$\text{Score}=\alpha\cdot\text{Content}+(1-\alpha)\cdot\text{Collaborative}$$

| α | Behaviour |
|:-:|---|
| `1.0` | Content only |
| `0.5` | Equal blend (default) |
| `0.0` | Ratings only |

For movie recommendations, both scores lie between 0 and 1. In evaluation, content scores and SVD predictions are min-max scaled before blending.

### 5️⃣ K-Means Clustering

TF-IDF features are reduced to 10 dimensions, then grouped into 2 to 12 clusters.

- 📉 **Elbow method** shows how inertia falls as clusters increase.
- 📏 **Silhouette score** shows how well separated the clusters are.
- 🗺️ **Scatter plot** shows the first two reduced dimensions.

> [!NOTE]
> Clusters are mathematical groupings, not official movie categories.

---

## 🧪 Model Evaluation

```mermaid
flowchart LR
    A["All ratings"] --> B["Split per user"]
    B -->|80%| C["Train"]
    B -->|20%| D["Test"]
    C --> E["Fit models"]
    E --> F["Predict and rank"]
    D --> G["Compare"]
    F --> G
```

| Metric | Question it answers | Better |
|---|---|:-:|
| **RMSE** | How large are rating errors, penalising big ones? | ⬇️ |
| **MAE** | What is the average rating error? | ⬇️ |
| **Precision@10** | How many of the top 10 were liked? | ⬆️ |
| **Recall@10** | How many liked movies appeared in the top 10? | ⬆️ |
| **NDCG@10** | Were liked movies ranked near the top? | ⬆️ |
| **Seconds** | How long did evaluation take? | ⬇️ |

$$\text{RMSE}=\sqrt{\frac{1}{n}\sum (\hat r-r)^2}\qquad\text{MAE}=\frac{1}{n}\sum|\hat r-r|$$

A movie counts as *relevant* if its held-out rating is 4 or higher. Up to 200 users are sampled. RMSE and MAE are not shown for Content and Hybrid because they produce ranking scores, not star ratings.

### 📋 Results

| Model | RMSE | MAE | Precision@10 | Recall@10 | NDCG@10 |
|---|:-:|:-:|:-:|:-:|:-:|
| Content | N/A | N/A | _add_ | _add_ | _add_ |
| KNN | _add_ | _add_ | _add_ | _add_ | _add_ |
| SVD | _add_ | _add_ | _add_ | _add_ | _add_ |
| Hybrid | N/A | N/A | _add_ | _add_ | _add_ |

*Fill this in from the Model performance page after running the app.*

---

## 📊 Analytics and Visualizations

**Statistics:** count, mean, median, mode, standard deviation, variance, minimum, quartiles and maximum of ratings.

| # | Chart | Insight it offers |
|:-:|---|---|
| 1 | 📊 Bar | Most rated movies |
| 2 | 🍩 Donut | Genre share |
| 3 | 📊 Bar | Movies per genre |
| 4 | 📶 Histogram | Rating distribution |
| 5 | 📈 Line | Releases by year |
| 6 | 🔥 Heatmap | Correlation of year, count and mean |
| 7 | 📦 Box | Ratings by genre |
| 8 | ⚬ Scatter | Rating count vs average |
| 9 | 🎻 Violin | Rating spread |
| 10 | 📶 Histogram | Ratings per user |
| 11 | 📉 Line | Elbow method |
| 12 | 🗺️ Scatter | K-Means clusters |

---

## 💾 Database Design

```mermaid
erDiagram
    RATINGS {
        TEXT user PK
        INT movie PK
        REAL rating "0.5 to 5"
    }
    WATCHLIST {
        TEXT user PK
        INT movie PK
        INT watched "0 or 1"
    }
```

The file `cinematch.db` is created automatically. Queries use parameters, which protects against SQL injection. The `movie` column matches `movieId` in the CSV files.

---

## 📁 Project Structure

```text
CineMatch_AI/
├── 🚀 app.py               # Interface and pages
├── 📦 requirements.txt     # Dependencies
├── 📖 README.md
├── 🙈 .gitignore
├── .streamlit/
│   └── 🎨 config.toml      # Dark theme
├── src/
│   ├── __init__.py
│   └── ⚙️ core.py          # Data, models, evaluation, database
├── tests/
│   └── ✅ test_core.py
└── dataset/                # Created on first run
```

---

## 🚀 Getting Started

**Requirements:** Python 3.10 or newer, and an internet connection for the first run.

```bash
# 1. Open the project folder
cd CineMatch_AI

# 2. Create a virtual environment
python -m venv .venv

# 3. Activate it
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # macOS / Linux

# 4. Install dependencies
pip install -r requirements.txt

# 5. Run
streamlit run app.py
```

Then open `http://localhost:8501`.

### 🩺 Troubleshooting

| Problem | Fix |
|---|---|
| Dataset download fails | Download the zip manually and place the CSV files in `dataset/` |
| `streamlit` not recognised | Run `python -m streamlit run app.py` |
| Missing module | Activate the virtual environment and reinstall |
| Port already in use | Add `--server.port 8502` |

---

## 🧭 User Guide

1. ✍️ Enter a **profile name** in the sidebar.
2. ⭐ Go to **Explore** and rate at least 3 movies.
3. 🤖 Open **Recommendations** and choose a method.
4. 📌 Save movies to your **watchlist**.
5. 📊 Explore **Analytics** and run **Model performance**.

---

## ✅ Testing

```bash
python -m pytest
```

| Test | Checks |
|---|---|
| `test_models` | Four models are evaluated and NDCG is valid |
| `test_db` | A watchlist row can be saved and read |
| `test_pages` | Every page loads without an exception |

Tests use a small made-up dataset to check the code only. They say nothing about recommendation quality.

---

## ☁ Deployment

1. Push the project to a **GitHub** repository.
2. Sign in at [share.streamlit.io](https://share.streamlit.io/).
3. Choose the repository and set the main file to `app.py`.
4. Click **Deploy**.

> [!WARNING]
> Streamlit Community Cloud storage is temporary. Ratings and watchlists can reset when the app restarts. Use a hosted database for permanent storage.

---

## 🔭 Limitations and Future Scope

| Current limitation | Future improvement |
|---|---|
| Profiles are names only | Secure login |
| No posters | TMDB poster integration |
| Uploaded CSVs are only inspected | Train on uploaded data |
| Model settings are fixed | Hyperparameter tuning |
| Tags are not split between train and test, which may favour content scores | Use training-time tags only |
| New users have no history | Ask for favourite genres |
| No report export | Automated PDF reports |

---

## 🎓 Academic Information

| Field | Details |
|---|---|
| 🏫 College | Zeal Education Society's Zeal College of Engineering and Research, Narhe, Pune |
| 💻 Department | Information Technology |
| 📘 Class | T.Y. B.Tech, Semester V |
| 🗓️ Academic Year | 2026–2027 |
| 📝 Activity | 5 & 6: End-to-End Data Analytics Mini Project |
| 👤 Student Name | [ENTER NAME] |
| 🔢 Roll Number | [ENTER ROLL NUMBER] |
| 👥 Division | [ENTER DIVISION] |
| 👩‍🏫 Faculty | [ENTER FACULTY NAME] |

### 📐 Syllabus Coverage

| Concept implemented | Official unit |
|---|---|
| Data collection and preprocessing | [MAP UNIT] |
| Statistics and EDA | [MAP UNIT] |
| Visualization | [MAP UNIT] |
| Feature engineering | [MAP UNIT] |
| Machine Learning | [MAP UNIT] |
| Model evaluation | [MAP UNIT] |

---

## 🙏 Acknowledgements

F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context.* ACM Transactions on Interactive Intelligent Systems 5, 4. Please follow the dataset's usage terms.

<div align="center">

### ⭐ If CineMatch AI helped you find a good film, star the repository!

</div>
