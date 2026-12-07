"""ML 학습 스크립트 (2.2 데이터 분석·머신러닝)

사용: python -m backend.ml_train
 - 데이터셋 1: Titanic (train.csv 학습 -> test.csv + genderclassmodel.csv 로 평가)
 - 데이터셋 2: MovieLens 1M (평점 4 이상 여부 예측)
 - 후보 6개 모델을 Recall / F1 / AUROC / PR-AUC 4개 지표로 CV 비교 후
   '지표별 순위 평균'이 가장 좋은 모델을 선정 -> 하이퍼파라미터 튜닝 -> 저장
산출물: models/*.joblib, reports/*.csv|json|png
"""
import json
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     cross_validate, train_test_split)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
DATA, MODELS, REPORTS = ROOT / "data", ROOT / "models", ROOT / "reports"
RAW = "https://raw.githubusercontent.com/wesm/pydata-book/3rd-edition/datasets"
SEED = 42
plt.rcParams["axes.unicode_minus"] = False

SCORING = {"recall": "recall", "f1": "f1", "auroc": "roc_auc", "pr_auc": "average_precision"}


# ---------------------------------------------------------------- 공통 유틸
def fetch(rel: str) -> Path:
    """data/ 에 없으면 pydata-book 저장소에서 내려받는다."""
    p = DATA / rel
    if not p.exists():
        import requests
        p.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(f"{RAW}/{rel}", timeout=60)
        r.raise_for_status()
        p.write_bytes(r.content)
    return p


def candidate_models() -> dict:
    return {
        "KNN": KNeighborsClassifier(),
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=SEED),
        "Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(random_state=SEED),
        "Random Forest": RandomForestClassifier(random_state=SEED, n_jobs=-1),
        "XGBoost": XGBClassifier(random_state=SEED, eval_metric="logloss", n_jobs=-1),
    }


PARAM_GRIDS = {
    "KNN": {"clf__n_neighbors": [3, 5, 7, 9, 15, 25], "clf__weights": ["uniform", "distance"]},
    "Logistic Regression": {"clf__C": [0.01, 0.1, 1, 10, 100]},
    "Naive Bayes": {"clf__var_smoothing": [1e-9, 1e-8, 1e-7, 1e-6, 1e-5]},
    "Decision Tree": {"clf__max_depth": [3, 4, 5, 7, 10], "clf__min_samples_leaf": [1, 5, 10, 20]},
    "Random Forest": {"clf__n_estimators": [100, 200, 300], "clf__max_depth": [4, 6, 8, None],
                      "clf__min_samples_leaf": [1, 3, 5]},
    "XGBoost": {"clf__n_estimators": [100, 200, 300], "clf__max_depth": [3, 4, 5, 6],
                "clf__learning_rate": [0.03, 0.05, 0.1], "clf__subsample": [0.7, 0.85, 1.0],
                "clf__colsample_bytree": [0.7, 0.85, 1.0]},
}


def make_pipe(pre, clf):
    # GaussianNB 는 dense 입력 필요 -> OneHotEncoder(sparse_output=False)
    return Pipeline([("pre", pre), ("clf", clf)])


def compare_models(X, y, pre_factory, n_splits=5):
    """6개 후보 모델 CV 비교. 지표 4개 + 순위 평균으로 최종 모델 선정."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    rows = []
    for name, clf in candidate_models().items():
        res = cross_validate(make_pipe(pre_factory(), clf), X, y, cv=cv, scoring=SCORING, n_jobs=1)
        rows.append({"Model": name, **{m.upper() if m == "f1" else m: res[f"test_{m}"].mean()
                                       for m in SCORING}})
        print(f"  {name:20s}", {k: round(v, 4) for k, v in rows[-1].items() if k != "Model"})
    df = pd.DataFrame(rows).rename(columns={"recall": "Recall", "auroc": "AUROC", "pr_auc": "PR_AUC", "F1": "F1"})
    metrics = ["Recall", "F1", "AUROC", "PR_AUC"]
    df["Avg_Rank"] = df[metrics].rank(ascending=False).mean(axis=1)
    df = df.sort_values("Avg_Rank").reset_index(drop=True)
    return df.round(4), df.loc[0, "Model"]


def tune(name, X, y, pre_factory, scoring="f1", n_iter=20):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rs = RandomizedSearchCV(make_pipe(pre_factory(), candidate_models()[name]), PARAM_GRIDS[name],
                            n_iter=n_iter, scoring=scoring, cv=cv, random_state=SEED, n_jobs=1)
    rs.fit(X, y)
    print(f"  tuned {name}: best CV {scoring}={rs.best_score_:.4f} {rs.best_params_}")
    return rs.best_estimator_, rs.best_params_, rs.best_score_


def holdout_metrics(model, X, y) -> dict:
    pred, prob = model.predict(X), model.predict_proba(X)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {"accuracy": accuracy_score(y, pred), "recall": recall_score(y, pred),
            "precision": precision_score(y, pred), "f1": f1_score(y, pred),
            "auroc": roc_auc_score(y, prob), "pr_auc": average_precision_score(y, prob),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def jdump(obj, path):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=float), encoding="utf-8")


# ---------------------------------------------------------------- Titanic
TITLE_MAP = {"Mr": "Mr", "Miss": "Miss", "Mrs": "Mrs", "Master": "Master", "Mlle": "Miss", "Ms": "Miss",
             "Mme": "Mrs"}
TITANIC_NUM = ["Age", "SibSp", "Parch", "Fare"]
TITANIC_CAT = ["Pclass", "Sex", "Embarked", "Title"]


def titanic_features(df: pd.DataFrame) -> pd.DataFrame:
    """무상태(stateless) 특성 생성: 호칭(Title) 추출. 결측치/스케일링은 Pipeline 안에서 학습 데이터로만 fit."""
    out = df.copy()
    title = out["Name"].str.extract(r" ([A-Za-z]+)\.", expand=False)
    out["Title"] = title.map(TITLE_MAP).fillna("Rare")
    out["Pclass"] = out["Pclass"].astype(str)
    return out[TITANIC_NUM + TITANIC_CAT]


def titanic_pre():
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), TITANIC_NUM),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), TITANIC_CAT),
    ])


def titanic_eda(tr: pd.DataFrame):
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    tr["Survived"].value_counts().sort_index().plot.bar(ax=ax[0, 0], color=["#d9534f", "#5cb85c"])
    ax[0, 0].set_title("Survived (0=dead, 1=alive)")
    tr.groupby("Sex")["Survived"].mean().plot.bar(ax=ax[0, 1], color="#4c78a8"); ax[0, 1].set_title("Survival rate by Sex")
    tr.groupby("Pclass")["Survived"].mean().plot.bar(ax=ax[0, 2], color="#f58518"); ax[0, 2].set_title("Survival rate by Pclass")
    tr["Age"].dropna().plot.hist(bins=30, ax=ax[1, 0], color="#72b7b2"); ax[1, 0].set_title("Age distribution")
    tr["Fare"].clip(upper=200).plot.hist(bins=30, ax=ax[1, 1], color="#b279a2"); ax[1, 1].set_title("Fare distribution (clip 200)")
    tr.groupby("Embarked")["Survived"].mean().plot.bar(ax=ax[1, 2], color="#e45756"); ax[1, 2].set_title("Survival rate by Embarked")
    plt.tight_layout(); plt.savefig(REPORTS / "titanic_eda.png", dpi=110); plt.close()

    miss = tr.isna().mean().mul(100).round(2)
    jdump({"rows": len(tr), "missing_pct": miss[miss > 0].to_dict(),
           "survival_rate": float(tr["Survived"].mean()),
           "by_sex": tr.groupby("Sex")["Survived"].mean().to_dict(),
           "by_pclass": {str(k): v for k, v in tr.groupby("Pclass")["Survived"].mean().items()}},
          REPORTS / "titanic_eda.json")


def run_titanic():
    print("\n=== [1] Titanic ===")
    tr = pd.read_csv(fetch("titanic/train.csv"))
    te = pd.read_csv(fetch("titanic/test.csv"))
    gt = pd.read_csv(fetch("titanic/genderclassmodel.csv"))
    te = te.merge(gt, on="PassengerId")  # 정답: genderclassmodel.csv
    titanic_eda(tr)

    X, y = titanic_features(tr), tr["Survived"]
    cv_df, best = compare_models(X, y, titanic_pre)
    cv_df.to_csv(REPORTS / "titanic_cv_comparison.csv", index=False)
    print("선정 모델(지표 순위 평균 1위):", best)

    model, params, cv_f1 = tune(best, X, y, titanic_pre)
    model.fit(X, y)
    m = holdout_metrics(model, titanic_features(te), te["Survived"])
    m.update({"selected_model": best, "best_params": {k: (v if isinstance(v, (int, float, str, type(None))) else str(v)) for k, v in params.items()},
              "cv_f1_after_tuning": cv_f1, "test_rows": len(te),
              "note": "정답은 genderclassmodel.csv(성별·등급 기반 규칙 모델 출력)이며 실제 생존 라벨이 아닙니다."})
    jdump(m, REPORTS / "titanic_test_metrics.json")
    print("test 성능:", {k: round(v, 4) for k, v in m.items() if isinstance(v, float)})
    joblib.dump(model, MODELS / "titanic_model.joblib")


# ---------------------------------------------------------------- MovieLens 1M
OCCUPATIONS = {0: "other", 1: "academic/educator", 2: "artist", 3: "clerical/admin", 4: "college/grad student",
               5: "customer service", 6: "doctor/health care", 7: "executive/managerial", 8: "farmer",
               9: "homemaker", 10: "K-12 student", 11: "lawyer", 12: "programmer", 13: "retired",
               14: "sales/marketing", 15: "scientist", 16: "self-employed", 17: "technician/engineer",
               18: "tradesman/craftsman", 19: "unemployed", 20: "writer"}
AGE_GROUPS = {1: "Under 18", 18: "18-24", 25: "25-34", 35: "35-44", 45: "45-49", 50: "50-55", 56: "56+"}
GENRES = ["Action", "Adventure", "Animation", "Children's", "Comedy", "Crime", "Documentary", "Drama",
          "Fantasy", "Film-Noir", "Horror", "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western"]
ML_NUM = ["Age", "Year"] + GENRES
ML_CAT = ["Gender", "Occupation"]


def movielens_pre():
    return ColumnTransformer([
        ("num", StandardScaler(), ML_NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ML_CAT),
    ])


def load_movielens() -> pd.DataFrame:
    rd = lambda f, cols: pd.read_csv(fetch(f"movielens/{f}"), sep="::", engine="python", names=cols, encoding="latin-1")
    users = rd("users.dat", ["UserID", "Gender", "Age", "Occupation", "Zip"])
    movies = rd("movies.dat", ["MovieID", "Title", "Genres"])
    ratings = rd("ratings.dat", ["UserID", "MovieID", "Rating", "Ts"])
    df = ratings.merge(users, on="UserID").merge(movies, on="MovieID")
    df["Year"] = df["Title"].str.extract(r"\((\d{4})\)\s*$", expand=False).astype(float)
    for g in GENRES:
        df[g] = df["Genres"].str.contains(g, regex=False).astype(int)
    df["Occupation"] = df["Occupation"].astype(str)
    df["Liked"] = (df["Rating"] >= 4).astype(int)
    return df


def movielens_eda(df: pd.DataFrame):
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    df["Rating"].value_counts().sort_index().plot.bar(ax=ax[0, 0], color="#4c78a8"); ax[0, 0].set_title("Rating distribution")
    df.groupby("Gender")["Rating"].mean().plot.bar(ax=ax[0, 1], color="#f58518", ylim=(3, 4)); ax[0, 1].set_title("Mean rating by Gender")
    df.groupby("Age")["Rating"].mean().plot.bar(ax=ax[0, 2], color="#72b7b2", ylim=(3, 4)); ax[0, 2].set_title("Mean rating by Age group")
    df[GENRES].sum().sort_values().plot.barh(ax=ax[1, 0], color="#b279a2"); ax[1, 0].set_title("Ratings count by Genre")
    (df[GENRES].mul(df["Rating"], axis=0).sum() / df[GENRES].sum()).sort_values().plot.barh(ax=ax[1, 1], color="#e45756", xlim=(2.8, 4.2))
    ax[1, 1].set_title("Mean rating by Genre")
    df.groupby((df["Year"] // 10 * 10))["Rating"].mean().plot(ax=ax[1, 2], marker="o"); ax[1, 2].set_title("Mean rating by Release decade")
    plt.tight_layout(); plt.savefig(REPORTS / "movielens_eda.png", dpi=110); plt.close()
    jdump({"rows": len(df), "users": int(df["UserID"].nunique()), "movies": int(df["MovieID"].nunique()),
           "liked_rate(>=4)": float(df["Liked"].mean()), "mean_rating": float(df["Rating"].mean())},
          REPORTS / "movielens_eda.json")


def run_movielens():
    print("\n=== [2] MovieLens 1M ===")
    full = load_movielens()
    movielens_eda(full)
    df = full.sample(60000, random_state=SEED)  # KNN 등 계산량 고려해 60k 표본 사용
    X, y = df[ML_NUM + ML_CAT], df["Liked"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

    cv_df, best = compare_models(Xtr, ytr, movielens_pre, n_splits=3)
    cv_df.to_csv(REPORTS / "movielens_cv_comparison.csv", index=False)
    print("선정 모델:", best)
    model, params, cv_f1 = tune(best, Xtr, ytr, movielens_pre, scoring="roc_auc", n_iter=10)
    model.fit(Xtr, ytr)
    m = holdout_metrics(model, Xte, yte)
    m.update({"selected_model": best, "cv_auroc_after_tuning": cv_f1, "test_rows": len(Xte),
              "best_params": {k: (v if isinstance(v, (int, float, str, type(None))) else str(v)) for k, v in params.items()},
              "task": "사용자·영화 특성으로 평점 4 이상(Liked) 여부 예측 (80/20 hold-out)"})
    jdump(m, REPORTS / "movielens_test_metrics.json")
    print("hold-out 성능:", {k: round(v, 4) for k, v in m.items() if isinstance(v, float)})
    joblib.dump(model, MODELS / "movielens_model.joblib")


if __name__ == "__main__":
    MODELS.mkdir(exist_ok=True); REPORTS.mkdir(exist_ok=True)
    run_titanic()
    run_movielens()
    print("\n완료: models/ 와 reports/ 확인")
