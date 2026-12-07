"""학습된 모델(models/*.joblib) 로드 및 추론, 리포트 조회"""
import json
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from .ml_train import AGE_GROUPS, GENRES, ML_CAT, ML_NUM, OCCUPATIONS, TITANIC_CAT, TITANIC_NUM

ROOT = Path(__file__).resolve().parent.parent
MODELS, REPORTS = ROOT / "models", ROOT / "reports"


@lru_cache(maxsize=4)
def _model(name: str):
    p = MODELS / f"{name}_model.joblib"
    if not p.exists():
        raise FileNotFoundError(f"{p.name} 이 없습니다. `python -m backend.ml_train` 을 먼저 실행하세요.")
    return joblib.load(p)


def models_loaded() -> dict:
    return {n: (MODELS / f"{n}_model.joblib").exists() for n in ("titanic", "movielens")}


def predict_titanic(pclass: int, sex: str, age: float, sibsp: int, parch: int, fare: float,
                    embarked: str, title: str) -> dict:
    row = pd.DataFrame([{"Age": age, "SibSp": sibsp, "Parch": parch, "Fare": fare,
                         "Pclass": str(pclass), "Sex": sex, "Embarked": embarked, "Title": title}])
    row = row[TITANIC_NUM + TITANIC_CAT]
    m = _model("titanic")
    prob = float(m.predict_proba(row)[0, 1])
    return {"survived": prob >= 0.5, "probability": prob}


def predict_movielens(gender: str, age: int, occupation: int, year: int, genres: list) -> dict:
    row = {"Age": age, "Year": year, "Gender": gender, "Occupation": str(occupation)}
    row.update({g: int(g in genres) for g in GENRES})
    df = pd.DataFrame([row])[ML_NUM + ML_CAT]
    prob = float(_model("movielens").predict_proba(df)[0, 1])
    return {"liked": prob >= 0.5, "probability": prob}


def options() -> dict:
    return {"occupations": {str(k): v for k, v in OCCUPATIONS.items()},
            "age_groups": {str(k): v for k, v in AGE_GROUPS.items()}, "genres": GENRES}


def report(name: str) -> dict:
    out = {}
    for suffix in ("eda.json", "test_metrics.json"):
        p = REPORTS / f"{name}_{suffix}"
        if p.exists():
            out[suffix.replace(".json", "")] = json.loads(p.read_text(encoding="utf-8"))
    p = REPORTS / f"{name}_cv_comparison.csv"
    out["cv_comparison"] = pd.read_csv(p).to_dict("records") if p.exists() else []
    return out
