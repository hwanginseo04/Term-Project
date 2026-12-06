from typing import List, Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .. import ml_service

router = APIRouter(prefix="/api/ml", tags=["ml"])


class TitanicIn(BaseModel):
    pclass: Literal[1, 2, 3]
    sex: Literal["male", "female"]
    age: float = Field(ge=0, le=100)
    sibsp: int = Field(ge=0, le=10)
    parch: int = Field(ge=0, le=10)
    fare: float = Field(ge=0, le=600)
    embarked: Literal["S", "C", "Q"]
    title: Literal["Mr", "Mrs", "Miss", "Master", "Rare"]


class MovieIn(BaseModel):
    gender: Literal["M", "F"]
    age: Literal[1, 18, 25, 35, 45, 50, 56]
    occupation: int = Field(ge=0, le=20)
    year: int = Field(ge=1919, le=2000)
    genres: List[str] = []


def _run(fn, *a, **kw):
    try:
        return fn(*a, **kw)
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))


@router.get("/options")
def options():
    return ml_service.options()


@router.get("/report/{dataset}")
def report(dataset: Literal["titanic", "movielens"]):
    return ml_service.report(dataset)


@router.get("/figure/{dataset}")
def figure(dataset: Literal["titanic", "movielens"]):
    p = ml_service.REPORTS / f"{dataset}_eda.png"
    if not p.exists():
        raise HTTPException(404, "EDA 이미지가 없습니다.")
    return FileResponse(p, media_type="image/png")


@router.post("/titanic/predict")
def titanic(body: TitanicIn):
    return _run(ml_service.predict_titanic, body.pclass, body.sex, body.age, body.sibsp, body.parch,
                body.fare, body.embarked, body.title)


@router.post("/movielens/predict")
def movielens(body: MovieIn):
    return _run(ml_service.predict_movielens, body.gender, body.age, body.occupation, body.year, body.genres)
