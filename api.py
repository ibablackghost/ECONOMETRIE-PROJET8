"""
API FastAPI — Projet 8 BRVM Composite

Lancer :
  .\\.venv\\Scripts\\uvicorn api:app --reload --port 8001

Docs interactives : http://127.0.0.1:8001/docs
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from brvm import (
    DATA_DIR,
    PREDICTEURS,
    get_active_data_path,
    get_bundle,
    list_data_files,
    predire,
    recharger_modele,
    reset_to_synthetic,
    set_active_data_path,
)

app = FastAPI(
    title="BRVM Composite — API risque",
    description=(
        "Probabilité d'une forte baisse hebdomadaire de l'indice BRVM Composite "
        "(régression logistique, split chronologique apprentissage / validation / test). "
        "Tu peux uploader un vrai CSV BRVM et réentraîner le modèle."
    ),
    version="1.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    r_lag1: float = Field(..., description="Rendement semaine t-1")
    r_lag4: float = Field(..., description="Rendement semaine t-4")
    vol_4: float = Field(..., ge=0, description="Volatilité rolling 4 semaines (t-1)")
    vol_chg: float = Field(..., description="Variation relative du volume (lag 1)")


class PredictResponse(BaseModel):
    proba: float
    seuil_decision: float
    alerte: bool
    inputs: dict[str, float]


class UseDataRequest(BaseModel):
    name: str = Field(..., description="Nom du fichier dans data/, ex. brvm_reel.csv")


def _safe_filename(name: str) -> str:
    base = Path(name).name
    base = re.sub(r"[^\w.\-]+", "_", base, flags=re.UNICODE)
    if not base.lower().endswith(".csv"):
        base += ".csv"
    return base


@app.on_event("startup")
def _warmup():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    get_bundle()


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "data_file": get_active_data_path().name,
    }


@app.get("/api/meta")
def meta() -> dict[str, Any]:
    payload = get_bundle()["payload"]
    return {
        "meta": payload["meta"],
        "predicteurs": PREDICTEURS,
        "seuil_decision": payload["validation"]["seuil_decision"],
        "data_file": get_active_data_path().name,
    }


@app.get("/api/dashboard")
def dashboard() -> dict[str, Any]:
    return get_bundle()["payload"]


@app.get("/api/roc")
def roc() -> dict[str, Any]:
    return get_bundle()["payload"]["validation"]["roc"]


@app.get("/api/serie")
def serie() -> list[dict[str, Any]]:
    return get_bundle()["payload"]["serie"]


@app.post("/api/predict", response_model=PredictResponse)
def predict(body: PredictRequest) -> PredictResponse:
    result = predire(
        r_lag1=body.r_lag1,
        r_lag4=body.r_lag4,
        vol_4=body.vol_4,
        vol_chg=body.vol_chg,
    )
    return PredictResponse(**result)


# ---------------------------------------------------------------------------
# Gestion des CSV (synthétique OU vrai fichier)
# ---------------------------------------------------------------------------
@app.get("/api/data")
def data_list() -> dict[str, Any]:
    """Liste les CSV disponibles dans data/."""
    return {
        "actif": get_active_data_path().name,
        "files": list_data_files(),
        "colonnes_attendues": [
            "Date", "Ouverture", "Plus_haut", "Plus_bas", "Cloture", "Volume",
        ],
        "aliases_acceptes": [
            "Date/date", "Open/Ouverture", "High/Plus_haut",
            "Low/Plus_bas", "Close/Cloture", "Volume",
        ],
        "separateurs": [";", ","],
    }


@app.post("/api/data/upload")
async def data_upload(file: UploadFile = File(...)) -> dict[str, Any]:
    """
    Upload un CSV BRVM (Sikafinance ou équivalent).
    Le modèle est réentraîné immédiatement sur ce fichier.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="Nom de fichier manquant")

    safe = _safe_filename(file.filename)
    if safe == "brvm_composite_synthetique.csv":
        raise HTTPException(
            status_code=400,
            detail="Ce nom est réservé au fichier synthétique. Renomme ton CSV.",
        )

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    dest = DATA_DIR / safe
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Fichier vide")
    dest.write_bytes(content)

    try:
        set_active_data_path(dest)
        bundle = recharger_modele()
    except Exception as exc:
        # Ne laisse pas un CSV invalide comme actif
        reset_to_synthetic()
        recharger_modele()
        raise HTTPException(
            status_code=400,
            detail=f"CSV invalide ou insuffisant : {exc}",
        ) from exc

    meta = bundle["payload"]["meta"]
    return {
        "ok": True,
        "message": "CSV chargé et modèle réentraîné",
        "file": safe,
        "meta": meta,
        "echantillons": bundle["payload"]["echantillons"],
    }


@app.post("/api/data/use")
def data_use(body: UseDataRequest) -> dict[str, Any]:
    """Active un CSV déjà présent dans data/ et réentraîne."""
    path = DATA_DIR / Path(body.name).name
    try:
        set_active_data_path(path)
        bundle = recharger_modele()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "ok": True,
        "file": path.name,
        "meta": bundle["payload"]["meta"],
        "echantillons": bundle["payload"]["echantillons"],
    }


@app.post("/api/data/reset")
def data_reset() -> dict[str, Any]:
    """Repasse sur le CSV synthétique et réentraîne."""
    path = reset_to_synthetic()
    bundle = recharger_modele()
    return {
        "ok": True,
        "file": path.name,
        "meta": bundle["payload"]["meta"],
    }
