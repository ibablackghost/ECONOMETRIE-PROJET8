"""
API FastAPI — Projet 8 BRVM Composite

Lancer :
  .\\.venv\\Scripts\\uvicorn api:app --reload --port 8001

Docs interactives : http://127.0.0.1:8001/docs
"""

from __future__ import annotations

import copy
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from scipy import stats

from brvm import (
    DATA_DIR,
    DEFAULT_NAME,
    FORMULE_FINALE,
    PREDICTEURS,
    get_active_data_path,
    get_bundle,
    list_data_files,
    predire,
    recharger_modele,
    reset_to_synthetic,
    set_active_data_path,
    test_lr,
)
from sika_refresh import refresh_from_sika

# Enrichissement dashboard uniquement (ne modifie pas brvm.py / code cours)
FORMULE_INITIALE = "y ~ r_lag1 + r_lag2 + r_lag4 + vol_4 + vol_8 + vol_log + vol_chg"
VARS_BIVARIEES = [
    "r_lag1", "r_lag2", "r_lag4", "vol_4", "vol_8",
    "vol_log", "vol_chg", "stress_int",
]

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
    vol_4: float = Field(..., ge=0, description="Volatilité rolling 4 semaines (t-1)")


class PredictResponse(BaseModel):
    proba: float
    seuil_decision: float
    alerte: bool
    inputs: dict[str, float]


class UseDataRequest(BaseModel):
    name: str = Field(..., description="Nom du fichier dans data/, ex. brvm_reel.csv")


class RefreshSikaRequest(BaseModel):
    days: int = Field(90, ge=7, le=365, description="Lookback Sika en jours")
    file: str = Field(
        DEFAULT_NAME,
        description="CSV cible dans data/ (défaut brvm_composite_reel.csv)",
    )
    retrain: bool = Field(True, description="Réentraîner le modèle après merge")


def _check_refresh_token(x_refresh_token: str | None) -> None:
    """Si BRVM_REFRESH_TOKEN est défini, exige le même header X-Refresh-Token."""
    expected = os.environ.get("BRVM_REFRESH_TOKEN", "").strip()
    if not expected:
        return
    if not x_refresh_token or x_refresh_token.strip() != expected:
        raise HTTPException(status_code=401, detail="Token de refresh invalide")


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


def _build_analyse(bundle: dict[str, Any]) -> dict[str, Any]:
    """Construit le bloc pédagogique pour le front, hors brvm.py."""
    payload = bundle["payload"]
    meta = payload["meta"]
    A = bundle["A"]
    m1 = bundle["model_initial"]
    m4 = bundle["model"]
    seuil_dec = bundle["seuil_decision"]

    bivariees: list[dict[str, Any]] = []
    for v in VARS_BIVARIEES:
        if v not in A.columns:
            continue
        a, b = A.loc[A["y"] == 1, v], A.loc[A["y"] == 0, v]
        bivariees.append({
            "variable": v,
            "mean_y1": float(a.mean()),
            "mean_y0": float(b.mean()),
            "p_welch": float(stats.ttest_ind(a, b, equal_var=False).pvalue),
            "p_mw": float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue),
        })

    n_evt = int(A["y"].sum())
    n_params = len(PREDICTEURS)
    epv = float(n_evt / n_params) if n_params else 0.0

    lr_stat, lr_ddl, lr_p = test_lr(m4, m1)
    A_bt = A.copy()
    A_bt["vol_4_bt"] = A_bt["vol_4"] * np.log(A_bt["vol_4"].clip(lower=1e-8))
    mbt = smf.logit(FORMULE_FINALE + " + vol_4_bt", data=A_bt).fit(disp=False)
    bt_p = float(mbt.pvalues["vol_4_bt"])

    coefficients_final = [
        {
            "variable": str(name),
            "coef": float(m4.params[name]),
            "std_err": float(m4.bse[name]),
            "z": float(m4.tvalues[name]),
            "pvalue": float(m4.pvalues[name]),
        }
        for name in m4.params.index
    ]

    prevision = payload.get("prevision") or {
        "inputs": {},
        "proba": None,
        "seuil_decision": seuil_dec,
        "alerte": False,
    }

    return {
        "cadre": {
            "nb_semaines_hebdo": meta["nb_semaines_hebdo"],
            "periode": meta["periode"],
            "source": meta["source"],
            "seuil_y": float(meta["seuil_y"]),
            "quantile_seuil": float(meta["quantile_seuil"]),
            "regle_y": "r <= seuil -> y=1",
            "split": meta["split"],
            "echantillons": payload["echantillons"],
        },
        "preliminaire": {
            "taux_evenement": float(A["y"].mean()),
            "evenements": n_evt,
            "epv": epv,
            "n_params": n_params,
            "epv_ok": epv >= 10,
            "bivariees": bivariees,
        },
        "estimation": {
            "formule_initiale": meta.get("formule_initiale", FORMULE_INITIALE),
            "formule_finale": FORMULE_FINALE,
            "llr": float(m4.llr),
            "llr_pvalue": float(m4.llr_pvalue),
            "mcfadden": float(m4.prsquared),
            "aic": float(m4.aic),
            "vif": payload["modele"]["vif"],
            "lr_final_vs_initial": {
                "lr": lr_stat,
                "ddl": lr_ddl,
                "pvalue": lr_p,
            },
            "box_tidwell_vol4_pvalue": bt_p,
            "coefficients_final": coefficients_final,
        },
        "validation": {
            "seuil_decision": payload["validation"]["seuil_decision"],
            "youden": payload["validation"]["youden"],
            "discrimination": payload["validation"]["discrimination"],
            "hosmer_lemeshow": payload["validation"]["hosmer_lemeshow"],
            "confusion": payload["validation"]["confusion"],
        },
        "interpretation": {
            "odds_ratios": payload["modele"]["odds_ratios"],
        },
        "prevision": prevision,
    }


@app.get("/api/dashboard")
def dashboard() -> dict[str, Any]:
    bundle = get_bundle()
    out = copy.deepcopy(bundle["payload"])
    out["analyse"] = _build_analyse(bundle)
    return out


@app.get("/api/roc")
def roc() -> dict[str, Any]:
    return get_bundle()["payload"]["validation"]["roc"]


@app.get("/api/serie")
def serie() -> list[dict[str, Any]]:
    return get_bundle()["payload"]["serie"]


@app.post("/api/predict", response_model=PredictResponse)
def predict(body: PredictRequest) -> PredictResponse:
    result = predire(vol_4=body.vol_4)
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


@app.post("/api/data/refresh-sika")
def data_refresh_sika(
    body: RefreshSikaRequest | None = None,
    x_refresh_token: str | None = Header(default=None),
) -> dict[str, Any]:
    """
    Batch cotation : tire Sikafinance (BRVMC), fusionne le CSV, réentraîne.
    Protégé par BRVM_REFRESH_TOKEN si la variable d'environnement est définie.
    """
    _check_refresh_token(x_refresh_token)
    req = body or RefreshSikaRequest()
    target = DATA_DIR / Path(req.file).name
    try:
        result = refresh_from_sika(
            target=target,
            lookback_days=req.days,
            retrain=req.retrain,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return result
