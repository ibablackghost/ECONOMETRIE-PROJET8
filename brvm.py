"""
Projet 8 — Probabilité d'une forte baisse du BRVM Composite
Régression logistique + découpage chronologique :
  apprentissage / validation / test

Utilisable en CLI (`python brvm.py`) ou via l'API (`api.py`).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve
from statsmodels.stats.outliers_influence import variance_inflation_factor

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DATA_DIR = Path(__file__).resolve().parent / "data"
SYNTHETIC_NAME = "brvm_composite_synthetique.csv"
DEFAULT_NAME = "brvm_composite_reel.csv"  # BRVM Composite depuis 1998 (Volume optionnel)
DATA_PATH = DATA_DIR / DEFAULT_NAME
QUANTILE_SEUIL = 0.10  # 10e centile des rendements (apprentissage uniquement)
SPLIT = (0.60, 0.20, 0.20)  # apprentissage / validation / test
RANDOM_SEED = 42
# Modèle final simplifié (ch.4 LR) : seul vol_4 apporte de l'info sur Sika
FORMULE_FINALE = "y ~ vol_4"
PREDICTEURS = ["vol_4"]

# Fichier CSV actif (modifiable via API upload)
_active_data_path: Path = DATA_PATH

COLONNES_ALIAS = {
    "date": "Date",
    "datetime": "Date",
    "ouverture": "Ouverture",
    "open": "Ouverture",
    "plus_haut": "Plus_haut",
    "plus haut": "Plus_haut",
    "high": "Plus_haut",
    "plus_bas": "Plus_bas",
    "plus bas": "Plus_bas",
    "low": "Plus_bas",
    "cloture": "Cloture",
    "clôture": "Cloture",
    "close": "Cloture",
    "adj close": "Cloture",
    "adj_close": "Cloture",
    "volume": "Volume",
    "vol": "Volume",
}


# ---------------------------------------------------------------------------
# Utilitaires
# ---------------------------------------------------------------------------
def hosmer_lemeshow(y, p, g=10):
    """Test de calibration Hosmer-Lemeshow (chapitre 5)."""
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)}).sort_values("p")
    d["groupe"] = np.arange(len(d)) * g // len(d)
    t = d.groupby("groupe").agg(n=("y", "size"), O=("y", "sum"), E=("p", "sum"))
    pbar = t.E / t.n
    denom = t.E * (1 - pbar)
    denom = denom.replace(0, np.nan)
    HL = (((t.O - t.E) ** 2) / denom).sum(skipna=True)
    return float(HL), float(stats.chi2.sf(HL, g - 2))


def test_lr(petit, grand):
    """Test du rapport de vraisemblance entre deux modèles emboîtés."""
    LR = 2 * (grand.llf - petit.llf)
    ddl = int(grand.df_model - petit.df_model)
    return float(LR), ddl, float(stats.chi2.sf(LR, ddl))


def discrimination(y, p) -> dict[str, float] | None:
    """AUC, Gini, KS."""
    y = np.asarray(y)
    p = np.asarray(p)
    if y.sum() == 0 or y.sum() == len(y):
        return None
    auc = float(roc_auc_score(y, p))
    fpr, tpr, _ = roc_curve(y, p)
    return {
        "auc": auc,
        "gini": 2 * auc - 1,
        "ks": float(np.max(tpr - fpr)),
    }


def roc_points(y, p) -> dict[str, list[float]]:
    fpr, tpr, thresholds = roc_curve(y, p)
    return {
        "fpr": fpr.tolist(),
        "tpr": tpr.tolist(),
        "thresholds": thresholds.tolist(),
    }


def meilleur_seuil(y, p):
    """Seuil qui maximise Youden (TPR - FPR) sur validation."""
    fpr, tpr, thresholds = roc_curve(y, p)
    youden = tpr - fpr
    i = int(np.argmax(youden))
    return float(thresholds[i]), float(youden[i])


def choisir_seuil(y, p, cout_fp: float = 0.15):
    """
    Seuil de décision (esprit ch.7) : compromis détection / fausses alertes.

    Sur validation, parmi les seuils (probas prédites) qui attrapent >=1 événement,
    on maximise  TP - cout_fp * FP  (pénalise les fausses alertes).
    Retourne aussi le Youden pur pour comparaison pédagogique.
    """
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    seuil_youden, score_youden = meilleur_seuil(y, p)

    # Grille dense = toutes les probas de validation (+ Youden)
    candidates = np.unique(np.concatenate([p, [seuil_youden]]))
    best_s = float(seuil_youden)
    best_score = -np.inf
    for s in candidates:
        if not np.isfinite(s):
            continue
        c = confusion_dict(y, p, float(s))
        if c["tp"] < 1:
            continue
        score = c["tp"] - cout_fp * c["fp"]
        # égalité → seuil plus haut (moins d'alertes)
        if score > best_score or (np.isclose(score, best_score) and float(s) > best_s):
            best_score = float(score)
            best_s = float(s)

    return {
        "seuil_decision": best_s,
        "score_metier": float(best_score) if np.isfinite(best_score) else None,
        "cout_fp": cout_fp,
        "seuil_youden": float(seuil_youden),
        "youden": float(score_youden),
    }


def confusion_dict(y, p, seuil: float) -> dict[str, int]:
    y = np.asarray(y).astype(int)
    pred = (np.asarray(p) > seuil).astype(int)
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    tp = int(((y == 1) & (pred == 1)).sum())
    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp}


# ---------------------------------------------------------------------------
# Données
# ---------------------------------------------------------------------------
def get_active_data_path() -> Path:
    return _active_data_path


def list_data_files() -> list[dict[str, Any]]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    active = get_active_data_path().resolve()
    files = []
    for p in sorted(DATA_DIR.glob("*.csv")):
        files.append({
            "name": p.name,
            "path": str(p),
            "size_ko": round(p.stat().st_size / 1024, 1),
            "actif": p.resolve() == active,
            "synthetique": p.name == SYNTHETIC_NAME,
        })
    return files


def set_active_data_path(path: Path) -> Path:
    """Change le CSV actif et invalide le cache modèle."""
    global _active_data_path
    path = path.resolve()
    if not path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {path}")
    if path.suffix.lower() != ".csv":
        raise ValueError("Le fichier doit être un .csv")
    _active_data_path = path
    get_bundle.cache_clear()
    return _active_data_path


def reset_to_synthetic() -> Path:
    return set_active_data_path(DATA_DIR / SYNTHETIC_NAME)


def _detect_sep(sample: str) -> str:
    return ";" if sample.count(";") >= sample.count(",") else ","


def _normaliser_colonnes(raw: pd.DataFrame) -> pd.DataFrame:
    rename = {}
    for col in raw.columns:
        key = str(col).strip().lower().replace("-", "_")
        if key in COLONNES_ALIAS:
            rename[col] = COLONNES_ALIAS[key]
        elif str(col).strip() in {
            "Date", "Ouverture", "Plus_haut", "Plus_bas", "Cloture", "Volume",
        }:
            rename[col] = str(col).strip()
    df = raw.rename(columns=rename)
    required = ["Date", "Cloture"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            "Colonnes manquantes : "
            + ", ".join(missing)
            + ". Attendu au minimum Date + Cloture "
            "(idéalement Ouverture, Plus_haut, Plus_bas, Volume)."
        )
    # Compléter OHLC / Volume si absents
    if "Ouverture" not in df.columns:
        df["Ouverture"] = df["Cloture"]
    if "Plus_haut" not in df.columns:
        df["Plus_haut"] = df[["Ouverture", "Cloture"]].max(axis=1)
    if "Plus_bas" not in df.columns:
        df["Plus_bas"] = df[["Ouverture", "Cloture"]].min(axis=1)
    if "Volume" not in df.columns:
        df["Volume"] = 0
    return df[["Date", "Ouverture", "Plus_haut", "Plus_bas", "Cloture", "Volume"]]


def charger_hebdo(path: Path) -> pd.DataFrame:
    text = path.read_text(encoding="utf-8-sig", errors="replace")[:4096]
    sep = _detect_sep(text)
    raw = pd.read_csv(path, sep=sep)
    # Si une seule colonne bizarre, retenter avec l'autre séparateur
    if raw.shape[1] == 1:
        other = "," if sep == ";" else ";"
        raw = pd.read_csv(path, sep=other)
    raw = _normaliser_colonnes(raw)

    for col in ["Ouverture", "Plus_haut", "Plus_bas", "Cloture", "Volume"]:
        raw[col] = (
            raw[col]
            .astype(str)
            .str.replace(" ", "", regex=False)
            .str.replace(",", ".", regex=False)
        )
        raw[col] = pd.to_numeric(raw[col], errors="coerce")

    # ISO (YYYY-MM-DD) d'abord, puis formats jour/mois européens
    dates = pd.to_datetime(raw["Date"], format="%Y-%m-%d", errors="coerce")
    if dates.isna().mean() > 0.2:
        dates = pd.to_datetime(raw["Date"], dayfirst=True, errors="coerce")
    if dates.isna().mean() > 0.2:
        dates = pd.to_datetime(raw["Date"], errors="coerce")
    raw["Date"] = dates
    raw = raw.dropna(subset=["Date", "Cloture"]).sort_values("Date").set_index("Date")

    if len(raw) < 30:
        raise ValueError(
            f"Trop peu d'observations ({len(raw)}). "
            "Il faut une série quotidienne suffisante pour agréger en semaines."
        )

    hebdo = raw.resample("W-FRI").agg(
        Ouverture=("Ouverture", "first"),
        Plus_haut=("Plus_haut", "max"),
        Plus_bas=("Plus_bas", "min"),
        Cloture=("Cloture", "last"),
        Volume=("Volume", "sum"),
    ).dropna()

    hebdo["r"] = hebdo["Cloture"].pct_change()
    hebdo = hebdo.dropna(subset=["r"])
    if len(hebdo) < 40:
        raise ValueError(
            f"Trop peu de semaines après agrégation ({len(hebdo)}). "
            "Fournis davantage d'historique."
        )
    return hebdo


def construire_features(hebdo: pd.DataFrame, seuil: float) -> pd.DataFrame:
    df = hebdo.copy()
    df["y"] = (df["r"] <= seuil).astype(int)

    df["r_lag1"] = df["r"].shift(1)
    df["r_lag2"] = df["r"].shift(2)
    df["r_lag4"] = df["r"].shift(4)
    df["vol_4"] = df["r"].shift(1).rolling(4).std()
    df["vol_8"] = df["r"].shift(1).rolling(8).std()
    df["vol_log"] = np.log1p(df["Volume"].shift(1))
    # Volume=0 → pct_change produit ±inf : traité comme valeur atypique (§3.5)
    vol_chg = df["Volume"].pct_change().replace([np.inf, -np.inf], np.nan)
    df["vol_chg"] = vol_chg.fillna(0).shift(1)

    rng = np.random.default_rng(RANDOM_SEED)
    bruit = rng.normal(0, 0.01, len(df))
    df["stress_int"] = (
        0.4 * (-df["r"].shift(1).clip(upper=0))
        + 0.6 * pd.Series(bruit, index=df.index)
    )

    cols = [
        "y", "r", "r_lag1", "r_lag2", "r_lag4",
        "vol_4", "vol_8", "vol_log", "vol_chg", "stress_int",
        "Cloture",
    ]
    # Cloture peut manquer si on ne l'a pas gardée
    keep = [c for c in cols if c in df.columns]
    return df[keep].dropna()


def split_chronologique(df: pd.DataFrame, ratios=SPLIT):
    n = len(df)
    n_app = int(n * ratios[0])
    n_val = int(n * ratios[1])
    A = df.iloc[:n_app].copy()
    V = df.iloc[n_app:n_app + n_val].copy()
    T = df.iloc[n_app + n_val:].copy()
    A["echantillon"] = "apprentissage"
    V["echantillon"] = "validation"
    T["echantillon"] = "test"
    return A, V, T


def _split_meta(
    d: pd.DataFrame,
    *,
    fin_override: pd.Timestamp | None = None,
) -> dict[str, Any]:
    """Meta d'un split. fin_override = date CSV réelle si la fin tombe sur un W-FRI partiel."""
    fin = fin_override if fin_override is not None else d.index.max()
    return {
        "n": int(len(d)),
        "debut": str(d.index.min().date()),
        "fin": str(pd.Timestamp(fin).date()),
        "taux_y1": float(d["y"].mean()),
        "evenements": int(d["y"].sum()),
    }


# ---------------------------------------------------------------------------
# Pipeline (pour API + CLI)
# ---------------------------------------------------------------------------
def _formule_initiale(A: pd.DataFrame) -> str:
    """
    Modèle large pour comparaison (ch.4).
    Retire les variables quasi-constantes (ex. Volume=0 → vol_log/vol_chg).
    """
    candidats = [
        "r_lag1", "r_lag2", "r_lag4", "vol_4", "vol_8", "vol_log", "vol_chg",
    ]
    gardes = []
    for v in candidats:
        if v not in A.columns:
            continue
        s = A[v]
        if s.nunique(dropna=True) <= 1:
            continue
        if float(s.std(ddof=0)) == 0.0:
            continue
        gardes.append(v)
    if not gardes:
        gardes = [c for c in PREDICTEURS if c in A.columns] or ["vol_4"]
    return "y ~ " + " + ".join(gardes)


def entrainer(data_path: Path | None = None) -> dict[str, Any]:
    """Entraîne le logit et retourne un bundle sérialisable + modèle."""
    path = Path(data_path) if data_path is not None else get_active_data_path()
    np.random.seed(RANDOM_SEED)

    hebdo = charger_hebdo(path)
    n_app_raw = int(len(hebdo) * SPLIT[0])
    seuil_y = float(hebdo["r"].iloc[:n_app_raw].quantile(QUANTILE_SEUIL))

    panel = construire_features(hebdo, seuil_y)
    A, V, T = split_chronologique(panel)

    f1 = _formule_initiale(A)
    m1 = smf.logit(f1, data=A).fit(disp=False)
    m4 = smf.logit(FORMULE_FINALE, data=A).fit(disp=False)

    X = m1.model.exog
    vifs = {
        name: float(round(variance_inflation_factor(X, j), 2))
        for j, name in enumerate(m1.model.exog_names)
        if j > 0
    }

    p_A, p_V, p_T = m4.predict(A), m4.predict(V), m4.predict(T)
    choix_seuil = choisir_seuil(V["y"], p_V)
    seuil_dec = choix_seuil["seuil_decision"]
    youden = choix_seuil["youden"]

    or_table = np.exp(pd.concat([m4.params, m4.conf_int()], axis=1))
    or_table.columns = ["OR", "IC_inf", "IC_sup"]
    odds_ratios = {
        str(idx): {
            "or": float(row["OR"]),
            "ic_inf": float(row["IC_inf"]) if np.isfinite(row["IC_inf"]) else None,
            "ic_sup": float(row["IC_sup"]) if np.isfinite(row["IC_sup"]) else None,
            "coef": float(m4.params[idx]),
        }
        for idx, row in or_table.iterrows()
    }

    date_csv = derniere_date_csv(path)
    series = [
        {"date": str(i.date()), "cloture": float(hebdo.loc[i, "Cloture"]), "r": float(hebdo.loc[i, "r"])}
        for i in hebdo.index
    ]
    # Dernier point du graphe = dernière date réelle du CSV (pas le vendredi W-FRI)
    if series:
        series[-1]["date"] = str(date_csv.date())

    prevision = prevoir_semaine_suivante(
        hebdo=hebdo, model=m4, seuil_decision=seuil_dec, derniere_date=date_csv,
    )

    payload = {
        "meta": {
            "source": str(path.name),
            "nb_semaines_hebdo": int(len(hebdo)),
            "periode": {
                "debut": str(hebdo.index.min().date()),
                # Fin affichée = dernière date du CSV, pas le vendredi W-FRI
                "fin": str(date_csv.date()),
            },
            "seuil_y": seuil_y,
            "quantile_seuil": QUANTILE_SEUIL,
            "formule": FORMULE_FINALE,
            "formule_initiale": f1,
            "predicteurs": PREDICTEURS,
            "split": {"apprentissage": SPLIT[0], "validation": SPLIT[1], "test": SPLIT[2]},
        },
        "echantillons": {
            "apprentissage": _split_meta(A),
            "validation": _split_meta(V),
            # Dernière semaine test = W-FRI ; afficher la vraie dernière séance CSV
            "test": _split_meta(
                T,
                fin_override=date_csv if T.index.max() == hebdo.index.max() else None,
            ),
        },
        "modele": {
            "llr": float(m4.llr),
            "llr_pvalue": float(m4.llr_pvalue),
            "mcfadden": float(m4.prsquared),
            "aic": float(m4.aic),
            "vif": vifs,
            "odds_ratios": odds_ratios,
        },
        "validation": {
            "seuil_decision": seuil_dec,
            "seuil_youden": choix_seuil["seuil_youden"],
            "youden": youden,
            "choix_seuil": {
                "methode": "TP - cout_fp * FP (validation, TP>=1)",
                "cout_fp": choix_seuil["cout_fp"],
                "score_metier": choix_seuil["score_metier"],
            },
            "discrimination": {
                "apprentissage": discrimination(A["y"], p_A),
                "validation": discrimination(V["y"], p_V),
                "test": discrimination(T["y"], p_T),
            },
            "hosmer_lemeshow": {
                label: {
                    "hl": hosmer_lemeshow(y, p)[0],
                    "pvalue": hosmer_lemeshow(y, p)[1],
                }
                for label, y, p in [
                    ("apprentissage", A["y"], p_A),
                    ("validation", V["y"], p_V),
                    ("test", T["y"], p_T),
                ]
            },
            "confusion": {
                "validation": confusion_dict(V["y"], p_V, seuil_dec),
                "test": confusion_dict(T["y"], p_T, seuil_dec),
            },
            "roc": {
                "apprentissage": roc_points(A["y"], p_A),
                "validation": roc_points(V["y"], p_V),
                "test": roc_points(T["y"], p_T),
            },
        },
        "serie": series,
        "prevision": prevision,
    }

    return {
        "model": m4,
        "model_initial": m1,
        "seuil_decision": seuil_dec,
        "payload": payload,
        "hebdo": hebdo,
        "A": A,
        "V": V,
        "T": T,
    }


@lru_cache(maxsize=1)
def get_bundle() -> dict[str, Any]:
    """Bundle mis en cache ; invalidé quand on change de CSV."""
    return entrainer(get_active_data_path())


def recharger_modele() -> dict[str, Any]:
    """Force un nouvel entraînement sur le CSV actif."""
    get_bundle.cache_clear()
    return get_bundle()


def derniere_date_csv(path: Path | None = None) -> pd.Timestamp:
    """Dernière date présente dans le CSV quotidien (pas le vendredi W-FRI)."""
    path = Path(path) if path is not None else get_active_data_path()
    text = path.read_text(encoding="utf-8-sig", errors="replace")[:4096]
    sep = _detect_sep(text)
    raw = pd.read_csv(path, sep=sep, usecols=[0])
    if raw.shape[1] == 0:
        raise ValueError(f"CSV sans colonne Date : {path}")
    col = raw.columns[0]
    dates = pd.to_datetime(raw[col], format="%Y-%m-%d", errors="coerce")
    if dates.isna().mean() > 0.2:
        dates = pd.to_datetime(raw[col], dayfirst=True, errors="coerce")
    dates = dates.dropna()
    if dates.empty:
        raise ValueError(f"Aucune date valide dans {path}")
    return pd.Timestamp(dates.max())


def features_semaine_suivante(
    hebdo: pd.DataFrame,
    derniere_date: pd.Timestamp | None = None,
) -> dict[str, Any]:
    """
    Construit les prédicteurs pour la semaine *après* la dernière observation.
    Les dates affichées = dernière date du CSV (Excel), pas le label W-FRI.
    """
    if len(hebdo) < 4:
        raise ValueError("Il faut au moins 4 semaines pour prévoir la suivante.")

    r = hebdo["r"]
    # Affichage : date réelle du fichier, pas le vendredi d'agrégation
    observee = pd.Timestamp(derniere_date) if derniere_date is not None else hebdo.index.max()
    cible = (observee + pd.Timedelta(weeks=1)).date()

    return {
        "derniere_semaine_observee": str(observee.date()),
        "semaine_cible": str(cible),
        "vol_4": float(r.iloc[-4:].std(ddof=1)),
    }


def predire(vol_4: float) -> dict[str, Any]:
    bundle = get_bundle()
    model = bundle["model"]
    seuil = bundle["seuil_decision"]
    X = pd.DataFrame([{"vol_4": vol_4}])
    proba = float(model.predict(X).iloc[0])
    return {
        "proba": proba,
        "seuil_decision": seuil,
        "alerte": proba > seuil,
        "inputs": {"vol_4": vol_4},
    }


def prevoir_semaine_suivante(
    hebdo: pd.DataFrame | None = None,
    model=None,
    seuil_decision: float | None = None,
    derniere_date: pd.Timestamp | None = None,
) -> dict[str, Any]:
    """Prévision réelle : dernière date du CSV → proba de forte baisse la semaine suivante."""
    path = get_active_data_path()
    if hebdo is None or model is None or seuil_decision is None:
        bundle = get_bundle()
        if hebdo is None:
            hebdo = charger_hebdo(path)
        if model is None:
            model = bundle["model"]
        if seuil_decision is None:
            seuil_decision = bundle["seuil_decision"]

    if derniere_date is None:
        try:
            derniere_date = derniere_date_csv(path)
        except Exception:
            derniere_date = hebdo.index.max()

    feats = features_semaine_suivante(hebdo, derniere_date=derniere_date)
    X = pd.DataFrame([{k: feats[k] for k in PREDICTEURS}])
    proba = float(model.predict(X).iloc[0])
    return {
        "derniere_semaine_observee": feats["derniere_semaine_observee"],
        "semaine_cible": feats["semaine_cible"],
        "inputs": {k: feats[k] for k in PREDICTEURS},
        "proba": proba,
        "seuil_decision": float(seuil_decision),
        "alerte": bool(proba > seuil_decision),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    print("=" * 70)
    print("PROJET 8 — Forte baisse BRVM Composite (logit)")
    print("=" * 70)

    bundle = entrainer()
    p = bundle["payload"]
    m = p["meta"]
    A, V, T = bundle["A"], bundle["V"], bundle["T"]
    m1, m4 = bundle["model_initial"], bundle["model"]
    seuil_dec = bundle["seuil_decision"]
    youden = p["validation"]["youden"]

    print(f"\nDonnées hebdo : {m['nb_semaines_hebdo']} semaines "
          f"({m['periode']['debut']} → {m['periode']['fin']})")
    print(f"Seuil y (10e centile, apprentissage) = {m['seuil_y']:.4%} "
          f"(r <= seuil → y=1)")

    print("\nDécoupage chronologique :")
    for name, d in p["echantillons"].items():
        print(f"  {name:14s} n={d['n']:4d}  "
              f"période {d['debut']} → {d['fin']}  "
              f"taux y=1 = {d['taux_y1']:.1%}  (événements={d['evenements']})")

    # ---- Chapitre 3 : analyses préliminaires (apprentissage) ----
    print("\n" + "-" * 70)
    print("CHAPITRE 3 — Analyses préliminaires (apprentissage)")
    print("-" * 70)
    n_evt = int(A["y"].sum())
    print(f"Taux d'événement : {A['y'].mean():.1%}  |  événements = {n_evt}")

    predicteurs = [
        "r_lag1", "r_lag2", "r_lag4", "vol_4", "vol_8",
        "vol_log", "vol_chg", "stress_int",
    ]
    print("\nMoyennes par statut + tests (Welch / Mann-Whitney) :")
    print(f"  {'variable':12s}  {'y=1':>8s}  {'y=0':>8s}  {'p_t':>8s}  {'p_MW':>8s}")
    for v in predicteurs:
        a, b = A.loc[A.y == 1, v], A.loc[A.y == 0, v]
        p_t = stats.ttest_ind(a, b, equal_var=False).pvalue
        p_mw = stats.mannwhitneyu(a, b, alternative="two-sided").pvalue
        print(f"  {v:12s}  {a.mean():8.4f}  {b.mean():8.4f}  {p_t:8.4f}  {p_mw:8.4f}")

    k_params = len(PREDICTEURS)
    epv = n_evt / k_params
    print(f"\nEPV (≈{k_params} params) = {epv:.1f}  "
          f"{'OK (≥10)' if epv >= 10 else 'ATTENTION (<10)'}")

    # ---- Chapitre 4 : estimation ----
    print("\n" + "-" * 70)
    print("CHAPITRE 4 — Estimation logit")
    print("-" * 70)

    print("\nModèle initial (toutes variables) :")
    print(m1.summary())
    print("VIF (hors constante) :", p["modele"]["vif"])

    print("\nModèle final :")
    print(m4.summary())
    print(f"LR global={m4.llr:.2f}  p={m4.llr_pvalue:.4g}  "
          f"McFadden={m4.prsquared:.3f}  AIC={m4.aic:.1f}")
    print("LR modèle final vs initial (retrait de variables) :",
          test_lr(m4, m1))

    A_bt = A.copy()
    A_bt["vol_4_bt"] = A_bt["vol_4"] * np.log(A_bt["vol_4"].clip(lower=1e-8))
    mbt = smf.logit(FORMULE_FINALE + " + vol_4_bt", data=A_bt).fit(disp=False)
    print(f"Box-Tidwell vol_4 : p={mbt.pvalues['vol_4_bt']:.4f}")

    # ---- Chapitre 5 : validation (3 échantillons) ----
    print("\n" + "-" * 70)
    print("CHAPITRE 5 — Validation (apprentissage / validation / test)")
    print("-" * 70)

    p_A, p_V, p_T = m4.predict(A), m4.predict(V), m4.predict(T)

    print("\nDiscrimination :")
    for label, d in p["validation"]["discrimination"].items():
        if d:
            print(f"  [{label}] AUC={d['auc']:.3f}  Gini={d['gini']:.3f}  KS={d['ks']:.3f}")
        else:
            print(f"  [{label}] pas assez de classes pour AUC")

    print("\nCalibration Hosmer-Lemeshow :")
    for label, hl_info in p["validation"]["hosmer_lemeshow"].items():
        ok = "(OK)" if hl_info["pvalue"] > 0.05 else "(mauvaise calibration)"
        print(f"  [{label}] HL={hl_info['hl']:.2f}  p={hl_info['pvalue']:.4f}  {ok}")

    print(f"\nSeuil de décision (compromis métier, validation) = {seuil_dec:.3f}")
    print(f"  (Youden pur serait {p['validation'].get('seuil_youden', seuil_dec):.3f}, "
          f"score Youden={youden:.3f})")

    for label, y, prob in [("validation", V["y"], p_V), ("test", T["y"], p_T)]:
        pred = (prob > seuil_dec).astype(int)
        tab = pd.crosstab(
            pd.Series(np.asarray(y), name="y réel"),
            pd.Series(np.asarray(pred), name="y prédit"),
            rownames=["y réel"],
            colnames=["y prédit"],
        )
        print(f"\nMatrice de confusion [{label}] :")
        print(tab)

    # ---- Chapitre 6 : interprétation ----
    print("\n" + "-" * 70)
    print("CHAPITRE 6 — Odds ratios")
    print("-" * 70)
    or_table = np.exp(pd.concat([m4.params, m4.conf_int()], axis=1))
    or_table.columns = ["OR", "IC_inf", "IC_sup"]
    print(or_table.round(3))

    # ---- Chapitre 7 : prévision réelle (dernière semaine Sika → suivante) ----
    print("\n" + "-" * 70)
    print("CHAPITRE 7 — Prévision (semaine suivante, données réelles)")
    print("-" * 70)
    prev = p["prevision"]
    print(f"Dernière date (CSV)       : {prev['derniere_semaine_observee']}")
    print(f"Semaine cible (+7 jours)  : {prev['semaine_cible']}")
    print("Inputs (issus de Sika) :")
    for k, v in prev["inputs"].items():
        print(f"  {k:8s} = {v:.6f}")
    print(f"P(forte baisse semaine suivante) = {prev['proba']:.1%}")
    print(f"Décision au seuil {prev['seuil_decision']:.3f} : "
          f"{'ALERTE risque' if prev['alerte'] else 'pas d’alerte'}")

    print("\n" + "=" * 70)
    print(f"Terminé. Source active : {m['source']}")
    print("=" * 70)


if __name__ == "__main__":
    main()
