"""
Projet 8 — Probabilité d'une forte baisse du BRVM Composite
Régression logistique + découpage chronologique :
  apprentissage / validation / test
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve
from statsmodels.stats.outliers_influence import variance_inflation_factor

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DATA_PATH = Path(__file__).resolve().parent / "data" / "brvm_composite_synthetique.csv"
QUANTILE_SEUIL = 0.10  # 10e centile des rendements (apprentissage uniquement)
SPLIT = (0.60, 0.20, 0.20)  # apprentissage / validation / test
RANDOM_SEED = 42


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
    return LR, ddl, float(stats.chi2.sf(LR, ddl))


def metrics_discrimination(y, p, label=""):
    """AUC, Gini, KS."""
    y = np.asarray(y)
    p = np.asarray(p)
    if y.sum() == 0 or y.sum() == len(y):
        print(f"  [{label}] pas assez de classes pour AUC")
        return
    auc = roc_auc_score(y, p)
    fpr, tpr, _ = roc_curve(y, p)
    ks = float(np.max(tpr - fpr))
    print(f"  [{label}] AUC={auc:.3f}  Gini={2 * auc - 1:.3f}  KS={ks:.3f}")
    return auc


def meilleur_seuil(y, p):
    """Seuil qui maximise Youden (TPR - FPR) sur validation."""
    fpr, tpr, thresholds = roc_curve(y, p)
    youden = tpr - fpr
    i = int(np.argmax(youden))
    return float(thresholds[i]), float(youden[i])


# ---------------------------------------------------------------------------
# 1. Chargement & agrégation hebdomadaire
# ---------------------------------------------------------------------------
def charger_hebdo(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, sep=";")
    raw["Date"] = pd.to_datetime(raw["Date"])
    raw = raw.sort_values("Date").set_index("Date")

    hebdo = raw.resample("W-FRI").agg(
        Ouverture=("Ouverture", "first"),
        Plus_haut=("Plus_haut", "max"),
        Plus_bas=("Plus_bas", "min"),
        Cloture=("Cloture", "last"),
        Volume=("Volume", "sum"),
    ).dropna()

    hebdo["r"] = hebdo["Cloture"].pct_change()
    return hebdo.dropna(subset=["r"])


# ---------------------------------------------------------------------------
# 2. Cible y + features (sans fuite d'information)
# ---------------------------------------------------------------------------
def construire_features(hebdo: pd.DataFrame, seuil: float) -> pd.DataFrame:
    df = hebdo.copy()
    df["y"] = (df["r"] <= seuil).astype(int)

    # Predicteurs connus en fin de semaine t-1 pour expliquer y_t
    df["r_lag1"] = df["r"].shift(1)
    df["r_lag2"] = df["r"].shift(2)
    df["r_lag4"] = df["r"].shift(4)
    df["vol_4"] = df["r"].shift(1).rolling(4).std()
    df["vol_8"] = df["r"].shift(1).rolling(8).std()
    df["vol_log"] = np.log1p(df["Volume"].shift(1))
    df["vol_chg"] = df["Volume"].pct_change().shift(1)
    # Proxy stress international indépendant (simulé ; à remplacer par VIX/MSCI plus tard)
    rng = np.random.default_rng(RANDOM_SEED)
    bruit = rng.normal(0, 0.01, len(df))
    df["stress_int"] = (
        0.4 * (-df["r"].shift(1).clip(upper=0))
        + 0.6 * pd.Series(bruit, index=df.index)
    ).shift(0)  # déjà basé sur r_{t-1}

    cols = [
        "y", "r", "r_lag1", "r_lag2", "r_lag4",
        "vol_4", "vol_8", "vol_log", "vol_chg", "stress_int",
    ]
    return df[cols].dropna()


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


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    np.random.seed(RANDOM_SEED)
    print("=" * 70)
    print("PROJET 8 — Forte baisse BRVM Composite (logit)")
    print("=" * 70)

    # ---- Données ----
    hebdo = charger_hebdo(DATA_PATH)
    print(f"\nDonnées hebdo : {len(hebdo)} semaines "
          f"({hebdo.index.min().date()} → {hebdo.index.max().date()})")

    # Seuil y calcule UNIQUEMENT sur la partie apprentissage (anti-fuite)
    n_app_raw = int(len(hebdo) * SPLIT[0])
    seuil = hebdo["r"].iloc[:n_app_raw].quantile(QUANTILE_SEUIL)
    print(f"Seuil y (10e centile, apprentissage) = {seuil:.4%} "
          f"(r <= seuil → y=1)")

    panel = construire_features(hebdo, seuil)
    A, V, T = split_chronologique(panel)
    print(f"\nDécoupage chronologique :")
    for name, d in [("Apprentissage", A), ("Validation", V), ("Test", T)]:
        print(f"  {name:14s} n={len(d):4d}  "
              f"période {d.index.min().date()} → {d.index.max().date()}  "
              f"taux y=1 = {d['y'].mean():.1%}  (événements={int(d['y'].sum())})")

    # ---- Chapitre 3 : analyses préliminaires (apprentissage) ----
    print("\n" + "-" * 70)
    print("CHAPITRE 3 — Analyses préliminaires (apprentissage)")
    print("-" * 70)
    n_evt = int(A["y"].sum())
    print(f"Taux d'événement : {A['y'].mean():.1%}  |  événements = {n_evt}")

    predicteurs = ["r_lag1", "r_lag2", "r_lag4", "vol_4", "vol_8",
                   "vol_log", "vol_chg", "stress_int"]
    print("\nMoyennes par statut + tests (Welch / Mann-Whitney) :")
    print(f"  {'variable':12s}  {'y=1':>8s}  {'y=0':>8s}  {'p_t':>8s}  {'p_MW':>8s}")
    for v in predicteurs:
        a, b = A.loc[A.y == 1, v], A.loc[A.y == 0, v]
        p_t = stats.ttest_ind(a, b, equal_var=False).pvalue
        p_mw = stats.mannwhitneyu(a, b, alternative="two-sided").pvalue
        print(f"  {v:12s}  {a.mean():8.4f}  {b.mean():8.4f}  {p_t:8.4f}  {p_mw:8.4f}")

    # EPV
    k_params = 4  # modèle final prévu (hors constante)
    epv = n_evt / k_params
    print(f"\nEPV (≈{k_params} params) = {epv:.1f}  "
          f"{'OK (≥10)' if epv >= 10 else 'ATTENTION (<10)'}")

    # ---- Chapitre 4 : estimation ----
    print("\n" + "-" * 70)
    print("CHAPITRE 4 — Estimation logit")
    print("-" * 70)

    f1 = "y ~ r_lag1 + r_lag2 + r_lag4 + vol_4 + vol_8 + vol_log + vol_chg"
    m1 = smf.logit(f1, data=A).fit(disp=False)
    print("\nModèle initial (toutes variables) :")
    print(m1.summary())

    X = m1.model.exog
    vifs = [round(variance_inflation_factor(X, j), 2) for j in range(1, X.shape[1])]
    print("VIF (hors constante) :", dict(zip(m1.model.exog_names[1:], vifs)))

    # Modèle simplifié (EPV : peu d'événements → peu de paramètres)
    f4 = "y ~ r_lag1 + r_lag4 + vol_4 + vol_chg"
    m4 = smf.logit(f4, data=A).fit(disp=False)
    print("\nModèle final :")
    print(m4.summary())
    print(f"LR global={m4.llr:.2f}  p={m4.llr_pvalue:.4g}  "
          f"McFadden={m4.prsquared:.3f}  AIC={m4.aic:.1f}")

    print("LR modèle final vs initial (retrait de variables) :",
          test_lr(m4, m1))

    # Box-Tidwell sur vol_4 (strictement > 0)
    A_bt = A.copy()
    A_bt["vol_4_bt"] = A_bt["vol_4"] * np.log(A_bt["vol_4"].clip(lower=1e-8))
    mbt = smf.logit(f4 + " + vol_4_bt", data=A_bt).fit(disp=False)
    print(f"Box-Tidwell vol_4 : p={mbt.pvalues['vol_4_bt']:.4f}")

    # ---- Chapitre 5 : validation (3 échantillons) ----
    print("\n" + "-" * 70)
    print("CHAPITRE 5 — Validation (apprentissage / validation / test)")
    print("-" * 70)

    p_A = m4.predict(A)
    p_V = m4.predict(V)
    p_T = m4.predict(T)

    print("\nDiscrimination :")
    metrics_discrimination(A["y"], p_A, "apprentissage")
    metrics_discrimination(V["y"], p_V, "validation")
    metrics_discrimination(T["y"], p_T, "test")

    print("\nCalibration Hosmer-Lemeshow :")
    for label, y, p in [("apprentissage", A["y"], p_A),
                        ("validation", V["y"], p_V),
                        ("test", T["y"], p_T)]:
        hl, p_hl = hosmer_lemeshow(y, p)
        print(f"  [{label}] HL={hl:.2f}  p={p_hl:.4f}  "
              f"{'(OK)' if p_hl > 0.05 else '(mauvaise calibration)'}")

    # Seuil choisi sur VALIDATION, évalué sur TEST
    seuil_dec, youden = meilleur_seuil(V["y"], p_V)
    print(f"\nSeuil de décision (max Youden sur validation) = {seuil_dec:.3f} "
          f"(Youden={youden:.3f})")

    for label, y, p in [("validation", V["y"], p_V), ("test", T["y"], p_T)]:
        pred = (p > seuil_dec).astype(int)
        tab = pd.crosstab(
            pd.Series(y.values, name="y réel"),
            pd.Series(pred.values, name="y prédit"),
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

    # ---- Chapitre 7 : prévision d'une semaine type ----
    print("\n" + "-" * 70)
    print("CHAPITRE 7 — Prévision (semaine fictive)")
    print("-" * 70)
    nouveau = pd.DataFrame({
        "r_lag1": [-0.02],
        "r_lag4": [0.01],
        "vol_4": [0.025],
        "vol_chg": [0.15],
    })
    pd_hat = float(m4.predict(nouveau).iloc[0])
    print(f"P(forte baisse semaine suivante) = {pd_hat:.1%}")
    print(f"Décision au seuil {seuil_dec:.3f} : "
          f"{'ALERTE risque' if pd_hat > seuil_dec else 'pas d’alerte'}")

    print("\n" + "=" * 70)
    print("Terminé. Remplace data/brvm_composite_synthetique.csv par tes vraies données.")
    print("=" * 70)


if __name__ == "__main__":
    main()
