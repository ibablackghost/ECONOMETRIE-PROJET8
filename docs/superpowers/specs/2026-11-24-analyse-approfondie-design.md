# Analyse approfondie — Design

Date : 2026-11-24  
Projets : `econometrie-test` (API / `brvm.py`) + `econometrie-front` (React)

## Objectif

Ajouter un onglet **Analyse approfondie** au dashboard React qui reprend **toutes les étapes du terminal** (`brvm.py` main) en UI propre (cartes / tableaux), alimentée par l’API.

La « Vue d’ensemble » existante reste inchangée dans son rôle (résumé opérationnel).

## Décisions validées

- Nouvel onglet dans la nav (pas une section collée en bas du dashboard)
- Approche A : enrichir le payload de `GET /api/dashboard`
- Contenu = pipeline complet, UI cartes/tableaux (pas de dump console)
- Inclure l’intro terminal : données hebdo + seuil y + découpage chronologique, puis chapitres 3 → 7

## Architecture

```
brvm.entrainer()  →  bundle (inchangé, code cours)
                         ↓
              api._build_analyse(bundle)  →  GET /api/dashboard (+ analyse)
                                                      ↓
                                       DeepAnalysis.tsx (nouvel onglet)
```

- Front : `econometrie-front`
- Back : enrichissement **uniquement dans `api.py`** — **ne pas modifier `brvm.py`** (cadre du cours)

## Payload API — nouveau bloc `analyse`

Enrichir le dict retourné par `entrainer()` :

```json
{
  "meta": { "...existant..." },
  "echantillons": { "...existant..." },
  "modele": { "...existant..." },
  "validation": { "...existant..." },
  "serie": [ "...existant..." ],
  "analyse": {
    "cadre": {
      "nb_semaines_hebdo": 573,
      "periode": { "debut": "2015-01-16", "fin": "2026-01-02" },
      "source": "brvm_composite_synthetique.csv",
      "seuil_y": -0.027522,
      "quantile_seuil": 0.10,
      "regle_y": "r <= seuil -> y=1",
      "split": { "apprentissage": 0.6, "validation": 0.2, "test": 0.2 },
      "echantillons": {
        "apprentissage": { "n": 0, "debut": "", "fin": "", "taux_y1": 0, "evenements": 0 },
        "validation": { "...": "..." },
        "test": { "...": "..." }
      }
    },
    "preliminaire": {
      "taux_evenement": 0.103,
      "evenements": 35,
      "epv": 8.8,
      "n_params": 4,
      "epv_ok": false,
      "bivariees": [
        {
          "variable": "r_lag1",
          "mean_y1": -0.0025,
          "mean_y0": -0.0029,
          "p_welch": 0.922,
          "p_mw": 0.9253
        }
      ]
    },
    "estimation": {
      "formule_initiale": "y ~ r_lag1 + r_lag2 + r_lag4 + vol_4 + vol_8 + vol_log + vol_chg",
      "formule_finale": "y ~ r_lag1 + r_lag4 + vol_4 + vol_chg",
      "llr": 0,
      "llr_pvalue": 0,
      "mcfadden": 0,
      "aic": 0,
      "vif": { "r_lag1": 1.2 },
      "lr_final_vs_initial": { "lr": 0, "ddl": 0, "pvalue": 0 },
      "box_tidwell_vol4_pvalue": 0.12,
      "coefficients_final": [
        { "variable": "Intercept", "coef": 0, "std_err": 0, "z": 0, "pvalue": 0 }
      ]
    },
    "validation": {
      "seuil_decision": 0.1,
      "youden": 0.2,
      "discrimination": { "...réutilise structure existante..." },
      "hosmer_lemeshow": { "...réutilise structure existante..." },
      "confusion": { "validation": {}, "test": {} }
    },
    "interpretation": {
      "odds_ratios": { "...réutilise modele.odds_ratios..." }
    },
    "prevision": {
      "inputs": {
        "r_lag1": -0.02,
        "r_lag4": 0.01,
        "vol_4": 0.025,
        "vol_chg": 0.15
      },
      "proba": 0.12,
      "seuil_decision": 0.1,
      "alerte": true
    }
  }
}
```

### Notes d’implémentation back

- Calculer les bivariées (Welch / Mann-Whitney) et l’EPV **dans `entrainer()`**, pas seulement dans `main()` print.
- Calculer Box-Tidwell et LR final vs initial dans `entrainer()` pour qu’ils soient dans le payload.
- Coefficients du modèle final : extraire params / bse / z / pvalues de `m4` (équivalents utiles du `summary()`, sans renvoyer le texte brut).
- `cadre.echantillons` peut référencer / dupliquer `echantillons` top-level pour que l’onglet soit autonome.
- Pas de nouvel endpoint obligatoire : `GET /api/dashboard` renvoie déjà `get_bundle()["payload"]`.

## Front — navigation

Dans `App.tsx` :

| id | label | hint |
|----|--------|------|
| `dashboard` | Vue d’ensemble | (inchangé) |
| `analyse` | Analyse approfondie | Pipeline logit ch.3–7 |
| `simulator` | Simulateur | (inchangé) |
| `data` | Données | (inchangé) |

Nouveau composant : `src/components/DeepAnalysis.tsx`  
Types étendus dans `src/api/types.ts`.

## Front — UI de l’onglet

Design system existant (`surface`, `data-table`, `kpi`, badges ok/warn).

### Sommaire (ancres)

Liens : Cadre → Ch.3 → Ch.4 → Ch.5 → Ch.6 → Ch.7

### 0. Cadre données

- Données hebdo : n semaines, période, source
- Seuil y + règle
- Découpage chronologique (rail + grille n / dates / taux / événements) — même logique visuelle que le dashboard

### 1. Chapitre 3 — Analyses préliminaires

- KPI : taux d’événement, événements, EPV (+ badge OK / ATTENTION)
- Tableau bivarié ; highlight si `p_welch < 0.05` ou `p_mw < 0.05`

### 2. Chapitre 4 — Estimation

- Formules initial / final
- KPI : LR, p, McFadden, AIC
- Tableau VIF
- LR final vs initial
- Box-Tidwell `vol_4`
- Tableau coefficients (coef, std err, z, p)

### 3. Chapitre 5 — Validation

- Discrimination par split
- Hosmer-Lemeshow + badge calibration
- Seuil décision + Youden
- Matrices confusion validation / test (réutiliser `ConfusionMatrix`)

### 4. Chapitre 6 — Odds ratios

- Tableau OR / IC / coef + aide courte (OR > 1 = augmente le risque)

### 5. Chapitre 7 — Prévision

- Inputs de l’exemple + proba + décision alerte
- Lien discret vers l’onglet Simulateur pour explorer d’autres valeurs

## Hors scope

- Refonte visuelle globale
- Nouveau endpoint `/api/analyse` (sauf besoin futur)
- Dump texte du `summary()` statsmodels
- VIF / Box-Tidwell / séparation pour toutes les variables hors ce qui est déjà dans le terminal actuel

## Critères d’acceptation

1. Onglet « Analyse approfondie » visible et chargeable quand l’API est up
2. Affiche cadre (hebdo + seuil + split) puis chapitres 3→7
3. Les chiffres correspondent au terminal pour le même CSV actif
4. EPV &lt; 10 affiche ATTENTION
5. Vue d’ensemble / simulateur / données restent fonctionnels
6. Types TypeScript à jour ; pas d’erreur console sur champs manquants

## Fichiers touchés (prévision)

**Back**

- `brvm.py` — construire `payload["analyse"]` dans `entrainer()`
- (optionnel) factoriser helpers partagés avec `main()` pour éviter la duplication print/payload

**Front**

- `src/App.tsx` — onglet
- `src/api/types.ts` — types `analyse`
- `src/components/DeepAnalysis.tsx` — nouveau
- `src/index.css` — styles mineurs (sommaire, badges chapitre) si besoin
