# Projet 8 — Probabilité d’une forte baisse du BRVM Composite

**Livrables du projet (note de cadrage → validation → recommandations → code)**

| | |
|---|---|
| **Étudiant** | *[Nom Prénom — à compléter]* |
| **Formation / cours** | *[À compléter]* |
| **Date** | 3 décembre 2026 |

---

# Livrable 1 — Note de cadrage

## 1.1 Question métier

> **Quand la volatilité récente de l’indice BRVM Composite est élevée, quel est le risque qu’une semaine à venir soit une « forte baisse », et faut-il déclencher une alerte de vigilance ?**

L’objectif n’est pas de prédire le niveau du cours, mais de produire un **signal de risque** exploitable par un décideur (gestionnaire, risk officer, comité d’investissement).

## 1.2 Définition de l’événement

- Unité d’observation : **semaine** (agrégation des séances quotidiennes, label vendredi W-FRI).
- Rendement hebdomadaire : **rₜ**.
- Sur l’**apprentissage uniquement**, on calcule le **10ᵉ centile** des rendements.
- Événement :

> **yₜ = 1**  si et seulement si  **rₜ ≤ q₀,₁₀ (apprentissage)**

| Paramètre | Valeur |
|---|---|
| Quantile | 10 % |
| Seuil empirique q₀,₁₀ | **≈ −1,71 %** |
| Lecture | semaine parmi les 10 % les plus mauvaises (référence apprentissage) |

## 1.3 Variables et signes attendus

| Variable | Définition | Signe attendu sur P(y = 1) | Motif métier |
|---|---|---|---|
| `vol_4` | Écart-type des 4 derniers rendements hebdomadaires (retardé) | **+** | Stress / turbulence → plus de risque de baisse extrême |
| `vol_8` | Idem sur 8 semaines | **+** | Même logique, horizon plus long |
| `r_lag1`, `r_lag2`, `r_lag4` | Rendements retardés | **ambigu / −** possible | Momentum ou mean-reversion ; signe non tranché a priori |
| `vol_log` | log(1 + Volumeₜ₋₁) | **+** | Activité anormale / liquidation |
| `vol_chg` | Variation relative du volume | **+** | Accélération des échanges en stress |
| `stress_int` | Interaction type stress | **+** | Amplification conjointe |

**Modèle final retenu** : seule `vol_4` est conservée (voir livrable 2). Signe observé : **positif**, conforme à l’attente.

## 1.4 Source et conditions d’accès

| Élément | Détail |
|---|---|
| Indice | **BRVM Composite** (ticker Sikafinance `BRVMC`) |
| Historique long | Fichier `data/brvm_composite_reel.csv` (séries quotidiennes OHLC + Volume) |
| Période | **25/09/1998 → 03/12/2026** |
| Mise à jour | API publique Sikafinance `POST /api/general/GetHistos` (fenêtres ≤ ~3 mois) |
| Accès | Données de marché publiques / téléchargeables ; pas de clé payante pour GetHistos dans notre usage |
| Fréquence d’analyse | Hebdomadaire après agrégation |
| Confidentialité | Aucune donnée personnelle ; projet académique |

**Condition pratique** : le Volume n’est pas homogène sur toute la période 1998–2026 (souvent nul ou irrégulier avant les années 2010). Il est donc écarté du modèle final.

---

# Livrable 2 — Analyse préliminaire (ch. 3) et modèle estimé (ch. 4)

## 2.1 Échantillon et EPV (ch. 3)

Découpage **chronologique** 60 / 20 / 20 (pas de tirage aléatoire) :

| Split | n | Période | y = 1 | Taux |
|---|---|---|---|---|
| Apprentissage | 877 | 20/11/1998 → 18/09/2015 | 86 | 9,8 % |
| Validation | 292 | 25/09/2015 → 23/04/2021 | 42 | 14,4 % |
| Test | 293 | 30/04/2021 → 03/12/2026 | 16 | 5,5 % |

- Événements en apprentissage : **86**
- Paramètres du modèle final : **1** (`vol_4`)
- **EPV = 86 / 1 = 86** (≥ 10) → règle empirique d’événements par variable **respectée**.

## 2.2 Analyses bivariées (apprentissage)

Comparaison des moyennes y = 1 vs y = 0 (Welch + Mann–Whitney) :

| Variable | Moy. y = 1 | Moy. y = 0 | p Welch | p MW | Lecture |
|---|---|---|---|---|---|
| `vol_4` | 0,0203 | 0,0127 | **0,005** | **≪ 0,001** | Fort lien : volatilité plus haute avant les fortes baisses |
| `vol_8` | 0,0219 | 0,0145 | **0,002** | **≪ 0,001** | Même sens |
| `stress_int` | 0,0045 | 0,0017 | **0,021** | **0,024** | Lien modéré |
| `r_lag1` | −0,0018 | 0,0018 | 0,43 | **0,0001** | Signal faible / non linéaire |
| `r_lag2` | 0,0014 | 0,0013 | 0,99 | **0,005** | Peu convaincant en moyenne |
| `r_lag4` | 0,0018 | 0,0013 | 0,84 | 0,61 | Non retenu |
| `vol_log` / `vol_chg` | 0 | 0 | — | — | Non informatifs sur 1998+ (volume défaillant) |

**Conclusion ch. 3** : le signal le plus propre et aligné avec le signe attendu est la **volatilité des rendements** (`vol_4` / `vol_8`), pas le volume.

## 2.3 Modèle estimé (ch. 4)

### Spécification

- **Initiale (large)** : `y ~ r_lag1 + r_lag2 + r_lag4 + vol_4 + vol_8`
- **Finale (parcimonieuse)** : **y ~ vol_4**

Forme probabiliste du logit final :

> **P(y = 1 | vol₄) = 1 / (1 + exp( − (β₀ + β₁ · vol₄) ))**

avec β₀ (constante) et β₁ (effet de la volatilité) estimés par maximum de vraisemblance.

VIF (spécification large) : tous < 5 (`vol_4` ≈ 2,49 ; `vol_8` ≈ 2,32) → pas de colinéarité bloquante, mais redondance partielle vol_4/vol_8.

Test LR **final vs initial** : LR = 4,12 ; ddl = 4 ; **p = 0,39**.  
→ On ne rejette pas l’hypothèse que les variables retirées n’apportent rien de significatif : la simplification est acceptable.

### Estimation du modèle final

| Variable | Coefficient | Err. std. | z | p-value |
|---|---|---|---|---|
| Intercept | −2,532 | 0,150 | −16,88 | ≪ 0,001 |
| `vol_4` | **+20,688** | 6,049 | **3,42** | **0,00063** |

| Indicateur | Valeur |
|---|---|
| LR χ² (vs constante) | 13,21 |
| p (LR) | **2,8 × 10⁻⁴** |
| McFadden R² | 0,023 |
| AIC | 553,5 |

**Lecture** : `vol_4` est significatif et de signe **positif** (conforme au cadrage). Le McFadden est faible : normal pour un événement rare en finance, le modèle sert surtout au **tri du risque**, pas à une explication exhaustive.

Box–Tidwell sur `vol_4` : p ≈ 0,002 → possible non-linéarité ; on conserve la forme linéaire pour la lisibilité métier, en notant la limite.

---

# Livrable 3 — Dossier de validation (ch. 5) — échantillon test

Le seuil de décision est **figé sur la validation**, puis appliqué **sans retouche** au test.

## 3.1 Choix du seuil (validation)

- Youden (référence) : score ≈ 0,209
- **Critère métier retenu** : maximiser **TP − 0,15 × FP** (avec TP ≥ 1)
- Seuil de décision : **0,1064** (≈ 10,6 %)

## 3.2 Discrimination

| Échantillon | AUC | Gini | KS |
|---|---|---|---|
| Apprentissage | 0,647 | 0,294 | 0,276 |
| Validation | 0,597 | 0,193 | 0,209 |
| **Test** | **0,613** | **0,225** | **0,266** |

Sur le **test**, l’AUC ≈ **0,61** : discrimination **modérée**, meilleure que le hasard, sans surperformance spectaculaire.

## 3.3 Calibration (Hosmer–Lemeshow)

| Échantillon | HL | p-value |
|---|---|---|
| Apprentissage | 28,44 | 0,0004 |
| Validation | 22,45 | 0,004 |
| **Test** | **10,43** | **0,236** |

Sur le test, on **ne rejette pas** la calibration au seuil 5 %.

## 3.4 Matrice de confusion — test (seuil 0,1064)

|  | Pred 0 | Pred 1 |
|---|---|---|
| y = 0 | **TN 252** | FP 25 |
| y = 1 | FN 14 | **TP 2** |

| Indicateur test | Valeur |
|---|---|
| Accuracy | ≈ 86,7 % *(trompeuse : classe rare)* |
| Sensibilité (rappel) | 2 / 16 = **12,5 %** |
| Spécificité | 252 / 277 ≈ **91,0 %** |
| Précision (si alerte) | 2 / 27 ≈ **7,4 %** |

**Synthèse validation test** : le dispositif est plutôt **conservateur en fausses alertes relatives au volume de non-événements**, mais **rate beaucoup d’événements** (FN élevés). C’est cohérent avec un critère qui pénalise les FP et avec un phénomène rare (16 événements seulement sur 293 semaines).

---

# Livrable 4 — Interprétation et recommandations (ch. 6–7)  
*(langage décideur)*

## 4.1 Ce que dit le modèle (ch. 6)

En termes simples :

1. **Quand la volatilité des 4 dernières semaines monte, le risque d’une semaine très mauvaise augmente.**
2. Le modèle est **statistiquement significatif**, mais **n’explique qu’une petite part** du hasard de marché.
3. Il sert à **prioriser la vigilance**, pas à garantir une prévision de baisse.

Traduction décideur du coefficient : *toutes choses égales par ailleurs, un marché plus agité (volatilité récente plus haute) fait monter la probabilité estimée d’entrer dans le décile des pires semaines.*

## 4.2 Règle d’alerte (ch. 7)

> **ALERTE**  si  **P̂(forte baisse) > 10,6 %**

Sinon : **pas d’alerte** (surveillance normale).

### Situation au 3 décembre 2026

| Indicateur | Valeur |
|---|---|
| Dernière séance | 03/12/2026 |
| Semaine cible | **10/12/2026** |
| Volatilité `vol_4` | ≈ 0,065 |
| Probabilité estimée | **≈ 23 %** |
| Seuil | 10,6 % |
| **Décision** | **ALERTE** |

## 4.3 Recommandations d’usage

| À faire | À ne pas faire |
|---|---|
| Traiter l’alerte comme un **niveau de vigilance** (revue des expositions, limites, liquidité) | Croire que « 23 % = baisse certaine » |
| Suivre l’évolution de `vol_4` en fin de semaine | Remplacer l’analyse fondamentale / discretionary |
| Recaler périodiquement le seuil si le régime de marché change | Optimiser le seuil sur le test (fuite d’info) |
| Documenter chaque alerte (date, proba, décision humaine) | Automatiser un ordre de vente sans validation |

**Message comité** : *Au 3 décembre 2026, le signal place le risque de forte baisse hebdomadaire au-dessus du seuil interne. Recommandation : vigilance renforcée pour la semaine du 10 décembre, sans engager une décision mécanique uniquement sur ce score.*

---

# Livrable 5 — Code reproductible et soutenance

## 5.1 Code reproductible

Dépôt : projet `econometrie-test`

| Élément | Fichier / commande |
|---|---|
| Pipeline statistique | `brvm.py` |
| API | `api.py` |
| Refresh cotations | `sika_refresh.py` |
| Interface | `streamlit_app.py` |
| Données | `data/brvm_composite_reel.csv` |
| Dépendances | `requirements.txt` |

**Reproduire l’analyse (CLI)** :

```bash
.\.venv\Scripts\python.exe brvm.py
```

**Dashboard** :

```bash
.\.venv\Scripts\streamlit.exe run streamlit_app.py
```

**Mettre à jour les cotations** :

```bash
.\.venv\Scripts\python.exe sika_refresh.py --days 90
```

Le split, le seuil y, le modèle final et le seuil d’alerte sont **déterministes** à données fixées (pas de seed aléatoire sur le découpage).

## 5.2 Plan de soutenance (15 minutes)

| Temps | Contenu |
|---|---|
| 0–2 min | Question métier + définition de l’événement y |
| 2–5 min | Données BRVM, agrégation hebdo, split chronologique |
| 5–8 min | Ch. 3–4 : bivarié → pourquoi `y ~ vol_4` |
| 8–11 min | Ch. 5 : AUC test, confusion, limites (événements rares) |
| 11–14 min | Ch. 6–7 : alerte actuelle (23 %, 10 déc.) + recommandations |
| 14–15 min | Démo code / dashboard + questions |

---

## Annexes rapides

- Formule finale : `y ~ vol_4`
- Source affichée : `brvm_composite_reel.csv`
- Batch optionnel : tâche Windows `BRVM-Sika-Refresh-18h` (18:00)

*Document structuré selon les 5 livrables attendus du projet.*
