# Analyse approfondie Implementation Plan

> **For agentic workers:** Implement task-by-task. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Exposer le pipeline terminal (cadre + ch.3–7) via `GET /api/dashboard` et l’afficher dans un nouvel onglet React.

**Architecture:** Enrichir `payload.analyse` dans `brvm.entrainer()` ; le front consomme le même endpoint dashboard dans `DeepAnalysis.tsx`.

**Tech Stack:** Python/FastAPI, React+Vite+TS, CSS existant.

## Global Constraints

- Pas de nouvel endpoint obligatoire
- UI cartes/tableaux (pas dump console)
- Inclure données hebdo + seuil + split avant ch.3
- Ne pas casser vue d’ensemble / simulateur / data

---

### Task 1: Backend — construire `payload["analyse"]`

**Files:**
- Modify: `brvm.py` (`entrainer`)

- [ ] Calculer bivariées + EPV + Box-Tidwell + LR + coefs dans `entrainer`
- [ ] Ajouter `analyse` au payload
- [ ] Vérifier `GET /api/dashboard` contient `analyse`

### Task 2: Front — types + onglet

**Files:**
- Modify: `econometrie-front/src/api/types.ts`
- Create: `econometrie-front/src/components/DeepAnalysis.tsx`
- Modify: `econometrie-front/src/App.tsx`
- Modify: `econometrie-front/src/index.css` (styles mineurs)

- [ ] Types `Analyse*`
- [ ] Composant DeepAnalysis (cadre → ch.7)
- [ ] Nav + rendu onglet
- [ ] Smoke check UI

---
