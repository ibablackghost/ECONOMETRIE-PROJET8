"""
Récupération automatique des cotations BRVM Composite via Sikafinance
et fusion dans le CSV local (brvm_composite_reel.csv par défaut).

Usage CLI :
  .\\.venv\\Scripts\\python.exe sika_refresh.py
  .\\.venv\\Scripts\\python.exe sika_refresh.py --days 90 --no-retrain
"""

from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from brvm import (
    DATA_DIR,
    DEFAULT_NAME,
    get_active_data_path,
    recharger_modele,
    set_active_data_path,
)

SIKA_URL = "https://www.sikafinance.com/api/general/GetHistos"
SIKA_TICKER = "BRVMC"
# Limite API Sika : fenêtre max ~3 mois
MAX_WINDOW_DAYS = 89
CSV_COLS = ["Date", "Ouverture", "Plus_haut", "Plus_bas", "Cloture", "Volume"]


def _sika_headers() -> dict[str, str]:
    return {
        "Content-Type": "application/json;charset=UTF-8",
        "Accept": "application/json, text/plain, */*",
        "Origin": "https://www.sikafinance.com",
        "Referer": "https://www.sikafinance.com/marches/historiques/BRVMC",
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        ),
    }


def fetch_sika_window(datedeb: date, datefin: date, ticker: str = SIKA_TICKER) -> pd.DataFrame:
    """POST GetHistos pour une fenêtre (≤ ~89 j)."""
    if datedeb > datefin:
        return pd.DataFrame(columns=CSV_COLS)

    body = json.dumps(
        {
            "ticker": ticker,
            "datedeb": datedeb.isoformat(),
            "datefin": datefin.isoformat(),
            "xperiod": "0",
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        SIKA_URL, data=body, headers=_sika_headers(), method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            payload = json.load(resp)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"Sikafinance HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Sikafinance inaccessible : {exc}") from exc

    rows = payload.get("lst") or []
    if not rows:
        return pd.DataFrame(columns=CSV_COLS)

    df = pd.DataFrame(rows)
    # Formats Sika : Date jj/mm/aaaa, Open/High/Low/Close/Volume
    out = pd.DataFrame(
        {
            "Date": pd.to_datetime(df["Date"], dayfirst=True, errors="coerce"),
            "Ouverture": pd.to_numeric(df.get("Open"), errors="coerce"),
            "Plus_haut": pd.to_numeric(df.get("High"), errors="coerce"),
            "Plus_bas": pd.to_numeric(df.get("Low"), errors="coerce"),
            "Cloture": pd.to_numeric(df.get("Close"), errors="coerce"),
            "Volume": pd.to_numeric(df.get("Volume"), errors="coerce").fillna(0),
        }
    )
    out = out.dropna(subset=["Date", "Cloture"])
    return out[CSV_COLS]


def fetch_sika_range(
    datedeb: date,
    datefin: date | None = None,
    ticker: str = SIKA_TICKER,
) -> pd.DataFrame:
    """Découpe la plage en fenêtres ≤ 89 j (contrainte Sika)."""
    datefin = datefin or date.today()
    chunks: list[pd.DataFrame] = []
    cursor = datedeb
    while cursor <= datefin:
        end = min(cursor + timedelta(days=MAX_WINDOW_DAYS), datefin)
        part = fetch_sika_window(cursor, end, ticker=ticker)
        if not part.empty:
            chunks.append(part)
        cursor = end + timedelta(days=1)
    if not chunks:
        return pd.DataFrame(columns=CSV_COLS)
    all_df = pd.concat(chunks, ignore_index=True)
    all_df = all_df.drop_duplicates(subset=["Date"], keep="last")
    return all_df.sort_values("Date").reset_index(drop=True)


def _lire_csv_local(path: Path) -> pd.DataFrame:
    text = path.read_text(encoding="utf-8-sig", errors="replace")[:4096]
    sep = ";" if text.count(";") >= text.count(",") else ","
    raw = pd.read_csv(path, sep=sep)
    if raw.shape[1] == 1:
        raw = pd.read_csv(path, sep="," if sep == ";" else ";")
    # Normalisation légère (mêmes noms que le CSV projet)
    rename = {}
    for col in raw.columns:
        key = str(col).strip().lower()
        mapping = {
            "date": "Date",
            "ouverture": "Ouverture",
            "open": "Ouverture",
            "plus_haut": "Plus_haut",
            "high": "Plus_haut",
            "plus_bas": "Plus_bas",
            "low": "Plus_bas",
            "cloture": "Cloture",
            "close": "Cloture",
            "volume": "Volume",
        }
        if key in mapping:
            rename[col] = mapping[key]
    raw = raw.rename(columns=rename)
    for col in CSV_COLS:
        if col not in raw.columns:
            if col == "Volume":
                raw[col] = 0
            elif col == "Ouverture":
                raw[col] = raw["Cloture"]
            elif col in ("Plus_haut", "Plus_bas"):
                raw[col] = raw["Cloture"]
            else:
                raise ValueError(f"Colonne manquante dans {path.name}: {col}")
    raw["Date"] = pd.to_datetime(raw["Date"], errors="coerce")
    for col in ["Ouverture", "Plus_haut", "Plus_bas", "Cloture", "Volume"]:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")
    raw = raw.dropna(subset=["Date", "Cloture"])
    return raw[CSV_COLS]


def merge_into_csv(
    path: Path,
    sika: pd.DataFrame,
) -> dict[str, Any]:
    """Fusionne Sika dans le CSV (upsert par Date). Retourne un résumé."""
    path = Path(path)
    if path.exists():
        local = _lire_csv_local(path)
        avant_max = local["Date"].max()
        avant_n = len(local)
    else:
        local = pd.DataFrame(columns=CSV_COLS)
        avant_max = None
        avant_n = 0

    if sika.empty:
        return {
            "ok": True,
            "ajoutees": 0,
            "mises_a_jour": 0,
            "total": avant_n,
            "derniere_date": str(avant_max.date()) if avant_max is not None else None,
            "message": "Aucune ligne Sika à fusionner",
        }

    combined = pd.concat([local, sika], ignore_index=True)
    # keep='last' → les cotations Sika écrasent les anciennes du même jour
    before_dedup = len(combined)
    combined = combined.drop_duplicates(subset=["Date"], keep="last")
    combined = combined.sort_values("Date").reset_index(drop=True)

    nouvelles = set(sika["Date"].dt.normalize()) - set(local["Date"].dt.normalize())
    ajoutees = len(nouvelles)
    mises_a_jour = len(sika) - ajoutees

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    to_write = combined.copy()
    to_write["Date"] = to_write["Date"].dt.strftime("%Y-%m-%d")
    to_write.to_csv(path, sep=";", index=False)

    apres_max = combined["Date"].max()
    return {
        "ok": True,
        "ajoutees": int(ajoutees),
        "mises_a_jour": int(max(mises_a_jour, 0)),
        "total": int(len(combined)),
        "avant_n": int(avant_n),
        "avant_derniere_date": str(avant_max.date()) if avant_max is not None else None,
        "derniere_date": str(apres_max.date()) if apres_max is not None else None,
        "lignes_sika": int(len(sika)),
        "dedup_delta": int(before_dedup - len(combined)),
        "file": path.name,
    }


def refresh_from_sika(
    *,
    target: Path | None = None,
    lookback_days: int = 90,
    retrain: bool = True,
) -> dict[str, Any]:
    """
    Tire Sika sur [aujourd'hui - lookback, aujourd'hui], merge CSV, réentraîne.
    """
    target = Path(target) if target is not None else (DATA_DIR / DEFAULT_NAME)
    today = date.today()
    # Si le CSV existe, on part un peu avant la dernière date pour rattraper
    datedeb = today - timedelta(days=lookback_days)
    if target.exists():
        local = _lire_csv_local(target)
        if not local.empty:
            last = local["Date"].max().date()
            # 7 j de chevauchement pour corrections Sika
            datedeb = min(datedeb, last - timedelta(days=7))

    sika = fetch_sika_range(datedeb, today)
    merge_info = merge_into_csv(target, sika)

    result: dict[str, Any] = {
        "ok": True,
        "source": "sikafinance",
        "ticker": SIKA_TICKER,
        "fenetre": {"debut": datedeb.isoformat(), "fin": today.isoformat()},
        "merge": merge_info,
        "executed_at": datetime.now().isoformat(timespec="seconds"),
    }

    if retrain:
        set_active_data_path(target)
        bundle = recharger_modele()
        payload = bundle["payload"]
        result["retrain"] = True
        result["meta"] = payload["meta"]
        result["prevision"] = payload.get("prevision")
        result["echantillons"] = payload["echantillons"]
    else:
        result["retrain"] = False

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch cotation Sika → CSV BRVM")
    parser.add_argument(
        "--days",
        type=int,
        default=90,
        help="Fenêtre de lookback en jours (défaut 90)",
    )
    parser.add_argument(
        "--file",
        type=str,
        default=DEFAULT_NAME,
        help=f"CSV cible dans data/ (défaut {DEFAULT_NAME})",
    )
    parser.add_argument(
        "--no-retrain",
        action="store_true",
        help="Fusionne le CSV sans réentraîner le modèle",
    )
    args = parser.parse_args()
    target = DATA_DIR / Path(args.file).name
    info = refresh_from_sika(
        target=target,
        lookback_days=args.days,
        retrain=not args.no_retrain,
    )
    print(json.dumps(info, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
