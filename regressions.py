from __future__ import annotations

import os
import math
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Dict, Sequence, Tuple, Callable

import numpy as np
import pandas as pd

from sklearn.model_selection import ParameterGrid
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import Ridge
from catboost import CatBoostRegressor
from sklearn.svm import SVR
from sklearn.feature_selection import mutual_info_regression

import matplotlib.pyplot as plt

from dataclasses import dataclass, asdict
import json
import joblib

# -----------------------------------------------------------------------------
# Configuration et fonctions utilitaires
# -----------------------------------------------------------------------------

# Emplacement du panneau de caractéristiques pré‑calculé.  Par défaut ce chemin
# pointe vers un CSV livré avec le projet ; modifier cette constante pour charger
# un autre panneau.
CSV_PATH: Path = Path("./spx_feature_panel_20100901_20230901.csv")

# Dossier où seront enregistrés les modèles entraînés et leurs métadonnées.
MODEL_STORE_DIR: Path = Path("./model_store_regression")
MODEL_STORE_DIR.mkdir(parents=True, exist_ok=True)

# Registre en mémoire associant (horizon, rang) à un ModelArtifact.
# Permet de recharger les modèles sans relire le disque.
MODEL_REGISTRY: Dict[Tuple[int, int], "ModelArtifact"] = {}

# Horizons de prévision en jours ouvrés.  Le panneau doit contenir les colonnes
# ``logratio_RV10``, ``logratio_RV30``, etc. correspondantes.
HORIZONS: List[int] = [10, 30, 60]

# Définition des fenêtres temporelles.  START_DATE et END_DATE bornent la
# période analysée, tandis que VALIDATION_START marque le début de la période
# de validation utilisée pour la sélection de modèle.  Les données au‑delà de
# END_DATE sont ignorées pour l’entraînement et la validation.
START_DATE: datetime = datetime(2010, 9, 1)
END_DATE: datetime = datetime(2018, 9, 1)
VALIDATION_START: datetime = datetime(2016, 9, 1)

# Limiter le parallélisme bas niveau pour la reproductibilité.  Certains
# algorithmes utilisent MKL/OpenBLAS ; restreindre le nombre de threads évite
# les conflits lorsqu’on exécute plusieurs modèles en parallèle.
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")


def embargo_rows_from_horizon(h: int, rows_per_week: int = 1, bdays_per_week: int = 5) -> int:
    # Calcule le nombre de lignes à enlever à la fin de l'échantillon d'entraînement
    # pour imposer un embargo lors de la prédiction sur h jours ouvrés.  Cet embargo
    # évite que les caractéristiques de la fin de l'entraînement ne se chevauchent
    # avec la fenêtre de validation.  Le nombre de lignes supprimées est
    # proportionnel à h, converti en semaines via bdays_per_week.
    return max(1, math.ceil(h / bdays_per_week) * rows_per_week)


def r2_vs_persistence(y_true: pd.Series | np.ndarray,
                      y_pred: pd.Series | np.ndarray,
                      baseline_value: float = 0.0) -> float:
    # Calcule un score R² relatif par rapport à un modèle de persistance qui
    # prédit une constante (par défaut zéro).  Un score positif indique que le
    # modèle testé améliore la MSE par rapport à ce modèle naïf.  Si la MSE de
    # référence est nulle ou non finie, retourne NaN.
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    mse_model = np.mean((y_true - y_pred) ** 2)
    mse_base = np.mean((y_true - baseline_value) ** 2)
    return np.nan if not np.isfinite(mse_base) or mse_base <= 0 else 1.0 - mse_model / mse_base


# =======================
#   REGISTRE DE MODÈLES
# =======================


@dataclass
class ModelArtifact:
    # Conteneur regroupant un modèle entraîné et ses métadonnées.  Il stocke
    # l'estimateur, les variables utilisées, les meilleurs hyperparamètres,
    # les fenêtres d'entraînement et de validation et les mesures de performance.
    # Les artefacts peuvent être sérialisés (joblib) et chargés ultérieurement.
    horizon: int
    model_name: str
    estimator: object
    features: List[str]
    base_cols: List[str]
    best_params: Dict
    k_star: int
    mse: float
    r2: float
    train_start: Optional[pd.Timestamp]
    train_end: Optional[pd.Timestamp]
    val_start: Optional[pd.Timestamp]
    val_end: Optional[pd.Timestamp]
    created_at: str
    lib_versions: Dict[str, str]
    rank: int = 1


def _artifact_paths(h: int, rank: int = 1) -> Tuple[Path, Path]:
    # Construit les chemins vers les fichiers modèle et méta‑données pour un
    # horizon et un rang donnés.  Permet de localiser les fichiers sauvegardés.
    model_path = MODEL_STORE_DIR / f"spx_vol_H{h}_r{rank}.joblib"
    meta_path = MODEL_STORE_DIR / f"spx_vol_H{h}_r{rank}.meta.json"
    return model_path, meta_path


def save_artifact(art: ModelArtifact) -> None:
    # Sauvegarde un artefact : sérialise le modèle avec joblib, écrit les
    # métadonnées en JSON et met à jour le registre en mémoire pour un accès rapide.
    model_path, meta_path = _artifact_paths(art.horizon, art.rank)
    joblib.dump(art.estimator, model_path)

    meta = asdict(art).copy()
    meta.pop("estimator", None)
    for k in ["train_start", "train_end", "val_start", "val_end"]:
        if isinstance(meta.get(k), pd.Timestamp):
            meta[k] = meta[k].strftime("%Y-%m-%d")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    MODEL_REGISTRY[(art.horizon, art.rank)] = art


def load_artifact(h: int, rank: int = 1) -> Optional[ModelArtifact]:
    # Charge un artefact à partir des fichiers sauvegardés.  Supporte également
    # un ancien format de noms pour la rétro‑compatibilité.  Retourne None si rien
    # n'est trouvé.
    key = (h, rank)
    if key in MODEL_REGISTRY:
        return MODEL_REGISTRY[key]

    model_path, meta_path = _artifact_paths(h, rank)
    legacy_model_path = MODEL_STORE_DIR / f"spx_vol_H{h}.joblib"
    legacy_meta_path = MODEL_STORE_DIR / f"spx_vol_H{h}.meta.json"

    # Si les nouveaux chemins n’existent pas, basculer sur l’ancien format
    if not (model_path.exists() and meta_path.exists()):
        if rank != 1 or not (legacy_model_path.exists() and legacy_meta_path.exists()):
            return None
        model_path, meta_path = legacy_model_path, legacy_meta_path

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    estimator = joblib.load(model_path)

    art = ModelArtifact(
        horizon=int(meta["horizon"]),
        model_name=meta["model_name"],
        estimator=estimator,
        features=list(meta["features"]),
        base_cols=list(meta["base_cols"]),
        best_params=dict(meta["best_params"]),
        k_star=int(meta["k_star"]),
        mse=float(meta["mse"]),
        r2=float(meta["r2"]),
        train_start=pd.to_datetime(meta["train_start"]) if meta.get("train_start") else None,
        train_end=pd.to_datetime(meta["train_end"]) if meta.get("train_end") else None,
        val_start=pd.to_datetime(meta["val_start"]) if meta.get("val_start") else None,
        val_end=pd.to_datetime(meta["val_end"]) if meta.get("val_end") else None,
        created_at=meta["created_at"],
        lib_versions=dict(meta.get("lib_versions", {})),
        rank=int(meta.get("rank", 1)),
    )
    MODEL_REGISTRY[(h, art.rank)] = art
    return art


def get_best_model(h: int, rank: int = 1) -> Optional[ModelArtifact]:
    # Récupère un artefact depuis le registre en mémoire ou, à défaut, le charge
    # depuis le disque.  Simplifie l'accès au meilleur modèle enregistré.
    art = MODEL_REGISTRY.get((h, rank))
    if art is not None:
        return art
    return load_artifact(h, rank=rank)


def predict_with_best_model(df: pd.DataFrame, horizon: int, rank: int = 1) -> pd.Series:
    # Applique un modèle sauvegardé à un nouveau DataFrame.  Le DataFrame doit
    # contenir les mêmes colonnes que celles utilisées lors de l'entraînement.
    # L'horizon indique le nombre de jours ouvrés, le rang précise quel modèle
    # utiliser (1 = meilleur, 2 = second, etc.).  Retourne une série de prédictions.
    art = get_best_model(horizon, rank=rank)
    if art is None:
        raise RuntimeError(f"Aucun modèle sauvegardé pour H={horizon} (rank={rank}). Entraîner et sauvegarder d’abord.")
    # Colonnes de base correspondant à l'ensemble propre utilisé lors de l'entraînement
    X_base = df.reindex(columns=art.base_cols, copy=False)
    X_sel = X_base[art.features]
    y_pred = art.estimator.predict(X_sel)
    return pd.Series(y_pred, index=df.index, name=f"pred_logratio_RV{horizon}_r{rank}")


# -----------------------------------------------------------------------------
# Chargement des données
# -----------------------------------------------------------------------------


def load_dataset_from_csv(path: Path = CSV_PATH,
                          start: datetime | None = START_DATE,
                          end: datetime | None = END_DATE) -> pd.DataFrame:
    # Charge le panneau de caractéristiques consolidé depuis un CSV.
    # Le fichier doit contenir une colonne « date », les variables explicatives
    # et les cibles logratio_RV<horizon>.  Les observations en dehors des bornes
    # start et end sont exclues.  La colonne de dates est convertie en datetime
    # sans fuseau horaire.
    df = pd.read_csv(path)
    # Analyse la colonne de dates et la convertit en datetime sans fuseau horaire
    df['date'] = pd.to_datetime(df['date']).dt.tz_localize(None)
    # Applique la filtration par dates si demandé
    if start is not None:
        df = df[df['date'] >= start]
    if end is not None:
        df = df[df['date'] <= end]
    df = df.sort_values('date').reset_index(drop=True)
    return df


# -----------------------------------------------------------------------------
# Sélection de variables (mRMR simplifié)
# -----------------------------------------------------------------------------


def _clean_features(X: pd.DataFrame) -> pd.DataFrame:
    # Nettoie un DataFrame de caractéristiques :
    # - garde uniquement les colonnes numériques,
    # - remplace Inf par NaN, puis supprime les colonnes avec des NaN,
    # - supprime les colonnes constantes (variance nulle).
    # Retourne la matrice propre.
    Xn = X.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan)
    keep = [c for c in Xn.columns if Xn[c].notna().all() and Xn[c].nunique() > 1]
    return Xn[keep]


def mrmr_lite_select(
        X_train: pd.DataFrame,
        y_train: pd.Series,
        k: int,
        corr_th: float = 0.85,
        mi_kwargs: Optional[Dict] = None,
) -> List[str]:
    # Sélectionne k variables selon une version simplifiée de mRMR.
    # Classe les variables par information mutuelle avec la cible,
    # puis ajoute les moins corrélées entre elles (|corr| < corr_th).
    # Complète si nécessaire avec le reste des variables dans l'ordre.
    if mi_kwargs is None:
        mi_kwargs = {"n_neighbors": 3, "random_state": 0}

    cols = list(X_train.columns)

    # Standardisation pour le calcul de l'information mutuelle afin de supprimer l'effet d'échelle
    Xz = (X_train - X_train.mean()) / X_train.std(ddof=0)
    Xz = Xz.replace([np.inf, -np.inf], 0.0).fillna(0.0)

    # Calcule les scores d'information mutuelle univariée
    mi = mutual_info_regression(Xz.values, y_train.values, **mi_kwargs)
    order = np.argsort(mi)[::-1]
    ranked = [cols[i] for i in order]

    # Sélection gloutonne : on garde les variables tant qu'elles respectent la corrélation maximale
    selected: List[str] = []
    for f in ranked:
        if len(selected) >= k:
            break
        if not selected:
            selected.append(f)
            continue
        max_abs_corr = max(abs(Xz[f].corr(Xz[s])) for s in selected)
        if max_abs_corr < corr_th:
            selected.append(f)

    # Si trop peu de variables sélectionnées, on complète par ordre décroissant
    if len(selected) < k:
        for f in ranked:
            if f not in selected:
                selected.append(f)
                if len(selected) >= k:
                    break
    return selected[:k]


def build_mrmr_feature_sets(
        X_train: pd.DataFrame,
        y_train: pd.Series,
        ks: Sequence[int],
        corr_th: float = 0.85,
        mi_kwargs: Optional[Dict] = None,
) -> Dict[int, List[str]]:
    # Crée un dictionnaire de sélections mRMR pour plusieurs tailles k.
    # Filtre les k négatifs ou nuls, plafonne ceux qui dépassent le nombre
    # de variables disponibles et renvoie un mapping {k: liste de variables}.
    ks = sorted(set(int(k) for k in ks if k > 0))
    out: Dict[int, List[str]] = {}
    for k in ks:
        k_eff = min(k, X_train.shape[1])
        out[k] = mrmr_lite_select(X_train, y_train, k_eff, corr_th=corr_th, mi_kwargs=mi_kwargs)
    return out


# -----------------------------------------------------------------------------
# Entraînement des modèles
# -----------------------------------------------------------------------------

# Petits espaces d’hyperparamètres pour une recherche rapide.  Ces valeurs
# reprennent l’implémentation d’origine ; vous pouvez les ajuster pour explorer
# un espace plus large.
SMALL_GRIDS = {
    "ridge": {
        "ridge__alpha": [50, 500, 750, ], },
    "rf": {
        "n_estimators": [400],
        "max_depth": [3, 8],
        "min_samples_leaf": [2, 75], },
    "svr": {
        "svr__C": [0.1, 0.5, 1],
        "svr__gamma": [0.01, 0.001],
        "svr__epsilon": [0.01, 0.05, 0.1, ], },
    "cat": {
        "n_estimators": [300, 500],
        "depth": [9, 10],
        "learning_rate": [0.5, 0.8],
        "l2_leaf_reg": [5],
        "subsample": [0.85],
        "rsm": [0.7, 1]}, }


def train_models_for_horizons(data: pd.DataFrame) -> Dict[int, Dict[str, object]]:
    # Entraîne et évalue des modèles pour chaque horizon de prévision.
    # Utilise un découpage train/validation basé sur VALIDATION_START et END_DATE.
    # Pour chaque horizon, nettoie les données, effectue une sélection mRMR,
    # recherche sur de petites grilles d'hyperparamètres et sauvegarde les meilleurs
    # modèles.  Retourne un dictionnaire imbriqué horizons → familles de modèles.
    results: Dict[int, Dict[str, object]] = {}

    # Identifier les colonnes de variables candidates.  On exclut la date et
    # toutes les colonnes qui sont des cibles ou dérivées de celles‑ci, ainsi
    # que les prix d'options brutes et les variables VRP.
    feature_cols = [
        c for c in data.columns
        if c not in (["date"]
                     + [f"RV{h}" for h in HORIZONS]
                     + [f"dRV{h}" for h in HORIZONS]
                     + [f"logratio_RV{h}" for h in HORIZONS])
           and not c.startswith("call_price_")
           and not c.startswith("put_price_")
           and not c.startswith("VRP_")
    ]

    # Définitions des familles de modèles avec paramètres par défaut.  Les paramètres
    # par défaut reprennent ceux utilisés dans la pipeline d’origine pour assurer
    # un comportement similaire.
    model_definitions: List[Tuple[str, Callable[..., object], Dict]] = [
        ("ridge", lambda **kw: make_pipeline(StandardScaler(), Ridge(**kw)), {"alpha": 1.0}),
        ("rf", RandomForestRegressor, {"n_estimators": 200, "max_depth": None, "random_state": 0, "n_jobs": 1}),
        ("svr", lambda **kw: make_pipeline(StandardScaler(), SVR(kernel="rbf", cache_size=1000, **kw)),
         {"C": 10.0, "gamma": "scale", "epsilon": 0.05}),
        ("cat", CatBoostRegressor,
         {"loss_function": "RMSE", "random_state": 0, "verbose": 0, "thread_count": -1, "allow_writing_files": False}),
    ]

    # Nombre de variables testées par horizon pour la sélection mRMR
    K_LIST = [10, 20, 30, 50]

    validation_start_date = VALIDATION_START

    for horizon in HORIZONS:
        target_col = f"logratio_RV{horizon}"
        if target_col not in data.columns:
            continue

        # Vecteur cible et matrice complète de variables
        y = data[target_col].astype(float)
        X = data[feature_cols].copy()

        # Masques d'entraînement et de validation
        mask_train = data["date"] < validation_start_date
        mask_validation = (data["date"] >= validation_start_date) & (data["date"] <= END_DATE)

        # Séparations brutes avant embargo
        X_train_raw = X.loc[mask_train].copy()
        y_train_raw = y.loc[mask_train].copy()
        X_validation_raw = X.loc[mask_validation].copy()
        y_validation = y.loc[mask_validation].copy()

        # Baseline pour le R² (prédiction constante zéro)
        y0 = np.zeros_like(y_validation, dtype=float)
        base_mse = mean_squared_error(y_validation, y0)
        print(f"  Baseline persistance H={horizon:2d} | MSE={base_mse:.6f}")

        # Appliquer un embargo : retirer quelques lignes de la fin du jeu d'entraînement
        gap_rows = embargo_rows_from_horizon(horizon)
        if len(X_train_raw) > gap_rows:
            X_train_raw = X_train_raw.iloc[:-gap_rows]
            y_train_raw = y_train_raw.iloc[:-gap_rows]

        # Nettoyage des variables pour enlever NaN/Inf et constantes
        X_train = _clean_features(X_train_raw).astype(float)
        if X_train.shape[1] == 0:
            results[horizon] = {"_note": "Aucune variable exploitable après nettoyage."}
            continue
        # Alignement du jeu de validation avec les colonnes de l'entraînement
        X_validation = X_validation_raw[X_train.columns].astype(float)
        base_cols = list(X_train.columns)
        results[horizon] = {}

        # Calculer les sélections mRMR uniquement sur les données d'entraînement
        ks_eff = [k for k in K_LIST if k <= X_train.shape[1]] or [min(50, X_train.shape[1])]
        mrmr_sets = build_mrmr_feature_sets(X_train, y_train_raw, ks_eff, corr_th=0.85)

        # Recherche simple sans validation croisée : évaluation directe sur le jeu de validation
        for name, cls, defaults in model_definitions:
            best_record = None
            grid = SMALL_GRIDS.get(name, {})
            param_combos = list(ParameterGrid(grid)) if grid else [dict()]

            for k in ks_eff:
                selected = mrmr_sets[k]
                for combo in param_combos:
                    # Instancier l'estimateur avec les paramètres par défaut et les surcharges éventuelles
                    estimator = cls(**defaults)
                    if combo:
                        try:
                            estimator.set_params(**combo)
                        except Exception:
                            estimator = cls(**{**defaults, **combo})
                    # Entraîner sur les variables sélectionnées
                    estimator.fit(X_train[selected], y_train_raw)
                    # Prédire sur le jeu de validation
                    preds = estimator.predict(X_validation[selected])
                    mse = mean_squared_error(y_validation, preds)
                    r2v = r2_vs_persistence(y_validation, preds)
                    rec = (mse, r2v, estimator, selected, combo, k)
                    if (best_record is None) or (mse < best_record[0]):
                        best_record = rec

            if best_record is not None:
                mse, r2v, model, selected, best_params, k_star = best_record
                results[horizon][name] = {
                    "model": model,
                    "features": selected,
                    "mse": mse,
                    "r2": r2v,
                    "best_params": best_params,
                    "base_cols": base_cols,
                    "k_star": k_star,
                }

        # Sauvegarder jusqu'à deux meilleurs modèles (toutes familles confondues) pour cet horizon
        mask_train_base = (data["date"] < validation_start_date)
        idx_train = np.flatnonzero(mask_train_base.values)
        if idx_train.size > gap_rows:
            idx_train = idx_train[:-gap_rows]
        n_train = idx_train.size
        train_start = data["date"].iloc[idx_train[0]] if n_train else pd.NaT
        train_end = data["date"].iloc[idx_train[-1]] if n_train else pd.NaT
        val_mask = (data["date"] >= validation_start_date) & (data["date"] <= END_DATE)
        val_start = data.loc[val_mask, "date"].min()
        val_end = data.loc[val_mask, "date"].max()

        if results[horizon]:
            candidates = []
            for fam, payload in results[horizon].items():
                if "mse" in payload:
                    candidates.append((fam, payload))
            candidates_sorted = sorted(candidates, key=lambda kv: kv[1].get("mse", float("inf")))
            top_k = candidates_sorted[:2]
            lib_versions = {
                "sklearn": __import__("sklearn").__version__,
                "catboost": __import__("catboost").__version__,
                "python": f"{os.sys.version_info.major}.{os.sys.version_info.minor}.{os.sys.version_info.micro}",
            }
            for rank, (best_name, best_payload) in enumerate(top_k, start=1):
                art = ModelArtifact(
                    horizon=horizon,
                    model_name=best_name,
                    estimator=best_payload["model"],
                    features=list(best_payload["features"]),
                    base_cols=list(best_payload["base_cols"]),
                    best_params=dict(best_payload.get("best_params", {})),
                    k_star=int(best_payload.get("k_star", len(best_payload["features"]))),
                    mse=float(best_payload["mse"]),
                    r2=float(best_payload["r2"]),
                    train_start=train_start,
                    train_end=train_end,
                    val_start=val_start,
                    val_end=val_end,
                    created_at=datetime.now().isoformat(timespec="seconds") + "Z",
                    lib_versions=lib_versions,
                    rank=rank,
                )
                save_artifact(art)

    return results


# -----------------------------------------------------------------------------
# Point d’entrée
# -----------------------------------------------------------------------------


def main() -> Dict[int, Dict[str, object]]:
    # Point d'entrée de la pipeline.  Charge les données, effectue un contrôle
    # de la qualité (valeurs manquantes), entraîne les modèles pour chaque horizon,
    # affiche les diagnostics et graphiques, sauvegarde les artefacts et renvoie
    # les résultats.
    # Charger le panneau de caractéristiques depuis le CSV
    data = load_dataset_from_csv()

    # S’assurer que les colonnes cibles nécessaires sont présentes
    if data.empty or not any(col.startswith("RV") for col in data.columns):
        print("Pas de données disponibles (colonnes RV manquantes). Vérifiez le contenu du CSV.")
        return {}

    # Diagnostic : ratio de valeurs manquantes par variable
    target_cols = [f"RV{h}" for h in HORIZONS] + [f"dRV{h}" for h in HORIZONS] + [f"logratio_RV{h}" for h in HORIZONS]
    feature_cols = [
        c for c in data.columns
        if c not in (["date"]
                     + [f"RV{h}" for h in HORIZONS]
                     + [f"dRV{h}" for h in HORIZONS]
                     + [f"logratio_RV{h}" for h in HORIZONS])
           and not c.startswith("call_price_")
           and not c.startswith("put_price_")
           and not c.startswith("VRP_")
    ]
    na_ratio_all = data[feature_cols].isna().mean().sort_values(ascending=False)
    bad_all = na_ratio_all[na_ratio_all > 0.10]
    print("\n=== Contrôle des données manquantes (>10%) ===")
    print(f"Nombre de variables : {len(feature_cols)}")
    if bad_all.empty:
        print("  OK : aucune variable n’a plus de 10% de NaN.")
    else:
        print(f"  {len(bad_all)} variable(s) avec >10% de NaN (top 50) :")
        for name, ratio in bad_all.head(50).items():
            print(f"    - {name:32s} {ratio * 100:5.1f}% manquants")

    # Entraîner les modèles et collecter les résultats
    results = train_models_for_horizons(data)

    # Rapporter la fenêtre du jeu de données et les tailles d’échantillons
    validation_start_date = VALIDATION_START
    print("\n=== Jeu de données & fenêtres ===")
    print(f"Période dataset : {data['date'].min():%Y-%m-%d} → {data['date'].max():%Y-%m-%d} | N={len(data)}")
    print(f"Split: TRAIN < {validation_start_date:%Y-%m-%d}  |  VALIDATION ≥ {validation_start_date:%Y-%m-%d}")
    for h in HORIZONS:
        gap_rows = embargo_rows_from_horizon(h)
        mask_train_base = (data['date'] < validation_start_date)
        idx_train = np.flatnonzero(mask_train_base.values)
        if idx_train.size > gap_rows:
            idx_train = idx_train[:-gap_rows]
        n_train = idx_train.size
        n_val = int((data['date'] >= validation_start_date).sum())
        train_start = data['date'].iloc[idx_train[0]] if n_train else pd.NaT
        train_end = data['date'].iloc[idx_train[-1]] if n_train else pd.NaT
        val_start = data.loc[data['date'] >= validation_start_date, 'date'].min()
        val_end = data.loc[data['date'] >= validation_start_date, 'date'].max()
        print(f"  H={h:2d}j | Train: {train_start:%Y-%m-%d} → {train_end:%Y-%m-%d} (n={n_train}) | "
              f"Validation: {val_start:%Y-%m-%d} → {val_end:%Y-%m-%d} (n={n_val}) | Embargo={gap_rows}")

    # Résultats sur le jeu de validation par famille et horizon
    print("\n=== Résultats hold-out (validation) — meilleur par modèle ===")
    order = ["ridge", "rf", "svr", "cat"]
    pretty = {"ridge": "Ridge", "rf": "RandomForest", "svr": "SVR (RBF)", "cat": "CatBoost"}
    for h in HORIZONS:
        if h not in results or not results[h]:
            continue
        print(f"\n[H={h} jours]")
        for name in order:
            if name not in results[h]:
                continue
            res = results[h][name]
            nfeat = len(res.get("features", []))
            mse = res.get("mse", float("nan"))
            r2v = res.get("r2", float("nan"))
            params = res.get("best_params", {})
            print(f"  {pretty[name]:12s} | MSE={mse:.6f} | R²={r2v:.4f} | n_feat={nfeat} | params={params}")

    # Afficher la liste des variables candidates pour information
    print("\nListe des variables candidates :")
    for i, col in enumerate(feature_cols, 1):
        print(f"  {i:3d}. {col}")

    # Produire des nuages de points (observé vs prédit) sur le jeu de validation.
    # Cela reproduit les graphiques de diagnostic de l’implémentation d’origine.
    models_order = ["ridge", "rf", "svr", "cat"]
    pretty_name = {"ridge": "Ridge", "rf": "RandomForest", "svr": "SVR (RBF)", "cat": "CatBoost"}
    n_rows, n_cols = len(HORIZONS), len(models_order)
    fig, axes = plt.subplots(nrows=n_rows, ncols=n_cols, figsize=(18, 16))
    for i, h in enumerate(HORIZONS):
        target_col = f"logratio_RV{h}"
        if target_col not in data.columns:
            for j in range(n_cols):
                axes[i, j].axis("off")
            continue
        y = data[target_col]
        X_full = data[feature_cols]
        mask_train = data["date"] < validation_start_date
        mask_validation = data["date"] >= validation_start_date
        X_train_full = X_full.loc[mask_train]
        y_train_full = y.loc[mask_train]
        X_validation_full = X_full.loc[mask_validation]
        y_validation = y.loc[mask_validation]
        gap_rows = embargo_rows_from_horizon(h)
        if len(X_train_full) > gap_rows:
            X_train_full = X_train_full.iloc[:-gap_rows]
            y_train_full = y_train_full.iloc[:-gap_rows]
        for j, m in enumerate(models_order):
            ax = axes[i, j]
            if h not in results or m not in results[h]:
                ax.axis("off")
                continue
            model = results[h][m]["model"]
            sel = results[h][m]["features"]
            base_cols = results[h][m].get("base_cols", feature_cols)
            X_validation_aligned = X_validation_full[base_cols]
            if len(sel) == 0 or model is None:
                ax.axis("off")
                continue
            y_pred = model.predict(X_validation_aligned[sel])
            r2v = r2_vs_persistence(y_validation, y_pred)
            ax.set_title(f"{pretty_name[m]} - {h}j  R²: {r2v:.2f}")
            ax.scatter(y_validation, y_pred, s=18, alpha=0.7)
            lim = float(max(
                abs(np.nanmin(y_validation.values)),
                abs(np.nanmax(y_validation.values)),
                abs(np.nanmin(y_pred)),
                abs(np.nanmax(y_pred)),
            ))
            if lim == 0:
                lim = 1e-3
            ax.plot([-lim, lim], [-lim, lim], "r--", linewidth=1.3)
            ax.axhline(0, linewidth=0.8, alpha=0.6)
            ax.axvline(0, linewidth=0.8, alpha=0.6)
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            if i == n_rows - 1:
                ax.set_xlabel("logratio_RV (observé)")
            if j == 0:
                ax.set_ylabel("logratio_RV (prédit)")
    plt.tight_layout()
    plt.show()
    return results


def load_best_model(horizon: int, rank: int = 1) -> Optional[ModelArtifact]:
    # Raccourci pour charger depuis le disque le meilleur modèle (rang = 1 par défaut)
    # pour un horizon donné.
    return get_best_model(horizon, rank=rank)


def apply_best_model_on_dataset(test_df: pd.DataFrame, horizon: int, rank: int = 1) -> pd.Series:
    # Applique le meilleur modèle sauvegardé pour l’horizon spécifié à un nouveau DataFrame
    # et renvoie les prédictions.
    return predict_with_best_model(test_df, horizon, rank=rank)


if __name__ == "__main__":
    main()
