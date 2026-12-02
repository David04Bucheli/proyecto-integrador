# -*- coding: utf-8 -*-
"""experimentos que pidió el tutor después del E3:

- concatenar las modalidades solas, por pares y las tres
- clasificar con similitud coseno en vez del MLP
- consultar AstroM3-CLIP con partes del objeto y revisar si sus modalidades están alineadas

usa las mismas semillas y la misma partición que el E4 (sub50_42).
"""
import time
from pathlib import Path
from typing import Dict, Sequence

import numpy as np
import pandas as pd
import torch

from . import compare, concat, config, embeddings, fusion, multiseed, runs, transfer
from .multiseed import EVAL, FWD, NAMES, SPLITS, UNIMODAL

ABBR = {"fotometria": "F", "espectros": "E", "metadatos": "M"}
COMBOS = (("fotometria",), ("espectros",), ("metadatos",),
          ("fotometria", "espectros"), ("fotometria", "metadatos"), ("espectros", "metadatos"),
          NAMES)
METHODS = ("MLP", "coseno centroide", "coseno kNN")
SOURCES = ("propios", "AstroM3-CLIP")
KS = (1, 5, 15, 31)
PAIRS = (("fotometria", "espectros"), ("fotometria", "metadatos"), ("espectros", "metadatos"))


def combo_name(combo: Sequence[str]) -> str:
    return "+".join(ABBR[n] for n in combo)


def key(source: str, method: str, combo: Sequence[str]) -> str:
    return f"{source} | {method} | {combo_name(combo)}"


def cross_key(query: str, target: str) -> str:
    return f"AstroM3-CLIP | consulta {ABBR[query]} contra {ABBR[target]}"


# ---------------- similitud coseno

def _unit(X) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def _knn_vote(sim: np.ndarray, y_ref: np.ndarray, k: int) -> np.ndarray:
    # votan los k más parecidos, cada voto pesa su similitud
    idx = np.argpartition(-sim, kth=k - 1, axis=1)[:, :k]
    rows = np.arange(len(sim))[:, None]
    votes = np.zeros((len(sim), config.NUM_CLASSES))
    np.add.at(votes, (np.broadcast_to(rows, idx.shape), y_ref[idx]), sim[rows, idx])
    return votes.argmax(axis=1)


#prepara los dos clasificadores por coseno: centroide (promedio de cada clase) y kNN, con k elegido en validación.
#standardize=True estandariza con la media del train antes de normalizar. Para los embeddings de CLIP se deja en
#False porque esos vectores ya se entrenaron para compararse por coseno tal como salen
def fit_cosine(X_train, y_train, X_val, y_val, standardize: bool = True, ks: Sequence[int] = KS) -> Dict:
    scaler = concat.Standardizer().fit(X_train) if standardize else None
    Z = _unit(scaler.transform(X_train) if scaler else X_train)
    y_train = np.asarray(y_train)
    centroids = np.stack([Z[y_train == c].mean(axis=0) if (y_train == c).any() else np.zeros(Z.shape[1])
                          for c in range(config.NUM_CLASSES)])
    fit = {"scaler": scaler, "Z": Z, "y": y_train, "centroids": _unit(centroids), "k": None}
    by_k = {k: compare.macro_f1(y_val, predict_cosine(dict(fit, k=k), X_val, "knn")) for k in ks if k <= len(Z)}
    fit["k"] = max(by_k, key=by_k.get)
    fit["val_macro_f1_by_k"] = by_k
    return fit


def predict_cosine(fit: Dict, X, method: str = "centroid", batch: int = 2048) -> np.ndarray:
    Z = _unit(fit["scaler"].transform(X) if fit["scaler"] else X)
    if method == "centroid":
        return (Z @ fit["centroids"].T).argmax(axis=1)
    if method != "knn":
        raise ValueError("method tiene que ser 'centroid' o 'knn'")
    return np.concatenate([_knn_vote(Z[i:i + batch] @ fit["Z"].T, fit["y"], fit["k"])
                           for i in range(0, len(Z), batch)])


#consulta entre modalidades: el embedding de la modalidad `query` de cada objeto se compara con los embeddings de la
#modalidad `target` de los objetos de entrenamiento. Solo tiene sentido si el espacio está alineado (CLIP)
def cross_modal_knn(train_emb: Dict, y_train, query_emb: Dict, query: str, target: str, k: int,
                    batch: int = 2048) -> np.ndarray:
    Q, K = _unit(query_emb[query]), _unit(train_emb[target])
    y_train = np.asarray(y_train)
    return np.concatenate([_knn_vote(Q[i:i + batch] @ K.T, y_train, k) for i in range(0, len(Q), batch)])


#¿las dos modalidades de un mismo objeto quedan cerca? compara el coseno entre las modalidades del mismo objeto con
#el de objetos distintos, y mide cuántos objetos encuentran a su propia pareja como el más parecido (top-1).
#al azar el top-1 sería 1/N
def alignment_stats(a, b, n_random: int = 20000, seed: int = config.SEED) -> Dict:
    A, B = _unit(a), _unit(b)
    n = len(A)
    rng = np.random.default_rng(seed)
    i, j = rng.integers(0, n, n_random), rng.integers(0, n, n_random)
    keep = i != j
    top1 = np.concatenate([(A[s:s + 2048] @ B.T).argmax(axis=1) == np.arange(s, min(s + 2048, n))
                           for s in range(0, n, 2048)])
    return {"coseno mismo objeto": float((A * B).sum(axis=1).mean()),
            "coseno objetos distintos": float((A[i[keep]] * B[j[keep]]).sum(axis=1).mean()),
            "top-1": float(top1.mean()), "top-1 al azar": 1.0 / n}


# ---------------- una semilla

def run_seed(seed: int, cache: Dict, device: str, out_dir, run_clip: bool = True,
             clip_source: str = config.CLIP_MODEL_NAME, astrom3_root=transfer.ASTROM3_DIR,
             unimodal_epochs: int = config.NUM_EPOCHS, head_grid=None, head_kwargs=None,
             verbose: bool = False) -> Dict:
    path = Path(out_dir) / f"seed_{seed}.json"
    if path.exists():
        print(f"Semilla {seed}: ya estaba calculada, se carga de {path}")
        return multiseed.load_seed(path)

    head_kwargs = dict(head_kwargs or {})
    t_start = time.time()
    loaders = multiseed.eval_loaders(cache)
    sample = cache["train"][0]
    preds, info, emb = {}, {}, {s: {} for s in SPLITS}

    # unimodales igual que en el E4 (misma semilla, mismo protocolo)
    for name in NAMES:
        multiseed.set_seed(seed)
        model = multiseed.build_unimodal(name, sample)
        fr = runs.fit_with_checkpoints(model, multiseed.train_loader(cache, seed), loaders["validation"], FWD[name],
                                       device=device, num_epochs=unimodal_epochs,
                                       class_names=config.CLASS_NAMES, verbose=verbose)
        preds[UNIMODAL[name]] = {s: runs.predict_proba(model, loaders[s], device, FWD[name])["y_pred"] for s in EVAL}
        info[UNIMODAL[name]] = {"n_parameters": fr["n_parameters"]}
        for s in SPLITS:
            e = embeddings.extract_embeddings(model, loaders[s], device, FWD[name])
            emb[s][name] = e["embeddings"]
            emb[s]["labels"] = e["labels"]
    y = {s: emb[s]["labels"] for s in SPLITS}
    sources = {"propios": emb}

    if run_clip:
        multiseed.set_seed(seed)
        enc, _ = transfer.load_clip_encoder(clip_source, astrom3_root)
        clip_loaders = {s: transfer.make_clip_loader(cache[s], train=False, batch_size=256, seed=seed) for s in SPLITS}
        ce = {s: transfer.extract_clip_embeddings(enc, clip_loaders[s], device) for s in SPLITS}
        del enc
        for s in SPLITS:
            fusion.check_alignment([y[s], ce[s]["labels"]])
        sources["AstroM3-CLIP"] = ce

    # las 7 combinaciones con MLP (su propia búsqueda de 12 configuraciones) y con coseno
    for src, E in sources.items():
        for combo in COMBOS:
            X = {s: np.concatenate([E[s][n] for n in combo], axis=1) for s in SPLITS}
            gs = concat.grid_search(X["train"], y["train"], X["validation"], y["validation"], grid=head_grid,
                                    device=device, seed=seed, verbose=False, **head_kwargs)
            best = gs["best"]
            preds[key(src, "MLP", combo)] = {s: concat.predict_proba_head(best, X[s], device=device)["y_pred"]
                                             for s in EVAL}
            info[key(src, "MLP", combo)] = {"n_parameters": best["n_parameters"], "params": best["params"]}
            cf = fit_cosine(X["train"], y["train"], X["validation"], y["validation"], standardize=src == "propios")
            preds[key(src, "coseno centroide", combo)] = {s: predict_cosine(cf, X[s], "centroid") for s in EVAL}
            preds[key(src, "coseno kNN", combo)] = {s: predict_cosine(cf, X[s], "knn") for s in EVAL}
            info[key(src, "coseno centroide", combo)] = {"n_parameters": 0}
            info[key(src, "coseno kNN", combo)] = {"n_parameters": 0, "k": cf["k"]}
        info[f"alineación {src}"] = {f"{ABBR[a]}-{ABBR[b]}": alignment_stats(E["test"][a], E["test"][b], seed=seed)
                                     for a, b in PAIRS}

    # consultar CLIP con una sola modalidad contra cada modalidad del train (la diagonal es la misma modalidad)
    if run_clip:
        for q in NAMES:
            for t in NAMES:
                by_k = {k: compare.macro_f1(y["validation"], cross_modal_knn(ce["train"], y["train"], ce["validation"],
                                                                              q, t, k)) for k in KS}
                k = max(by_k, key=by_k.get)
                preds[cross_key(q, t)] = {s: cross_modal_knn(ce["train"], y["train"], ce[s], q, t, k) for s in EVAL}
                info[cross_key(q, t)] = {"n_parameters": 0, "k": k}

    result = {"seed": seed, "y_true": {s: y[s] for s in EVAL}, "preds": preds, "info": info,
              "seconds": time.time() - t_start, "device": device,
              "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None, "torch": torch.__version__}
    multiseed.save_seed(path, result)
    print(f"Semilla {seed}: lista en {result['seconds']:.0f} s")
    return multiseed.load_seed(path)


# ---------------- tablas

def _fmt(v: pd.Series, decimals: int) -> str:
    return f"{v.mean():.{decimals}f} ± {v.std():.{decimals}f}" if len(v) else "—"


#filas = combinación de modalidades, columnas = MLP / coseno centroide / coseno kNN (F1 macro, media ± desv.)
def combo_table(results, source: str = "propios", split: str = "test", decimals: int = 3) -> pd.DataFrame:
    df = multiseed.per_seed_metrics(results, split)
    rows = {}
    for combo in COMBOS:
        rows[combo_name(combo)] = {m: _fmt(df.loc[df["estrategia"] == key(source, m, combo), "macro_f1"], decimals)
                                   for m in METHODS}
    return pd.DataFrame(rows).T.rename_axis("modalidades")


#matriz 3x3: fila = con qué modalidad se pregunta, columna = contra qué modalidad del train se compara
def cross_modal_table(results, split: str = "test", decimals: int = 3) -> pd.DataFrame:
    df = multiseed.per_seed_metrics(results, split)
    rows = {}
    for q in NAMES:
        rows[f"consulta con {q}"] = {f"contra {t}": _fmt(df.loc[df["estrategia"] == cross_key(q, t), "macro_f1"],
                                                         decimals) for t in NAMES}
    return pd.DataFrame(rows).T


def alignment_table(results) -> pd.DataFrame:
    rows = {}
    for src in SOURCES:
        per = [r["info"][f"alineación {src}"] for r in results if f"alineación {src}" in r["info"]]
        for pair in (per[0] if per else {}):
            rows[(src, pair)] = {m: float(np.mean([p[pair][m] for p in per])) for m in per[0][pair]}
    return pd.DataFrame(rows).T.rename_axis(["embeddings", "par"]).round(4)
