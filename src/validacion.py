"""
Fase 5 - Validacion: folds y metricas (modulo importable, no se ejecuta solo).

Lo usan 05_folds.py (genera y guarda los folds) y los scripts de la Fase 6
(leen los MISMOS folds desde disco y calculan las metricas con la MISMA funcion,
para que la comparacion SVM vs CNN sea pareada).

Folds:
    sgkf5 - StratifiedGroupKFold k=5, shuffle con SEED (esquema principal)
    logo  - LeaveOneGroupOut, un fold por vaca (complemento)
El grupo es siempre 'vaca'. Los folds se guardan como asignacion por ventana en
outputs/folds/folds.csv: fold_<esquema> = indice del fold en que esa ventana es
de TEST (el train de un fold son todas las demas). ventana_id == posicion de fila.

Metricas: todo lo que es macro o AUC se calcula SOLO sobre las clases presentes
en el test del fold (soporte > 0); se reporta cuantas entraron.
"""
import os
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             matthews_corrcoef, roc_auc_score)
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold

import config as cfg


# ------------------------------------------------------------------- folds --
def generar_folds(y, groups, seed=cfg.SEED):
    """Devuelve {esquema: [indices_de_test_por_fold]} sobre posiciones 0..N-1."""
    y = np.asarray(y)
    groups = np.asarray(groups)
    dummy = np.zeros(len(y))

    sgkf = StratifiedGroupKFold(n_splits=cfg.K_EXTERNO, shuffle=True, random_state=seed)
    sgkf5 = [np.sort(te) for _, te in sgkf.split(dummy, y, groups)]
    logo = [np.sort(te) for _, te in LeaveOneGroupOut().split(dummy, y, groups)]
    return {'sgkf5': sgkf5, 'logo': logo}


def asignacion_por_ventana(n, folds):
    """{esquema: array(n) con el indice del fold de test de cada ventana}."""
    out = {}
    for esquema, lista in folds.items():
        a = np.full(n, -1, dtype=int)
        for k, te in enumerate(lista):
            a[te] = k
        out[esquema] = a
    return out


def cargar_folds(esquema, ruta=None):
    """Lee folds.csv y devuelve [(train_idx, test_idx), ...] para el esquema. Por defecto lee
    'cfg.RUTA_FOLDS_VENTANEO': el canonico si el ventaneo vigente es el original (w50_s25), o el
    derivado para el tamano de ventana del EXPERIMENTO actual (ver 'folds_por_vaca' abajo)."""
    ruta = ruta or cfg.RUTA_FOLDS_VENTANEO
    df = pd.read_csv(ruta, dtype={'vaca': str})
    assert np.array_equal(df.ventana_id.to_numpy(), np.arange(len(df))), \
        'folds.csv: ventana_id no es correlativo'
    col = df['fold_%s' % esquema].to_numpy()
    return [(np.where(col != k)[0], np.where(col == k)[0]) for k in range(col.max() + 1)]


# --------------------------------------------------- barrido de ventana (v3, v4) --
def folds_por_vaca(ruta_canonica=None):
    """Lee el folds.csv CANONICO (Fase 5, generado una sola vez sobre el ventaneo original
    w50_s25 por 05_folds.py) y devuelve {esquema: {vaca: fold}}. Cada vaca cae en un unico
    fold de cada esquema (05_folds.py ya lo verifico); se reverifica aca antes de reusarlo."""
    ruta_canonica = ruta_canonica or cfg.RUTA_FOLDS_ORIGINAL
    df = pd.read_csv(ruta_canonica, dtype={'vaca': str})
    mapas = {}
    for e in cfg.ESQUEMAS:
        col = 'fold_%s' % e
        n_folds_por_vaca = df.groupby('vaca')[col].nunique()
        assert (n_folds_por_vaca == 1).all(), \
            'una vaca cae en mas de un fold de %s en %s' % (e, ruta_canonica)
        mapas[e] = df.groupby('vaca')[col].first().astype(int).to_dict()
    return mapas


def aplicar_folds_por_vaca(vaca_por_ventana, mapas):
    """vaca_por_ventana: array de 'vaca' en orden de ventana_id (0..N-1) del ventaneo NUEVO.
    Devuelve {esquema: array(N) con el fold de esa ventana}, mapeando cada ventana al fold de
    SU vaca segun 'mapas' (salida de folds_por_vaca). No corre ningun splitter: es una copia
    del reparto vaca->fold ya decidido, aplicada a ventanas distintas."""
    out = {}
    for e, mapa in mapas.items():
        faltan = sorted(set(vaca_por_ventana) - set(mapa))
        assert not faltan, 'vacas sin fold en el mapeo canonico de %s: %s' % (e, faltan)
        out[e] = np.array([mapa[v] for v in vaca_por_ventana], dtype=int)
    return out


# ---------------------------------------------------------------- metricas --
def calcular_metricas(y_true, y_pred, scores, clases=cfg.CLASES):
    """
    y_true, y_pred : arrays de etiquetas (str) del test de un fold.
    scores         : (n, len(clases)), columna j = puntaje de la clase clases[j]
                     (SVM: decision_function; CNN: softmax). Solo importa el orden.
    Devuelve un dict con las metricas; las de clases ausentes en y_true son NaN.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    scores = np.asarray(scores, dtype=float)
    assert scores.shape == (len(y_true), len(clases)), scores.shape

    k = len(clases)
    cm = confusion_matrix(y_true, y_pred, labels=clases)        # filas=real, cols=predicha
    soporte = cm.sum(axis=1)
    presentes = soporte > 0

    tp = np.diag(cm).astype(float)
    pred_tot = cm.sum(axis=0).astype(float)
    with np.errstate(divide='ignore', invalid='ignore'):
        recall = np.where(presentes, tp / soporte, np.nan)
        # precision indefinida (clase nunca predicha) cuenta como 0 en una clase presente
        precision = np.where(presentes, np.where(pred_tot > 0, tp / pred_tot, 0.0), np.nan)
        f1 = np.where(presentes,
                      np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0),
                      np.nan)
        cm_norm = np.where(soporte[:, None] > 0, cm / soporte[:, None], np.nan)

    roc = np.full(k, np.nan)
    pr = np.full(k, np.nan)
    for j, c in enumerate(clases):
        pos = (y_true == c)
        if 0 < pos.sum() < len(pos):          # AUC exige positivos Y negativos
            roc[j] = roc_auc_score(pos, scores[:, j])
            pr[j] = average_precision_score(pos, scores[:, j])

    m = {
        'n_ventanas': int(len(y_true)),
        'clases_presentes': [c for c, p in zip(clases, presentes) if p],
        'n_clases_presentes': int(presentes.sum()),
        'n_clases_auc': int((~np.isnan(roc)).sum()),
        'balanced_accuracy': float(np.nanmean(recall)),     # media de recalls de clases presentes
        'f1_macro': float(np.nanmean(f1)),
        'mcc': float(matthews_corrcoef(y_true, y_pred)),
        'roc_auc_macro': float(np.nanmean(roc)) if (~np.isnan(roc)).any() else np.nan,
        'pr_auc_macro': float(np.nanmean(pr)) if (~np.isnan(pr)).any() else np.nan,
        'matriz_confusion': cm.tolist(),
        'matriz_confusion_norm': cm_norm.tolist(),
    }
    for j, c in enumerate(clases):
        m['precision_%s' % c] = float(precision[j])
        m['recall_%s' % c] = float(recall[j])
        m['f1_%s' % c] = float(f1[j])
        m['roc_auc_%s' % c] = float(roc[j])
        m['pr_auc_%s' % c] = float(pr[j])
        m['soporte_%s' % c] = int(soporte[j])
    return m


def metricas_a_fila(m):
    """Aplana el dict de calcular_metricas para volcarlo a una fila de CSV
    (las dos matrices de confusion se excluyen: van en su propio archivo)."""
    return {k: (';'.join(v) if isinstance(v, list) else v)
            for k, v in m.items() if not k.startswith('matriz_')}
