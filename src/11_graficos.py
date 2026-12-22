"""
Fase 6 - Graficos para el informe (PNG). NO entrena nada, no modifica ningun resultado.

Uso:   python src/11_graficos.py                     # el experimento de config.EXPERIMENTO
       python src/11_graficos.py --experimento v1    # uno anterior

Para el experimento pedido, en outputs/figuras/<EXPERIMENTO>/ (una figura por esquema que
tenga datos, sgkf5 y/o logo):
    curvas_aprendizaje_<esquema>.png   un panel por fold, las 3 semillas (entrenamiento
                                       solido, validacion punteado), linea vertical en la
                                       mejor epoca de cada semilla, mismo eje Y en todos los
                                       paneles de la figura
    matrices_confusion_<esquema>.png  SVM y CNN-1D lado a lado: matriz acumulada normalizada
                                       por fila en %, escala de color y valor escrito en cada
                                       celda
    precision_recall_<esquema>.png    precision y recall por clase, SVM vs CNN, con barras de
                                       error = desvio entre folds

Soporta v8-v10: la CNN-1D de v10 (que recibe las 20 features, carpeta cnn_literal) ademas de SVM y CNN-1D, y el protocolo
nuevo de las redes (curvas_aprendizaje muestra solo la perdida del reentreno final, sin validacion).
Una curvas_aprendizaje_<red>_<esquema>.png por red distinta de la CNN-1D.

Ademas, sin depender de --experimento (salvo curvas ROC/PR, que tambien se hacen para el pedido), y
SOLO esquema sgkf5:
  - outputs/figuras/comparacion_experimentos.png: balanced accuracy de SVM y CNN en TODOS los
    experimentos que ya tengan resultados en outputs/resultados/, con barras de error (desvio
    entre folds).
  - outputs/figuras/<vN>/curvas_roc_sgkf5.png y curvas_pr_sgkf5.png, para v1 y v6 (para
    comparar la config. inicial contra la final): ROC y precision-recall uno-contra-resto por
    clase, un panel por clase, SVM y CNN (semilla 11) superpuestos. Una curva fina por fold
    (SVM y CNN no se comparan en la misma escala de puntaje entre folds, asi que NO se juntan
    las ventanas de todos los folds) mas la curva media interpolada en una grilla comun, con el
    AUC/AP promedio +- desvio entre folds en la leyenda.

Lee 'historial.csv' y 'meta.json' de cada fold/semilla y 'pred.csv' de cada fold (CNN: semilla
11) en models/<EXP>/{svm,cnn}/..., y los '*_por_fold.csv' / '*_confusion_acumulada.json' que
dejan 06_svm_cv.py y 07_cnn_cv.py en outputs/resultados/<EXP>/. No reentrena nada.
"""
import argparse
import glob
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (auc as auc_sk, average_precision_score, precision_recall_curve,
                             roc_curve)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as cfg

DPI = 160
COLOR_MODELO = {'svm': '#1f77b4', 'cnn': '#d62728', 'cnn_literal': '#d62728'}     # v10: misma CNN-1D, mismo rojo
NOMBRE_MODELO = {'svm': 'SVM', 'cnn': 'CNN-1D', 'cnn_literal': 'CNN-1D'}
MODELOS = ['svm', 'cnn', 'cnn_literal']              # los que tengan resultados en el experimento
REDES = ['cnn', 'cnn_literal']
COLOR_SEMILLA = {11: '#1f77b4', 6: '#ff7f0e', 27: '#2ca02c'}
NOMBRE_ESQUEMA = {'sgkf5': 'StratifiedGroupKFold k=5', 'logo': 'LeaveOneGroupOut'}
GRID_ROC_PR = np.linspace(0, 1, 100)

plt.rcParams.update({'figure.dpi': DPI, 'savefig.dpi': DPI, 'font.size': 9,
                     'axes.titlesize': 9, 'figure.titlesize': 12, 'savefig.bbox': 'tight'})


def _ruta_modelos(exp, *partes):
    """models/<exp>/... independiente del EXPERIMENTO vigente en config.py (exp es el pedido
    por --experimento, no necesariamente cfg.EXPERIMENTO)."""
    return os.path.join(cfg.BASE, 'resultados', 'models', exp, *partes)


def _ruta_resultados(exp, *partes):
    return os.path.join(cfg.OUT_RESULTADOS_RAIZ, exp, *partes)


# ------------------------------------------------------------- 1) curvas --
def _leer_historiales(exp, esquema, modelo='cnn'):
    """{fold: {'vacas_test': [...], 'semillas': {semilla: (historial_df, mejor_epoca)}}}. Con el
    protocolo nuevo (v8+) el historial es solo el del reentreno final (sin validacion) y no hay
    'mejor_epoca'."""
    out = {}
    base = _ruta_modelos(exp, modelo, esquema)
    for carpeta_fold in sorted(glob.glob(os.path.join(base, 'fold_*'))):
        fold = int(os.path.basename(carpeta_fold).split('_')[1])
        semillas, vacas_test = {}, None
        for carpeta_seed in sorted(glob.glob(os.path.join(carpeta_fold, 'seed_*'))):
            ruta_h = os.path.join(carpeta_seed, 'historial.csv')
            ruta_m = os.path.join(carpeta_seed, 'meta.json')
            if not (os.path.exists(ruta_h) and os.path.exists(ruta_m)):
                continue
            hist = pd.read_csv(ruta_h)
            with open(ruta_m, encoding='utf-8') as f:
                meta = json.load(f)
            semillas[meta['semilla']] = (hist, meta.get('mejor_epoca'))
            vacas_test = meta.get('vacas_test')
        if semillas:
            out[fold] = {'vacas_test': vacas_test, 'semillas': semillas}
    return out


def graficar_curvas_aprendizaje(exp, esquema, carpeta_out, log=print, modelo='cnn'):
    datos = _leer_historiales(exp, esquema, modelo)
    nombre_archivo = 'curvas_aprendizaje_%s.png' % esquema if modelo == 'cnn' else \
        'curvas_aprendizaje_%s_%s.png' % (modelo, esquema)
    if not datos:
        if modelo == 'cnn':
            log('  curvas_aprendizaje_%s: sin historiales en %s' % (esquema, _ruta_modelos(exp, modelo, esquema)))
        return None
    con_validacion = any('loss_val' in h.columns for f in datos.values() for h, _ in f['semillas'].values())
    folds = sorted(datos)
    ncols = min(len(folds), 5)
    nrows = int(np.ceil(len(folds) / ncols))

    # mismo eje Y en todos los paneles de ESTA figura: min/max de todas las perdidas
    todas = []
    for f in datos.values():
        for hist, _ in f['semillas'].values():
            todas.append(hist.loss_train.to_numpy(dtype=float))
            if 'loss_val' in hist.columns:
                todas.append(hist.loss_val.dropna().to_numpy(dtype=float))
    todas = np.concatenate(todas)
    ymin, ymax = float(np.min(todas)), float(np.max(todas))
    margen = 0.05 * (ymax - ymin) if ymax > ymin else 0.1
    ylim = (max(0.0, ymin - margen), ymax + margen)

    fig, axes = plt.subplots(nrows, ncols, figsize=(3.3 * ncols, 2.7 * nrows), squeeze=False)
    for i, fold in enumerate(folds):
        ax = axes[i // ncols][i % ncols]
        info = datos[fold]
        for semilla, (hist, mejor_ep) in sorted(info['semillas'].items()):
            color = COLOR_SEMILLA.get(semilla, 'gray')
            ax.plot(hist.epoca, hist.loss_train, '-', color=color, linewidth=1.3,
                    label='semilla %d — entrenamiento' % semilla)
            if 'loss_val' in hist.columns:
                ax.plot(hist.epoca, hist.loss_val, '--', color=color, linewidth=1.3,
                        label='semilla %d — validación' % semilla)
            if mejor_ep:
                ax.axvline(mejor_ep, color=color, linestyle=':', linewidth=0.9, alpha=0.8)
        ax.set_ylim(*ylim)
        vacas = ' '.join(info['vacas_test']) if info['vacas_test'] else ''
        ax.set_title('Fold %d (vacas: %s)' % (fold, vacas), fontsize=8)
        ax.set_xlabel('Época', fontsize=8)
        if i % ncols == 0:
            ax.set_ylabel('Pérdida', fontsize=8)
        ax.tick_params(labelsize=7)
    for j in range(len(folds), nrows * ncols):
        axes[j // ncols][j % ncols].axis('off')

    handles, labels = axes[0][0].get_legend_handles_labels()
    vistos, h2, l2 = set(), [], []
    for h, l in zip(handles, labels):
        if l not in vistos:
            vistos.add(l); h2.append(h); l2.append(l)
    fig.legend(h2, l2, loc='lower center', ncol=min(len(l2), 6), fontsize=7.5, frameon=False)
    if con_validacion:
        titulo = '%s — curvas de entrenamiento y validación' % NOMBRE_MODELO[modelo]
    else:
        titulo = ('%s — pérdida de entrenamiento del reentreno final (protocolo con validación cruzada '
                  'interna: sin validación, épocas fijas)' % NOMBRE_MODELO[modelo])
    fig.suptitle('%s — %s — experimento %s' % (titulo, NOMBRE_ESQUEMA.get(esquema, esquema), exp))
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])
    ruta = os.path.join(carpeta_out, nombre_archivo)
    fig.savefig(ruta)
    plt.close(fig)
    log('  %s' % os.path.relpath(ruta, cfg.BASE))
    return ruta


# --------------------------------------------------------- 2) matrices --
def graficar_matrices_confusion(exp, esquema, carpeta_out, log=print):
    datos = {}
    for m in MODELOS:
        ruta = _ruta_resultados(exp, '%s_%s_confusion_acumulada.json' % (m, esquema))
        if os.path.exists(ruta):
            with open(ruta, encoding='utf-8') as f:
                datos[m] = json.load(f)
    if not datos:
        log('  matrices_confusion_%s: sin *_confusion_acumulada.json en %s' % (esquema, _ruta_resultados(exp)))
        return None
    modelos = [m for m in MODELOS if m in datos]
    fig, axes = plt.subplots(1, len(modelos), figsize=(5.4 * len(modelos), 4.6), squeeze=False)
    axes = axes[0]
    for ax, m in zip(axes, modelos):
        j = datos[m]
        clases = j['clases']
        norm = np.array(j['normalizada_por_fila'], dtype=float) * 100
        im = ax.imshow(norm, vmin=0, vmax=100, cmap='Blues')
        ax.set_xticks(range(len(clases))); ax.set_xticklabels(clases, rotation=30, ha='right')
        ax.set_yticks(range(len(clases))); ax.set_yticklabels(clases)
        ax.set_xlabel('Clase predicha'); ax.set_ylabel('Clase real')
        ax.set_title('%s (%d corridas acumuladas)' % (NOMBRE_MODELO[m], j['n_corridas']))
        for i in range(len(clases)):
            for k in range(len(clases)):
                v = norm[i, k]
                if np.isnan(v):
                    continue
                ax.text(k, i, '%.1f%%' % v, ha='center', va='center', fontsize=8,
                        color='white' if v > 55 else 'black')
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='% por fila')
    fig.suptitle('Matriz de confusión acumulada, normalizada por fila — %s — experimento %s'
                % (NOMBRE_ESQUEMA.get(esquema, esquema), exp))
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    ruta = os.path.join(carpeta_out, 'matrices_confusion_%s.png' % esquema)
    fig.savefig(ruta)
    plt.close(fig)
    log('  %s' % os.path.relpath(ruta, cfg.BASE))
    return ruta


# ---------------------------------------------------- 3) precision/recall --
def _stat_por_fold(df, col):
    """(media, desvio) ENTRE FOLDS; en la CNN promedia semillas dentro de cada fold antes."""
    if df is None or col not in df.columns:
        return np.nan, 0.0
    s = df.groupby('fold')[col].mean()
    return float(s.mean()), (float(s.std(ddof=1)) if s.count() > 1 else 0.0)


def graficar_precision_recall(exp, esquema, carpeta_out, log=print):
    dfs = {}
    for m in MODELOS:
        ruta = _ruta_resultados(exp, '%s_%s_por_fold.csv' % (m, esquema))
        if os.path.exists(ruta):
            dfs[m] = pd.read_csv(ruta)
    if not dfs:
        log('  precision_recall_%s: sin *_por_fold.csv en %s' % (esquema, _ruta_resultados(exp)))
        return None
    clases = cfg.CLASES
    x = np.arange(len(clases))
    presentes = [m for m in MODELOS if m in dfs]
    ancho = 0.7 / len(presentes)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    for ax, metrica, titulo in zip(axes, ('precision', 'recall'), ('Precision', 'Recall')):
        for j, m in enumerate(presentes):
            medias, errores = zip(*(_stat_por_fold(dfs[m], '%s_%s' % (metrica, c)) for c in clases))
            ax.bar(x + (j - (len(presentes) - 1) / 2) * ancho, medias, ancho, yerr=errores, capsize=3,
                   label=NOMBRE_MODELO[m], color=COLOR_MODELO[m])
        ax.set_xticks(x); ax.set_xticklabels(clases, rotation=20, ha='right')
        ax.set_ylim(0, 1.05)
        ax.set_ylabel(titulo)
        ax.set_title('%s por clase' % titulo)
        ax.legend(fontsize=8)
        ax.grid(axis='y', alpha=0.3)
    fig.suptitle('Precision y recall por clase (media ± desvío entre folds) — %s — experimento %s'
                % (NOMBRE_ESQUEMA.get(esquema, esquema), exp))
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    ruta = os.path.join(carpeta_out, 'precision_recall_%s.png' % esquema)
    fig.savefig(ruta)
    plt.close(fig)
    log('  %s' % os.path.relpath(ruta, cfg.BASE))
    return ruta


# --------------------------------------------------- 4) curvas ROC y precision-recall --
def _leer_pred_svm(exp, esquema):
    """{fold: df} desde models/<exp>/svm/<esquema>/fold_NN/pred.csv."""
    out = {}
    base = _ruta_modelos(exp, 'svm', esquema)
    for carpeta in sorted(glob.glob(os.path.join(base, 'fold_*'))):
        fold = int(os.path.basename(carpeta).split('_')[1])
        ruta = os.path.join(carpeta, 'pred.csv')
        if os.path.exists(ruta):
            out[fold] = pd.read_csv(ruta)
    return out


def _leer_pred_cnn(exp, esquema, semilla=11, modelo='cnn'):
    """{fold: df} desde models/<exp>/<modelo>/<esquema>/fold_NN/seed_<semilla>/pred.csv (modelo: cualquier red)."""
    out = {}
    base = _ruta_modelos(exp, modelo, esquema)
    for carpeta_fold in sorted(glob.glob(os.path.join(base, 'fold_*'))):
        fold = int(os.path.basename(carpeta_fold).split('_')[1])
        ruta = os.path.join(carpeta_fold, 'seed_%02d' % semilla, 'pred.csv')
        if os.path.exists(ruta):
            out[fold] = pd.read_csv(ruta)
    return out


def _curvas_por_fold(preds, clase):
    """De {fold: df} calcula, POR FOLD (nunca juntando ventanas de folds distintos — la SVM no
    tiene la misma escala de puntaje de un fold a otro), la curva ROC y la precision-recall
    uno-contra-resto de una clase. Devuelve (roc_folds, pr_folds), listas de
    (fold, x, y, area) — ROC: (fpr, tpr, AUC); PR: (recall, precision, average_precision)."""
    roc_folds, pr_folds = [], []
    col = 'score_%s' % clase
    for fold, df in sorted(preds.items()):
        pos = (df.y_real == clase).to_numpy()
        if not (0 < pos.sum() < len(pos)):    # roc_auc exige positivos Y negativos en el fold
            continue
        s = df[col].to_numpy(dtype=float)
        fpr, tpr, _ = roc_curve(pos, s)
        roc_folds.append((fold, fpr, tpr, float(auc_sk(fpr, tpr))))
        precision, recall, _ = precision_recall_curve(pos, s)
        # precision_recall_curve devuelve recall decreciente; se invierte para interpolar con x creciente
        pr_folds.append((fold, recall[::-1], precision[::-1], float(average_precision_score(pos, s))))
    return roc_folds, pr_folds


def _leer_preds(exp, esquema):
    """{modelo: {fold: df}} de la SVM y de cada red (semilla 11) que tenga predicciones."""
    preds = {'svm': _leer_pred_svm(exp, esquema)}
    for m in REDES:
        preds[m] = _leer_pred_cnn(exp, esquema, semilla=11, modelo=m)
    return preds


def graficar_curvas_roc(exp, esquema, carpeta_out, log=print):
    if esquema != 'sgkf5':
        return None
    preds = _leer_preds(exp, esquema)
    if not any(preds.values()):
        log('  curvas_roc_%s: sin pred.csv en %s' % (esquema, _ruta_modelos(exp, '{svm,cnn}', esquema)))
        return None
    clases = cfg.CLASES
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 8.5))
    axes = axes.ravel()
    for ax, clase in zip(axes, clases):
        for m in MODELOS:
            if not preds[m]:
                continue
            roc_folds, _ = _curvas_por_fold(preds[m], clase)
            if not roc_folds:
                continue
            color = COLOR_MODELO[m]
            interp, aucs = [], []
            for _, fpr, tpr, a in roc_folds:
                ax.plot(fpr, tpr, color=color, alpha=0.25, linewidth=0.8)
                interp.append(np.interp(GRID_ROC_PR, fpr, tpr))
                aucs.append(a)
            tpr_media = np.mean(interp, axis=0)
            tpr_media[-1] = 1.0
            auc_m = float(np.mean(aucs))
            auc_sd = float(np.std(aucs, ddof=1)) if len(aucs) > 1 else 0.0
            ax.plot(GRID_ROC_PR, tpr_media, color=color, linewidth=2.2,
                    label='%s (AUC %.3f ± %.3f)' % (NOMBRE_MODELO[m], auc_m, auc_sd))
        ax.plot([0, 1], [0, 1], '--', color='gray', linewidth=0.8)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
        ax.set_xlabel('Tasa de falsos positivos'); ax.set_ylabel('Tasa de verdaderos positivos')
        ax.set_title(clase)
        ax.legend(fontsize=8, loc='lower right')
        ax.grid(alpha=0.3)
    fig.suptitle('Curvas ROC uno-contra-resto por clase — %s — experimento %s\n'
                'línea fina = un fold, línea gruesa = curva media interpolada (redes: semilla 11)'
                % (NOMBRE_ESQUEMA.get(esquema, esquema), exp))
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    ruta = os.path.join(carpeta_out, 'curvas_roc_%s.png' % esquema)
    fig.savefig(ruta)
    plt.close(fig)
    log('  %s' % os.path.relpath(ruta, cfg.BASE))
    return ruta


def graficar_curvas_pr(exp, esquema, carpeta_out, log=print):
    if esquema != 'sgkf5':
        return None
    preds = _leer_preds(exp, esquema)
    if not any(preds.values()):
        log('  curvas_pr_%s: sin pred.csv en %s' % (esquema, _ruta_modelos(exp, '{svm,cnn}', esquema)))
        return None
    clases = cfg.CLASES
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 8.5))
    axes = axes.ravel()
    for ax, clase in zip(axes, clases):
        for m in MODELOS:
            if not preds[m]:
                continue
            _, pr_folds = _curvas_por_fold(preds[m], clase)
            if not pr_folds:
                continue
            color = COLOR_MODELO[m]
            interp, aps = [], []
            for _, recall, precision, ap in pr_folds:
                ax.plot(recall, precision, color=color, alpha=0.25, linewidth=0.8)
                interp.append(np.interp(GRID_ROC_PR, recall, precision))
                aps.append(ap)
            prec_media = np.mean(interp, axis=0)
            ap_m = float(np.mean(aps))
            ap_sd = float(np.std(aps, ddof=1)) if len(aps) > 1 else 0.0
            ax.plot(GRID_ROC_PR, prec_media, color=color, linewidth=2.2,
                    label='%s (AP %.3f ± %.3f)' % (NOMBRE_MODELO[m], ap_m, ap_sd))
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
        ax.set_xlabel('Recall'); ax.set_ylabel('Precision')
        ax.set_title(clase)
        ax.legend(fontsize=8, loc='lower left')
        ax.grid(alpha=0.3)
    fig.suptitle('Curvas precision-recall uno-contra-resto por clase — %s — experimento %s\n'
                'línea fina = un fold, línea gruesa = curva media interpolada (redes: semilla 11)'
                % (NOMBRE_ESQUEMA.get(esquema, esquema), exp))
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    ruta = os.path.join(carpeta_out, 'curvas_pr_%s.png' % esquema)
    fig.savefig(ruta)
    plt.close(fig)
    log('  %s' % os.path.relpath(ruta, cfg.BASE))
    return ruta


# ------------------------------------------------ 5) comparacion entre experimentos --
def graficar_comparacion_experimentos(esquema='sgkf5', log=print):
    raiz = cfg.OUT_RESULTADOS_RAIZ
    if not os.path.isdir(raiz):
        log('comparacion_experimentos: no existe %s' % raiz)
        return None
    exps = sorted((d for d in os.listdir(raiz) if os.path.isdir(os.path.join(raiz, d))),
                  key=lambda s: (len(s), s))

    filas = []
    for exp in exps:
        for m in MODELOS:
            ruta = os.path.join(raiz, exp, '%s_%s_resumen.csv' % (m, esquema))
            if not os.path.exists(ruta):
                continue
            r = pd.read_csv(ruta).set_index('metrica')
            if 'balanced_accuracy' in r.index:
                filas.append({'experimento': exp, 'modelo': m,
                              'media': r.loc['balanced_accuracy', 'media_folds'],
                              'sd': r.loc['balanced_accuracy', 'sd_folds']})
    if not filas:
        log('comparacion_experimentos: ningun experimento tiene %s_%s_resumen.csv todavia'
            % ('{svm,cnn,cnn_literal}', esquema))
        return None

    df = pd.DataFrame(filas)
    exps_presentes = [e for e in exps if e in set(df.experimento)]
    ancho = 0.26
    fig, ax = plt.subplots(figsize=(max(6.0, 1.5 * len(exps_presentes)), 4.5))
    etiquetados = set()
    for i, exp in enumerate(exps_presentes):          # barras agrupadas: los modelos que haya en cada experimento
        sub_ = df[df.experimento == exp]
        for j, (_, r) in enumerate(sub_.iterrows()):
            ax.bar(i + (j - (len(sub_) - 1) / 2) * ancho, r['media'], ancho,
                   yerr=0.0 if np.isnan(r['sd']) else r['sd'], capsize=3, color=COLOR_MODELO[r['modelo']],
                   label=NOMBRE_MODELO[r['modelo']] if NOMBRE_MODELO[r['modelo']] not in etiquetados else None)
            etiquetados.add(NOMBRE_MODELO[r['modelo']])
    x = np.arange(len(exps_presentes))
    ax.set_xticks(x); ax.set_xticklabels(exps_presentes)
    ax.set_ylabel('Balanced accuracy')
    ax.set_ylim(0, 1.05)
    ax.set_title('Balanced accuracy por experimento — %s (media ± desvío entre folds)'
                % NOMBRE_ESQUEMA.get(esquema, esquema))
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    ruta = os.path.join(cfg.OUT, 'figuras', 'comparacion_experimentos.png')
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    fig.savefig(ruta)
    plt.close(fig)
    log('  %s (experimentos: %s)' % (os.path.relpath(ruta, cfg.BASE), ', '.join(exps_presentes)))
    return ruta


# --------------------------------------------------------------------- main --
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--experimento', default=cfg.EXPERIMENTO)
    exp = ap.parse_args().experimento

    carpeta_out = os.path.join(cfg.OUT, 'figuras', exp)
    os.makedirs(carpeta_out, exist_ok=True)
    print('Graficos del experimento %s -> %s' % (exp, os.path.relpath(carpeta_out, cfg.BASE)))

    generadas = []
    for esquema in cfg.ESQUEMAS:
        print('\n%s (%s):' % (esquema, NOMBRE_ESQUEMA.get(esquema, esquema)))
        for m in REDES:
            r = graficar_curvas_aprendizaje(exp, esquema, carpeta_out, modelo=m)
            if r:
                generadas.append(r)
        for f in (graficar_matrices_confusion, graficar_precision_recall):
            r = f(exp, esquema, carpeta_out)
            if r:
                generadas.append(r)

    print('\ncomparacion_experimentos (todos los experimentos, esquema sgkf5):')
    r = graficar_comparacion_experimentos('sgkf5')
    if r:
        generadas.append(r)

    print('\ncurvas ROC / precision-recall (esquema sgkf5, v1 y v6 para comparar, y el experimento pedido):')
    for e in dict.fromkeys(['v1', 'v6', exp]):
        carpeta_e = os.path.join(cfg.OUT, 'figuras', e)
        os.makedirs(carpeta_e, exist_ok=True)
        for f in (graficar_curvas_roc, graficar_curvas_pr):
            r = f(e, 'sgkf5', carpeta_e)
            if r:
                generadas.append(r)

    if not generadas:
        sys.exit('No se generó ningún gráfico: no hay resultados de "%s" en %s' % (exp, _ruta_resultados(exp)))
    print('\nListo: %d archivo(s) generado(s).' % len(generadas))


if __name__ == '__main__':
    main()
