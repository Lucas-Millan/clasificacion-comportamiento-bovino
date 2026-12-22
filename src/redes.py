"""
Fase 6 - una corrida de red con el protocolo nuevo (v8+), modulo importable.

Para cada fold externo y cada semilla (cfg.SEMILLAS_CNN): validacion cruzada interna de K_INTERNO
grupos por vaca sobre una grilla lr x batch, epocas = promedio de las mejores, reentreno con todas las
vacas de train y evaluacion en las vacas de test (cnn.seleccionar_y_reentrenar; bitácora, "Protocolo
nuevo (v8-v10) — especificacion"). Lo usan:
    07_cnn_cv.py              la CNN-1D sobre la serie (v8, v9), CNN['protocolo'] == 'cv_interna'
    13_redes_features_cv.py   CNN literal y MLP sobre las features inv_ (v10), cfg.REDES_FEATURES

Guarda en models/<EXPERIMENTO>/<red>/<esquema>/fold_XX/seed_YY/ (red = 'cnn', 'cnn_literal' o 'mlp'):
    meta.json            combinacion y epocas elegidas, resumen de la grilla interna, tiempos
                         (busqueda y reentreno por separado), inferencia, tamanos, huella de config.
    grilla_interna.csv   la tabla completa de la grilla: una fila por combinacion y grupo interno
                         (BA de validacion, mejor epoca, epocas ejecutadas, perdida, tiempo)
    historial.csv        perdida de entrenamiento del reentreno final
    metricas.json, pred.csv, modelo.pt, modelo.onnx, norm.npz
meta.json se escribe al final: si existe, la corrida se da por hecha y se saltea al retomar.
"""
import os

import numpy as np
import pandas as pd
import torch

import cnn
import config as cfg
import entrenamiento as ent
import validacion as val
from repro import log


class EntradaRed:
    """Lo que distingue a una red de otra para correr el protocolo: carpeta de models/, fabrica del
    modelo, entrada SIN normalizar (N, ...), su normalizacion, como se mide la inferencia."""
    def __init__(self, nombre, X, fabrica, fn_norma, fn_aplicar, canales, entrada, medir):
        self.nombre, self.X, self.fabrica = nombre, X, fabrica
        self.fn_norma, self.fn_aplicar = fn_norma, fn_aplicar
        self.canales, self.entrada, self.medir = canales, entrada, medir


def entrada_cnn(d):
    """CNN-1D sobre la serie (la entrada de cfg.CNN['entrada'])."""
    return EntradaRed(
        'cnn', d.Xin, cnn.CNN1D, cnn.norma_canal, cnn.normalizar,
        canales=ent.NOMBRES_CANALES[cfg.CNN['entrada']], entrada=cfg.CNN['entrada'],
        medir=lambda model, te, media, desvio: cnn.medir_inferencia(
            model, d.X, te, media, desvio, d.referencia_por_ventana, d.G))


def entrada_features(d, nombre):
    """CNN literal ('cnn_literal') o MLP ('mlp') sobre las features de la SVM (d.F: 20 inv_ [+ extra])."""
    assert nombre in ('cnn_literal', 'mlp'), nombre
    fabrica = cnn.CNNLiteral if nombre == 'cnn_literal' else (lambda: cnn.MLP(d.F.shape[1]))
    return EntradaRed(
        nombre, d.F, fabrica, cnn.norma_features, cnn.normalizar_features,
        canales=d.cols_inv, entrada='features_inv',
        medir=lambda model, te, media, desvio: cnn.medir_inferencia_features(
            model, d.X, te, d.cols_inv, media, desvio, d.referencia_por_ventana, d.G))


def correr_fold(d, red, esquema, k, tr, te):
    base = os.path.join(cfg.DIR_MODELOS, red.nombre, esquema, 'fold_%02d' % k)
    pendientes = [s for s in cfg.SEMILLAS_CNN if not ent.hecha(os.path.join(base, 'seed_%02d' % s))]
    if not pendientes:
        log('[%s %s fold %d] las %d semillas ya entrenadas, se saltea'
            % (red.nombre, esquema, k, len(cfg.SEMILLAS_CNN)))
        return
    log('[%s %s fold %d] test %s | train %d ventanas, vacas %s'
        % (red.nombre, esquema, k, ent.vacas(d.g, te), len(tr), ent.vacas(d.g, tr)))

    for s in pendientes:
        carpeta = os.path.join(base, 'seed_%02d' % s)
        os.makedirs(carpeta, exist_ok=True)
        etq = '[%s %s fold %d seed %d]' % (red.nombre, esquema, k, s)
        r = cnn.seleccionar_y_reentrenar(red.X[tr], d.y_idx[tr], d.g[tr], s, red.fn_norma, red.fn_aplicar,
                                         red.fabrica, log=log, etiqueta=etq)
        model, media, desvio, el = r['model'], r['media'], r['desvio'], r['elegida']

        Xte = red.fn_aplicar(red.X[te], media, desvio)
        scores = cnn.predecir(model, Xte)
        pred = np.array(cfg.CLASES)[scores.argmax(1)]
        m = val.calcular_metricas(d.y[te], pred, scores)
        log('%s busqueda %.1f s + reentreno %.1f s | BA %.3f  F1m %.3f  MCC %.3f  ROC %.3f  PR %.3f (clases en test: %d)'
            % (etq, r['t_busqueda'], r['t_reentreno'], m['balanced_accuracy'], m['f1_macro'], m['mcc'],
               m['roc_auc_macro'], m['pr_auc_macro'], m['n_clases_presentes']))

        ms_med, ms_p95 = red.medir(model, te, media, desvio)
        info = cnn.exportar(model, carpeta, media, desvio, Xte[:32], canales=red.canales, entrada=red.entrada)
        if 'onnx_error' in info:
            log('%s ATENCION: fallo la exportacion ONNX: %s' % (etq, info['onnx_error']))

        r['tabla'].to_csv(os.path.join(carpeta, 'grilla_interna.csv'), index=False)
        pd.DataFrame(r['hist']).to_csv(os.path.join(carpeta, 'historial.csv'), index=False)
        ent.guardar_pred(os.path.join(carpeta, 'pred.csv'), te, d.y[te], pred, scores)
        ent.guardar_json(os.path.join(carpeta, 'metricas.json'),
                         {'fila': val.metricas_a_fila(m), 'matriz_confusion': m['matriz_confusion'],
                          'matriz_confusion_norm': m['matriz_confusion_norm']})
        meta = {'modelo': red.nombre, 'esquema': esquema, 'fold': k, 'semilla': s,
                'protocolo': 'cv_interna',
                'vacas_train': ent.vacas(d.g, tr), 'vacas_test': ent.vacas(d.g, te),
                'hiperparametros': {'lr': el['lr'], 'batch': el['batch'], 'epocas': el['epocas']},
                'ba_cv_interna': el['ba_cv_interna'], 'epocas_por_grupo': el['epocas_por_grupo'],
                'epocas_elegidas': el['epocas'],
                'grilla_lr': cfg.CNN['grilla_lr'], 'grilla_batch': cfg.CNN['grilla_batch'],
                'grilla_resumen': r['resumen'].to_dict('records'),
                'pesos_clase': dict(zip(cfg.CLASES, cnn.pesos_clase(d.y_idx[tr]).tolist())),
                'dispositivo': 'cpu', 'hilos_torch': torch.get_num_threads(),
                't_busqueda_s': round(r['t_busqueda'], 3), 't_ajuste_final_s': round(r['t_reentreno'], 3),
                't_entrenamiento_s': round(r['t_reentreno'], 3), 'epocas_ejecutadas': el['epocas'],
                'inferencia_ms_mediana': round(ms_med, 4), 'inferencia_ms_p95': round(ms_p95, 4),
                'n_parametros': cnn.n_parametros(model), **info}
        ent.guardar_meta(carpeta, meta)                              # ultimo: marca la corrida como hecha
        log('%s guardado en %s | inferencia %.3f ms/ventana | %d parametros'
            % (etq, carpeta, ms_med, meta['n_parametros']))
