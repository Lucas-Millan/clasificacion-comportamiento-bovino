"""
Fase 6 - CNN-1D: validacion cruzada con las semillas 11, 6 y 27.

Uso:   python src/07_cnn_cv.py                  # los esquemas de cfg.ESQUEMAS_A_CORRER (v1-v7: sgkf5 y
                                                # logo; v8+: solo sgkf5)
       python src/07_cnn_cv.py --esquema sgkf5  # solo uno

Con CNN['protocolo'] == 'cv_interna' (v8, v9) cada fold/semilla sigue el protocolo nuevo: validacion
cruzada interna de 4 grupos por vaca sobre la grilla lr x batch, epocas promedio y reentreno con todas
las vacas de train (ver redes.py y cnn.seleccionar_y_reentrenar). Con 'validacion_simple' (v1-v7):

Por cada fold externo: split de validacion agrupado por vaca tomado de las vacas de train
(primer split de StratifiedGroupKFold k=4, SEED; el mismo para las tres semillas), normalizacion
y pesos de clase calculados solo con las ventanas que entrenan, y una CNN por semilla con early
stopping. Guarda en models/<EXPERIMENTO>/cnn/<esquema>/fold_XX/seed_YY/: state_dict, ONNX, norm.npz,
predicciones, historial de loss, metricas y meta.json (con hilos de PyTorch).
Se puede cortar y volver a correr: las corridas con meta.json ya escrito (y la misma huella de
configuracion) se saltean; si la configuracion cambio, se detiene: subir EXPERIMENTO en config.py.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cnn
import config as cfg
import entrenamiento as ent
import pandas as pd
import redes
import repro
import validacion as val
from repro import log


def entrenar_fold(d, esquema, k, tr, te):
    base = os.path.join(cfg.DIR_MODELOS, 'cnn', esquema, 'fold_%02d' % k)
    pendientes = [s for s in cfg.SEMILLAS_CNN if not ent.hecha(os.path.join(base, 'seed_%02d' % s))]
    if not pendientes:
        log('[cnn %s fold %d] las %d semillas ya entrenadas, se saltea' % (esquema, k, len(cfg.SEMILLAS_CNN)))
        return

    # split de validacion: primer split del StratifiedGroupKFold interno sobre las vacas de train
    a_rel, b_rel = ent.split_interno(d.y[tr], d.g[tr])[0]
    fit, va = tr[a_rel], tr[b_rel]
    faltan = sorted(set(cfg.CLASES) - set(d.y[va]))
    log('[cnn %s fold %d] test %s | validacion %s (%d ventanas) | entrenan %d ventanas, vacas %s'
        % (esquema, k, ent.vacas(d.g, te), ent.vacas(d.g, va), len(va), len(fit), ent.vacas(d.g, fit)))
    if faltan:
        log('[cnn %s fold %d] AVISO: clases ausentes en la validacion: %s (no se cambia el split)'
            % (esquema, k, faltan))

    media, desvio = cnn.norma_canal(d.Xin[fit])
    Xfit, Xva, Xte = (cnn.normalizar(d.Xin[i], media, desvio) for i in (fit, va, te))
    w = cnn.pesos_clase(d.y_idx[fit])
    log('[cnn %s fold %d] pesos de clase %s' % (esquema, k, dict(zip(cfg.CLASES, np.round(w, 3).tolist()))))

    for s in pendientes:
        carpeta = os.path.join(base, 'seed_%02d' % s)
        os.makedirs(carpeta, exist_ok=True)
        etq = '[cnn %s fold %d seed %d]' % (esquema, k, s)
        model, hist, mejor_ep, n_ep, t_train = cnn.entrenar(
            Xfit, d.y_idx[fit], Xva, d.y_idx[va], s, log=log, etiqueta=etq)

        scores = cnn.predecir(model, Xte)
        pred = np.array(cfg.CLASES)[scores.argmax(1)]
        m = val.calcular_metricas(d.y[te], pred, scores)
        log('%s entrenada en %.1f s (%d epocas, mejor %d) | BA %.3f  F1m %.3f  MCC %.3f  ROC %.3f  PR %.3f (clases en test: %d)'
            % (etq, t_train, n_ep, mejor_ep, m['balanced_accuracy'], m['f1_macro'], m['mcc'],
               m['roc_auc_macro'], m['pr_auc_macro'], m['n_clases_presentes']))

        ms_med, ms_p95 = cnn.medir_inferencia(model, d.X, te, media, desvio, d.referencia_por_ventana, d.G)
        info = cnn.exportar(model, carpeta, media, desvio, Xte[:32])
        if 'onnx_error' in info:
            log('%s ATENCION: fallo la exportacion ONNX: %s' % (etq, info['onnx_error']))

        pd.DataFrame(hist).to_csv(os.path.join(carpeta, 'historial.csv'), index=False)
        ent.guardar_pred(os.path.join(carpeta, 'pred.csv'), te, d.y[te], pred, scores)
        ent.guardar_json(os.path.join(carpeta, 'metricas.json'),
                         {'fila': val.metricas_a_fila(m), 'matriz_confusion': m['matriz_confusion'],
                          'matriz_confusion_norm': m['matriz_confusion_norm']})
        meta = {'modelo': 'cnn', 'esquema': esquema, 'fold': k, 'semilla': s,
                'vacas_train': ent.vacas(d.g, tr), 'vacas_fit': ent.vacas(d.g, fit),
                'vacas_validacion': ent.vacas(d.g, va), 'vacas_test': ent.vacas(d.g, te),
                'clases_ausentes_en_validacion': faltan,
                'pesos_clase': dict(zip(cfg.CLASES, w.tolist())),
                'hiperparametros': cfg.CNN, 'dispositivo': 'cpu',
                'hilos_torch': torch.get_num_threads(),
                't_entrenamiento_s': round(t_train, 3), 'epocas_ejecutadas': n_ep, 'mejor_epoca': mejor_ep,
                'inferencia_ms_mediana': round(ms_med, 4), 'inferencia_ms_p95': round(ms_p95, 4),
                'n_parametros': cnn.n_parametros(model), **info}
        ent.guardar_meta(carpeta, meta)                              # ultimo: marca la corrida como hecha
        log('%s guardado en %s | inferencia %.3f ms/ventana | %d parametros | hilos torch %d'
            % (etq, carpeta, ms_med, meta['n_parametros'], meta['hilos_torch']))


def epocas_candidatas(esquemas):
    """Mediana de epocas de las corridas de CV, para el modelo final (09_cnn_final.py --epocas N).
    Se reportan las dos lecturas posibles por esquema, y 'epocas_final_C004' = valor resuelto en
    notas del proyecto C-004: mediana de 'mejor_epoca' sobre las corridas de sgkf5, redondeada."""
    out = {}
    for e in esquemas:
        df, _ = ent._leer_corridas('cnn', e)
        if len(df):
            out[e] = {'n_corridas': int(len(df)),
                      'mediana_mejor_epoca': float(np.median(df.mejor_epoca)),
                      'mediana_epocas_ejecutadas': float(np.median(df.epocas_ejecutadas))}
    if 'sgkf5' in out:
        out['epocas_final_C004'] = int(round(out['sgkf5']['mediana_mejor_epoca']))
    if out:
        os.makedirs(cfg.OUT_RESULTADOS, exist_ok=True)
        ruta = os.path.join(cfg.OUT_RESULTADOS, 'cnn_epocas_candidatas.json')
        with open(ruta, 'w', encoding='utf-8') as f:
            json.dump(out, f, indent=2)
        log('epocas candidatas para el modelo final: %s' % out)
        return [ruta]
    return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--esquema', choices=cfg.ESQUEMAS + ['todos'], default='todos')
    ap.add_argument('--forzar', action='store_true',
                    help='correr igual aunque el experimento no incluya la CNN-1D sobre la serie (v10)')
    args = ap.parse_args()
    if cfg.REDES_FEATURES and not args.forzar:
        sys.exit('El experimento %s no incluye la CNN-1D sobre la serie (sus redes son %s y salen de '
                 '13_redes_features_cv.py). Si de verdad queres entrenarla, agrega --forzar.'
                 % (cfg.EXPERIMENTO, cfg.REDES_FEATURES['modelos']))
    esquemas = cfg.ESQUEMAS_A_CORRER if args.esquema == 'todos' else [args.esquema]
    protocolo_nuevo = cfg.CNN['protocolo'] == 'cv_interna'

    t0 = time.time()
    repro.iniciar_log('07_cnn_cv')
    ent.preparar_experimento(log)
    repro.escribir_entorno(cfg.OUT_REPRO_EXP)
    cnn.configurar_determinismo()
    d = ent.cargar_datos()
    log('datos: %d ventanas, entrada de la CNN %r %s | CPU, hilos de torch por defecto: %d | semillas %s | '
        'protocolo %s' % (len(d.y), cfg.CNN['entrada'], d.Xin.shape, torch.get_num_threads(),
                          cfg.SEMILLAS_CNN, cfg.CNN['protocolo']))

    salidas = []
    for esquema in esquemas:
        for k, (tr, te) in enumerate(val.cargar_folds(esquema)):
            if protocolo_nuevo:
                redes.correr_fold(d, redes.entrada_cnn(d), esquema, k, tr, te)
            else:
                entrenar_fold(d, esquema, k, tr, te)
        salidas += ent.agregar_resultados('cnn', esquema, log)
    if not protocolo_nuevo:
        salidas += epocas_candidatas(esquemas)

    repro.escribir_manifiesto('src/07_cnn_cv.py', salidas, time.time() - t0,
                              notas=['esquemas: %s' % esquemas, 'semillas: %s' % cfg.SEMILLAS_CNN],
                              carpeta=cfg.OUT_REPRO_EXP)
    log('listo (%.1f min)' % ((time.time() - t0) / 60))


if __name__ == '__main__':
    main()
