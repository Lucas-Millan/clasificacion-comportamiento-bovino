"""
Fase 6 - SVM: validacion cruzada en los dos esquemas (StratifiedGroupKFold k=5 y LeaveOneGroupOut).

Uso:   python src/06_svm_cv.py                  # los esquemas de cfg.ESQUEMAS_A_CORRER (v1-v7: sgkf5 y
                                                    # logo; v8+: solo sgkf5)
       python src/06_svm_cv.py --esquema sgkf5  # solo uno

Por cada fold: grid (RBF y lineal) con validacion interna agrupada por vaca sobre las vacas de
train, ajuste final con los mejores hiperparametros, metricas en el test, tiempos (busqueda y
ajuste final por separado, inferencia por ventana desde la senal cruda) y modelo guardado en
models/<EXPERIMENTO>/svm/<esquema>/fold_XX/ (joblib + ONNX + parametros crudos .npz + predicciones).
Se puede cortar y volver a correr: los folds con meta.json ya escrito (y la misma huella de
configuracion) se saltean; si la configuracion cambio, se detiene: subir EXPERIMENTO en config.py.
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as cfg
import entrenamiento as ent
import repro
import svm
import validacion as val
from repro import log


# v9 no reentrena la SVM: usa la de v1 (bitácora, "Protocolo nuevo (v8–v10) — especificación")
SVM_REUTILIZADA = {'v9': 'v1'}


def entrenar_fold(d, esquema, k, tr, te):
    carpeta = os.path.join(cfg.DIR_MODELOS, 'svm', esquema, 'fold_%02d' % k)
    os.makedirs(carpeta, exist_ok=True)
    if ent.hecha(carpeta):
        log('[svm %s fold %d] ya entrenado, se saltea' % (esquema, k))
        return
    log('[svm %s fold %d] vacas de test %s | train %d ventanas, test %d' %
        (esquema, k, ent.vacas(d.g, te), len(tr), len(te)))

    log('[svm %s fold %d] busqueda de hiperparametros (grid, validacion interna k=%d por vaca)...'
        % (esquema, k, cfg.K_INTERNO))
    params, cv, t_busq = svm.buscar_hiperparametros(d.F_svm[tr], d.y[tr], d.g[tr])
    log('[svm %s fold %d] mejores hiperparametros %s | busqueda %.1f s' % (esquema, k, params, t_busq))

    pipe, t_final = svm.ajustar_final(d.F_svm[tr], d.y[tr], params)
    scores = pipe.decision_function(d.F_svm[te])
    pred = pipe.predict(d.F_svm[te])
    m = val.calcular_metricas(d.y[te], pred, scores)
    log('[svm %s fold %d] ajuste final %.1f s | BA %.3f  F1m %.3f  MCC %.3f  ROC %.3f  PR %.3f (clases en test: %d)'
        % (esquema, k, t_final, m['balanced_accuracy'], m['f1_macro'], m['mcc'],
           m['roc_auc_macro'], m['pr_auc_macro'], m['n_clases_presentes']))

    ms_med, ms_p95, dif = svm.medir_inferencia(pipe, d.X, d.F_svm, te, d.cols_svm, d.referencia_por_ventana,
                                               d.G, serie=cfg.SVM_ENTRADA == 'serie_cruda')
    info = svm.exportar(pipe, carpeta, d.F_svm[te], d.cols_svm)
    if 'onnx_error' in info:
        log('[svm %s fold %d] ATENCION: fallo la exportacion ONNX: %s' % (esquema, k, info['onnx_error']))

    cv.to_csv(os.path.join(carpeta, 'grid_cv_results.csv'), index=False)
    ent.guardar_pred(os.path.join(carpeta, 'pred.csv'), te, d.y[te], pred, scores)
    ent.guardar_json(os.path.join(carpeta, 'metricas.json'),
                     {'fila': val.metricas_a_fila(m), 'matriz_confusion': m['matriz_confusion'],
                      'matriz_confusion_norm': m['matriz_confusion_norm']})
    svc = pipe.named_steps['svc']
    meta = {'modelo': 'svm', 'esquema': esquema, 'fold': k, 'semilla': cfg.SEED,
            'vacas_train': ent.vacas(d.g, tr), 'vacas_test': ent.vacas(d.g, te),
            'hiperparametros': params, 'n_jobs_busqueda': cfg.SVM_GRID_N_JOBS,
            't_busqueda_s': round(t_busq, 3), 't_ajuste_final_s': round(t_final, 3),
            'inferencia_ms_mediana': round(ms_med, 4), 'inferencia_ms_p95': round(ms_p95, 4),
            'inferencia_dif_features_vs_fase2': dif,
            'n_vectores_soporte': int(svc.n_support_.sum()),
            'n_support_por_clase': dict(zip(cfg.CLASES, svc.n_support_.tolist())),
            **info}
    ent.guardar_meta(carpeta, meta)                                # ultimo: marca el fold como hecho
    log('[svm %s fold %d] guardado en %s | inferencia %.3f ms/ventana | %d vectores de soporte'
        % (esquema, k, carpeta, ms_med, meta['n_vectores_soporte']))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--esquema', choices=cfg.ESQUEMAS + ['todos'], default='todos')
    ap.add_argument('--forzar', action='store_true',
                    help='correr igual aunque la SVM de este experimento se tome de otro (v9)')
    args = ap.parse_args()
    esquemas = cfg.ESQUEMAS_A_CORRER if args.esquema == 'todos' else [args.esquema]
    if cfg.EXPERIMENTO in SVM_REUTILIZADA and not args.forzar:
        sys.exit('El experimento %s no reentrena la SVM: usa la de %s. Si de verdad queres entrenarla, agrega --forzar.'
                 % (cfg.EXPERIMENTO, SVM_REUTILIZADA[cfg.EXPERIMENTO]))

    t0 = time.time()
    repro.iniciar_log('06_svm_cv')
    ent.preparar_experimento(log)
    repro.escribir_entorno(cfg.OUT_REPRO_EXP)
    d = ent.cargar_datos()
    log('datos: %d ventanas, SVM sobre %s: %d columnas (%s...), %d combinaciones en la grilla, hilos de la '
        'busqueda: n_jobs=%s' % (len(d.y), cfg.SVM_ENTRADA, len(d.cols_svm), d.cols_svm[0],
                                 sum(int(np.prod([len(v) for v in b.values()])) for b in cfg.SVM_GRID),
                                 cfg.SVM_GRID_N_JOBS))

    salidas = []
    for esquema in esquemas:
        for k, (tr, te) in enumerate(val.cargar_folds(esquema)):
            entrenar_fold(d, esquema, k, tr, te)
        salidas += ent.agregar_resultados('svm', esquema, log)

    repro.escribir_manifiesto('src/06_svm_cv.py', salidas, time.time() - t0,
                              notas=['esquemas: %s' % esquemas], carpeta=cfg.OUT_REPRO_EXP)
    log('listo (%.1f min)' % ((time.time() - t0) / 60))


if __name__ == '__main__':
    main()
