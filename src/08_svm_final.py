"""
Fase 6 - SVM final con las 10 vacas (el modelo para el collar y para cargar en otra PC).

Uso:   python src/08_svm_final.py

Grid con validacion interna agrupada por vaca (StratifiedGroupKFold k=4) sobre las 10 vacas,
y ajuste final con todas. No se evalua: no le quedan vacas de test; su rendimiento esperado
es el de la validacion cruzada. Guarda en models/<EXPERIMENTO>/svm/final/ (joblib, ONNX, svm_params.npz,
grid_cv_results.csv, meta.json). Si meta.json ya existe, no hace nada.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as cfg
import entrenamiento as ent
import repro
import svm
from repro import log


def main():
    t0 = time.time()
    repro.iniciar_log('08_svm_final')
    ent.preparar_experimento(log)
    carpeta = os.path.join(cfg.DIR_MODELOS, 'svm', 'final')
    os.makedirs(carpeta, exist_ok=True)
    if ent.hecha(carpeta):
        log('SVM final ya entrenada (%s), no se hace nada' % carpeta)
        return
    repro.escribir_entorno(cfg.OUT_REPRO_EXP)
    d = ent.cargar_datos()
    todas = np.arange(len(d.y))
    log('SVM final: %d ventanas, %d vacas %s' % (len(todas), len(set(d.g)), ent.vacas(d.g, todas)))

    log('busqueda de hiperparametros (grid, validacion interna k=%d por vaca sobre las 10 vacas)...' % cfg.K_INTERNO)
    params, cv, t_busq = svm.buscar_hiperparametros(d.F, d.y, d.g)
    log('mejores hiperparametros %s | busqueda %.1f s' % (params, t_busq))

    pipe, t_final = svm.ajustar_final(d.F, d.y, params)
    info = svm.exportar(pipe, carpeta, d.F[:2000], d.cols_inv)
    if 'onnx_error' in info:
        log('ATENCION: fallo la exportacion ONNX: %s' % info['onnx_error'])
    ms_med, ms_p95, dif = svm.medir_inferencia(pipe, d.X, d.F, todas, d.cols_inv, d.referencia_por_ventana, d.G)

    cv.to_csv(os.path.join(carpeta, 'grid_cv_results.csv'), index=False)
    svc = pipe.named_steps['svc']
    ent.guardar_meta(carpeta, {
        'modelo': 'svm', 'esquema': 'final', 'fold': None, 'semilla': cfg.SEED,
        'vacas_train': ent.vacas(d.g, todas), 'vacas_test': [],
        'hiperparametros': params, 'n_jobs_busqueda': cfg.SVM_GRID_N_JOBS,
        'mejor_score_validacion_interna': float(cv.mean_test_score.max()),
        't_busqueda_s': round(t_busq, 3), 't_ajuste_final_s': round(t_final, 3),
        'inferencia_ms_mediana': round(ms_med, 4), 'inferencia_ms_p95': round(ms_p95, 4),
        'inferencia_dif_features_vs_fase2': dif,
        'n_vectores_soporte': int(svc.n_support_.sum()),
        'n_support_por_clase': dict(zip(cfg.CLASES, svc.n_support_.tolist())), **info})
    repro.escribir_manifiesto('src/08_svm_final.py', [os.path.join(carpeta, 'meta.json')], time.time() - t0,
                              carpeta=cfg.OUT_REPRO_EXP)
    log('SVM final guardada en %s | %d vectores de soporte | listo (%.1f min)'
        % (carpeta, int(svc.n_support_.sum()), (time.time() - t0) / 60))


if __name__ == '__main__':
    main()
