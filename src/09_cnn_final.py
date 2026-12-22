"""
Fase 6 - CNN-1D final con las 10 vacas (el modelo para el collar y para cargar en otra PC).

Uso:   python src/09_cnn_final.py --epocas N

Semilla 11, normalizacion por canal y pesos de clase con las 10 vacas, sin early stopping
(no hay vacas de validacion): entrena exactamente N epocas. N se pasa a mano, despues de
correr 07_cnn_cv.py, que deja el valor en outputs/resultados/<EXPERIMENTO>/cnn_epocas_candidatas.json
(clave 'epocas_final_C004': mediana de 'mejor_epoca' sobre sgkf5, redondeada; notas del proyecto C-004).
No se evalua: su rendimiento esperado es el de la validacion cruzada.
Guarda en models/<EXPERIMENTO>/cnn/final/ (state_dict, ONNX, norm.npz, historial, meta.json).
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cnn
import config as cfg
import entrenamiento as ent
import repro
from repro import log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epocas', type=int, required=True, help='numero fijo de epocas de entrenamiento')
    args = ap.parse_args()
    assert 1 <= args.epocas <= cfg.CNN['epocas_max'], args.epocas

    t0 = time.time()
    repro.iniciar_log('09_cnn_final')
    ent.preparar_experimento(log)
    carpeta = os.path.join(cfg.DIR_MODELOS, 'cnn', 'final')
    os.makedirs(carpeta, exist_ok=True)
    if ent.hecha(carpeta):
        log('CNN final ya entrenada (%s), no se hace nada' % carpeta)
        return
    repro.escribir_entorno(cfg.OUT_REPRO_EXP)
    cnn.configurar_determinismo()
    d = ent.cargar_datos()
    todas = np.arange(len(d.y))
    semilla = cfg.SEMILLAS_CNN[0]
    log('CNN final: %d ventanas, %d vacas, %d epocas fijas, semilla %d, hilos torch %d'
        % (len(todas), len(set(d.g)), args.epocas, semilla, torch.get_num_threads()))

    media, desvio = cnn.norma_canal(d.Xin)
    Xn = cnn.normalizar(d.Xin, media, desvio)
    w = cnn.pesos_clase(d.y_idx)
    log('pesos de clase %s' % dict(zip(cfg.CLASES, np.round(w, 3).tolist())))

    model, hist, _, n_ep, t_train = cnn.entrenar(Xn, d.y_idx, None, None, semilla,
                                                  epocas_fijas=args.epocas, log=log, etiqueta='[cnn final]')
    info = cnn.exportar(model, carpeta, media, desvio, Xn[:32])
    if 'onnx_error' in info:
        log('ATENCION: fallo la exportacion ONNX: %s' % info['onnx_error'])
    ms_med, ms_p95 = cnn.medir_inferencia(model, d.X, todas, media, desvio, d.referencia_por_ventana, d.G)

    pd.DataFrame(hist).to_csv(os.path.join(carpeta, 'historial.csv'), index=False)
    ent.guardar_meta(carpeta, {
        'modelo': 'cnn', 'esquema': 'final', 'fold': None, 'semilla': semilla,
        'vacas_train': ent.vacas(d.g, todas), 'vacas_test': [],
        'pesos_clase': dict(zip(cfg.CLASES, w.tolist())), 'hiperparametros': cfg.CNN,
        'epocas_fijas': args.epocas, 'dispositivo': 'cpu', 'hilos_torch': torch.get_num_threads(),
        't_entrenamiento_s': round(t_train, 3), 'epocas_ejecutadas': n_ep,
        'inferencia_ms_mediana': round(ms_med, 4), 'inferencia_ms_p95': round(ms_p95, 4),
        'n_parametros': cnn.n_parametros(model), **info})
    repro.escribir_manifiesto('src/09_cnn_final.py', [os.path.join(carpeta, 'meta.json')], time.time() - t0,
                              notas=['epocas fijas: %d' % args.epocas], carpeta=cfg.OUT_REPRO_EXP)
    log('CNN final guardada en %s | %d parametros | listo (%.1f min)'
        % (carpeta, cnn.n_parametros(model), (time.time() - t0) / 60))


if __name__ == '__main__':
    main()
