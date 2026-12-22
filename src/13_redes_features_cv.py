"""
Fase 6 - v10 (experimento cruzado): redes sobre las 20 features de la SVM, con las semillas 11, 6 y 27.

Uso:   python src/13_redes_features_cv.py                  # los esquemas de cfg.ESQUEMAS_A_CORRER (sgkf5)
       python src/13_redes_features_cv.py --esquema sgkf5

Entrena, para cada modelo de cfg.REDES_FEATURES['modelos']:
    cnn_literal   la misma arquitectura de la CNN-1D (3 bloques conv 16/32/64, kernel 5, padding que
                  conserva el largo) con las features como serie de 1 canal x 20 posiciones
    mlp           20 -> 64 -> 32 -> 4 con ReLU
con las features estandarizadas con el train de cada fold y el protocolo nuevo de las redes: validacion
cruzada interna de 4 grupos por vaca sobre la grilla lr x batch, epocas promedio y reentreno con todas
las vacas de train (redes.py, cnn.seleccionar_y_reentrenar). La SVM sobre la serie cruda de v10 sale de
06_svm_cv.py (cfg.SVM_ENTRADA == 'serie_cruda'). Guarda en models/<EXPERIMENTO>/<modelo>/<esquema>/
fold_XX/seed_YY/. Se puede cortar y volver a correr: las corridas con meta.json ya escrito (y la misma
huella de configuracion) se saltean; si la configuracion cambio, se detiene.
"""
import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cnn
import config as cfg
import entrenamiento as ent
import redes
import repro
import validacion as val
from repro import log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--esquema', choices=cfg.ESQUEMAS + ['todos'], default='todos')
    args = ap.parse_args()
    esquemas = cfg.ESQUEMAS_A_CORRER if args.esquema == 'todos' else [args.esquema]
    if not cfg.REDES_FEATURES:
        sys.exit('cfg.REDES_FEATURES esta vacio: el experimento %s no tiene redes sobre features (es de v10)'
                 % cfg.EXPERIMENTO)

    t0 = time.time()
    repro.iniciar_log('13_redes_features_cv')
    ent.preparar_experimento(log)
    repro.escribir_entorno(cfg.OUT_REPRO_EXP)
    cnn.configurar_determinismo()
    d = ent.cargar_datos()
    log('datos: %d ventanas, %d features (%s...) | redes %s | CPU, hilos de torch por defecto: %d | semillas %s'
        % (len(d.y), d.F.shape[1], d.cols_inv[0], cfg.REDES_FEATURES['modelos'], torch.get_num_threads(),
           cfg.SEMILLAS_CNN))

    salidas = []
    for nombre in cfg.REDES_FEATURES['modelos']:
        red = redes.entrada_features(d, nombre)
        for esquema in esquemas:
            for k, (tr, te) in enumerate(val.cargar_folds(esquema)):
                redes.correr_fold(d, red, esquema, k, tr, te)
            salidas += ent.agregar_resultados(nombre, esquema, log)

    repro.escribir_manifiesto('src/13_redes_features_cv.py', salidas, time.time() - t0,
                              notas=['esquemas: %s' % esquemas, 'semillas: %s' % cfg.SEMILLAS_CNN,
                                     'redes: %s' % cfg.REDES_FEATURES['modelos']],
                              carpeta=cfg.OUT_REPRO_EXP)
    log('listo (%.1f min)' % ((time.time() - t0) / 60))


if __name__ == '__main__':
    main()
