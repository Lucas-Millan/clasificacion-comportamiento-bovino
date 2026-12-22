"""
Fase 5 - Generacion de folds y estructura de reproducibilidad. NO entrena nada.

Lee 'outputs/ventanas_features.csv' (metadatos: ventana_id, vaca, clase), genera
los folds de los dos esquemas de validacion (StratifiedGroupKFold k=5 y
LeaveOneGroupOut, SEED del proyecto) y los guarda en disco, para que SVM y CNN
lean exactamente los mismos.

Este script opera SIEMPRE sobre 'cfg.ENTRADAS_ORIGINAL' (el ventaneo w50_s25), nunca sobre
'cfg.ENTRADAS' (que cambia con el tamano de ventana del EXPERIMENTO activo, ver config.py).
No se vuelve a correr para el barrido de ventana (v3, v4, ...): otro tamano de ventana cambia
la proporcion de clases y correr StratifiedGroupKFold de nuevo repartiria otras vacas. Los
folds de esos tamanos se derivan del canonico copiando el reparto vaca->fold: ver
'validacion.folds_por_vaca' y '04_ventanear.py'.

Salidas:
    outputs/folds/folds.csv           ventana_id, vaca, clase, fold_sgkf5, fold_logo
    outputs/folds/folds_resumen.csv   por esquema y fold: vacas de test, ventanas por clase
    outputs/reproducibilidad/entorno.json, manifiesto_05_folds.json
    requirements.txt
"""
import os
import sys
import time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as cfg
import repro
import validacion as val

pd.set_option('display.width', 220)
pd.set_option('display.max_columns', 40)


def resumen_folds(df, folds):
    filas = []
    for esquema, lista in folds.items():
        for k, te in enumerate(lista):
            test = df.iloc[te]
            train = df.drop(df.index[te])
            f = {'esquema': esquema, 'fold': k,
                 'vacas_test': ' '.join(sorted(test.vaca.unique())),
                 'n_vacas_test': test.vaca.nunique(),
                 'n_test': len(test), 'n_train': len(train)}
            for c in cfg.CLASES:
                f['test_%s' % c] = int((test.clase == c).sum())
            for c in cfg.CLASES:
                f['train_%s' % c] = int((train.clase == c).sum())
            f['clases_en_test'] = int(test.clase.nunique())
            f['clases_en_train'] = int(train.clase.nunique())
            filas.append(f)
    return pd.DataFrame(filas)


def main():
    t0 = time.time()
    df = pd.read_csv(cfg.ENTRADAS_ORIGINAL['ventanas_features'],
                     usecols=['ventana_id', 'vaca', 'clase'], dtype={'vaca': str})
    n = len(df)
    assert np.array_equal(df.ventana_id.to_numpy(), np.arange(n)), 'ventana_id no correlativo'
    print('Ventanas: %d | vacas: %d | clases: %s' % (n, df.vaca.nunique(), sorted(df.clase.unique())))
    assert sorted(df.clase.unique()) == cfg.CLASES

    # el .npz debe estar alineado con el CSV (mismo N y mismo orden de ventanas)
    npz = np.load(cfg.ENTRADAS_ORIGINAL['ventanas_crudas'], allow_pickle=True)
    assert npz['X'].shape == (n, 4, 50), npz['X'].shape    # crudo: ax, ay, az, |a| -- ventaneo original, siempre 50
    assert np.array_equal(npz['ventana_id'], df.ventana_id.to_numpy())
    assert np.array_equal(npz['grupos'].astype(str), df.vaca.to_numpy())
    assert np.array_equal(npz['y'].astype(str), df.clase.to_numpy())

    folds = val.generar_folds(df.clase.to_numpy(), df.vaca.to_numpy())
    asign = val.asignacion_por_ventana(n, folds)

    # ---- determinismo: regenerar con la misma semilla da lo mismo -------------
    folds2 = val.generar_folds(df.clase.to_numpy(), df.vaca.to_numpy())
    for e in folds:
        assert all(np.array_equal(a, b) for a, b in zip(folds[e], folds2[e])), e

    # ---- guardar ---------------------------------------------------------------
    os.makedirs(cfg.OUT_FOLDS, exist_ok=True)
    salida = df.copy()
    for e in cfg.ESQUEMAS:
        salida['fold_%s' % e] = asign[e]
    ruta_folds = os.path.join(cfg.OUT_FOLDS, 'folds.csv')
    salida.to_csv(ruta_folds, index=False)

    res = resumen_folds(df, folds)
    ruta_res = os.path.join(cfg.OUT_FOLDS, 'folds_resumen.csv')
    res.to_csv(ruta_res, index=False)

    # ---- releer desde disco con el cargador que usara la Fase 6 y comparar -----
    for e in cfg.ESQUEMAS:
        leidos = val.cargar_folds(e)
        assert len(leidos) == len(folds[e])
        for (tr, te), te_orig in zip(leidos, folds[e]):
            assert np.array_equal(te, te_orig)
            assert len(tr) + len(te) == n and len(np.intersect1d(tr, te)) == 0

    # ---- verificaciones --------------------------------------------------------
    ln = '=' * 110
    print('\n' + ln); print('VERIFICACIONES'); print(ln)
    for e in cfg.ESQUEMAS:
        a = asign[e]
        assert (a >= 0).all(), 'ventana sin fold en %s' % e
        vacas_por_fold = {k: set(df.vaca[a == k]) for k in range(a.max() + 1)}
        # cada vaca cae en exactamente un fold de test
        cuenta = df.groupby('vaca').apply(lambda g: g.index.map(lambda i: a[i]).nunique(),
                                          include_groups=False)
        assert (cuenta == 1).all(), 'vaca partida entre folds en %s' % e
        # ninguna vaca en train y test del mismo fold
        for k, vs in vacas_por_fold.items():
            assert not (vs & set(df.vaca[a != k])), 'fuga de vaca en %s fold %d' % (e, k)
        print('%-6s: %d folds | cada ventana en test exactamente 1 vez | ninguna vaca partida '
              '| ninguna vaca en train y test a la vez' % (e, a.max() + 1))
    print('Determinismo: regenerar con SEED=%d da folds identicos.' % cfg.SEED)
    print('Relectura desde disco (val.cargar_folds) coincide con los folds generados.')
    print('.npz alineado con el CSV: mismo N, ventana_id, vaca y clase fila a fila.')

    # ---- tablas ------------------------------------------------------------------
    for e in cfg.ESQUEMAS:
        print('\n' + ln); print('ESQUEMA %s - ventanas por clase en el TEST de cada fold' % e); print(ln)
        sub = res[res.esquema == e]
        cols = ['fold', 'vacas_test', 'n_test'] + ['test_%s' % c for c in cfg.CLASES] + ['clases_en_test']
        print(sub[cols].to_string(index=False))
        print('\nTRAIN de cada fold (ventanas por clase):')
        cols = ['fold', 'n_train'] + ['train_%s' % c for c in cfg.CLASES] + ['clases_en_train']
        print(sub[cols].to_string(index=False))

    # ---- reproducibilidad ----------------------------------------------------------
    ent = repro.escribir_entorno(entradas=cfg.ENTRADAS_ORIGINAL)
    print('\n' + ln); print('REPRODUCIBILIDAD'); print(ln)
    print('Python %s | %s' % (ent['python'], ent['python_ejecutable']))
    print('Paquetes:', ent['paquetes'])
    print('Hardware:', ent['hardware'])
    for nom, v in ent['entradas'].items():
        print('SHA-256 %-18s %s' % (nom, v['sha256']))

    man = repro.escribir_manifiesto(
        'src/05_folds.py', [ruta_folds, ruta_res], time.time() - t0,
        notas=['no entrena ningun modelo', 'folds: StratifiedGroupKFold k=%d + LeaveOneGroupOut, SEED=%d'
               % (cfg.K_EXTERNO, cfg.SEED)], entradas=cfg.ENTRADAS_ORIGINAL)
    print('\nGuardado: %s\n          %s\n          %s\n          %s' %
          (ruta_folds, ruta_res, os.path.join(cfg.OUT_REPRO, 'entorno.json'), man))
    print(ln)


if __name__ == '__main__':
    main()
