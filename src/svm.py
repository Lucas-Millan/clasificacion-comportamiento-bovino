"""
Fase 6 - SVM (modulo importable). Features del bloque invariante (inv_, 20) mas las que agregue
cfg.SVM_FEATURES_EXTRA (v5: cal_ang_media/cal_ang_sd, 2 mas); ver entrenamiento.cargar_datos().

Pipeline = StandardScaler + SVC(class_weight='balanced'). El escalador queda dentro
del Pipeline, asi que se reajusta en cada fold de la busqueda y en el ajuste final.
Hiperparametros: grid de config.SVM_GRID (RBF y lineal) con validacion interna agrupada
por vaca (StratifiedGroupKFold k=4 sobre las vacas de train), metrica de seleccion
balanced accuracy. Puntajes para el AUC: decision_function (SIN probability=True).
"""
import importlib.util
import os
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import config as cfg
import entrenamiento as ent


def construir_pipeline():
    return Pipeline([
        ('scaler', StandardScaler()),
        ('svc', SVC(class_weight=cfg.SVM_CLASS_WEIGHT, decision_function_shape='ovr',
                    random_state=cfg.SEED)),
    ])


def buscar_hiperparametros(F, y, g):
    """Grid con validacion interna agrupada por vaca sobre (F, y, g) = ventanas de train.
    Devuelve (mejores_params, cv_results_df, segundos)."""
    splits = ent.split_interno(y, g)
    grid = [{'svc__' + k: v for k, v in bloque.items()} for bloque in cfg.SVM_GRID]
    gs = GridSearchCV(construir_pipeline(), grid, scoring=cfg.SVM_METRICA_SELECCION,
                      cv=splits, n_jobs=cfg.SVM_GRID_N_JOBS, refit=False, error_score=np.nan)
    t0 = time.perf_counter()
    gs.fit(F, y)
    seg = time.perf_counter() - t0
    res = pd.DataFrame(gs.cv_results_)
    mejor = int(res.loc[res.rank_test_score == 1].index[0])      # desempata por orden del grid
    params = {k.replace('svc__', ''): v for k, v in res.loc[mejor, 'params'].items()}
    cols = ['params', 'mean_test_score', 'std_test_score', 'rank_test_score', 'mean_fit_time']
    return params, res[cols], seg


def ajustar_final(F, y, params):
    """Ajuste final del Pipeline con los mejores hiperparametros. Devuelve (pipe, segundos)."""
    pipe = construir_pipeline().set_params(**{'svc__' + k: v for k, v in params.items()})
    t0 = time.perf_counter()
    pipe.fit(F, y)
    seg = time.perf_counter() - t0
    assert list(pipe.named_steps['svc'].classes_) == cfg.CLASES
    return pipe, seg


# ------------------------------------------------------------------ export --
def exportar(pipe, carpeta, F_verif, cols):
    """Guarda el modelo en 3 formatos: joblib (nativo), ONNX (portable) y .npz con los
    parametros crudos. Devuelve un dict con tamanos y la verificacion del ONNX; un fallo de
    exportacion se registra (no aborta un fold que tardo minutos en entrenarse)."""
    info = {}
    # sklearn 1.9 avisa (FutureWarning) por atributos de probability=True al serializar; no aplican aca
    warnings.filterwarnings('ignore', category=FutureWarning, module='sklearn')
    ruta_j = os.path.join(carpeta, 'pipeline.joblib')
    joblib.dump(pipe, ruta_j, compress=3)
    info['tamano_kb_nativo'] = ent.kb(ruta_j)

    sc, svc = pipe.named_steps['scaler'], pipe.named_steps['svc']
    crudos = dict(support_vectors=svc.support_vectors_, dual_coef=svc.dual_coef_,
                  intercept=svc.intercept_, n_support=svc.n_support_,
                  classes=np.array(svc.classes_), kernel=np.array(svc.kernel),
                  C=np.array(svc.C), gamma=np.array(svc._gamma), degree=np.array(svc.degree),
                  coef0=np.array(svc.coef0),
                  scaler_mean=sc.mean_, scaler_scale=sc.scale_,
                  features=np.array(cols))
    if svc.kernel == 'linear':
        crudos['coef'] = svc.coef_
    ruta_n = os.path.join(carpeta, 'svm_params.npz')
    np.savez(ruta_n, **crudos)
    info['tamano_kb_npz'] = ent.kb(ruta_n)

    ruta_o = os.path.join(carpeta, 'pipeline.onnx')
    try:
        from skl2onnx import convert_sklearn
        from skl2onnx.common.data_types import FloatTensorType
        import onnxruntime as ort
        onx = convert_sklearn(pipe, initial_types=[('entrada', FloatTensorType([None, F_verif.shape[1]]))],
                              options={id(svc): {'zipmap': False}})
        with open(ruta_o, 'wb') as f:
            f.write(onx.SerializeToString())
        info['tamano_kb_onnx'] = ent.kb(ruta_o)
        sess = ort.InferenceSession(ruta_o, providers=['CPUExecutionProvider'])
        salida = sess.run(None, {'entrada': F_verif.astype(np.float32)})[0]
        info['onnx_concordancia_etiquetas'] = float(np.mean(np.asarray(salida).astype(str) == pipe.predict(F_verif)))
    except Exception as e:                                    # noqa: BLE001
        info['onnx_error'] = '%s: %s' % (type(e).__name__, e)
    return info


# --------------------------------------------------- inferencia desde crudo --
_VENTANEAR = None


def _ventanear():
    """Reusa las funciones de features de 04_ventanear.py (una sola implementacion)."""
    global _VENTANEAR
    if _VENTANEAR is None:
        ruta = os.path.join(cfg.BASE, 'src', '04_ventanear.py')
        spec = importlib.util.spec_from_file_location('ventanear', ruta)
        _VENTANEAR = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_VENTANEAR)
    return _VENTANEAR


def features_desde_crudo(w, cols, referencia=None, g=None):
    """(4,T) float32 [ax,ay,az,|a|] -> vector con las features 'cols'. Las 20 inv_ salen del mismo
    codigo que la Fase 2; cualquier columna extra (p. ej. 'cal_ang_media'/'cal_ang_sd', v5;
    'gir_*', v6) se calcula desde entrenamiento.construir_entrada()/features_extra_desde_entrada()
    — requiere 'referencia' (vector (3,) de la vaca de esta ventana, desde v5) y/o 'g' (giroscopio
    crudo (3,T) de esta ventana, desde v6; ver calcular_referencia_vacas)."""
    ax, ay, az = (w[i].astype(np.float64) for i in range(3))
    media = np.array([ax.mean(), ay.mean(), az.mean()])
    f, _ = _ventanear().features_inv(ax, ay, az, media)
    faltan = [c for c in cols if c not in f]
    if faltan:
        assert referencia is not None, 'faltan columnas %s y no se paso referencia' % faltan
        Xin = ent.construir_entrada(w, referencia, g)
        f.update(ent.features_extra_desde_entrada(Xin, faltan))
    return np.fromiter((f[c] for c in cols), dtype=float, count=len(cols))


def medir_inferencia(pipe, X, F, idx, cols, referencia=None, G=None, serie=False):
    """Tiempo por ventana del camino completo desde la senal cruda: features + escalado +
    predict. Toma TIMING_VENTANAS ventanas equiespaciadas de 'idx', TIMING_REPS repeticiones
    cada una. 'referencia': None, o array (N,3) con la referencia de la vaca de CADA ventana de
    X (columnas 'cal_*', desde v5). 'G': None, o array (N,3,T) con el giroscopio crudo de CADA
    ventana de X (columnas 'gir_*', desde v6). 'serie' (v10, SVM_ENTRADA == 'serie_cruda'): la
    entrada de la SVM es la ventana cruda aplanada, asi que no hay features que calcular y F es la
    matriz aplanada. Devuelve (mediana_ms, p95_ms, max_dif_relativa_features_vs_fase2)."""
    n = min(cfg.TIMING_VENTANAS, len(idx))
    muestra = idx[np.linspace(0, len(idx) - 1, n).astype(int)]

    def calc(i):
        if serie:
            return ent.construir_entrada(X[i]).reshape(-1).astype(np.float64)
        ref = referencia[i] if referencia is not None else None
        g = G[i] if G is not None else None
        return features_desde_crudo(X[i], cols, ref, g)

    for i in muestra[:20]:                                    # calentamiento
        pipe.predict(calc(i)[None, :])
    por_ventana, dif = [], 0.0
    for i in muestra:
        ts = []
        for _ in range(cfg.TIMING_REPS):
            t0 = time.perf_counter_ns()
            v = calc(i)
            pipe.predict(v[None, :])
            ts.append(time.perf_counter_ns() - t0)
        por_ventana.append(np.median(ts) / 1e6)
        ref_f = F[i]
        dif = max(dif, float(np.max(np.abs(v - ref_f) / (np.abs(ref_f) + 1e-9))))
    return float(np.median(por_ventana)), float(np.percentile(por_ventana, 95)), dif
