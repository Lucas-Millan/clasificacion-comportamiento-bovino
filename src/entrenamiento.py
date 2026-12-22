"""
Fase 6 - utilidades comunes a los scripts de entrenamiento (modulo importable).

Carga de datos, split interno agrupado por vaca, guardado de predicciones y
metricas por fold, y agregacion de resultados por modelo y esquema.

Estructura de guardado (por experimento x esquema x modelo x fold [x semilla]):
    models/<EXPERIMENTO>/svm/<esquema>/fold_XX/   models/<EXPERIMENTO>/cnn/<esquema>/fold_XX/seed_YY/
        meta.json      hiperparametros, semilla, vacas, tiempos, tamanos, hilos, experimento y
                       huella de la configuracion
        metricas.json  metricas del test del fold (con matrices de confusion)
        pred.csv       ventana_id, y_real, y_pred, score_<clase> (por ventana)
    meta.json se escribe al final: si existe, el fold se da por hecho y se saltea al retomar.
"""
import contextlib
import datetime
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

import config as cfg
import validacion as val
from repro import _rel


# ------------------------------------------------------------------- datos --
NOMBRES_CANALES = {'ejes_crudos': ['ax', 'ay', 'az', 'mag'], 'mag_din': ['mag', 'din'],
                   'mag_din_cal': ['mag', 'din', 'cal_ang'],
                   'mag_din_cal_gir': ['mag', 'din', 'cal_ang', 'gir_din']}
_REQUIERE_REFERENCIA = ('mag_din_cal', 'mag_din_cal_gir')     # necesitan la referencia por vaca (v5+)
_REQUIERE_GIROSCOPIO = ('mag_din_cal_gir',)                   # necesitan el giroscopio crudo (v6+)


def _angulo_muestra_a_muestra(ejes, referencia):
    """ejes: (...,3,T) crudos [ax,ay,az]. referencia: (...,3) unitaria (mismas dims de batch que
    ejes, sin el eje de canal ni el de tiempo). Devuelve (...,T) en grados: angulo entre a(t) y
    la referencia, muestra a muestra (a(t) se normaliza antes de comparar; la referencia ya es
    unitaria)."""
    norma = np.linalg.norm(ejes, axis=-2, keepdims=True)
    unit = ejes / np.clip(norma, 1e-9, None)
    ref = referencia[..., :, None]                     # (...,3,1): broadcast contra el tiempo
    cos = np.clip((unit * ref).sum(axis=-2), -1.0, 1.0)
    return np.degrees(np.arccos(cos))


def _magnitud_dinamica(v):
    """v: (...,3,T) crudos. Devuelve (...,T) = ||v(t) - media de la ventana||, muestra a
    muestra (la media es por eje, sobre las T muestras). Es la misma operacion para acelerometro
    (din, VeDBA) y giroscopio (gir_din): se factoriza para no duplicar el calculo."""
    return np.sqrt(((v - v.mean(axis=-1, keepdims=True)) ** 2).sum(axis=-2))


def construir_entrada(X, referencia=None, G=None):
    """Entrada de la CNN a partir de las ventanas crudas de acelerometro (..., 4, T) =
    [ax, ay, az, |a|] y, si hace falta, de giroscopio 'G' (..., 3, T) = [gx, gy, gz].
    'ejes_crudos' (v1): devuelve X tal cual (no se calcula nada).
    'mag_din' (v2-v4): (..., 2, T) con mag = ||a|| y din = ||a - media de la ventana|| muestra a
    muestra (la media es por eje, sobre las T muestras; din es la VeDBA instantanea, la misma
    senal de la que salen las features inv_vedba_* de la Fase 2).
    'mag_din_cal' (v5): mag_din + un tercer canal 'cal_ang' = angulo muestra a muestra entre a(t)
    y 'referencia' (vector unitario (...,3) por ventana, constante por vaca — ver
    calcular_referencia_vacas). Requiere 'referencia'.
    'mag_din_cal_gir' (v6): mag_din_cal + un cuarto canal 'gir_din' = ||w(t) - media de la
    ventana|| del giroscopio crudo. Requiere 'referencia' y 'G'.
    Se calcula desde los ejes crudos, en float64, y se guarda en float32. Sirve igual para un
    lote (N, 4, T) que para una sola ventana (4, T): es la MISMA funcion la que arma los datos
    de entrenamiento y la que corre dentro del tiempo de inferencia."""
    modo = cfg.CNN['entrada']
    if modo == 'ejes_crudos':
        return X
    if modo in ('mag_din', 'mag_din_cal', 'mag_din_cal_gir'):
        a = X[..., :3, :].astype(np.float64)
        mag = np.sqrt((a ** 2).sum(axis=-2))
        din = _magnitud_dinamica(a)
        canales = [mag, din]
        if modo in _REQUIERE_REFERENCIA:
            assert referencia is not None, "CNN['entrada'] == %r necesita 'referencia'" % modo
            canales.append(_angulo_muestra_a_muestra(a, np.asarray(referencia, dtype=np.float64)))
        if modo in _REQUIERE_GIROSCOPIO:
            assert G is not None, "CNN['entrada'] == %r necesita 'G' (giroscopio crudo)" % modo
            canales.append(_magnitud_dinamica(G.astype(np.float64)))
        return np.stack(canales, axis=-2).astype(np.float32)
    raise ValueError('cfg.CNN["entrada"] desconocida: %r' % modo)


# ---- features extra de la SVM (cal_ang_*, gir_*): estadisticos de un canal ya construido ----
_MAPA_EXTRA = {
    'cal_ang_media': ('cal_ang', 'media'), 'cal_ang_sd': ('cal_ang', 'sd'),
    'gir_media': ('gir_din', 'media'), 'gir_sd': ('gir_din', 'sd'),
    'gir_p75': ('gir_din', 'p75'), 'gir_max': ('gir_din', 'max'),
    'gir_pot_05a15': ('gir_din', 'pot_05a15'),
}


def _potencia_relativa_banda(serie, banda):
    """serie: (...,T). Potencia relativa de 'serie' centrada, en la banda (lo,hi) Hz, excluyendo
    el bin DC — mismo metodo que las bandas inv_esp_p_* de la Fase 2 (04_ventanear.features_inv).
    Sirve para una serie sola (T,) o para un lote (N,T)."""
    dt = 1.0 / cfg.F_MUESTREO_HZ
    c = serie - serie.mean(axis=-1, keepdims=True)
    espectro = np.abs(np.fft.rfft(c, axis=-1)) ** 2
    freqs = np.fft.rfftfreq(serie.shape[-1], d=dt)
    util = freqs > 0
    pot = espectro[..., util]
    lo, hi = banda
    m = (freqs[util] >= lo) & (freqs[util] < hi)
    total = pot.sum(axis=-1)
    banda_pot = pot[..., m].sum(axis=-1)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(total > 0, banda_pot / total, 0.0)


def _calcular_stat(serie, stat):
    """serie: (...,T). 'stat' en {'media','sd','p75','max','pot_05a15'}. Funciona para una
    ventana (T,) o para un lote (N,T): mismo codigo en carga y en inferencia."""
    if stat == 'media':
        return serie.mean(axis=-1)
    if stat == 'sd':
        return serie.std(axis=-1)
    if stat == 'p75':
        return np.percentile(serie, 75, axis=-1)
    if stat == 'max':
        return serie.max(axis=-1)
    if stat == 'pot_05a15':
        return _potencia_relativa_banda(serie, cfg.GIR_BANDA_POT_HZ)
    raise ValueError('estadistico desconocido: %r' % stat)


def features_extra_desde_entrada(Xin_ventana, cols_extra):
    """Xin_ventana: (C,T) ya construida por construir_entrada() para UNA ventana. Devuelve
    {nombre: valor} para cada columna de cols_extra (ver _MAPA_EXTRA), leyendo el canal
    correspondiente de cfg.CNN['entrada']. Es la funcion que corre dentro del tiempo de
    inferencia medido (cnn.medir_inferencia / svm.medir_inferencia)."""
    canales = NOMBRES_CANALES[cfg.CNN['entrada']]
    out = {}
    for c in cols_extra:
        assert c in _MAPA_EXTRA, 'columna extra desconocida: %r' % c
        canal, stat = _MAPA_EXTRA[c]
        assert canal in canales, '%s (canal %s) no esta en los canales de %r' % (c, canal, cfg.CNN['entrada'])
        out[c] = float(_calcular_stat(Xin_ventana[canales.index(canal)], stat))
    return out


def _features_extra_batch(Xin, cols_extra):
    """Igual que features_extra_desde_entrada pero vectorizado sobre las N ventanas de un lote
    (lo que usa cargar_datos() para armar d.F). Mismo mapeo y misma funcion _calcular_stat: el
    resultado tiene que coincidir con calcularlo ventana por ventana (se verifica en la prueba
    de humo)."""
    canales = NOMBRES_CANALES[cfg.CNN['entrada']]
    out = {}
    for c in cols_extra:
        assert c in _MAPA_EXTRA, 'columna extra desconocida: %r' % c
        canal, stat = _MAPA_EXTRA[c]
        assert canal in canales, '%s (canal %s) no esta en los canales de %r' % (c, canal, cfg.CNN['entrada'])
        out[c] = _calcular_stat(Xin[:, canales.index(canal), :], stat)
    return out


# ------------------------------------------------------- calibracion (v5) --
def _mediana_direccion(vectores):
    """vectores: (n,3), direcciones crudas (no necesariamente unitarias). Normaliza cada una,
    toma la mediana componente a componente y renormaliza el resultado a vector unitario.
    No hay una definicion unica de "direccion mediana" en 3D; este criterio es robusto a un
    par de ventanas atipicas sin necesitar un solver iterativo, algo relevante porque la
    seleccion R2 es ruidosa (bitácora, "Orientacion calibrada y giroscopio")."""
    unit = vectores / np.linalg.norm(vectores, axis=1, keepdims=True)
    med = np.median(unit, axis=0)
    norma = np.linalg.norm(med)
    assert norma > 1e-9, 'la mediana de direcciones da un vector nulo (direcciones opuestas entre si)'
    return med / norma


def calcular_referencia_vacas(vaca, f_dom, vedba, media_estatica, log=print):
    """Referencia de orientacion por vaca (v5): ver cfg.CAL_BANDA_HZ / CAL_MIN_VENTANAS.
    vaca, f_dom, vedba: arrays (N,) por ventana (f_dom = inv_esp_f_dom, vedba = inv_vedba_media
    de la Fase 2). media_estatica: (N,3), componente estatica cruda de cada ventana (media de
    ax,ay,az). No usa 'clase' en ningun paso.
    Devuelve (referencia {vaca: vector unitario (3,)}, info {vaca: {'criterio', 'n_ventanas'}})."""
    lo, hi = cfg.CAL_BANDA_HZ
    referencia, info = {}, {}
    for v in sorted(set(vaca)):
        m = (vaca == v)
        fd, ve, es = f_dom[m], vedba[m], media_estatica[m]
        mediana_vedba = np.median(ve)

        sel = (fd >= lo) & (fd < hi) & (ve > mediana_vedba)
        criterio = 'R2'
        if sel.sum() < cfg.CAL_MIN_VENTANAS:
            sel = (fd >= lo) & (fd < hi)
            criterio = 'solo_frecuencia'
        if sel.sum() < cfg.CAL_MIN_VENTANAS:
            sel = fd > 0
            criterio = 'todas_freq_positiva'
        n = int(sel.sum())
        assert n > 0, 'vaca %s: ninguna ventana con frecuencia dominante > 0' % v
        referencia[v] = _mediana_direccion(es[sel])
        info[v] = {'criterio': criterio, 'n_ventanas': n}
    for v in sorted(info):
        log('  vaca %s: criterio %s (%d ventanas)' % (v, info[v]['criterio'], info[v]['n_ventanas']))
    return referencia, info


def _guardar_referencia_calibracion(referencia, info):
    os.makedirs(cfg.OUT_RESULTADOS, exist_ok=True)
    filas = {v: {'criterio': info[v]['criterio'], 'n_ventanas': info[v]['n_ventanas'],
                'referencia_xyz': referencia[v].tolist()} for v in referencia}
    guardar_json(os.path.join(cfg.OUT_RESULTADOS, 'cal_referencia_vacas.json'), filas)


class Datos:
    """Las ventanas del experimento actual, en el orden canonico (ventana_id)."""
    pass


def cargar_datos(log=print):
    feats = pd.read_csv(cfg.ENTRADAS['ventanas_features'], dtype={'vaca': str})
    assert np.array_equal(feats.ventana_id.to_numpy(), np.arange(len(feats)))
    cols_inv = [c for c in feats.columns if c.startswith(cfg.SVM_FEATURES_PREFIJO)]
    assert len(cols_inv) == 20, len(cols_inv)          # solo el bloque invariante

    npz = np.load(cfg.ENTRADAS['ventanas_crudas'], allow_pickle=True)
    d = Datos()
    d.X = npz['X']                                     # (N, 4, T) float32, CRUDO [ax, ay, az, |a|]
    d.G = npz['G'] if 'G' in npz.files else None        # (N, 3, T) float32, CRUDO [gx, gy, gz] (v6)
    d.y = feats.clase.to_numpy().astype(str)
    d.g = feats.vaca.to_numpy().astype(str)
    assert np.array_equal(npz['ventana_id'], feats.ventana_id.to_numpy())
    assert np.array_equal(npz['y'].astype(str), d.y) and np.array_equal(npz['grupos'].astype(str), d.g)
    d.y_idx = np.array([cfg.CLASES.index(c) for c in d.y])

    modo = cfg.CNN['entrada']
    if modo in _REQUIERE_GIROSCOPIO:
        assert d.G is not None, ("CNN['entrada'] == %r necesita el giroscopio crudo en "
                                 "ventanas_crudas.npz (correr 04_ventanear.py con VARIANTE_DATOS "
                                 "= 'accel_gir')" % modo)

    d.referencia_vaca = d.referencia_info = d.referencia_por_ventana = None
    if modo in _REQUIERE_REFERENCIA:
        media_estatica = d.X[:, :3, :].mean(axis=-1)    # (N,3): componente estatica por ventana
        d.referencia_vaca, d.referencia_info = calcular_referencia_vacas(
            d.g, feats['inv_esp_f_dom'].to_numpy(dtype=float),
            feats['inv_vedba_media'].to_numpy(dtype=float), media_estatica, log=log)
        d.referencia_por_ventana = np.stack([d.referencia_vaca[v] for v in d.g], axis=0)
        _guardar_referencia_calibracion(d.referencia_vaca, d.referencia_info)

    d.Xin = construir_entrada(d.X, d.referencia_por_ventana, d.G)   # (N, C, T): lo que ve la CNN
    assert d.Xin.shape[1] == cfg.CNN['canales_entrada'], d.Xin.shape

    d.F = feats[cols_inv].to_numpy(dtype=float)        # (N, 20 [+ SVM_FEATURES_EXTRA])
    d.cols_inv = list(cols_inv)
    if cfg.SVM_FEATURES_EXTRA:
        extra = _features_extra_batch(d.Xin, cfg.SVM_FEATURES_EXTRA)
        d.F = np.concatenate([d.F, np.stack([extra[c] for c in cfg.SVM_FEATURES_EXTRA], axis=1)], axis=1)
        d.cols_inv = d.cols_inv + list(cfg.SVM_FEATURES_EXTRA)   # nombre historico: TODAS las de la SVM

    # Entrada de la SVM: las features (d.F) o, en v10 (SVM_ENTRADA == 'serie_cruda'), la entrada de
    # la CNN aplanada (canales x muestras, canal por canal): 4 x 50 = 200 valores por ventana.
    if cfg.SVM_ENTRADA == 'serie_cruda':
        d.F_svm = d.Xin.reshape(len(d.Xin), -1).astype(np.float64)
        d.cols_svm = ['%s_%02d' % (c, t) for c in NOMBRES_CANALES[cfg.CNN['entrada']]
                      for t in range(d.Xin.shape[2])]
    else:
        d.F_svm, d.cols_svm = d.F, d.cols_inv

    return d


def split_interno(y, g, seed=cfg.SEED):
    """StratifiedGroupKFold(K_INTERNO) sobre las ventanas dadas (que son las de
    train de un fold externo). Devuelve [(train_rel, val_rel)] en posiciones
    RELATIVAS al arreglo recibido. Agrupa por vaca."""
    sg = StratifiedGroupKFold(n_splits=cfg.K_INTERNO, shuffle=True, random_state=seed)
    return list(sg.split(np.zeros(len(y)), y, g))


def vacas(g, idx):
    return sorted(str(v) for v in set(g[idx]))


# ------------------------------------------------------------ experimentos --
# Cada corrida de la Fase 6 pertenece a un experimento (cfg.EXPERIMENTO) y guarda en su meta.json
# la huella de la configuracion con la que se entreno. Retomar solo saltea lo que tiene la MISMA
# huella; si cambio, el script se detiene en vez de mezclar configuraciones.
COLS_EXPERIMENTOS = ['experimento', 'fecha', 'huella_config', 'cambio_respecto_anterior', 'motivo']


def detener(msg, log=print):
    log('ERROR: ' + msg)
    sys.exit(1)


@contextlib.contextmanager
def _lock(ruta, espera=15.0):
    """Exclusion mutua minima para experimentos.csv (06 y 07 pueden arrancar a la vez)."""
    archivo = ruta + '.lock'
    t0 = time.time()
    while True:
        try:
            fd = os.open(archivo, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            if time.time() - t0 > espera:            # lock viejo de una corrida que se cayo
                try:
                    os.remove(archivo)
                except OSError:
                    pass
                t0 = time.time()
            time.sleep(0.1)
    try:
        yield
    finally:
        os.close(fd)
        try:
            os.remove(archivo)
        except OSError:
            pass


def _aplanar(d, pref=''):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_aplanar(v, pref + k + '.'))
        else:
            out[pref + k] = v
    return out


def _diff_config(anterior, actual):
    """Texto con lo que cambio entre dos diccionarios de configuracion (clave por clave,
    por ejemplo 'CNN.epocas_max: 100 -> 60')."""
    a, b = _aplanar(anterior), _aplanar(actual)
    difs = ['%s: %s -> %s' % (k, json.dumps(a.get(k)), json.dumps(b.get(k)))
            for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]
    return '; '.join(difs) if difs else 'sin cambios en la configuracion que afecta al modelo'


def _hay_modelos():
    return bool(glob.glob(os.path.join(cfg.DIR_MODELOS, '**', 'meta.json'), recursive=True))


def registrar_experimento(log=print):
    """Deja constancia del experimento actual en outputs/resultados/experimentos.csv (una fila por
    experimento: nombre, fecha, huella, que cambio respecto del anterior; la columna 'motivo' la
    completan a mano) y su configuracion en <experimento>/config.json.
    Si el experimento ya estaba registrado con OTRA huella: se detiene si ya hay modelos
    entrenados (hay que subir EXPERIMENTO); si todavia no hay ninguno, actualiza la fila."""
    os.makedirs(cfg.OUT_RESULTADOS, exist_ok=True)
    ruta = os.path.join(cfg.OUT_RESULTADOS_RAIZ, 'experimentos.csv')
    actual, huella = cfg.config_huella_dict(), cfg.huella_config()
    ruta_cfg = os.path.join(cfg.OUT_RESULTADOS, 'config.json')

    with _lock(ruta):
        df = (pd.read_csv(ruta, dtype=str, keep_default_na=False)
              if os.path.exists(ruta) else pd.DataFrame(columns=COLS_EXPERIMENTOS))
        mismo = df.experimento == cfg.EXPERIMENTO
        if mismo.any() and df.loc[mismo, 'huella_config'].iloc[0] == huella:
            return
        if mismo.any() and _hay_modelos():
            detener('la configuracion cambio y el experimento %r ya tiene modelos entrenados: '
                    'subi EXPERIMENTO en src/config.py (por ejemplo a un nombre nuevo) para no mezclar '
                    'configuraciones.' % cfg.EXPERIMENTO, log)

        previos = df.loc[~mismo, 'experimento']
        if len(previos) == 0:
            cambio = 'experimento inicial'
        else:
            ruta_prev = os.path.join(cfg.OUT_RESULTADOS_RAIZ, previos.iloc[-1], 'config.json')
            if os.path.exists(ruta_prev):
                with open(ruta_prev, encoding='utf-8') as f:
                    cambio = 'vs %s: %s' % (previos.iloc[-1], _diff_config(json.load(f), json.loads(
                        json.dumps(actual, sort_keys=True))))
            else:
                cambio = 'vs %s: no se pudo comparar (falta su config.json)' % previos.iloc[-1]

        fila = {'experimento': cfg.EXPERIMENTO, 'fecha': datetime.datetime.now().isoformat(timespec='seconds'),
                'huella_config': huella, 'cambio_respecto_anterior': cambio, 'motivo': ''}
        if mismo.any():                                   # config editada antes de entrenar nada
            i = df.index[mismo][0]
            fila['motivo'] = df.at[i, 'motivo']           # se conserva lo que ya se haya escrito a mano
            for c, v in fila.items():
                df.at[i, c] = v
            log('experimento %r: la configuracion cambio antes de entrenar ningun modelo, se actualiza su fila' % cfg.EXPERIMENTO)
        else:
            df = pd.concat([df, pd.DataFrame([fila])], ignore_index=True)
            log('experimento %r registrado (%s)' % (cfg.EXPERIMENTO, cambio))
        df[COLS_EXPERIMENTOS].to_csv(ruta, index=False)
        with open(ruta_cfg, 'w', encoding='utf-8') as f:
            json.dump(json.loads(json.dumps(actual, sort_keys=True)), f, indent=2)


def verificar_experimento(log=print):
    """Recorre los meta.json ya guardados del experimento y se detiene si alguno se entreno con otra
    configuracion. Se llama al arrancar, para no descubrirlo despues de horas de entrenamiento."""
    huella = cfg.huella_config()
    for ruta in sorted(glob.glob(os.path.join(cfg.DIR_MODELOS, '**', 'meta.json'), recursive=True)):
        with open(ruta, encoding='utf-8') as f:
            h = json.load(f).get('huella_config')
        if h != huella:
            detener('la configuracion cambio: subi EXPERIMENTO en src/config.py. %s se entreno con otra '
                    'configuracion (huella %s, ahora %s).' % (_rel(ruta),
                                                              (h or 'ausente')[:12], huella[:12]), log)


def preparar_experimento(log=print):
    """Punto de entrada comun de los scripts de la Fase 6."""
    registrar_experimento(log)
    verificar_experimento(log)
    log('experimento %s | huella de configuracion %s' % (cfg.EXPERIMENTO, cfg.huella_config()[:12]))


def hecha(carpeta):
    """True si la corrida de 'carpeta' ya esta terminada (meta.json) con la configuracion actual.
    Si esta terminada con otra, se detiene (no se saltea ni se sobrescribe)."""
    ruta = os.path.join(carpeta, 'meta.json')
    if not os.path.exists(ruta):
        return False
    with open(ruta, encoding='utf-8') as f:
        h = json.load(f).get('huella_config')
    if h != cfg.huella_config():
        detener('la configuracion cambio: subi EXPERIMENTO en src/config.py (%s se entreno con otra '
                'huella).' % _rel(ruta))
    return True


def guardar_meta(carpeta, meta):
    """Escribe meta.json agregando experimento y huella. Va siempre al final de una corrida:
    su existencia es lo que marca la corrida como hecha."""
    guardar_json(os.path.join(carpeta, 'meta.json'),
                 dict(meta, experimento=cfg.EXPERIMENTO, huella_config=cfg.huella_config()))


# --------------------------------------------------------------- guardado --
def _json_seguro(o):
    """NaN/inf -> None y numpy -> tipos nativos, para que el JSON sea estandar."""
    if isinstance(o, dict):
        return {k: _json_seguro(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_seguro(v) for v in o]
    if isinstance(o, np.ndarray):
        return _json_seguro(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else float(o)
    return o


def guardar_json(ruta, obj):
    with open(ruta, 'w', encoding='utf-8') as f:
        json.dump(_json_seguro(obj), f, indent=2, ensure_ascii=False)


def guardar_pred(ruta, idx, y_real, y_pred, scores):
    df = pd.DataFrame({'ventana_id': idx, 'y_real': y_real, 'y_pred': y_pred})
    for j, c in enumerate(cfg.CLASES):
        df['score_%s' % c] = scores[:, j]
    df.to_csv(ruta, index=False)


def kb(ruta):
    return round(os.path.getsize(ruta) / 1024, 2)


# ------------------------------------------------------------- agregacion --
_COLS_META = ['t_busqueda_s', 't_ajuste_final_s', 't_entrenamiento_s', 'epocas_ejecutadas',
              'mejor_epoca', 'epocas_elegidas', 'ba_cv_interna', 'inferencia_ms_mediana',
              'inferencia_ms_p95', 'n_vectores_soporte', 'n_parametros', 'tamano_kb_nativo',
              'tamano_kb_onnx']


def _leer_corridas(modelo, esquema):
    filas, matrices = [], []
    base = os.path.join(cfg.DIR_MODELOS, modelo, esquema)
    for ruta_m in sorted(glob.glob(os.path.join(base, '**', 'metricas.json'), recursive=True)):
        carpeta = os.path.dirname(ruta_m)
        ruta_meta = os.path.join(carpeta, 'meta.json')
        if not os.path.exists(ruta_meta):       # corrida a medias: se ignora
            continue
        with open(ruta_m, encoding='utf-8') as f:
            met = json.load(f)
        with open(ruta_meta, encoding='utf-8') as f:
            meta = json.load(f)
        fila = {'modelo': modelo, 'esquema': esquema, 'fold': meta['fold'],
                'semilla': meta.get('semilla'), 'vacas_test': ' '.join(meta['vacas_test'])}
        fila.update({k: v for k, v in met['fila'].items()})
        fila.update({k: meta.get(k) for k in _COLS_META if k in meta})
        for k in ('hiperparametros', 'hilos_torch', 'n_jobs_busqueda'):
            if k in meta:
                fila[k] = json.dumps(meta[k]) if isinstance(meta[k], dict) else meta[k]
        filas.append(fila)
        matrices.append(np.array(met['matriz_confusion'], dtype=float))
    return pd.DataFrame(filas), matrices


def agregar_resultados(modelo, esquema, log=print):
    """Junta todos los folds ya entrenados de (modelo, esquema) en outputs/resultados/:
        <modelo>_<esquema>_por_fold.csv        una fila por fold (y semilla)
        <modelo>_<esquema>_resumen.csv         media y desvio entre folds de cada metrica
        <modelo>_<esquema>_confusion_acumulada.json   suma de matrices de confusion
    Para la CNN, primero se promedia sobre semillas dentro de cada fold; 'sd_semillas' es el
    desvio entre semillas del promedio sobre folds (separa varianza de inicializacion de la
    varianza entre vacas). Las metricas por clase de un fold donde la clase esta ausente son
    NaN y no entran en la media ('n_folds' dice con cuantos folds se calculo)."""
    os.makedirs(cfg.OUT_RESULTADOS, exist_ok=True)
    df, matrices = _leer_corridas(modelo, esquema)
    if df.empty:
        log('agregar_resultados: sin corridas terminadas para %s/%s' % (modelo, esquema))
        return []
    pref = '%s_%s' % (modelo, esquema)
    ruta_fold = os.path.join(cfg.OUT_RESULTADOS, pref + '_por_fold.csv')
    df.to_csv(ruta_fold, index=False)

    excluir = {'modelo', 'esquema', 'fold', 'semilla', 'vacas_test', 'clases_presentes',
               'hiperparametros', 'hilos_torch', 'n_jobs_busqueda', 'n_ventanas'}
    num = [c for c in df.columns if c not in excluir and not c.startswith('soporte_')]
    df[num] = df[num].apply(pd.to_numeric, errors='coerce')

    por_fold = df.groupby('fold')[num].mean()          # promedia semillas (SVM: una sola fila)
    res = pd.DataFrame({'media_folds': por_fold.mean(),
                        'sd_folds': por_fold.std(ddof=1),
                        'n_folds': por_fold.count()})
    if df.semilla.notna().any():
        por_semilla = df.groupby('semilla')[num].mean()   # cada semilla: media sobre folds
        res['sd_semillas'] = por_semilla.std(ddof=1)
    res.index.name = 'metrica'
    ruta_res = os.path.join(cfg.OUT_RESULTADOS, pref + '_resumen.csv')
    res.to_csv(ruta_res)

    acum = np.sum(matrices, axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        norm = np.where(acum.sum(1, keepdims=True) > 0, acum / acum.sum(1, keepdims=True), np.nan)
    ruta_cm = os.path.join(cfg.OUT_RESULTADOS, pref + '_confusion_acumulada.json')
    guardar_json(ruta_cm, {'clases': cfg.CLASES, 'filas': 'real', 'columnas': 'predicha',
                           'n_corridas': len(matrices), 'conteos': acum, 'normalizada_por_fila': norm})
    log('resultados agregados: %s (%d corridas)' % (pref, len(df)))
    return [ruta_fold, ruta_res, ruta_cm]
