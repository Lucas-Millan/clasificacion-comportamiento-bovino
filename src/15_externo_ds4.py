"""
Fase 7 - Test externo con el dataset 4 (Japanese Black, KX122 a 25 Hz). Script aparte: NO modifica v1-v10
ni experimentos.csv ni config.py. Ds4 es SOLO test: nunca se entrena ni se mezcla con Ds1.
bitácora: "Validacion externa con el dataset 4 — especificacion" (2026-09-22), "Informe en LaTeX y
verificacion de Ds4 para el test externo" y "Test externo con Ds4: revision de la preparacion y decisiones
antes de entrenar" (2026-10-19).

Modelo: configuracion de v5 (5 s, 50/25, CNN 'mag_din_cal'; SVM con 20 inv_ + cal_ang_media + cal_ang_sd).
El script carga src/config.py como si EXPERIMENTO fuera 'v5' (sin editar el archivo) y lo escribe todo en:
    resultados/outputs/externo/ds4/        (preparacion, resultados, log, entorno, manifiesto)
    resultados/models/externo/v5/          (modelos entrenados con las 10 vacas de Ds1)

Uso:
    python src/15_externo_ds4.py --preparar                  # Ds4 -> ventanas + verificaciones (no entrena)
    python src/15_externo_ds4.py --entrenar --evaluar        # LA CORRIDA DE LA NOCHE (entrena y evalua)
    python src/15_externo_ds4.py --evaluar                   # solo evaluar con los modelos ya guardados
    python src/15_externo_ds4.py --humo --caja <carpeta> --entrenar --evaluar   # prueba de humo (ver abajo)
--entrenar se puede cortar y volver a correr: saltea lo que ya tiene modelo guardado (mismo criterio que
06/07: meta.json con la misma huella de configuracion).

--preparar (Data sets 4/cow1..cow6.csv: TimeStamp_UNIX ms, AccX/Y/Z en g, Label; vacio = BLN):
    1. ordenar por tiempo; quitar marcas no crecientes   2. cortar segmentos donde el salto sea > 1 s
    3. por segmento: interpolar a una grilla de 25 Hz y resample_poly(x, 2, 5, padtype='line') -> 10 Hz
    4. g -> m/s2   5. etiqueta por muestra a 10 Hz = vecino mas cercano; ventanas 50/25 sobre TODAS las
    muestras (etiqueta solo si las 50 coinciden, si no 'MIXTA')   6. MOV->Walking, GRZ->Grazing, RES y
    RUS->Standing, REL->Resting; el resto se excluye   7. cal_ang: referencia por vaca (criterio R2) con todas
    las ventanas de la vaca; canales y features con el mismo codigo que Ds1
    Dos variantes de entrada: sin_correccion (principal) y con_correccion_escala (analisis adicional): los 3
    ejes de cada vaca de Ds4 se multiplican por k_vaca = mediana(|a|) de Ds1 / mediana(|a|) a 10 Hz de esa
    vaca (todas sus muestras), antes de canales y features; cal_ang no cambia (se verifica).

--entrenar: SVM (grilla de 20, CV interna StratifiedGroupKFold(4) por vaca sobre las 10 vacas, ajuste final con
    las 10) y CNN-1D con el protocolo de v8 (grilla lr x batch en 4 grupos por vaca, epocas = promedio
    redondeado, reentreno con las 10; semillas 11, 6 y 27).
--evaluar: metricas en Ds4, por vaca y total, en las dos variantes. CNN: media +- desvio entre semillas.
    Principal (3 clases): se sacan de y_true las ventanas de Resting; si el modelo predice Resting en otras
    ventanas, cuenta como error. Ademas: clases presentes (4), binario activa (Walking + Grazing) / quieta
    (Standing + Resting) y la tabla de las ventanas de Resting.
--humo: prueba de punta a punta con submuestra chica, grilla reducida y 2 epocas; exige --caja y escribe SOLO ahi.
"""
import argparse
import json
import os
import re
import sys
import time
import types
import warnings

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

# ---- configuracion de v5 sin tocar config.py ------------------------------------------------------
SRC = os.path.dirname(os.path.abspath(__file__))
EXP_BASE = 'v5'


def _cargar_config(exp):
    src = open(os.path.join(SRC, 'config.py'), encoding='utf-8').read()
    src = re.sub(r"^EXPERIMENTO = '.*'$", "EXPERIMENTO = %r" % exp, src, flags=re.M)
    m = types.ModuleType('config')
    m.__file__ = os.path.join(SRC, 'config.py')
    exec(compile(src, 'config.py', 'exec'), m.__dict__)
    sys.modules['config'] = m
    return m


cfg = _cargar_config(EXP_BASE)
sys.path.insert(0, SRC)

import cnn                                       # noqa: E402  (despues de fijar config)
import entrenamiento as ent                      # noqa: E402
import repro                                     # noqa: E402
import svm                                       # noqa: E402
import validacion as val                         # noqa: E402
from repro import log                            # noqa: E402

# rutas: se fijan en _fijar_salidas() (la prueba de humo las manda a una carpeta aparte)
OUT_EXTERNO = os.path.join(cfg.OUT, 'externo', 'ds4')
DIR_MODELOS_EXTERNO = os.path.join(cfg.BASE, 'resultados', 'models', 'externo', EXP_BASE)
RUTA_PREPARADO_REAL = os.path.join(OUT_EXTERNO, 'ds4_preparado.npz')      # entrada de --evaluar (solo lectura)

DIR_DS4 = os.path.join(cfg.BASE, 'Data sets 4')
VACAS_DS4 = ['cow%d' % i for i in range(1, 7)]
G_A_MS2 = 9.80665
SALTO_CORTE_MS = 1000.0
SALTO_CHICO_MS = 60.0
UMBRAL_G = 2.0
PADTYPE = 'line'                                 # relleno de los bordes de resample_poly (decision del 2026-10-19)
MAPEO = {'MOV': 'Walking', 'GRZ': 'Grazing', 'RES': 'Standing', 'RUS': 'Standing', 'REL': 'Resting'}
CLASES = cfg.CLASES
CLASES_3 = ['Grazing', 'Standing', 'Walking']
ACTIVAS = ('Walking', 'Grazing')
W, S = cfg.VENTANA_MUESTRAS, cfg.PASO_MUESTRAS
BORDE = 10
VARIANTES = ['sin_correccion', 'con_correccion_escala']          # la primera es la principal
CONTEOS_ESPERADOS = {'Grazing': 202, 'Resting': 7, 'Standing': 2678, 'Walking': 455}    # corrida con relleno cero
README = {'RES': [35814, 47059, 20501, 15735, 11025, 19996], 'RUS': [1620, 25930, 11156, 14523, 0, 0],
          'MOV': [6376, 8437, 7532, 17248, 4846, 5760], 'GRZ': [2416, 2199, 0, 2707, 2442, 7849],
          'REL': [0, 360, 0, 404, 0, 0], 'BLN': [151249, 82599, 88431, 111744, 61544, 45128],
          'ETC': [105917, 103084, 129297, 62064, 53922, 100571]}


def _fijar_salidas(caja=None):
    global OUT_EXTERNO, DIR_MODELOS_EXTERNO
    if caja:
        OUT_EXTERNO = os.path.join(os.path.abspath(caja), 'outputs')
        DIR_MODELOS_EXTERNO = os.path.join(os.path.abspath(caja), 'models')
    cfg.OUT_RESULTADOS = OUT_EXTERNO                 # cargar_datos() escribe aca cal_referencia_vacas.json
    cfg.DIR_MODELOS = DIR_MODELOS_EXTERNO            # nada de esto toca models/v5 ni resultados/v5
    cfg.OUT_LOGS = os.path.join(OUT_EXTERNO, 'logs')
    cfg.OUT_REPRO_EXP = os.path.join(OUT_EXTERNO, 'reproducibilidad')
    os.makedirs(OUT_EXTERNO, exist_ok=True)           # la carpeta de modelos se crea al entrenar


# =============================================================================== PREPARACION ==
def leer_vaca(nombre):
    """Lee cowN.csv. Devuelve (t_ms ordenado y estrictamente creciente, acc_g (n,3), etiqueta (n,), info)."""
    df = pd.read_csv(os.path.join(DIR_DS4, nombre + '.csv'))
    df['Label'] = df['Label'].fillna('BLN').replace('', 'BLN')
    t0 = df.TimeStamp_UNIX.to_numpy()
    info = {'filas': int(len(df)), 'no_crecientes_orden_original': int((np.diff(t0) <= 0).sum()),
            'muestras_acc_nan': int(df[['AccX', 'AccY', 'AccZ']].isna().sum().sum())}
    ds = df.sort_values('TimeStamp_UNIX', kind='stable')
    t = ds.TimeStamp_UNIX.to_numpy()
    mantener = np.concatenate([[True], np.diff(t) > 0])                # quita marcas no crecientes (iguales tras ordenar)
    info['marcas_repetidas_quitadas'] = int((~mantener).sum())
    ds = ds[mantener]
    return (ds.TimeStamp_UNIX.to_numpy().astype(np.float64), ds[['AccX', 'AccY', 'AccZ']].to_numpy(dtype=np.float64),
            ds.Label.to_numpy().astype(str), info)


def segmentos(t):
    cortes = np.where(np.diff(t) > SALTO_CORTE_MS)[0] + 1
    return list(zip(np.concatenate([[0], cortes]), np.concatenate([cortes, [len(t)]])))


def remuestrear_segmento(t, acc_g, etiq, padtype=PADTYPE):
    """Segmento continuo -> 10 Hz: interpolacion lineal a una grilla uniforme de 25 Hz y
    resample_poly(x, 2, 5, padtype). Etiqueta por muestra = la de la muestra original mas cercana en el tiempo.
    Devuelve (t10_ms, acc_m_s2 (n10,3), etiqueta (n10,), x25_g (n25,3))."""
    n25 = int(np.floor((t[-1] - t[0]) / 40.0)) + 1
    tg = t[0] + 40.0 * np.arange(n25)
    x25 = np.stack([np.interp(tg, t, acc_g[:, j]) for j in range(3)], axis=1)
    x10 = resample_poly(x25, 2, 5, axis=0, padtype=padtype) * G_A_MS2
    t10 = t[0] + 100.0 * np.arange(len(x10))
    i = np.clip(np.searchsorted(t, t10), 1, len(t) - 1)
    cerca = np.where(np.abs(t10 - t[i - 1]) <= np.abs(t[i] - t10), i - 1, i)
    return t10, x10, etiq[cerca], x25


def ventanear_segmento(x10, etiq10, n_borde):
    n = len(x10)
    if n < W:
        return None
    k = (n - W) // S + 1
    ini = np.arange(k) * S
    X = np.empty((k, 4, W), dtype=np.float32)
    et, borde = [], []
    for j, i0 in enumerate(ini):
        a = x10[i0:i0 + W]
        X[j, :3] = a.T
        X[j, 3] = np.sqrt((a ** 2).sum(axis=1))
        u = np.unique(etiq10[i0:i0 + W])
        et.append(u[0] if len(u) == 1 else 'MIXTA')
        borde.append(i0 < n_borde or i0 + W > n - n_borde)
    return X, np.array(et), ini, np.array(borde)


def _features_y_canales(X, vaca):
    """Features (20 inv_ + extras de v5) y canales de la CNN, con el mismo codigo que Ds1. La referencia de
    cal_ang es por vaca (R2) con TODAS las ventanas de la vaca. Devuelve (F, cols, Xin, referencia, info_ref)."""
    ventanear = svm._ventanear()
    f_inv = []
    for w in X:
        ax, ay, az = (w[i].astype(np.float64) for i in range(3))
        f, _ = ventanear.features_inv(ax, ay, az, np.array([ax.mean(), ay.mean(), az.mean()]))
        f_inv.append([f[c] for c in ventanear.COLS_INV])
    F_inv = np.array(f_inv)
    f_dom = F_inv[:, ventanear.COLS_INV.index('inv_esp_f_dom')]
    vedba = F_inv[:, ventanear.COLS_INV.index('inv_vedba_media')]
    media_est = X[:, :3, :].astype(np.float64).mean(axis=-1)
    referencia, info_ref = ent.calcular_referencia_vacas(vaca, f_dom, vedba, media_est, log=lambda *a: None)
    ref_por_ventana = np.stack([referencia[v] for v in vaca])
    Xin = ent.construir_entrada(X, ref_por_ventana)                       # (N, 3, W): mag, din, cal_ang
    extra = ent._features_extra_batch(Xin, cfg.SVM_FEATURES_EXTRA)
    F = np.concatenate([F_inv, np.stack([extra[c] for c in cfg.SVM_FEATURES_EXTRA], axis=1)], axis=1)
    cols = list(ventanear.COLS_INV) + list(cfg.SVM_FEATURES_EXTRA)
    assert F.shape[1] == 22 and Xin.shape[1:] == (3, W), (F.shape, Xin.shape)
    return F, cols, Xin, referencia, info_ref


def mediana_mag_ds1():
    d = pd.read_csv(cfg.ENTRADAS['datos_limpios'], usecols=['ax', 'ay', 'az'])
    return float(np.median(np.sqrt((d.to_numpy() ** 2).sum(axis=1)))), int(len(d))


def preparar():
    os.makedirs(OUT_EXTERNO, exist_ok=True)
    ver = {'config': {'experimento_base': EXP_BASE, 'huella_config_v5': cfg.huella_config(), 'ventana': W,
                      'paso': S, 'padtype': PADTYPE, 'canales_cnn': cfg.CNN['entrada'],
                      'features_extra_svm': cfg.SVM_FEATURES_EXTRA}}
    filas_tiempo, filas_max, filas_lectura, filas_borde = [], [], [], []
    Xs, et_crudas, vacas, segm, ini_v, bordes, t_ini = [], [], [], [], [], [], []
    mags_10hz = {}                                   # vaca -> |a| de TODAS las muestras a 10 Hz (m/s2)

    for nombre in VACAS_DS4:
        t, acc_g, etiq, info = leer_vaca(nombre)
        crudas = pd.read_csv(os.path.join(DIR_DS4, nombre + '.csv'), usecols=['Label'])['Label'].fillna('BLN')
        cuenta = crudas.value_counts().to_dict()
        v = int(nombre[3:]) - 1
        for et_, lst in README.items():
            filas_lectura.append({'vaca': nombre, 'etiqueta': et_, 'csv': int(cuenta.get(et_, 0)), 'readme': lst[v],
                                  'coincide': int(cuenta.get(et_, 0)) == lst[v]})
        mx = np.abs(acc_g).max(axis=0)
        sobre = (np.abs(acc_g) > UMBRAL_G)
        filas_max.append({'vaca': nombre, 'max_abs_X_g': mx[0], 'max_abs_Y_g': mx[1], 'max_abs_Z_g': mx[2],
                          'veces_que_aparece_el_max_X_Y_Z': '/'.join(str(int((np.abs(acc_g[:, j]) == mx[j]).sum())) for j in range(3)),
                          'muestras_con_algun_eje_sobre_2g': int(sobre.any(axis=1).sum()),
                          'sobre_2g_X': int(sobre[:, 0].sum()), 'sobre_2g_Y': int(sobre[:, 1].sum()),
                          'sobre_2g_Z': int(sobre[:, 2].sum()), 'muestras': int(len(acc_g)),
                          'media_X_g': acc_g[:, 0].mean(), 'media_Y_g': acc_g[:, 1].mean(), 'media_Z_g': acc_g[:, 2].mean()})
        segs = segmentos(t)
        dt = np.diff(t)
        dentro = np.concatenate([np.diff(t[a:b]) for a, b in segs])
        filas_tiempo.append({
            'vaca': nombre, 'filas': info['filas'], 'no_crecientes_orden_original': info['no_crecientes_orden_original'],
            'marcas_repetidas_quitadas_tras_ordenar': info['marcas_repetidas_quitadas'], 'muestras_tras_limpiar': int(len(t)),
            'segmentos_cortes_mayores_1s': len(segs), 'salto_max_s': float(dt.max() / 1000.0),
            'dt_mediana_ms': float(np.median(dentro)), 'dt_p1_ms': float(np.percentile(dentro, 1)),
            'dt_p99_ms': float(np.percentile(dentro, 99)),
            'saltos_mayores_60ms_dentro_de_segmentos': int((dentro > SALTO_CHICO_MS).sum()),
            'salto_chico_max_ms': float(dentro.max())})
        mags_vaca = []
        for k, (a, b) in enumerate(segs):
            if b - a < 2:
                continue
            t10, x10, e10, x25 = remuestrear_segmento(t[a:b], acc_g[a:b], etiq[a:b])
            mags_vaca.append(np.sqrt((x10 ** 2).sum(axis=1)))
            r = ventanear_segmento(x10, e10, BORDE)
            if r is None:
                continue
            X, et, ini, borde = r
            Xs.append(X); et_crudas.append(et); vacas.append(np.full(len(X), nombre)); segm.append(np.full(len(X), k))
            ini_v.append(ini); bordes.append(borde); t_ini.append(t10[ini])
            # diagnostico del borde: la salida a 10 Hz contra la senal de 25 Hz en los mismos instantes (muestras pares
            # de 10 Hz = muestras enteras de 25 Hz) y contra el relleno con ceros que se usaba antes
            m10 = np.sqrt((x10 ** 2).sum(axis=1))
            j = np.arange(0, len(x10), 2)
            j = j[(5 * j // 2) < len(x25)]
            m25 = np.sqrt(((x25[5 * j // 2] * G_A_MS2) ** 2).sum(axis=1))
            dif = np.abs(m10[j] - m25)
            es_borde = (j < BORDE) | (j >= len(x10) - BORDE)
            _, x10_c, _, _ = remuestrear_segmento(t[a:b], acc_g[a:b], etiq[a:b], padtype='constant')
            dif_cero = np.abs(np.sqrt((x10_c ** 2).sum(axis=1)) - m10)
            filas_borde.append({'vaca': nombre, 'segmento': k, 'muestras10hz': len(x10),
                                'dif_vs_25hz_borde_m_s2': float(dif[es_borde].mean()) if es_borde.any() else np.nan,
                                'dif_vs_25hz_interior_m_s2': float(dif[~es_borde].mean()) if (~es_borde).any() else np.nan,
                                'dif_relleno_cero_vs_line_borde_m_s2': float(np.r_[dif_cero[:BORDE], dif_cero[-BORDE:]].mean())})
        mags_10hz[nombre] = np.concatenate(mags_vaca)

    X = np.concatenate(Xs)
    et_cruda = np.concatenate(et_crudas)
    vaca = np.concatenate(vacas)
    segm = np.concatenate(segm); ini_v = np.concatenate(ini_v); borde = np.concatenate(bordes); t_ini = np.concatenate(t_ini)
    clase = np.array([MAPEO.get(e, 'excluida') for e in et_cruda])
    log('Ventanas generadas: %d (%d con etiqueta uniforme, %d mixtas)'
        % (len(X), int((et_cruda != 'MIXTA').sum()), int((et_cruda == 'MIXTA').sum())))

    # ---- escala: k_vaca ----------------------------------------------------------------------------------
    med_ds1, n_ds1 = mediana_mag_ds1()
    k_vaca = {v: med_ds1 / float(np.median(mags_10hz[v])) for v in VACAS_DS4}
    log('\nEscala del sensor: mediana |a| de Ds1 (10 vacas, %d muestras) = %.4f m/s2' % (n_ds1, med_ds1))
    Xk = X.copy()
    for v in VACAS_DS4:
        m = vaca == v
        Xk[m, :4] = (X[m, :4].astype(np.float64) * k_vaca[v]).astype(np.float32)   # los 3 ejes y |a| (|a| escala igual)

    # ---- features y canales, las dos variantes ------------------------------------------------------------
    F, cols, Xin, referencia, info_ref = _features_y_canales(X, vaca)
    Fk, cols_k, Xin_k, referencia_k, _ = _features_y_canales(Xk, vaca)
    assert cols == cols_k
    dif_ref = max(float(np.abs(referencia[v] - referencia_k[v]).max()) for v in VACAS_DS4)
    dif_cal = float(np.abs(Xin[:, 2] - Xin_k[:, 2]).max())
    log('cal_ang: diferencia maxima de la referencia entre variantes %.2e; del canal cal_ang %.2e grados' % (dif_ref, dif_cal))
    # la direccion no cambia al multiplicar los ejes por una constante; lo unico que mueve algo es el redondeo a float32,
    # que puede voltear la seleccion R2 de alguna ventana (VeDBA pegada a la mediana, bins espectrales casi empatados)
    assert dif_ref < 5e-3 and dif_cal < 0.5, 'cal_ang cambio con la correccion de escala (mas que el ruido de redondeo)'
    n_nan = int(sum(np.isnan(a).sum() for a in (F, Fk, Xin, Xin_k)))
    log('NaN en features/canales: %d' % n_nan)

    np.savez(os.path.join(OUT_EXTERNO, 'ds4_preparado.npz'), X=X, Xin=Xin, F=F, Xk=Xk, Xin_k=Xin_k, F_k=Fk,
             cols=np.array(cols), vaca=vaca, etiqueta_cruda=et_cruda, clase=clase, segmento=segm, idx_inicio=ini_v,
             t_inicio_ms=t_ini, borde=borde, k_vaca=json.dumps(k_vaca),
             referencia_vacas=json.dumps({v: referencia[v].tolist() for v in referencia}))
    meta = pd.DataFrame({'ventana_id': np.arange(len(X)), 'vaca': vaca, 'segmento': segm, 'idx_inicio': ini_v,
                         't_inicio_unix_ms': t_ini.astype(np.int64), 'etiqueta_cruda': et_cruda, 'clase': clase,
                         'toca_borde_del_segmento': borde})
    pd.concat([meta, pd.DataFrame(F, columns=cols)], axis=1).to_csv(os.path.join(OUT_EXTERNO, 'ds4_ventanas.csv'), index=False)

    # ---- verificaciones -------------------------------------------------------------------------------------
    ln = '=' * 110
    log('\n' + ln); log('VERIFICACIONES DE Ds4 (relleno %r)' % PADTYPE); log(ln)
    t_tiempo = pd.DataFrame(filas_tiempo)
    log('\n1. Tiempos (por vaca):'); log(t_tiempo.round(2).to_string(index=False))
    t_lect = pd.DataFrame(filas_lectura)
    log('\n2. Lectura vs ReadMe: %d de %d conteos por etiqueta coinciden' % (int(t_lect.coincide.sum()), len(t_lect)))
    t_max = pd.DataFrame(filas_max)
    log('\n3. Maximo por eje y muestras sobre 2 g (datos originales):'); log(t_max.round(3).to_string(index=False))
    et_tab = pd.crosstab(et_cruda, vaca)
    log('\n4a. Ventanas por etiqueta cruda y vaca:'); log(et_tab.to_string())
    ev = pd.crosstab(clase, vaca, margins=True, margins_name='total').reindex(CLASES + ['excluida', 'total']).fillna(0).astype(int)
    log('\n4b. Ventanas por clase del test y vaca ("excluida" = etiqueta fuera del mapeo o MIXTA):'); log(ev.to_string())
    test = clase != 'excluida'
    cuenta_ahora = {c: int((clase == c).sum()) for c in CLASES}
    iguales = cuenta_ahora == CONTEOS_ESPERADOS
    log('   Conteos por clase: %s -> %s los de la corrida anterior (relleno cero) %s'
        % (cuenta_ahora, 'IGUALES a' if iguales else 'CAMBIARON respecto de', CONTEOS_ESPERADOS))
    log('   Ventanas de test: %d de %d | vacas sin Resting: %s'
        % (int(test.sum()), len(X), [v for v in VACAS_DS4 if ev.loc['Resting', v] == 0]))
    t_ref = pd.DataFrame([{'vaca': v, 'criterio': info_ref[v]['criterio'], 'ventanas_usadas': info_ref[v]['n_ventanas'],
                           'ventanas_de_la_vaca': int((vaca == v).sum()), 'ref_x': referencia[v][0],
                           'ref_y': referencia[v][1], 'ref_z': referencia[v][2]} for v in VACAS_DS4])
    log('\n5. Referencia de orientacion por vaca (R2):'); log(t_ref.round(3).to_string(index=False))
    t_borde = pd.DataFrame(filas_borde)
    log('\n6. Borde del remuestreo con relleno %r (primeras y ultimas %d muestras de cada segmento):' % (PADTYPE, BORDE))
    log('   |a| a 10 Hz contra la senal de 25 Hz en los mismos instantes: borde %.4f m/s2, interior %.4f m/s2'
        % (t_borde.dif_vs_25hz_borde_m_s2.mean(), t_borde.dif_vs_25hz_interior_m_s2.mean()))
    log('   Diferencia del relleno cero contra %r en el borde: %.3f m/s2 (la que se evita)'
        % (PADTYPE, t_borde.dif_relleno_cero_vs_line_borde_m_s2.mean()))
    log('   Ventanas de test que tocan esos bordes: %d' % int((test & borde).sum()))

    filas_esc = []
    for c in CLASES:
        m = clase == c
        if m.any():
            filas_esc.append({'clase': c, 'ventanas': int(m.sum()), 'mag_media_sin_correccion': float(X[m][:, 3].mean()),
                              'mag_media_con_correccion': float(Xk[m][:, 3].mean())})
    t_esc_cl = pd.DataFrame(filas_esc)
    t_k = pd.DataFrame([{'vaca': v, 'k_vaca': k_vaca[v], 'mediana_mag_ds4_10hz': float(np.median(mags_10hz[v])),
                         'mediana_mag_ds1': med_ds1, 'muestras_10hz': int(len(mags_10hz[v]))} for v in VACAS_DS4])
    log('\n7. Escala del sensor (k_vaca = mediana |a| Ds1 / mediana |a| de la vaca en Ds4):'); log(t_k.round(4).to_string(index=False))
    log('   |a| media por clase de test, antes y despues de la correccion (m/s2):'); log(t_esc_cl.round(3).to_string(index=False))

    for nombre_, tab, idx in [('tiempos', t_tiempo, False), ('lectura_vs_readme', t_lect, False), ('maximos', t_max, False),
                              ('referencia', t_ref, False), ('borde_remuestreo', t_borde, False), ('escala_k_vaca', t_k, False),
                              ('escala_mag_por_clase', t_esc_cl, False)]:
        tab.to_csv(os.path.join(OUT_EXTERNO, 'verificacion_%s.csv' % nombre_), index=idx)
    et_tab.to_csv(os.path.join(OUT_EXTERNO, 'verificacion_ventanas_por_etiqueta.csv'))
    ev.to_csv(os.path.join(OUT_EXTERNO, 'verificacion_ventanas_por_clase.csv'))
    ver.update({'n_ventanas': int(len(X)), 'n_ventanas_test': int(test.sum()), 'nan': n_nan, 'conteos_por_clase': cuenta_ahora,
                'conteos_iguales_a_la_corrida_anterior': bool(iguales), 'k_vaca': k_vaca, 'mediana_mag_ds1': med_ds1,
                'dif_referencia_entre_variantes': dif_ref, 'dif_cal_ang_entre_variantes': dif_cal})
    with open(os.path.join(OUT_EXTERNO, 'verificacion_ds4.json'), 'w', encoding='utf-8') as f:
        json.dump(ver, f, indent=2)
    log('\nGuardado en %s' % repro._rel(OUT_EXTERNO))


# ================================================================================ ENTRENAMIENTO ==
def _subsegmentar_ds1(d, cada):
    """Solo para la prueba de humo: una de cada 'cada' ventanas de Ds1 (se queda con las 10 vacas)."""
    idx = np.arange(0, len(d.y), cada)
    for a in ('X', 'Xin', 'F', 'y', 'g', 'y_idx', 'referencia_por_ventana'):
        v = getattr(d, a)
        setattr(d, a, v[idx] if v is not None else None)
    d.G = None
    return d


def entrenar(humo=False):
    cnn.configurar_determinismo()
    d = ent.cargar_datos(log=log)                          # Ds1 con la configuracion de v5 (10 vacas)
    if humo:
        d = _subsegmentar_ds1(d, 10)
    todas = np.arange(len(d.y))
    log('Ds1: %d ventanas, %d vacas %s | entrada CNN %r %s | SVM: %d features | huella v5 %s'
        % (len(d.y), len(set(d.g)), ent.vacas(d.g, todas), cfg.CNN['entrada'], d.Xin.shape, d.F.shape[1],
           cfg.huella_config()[:12]))
    for c in CLASES:
        log('   %-9s %d ventanas' % (c, int((d.y == c).sum())))

    # ---- SVM: grilla + CV interna por vaca sobre las 10 vacas, ajuste final con las 10 ----------------
    carpeta = os.path.join(DIR_MODELOS_EXTERNO, 'svm')
    os.makedirs(carpeta, exist_ok=True)
    if ent.hecha(carpeta):
        log('[svm] ya entrenado, se saltea')
    else:
        n_comb = sum(int(np.prod([len(v) for v in b.values()])) for b in cfg.SVM_GRID)
        log('[svm] busqueda de hiperparametros (%d combinaciones, validacion interna k=%d por vaca)...' % (n_comb, cfg.K_INTERNO))
        params, cv, t_b = svm.buscar_hiperparametros(d.F, d.y, d.g)
        log('[svm] mejores hiperparametros %s | busqueda %.1f s' % (params, t_b))
        pipe, t_f = svm.ajustar_final(d.F, d.y, params)
        info = svm.exportar(pipe, carpeta, d.F[:32], d.cols_inv)
        cv.to_csv(os.path.join(carpeta, 'grid_cv_results.csv'), index=False)
        svc = pipe.named_steps['svc']
        ent.guardar_meta(carpeta, {
            'modelo': 'svm', 'entrenado_con': 'Ds1, 10 vacas', 'vacas_train': ent.vacas(d.g, todas),
            'n_ventanas_train': int(len(d.y)), 'features': list(d.cols_inv), 'hiperparametros': params,
            't_busqueda_s': round(t_b, 3), 't_ajuste_final_s': round(t_f, 3),
            'n_vectores_soporte': int(svc.n_support_.sum()), **info})
        log('[svm] guardado en %s | ajuste final %.1f s | %d vectores de soporte'
            % (repro._rel(carpeta), t_f, int(svc.n_support_.sum())))

    # ---- CNN: protocolo de v8 sobre las 10 vacas, semillas 11, 6 y 27 ---------------------------------------
    for s in cfg.SEMILLAS_CNN:
        carpeta = os.path.join(DIR_MODELOS_EXTERNO, 'cnn', 'seed_%02d' % s)
        os.makedirs(carpeta, exist_ok=True)
        etq = '[cnn seed %d]' % s
        if ent.hecha(carpeta):
            log('%s ya entrenada, se saltea' % etq)
            continue
        n_c = len(cfg.CNN['grilla_lr']) * len(cfg.CNN['grilla_batch'])
        log('%s validacion cruzada interna (%d combinaciones x %d grupos por vaca) y reentreno con las 10 vacas...'
            % (etq, n_c, cfg.K_INTERNO))
        r = cnn.seleccionar_y_reentrenar(d.Xin, d.y_idx, d.g, s, cnn.norma_canal, cnn.normalizar, cnn.CNN1D,
                                         log=log, etiqueta=etq)
        el = r['elegida']
        Xn = cnn.normalizar(d.Xin[:32], r['media'], r['desvio'])
        info = cnn.exportar(r['model'], carpeta, r['media'], r['desvio'], Xn)
        r['tabla'].to_csv(os.path.join(carpeta, 'grilla_interna.csv'), index=False)
        pd.DataFrame(r['hist']).to_csv(os.path.join(carpeta, 'historial.csv'), index=False)
        ent.guardar_meta(carpeta, {
            'modelo': 'cnn', 'entrenado_con': 'Ds1, 10 vacas', 'semilla': s, 'protocolo': 'cv_interna',
            'vacas_train': ent.vacas(d.g, todas), 'n_ventanas_train': int(len(d.y)),
            'hiperparametros': {'lr': el['lr'], 'batch': el['batch'], 'epocas': el['epocas']},
            'ba_cv_interna': el['ba_cv_interna'], 'epocas_por_grupo': el['epocas_por_grupo'],
            'grilla_resumen': r['resumen'].to_dict('records'),
            't_busqueda_s': round(r['t_busqueda'], 3), 't_ajuste_final_s': round(r['t_reentreno'], 3),
            'n_parametros': cnn.n_parametros(r['model']), **info})
        log('%s guardada en %s | busqueda %.0f s + reentreno %.0f s | lr %g batch %d epocas %d'
            % (etq, repro._rel(carpeta), r['t_busqueda'], r['t_reentreno'], el['lr'], el['batch'], el['epocas']))


# ================================================================================== EVALUACION ==
def _metricas(y_true, y_pred, scores):
    """BA, F1-macro, MCC y matriz de confusion (4x4, filas reales / columnas predichas, orden de CLASES) con
    validacion.calcular_metricas (solo las clases presentes en y_true)."""
    if len(y_true) == 0:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = val.calcular_metricas(y_true, y_pred, scores)
    return {'BA': m['balanced_accuracy'], 'F1m': m['f1_macro'], 'MCC': m['mcc'],
            'cm': np.array(m['matriz_confusion'], dtype=float), 'clases_presentes': ' '.join(m['clases_presentes'])}


def _metricas_binario(y_true, y_pred):
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, matthews_corrcoef
    if len(y_true) == 0:
        return None
    bt = np.where(np.isin(y_true, ACTIVAS), 'activa', 'quieta')
    bp = np.where(np.isin(y_pred, ACTIVAS), 'activa', 'quieta')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return {'BA': balanced_accuracy_score(bt, bp), 'F1m': f1_score(bt, bp, average='macro', labels=['activa', 'quieta']),
                'MCC': matthews_corrcoef(bt, bp),
                'cm': confusion_matrix(bt, bp, labels=['activa', 'quieta']).astype(float),
                'clases_presentes': ' '.join(sorted(set(bt)))}


def _agregar(lista):
    """Lista de dicts de metricas (una por semilla o una sola) -> media y desvio entre semillas."""
    out = {'n_semillas': len(lista), 'clases_presentes': lista[0]['clases_presentes']}
    for k in ('BA', 'F1m', 'MCC'):
        v = np.array([x[k] for x in lista], dtype=float)
        out[k] = float(v.mean())
        out[k + '_sd'] = float(v.std(ddof=1)) if len(v) > 1 else np.nan
    out['cm'] = np.mean([x['cm'] for x in lista], axis=0)
    return out


def _predicciones(prep, humo=False):
    """{modelo: {variante: [(clase_predicha (n,), scores (n,4)), ...]}} para las ventanas de test de Ds4. 'svm' tiene
    una entrada por variante; 'cnn' una por semilla."""
    import joblib
    import torch
    test = prep['clase'] != 'excluida'
    if humo:
        sel = np.where(test)[0][::10]
        test = np.zeros(len(test), dtype=bool)
        test[sel] = True
    pipe = joblib.load(os.path.join(DIR_MODELOS_EXTERNO, 'svm', 'pipeline.joblib'))
    assert list(pipe.named_steps['svc'].classes_) == CLASES
    pred = {'svm': {}, 'cnn': {}}
    claves = {'sin_correccion': ('Xin', 'F'), 'con_correccion_escala': ('Xin_k', 'F_k')}
    for var, (kx, kf) in claves.items():
        F = prep[kf][test]
        sc = pipe.decision_function(F)
        pred['svm'][var] = [(pipe.predict(F), sc)]
        pred['cnn'][var] = []
        for s in cfg.SEMILLAS_CNN:
            carpeta = os.path.join(DIR_MODELOS_EXTERNO, 'cnn', 'seed_%02d' % s)
            if not os.path.exists(os.path.join(carpeta, 'meta.json')):
                continue
            model = cnn.CNN1D()
            model.load_state_dict(torch.load(os.path.join(carpeta, 'modelo.pt'), map_location='cpu', weights_only=True))
            model.eval()
            norm = np.load(os.path.join(carpeta, 'norm.npz'))
            Xn = cnn.normalizar(prep[kx][test], norm['media'], norm['desvio'])
            scores = cnn.predecir(model, Xn)
            pred['cnn'][var].append((np.array(CLASES)[scores.argmax(1)], scores))
    return pred, test


def evaluar(humo=False):
    ruta = RUTA_PREPARADO_REAL
    if not os.path.exists(ruta):
        sys.exit('Falta %s: correr antes  python src/15_externo_ds4.py --preparar' % repro._rel(ruta))
    prep = dict(np.load(ruta, allow_pickle=False))
    for k in ('vaca', 'etiqueta_cruda', 'clase', 'cols'):
        prep[k] = prep[k].astype(str)
    carpeta_svm = os.path.join(DIR_MODELOS_EXTERNO, 'svm')
    if not os.path.exists(os.path.join(carpeta_svm, 'meta.json')):
        sys.exit('Falta el modelo SVM en %s: correr antes  --entrenar' % repro._rel(carpeta_svm))
    pred, test = _predicciones(prep, humo)
    n_cnn = {v: len(pred['cnn'][v]) for v in VARIANTES}
    if not all(n_cnn.values()):
        log('AVISO: no hay ninguna CNN entrenada todavia; se evalua solo la SVM')
    log('Evaluacion en Ds4: %d ventanas de test | semillas de la CNN encontradas: %s' % (int(test.sum()), n_cnn['sin_correccion']))

    y_true = prep['clase'][test]
    vaca = prep['vaca'][test]
    ids = np.where(test)[0]
    grupos = [(v, vaca == v) for v in VACAS_DS4] + [('total', np.ones(len(vaca), dtype=bool))]
    modelos = [(m, n) for m, n in (('svm', 'SVM'), ('cnn', 'CNN-1D'))]

    tablas = {k: [] for k in ('principal', 'presentes', 'binario')}
    matrices = []
    for var in VARIANTES:
        for m, nombre in modelos:
            corridas = pred[m][var]
            if not corridas:
                continue
            for gname, msk in grupos:
                for tabla, fn in (('principal', 'p3'), ('presentes', 'p4'), ('binario', 'bin')):
                    res = []
                    for yp, sc in corridas:
                        yt, yq, ss = y_true[msk], yp[msk], sc[msk]
                        if fn == 'p3':                                   # se sacan de y_true las ventanas de Resting
                            k = yt != 'Resting'
                            r = _metricas(yt[k], yq[k], ss[k])
                        elif fn == 'p4':
                            r = _metricas(yt, yq, ss)
                        else:
                            r = _metricas_binario(yt, yq)
                        if r is not None:
                            res.append(r)
                    if not res:
                        continue
                    a = _agregar(res)
                    fila = {'variante': var, 'modelo': nombre, 'vaca': gname,
                            'ventanas': int((msk & (y_true != 'Resting')).sum()) if fn == 'p3' else int(msk.sum()),
                            **{k: a[k] for k in ('BA', 'BA_sd', 'F1m', 'F1m_sd', 'MCC', 'MCC_sd')},
                            'semillas': a['n_semillas'], 'clases_presentes': a['clases_presentes']}
                    tablas[tabla].append(fila)
                    if gname == 'total':
                        cm = a['cm'][[CLASES.index(c) for c in CLASES_3]] if fn == 'p3' else a['cm']
                        filas_n = CLASES_3 if fn == 'p3' else (['activa', 'quieta'] if fn == 'bin' else CLASES)
                        cols_n = CLASES if fn != 'bin' else ['activa', 'quieta']
                        for i, rn in enumerate(filas_n):
                            matrices.append({'variante': var, 'modelo': nombre, 'conjunto': tabla, 'real': rn,
                                             **{'pred_' + cn: float(cm[i, j]) for j, cn in enumerate(cols_n)}})
    # ---- Resting: las ventanas una por una --------------------------------------------------------------------
    filas_r = []
    for i in np.where(y_true == 'Resting')[0]:
        for var in VARIANTES:
            fila = {'variante': var, 'vaca': vaca[i], 'ventana_id': int(ids[i]), 'svm': pred['svm'][var][0][0][i]}
            for j, (yp, _) in enumerate(pred['cnn'][var]):
                fila['cnn_seed_%d' % cfg.SEMILLAS_CNN[j]] = yp[i]
            filas_r.append(fila)
    # ---- escala y modelos elegidos ----------------------------------------------------------------------------------
    t_k = pd.read_csv(os.path.join(os.path.dirname(RUTA_PREPARADO_REAL), 'verificacion_escala_k_vaca.csv'))
    t_ec = pd.read_csv(os.path.join(os.path.dirname(RUTA_PREPARADO_REAL), 'verificacion_escala_mag_por_clase.csv'))
    elegidos = []
    with open(os.path.join(carpeta_svm, 'meta.json'), encoding='utf-8') as f:
        ms = json.load(f)
    elegidos.append({'modelo': 'SVM', 'semilla': '', 'hiperparametros': json.dumps(ms['hiperparametros']),
                     'epocas': '', 'ba_cv_interna': '', 't_busqueda_s': ms['t_busqueda_s'], 't_ajuste_final_s': ms['t_ajuste_final_s']})
    for s in cfg.SEMILLAS_CNN:
        rm = os.path.join(DIR_MODELOS_EXTERNO, 'cnn', 'seed_%02d' % s, 'meta.json')
        if os.path.exists(rm):
            with open(rm, encoding='utf-8') as f:
                mc = json.load(f)
            h = mc['hiperparametros']
            elegidos.append({'modelo': 'CNN-1D', 'semilla': s, 'hiperparametros': 'lr %g, batch %d' % (h['lr'], h['batch']),
                             'epocas': h['epocas'], 'ba_cv_interna': mc['ba_cv_interna'],
                             't_busqueda_s': mc['t_busqueda_s'], 't_ajuste_final_s': mc['t_ajuste_final_s']})

    # ---- guardado: CSV por tabla + Excel resumen -------------------------------------------------------------------
    salidas = []
    dfs = {'Principal 3 clases': pd.DataFrame(tablas['principal']), 'Clases presentes (4)': pd.DataFrame(tablas['presentes']),
           'Binario activa-quieta': pd.DataFrame(tablas['binario']), 'Ventanas de Resting': pd.DataFrame(filas_r),
           'Matrices (total)': pd.DataFrame(matrices), 'Escala': t_k, 'Escala |a| por clase': t_ec,
           'Modelos elegidos': pd.DataFrame(elegidos)}
    nombres_csv = {'Principal 3 clases': 'metricas_principal_3clases', 'Clases presentes (4)': 'metricas_clases_presentes_4',
                   'Binario activa-quieta': 'metricas_binario', 'Ventanas de Resting': 'ventanas_resting',
                   'Matrices (total)': 'matrices_confusion_total', 'Escala': 'escala_k_vaca',
                   'Escala |a| por clase': 'escala_mag_por_clase', 'Modelos elegidos': 'modelos_elegidos'}
    for hoja, df in dfs.items():
        r = os.path.join(OUT_EXTERNO, 'resultados_%s.csv' % nombres_csv[hoja])
        df.to_csv(r, index=False)
        salidas.append(r)
    ruta_xlsx = os.path.join(OUT_EXTERNO, 'resumen_externo_ds4.xlsx')
    with pd.ExcelWriter(ruta_xlsx, engine='openpyxl') as w:
        for hoja, df in dfs.items():
            df = df.copy()
            for c in df.columns:
                if df[c].dtype.kind == 'f':
                    df[c] = df[c].round(3)
            df.to_excel(w, sheet_name=hoja[:31], index=False)
            ws = w.sheets[hoja[:31]]
            for j, c in enumerate(df.columns, start=1):
                ws.column_dimensions[ws.cell(1, j).column_letter].width = max(12, min(40, len(str(c)) + 4))
            ws.freeze_panes = 'A2'
    salidas.append(ruta_xlsx)

    ln = '=' * 100
    log('\n' + ln); log('RESULTADOS EN Ds4 (3 clases: Walking, Grazing, Standing; CNN = media ± desvio entre %d semillas)' % max(n_cnn.values())); log(ln)
    p = dfs['Principal 3 clases']
    for var in VARIANTES:
        log('\n%s:' % var)
        for _, r in p[(p.variante == var) & (p.vaca == 'total')].iterrows():
            sd = lambda k: (' ± %.3f' % r[k + '_sd']) if r[k + '_sd'] == r[k + '_sd'] else ''
            log('  %-7s total (%d ventanas): BA %.3f%s | F1-macro %.3f%s | MCC %.3f%s'
                % (r.modelo, r.ventanas, r.BA, sd('BA'), r.F1m, sd('F1m'), r.MCC, sd('MCC')))
    log('\nGuardado en %s: resumen_externo_ds4.xlsx y %d CSV' % (repro._rel(OUT_EXTERNO), len(dfs)))
    return salidas


# ======================================================================================== main ==
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preparar', action='store_true')
    ap.add_argument('--entrenar', action='store_true')
    ap.add_argument('--evaluar', action='store_true')
    ap.add_argument('--humo', action='store_true', help='prueba de humo: submuestra chica, grilla reducida, 2 epocas (exige --caja)')
    ap.add_argument('--caja', help='carpeta donde escribir TODO (modelos y resultados) en vez de resultados/')
    a = ap.parse_args()
    if not (a.preparar or a.entrenar or a.evaluar):
        ap.error('indicar --preparar, --entrenar y/o --evaluar')
    if a.humo and not a.caja:
        ap.error('--humo exige --caja <carpeta de pruebas>: no escribe nada en resultados/')
    if a.humo:                                       # grilla reducida, 2 epocas, pocas ventanas (antes de todo lo demas)
        cfg.SVM_GRID = [{'kernel': ['linear'], 'C': [1]}, {'kernel': ['rbf'], 'C': [1], 'gamma': [0.1]}]
        cfg.CNN['grilla_lr'] = [0.01]
        cfg.CNN['grilla_batch'] = [128]
        cfg.CNN['epocas_max'] = 2
        cfg.SEMILLAS_CNN = [11, 6]
    _fijar_salidas(a.caja)

    t0 = time.time()
    repro.iniciar_log('15_externo_ds4')
    log('Test externo Ds4 | configuracion de %s | huella %s | salidas: %s | modelos: %s%s'
        % (EXP_BASE, cfg.huella_config()[:12], repro._rel(OUT_EXTERNO), repro._rel(DIR_MODELOS_EXTERNO),
           ' | PRUEBA DE HUMO' if a.humo else ''))
    salidas = []
    if a.preparar:
        preparar()
    if a.entrenar or a.evaluar:
        repro.escribir_entorno(cfg.OUT_REPRO_EXP)
    if a.entrenar:
        entrenar(a.humo)
    if a.evaluar:
        salidas += evaluar(a.humo)
    if a.entrenar or a.evaluar:
        repro.escribir_manifiesto('src/15_externo_ds4.py', salidas, time.time() - t0,
                                  notas=['etapas: %s' % [k for k in ('preparar', 'entrenar', 'evaluar') if getattr(a, k)],
                                         'semillas CNN: %s' % cfg.SEMILLAS_CNN, 'experimento base: %s' % EXP_BASE],
                                  carpeta=cfg.OUT_REPRO_EXP)
    log('listo (%.1f min)' % ((time.time() - t0) / 60))


if __name__ == '__main__':
    main()
