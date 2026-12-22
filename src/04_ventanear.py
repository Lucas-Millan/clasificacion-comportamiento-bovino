"""
Fase 2 - Ventaneo y features (parametrizado: Post-v2, barrido de tamano de ventana).

Lee 'datos_limpios.csv' (391 archivos, 267.811 muestras, 4 clases) y produce,
en el MISMO orden de filas, el insumo de los dos modelos, con el tamano de
ventana vigente en 'config.py' (VENTANA_MUESTRAS, PASO_MUESTRAS):

    <DIR_VENTANEO>/ventanas_features.csv  - metadatos + features (35 columnas), para la SVM
    <DIR_VENTANEO>/ventanas_crudas.npz    - X (N,4,W) [ax,ay,az,|a|], y, grupos, ventana_id, CNN-1D
    <DIR_VENTANEO>/ventanas_resumen.csv        - ventanas/eventos/segmentos/vacas por clase
    <DIR_VENTANEO>/ventanas_por_vaca_clase.csv - matriz vaca x clase en numero de ventanas
    <DIR_VENTANEO>/folds.csv                   - solo si W != 50: folds derivados (ver mas abajo)

'DIR_VENTANEO' es 'outputs/' tal cual (sin tocar nada) cuando el tamano vigente es el
original (50 muestras, 5 s, el de la Fase 2); para cualquier otro tamano es
'outputs/ventaneo/w<W>_s<S>/', para no pisar los datos que usan v1 y v2. Ver bitácora del proyecto,
"Resultados de v2 y propuesta de barrido de ventana", requisito 3.

Esta fase NO decide nada: la especificacion de columnas y features es la de
'paso a paso proyecto.md' Fase 2; el tamano de ventana es la decision de el equipo del barrido
(v3 = 10 s, v4 = 2,5 s). No escala, no balancea, no separa train/test, no entrena.

La unidad que se recorre es el par (archivo, segmento), nunca el archivo solo:
'segmento' es local a cada archivo (0 en 390, 0/1 en el unico partido en la
Fase 1.7), asi que agrupar solo por 'segmento' mezclaria archivos distintos. 'datos_limpios.csv'
NO se regenera para otro tamano de ventana: los 3 archivos mas cortos que 50 muestras siguen
afuera en cualquier tamano (requisito 1 de la bitácora de arriba).

Folds para un tamano de ventana distinto del original (requisito 2 y 3): NO se vuelve a correr
StratifiedGroupKFold/LeaveOneGroupOut (otro tamano cambia la proporcion de clases y repartiria
otras vacas). Se copia el reparto vaca->fold ya decidido en 'outputs/folds/folds.csv' (el
canonico, generado una sola vez por 05_folds.py sobre el ventaneo original) y se aplica a las
ventanas nuevas: ver 'validacion.folds_por_vaca' / 'aplicar_folds_por_vaca'.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as cfg
import validacion as val

ENTRADA = cfg.ENTRADAS['datos_limpios']
OUT = cfg.DIR_VENTANEO

VENTANA_MUESTRAS = cfg.VENTANA_MUESTRAS
PASO_MUESTRAS = cfg.PASO_MUESTRAS
DT_NOMINAL = 1.0 / cfg.F_MUESTREO_HZ

# totales medidos a mano (bitácora, "Resultados de v2 y propuesta de barrido de ventana"): el
# total NO depende de la variante de datos (agregar giroscopio no cambia que archivos/segmentos
# entran), asi que se busca por NOMBRE_VENTANA (tamano solo), no por NOMBRE_VENTANEO (que
# incluye el sufijo de variante). Si el tamano vigente es uno de estos, el total tiene que dar
# exacto o hay un bug.
_TOTALES_ESPERADOS = {'w25_s12': 21730, 'w50_s25': 10160, 'w100_s50': 4808}

pd.set_option('display.width', 200)


# ---------------------------------------------------------------- features --
def features_inv(ax, ay, az, media):
    """20 features invariantes a la orientacion. 'media' = componente estatica
    (media de ventana por eje), ya calculada afuera para compartirla con ori_."""
    mag = np.sqrt(ax ** 2 + ay ** 2 + az ** 2)
    dx, dy, dz = ax - media[0], ay - media[1], az - media[2]
    vedba = np.sqrt(dx ** 2 + dy ** 2 + dz ** 2)

    f = {}
    f['inv_mag_media'] = mag.mean()
    f['inv_mag_sd'] = mag.std(ddof=0)
    f['inv_mag_min'] = mag.min()
    f['inv_mag_max'] = mag.max()
    p25, p50, p75 = np.percentile(mag, [25, 50, 75])
    f['inv_mag_p25'] = p25
    f['inv_mag_p50'] = p50
    f['inv_mag_p75'] = p75
    f['inv_mag_iqr'] = p75 - p25
    f['inv_mag_rango'] = mag.max() - mag.min()

    f['inv_vedba_media'] = vedba.mean()
    f['inv_vedba_sd'] = vedba.std(ddof=0)
    f['inv_vedba_p75'] = np.percentile(vedba, 75)
    f['inv_vedba_max'] = vedba.max()
    f['inv_vedba_integral'] = vedba.sum() * DT_NOMINAL

    # ---- espectro sobre mag centrada (quita la componente DC) -------------
    mag_c = mag - mag.mean()
    espectro = np.abs(np.fft.rfft(mag_c)) ** 2
    freqs = np.fft.rfftfreq(len(mag_c), d=DT_NOMINAL)
    util = freqs > 0                      # excluye el bin DC (freq 0)
    pot = espectro[util]
    frec_util = freqs[util]
    total = pot.sum()

    if total > 0:
        f['inv_esp_f_dom'] = float(frec_util[np.argmax(pot)])
    else:
        f['inv_esp_f_dom'] = 0.0

    def banda(lo, hi):
        m = (frec_util >= lo) & (frec_util < hi)
        return float(pot[m].sum() / total) if total > 0 else 0.0

    f['inv_esp_p_0a05'] = banda(0.0, 0.5)
    f['inv_esp_p_05a15'] = banda(0.5, 1.5)
    f['inv_esp_p_15a3'] = banda(1.5, 3.0)
    f['inv_esp_p_3a5'] = banda(3.0, 5.0)

    if total > 0:
        p_norm = pot / total
        p_norm = p_norm[p_norm > 0]
        n_bins = len(frec_util)
        entropia = float(-(p_norm * np.log(p_norm)).sum() / np.log(n_bins)) if n_bins > 1 else 0.0
    else:
        entropia = 0.0
    f['inv_esp_entropia'] = entropia

    return f, mag


def features_ori(media, ax, ay, az):
    """8 features dependientes de la orientacion (sin ori_ang_ref_vaca, que se
    calcula despues por necesitar el promedio de toda la vaca)."""
    f = {
        'ori_ax_media': media[0], 'ori_ay_media': media[1], 'ori_az_media': media[2],
        'ori_ax_sd': ax.std(ddof=0), 'ori_ay_sd': ay.std(ddof=0), 'ori_az_sd': az.std(ddof=0),
    }
    norm = np.linalg.norm(media)
    f['ori_incl_vertical'] = float(np.degrees(np.arccos(np.clip(-media[2] / norm, -1.0, 1.0))))
    return f


COLS_INV = ['inv_mag_media', 'inv_mag_sd', 'inv_mag_min', 'inv_mag_max', 'inv_mag_p25',
            'inv_mag_p50', 'inv_mag_p75', 'inv_mag_iqr', 'inv_mag_rango',
            'inv_vedba_media', 'inv_vedba_sd', 'inv_vedba_p75', 'inv_vedba_max', 'inv_vedba_integral',
            'inv_esp_f_dom', 'inv_esp_p_0a05', 'inv_esp_p_05a15', 'inv_esp_p_15a3', 'inv_esp_p_3a5',
            'inv_esp_entropia']
COLS_ORI = ['ori_ax_media', 'ori_ay_media', 'ori_az_media', 'ori_ax_sd', 'ori_ay_sd', 'ori_az_sd',
            'ori_incl_vertical', 'ori_ang_ref_vaca']
COLS_META = ['ventana_id', 'archivo', 'segmento', 'vaca', 'clase', 'idx_inicio', 't_inicio']

assert len(COLS_INV) == 20
assert len(COLS_ORI) == 8


# --------------------------------------------------------------------- main --
def main():
    print('Ventaneo: %d muestras (%.1f s), paso %d muestras (%.0f%% de solapamiento) -> %s'
          % (VENTANA_MUESTRAS, VENTANA_MUESTRAS / cfg.F_MUESTREO_HZ, PASO_MUESTRAS,
             100 * (1 - PASO_MUESTRAS / VENTANA_MUESTRAS), os.path.relpath(OUT, cfg.BASE)))
    print('Leyendo %s ...' % ENTRADA)
    datos = pd.read_csv(ENTRADA)
    datos['time'] = pd.to_datetime(datos['time'])
    n_muestras_in = len(datos)
    con_gir = {'gx', 'gy', 'gz'}.issubset(datos.columns)
    print('  %d filas, %d archivos, %d vacas | giroscopio: %s\n'
          % (n_muestras_in, datos.archivo.nunique(), datos.vaca.nunique(), con_gir))

    # vector gravedad medio por vaca, sobre TODAS sus muestras (no supervisado,
    # no usa 'clase' en ningun paso; ver 2.3 del paso a paso)
    vaca_mean = datos.groupby('vaca')[['ax', 'ay', 'az']].mean()

    filas_meta = []
    raw_ax, raw_ay, raw_az, raw_mag = [], [], [], []
    raw_gx, raw_gy, raw_gz = [], [], []
    descartadas_cola = {}   # clase -> muestras descartadas en cola
    n_segmentos_con_cero_ventanas = 0

    grupos = datos.groupby(['archivo', 'segmento'], sort=True)
    for (archivo, segmento), g in grupos:
        g = g.sort_values('time').reset_index(drop=True)
        n = len(g)
        clase = g.clase.iloc[0]
        vaca = g.vaca.iloc[0]

        n_ventanas = 0 if n < VENTANA_MUESTRAS else (n - VENTANA_MUESTRAS) // PASO_MUESTRAS + 1
        if n_ventanas == 0:
            n_segmentos_con_cero_ventanas += 1

        ax_all = g.ax.to_numpy()
        ay_all = g.ay.to_numpy()
        az_all = g.az.to_numpy()
        t_all = g.time.to_numpy()
        if con_gir:
            gx_all = g.gx.to_numpy(); gy_all = g.gy.to_numpy(); gz_all = g.gz.to_numpy()

        for k in range(n_ventanas):
            ini = k * PASO_MUESTRAS
            fin = ini + VENTANA_MUESTRAS
            ax = ax_all[ini:fin]; ay = ay_all[ini:fin]; az = az_all[ini:fin]

            assert len(ax) == VENTANA_MUESTRAS

            # contigüidad: dt = 0.1 en las 49 diferencias internas
            dt = np.diff(t_all[ini:fin]).astype('timedelta64[ms]').astype(float) / 1000.0
            assert np.allclose(dt, DT_NOMINAL, atol=1e-6), \
                'dt no contiguo en %s seg %s ventana %d' % (archivo, segmento, k)

            # ninguna ventana cruza archivo/vaca/segmento (comprobado sobre los datos, no solo por construccion)
            sub = g.iloc[ini:fin]
            assert sub.archivo.nunique() == 1 and sub.vaca.nunique() == 1 and sub.segmento.nunique() == 1

            media = np.array([ax.mean(), ay.mean(), az.mean()])
            f_inv, mag = features_inv(ax, ay, az, media)
            f_ori = features_ori(media, ax, ay, az)

            fila = {
                'archivo': archivo, 'segmento': segmento, 'vaca': vaca, 'clase': clase,
                'idx_inicio': ini, 't_inicio': sub.time.iloc[0],
            }
            fila.update(f_inv)
            fila.update(f_ori)
            filas_meta.append(fila)

            raw_ax.append(ax.astype(np.float32))
            raw_ay.append(ay.astype(np.float32))
            raw_az.append(az.astype(np.float32))
            raw_mag.append(mag.astype(np.float32))
            if con_gir:
                raw_gx.append(gx_all[ini:fin].astype(np.float32))
                raw_gy.append(gy_all[ini:fin].astype(np.float32))
                raw_gz.append(gz_all[ini:fin].astype(np.float32))

        # muestras descartadas en la cola de este segmento
        cubiertas = (n_ventanas - 1) * PASO_MUESTRAS + VENTANA_MUESTRAS if n_ventanas > 0 else 0
        descarte = n - cubiertas
        descartadas_cola[clase] = descartadas_cola.get(clase, 0) + descarte

    tabla = pd.DataFrame(filas_meta)
    tabla.insert(0, 'ventana_id', np.arange(len(tabla)))

    # ---- ori_ang_ref_vaca: angulo contra el vector gravedad medio de la vaca --
    def angulo_ref(row):
        v = np.array([row.ori_ax_media, row.ori_ay_media, row.ori_az_media])
        ref = vaca_mean.loc[row.vaca].to_numpy()
        cos = np.dot(v, ref) / (np.linalg.norm(v) * np.linalg.norm(ref))
        return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))

    tabla['ori_ang_ref_vaca'] = tabla.apply(angulo_ref, axis=1)

    tabla = tabla[COLS_META + COLS_INV + COLS_ORI]
    assert tabla.shape[1] == 7 + 20 + 8 == 35

    X = np.stack([np.stack(raw_ax), np.stack(raw_ay), np.stack(raw_az), np.stack(raw_mag)], axis=1).astype(np.float32)
    G = (np.stack([np.stack(raw_gx), np.stack(raw_gy), np.stack(raw_gz)], axis=1).astype(np.float32)
         if con_gir else None)
    y = tabla.clase.to_numpy()
    grupos_vaca = tabla.vaca.to_numpy()
    ventana_id = tabla.ventana_id.to_numpy()

    if not os.path.isdir(OUT):
        os.makedirs(OUT)

    # ------------------------------------------------------------ verificacion --
    ln = '=' * 100
    print(ln); print('VERIFICACIONES (Fase 2, punto 2.5)'); print(ln)

    n_total = len(tabla)
    esperado = _TOTALES_ESPERADOS.get(cfg.NOMBRE_VENTANA)
    print('1. Total de ventanas: %d%s' % (
        n_total, ('  (esperado a mano para %s: %d -> %s)' % (cfg.NOMBRE_VENTANA, esperado, 'OK' if n_total == esperado else 'NO COINCIDE'))
        if esperado is not None else '  (tamano de ventana sin numero de referencia previo: %s)' % cfg.NOMBRE_VENTANA))
    if esperado is not None:
        assert n_total == esperado, \
            'el total no coincide con el calculado a mano para %s: hay un bug' % cfg.NOMBRE_VENTANA

    print('\n2. Reparto por clase:')
    resumen = (tabla.groupby('clase')
               .agg(ventanas=('ventana_id', 'count'),
                    eventos=('archivo', 'nunique'),
                    segmentos=('segmento', lambda s: tabla.loc[s.index, ['archivo', 'segmento']]
                               .drop_duplicates().shape[0]),
                    vacas=('vaca', 'nunique')))
    resumen['%'] = (resumen.ventanas / n_total * 100).round(1)
    print(resumen.to_string())

    print('\n3. Largo de ventana: min=%d max=%d (debe ser %d siempre).' % (
        min(len(a) for a in raw_ax), max(len(a) for a in raw_ax), VENTANA_MUESTRAS))
    if VENTANA_MUESTRAS == 50:
        print('   Segmentos con 0 ventanas: %d (debe ser 0: ya se filtraron en la Fase 1.7 contra esta ventana).'
              % n_segmentos_con_cero_ventanas)
    else:
        print('   Segmentos con 0 ventanas: %d (no tiene que ser 0 acá: la Fase 1.7 filtró contra 50 muestras, '
              'no contra %d; un segmento de entre %d y %d muestras queda sin ventanas con este tamaño).'
              % (n_segmentos_con_cero_ventanas, VENTANA_MUESTRAS, PASO_MUESTRAS, VENTANA_MUESTRAS - 1))

    print('\n4. Ninguna ventana cruza archivo/vaca/segmento: verificado por assert durante el armado.')

    print('\n5. Contigüidad temporal (dt=0.1 en las 49 diferencias internas): verificado por assert durante el armado.')

    n_nan = int(np.isnan(tabla[COLS_INV + COLS_ORI].to_numpy()).sum())
    n_inf = int(np.isinf(tabla[COLS_INV + COLS_ORI].to_numpy()).sum())
    print('\n6. NaN en features: %d. Infinitos: %d. (deben ser 0)' % (n_nan, n_inf))
    assert n_nan == 0 and n_inf == 0

    print('\n7. len(csv) == X.shape[0]: %d == %d -> %s' % (len(tabla), X.shape[0], len(tabla) == X.shape[0]))
    print('   ventana_id identico en ambas salidas (0..N-1 correlativo): %s' %
          np.array_equal(ventana_id, np.arange(n_total)))

    total_descarte = sum(descartadas_cola.values())
    print('\n8. Muestras descartadas en colas: %d (%.2f%% de %d), por clase:' %
          (total_descarte, 100 * total_descarte / n_muestras_in, n_muestras_in))
    for c, v in sorted(descartadas_cola.items()):
        print('   %-10s %d' % (c, v))

    # ---------------------------------------------------- giroscopio (v6) --
    if con_gir:
        print('\n9. Giroscopio: %s -> G con forma %s [gx, gy, gz], guardado en el mismo .npz.'
              % (con_gir, G.shape))
        n_nan_g = int(np.isnan(G).sum())
        print('   NaN en G: %d (debe ser 0).' % n_nan_g)
        assert n_nan_g == 0

    # ------------------------------------------------------------------ guardar --
    tabla.to_csv(os.path.join(OUT, 'ventanas_features.csv'), index=False)
    kwargs_npz = dict(X=X, y=y, grupos=grupos_vaca, ventana_id=ventana_id)
    if con_gir:
        kwargs_npz['G'] = G
    np.savez(os.path.join(OUT, 'ventanas_crudas.npz'), **kwargs_npz)

    resumen_out = resumen.reset_index()[['clase', 'ventanas', '%', 'eventos', 'segmentos', 'vacas']]
    resumen_out.to_csv(os.path.join(OUT, 'ventanas_resumen.csv'), index=False)

    matriz_vc = tabla.pivot_table(index='vaca', columns='clase', values='ventana_id',
                                   aggfunc='count', fill_value=0)
    matriz_vc.to_csv(os.path.join(OUT, 'ventanas_por_vaca_clase.csv'))

    rel_out = os.path.relpath(OUT, cfg.BASE)
    print('\n' + ln)
    print('Guardado en %s%s: ventanas_features.csv, ventanas_crudas.npz,' % (rel_out, os.sep))
    print(' ' * (10 + len(rel_out)) + 'ventanas_resumen.csv, ventanas_por_vaca_clase.csv')
    print(ln)

    # -------------------------------------------- mismas ventanas que el canonico (v6, ...) --
    # Si el TAMANO de ventana es el original pero la variante no (v6: mismo w50_s25, +
    # giroscopio), las ventanas tienen que ser EXACTAMENTE las mismas del canonico: mismo
    # ventana_id, archivo, segmento, vaca, clase, idx_inicio. No se asume por construccion
    # (misma entrada, mismo bucle): se compara fila por fila contra el canonico.
    if cfg.NOMBRE_VENTANA == cfg._VENTANEO_ORIGINAL and cfg.VARIANTE_DATOS != 'accel':
        print('\n' + ln)
        print('VERIFICACION CONTRA EL VENTANEO CANONICO (mismo tamano, variante %r)' % cfg.VARIANTE_DATOS)
        print(ln)
        canonico = pd.read_csv(cfg.ENTRADAS_ORIGINAL['ventanas_features'], dtype={'vaca': str})
        cols_cmp = ['ventana_id', 'archivo', 'segmento', 'vaca', 'clase', 'idx_inicio']
        propio = tabla[cols_cmp].copy()
        propio['vaca'] = propio['vaca'].astype(str)
        canon_cmp = canonico[cols_cmp].copy()
        assert len(propio) == len(canon_cmp), \
            'distinta cantidad de ventanas que el canonico: %d vs %d' % (len(propio), len(canon_cmp))
        assert propio.reset_index(drop=True).equals(canon_cmp.reset_index(drop=True)), \
            'las ventanas NO coinciden con el canonico (ventana_id/archivo/segmento/vaca/clase/idx_inicio)'
        print('Identico al canonico en %d ventanas, columnas %s.' % (len(propio), cols_cmp))
        print(ln)

    # ---------------------------------------------------- folds derivados (v3, v4, ...) --
    if cfg.RUTA_FOLDS_VENTANEO == cfg.RUTA_FOLDS_ORIGINAL:
        print('\nMismo tamano de ventana que el original (%s): los folds siguen siendo los de %s (Fase 5).'
              % (cfg.NOMBRE_VENTANA, os.path.relpath(cfg.RUTA_FOLDS_ORIGINAL, cfg.BASE)))
        print('No se generan folds nuevos aca; correlos con src/05_folds.py si todavia no existen.')
    else:
        print('\n' + ln)
        print('FOLDS DERIVADOS (mismo reparto vaca->fold que %s, requisito 2/3 de la bitácora)'
              % os.path.relpath(cfg.RUTA_FOLDS_ORIGINAL, cfg.BASE))
        print(ln)
        mapas = val.folds_por_vaca()                       # {esquema: {vaca: fold}}, del canonico w50_s25
        # 'vaca' en datos_limpios.csv es numerica; el canonico la lee como texto (dtype str,
        # igual que entrenamiento.cargar_datos()). Se castea para que el cruce coincida.
        vaca_por_ventana = tabla.vaca.astype(str).to_numpy()
        asign = val.aplicar_folds_por_vaca(vaca_por_ventana, mapas)

        folds_out = tabla[['ventana_id', 'clase']].copy()
        folds_out.insert(1, 'vaca', vaca_por_ventana)       # texto, igual que el canonico y que
        for e in cfg.ESQUEMAS:                              # entrenamiento.cargar_datos() (dtype str)
            folds_out['fold_%s' % e] = asign[e]

        # verificacion: releido, cada vaca cae en un unico fold y coincide EXACTO con el canonico
        for e in cfg.ESQUEMAS:
            col = 'fold_%s' % e
            assert (folds_out.groupby('vaca')[col].nunique() == 1).all(), \
                'vaca partida entre folds al derivar %s' % e
            for vaca, fold_canon in mapas[e].items():
                sel = folds_out.vaca == vaca
                assert sel.any(), 'vaca %s sin ventanas en este tamano' % vaca
                assert (folds_out.loc[sel, col] == fold_canon).all(), \
                    'la vaca %s no quedo en el mismo fold que en el canonico (%s)' % (vaca, e)
        print('Reparto vaca->fold IDENTICO al canonico en los dos esquemas (verificado vaca por vaca, no solo confiado).')

        for e in cfg.ESQUEMAS:
            tabla_res = (folds_out.groupby(['fold_%s' % e, 'clase']).size()
                         .unstack(fill_value=0).reindex(columns=cfg.CLASES, fill_value=0))
            tabla_res['total'] = tabla_res.sum(axis=1)
            print('\n%s - ventanas de TEST por fold y clase (con este tamano de ventana):' % e)
            print(tabla_res.to_string())

        ruta_folds_out = cfg.RUTA_FOLDS_VENTANEO
        folds_out.to_csv(ruta_folds_out, index=False)
        print('\nGuardado: %s' % os.path.relpath(ruta_folds_out, cfg.BASE))
        print(ln)


if __name__ == '__main__':
    main()
