"""
Fase 1.6 - Diagnostico (solo lectura).

Lee 'datos_unificados.csv' y mide, ARCHIVO POR ARCHIVO, todo lo que hace falta
para que el equipo fije los umbrales de la Fase 1.7 mirando numeros y no a ojo.

NO modifica nada. NO limpia, NO interpola, NO descarta, NO ventanea.
Termina mostrando las tablas y para.

Salidas (en outputs/):
    diag_por_archivo.csv     - una fila por cada uno de los 441 archivos
    diag_distribucion_dt.csv - distribucion COMPLETA de dt, sin umbral previo
    diag_resumen_clase.csv   - agregado por clase
    diag_resumen_vaca.csv    - agregado por vaca

Nota: 'time' es un string ISO, se parsea con pd.to_datetime antes de calcular dt.
      dt se calcula SIEMPRE dentro de un mismo archivo, nunca cruzando el borde.
"""
import os
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENTRADA = os.path.join(BASE, 'datos_unificados.csv')
OUT = os.path.join(BASE, 'resultados', 'outputs')

VENTANA_MUESTRAS = 50      # 5 s a 10 Hz: archivos mas cortos no generan ventana
DT_NOMINAL = 0.1           # 10 Hz
MIN_RUN_PLANO = 3          # muestras identicas consecutivas para contar como tramo plano

pd.set_option('display.width', 250)
pd.set_option('display.max_columns', 60)


def largo_tramos_planos(df):
    """Devuelve (n_tramos, muestras_en_tramos, largo_max) de secuencias donde
    ax, ay y az repiten exactamente el valor anterior. Fisicamente imposible en
    un acelerometro real: delata dropout ya rellenado en origen."""
    igual = (df.ax.diff() == 0) & (df.ay.diff() == 0) & (df.az.diff() == 0)
    if not igual.any():
        return 0, 0, 1
    # cada bloque contiguo de True es un tramo; el tramo real incluye la 1ra muestra
    bloque = (~igual).cumsum()
    largos = igual.groupby(bloque).sum()
    largos = largos[largos > 0] + 1          # +1 = la muestra que inicia el tramo
    validos = largos[largos >= MIN_RUN_PLANO]
    return int(len(validos)), int(validos.sum()), int(largos.max())


def diagnostico_archivo(df, lim_sat):
    """Todas las mediciones de un archivo. df ya viene ordenado por time."""
    r = {}
    n = len(df)
    r['n_muestras'] = n
    r['clase'] = df.clase.iloc[0]
    r['vaca'] = df.vaca.iloc[0]

    # ---- 1. dt real -------------------------------------------------------
    dt = df.time.diff().dt.total_seconds().dropna()
    dt = dt.round(4)
    r['duracion_s'] = round(float(dt.sum()), 2) if n > 1 else 0.0
    if n > 1:
        r['dt_med'] = float(dt.median())
        r['dt_p5'] = float(dt.quantile(0.05))
        r['dt_p95'] = float(dt.quantile(0.95))
        r['dt_min'] = float(dt.min())
        r['dt_max'] = float(dt.max())
        r['dt_valores_distintos'] = int(dt.nunique())
        r['hz_estimado'] = round(1.0 / dt.median(), 3) if dt.median() > 0 else np.nan
    else:
        for k in ['dt_med', 'dt_p5', 'dt_p95', 'dt_min', 'dt_max', 'hz_estimado']:
            r[k] = np.nan
        r['dt_valores_distintos'] = 0

    # ---- 2. huecos: SIN umbral. Se reportan los conteos por tamano ---------
    # Se cuenta cuantos dt caen en cada multiplo del periodo nominal, para que
    # el umbral lo elija el equipo leyendo la distribucion, no el script.
    r['dt_eq_0.1'] = int((dt == 0.1).sum()) if n > 1 else 0
    r['dt_eq_0.2'] = int((dt == 0.2).sum()) if n > 1 else 0
    r['dt_eq_0.3'] = int((dt == 0.3).sum()) if n > 1 else 0
    r['dt_gt_0.3'] = int((dt > 0.3).sum()) if n > 1 else 0
    r['dt_lt_0.1'] = int((dt < 0.1).sum()) if n > 1 else 0
    # muestras faltantes implicitas si se toma el periodo nominal como referencia
    faltantes = ((dt / DT_NOMINAL).round() - 1).clip(lower=0)
    r['muestras_faltantes'] = int(faltantes.sum()) if n > 1 else 0

    # ---- 3. duplicados de timestamp ---------------------------------------
    r['time_duplicados'] = int(df.time.duplicated().sum())
    r['dt_cero'] = int((dt == 0).sum()) if n > 1 else 0
    r['dt_negativo'] = int((dt < 0).sum()) if n > 1 else 0   # tiempo desordenado

    # ---- 4. magnitud |a| ---------------------------------------------------
    mag = np.sqrt(df.ax ** 2 + df.ay ** 2 + df.az ** 2)
    r['mag_med'] = round(float(mag.median()), 4)
    r['mag_p5'] = round(float(mag.quantile(0.05)), 4)
    r['mag_p95'] = round(float(mag.quantile(0.95)), 4)
    r['mag_min'] = round(float(mag.min()), 4)
    r['mag_max'] = round(float(mag.max()), 4)
    r['desvio_vs_9.81'] = round(float(mag.median()) - 9.80665, 4)

    # gravedad / orientacion: media de cada eje (deberia dar g sobre -Z)
    r['ax_medio'] = round(float(df.ax.mean()), 3)
    r['ay_medio'] = round(float(df.ay.mean()), 3)
    r['az_medio'] = round(float(df.az.mean()), 3)

    # ---- 5. saturacion -----------------------------------------------------
    sat = ((df.ax.abs() >= lim_sat) | (df.ay.abs() >= lim_sat) | (df.az.abs() >= lim_sat))
    r['n_saturadas'] = int(sat.sum())

    # ---- 6. tramos planos --------------------------------------------------
    nt, mt, lt = largo_tramos_planos(df)
    r['tramos_planos'] = nt
    r['muestras_planas'] = mt
    r['tramo_plano_max'] = lt

    # ---- 7. longitud insuficiente -----------------------------------------
    r['corto_para_ventana'] = bool(n < VENTANA_MUESTRAS)

    # ---- 8. NaN ------------------------------------------------------------
    r['n_nan'] = int(df[['ax', 'ay', 'az']].isna().sum().sum())

    return r


def main():
    print('Leyendo %s ...' % ENTRADA)
    datos = pd.read_csv(ENTRADA)
    datos['time'] = pd.to_datetime(datos['time'])
    print('  %d filas, %d archivos, %d vacas\n'
          % (len(datos), datos.archivo.nunique(), datos.vaca.nunique()))

    # limite de saturacion: se deduce del propio dataset (valor extremo observado)
    lim_sat = float(max(datos.ax.abs().max(), datos.ay.abs().max(), datos.az.abs().max())) * 0.999
    print('Limite de saturacion asumido (99.9%% del extremo observado): %.3f m/s2\n' % lim_sat)

    filas = []
    for nombre, g in datos.groupby('archivo', sort=True):
        g = g.sort_values('time')
        r = diagnostico_archivo(g, lim_sat)
        r['archivo'] = nombre
        filas.append(r)

    cols = ['archivo', 'clase', 'vaca', 'n_muestras', 'duracion_s', 'hz_estimado',
            'dt_med', 'dt_p5', 'dt_p95', 'dt_min', 'dt_max', 'dt_valores_distintos',
            'dt_lt_0.1', 'dt_eq_0.1', 'dt_eq_0.2', 'dt_eq_0.3', 'dt_gt_0.3',
            'muestras_faltantes', 'time_duplicados', 'dt_cero', 'dt_negativo',
            'mag_med', 'mag_p5', 'mag_p95', 'mag_min', 'mag_max', 'desvio_vs_9.81',
            'ax_medio', 'ay_medio', 'az_medio', 'n_saturadas',
            'tramos_planos', 'muestras_planas', 'tramo_plano_max',
            'corto_para_ventana', 'n_nan']
    tabla = pd.DataFrame(filas)[cols].sort_values(['clase', 'vaca', 'archivo'])

    # ---- distribucion COMPLETA de dt (opcion A: sin umbral previo) ---------
    dt_all = (datos.sort_values(['archivo', 'time'])
                   .groupby('archivo')['time'].diff()
                   .dt.total_seconds().dropna().round(4))
    dist = dt_all.value_counts().sort_index().rename('n').to_frame()
    dist['pct'] = (dist.n / dist.n.sum() * 100).round(4)
    dist['pct_acum'] = dist.pct.cumsum().round(4)
    dist['muestras_faltantes_implicitas'] = (dist.index / DT_NOMINAL).to_series().round().values - 1
    dist.index.name = 'dt_s'

    # ---- resumenes ---------------------------------------------------------
    agg = {'n_muestras': 'sum', 'duracion_s': 'sum', 'muestras_faltantes': 'sum',
           'time_duplicados': 'sum', 'n_saturadas': 'sum', 'muestras_planas': 'sum',
           'mag_med': 'median', 'n_nan': 'sum', 'corto_para_ventana': 'sum'}
    res_clase = tabla.groupby('clase').agg(dict(agg, archivo='count')).rename(
        columns={'archivo': 'n_archivos'})
    res_vaca = tabla.groupby('vaca').agg(dict(agg, archivo='count')).rename(
        columns={'archivo': 'n_archivos'})

    # ---- guardar -----------------------------------------------------------
    if not os.path.isdir(OUT):
        os.makedirs(OUT)
    tabla.to_csv(os.path.join(OUT, 'diag_por_archivo.csv'), index=False)
    dist.to_csv(os.path.join(OUT, 'diag_distribucion_dt.csv'))
    res_clase.to_csv(os.path.join(OUT, 'diag_resumen_clase.csv'))
    res_vaca.to_csv(os.path.join(OUT, 'diag_resumen_vaca.csv'))

    # ---- consola -----------------------------------------------------------
    ln = '=' * 110
    print(ln); print('1. DISTRIBUCION COMPLETA DE dt  (sin umbral: el corte lo elige el equipo)'); print(ln)
    print(dist.to_string())
    print('\n  total de dt medidos: %d' % int(dist.n.sum()))
    print('  dt distintos       : %d' % len(dist))

    print('\n' + ln); print('2. TABLA POR ARCHIVO  -  head(10) de %d filas' % len(tabla)); print(ln)
    print(tabla.head(10).to_string(index=False))

    print('\n' + ln); print('3. RESUMEN POR CLASE'); print(ln)
    print(res_clase.to_string())

    print('\n' + ln); print('4. RESUMEN POR VACA'); print(ln)
    print(res_vaca.to_string())

    print('\n' + ln); print('5. ARCHIVOS SOSPECHOSOS'); print(ln)
    sosp = {
        'con muestras faltantes': tabla[tabla.muestras_faltantes > 0],
        'con timestamps duplicados': tabla[tabla.time_duplicados > 0],
        'con dt negativo (tiempo desordenado)': tabla[tabla.dt_negativo > 0],
        '|a| mediana fuera de 9.81 +- 0.5': tabla[tabla['desvio_vs_9.81'].abs() > 0.5],
        'con muestras saturadas': tabla[tabla.n_saturadas > 0],
        'con tramos planos >= %d' % MIN_RUN_PLANO: tabla[tabla.tramos_planos > 0],
        'mas cortos que %d muestras' % VENTANA_MUESTRAS: tabla[tabla.corto_para_ventana],
        'con NaN': tabla[tabla.n_nan > 0],
    }
    for etiqueta, sub in sosp.items():
        print('\n-- %s: %d archivos' % (etiqueta, len(sub)))
        if len(sub):
            print(sub.head(15).to_string(index=False))

    print('\n' + ln)
    print('Guardado en outputs/: diag_por_archivo.csv, diag_distribucion_dt.csv,')
    print('                      diag_resumen_clase.csv, diag_resumen_vaca.csv')
    print('Este script no modifico ningun dato. Los umbrales los fija el equipo.')
    print(ln)


if __name__ == '__main__':
    main()
