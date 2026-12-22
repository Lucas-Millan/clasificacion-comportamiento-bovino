"""
Fase 1 - EDA e inventario.

Lee los 441 CSV originales de 'Data sets 1 Github/' directamente, antes de
cualquier unificacion o limpieza.

CONVENCION TEMPORAL
----------------------------------------------------------------
Hay dos formas de medir cuanto dura un evento y difieren siempre en una muestra:

    duracion_muestras_s = n_muestras / 10 Hz   -> tiempo OCUPADO por el evento
    duracion_ts_s       = t_fin - t_inicio     -> tiempo ENTRE marcas extremas

Un evento de 111 muestras a 10 Hz ocupa 11,1 s pero mide 11,0 s entre extremos:
la resta se come siempre la ultima muestra (problema de cerca y postes).

Este script usa 'duracion_muestras_s' como duracion PRIMARIA -para medianas,
percentiles, minutos totales y supervivencia a ventana- por coherencia con el
resto del pipeline, que tambien cuenta muestras y no timestamps: la ventana de
04_ventanear.py son 50 muestras y el paso son 25, nunca una resta de tiempos.
Con esta convencion los valores resultantes son: mediana de Walking = 11,1 s;
p25 = 7,1 s; 7,54 h totales.

'duracion_ts_s' se conserva igual, porque sirve para otra cosa: la diferencia
entre las dos columnas vale 0,1 s en todo archivo continuo y se dispara solo
donde hay hueco temporal. Es un detector de huecos, no una duracion.

Columnas usadas: BNO055_AX/AY/AZ (m/s2). Vaca = campo indice 2 del nombre de
archivo al hacer split('_'): '{id}_{Clase}_{vaca}_{fecha}_{hora}.csv'.

Salidas (en outputs/):
    eda_inventario_archivos.csv - una fila por archivo
    eda_duracion_eventos.csv    - duracion de evento por clase
    eda_vacas_clases.csv        - matriz vacas x clases (muestras)
    eda_frecuencia.csv          - dt por archivo (verificacion de 10 Hz)
"""
import os
import glob
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DS1 = os.path.join(BASE, 'data', 'Data sets 1 Github')
OUT = os.path.join(BASE, 'resultados', 'outputs')

# carpeta -> etiqueta de clase (misma tabla que 01_unificar.py)
CARPETAS = {
    'Walking': 'Walking',
    'Grazing': 'Grazing',
    'Resting': 'Resting',
    'Miscellaneous behaviors': 'Misc',
}

COLS = ['Time', 'BNO055_AX', 'BNO055_AY', 'BNO055_AZ']

# frecuencia de muestreo nominal, verificada archivo por archivo mas abajo
F_MUESTREO = 10.0  # Hz

# ventanas candidatas para el calculo de supervivencia
VENTANAS_CANDIDATAS = [5.0, 16.0]

pd.set_option('display.width', 200)


def inventariar_archivo(ruta):
    nombre = os.path.basename(ruta)
    # '{id}_{Clase}_{vaca}_{fecha}_{hora}.csv' -> vaca = indice 2
    partes = nombre.split('_')
    vaca = partes[2]
    comportamiento_fino = partes[1]

    df = pd.read_csv(ruta, usecols=COLS)
    df.columns = ['time', 'ax', 'ay', 'az']
    df['time'] = pd.to_datetime(df['time'])
    df = df.sort_values('time').reset_index(drop=True)

    n = len(df)
    t_inicio = df.time.iloc[0]
    t_fin = df.time.iloc[-1]
    # ver CONVENCION TEMPORAL en el encabezado: la primaria es la de muestras
    duracion_muestras_s = n / F_MUESTREO
    duracion_ts_s = (t_fin - t_inicio).total_seconds()
    # en un archivo continuo esta brecha vale exactamente 1/F_MUESTREO;
    # cualquier valor mayor delata muestras faltantes (hueco temporal)
    brecha_s = duracion_muestras_s - duracion_ts_s

    if n > 1:
        dt = df.time.diff().dt.total_seconds().dropna()
        dt_med = float(dt.median())
        dt_p5 = float(dt.quantile(0.05))
        dt_p95 = float(dt.quantile(0.95))
    else:
        dt_med = dt_p5 = dt_p95 = np.nan

    return {
        'archivo': nombre,
        'vaca': vaca,
        'comportamiento_fino': comportamiento_fino,
        'n_muestras': n,
        'duracion_s': round(duracion_muestras_s, 2),
        'duracion_ts_s': round(duracion_ts_s, 2),
        'brecha_s': round(brecha_s, 2),
        't_inicio': t_inicio,
        't_fin': t_fin,
        'dt_med': dt_med,
        'dt_p5': dt_p5,
        'dt_p95': dt_p95,
    }


def main():
    filas = []
    for carpeta, clase in CARPETAS.items():
        archivos = sorted(glob.glob(os.path.join(DS1, carpeta, '*.csv')))
        print('%-25s %3d archivos' % (carpeta, len(archivos)))
        for ruta in archivos:
            r = inventariar_archivo(ruta)
            r['clase'] = clase
            filas.append(r)

    inv = pd.DataFrame(filas)
    cols_inv = ['archivo', 'clase', 'comportamiento_fino', 'vaca', 'n_muestras',
                'duracion_s', 'duracion_ts_s', 'brecha_s', 't_inicio', 't_fin', 'dt_med']
    inv_out = inv[cols_inv].sort_values(['clase', 'vaca', 'archivo'])

    # ---- 2. duracion de evento por clase ------------------------------------
    def resumen_duracion(g):
        return pd.Series({
            'n_eventos': len(g),
            'duracion_mediana_s': g.duracion_s.median(),
            'duracion_media_s': round(g.duracion_s.mean(), 2),
            'duracion_p25_s': g.duracion_s.quantile(0.25),
            'duracion_p75_s': g.duracion_s.quantile(0.75),
            'duracion_min_s': g.duracion_s.min(),
            'duracion_max_s': g.duracion_s.max(),
            'total_minutos': round(g.duracion_s.sum() / 60, 2),
        })

    dur_clase = inv.groupby('clase').apply(resumen_duracion, include_groups=False)

    # ---- 3. matriz vacas x clases (muestras) --------------------------------
    vacas_clases = inv.pivot_table(index='vaca', columns='clase', values='n_muestras',
                                    aggfunc='sum', fill_value=0)

    # ---- 4. frecuencia por archivo -------------------------------------------
    freq = inv[['archivo', 'clase', 'vaca', 'dt_med', 'dt_p5', 'dt_p95']].sort_values('archivo')

    # ---- guardar -------------------------------------------------------------
    if not os.path.isdir(OUT):
        os.makedirs(OUT)
    inv_out.to_csv(os.path.join(OUT, 'eda_inventario_archivos.csv'), index=False)
    dur_clase.to_csv(os.path.join(OUT, 'eda_duracion_eventos.csv'))
    vacas_clases.to_csv(os.path.join(OUT, 'eda_vacas_clases.csv'))
    freq.to_csv(os.path.join(OUT, 'eda_frecuencia.csv'), index=False)

    # ---- resumen por consola --------------------------------------------------
    ln = '=' * 100
    print('\n' + ln); print('RESUMEN FASE 1 - EDA E INVENTARIO'); print(ln)

    print('Archivos totales : %d' % len(inv))
    print('Muestras totales : %d' % int(inv.n_muestras.sum()))
    print('Horas totales    : %.2f' % (inv.duracion_s.sum() / 3600))
    print('Vacas (%d)       : %s' % (inv.vaca.nunique(), sorted(inv.vaca.unique())))

    print('\nDuracion de evento por clase:')
    print(dur_clase.to_string())

    med_walking = float(inv.loc[inv.clase == 'Walking', 'duracion_s'].median())
    print('\nMediana de duracion de evento Walking: %.2f s' % med_walking)

    print('\nFraccion de eventos por clase que sobrevive a una ventana dada')
    print('(duracion_s >= ventana; esto es lo que sostiene la decision de 5 s vs 16 s):')
    superviv = {}
    for clase, g in inv.groupby('clase'):
        fila = {}
        for v in VENTANAS_CANDIDATAS:
            sobreviven = int((g.duracion_s >= v).sum())
            fila['n_sobrevive_%ss' % int(v)] = sobreviven
            fila['pct_sobrevive_%ss' % int(v)] = round(100 * sobreviven / len(g), 1)
        fila['n_eventos'] = len(g)
        superviv[clase] = fila
    superviv_df = pd.DataFrame(superviv).T
    print(superviv_df.to_string())

    # ---- control de la convencion temporal ------------------------------------
    # en un archivo continuo brecha_s == +1/F_MUESTREO. Si faltan muestras, los
    # timestamps abarcan mas de lo que las muestras ocupan y la brecha BAJA
    # (puede hacerse negativa). Se marca cualquier desvio de ese valor esperado.
    brecha_esperada = 1.0 / F_MUESTREO
    desvio = (inv.brecha_s - brecha_esperada).abs()
    tol = 0.5 / F_MUESTREO
    con_hueco = inv[desvio > tol]
    print('\nControl de huecos (brecha entre duracion por muestras y por timestamps):')
    print('  archivos con brecha == 1/F_MUESTREO (continuos) : %d de %d'
          % (int((desvio <= tol).sum()), len(inv)))
    print('  archivos con desvio (muestras faltantes)        : %d' % len(con_hueco))
    for _, r in con_hueco.iterrows():
        faltan = round((brecha_esperada - r.brecha_s) * F_MUESTREO)
        print('    %-55s faltan ~%d muestras (%.1f s)'
              % (r.archivo, faltan, faltan / F_MUESTREO))
    print('  Horas totales por timestamps (referencia)       : %.2f'
          % (inv.duracion_ts_s.sum() / 3600))

    print('\nGuardado en outputs/: eda_inventario_archivos.csv, eda_duracion_eventos.csv,')
    print('                      eda_vacas_clases.csv, eda_frecuencia.csv')
    print(ln)


if __name__ == '__main__':
    main()
