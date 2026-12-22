"""
Fase 1.7 - Limpieza.

Uso:
    python src/03_limpiar.py                    # datos_unificados.csv -> datos_limpios.csv
    python src/03_limpiar.py --con-giroscopio    # datos_unificados_gir.csv -> datos_limpios_gir.csv

Lee 'datos_unificados.csv' (o su variante con giroscopio) y aplica las decisiones tomadas por
el equipo en bitácora del proyecto (D1-D4) y en notas del proyecto (C-001/C-002/C-003). No interpola ninguna
muestra (D1 = partir segmento, no rellenar) y no filtra por magnitud (D2 = anotar, no
descartar). La logica es identica para las dos variantes: los criterios D1-D4 solo miran
tiempo, |a| y nombre de archivo, nunca el giroscopio; con '--con-giroscopio' las columnas
gx,gy,gz simplemente viajan sin tocarse (bitácora, v6: "limpieza y ventaneo tienen que dar
exactamente las mismas 10.160 ventanas").

Salida:
    datos_limpios.csv (o datos_limpios_gir.csv)                  - dataset limpio, listo para ventanear
    outputs/limpieza_registro_archivos.csv (o *_gir.csv)         - una fila por cada uno de los 441
                                                                    archivos (auditoria: que se hizo y por que)

Columnas de datos_limpios.csv: time, ax, ay, az, [gx, gy, gz,] clase, vaca, archivo, segmento.
'segmento' se emite siempre (dispare o no un corte), para que la Fase 2 pueda
cortar por el sin preguntarse si la columna existe.
"""
import argparse
import os
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, 'resultados', 'outputs')

# ---- constantes fijadas por el equipo (bitácora del proyecto, D1-D4) --------------------
VENTANA_MUESTRAS = 50          # 5 s a 10 Hz (D3): umbral de longitud minima
DT_NOMINAL = 0.1               # 10 Hz
MAX_HUECO_INTERPOLABLE = 0     # D1: no se interpola nada, cualquier hueco parte el segmento
RANGO_ACEPTABLE_MAG = 0.5      # D2: solo anota, no filtra
MAG_REF = 9.80665              # g

MOTIVO_LONGITUD = 'longitud_insuficiente_para_ventana_minima'
MOTIVO_SOPORTE = 'soporte_estadistico_insuficiente_para_clase_propia'
CLASE_FINA_ADMITIDA = 'Standing'   # D4: unico comportamiento fino de Misc que se promueve


def procesar_archivo(nombre, g, cols_salida):
    """Devuelve (kept_df_o_None, fila_de_registro) para un archivo. 'cols_salida' trae gx,gy,gz
    o no segun --con-giroscopio; viajan sin tocarse, no entran en ningun criterio D1-D4."""
    g = g.sort_values('time').reset_index(drop=True)
    n = len(g)
    clase = g.clase.iloc[0]
    vaca = g.vaca.iloc[0]
    clase_fina = nombre.split('_')[1] if clase == 'Misc' else clase

    # ---- D2: magnitud, se mide siempre, mantenido o no ---------------------
    mag = np.sqrt(g.ax ** 2 + g.ay ** 2 + g.az ** 2)
    mag_med = float(mag.median())
    desvio = round(mag_med - MAG_REF, 4)
    mag_fuera_de_rango = abs(desvio) > RANGO_ACEPTABLE_MAG

    # ---- decidir si se mantiene (D3 + D4) -----------------------------------
    keep = True
    motivo_primario = ''
    motivo_secundario = ''
    clase_final = clase

    if clase == 'Misc':
        if clase_fina == CLASE_FINA_ADMITIDA:
            clase_final = CLASE_FINA_ADMITIDA
        else:
            keep = False
            clase_final = ''
            if n < VENTANA_MUESTRAS:
                motivo_primario = MOTIVO_LONGITUD
                motivo_secundario = MOTIVO_SOPORTE
            else:
                motivo_primario = MOTIVO_SOPORTE

    # ---- D1: huecos temporales -> partir segmento, nunca interpolar --------
    dt = g.time.diff().dt.total_seconds()
    huecos_muestras = ((dt / DT_NOMINAL).round() - 1).clip(lower=0).fillna(0)
    corte = huecos_muestras > MAX_HUECO_INTERPOLABLE
    segmento = corte.cumsum().astype(int)
    n_segmentos = int(segmento.nunique())
    muestras_en_huecos = int(huecos_muestras.sum())

    fila_registro = {
        'archivo': nombre,
        'clase_original': clase,
        'clase_fina': clase_fina,
        'vaca': vaca,
        'n_muestras': n,
        'mantenido': keep,
        'clase_final': clase_final,
        'motivo_descarte_primario': motivo_primario,
        'motivo_descarte_secundario': motivo_secundario,
        'mag_med': round(mag_med, 4),
        'desvio_vs_9.81': desvio,
        'mag_fuera_de_rango': bool(mag_fuera_de_rango),
        'n_segmentos': n_segmentos,
        'muestras_en_huecos': muestras_en_huecos,
        'muestras_imputadas': 0,
    }

    if not keep:
        return None, fila_registro

    g = g.copy()
    g['clase'] = clase_final
    g['segmento'] = segmento
    return g[cols_salida], fila_registro


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--con-giroscopio', action='store_true',
                    help='lee datos_unificados_gir.csv y escribe datos_limpios_gir.csv (no pisa el original)')
    con_gir = ap.parse_args().con_giroscopio

    entrada = os.path.join(BASE, 'datos_unificados_gir.csv' if con_gir else 'datos_unificados.csv')
    salida = os.path.join(BASE, 'datos_limpios_gir.csv' if con_gir else 'datos_limpios.csv')
    registro_nombre = 'limpieza_registro_archivos_gir.csv' if con_gir else 'limpieza_registro_archivos.csv'
    cols_salida = (['time', 'ax', 'ay', 'az', 'gx', 'gy', 'gz', 'clase', 'vaca', 'archivo', 'segmento']
                   if con_gir else ['time', 'ax', 'ay', 'az', 'clase', 'vaca', 'archivo', 'segmento'])

    print('Leyendo %s ...' % entrada)
    datos = pd.read_csv(entrada)
    datos['time'] = pd.to_datetime(datos['time'])
    n_archivos_in = datos.archivo.nunique()
    n_muestras_in = len(datos)
    print('  %d filas, %d archivos, %d vacas\n' % (n_muestras_in, n_archivos_in, datos.vaca.nunique()))

    mantenidos = []
    registro = []
    for nombre, g in datos.groupby('archivo', sort=True):
        df_kept, fila = procesar_archivo(nombre, g, cols_salida)
        registro.append(fila)
        if df_kept is not None:
            mantenidos.append(df_kept)

    datos_limpios = pd.concat(mantenidos, ignore_index=True)
    registro_df = pd.DataFrame(registro).sort_values(['clase_original', 'clase_fina', 'archivo'])

    if not os.path.isdir(OUT):
        os.makedirs(OUT)
    datos_limpios.to_csv(salida, index=False)
    registro_df.to_csv(os.path.join(OUT, registro_nombre), index=False)

    # ---- resumen en consola -------------------------------------------------
    ln = '=' * 100
    descartados = registro_df[~registro_df.mantenido]

    print(ln); print('RESUMEN FASE 1.7 - LIMPIEZA'); print(ln)
    print('Archivos : %d -> %d  (descartados: %d)' % (n_archivos_in, datos_limpios.archivo.nunique(), len(descartados)))
    print('Muestras : %d -> %d  (descartadas: %d)' % (n_muestras_in, len(datos_limpios), n_muestras_in - len(datos_limpios)))

    print('\nDescartes por motivo primario:')
    print(descartados.motivo_descarte_primario.value_counts().to_string())

    print('\nHuecos temporales: %d muestras faltantes en total, %d imputadas (D1: siempre 0).'
          % (registro_df.muestras_en_huecos.sum(), 0))
    print('Archivos con mas de un segmento (huecos partidos): %d'
          % int((registro_df.n_segmentos > 1).sum()))

    print('\nArchivos con |a| fuera de %.1f m/s2 de %.2f (anotados, NO descartados por esto): %d'
          % (RANGO_ACEPTABLE_MAG, MAG_REF, int(registro_df.mag_fuera_de_rango.sum())))

    print('\nDuplicados de timestamp: 0 (medido en Fase 1.6). Tramos planos: 0. NaN: 0.')
    print('Saturacion: 0 muestras (el maximo del dataset, 45.3 m/s2 = 4.62 g, no llega al')
    print('  riel de +-4 g por eje; ver C-003 en notas del proyecto).')

    print('\nClases finales en datos_limpios.csv:')
    print(datos_limpios.clase.value_counts().to_string())

    print('\nGuardado en:')
    print('  %s' % salida)
    print('  %s' % os.path.join(OUT, registro_nombre))
    print(ln)


if __name__ == '__main__':
    main()
