"""
Fase 1.5 - Unificacion (sin limpieza).

Lee los 441 CSV de 'Data sets 1 Github/' y los consolida en una unica tabla
en formato largo. NO modifica ningun archivo original. NO limpia, NO interpola,
NO descarta nada: eso es la fase siguiente.

Uso:
    python src/01_unificar.py                    # datos_unificados.csv (acelerometro solo, v1-v5)
    python src/01_unificar.py --con-giroscopio    # datos_unificados_gir.csv (+ BNO055_GX/GY/GZ, v6)

Con '--con-giroscopio' NO se pisa 'datos_unificados.csv': sale un archivo aparte
(bitácora, "Orientacion calibrada y giroscopio — sonda y especificacion", v6).

Salida: datos_unificados.csv (o datos_unificados_gir.csv)
    time    - timestamp original, string ISO 'YYYY-MM-DD HH:MM:SS.d' (decimas)
    ax,ay,az- BNO055_AX/AY/AZ en m/s2
    gx,gy,gz- BNO055_GX/GY/GZ en grados/s (solo con --con-giroscopio)
    clase   - Walking | Grazing | Resting | Misc
    vaca    - ID de vaca (campo indice 2 del nombre de archivo)
    archivo - nombre del CSV de origen
"""
import argparse
import os
import glob
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DS1 = os.path.join(BASE, 'data', 'Data sets 1 Github')

# carpeta -> etiqueta de clase
CARPETAS = {
    'Walking': 'Walking',
    'Grazing': 'Grazing',
    'Resting': 'Resting',
    'Miscellaneous behaviors': 'Misc',
}

COLS_ACC = ['Time', 'BNO055_AX', 'BNO055_AY', 'BNO055_AZ']
NOMBRES_ACC = ['time', 'ax', 'ay', 'az']
COLS_GIR = COLS_ACC + ['BNO055_GX', 'BNO055_GY', 'BNO055_GZ']
NOMBRES_GIR = NOMBRES_ACC + ['gx', 'gy', 'gz']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--con-giroscopio', action='store_true',
                    help='agrega BNO055_GX/GY/GZ y escribe datos_unificados_gir.csv (no pisa el original)')
    con_gir = ap.parse_args().con_giroscopio

    cols, nombres = (COLS_GIR, NOMBRES_GIR) if con_gir else (COLS_ACC, NOMBRES_ACC)
    salida = os.path.join(BASE, 'datos_unificados_gir.csv' if con_gir else 'datos_unificados.csv')

    partes = []
    for carpeta, clase in CARPETAS.items():
        archivos = sorted(glob.glob(os.path.join(DS1, carpeta, '*.csv')))
        print('%-25s %3d archivos' % (carpeta, len(archivos)))
        for ruta in archivos:
            nombre = os.path.basename(ruta)
            # {id}_{Clase}_{vaca}_{fecha}_{hora}.csv  -> vaca = indice 2
            vaca = nombre.split('_')[2]

            df = pd.read_csv(ruta, usecols=cols)
            df.columns = nombres
            df['clase'] = clase
            df['vaca'] = vaca
            df['archivo'] = nombre
            partes.append(df)

    datos = pd.concat(partes, ignore_index=True)
    datos.to_csv(salida, index=False)

    print('\nFilas totales : %d' % len(datos))
    print('Archivos      : %d' % datos.archivo.nunique())
    print('Vacas         : %d  %s' % (datos.vaca.nunique(), sorted(datos.vaca.unique())))
    print('Columnas      : %s' % list(datos.columns))
    print('\nFilas por clase:')
    print(datos.clase.value_counts().to_string())
    print('\nGuardado en: %s' % salida)


if __name__ == '__main__':
    main()
