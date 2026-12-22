"""
Fase 6 - Comparativa entre TODOS los experimentos (v1..v10). NO entrena nada.

Uso:   python src/12_comparativa.py

Lee outputs/resultados/<EXP>/ (los *_por_fold.csv, *_resumen.csv y config.json que dejan
06_svm_cv.py y 07_cnn_cv.py) de cada experimento que exista, y escribe:
    outputs/resultados/comparativa_experimentos.xlsx
        Resumen         una fila por experimento x modelo: que cambio, BA/F1-macro/MCC/
                        ROC-AUC/PR-AUC en sgkf5 (media +- desvio entre folds) y BA en logo
        Por clase       precision y recall por clase de cada experimento x modelo (sgkf5)
        Folds pareados  balanced accuracy por fold de sgkf5, un par de columnas (SVM/CNN) por
                        experimento — los folds son LOS MISMOS en todos (misma tupla vaca/fold
                        siempre), asi que se puede leer fila a fila como una mejora pareada
        Costo           tiempos de entrenamiento e inferencia, tamano, vectores de soporte /
                        parametros
        Hiperparametros cuantas veces gano cada kernel (SVM, por fold) y cada lr y batch (redes con
                        el protocolo nuevo, por fold y semilla), por experimento
    outputs/resultados/comparativa_experimentos.png
        balanced accuracy de SVM y CNN, v1 a v7, con barras de error; v6 marcada como
        configuracion final (bitácora, "Cierre de los experimentos — configuracion final: v6")

La columna 'Configuracion' de la hoja Resumen sale por codigo del config.json de cada experimento
(snapshot de lo que se entreno, no del config.py actual) con el formato "Ventana 5 s · Magnitud +
Aceleracion dinamica · 20 features"; los experimentos con el protocolo nuevo de la CNN lo marcan
("CNN con validacion cruzada interna"). Un experimento aparece cuando tiene *_sgkf5_por_fold.csv.
v10 (cruzado): SVM sobre la serie cruda aplanada y CNN-1D sobre las 20 features (carpeta cnn_literal).
v9 no reentrena la SVM: se muestra la de v1 (SVM_REUTILIZADA).
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as cfg

NOMBRE_MODELO = {'svm': 'SVM', 'cnn': 'CNN-1D', 'cnn_literal': 'CNN-1D'}
NOMBRE_CORTO = {'svm': 'SVM', 'cnn': 'CNN', 'cnn_literal': 'CNN'}   # encabezados angostos
COLOR_MODELO = {'svm': '#1f77b4', 'cnn': '#d62728', 'cnn_literal': '#d62728'}
EXPERIMENTO_FINAL = 'v6'
# v9 usa la SVM de v1 sin reentrenarla (bitácora, "Protocolo nuevo (v8–v10) — especificación")
SVM_REUTILIZADA = {'v9': 'v1'}
METRICAS_GLOBALES = [('balanced_accuracy', 'Balanced accuracy'), ('f1_macro', 'F1-macro'),
                     ('mcc', 'MCC'), ('roc_auc_macro', 'ROC-AUC macro'), ('pr_auc_macro', 'PR-AUC macro')]

# nombres para mostrar en Excel/gráfico (config.py y el resto del código siguen usando los cortos)
NOMBRE_SENAL = {'mag': 'Magnitud', 'din': 'Aceleración dinámica', 'cal_ang': 'Ángulo calibrado',
                'gir_din': 'Giroscopio'}

GLOSARIO = [
    ('sgkf5', 'StratifiedGroupKFold, 5 grupos de 2 vacas de test (esquema principal).'),
    ('logo', 'LeaveOneGroupOut, una vaca de test por vez.'),
    ('Magnitud', 'Módulo del vector de aceleración, |a| = sqrt(ax²+ay²+az²).'),
    ('Aceleración dinámica', 'Módulo de la aceleración sin el componente de gravedad (VeDBA).'),
    ('Ángulo calibrado', 'Ángulo entre el vector de aceleración y una referencia calibrada por vaca (caminata).'),
    ('Giroscopio', 'Módulo de la velocidad angular dinámica (equivalente de "Aceleración dinámica" para el giroscopio).'),
    ('ejes crudos', 'Los 3 ejes del acelerómetro (ax, ay, az) sin combinar en magnitud/ángulo.'),
    ('rotación 3D', 'Aumentación de datos: rotación aleatoria uniforme en 3D aplicada a los ejes crudos solo en entrenamiento.'),
    ('Balanced accuracy', 'Recall promedio entre las clases presentes (no se deja llevar por la clase mayoritaria).'),
    ('F1-macro', 'Promedio simple del F1 (precision/recall combinados) de cada clase.'),
    ('MCC', 'Matthews correlation coefficient: mide la calidad de la clasificación multiclase en [-1, 1].'),
    ('ROC-AUC', 'Área bajo la curva ROC, promedio macro entre clases (uno-contra-resto).'),
    ('PR-AUC', 'Área bajo la curva precision-recall, promedio macro entre clases (uno-contra-resto).'),
    ('CNN con validación cruzada interna', 'Protocolo de v8–v10: dentro de cada fold externo se hace una validación cruzada de 4 grupos de vacas sobre una grilla de lr × batch, se eligen la combinación y las épocas (promedio de las mejores) y se reentrena con las 8 vacas de entrenamiento.'),
    ('Kernel polinomial', 'v8 agrega a la grilla de la SVM el kernel polinomial (grado 2 y 3, C 0,1/1/10, coef0 = 1).'),
    ('CNN-1D con 20 features (v10)', 'En v10 la CNN-1D recibe como entrada las 20 features (las mismas de la SVM, puestas como una serie de 1 canal × 20 posiciones) en lugar de la serie de tiempo de la ventana.'),
    ('Serie aplanada', 'v10: SVM sobre los 4 canales × 50 muestras de la ventana puestos en fila (200 valores).'),
    ('Inferencia p95', 'El 95 % de las predicciones tarda menos que ese valor (mediana también se reporta aparte).'),
    ('Vectores de soporte', 'Cantidad de vectores de soporte de la SVM entrenada (proxy de tamaño/costo).'),
    ('Parámetros', 'Cantidad de parámetros entrenables de la CNN-1D (proxy de tamaño/costo).'),
]

# ---- estilos (mismos que 10_reporte.py) --------------------------------------
AZUL = PatternFill('solid', fgColor='1F3864')
GRIS = PatternFill('solid', fgColor='D9E1F2')
VERDE = PatternFill('solid', fgColor='D9EAD3')
FUENTE_H = Font(bold=True, color='FFFFFF')
FINA = Side(style='thin', color='BFBFBF')
BORDE = Border(left=FINA, right=FINA, top=FINA, bottom=FINA)
F3 = '0.000'


# ------------------------------------------------------------------ lectura --
_CONFIGS = {}


def config_de(exp):
    """config.json del experimento (snapshot de la configuracion con la que se entreno) o None."""
    if exp not in _CONFIGS:
        ruta = os.path.join(cfg.OUT_RESULTADOS_RAIZ, exp, 'config.json')
        if os.path.exists(ruta):
            with open(ruta, encoding='utf-8') as f:
                _CONFIGS[exp] = json.load(f)
        else:
            _CONFIGS[exp] = None
    return _CONFIGS[exp]


def modelos_de(exp):
    """Modelos del experimento: SVM + CNN-1D, salvo el cruzado (v10: SVM + redes sobre features)."""
    c = config_de(exp) or {}
    red = c.get('REDES_FEATURES')
    return ['svm'] + [m for m in red['modelos'] if m != 'mlp'] if red else ['svm', 'cnn']      # el MLP no se muestra


def experimentos_disponibles():
    raiz = cfg.OUT_RESULTADOS_RAIZ
    exps = sorted((d for d in os.listdir(raiz) if os.path.isdir(os.path.join(raiz, d))
                  and glob.glob(os.path.join(raiz, d, '*_sgkf5_por_fold.csv'))),
                 key=lambda s: (len(s), s))
    return exps


def cargar_por_fold(exp, modelo, esquema):
    ruta = os.path.join(cfg.OUT_RESULTADOS_RAIZ, exp, '%s_%s_por_fold.csv' % (modelo, esquema))
    if not os.path.exists(ruta) and modelo == 'svm' and exp in SVM_REUTILIZADA:
        ruta = os.path.join(cfg.OUT_RESULTADOS_RAIZ, SVM_REUTILIZADA[exp], '%s_%s_por_fold.csv' % (modelo, esquema))
    if not os.path.exists(ruta):
        return None
    df = pd.read_csv(ruta)
    df['vacas_test'] = df['vacas_test'].astype(str)
    return df


def stat(df, col):
    """(media, desvio) ENTRE FOLDS; la CNN promedia semillas dentro de cada fold antes."""
    if df is None or col not in df.columns:
        return np.nan, np.nan
    s = df.groupby('fold')[col].mean()
    return float(s.mean()), (float(s.std(ddof=1)) if s.count() > 1 else np.nan)


def txt(m, s, dec=3):
    if m is None or (isinstance(m, float) and np.isnan(m)):
        return '—'
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return '%.*f' % (dec, m)
    return '%.*f ± %.*f' % (dec, m, dec, s)


def num(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else x


def tiempo_entrenamiento(df):
    """(media, desvio) del tiempo total de entrenamiento por corrida. SVM y redes con el protocolo
    nuevo: busqueda de hiperparametros + ajuste final (reentreno); CNN con validacion simple: una
    sola corrida con early stopping."""
    if df is None:
        return np.nan, np.nan
    if 't_busqueda_s' in df.columns and df.t_busqueda_s.notna().any():
        return stat(df.assign(t=df.t_busqueda_s + df.t_ajuste_final_s), 't')
    return stat(df, 't_entrenamiento_s')


# --- columna "Configuracion": se genera por codigo (formato: "Ventana 5 s · Magnitud + ... · 20 features")
SEP = ' · '
NOMBRE_SENAL_ENTRADA = {
    'ejes_crudos': ['Ejes crudos'],
    'mag_din': ['Magnitud', 'Aceleración dinámica'],
    'mag_din_cal': ['Magnitud', 'Aceleración dinámica', 'Ángulo calibrado'],
    'mag_din_cal_gir': ['Magnitud', 'Aceleración dinámica', 'Ángulo calibrado', 'Giroscopio'],
}
NOMBRE_AUMENTACION = {'rotacion_so3': 'rotación 3D'}


def describir_config(exp, modelo):
    """Configuracion de (experimento, modelo), leida del config.json de ESE experimento (snapshot
    real de cuando corrio), no de config.py actual."""
    c = config_de(exp)
    if c is None:
        return '(sin config.json)'
    cnn = c.get('CNN', {})
    extra = c.get('SVM_FEATURES_EXTRA') or []
    partes = []
    w = c.get('VENTANA_MUESTRAS')
    if w:
        seg = w / (c.get('F_MUESTREO_HZ') or 10)
        partes.append('Ventana %s s' % ('%g' % seg).replace('.', ','))
    entrada = cnn.get('entrada') or 'ejes_crudos'          # ausente = antes de que existiera la clave
    senales = NOMBRE_SENAL_ENTRADA.get(entrada, [entrada])
    interna = cnn.get('protocolo') == 'cv_interna'
    n_feat = 20 + len(extra)
    if modelo == 'svm':
        if c.get('SVM_ENTRADA') == 'serie_cruda':
            partes.append(' + '.join(senales))
            partes.append('serie aplanada (%d valores)' % (cnn.get('canales_entrada', 4) * w))
        else:
            sen = ['Magnitud', 'Aceleración dinámica']          # las 20 inv_ salen de estas dos
            if any(f.startswith('cal_') for f in extra):
                sen.append('Ángulo calibrado')
            if any(f.startswith('gir_') for f in extra):
                sen.append('Giroscopio')
            partes.append(' + '.join(sen))
            partes.append('%d features' % n_feat)
        if any('poly' in b.get('kernel', []) for b in c.get('SVM_GRID', [])):
            partes.append('grilla con kernel polinomial')
        if exp in SVM_REUTILIZADA:
            partes.append('resultados de %s, sin reentrenar' % SVM_REUTILIZADA[exp])
    elif modelo == 'cnn':
        nombres = list(senales)
        if cnn.get('aumentacion'):
            nombres.append(NOMBRE_AUMENTACION.get(cnn['aumentacion'], cnn['aumentacion']))
        partes.append(' + '.join(nombres))
        if interna:
            partes.append('CNN con validación cruzada interna')
    elif modelo == 'cnn_literal':
        partes.append('%d features como entrada (1 canal × %d posiciones)' % (n_feat, n_feat))
        partes.append('CNN con validación cruzada interna')
    return SEP.join(partes)


# ------------------------------------------------------------- formato xlsx --
def titulo(ws, fila, texto, ncols, tam=12):
    c = ws.cell(row=fila, column=1, value=texto)
    c.font = Font(bold=True, size=tam)
    ws.merge_cells(start_row=fila, start_column=1, end_row=fila, end_column=ncols)


def encabezado(ws, fila, textos, col0=1):
    for j, t in enumerate(textos):
        c = ws.cell(row=fila, column=col0 + j, value=t)
        c.fill, c.font, c.border = AZUL, FUENTE_H, BORDE
        c.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)


def celda(ws, fila, col, valor, fmt=None, negrita=False, fondo=None, alinea=None):
    c = ws.cell(row=fila, column=col, value=valor)
    c.border = BORDE
    if fmt:
        c.number_format = fmt
    if negrita:
        c.font = Font(bold=True)
    if fondo:
        c.fill = fondo
    if alinea:
        c.alignment = Alignment(horizontal=alinea)
    return c


def nota(ws, fila, texto, ncols):
    c = ws.cell(row=fila, column=1, value=texto)
    c.font = Font(italic=True, color='595959')
    c.alignment = Alignment(wrap_text=True, vertical='top')
    ws.merge_cells(start_row=fila, start_column=1, end_row=fila, end_column=ncols)
    ws.row_dimensions[fila].height = 15 * max(1, int(len(texto) / (ncols * 14)) + 1)


def anchos(ws, dic):
    for col, w in dic.items():
        ws.column_dimensions[col].width = w


# --------------------------------------------------------------------- hojas --
def hoja_resumen(wb, exps, datos):
    ws = wb.active
    ws.title = 'Resumen'
    titulo(ws, 1, 'Comparativa de experimentos — %s a %s (StratifiedGroupKFold k=5, esquema principal)'
           % (exps[0], exps[-1]), 10, 14)
    ws.cell(row=2, column=1, value='BA/F1-macro/MCC/ROC-AUC/PR-AUC: media ± desvío entre folds, sgkf5. '
                                   '"BA logo": balanced accuracy media en LeaveOneGroupOut (complemento).')
    fila = 4
    encabezado(ws, fila, ['Experimento', 'Modelo', 'Configuración'] +
               [n for _, n in METRICAS_GLOBALES] + ['BA (logo)'])
    ws.row_dimensions[fila].height = 32
    fila += 1
    for exp in exps:
        for m in datos[exp]:
            df = datos[exp][m]['sgkf5']
            dfl = datos[exp][m]['logo']
            fondo = VERDE if exp == EXPERIMENTO_FINAL else None
            celda(ws, fila, 1, exp + (' (final)' if exp == EXPERIMENTO_FINAL else ''), negrita=True, fondo=fondo)
            celda(ws, fila, 2, NOMBRE_MODELO[m], fondo=fondo)
            c = celda(ws, fila, 3, describir_config(exp, m), fondo=fondo)
            c.alignment = Alignment(wrap_text=True, vertical='center')
            for j, (col, _) in enumerate(METRICAS_GLOBALES):
                celda(ws, fila, 4 + j, txt(*stat(df, col)), alinea='center', fondo=fondo)
            celda(ws, fila, 4 + len(METRICAS_GLOBALES), txt(*stat(dfl, 'balanced_accuracy')), alinea='center', fondo=fondo)
            fila += 1
    fila += 1
    nota(ws, fila, 'Fila resaltada: configuración final adoptada (bitácora, "Cierre de los experimentos — '
                   'configuración final: v6"). Con 10 vacas y Resting saliendo de 10 grabaciones, el desvío '
                   'entre folds es alto por diseño del dataset: una diferencia menor que el desvío no es una '
                   'diferencia establecida.', 10)
    anchos(ws, {'A': 14, 'B': 13, 'C': 90, 'D': 16, 'E': 13, 'F': 13, 'G': 13, 'H': 13, 'I': 17.5})
    ws.freeze_panes = 'A5'


def hoja_por_clase(wb, exps, datos):
    ws = wb.create_sheet('Por clase')
    titulo(ws, 1, 'Precision y recall por clase — sgkf5, media ± desvío entre folds', 10, 14)
    fila = 3
    encabezado(ws, fila, ['Experimento', 'Modelo'] +
               ['%s\n%s' % (c, m) for c in cfg.CLASES for m in ('precision', 'recall')])
    ws.row_dimensions[fila].height = 30
    fila += 1
    for exp in exps:
        for m in datos[exp]:
            df = datos[exp][m]['sgkf5']
            fondo = VERDE if exp == EXPERIMENTO_FINAL else None
            celda(ws, fila, 1, exp, negrita=True, fondo=fondo)
            celda(ws, fila, 2, NOMBRE_MODELO[m], fondo=fondo)
            col = 3
            for c in cfg.CLASES:
                celda(ws, fila, col, txt(*stat(df, 'precision_%s' % c)), alinea='center', fondo=fondo)
                celda(ws, fila, col + 1, txt(*stat(df, 'recall_%s' % c)), alinea='center', fondo=fondo)
                col += 2
            fila += 1
    fila += 1
    nota(ws, fila, 'Una clase ausente en el test de un fold no cuenta para ese fold. Esquema sgkf5 (principal); '
                   'logo queda solo en la hoja Resumen (su balanced accuracy).', 10)
    anchos(ws, {'A': 14, 'B': 13})
    for col in 'CDEFGHIJ':
        ws.column_dimensions[col].width = 13
    ws.freeze_panes = 'C4'


def hoja_folds_pareados(wb, exps, datos):
    ws = wb.create_sheet('Folds pareados')
    columnas = [(exp, m) for exp in exps for m in datos[exp]]
    titulo(ws, 1, 'Balanced accuracy por fold — sgkf5 (los folds son los mismos en todos los experimentos)', 2 + len(columnas), 14)
    fila = 3
    encabezado(ws, fila, ['Fold', 'Vacas de test'] + ['%s\n%s' % (exp, NOMBRE_CORTO[m]) for exp, m in columnas])
    ws.row_dimensions[fila].height = 30
    fila += 1
    ref = datos[exps[0]]['svm']['sgkf5']
    folds = sorted(ref.fold.unique())
    for k in folds:
        vacas = ref[ref.fold == k].vacas_test.iloc[0]
        celda(ws, fila, 1, int(k), alinea='center')
        celda(ws, fila, 2, vacas)
        col = 3
        for exp, m in columnas:
            df = datos[exp][m]['sgkf5']
            if df is None:
                celda(ws, fila, col, None, alinea='center')
            else:
                v = df[df.fold == k].balanced_accuracy.mean()   # promedia semillas si es CNN
                fondo = VERDE if exp == EXPERIMENTO_FINAL else None
                celda(ws, fila, col, num(round(float(v), 3)) if not np.isnan(v) else None,
                     F3, alinea='center', fondo=fondo)
            col += 1
        fila += 1
    # fila de promedio
    celda(ws, fila, 1, 'Media', negrita=True)
    col = 3
    for exp, m in columnas:
        mm, _ = stat(datos[exp][m]['sgkf5'], 'balanced_accuracy')
        celda(ws, fila, col, num(round(mm, 3)) if not np.isnan(mm) else None, F3, negrita=True, alinea='center')
        col += 1
    fila += 2
    nota(ws, fila, 'Cada fila es el MISMO fold (misma vaca/vacas de test) en los %d experimentos: se puede leer '
                   'columna a columna como una mejora pareada, no solo comparar promedios. Las redes promedian '
                   'sus 3 semillas antes de mostrar el valor del fold. v9 SVM es la de v1 (no se reentrena).'
         % len(exps), 2 + len(columnas))
    anchos(ws, {'A': 7, 'B': 16})
    from openpyxl.utils import get_column_letter
    for j in range(3, 3 + len(columnas)):
        ws.column_dimensions[get_column_letter(j)].width = 10
    ws.freeze_panes = 'C4'


def hoja_costo(wb, exps, datos):
    ws = wb.create_sheet('Costo')
    titulo(ws, 1, 'Costo computacional — sgkf5, media ± desvío entre folds', 8, 14)
    fila = 3
    encabezado(ws, fila, ['Experimento', 'Modelo', 'Entrenamiento\npor fold (s)', 'Inferencia\nmediana (ms)',
               'Inferencia\np95 (ms)', 'Tamaño\nnativo (KB)', 'Tamaño\nONNX (KB)', 'Vect. soporte /\nParámetros'])
    ws.row_dimensions[fila].height = 32
    fila += 1
    for exp in exps:
        for m in datos[exp]:
            df = datos[exp][m]['sgkf5']
            fondo = VERDE if exp == EXPERIMENTO_FINAL else None
            celda(ws, fila, 1, exp, negrita=True, fondo=fondo)
            celda(ws, fila, 2, NOMBRE_MODELO[m], fondo=fondo)
            if df is None:
                fila += 1
                continue
            tt, ts = tiempo_entrenamiento(df)
            if m == 'svm':
                vs, _ = stat(df, 'n_vectores_soporte')
                extra = '%.0f' % vs if not np.isnan(vs) else '—'
            else:
                np_, _ = stat(df, 'n_parametros')
                extra = '%.0f' % np_ if not np.isnan(np_) else '—'
            celda(ws, fila, 3, txt(tt, ts, dec=1), alinea='center', fondo=fondo)
            celda(ws, fila, 4, txt(*stat(df, 'inferencia_ms_mediana')), alinea='center', fondo=fondo)
            celda(ws, fila, 5, txt(*stat(df, 'inferencia_ms_p95')), alinea='center', fondo=fondo)
            celda(ws, fila, 6, txt(*stat(df, 'tamano_kb_nativo'), dec=1), alinea='center', fondo=fondo)
            celda(ws, fila, 7, txt(*stat(df, 'tamano_kb_onnx'), dec=1), alinea='center', fondo=fondo)
            celda(ws, fila, 8, extra, alinea='center', fondo=fondo)
            fila += 1
    fila += 1
    nota(ws, fila, 'SVM: entrenamiento = búsqueda de hiperparámetros + ajuste final. Redes con validación simple '
                   '(v1–v7): una semilla, hasta el early stopping (se entrenan 3 veces por fold, una por semilla). '
                   'Redes con validación cruzada interna (v8–v10): búsqueda en la grilla lr × batch + reentreno, '
                   'una semilla. Inferencia: camino completo desde la señal cruda, batch de 1 (en las redes sobre '
                   'features de v10 incluye calcular las 20 features). v9 SVM = la de v1 (no se reentrena). Los '
                   'tiempos solo son comparables entre corridas hechas una por vez, sin otra carga pesada en la PC.', 8)
    anchos(ws, {'A': 14, 'B': 9, 'C': 15, 'D': 14, 'E': 12, 'F': 12, 'G': 12, 'H': 16})
    ws.freeze_panes = 'A4'


def hoja_glosario(wb):
    ws = wb.create_sheet('Glosario')
    titulo(ws, 1, 'Glosario de términos', 2, 14)
    fila = 3
    encabezado(ws, fila, ['Término', 'Qué significa'])
    fila += 1
    for term, desc in GLOSARIO:
        celda(ws, fila, 1, term, negrita=True)
        c = celda(ws, fila, 2, desc)
        c.alignment = Alignment(wrap_text=True, vertical='top')
        fila += 1
    anchos(ws, {'A': 20, 'B': 90})
    ws.freeze_panes = 'A4'


def _cargar_folds_resumen():
    ruta = os.path.join(cfg.OUT_FOLDS, 'folds_resumen.csv')
    if not os.path.exists(ruta):
        return None
    df = pd.read_csv(ruta)
    df['vacas_test'] = df['vacas_test'].astype(str)
    return df


def hoja_folds(wb):
    ws = wb.create_sheet('Folds')
    df = _cargar_folds_resumen()
    if df is None:
        titulo(ws, 1, 'Folds', 2, 14)
        nota(ws, 3, 'No se encontró %s' % os.path.join('outputs', 'folds', 'folds_resumen.csv'), 2)
        return

    todas_vacas = set()
    for v in df.vacas_test:
        todas_vacas.update(v.split())

    cols_clase = ['test_%s' % c for c in cfg.CLASES]

    titulo(ws, 1, 'Folds — sgkf5 (esquema principal)', 3 + len(cfg.CLASES), 14)
    fila = 3
    encabezado(ws, fila, ['Fold', 'Vacas de test', 'Vacas de entrenamiento'] +
               ['Ventanas en test\n%s' % c for c in cfg.CLASES])
    ws.row_dimensions[fila].height = 30
    fila += 1
    d = df[df.esquema == 'sgkf5'].sort_values('fold')
    for _, r in d.iterrows():
        vt = set(r.vacas_test.split())
        vtr = sorted(todas_vacas - vt)
        celda(ws, fila, 1, int(r.fold), alinea='center')
        celda(ws, fila, 2, r.vacas_test)
        celda(ws, fila, 3, ' '.join(vtr))
        for j, col in enumerate(cols_clase):
            celda(ws, fila, 4 + j, int(r[col]), alinea='center')
        fila += 1
    fila += 1
    nota(ws, fila, '5 vueltas: en cada una entrenan 4 grupos (8 vacas) y se evalúa en 1 grupo (2 vacas); cada '
                   'vaca es test una sola vez; se reporta media ± desvío de las 5 vueltas.', 3 + len(cfg.CLASES))
    fila += 2

    titulo(ws, fila, 'Folds — logo (complemento, una vaca de test por vez)', 3 + len(cfg.CLASES), 14)
    fila += 2
    encabezado(ws, fila, ['Fold', 'Vaca de test', 'Vacas de entrenamiento'] +
               ['Ventanas en test\n%s' % c for c in cfg.CLASES])
    ws.row_dimensions[fila].height = 30
    fila += 1
    d = df[df.esquema == 'logo'].sort_values('fold')
    for _, r in d.iterrows():
        vt = set(r.vacas_test.split())
        vtr = sorted(todas_vacas - vt)
        celda(ws, fila, 1, int(r.fold), alinea='center')
        celda(ws, fila, 2, r.vacas_test)
        celda(ws, fila, 3, ' '.join(vtr))
        for j, col in enumerate(cols_clase):
            celda(ws, fila, 4 + j, int(r[col]), alinea='center')
        fila += 1
    fila += 1
    nota(ws, fila, '10 vueltas: en cada una entrenan 9 vacas y se evalúa en 1 vaca; cada vaca es test una sola '
                   'vez; se reporta media ± desvío de las 10 vueltas.', 3 + len(cfg.CLASES))

    anchos(ws, {'A': 7, 'B': 18, 'C': 46})
    for j in range(4, 4 + len(cfg.CLASES)):
        from openpyxl.utils import get_column_letter
        ws.column_dimensions[get_column_letter(j)].width = 14


def _elegidos(df):
    """Lista de dicts con la combinacion elegida de cada fila de por_fold.csv (columna 'hiperparametros')."""
    out = []
    if df is None or 'hiperparametros' not in df.columns:
        return out
    for x in df.hiperparametros:
        try:
            out.append(json.loads(x))
        except (TypeError, ValueError):
            pass
    return out


def _num_es(v, dec=4):
    """0.01 -> '0,01'; 0.0001 -> '0,0001'; 32 -> '32'."""
    return ('%.*f' % (dec, v)).rstrip('0').rstrip('.').replace('.', ',') if isinstance(v, float) else str(v)


def hoja_hiperparametros(wb, exps, datos):
    ws = wb.create_sheet('Hiperparámetros')
    # ---- SVM: kernel ganador de la busqueda de cada fold
    kernels = ['rbf', 'linear', 'poly']
    titulo(ws, 1, 'Hiperparámetros elegidos — cuántas veces ganó cada opción (sgkf5)', 10, 14)
    ws.cell(row=3, column=1, value='SVM — kernel elegido por la búsqueda en grilla de cada fold').font = Font(bold=True)
    fila = 4
    encabezado(ws, fila, ['Experimento', 'Folds'] + kernels)
    fila += 1
    for exp in exps:
        el = _elegidos(datos[exp].get('svm', {}).get('sgkf5') if 'svm' in datos[exp] else None)
        if not el:
            continue
        fondo = VERDE if exp == EXPERIMENTO_FINAL else None
        celda(ws, fila, 1, exp + (' (SVM de v1)' if exp in SVM_REUTILIZADA else ''), negrita=True, fondo=fondo)
        celda(ws, fila, 2, len(el), '0', alinea='center', fondo=fondo)
        for j, k in enumerate(kernels):
            celda(ws, fila, 3 + j, sum(1 for h in el if h.get('kernel') == k), '0', alinea='center', fondo=fondo)
        fila += 1
    fila += 1
    # ---- redes con el protocolo nuevo: lr y batch elegidos por (fold, semilla)
    ws.cell(row=fila, column=1, value='Redes (protocolo con validación cruzada interna, v8–v10) — lr y batch elegidos '
                                       'en cada fold y semilla').font = Font(bold=True)
    fila += 1
    lrs, batches = set(), set()
    filas_red = []
    for exp in exps:
        for m in datos[exp]:
            if m == 'svm':
                continue
            el = [h for h in _elegidos(datos[exp][m]['sgkf5']) if 'epocas' in h]       # solo protocolo nuevo
            if not el:
                continue
            filas_red.append((exp, m, el))
            lrs |= {h['lr'] for h in el}
            batches |= {h['batch'] for h in el}
    lrs, batches = sorted(lrs, reverse=True), sorted(batches)
    if not filas_red:
        ws.cell(row=fila, column=1, value='(todavía no hay resultados con el protocolo nuevo)')
        fila += 1
    else:
        encabezado(ws, fila, ['Experimento', 'Modelo', 'Corridas\n(fold × semilla)'] +
                   ['lr\n%s' % _num_es(v) for v in lrs] + ['batch\n%s' % v for v in batches] +
                   ['Épocas elegidas\n(media)'])
        ws.row_dimensions[fila].height = 32
        fila += 1
        for exp, m, el in filas_red:
            fondo = VERDE if exp == EXPERIMENTO_FINAL else None
            celda(ws, fila, 1, exp, negrita=True, fondo=fondo)
            celda(ws, fila, 2, NOMBRE_MODELO[m], fondo=fondo)
            celda(ws, fila, 3, len(el), '0', alinea='center', fondo=fondo)
            col = 4
            for v in lrs:
                celda(ws, fila, col, sum(1 for h in el if h['lr'] == v), '0', alinea='center', fondo=fondo)
                col += 1
            for v in batches:
                celda(ws, fila, col, sum(1 for h in el if h['batch'] == v), '0', alinea='center', fondo=fondo)
                col += 1
            celda(ws, fila, col, round(float(np.mean([h['epocas'] for h in el])), 1), '0.0', alinea='center', fondo=fondo)
            fila += 1
    fila += 1
    nota(ws, fila, 'SVM: una combinación ganadora por fold (5 folds); si la grilla tiene poco soporte en un kernel nunca gana. '
                   'Redes: una combinación por fold y semilla (15 corridas); lr y batch se cuentan por separado. Las redes '
                   'de v1–v7 usaron lr 0,001 y batch 64 fijos, por eso no aparecen. El detalle de cada fold y semilla '
                   '(también las épocas) está en la hoja "Por fold" del reporte de cada experimento (10_reporte.py).', 10)
    anchos(ws, {'A': 20, 'B': 13, 'C': 14, 'D': 11, 'E': 11, 'F': 11, 'G': 11, 'H': 11, 'I': 11, 'J': 16})


# ---------------------------------------------------------------- terminal --
def resumen_terminal(exps, datos):
    ln = '=' * 100
    print('\n' + ln); print('COMPARATIVA DE EXPERIMENTOS — %s' % ', '.join(exps)); print(ln)
    print('%-6s %-11s %-60s %-18s %-18s' % ('exp', 'modelo', 'configuración', 'BA sgkf5', 'BA logo'))
    for exp in exps:
        for m in datos[exp]:
            ba_s = txt(*stat(datos[exp][m]['sgkf5'], 'balanced_accuracy'))
            ba_l = txt(*stat(datos[exp][m]['logo'], 'balanced_accuracy'))
            marca = ' *FINAL*' if exp == EXPERIMENTO_FINAL and m == 'svm' else ''
            print('%-6s %-11s %-60s %-18s %-18s%s' % (exp, NOMBRE_MODELO[m], describir_config(exp, m)[:60],
                                                       ba_s, ba_l, marca))
    print(ln)


# ------------------------------------------------------------------- grafico --
def graficar(exps, datos, ruta):
    """Barras agrupadas por experimento (un color por modelo; v10 tiene tres modelos, el resto dos),
    con barras de error = desvio entre folds; la configuracion final (v6) va resaltada."""
    ancho = 0.26
    fig, ax = plt.subplots(figsize=(max(7.0, 1.5 * len(exps)), 5.0))
    etiquetados = set()
    for i, exp in enumerate(exps):
        modelos = list(datos[exp])
        for j, m in enumerate(modelos):
            mm, ss = stat(datos[exp][m]['sgkf5'], 'balanced_accuracy')
            if np.isnan(mm):
                continue
            x = i + (j - (len(modelos) - 1) / 2) * ancho
            ax.bar(x, mm, ancho, yerr=0.0 if np.isnan(ss) else ss, capsize=3, color=COLOR_MODELO[m],
                   label=NOMBRE_MODELO[m] if NOMBRE_MODELO[m] not in etiquetados else None)
            etiquetados.add(NOMBRE_MODELO[m])
    if EXPERIMENTO_FINAL in exps:
        i = exps.index(EXPERIMENTO_FINAL)
        ax.axvspan(i - 0.5, i + 0.5, color='gold', alpha=0.15, zorder=0)
        ax.text(i, 1.02, 'configuración final', ha='center', fontsize=9, color='#7a5c00')
    ax.set_xticks(np.arange(len(exps))); ax.set_xticklabels(exps)
    ax.set_ylabel('Balanced accuracy')
    ax.set_ylim(0, 1.08)
    ax.set_title('Balanced accuracy por experimento — StratifiedGroupKFold k=5\n(media ± desvío entre folds)')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(ruta, dpi=160)
    plt.close(fig)


# --------------------------------------------------------------------- main --
def main():
    exps = experimentos_disponibles()
    if not exps:
        sys.exit('No hay ningún experimento con svm_sgkf5_por_fold.csv en %s' % cfg.OUT_RESULTADOS_RAIZ)
    print('Experimentos encontrados: %s' % ', '.join(exps))

    datos = {exp: {m: {esq: cargar_por_fold(exp, m, esq) for esq in cfg.ESQUEMAS} for m in modelos_de(exp)}
             for exp in exps}
    faltantes = [(exp, m) for exp in exps for m in datos[exp] if datos[exp][m]['sgkf5'] is None]
    if faltantes:
        print('AVISO: sin datos de sgkf5 para: %s' % faltantes)

    wb = Workbook()
    hoja_resumen(wb, exps, datos)
    hoja_por_clase(wb, exps, datos)
    hoja_folds_pareados(wb, exps, datos)
    hoja_costo(wb, exps, datos)
    hoja_folds(wb)
    hoja_hiperparametros(wb, exps, datos)
    hoja_glosario(wb)
    ruta_xlsx = os.path.join(cfg.OUT_RESULTADOS_RAIZ, 'comparativa_experimentos.xlsx')
    wb.save(ruta_xlsx)

    ruta_png = os.path.join(cfg.OUT_RESULTADOS_RAIZ, 'comparativa_experimentos.png')
    graficar(exps, datos, ruta_png)

    resumen_terminal(exps, datos)
    print('\nGuardado:')
    print('  %s' % os.path.relpath(ruta_xlsx, cfg.BASE))
    print('  %s' % os.path.relpath(ruta_png, cfg.BASE))


if __name__ == '__main__':
    main()
