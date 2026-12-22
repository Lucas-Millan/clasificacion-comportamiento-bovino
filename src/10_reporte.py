"""
Fase 6 - Reporte de resultados de un experimento en Excel. NO entrena nada ni modifica resultados.

Uso:   python src/10_reporte.py                       # el experimento de config.EXPERIMENTO
       python src/10_reporte.py --experimento v1      # uno anterior

Lee outputs/resultados/<EXPERIMENTO>/ (los *_por_fold.csv y *_confusion_acumulada.json que dejan
06_svm_cv.py, 07_cnn_cv.py y 13_redes_features_cv.py) y escribe ahi mismo reporte_<EXPERIMENTO>.xlsx
con las hojas (los modelos son los que tengan resultados: SVM y CNN-1D; en v10 la CNN-1D recibe las 20 features):
    Resumen                 modelos lado a lado, media +- desvio entre folds, por esquema
    Por clase               precision / recall / F1 por clase
    Por fold                cada fold (y semilla) con vacas de test, soporte por clase y los
                            hiperparametros elegidos (SVM: por fold; redes: por fold y semilla)
    Matrices de confusion   matriz acumulada normalizada por fila, en %, con escala de color
    Costo                   tiempos de entrenamiento e inferencia, tamano, diferencia % entre modelos
y un resumen corto por terminal.

Convenciones (las mismas que outputs/resultados/*_resumen.csv):
  - Media y desvio (ddof=1) ENTRE FOLDS. En la CNN se promedian primero las semillas dentro de
    cada fold; el desvio entre semillas va aparte.
  - Las metricas macro y por clase solo cuentan las clases presentes en el test de cada fold.
  - Diferencia % = (CNN - SVM) / SVM * 100 (solo si el experimento tiene SVM y CNN-1D).
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as cfg

MODELOS = ['svm', 'cnn', 'cnn_literal']                 # los que tengan resultados en el experimento
NOMBRE = {'svm': 'SVM', 'cnn': 'CNN-1D', 'cnn_literal': 'CNN-1D'}      # v10: la CNN-1D con las 20 features
NOMBRE_CORTO = {'svm': 'SVM', 'cnn': 'CNN', 'cnn_literal': 'CNN'}
ESQUEMAS = {'sgkf5': 'StratifiedGroupKFold k=5 (esquema principal)',
            'logo': 'LeaveOneGroupOut, 10 folds (complemento)'}
METRICAS_GLOBALES = [('balanced_accuracy', 'Balanced accuracy'), ('f1_macro', 'F1-macro'), ('mcc', 'MCC'),
                     ('roc_auc_macro', 'ROC-AUC macro'), ('pr_auc_macro', 'PR-AUC macro')]
METRICAS_CLASE = [('precision', 'Precision'), ('recall', 'Recall'), ('f1', 'F1')]

# ---- estilos ------------------------------------------------------------------
AZUL = PatternFill('solid', fgColor='1F3864')
GRIS = PatternFill('solid', fgColor='D9E1F2')
FUENTE_H = Font(bold=True, color='FFFFFF')
FINA = Side(style='thin', color='BFBFBF')
BORDE = Border(left=FINA, right=FINA, top=FINA, bottom=FINA)
F3 = '0.000'
FDIF = '+0.000;-0.000;0.000'
FPCT = '+0.0"%";-0.0"%";0.0"%"'


# ----------------------------------------------------------------- lectura --
def cargar(carpeta, modelo, esquema):
    ruta = os.path.join(carpeta, '%s_%s_por_fold.csv' % (modelo, esquema))
    if not os.path.exists(ruta):
        return None
    df = pd.read_csv(ruta)
    df['vacas_test'] = df['vacas_test'].astype(str)
    return df


def stat(df, col):
    """(media, desvio, n) ENTRE FOLDS; la CNN promedia semillas dentro de cada fold antes."""
    if df is None or col not in df.columns:
        return np.nan, np.nan, 0
    s = df.groupby('fold')[col].mean()
    return float(s.mean()), (float(s.std(ddof=1)) if s.count() > 1 else np.nan), int(s.count())


def sd_semillas(df, col):
    if df is None or df.semilla.nunique() < 2 or col not in df.columns:
        return np.nan
    return float(df.groupby('semilla')[col].mean().std(ddof=1))


def txt(m, s, n=None, dec=3):
    if m is None or np.isnan(m):
        return '—'
    if s is None or np.isnan(s):
        return '%.*f' % (dec, m)
    return '%.*f ± %.*f' % (dec, m, dec, s)


def presentes(datos, esq):
    return [m for m in MODELOS if datos[esq][m] is not None]


def tiempo_total(df):
    """Entrenamiento por corrida: busqueda + ajuste final (SVM y redes con el protocolo nuevo) o la
    corrida unica con early stopping (redes con validacion simple, v1-v7)."""
    if df is None:
        return np.nan, np.nan, 0
    if 't_busqueda_s' in df.columns and df.t_busqueda_s.notna().any():
        return stat(df.assign(t=df.t_busqueda_s + df.t_ajuste_final_s), 't')
    return stat(df, 't_entrenamiento_s')


def hiperparametros(modelo, r):
    """(texto, lr, batch, epocas) de la combinacion elegida en esa fila de por_fold.csv.
    SVM: texto 'rbf C=10 gamma=0.001' / 'poly grado=2 C=1 gamma=scale coef0=1'. Redes con el protocolo nuevo
    (v8+): lr, batch y epocas elegidas. Redes con validacion simple (v1-v7): lr y batch fijos de la
    configuracion; epocas = la mejor epoca del early stopping."""
    try:
        h = json.loads(r['hiperparametros'])
    except (KeyError, TypeError, ValueError):
        return None, None, None, None
    if modelo == 'svm':
        etiqueta = {'degree': 'grado', 'C': 'C', 'gamma': 'gamma', 'coef0': 'coef0'}
        partes = ['%s=%s' % (etiqueta[k], h[k]) for k in ('degree', 'C', 'gamma', 'coef0') if k in h]
        return ' '.join([str(h.get('kernel', '?'))] + partes), None, None, None
    if 'epocas' in h:
        return None, h.get('lr'), h.get('batch'), h.get('epocas')
    return None, h.get('lr'), h.get('batch'), num(r['mejor_epoca']) if 'mejor_epoca' in r else None


def dif_pct(cnn, svm):
    return np.nan if (svm is None or np.isnan(svm) or svm == 0 or np.isnan(cnn)) else (cnn - svm) / svm * 100


def num(x):
    """Celda numerica: NaN -> vacia."""
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else x


def texto_ventaneo(entorno):
    """Linea con el tamano de ventana con que se generaron los datos de este experimento
    (config.VENTANA_MUESTRAS/PASO_MUESTRAS/F_MUESTREO_HZ, leidos de su entorno.json)."""
    c = (entorno or {}).get('config', {})
    w, s, hz = c.get('VENTANA_MUESTRAS'), c.get('PASO_MUESTRAS'), c.get('F_MUESTREO_HZ')
    if not w or not s or not hz:
        return 'Ventaneo: sin datos (no se encontró entorno.json de este experimento).'
    return ('Ventaneo: %d muestras (%.1f s) a %d Hz, paso %d muestras (%.0f%% de solapamiento).'
            % (w, w / hz, hz, s, 100 * (1 - s / w)))


def verificar_contra_resumen(carpeta, modelo, esquema, df):
    """Cruza las estadisticas recalculadas con las que dejo agregar_resultados()."""
    ruta = os.path.join(carpeta, '%s_%s_resumen.csv' % (modelo, esquema))
    if not os.path.exists(ruta):
        return
    r = pd.read_csv(ruta).set_index('metrica')
    for col, _ in METRICAS_GLOBALES:
        m, s, _n = stat(df, col)
        if abs(m - r.loc[col, 'media_folds']) > 1e-9 or abs(s - r.loc[col, 'sd_folds']) > 1e-9:
            print('AVISO: %s/%s/%s no coincide con %s' % (modelo, esquema, col, os.path.basename(ruta)))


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
def hoja_resumen(wb, exp, meta_exp, entorno, datos):
    ws = wb.active
    ws.title = 'Resumen'
    titulo(ws, 1, 'Reporte de resultados — experimento %s' % exp, 5, 14)
    linea = 'Huella de configuración: %s' % meta_exp.get('huella_config', '?')[:12]
    if meta_exp.get('fecha'):
        linea += '  ·  registrado %s' % meta_exp['fecha']
    ws.cell(row=2, column=1, value=linea)
    # el MLP de v10 no se muestra: se saca del texto registrado (experimentos.csv queda intacto)
    cambio = '; '.join(x for x in (meta_exp.get('cambio_respecto_anterior') or '').split('; ') if 'mlp' not in x.lower())
    ws.cell(row=3, column=1, value='Cambio respecto del anterior: %s' % (cambio or '—'))
    ws.cell(row=4, column=1, value=texto_ventaneo(entorno))
    fila = 6
    ncols_max = 5
    for esq, desc in ESQUEMAS.items():
        ms = presentes(datos, esq)
        if not ms:
            continue
        con_dif = 'svm' in ms and 'cnn' in ms
        redes = [m for m in ms if m != 'svm']
        ncols = 1 + len(ms) + int(con_dif) + len(redes)
        ncols_max = max(ncols_max, ncols)
        titulo(ws, fila, '%s — %s' % (esq, desc), ncols)
        fila += 1
        encabezado(ws, fila, ['Métrica'] + [NOMBRE[m] for m in ms] +
                   (['Diferencia\n(CNN − SVM)'] if con_dif else []) +
                   ['Desvío entre\nsemillas (%s)' % NOMBRE_CORTO[m] for m in redes])
        ws.row_dimensions[fila].height = 32
        fila += 1
        for col, nombre in METRICAS_GLOBALES:
            celda(ws, fila, 1, nombre, negrita=True, fondo=GRIS)
            medias = {}
            for j, m in enumerate(ms):
                mm, sm, _ = stat(datos[esq][m], col)
                medias[m] = mm
                celda(ws, fila, 2 + j, txt(mm, sm), alinea='center')
            c = 2 + len(ms)
            if con_dif:
                ok = not (np.isnan(medias['svm']) or np.isnan(medias['cnn']))
                celda(ws, fila, c, num(medias['cnn'] - medias['svm']) if ok else None, FDIF, alinea='center')
                c += 1
            for m in redes:
                celda(ws, fila, c, num(sd_semillas(datos[esq][m], col)), F3, alinea='center')
                c += 1
            fila += 1
        ref = datos[esq][ms[0]]
        celda(ws, fila, 1, 'Clases presentes en el test (por fold)', negrita=True, fondo=GRIS)
        rango = '%d–%d' % (ref.groupby('fold').n_clases_presentes.first().min(),
                           ref.groupby('fold').n_clases_presentes.first().max())
        for c in range(2, ncols + 1):
            celda(ws, fila, c, rango if c < 2 + len(ms) else None, alinea='center')
        fila += 1
        celda(ws, fila, 1, 'Folds', negrita=True, fondo=GRIS)
        for c in range(2, ncols + 1):
            j = c - 2
            celda(ws, fila, c, (stat(datos[esq][ms[j]], 'balanced_accuracy')[2] or None) if j < len(ms) else None,
                  '0', alinea='center')
        fila += 2
    nota(ws, fila, 'Media ± desvío estándar (ddof=1) entre folds, sobre el test de cada fold. En las redes se promedian '
                   'primero las 3 semillas dentro de cada fold; la última columna es el desvío entre semillas del '
                   'promedio sobre folds (separa la varianza de inicialización de la varianza entre vacas). '
                   'Las métricas macro cuentan solo las clases presentes en el test de cada fold.', ncols_max)
    fila += 2
    nota(ws, fila, 'Con 10 vacas y Resting saliendo de 10 grabaciones, el desvío entre folds es alto por diseño del '
                   'dataset. Una diferencia menor que el desvío no es una diferencia establecida.', ncols_max)
    anchos(ws, {'A': 38, 'B': 20, 'C': 20, 'D': 16, 'E': 18, 'F': 18, 'G': 18, 'H': 18})
    ws.freeze_panes = 'A6'


def hoja_por_clase(wb, datos):
    ws = wb.create_sheet('Por clase')
    titulo(ws, 1, 'Precision, recall y F1 por clase — media ± desvío entre folds', 10, 14)
    fila = 3
    for esq, desc in ESQUEMAS.items():
        ms = presentes(datos, esq)
        if not ms:
            continue
        titulo(ws, fila, '%s — %s' % (esq, desc), 2 + 4 * len(ms))
        fila += 1
        for j, m in enumerate(ms):
            c = ws.cell(row=fila, column=3 + 4 * j, value=NOMBRE[m])
            ws.merge_cells(start_row=fila, start_column=3 + 4 * j, end_row=fila, end_column=6 + 4 * j)
            c.fill, c.font, c.alignment = AZUL, FUENTE_H, Alignment(horizontal='center')
        fila += 1
        encabezado(ws, fila, ['Clase', 'Ventanas en test\n(suma de folds)'] +
                   ([n for _, n in METRICAS_CLASE] + ['Folds con\nla clase']) * len(ms))
        ws.row_dimensions[fila].height = 32
        fila += 1
        ref = datos[esq][ms[0]]
        for c in cfg.CLASES:
            celda(ws, fila, 1, c, negrita=True, fondo=GRIS)
            soporte = ref.groupby('fold')['soporte_%s' % c].mean().sum()
            celda(ws, fila, 2, int(soporte), '#,##0', alinea='center')
            for j, m in enumerate(ms):
                df = datos[esq][m]
                base = 3 + 4 * j
                for k, (mt, _) in enumerate(METRICAS_CLASE):
                    mm, ss, n = stat(df, '%s_%s' % (mt, c))
                    celda(ws, fila, base + k, txt(mm, ss), alinea='center')
                celda(ws, fila, base + 3, stat(df, 'recall_%s' % c)[2] if df is not None else None, '0', alinea='center')
            fila += 1
        fila += 1
    nota(ws, fila, 'Una clase ausente en el test de un fold no cuenta para ese fold (no se rellena con cero): '
                   '"Folds con la clase" dice con cuántos folds se calculó la media. Precision y F1 de una clase '
                   'presente que el modelo nunca predice valen 0.', 10)
    anchos(ws, {'A': 13, 'B': 16})
    for j in range(3, 3 + 4 * len(MODELOS)):
        ws.column_dimensions[get_column_letter(j)].width = 11 if (j - 3) % 4 == 3 else 15
    ws.freeze_panes = 'A3'


def hoja_por_fold(wb, datos):
    ws = wb.create_sheet('Por fold')
    cols_base = ['Esquema', 'Modelo', 'Fold', 'Semilla', 'Vacas de test', 'Ventanas', 'Clases en test',
                 'Balanced acc.', 'F1-macro', 'MCC', 'ROC-AUC', 'PR-AUC',
                 'Hiperparámetros\nelegidos (SVM)', 'lr\n(redes)', 'batch\n(redes)', 'Épocas\n(redes)']
    cols_clase = []
    for c in cfg.CLASES:
        cols_clase += ['%s\nprecision' % c, '%s\nrecall' % c, '%s\nF1' % c, '%s\nsoporte' % c]
    nb = len(cols_base)
    encabezado(ws, 1, cols_base + cols_clase)
    ws.row_dimensions[1].height = 34
    fila = 2
    for esq in ESQUEMAS:
        ms = presentes(datos, esq)
        for fold in sorted({f for m in ms for f in datos[esq][m].fold.unique()}):
            for m in ms:
                df = datos[esq][m]
                for _, r in df[df.fold == fold].sort_values('semilla').iterrows():
                    texto, lr, batch, epocas = hiperparametros(m, r)
                    vals = [esq, NOMBRE[m], int(r.fold), int(r.semilla), r.vacas_test, int(r.n_ventanas),
                            int(r.n_clases_presentes), r.balanced_accuracy, r.f1_macro, r.mcc,
                            r.roc_auc_macro, r.pr_auc_macro, texto, lr, batch, epocas]
                    for c in cfg.CLASES:
                        vals += [r['precision_%s' % c], r['recall_%s' % c], r['f1_%s' % c], int(r['soporte_%s' % c])]
                    for j, v in enumerate(vals):
                        if 7 <= j <= 11 or (j >= nb and (j - nb) % 4 != 3):
                            fmt = F3
                        elif j == 13:
                            fmt = 'General'
                        elif j in (5, 14, 15) or j >= nb:
                            fmt = '#,##0'
                        else:
                            fmt = None
                        celda(ws, fila, j + 1, num(v), fmt, alinea='center' if j not in (4, 12) else None)
                    fila += 1
    ws.auto_filter.ref = 'A1:%s%d' % (get_column_letter(nb + len(cols_clase)), fila - 1)
    ws.freeze_panes = 'F2'
    anchos(ws, {'A': 9, 'B': 12, 'C': 6, 'D': 8, 'E': 16, 'F': 10, 'G': 9, 'M': 34, 'N': 8, 'O': 8, 'P': 8})
    for j in list(range(8, 13)) + list(range(nb + 1, nb + len(cols_clase) + 1)):
        ws.column_dimensions[get_column_letter(j)].width = 11
    nota(ws, fila + 1, 'Una fila por fold; las redes tienen una fila por semilla (11, 6, 27). Celda vacía = clase ausente en el test '
                       'de ese fold (soporte 0). "Clases en test" = cuántas clases entraron en las métricas macro. '
                       'Hiperparámetros elegidos: SVM, la combinación ganadora de la búsqueda de ese fold; redes con validación '
                       'cruzada interna (v8–v10), lr, batch y épocas elegidos en ese fold y semilla; redes con validación '
                       'simple (v1–v7), lr y batch son los fijos de la configuración y "Épocas" es la mejor época del early stopping.',
         nb)


def hoja_matrices(wb, carpeta, datos):
    ws = wb.create_sheet('Matrices de confusión')
    titulo(ws, 1, 'Matrices de confusión acumuladas — % por fila (real → predicha)', 12, 14)
    fila = 3
    for esq, desc in ESQUEMAS.items():
        cargadas = {}
        for m in MODELOS:
            ruta = os.path.join(carpeta, '%s_%s_confusion_acumulada.json' % (m, esq))
            if os.path.exists(ruta):
                with open(ruta, encoding='utf-8') as f:
                    cargadas[m] = json.load(f)
        if not cargadas:
            continue
        titulo(ws, fila, '%s — %s' % (esq, desc), 12)
        fila += 1
        for j, m in enumerate([m for m in MODELOS if m in cargadas]):
            col0 = 1 + 7 * j
            j_ = cargadas[m]
            n_sem = datos[esq][m].semilla.nunique() if datos[esq][m] is not None else 1
            c = ws.cell(row=fila, column=col0, value='%s — %d corridas' % (NOMBRE[m], j_['n_corridas']))
            c.font = Font(bold=True)
            ws.cell(row=fila + 1, column=col0, value='Real ↓  /  Predicha →').font = Font(italic=True)
            encabezado(ws, fila + 2, [''] + cfg.CLASES + ['Ventanas\nreales'], col0)
            ws.row_dimensions[fila + 2].height = 30
            conteos = np.array(j_['conteos'], dtype=float)
            norm = np.array(j_['normalizada_por_fila'], dtype=float)
            for i, cls in enumerate(j_['clases']):
                celda(ws, fila + 3 + i, col0, cls, negrita=True, fondo=GRIS)
                for k in range(len(j_['clases'])):
                    celda(ws, fila + 3 + i, col0 + 1 + k, num(float(norm[i, k])), '0.0%', negrita=(i == k), alinea='center')
                celda(ws, fila + 3 + i, col0 + 1 + len(j_['clases']), int(round(conteos[i].sum() / n_sem)), '#,##0', alinea='center')
            rango = '%s%d:%s%d' % (get_column_letter(col0 + 1), fila + 3,
                                   get_column_letter(col0 + len(j_['clases'])), fila + 2 + len(j_['clases']))
            ws.conditional_formatting.add(rango, ColorScaleRule(start_type='num', start_value=0, start_color='FFFFFF',
                                                                 end_type='num', end_value=1, end_color='2F75B5'))
        fila += 3 + len(cfg.CLASES) + 2
    nota(ws, fila, 'Suma de las matrices de todos los folds (en la CNN, de las 3 semillas; "Ventanas reales" está dividido por el '
                   'número de semillas, así las dos matrices cuentan las mismas ventanas), normalizada por fila. La escala de color va de 0 % '
                   'a 100 % en todas. Por ser una suma sobre folds, los folds con más ventanas pesan más que en las métricas por fold.', 12)
    anchos(ws, {'A': 12, 'B': 11, 'C': 11, 'D': 11, 'E': 11, 'F': 11, 'G': 3, 'H': 12, 'I': 11, 'J': 11, 'K': 11, 'L': 11, 'M': 11,
                'N': 3, 'O': 12, 'P': 11, 'Q': 11, 'R': 11, 'S': 11, 'T': 11, 'U': 3, 'V': 12, 'W': 11, 'X': 11, 'Y': 11, 'Z': 11, 'AA': 11})


def hoja_costo(wb, entorno, datos):
    ws = wb.create_sheet('Costo')
    titulo(ws, 1, 'Costo computacional contra resultado (PC, CPU)', 5, 14)
    fila = 3
    n_comb = None
    grilla = (entorno.get('config') or {}).get('SVM_GRID')
    if grilla:
        n_comb = sum(int(np.prod([len(v) for v in b.values()])) for b in grilla)
    primera_red = None
    ncols_max = 5
    for esq, desc in ESQUEMAS.items():
        ms = presentes(datos, esq)
        if not ms:
            continue
        con_dif = 'svm' in ms and 'cnn' in ms
        ncols = 1 + len(ms) + int(con_dif) + 1
        ncols_max = max(ncols_max, ncols)
        titulo(ws, fila, '%s — %s' % (esq, desc), ncols)
        fila += 1
        encabezado(ws, fila, ['Concepto'] + [NOMBRE[m] for m in ms] +
                   (['Diferencia %\n(CNN vs SVM)'] if con_dif else []) + ['Nota'])
        ws.row_dimensions[fila].height = 32
        fila += 1
        redes = [m for m in ms if m != 'svm']
        for m in redes:
            if primera_red is None and 'hilos_torch' in datos[esq][m]:
                primera_red = int(datos[esq][m].hilos_torch.iloc[0])
        filas = []          # (concepto, {modelo: (media, desvio)}, formato, nota)

        def fx(nombre, valores, fmt, nota_=''):
            filas.append((nombre, valores, fmt, nota_))

        def por_modelo(f, solo=None):
            return {m: f(datos[esq][m]) for m in ms if solo is None or m in solo}

        nuevo = [m for m in redes if 't_busqueda_s' in datos[esq][m].columns and datos[esq][m].t_busqueda_s.notna().any()]
        fx('Entrenamiento por fold, un modelo (s)', por_modelo(lambda df: tiempo_total(df)[:2]), '0.0',
           'SVM: búsqueda + ajuste final. Redes con validación simple: una semilla, hasta el early stopping. '
           'Redes con validación cruzada interna: búsqueda en la grilla + reentreno, una semilla')
        fx('Entrenamiento por fold, todas las semillas (s)',
           {m: (v[0] * (datos[esq][m].semilla.nunique() if m != 'svm' else 1),
                v[1] * (datos[esq][m].semilla.nunique() if m != 'svm' else 1))
            for m, v in por_modelo(lambda df: tiempo_total(df)[:2]).items()}, '0.0',
           'Las redes se entrenan una vez por semilla (3) en cada fold')
        if 'svm' in ms:
            fx('   SVM: búsqueda de hiperparámetros (s)', por_modelo(lambda df: stat(df, 't_busqueda_s')[:2], ['svm']), '0.0',
               '%s × 4 folds internos, n_jobs=%s' % (
                   ('Grilla de %d combinaciones' % n_comb) if n_comb else 'Grilla',
                   datos[esq]['svm'].n_jobs_busqueda.iloc[0] if 'n_jobs_busqueda' in datos[esq]['svm'] else '?'))
            fx('   SVM: ajuste final (s)', por_modelo(lambda df: stat(df, 't_ajuste_final_s')[:2], ['svm']), '0.00', '')
        if nuevo:
            fx('   Redes (v8+): búsqueda en la grilla lr × batch (s)',
               por_modelo(lambda df: stat(df, 't_busqueda_s')[:2], nuevo), '0.0',
               'Validación cruzada interna: 9 combinaciones × 4 grupos de vacas')
            fx('   Redes (v8+): reentreno con todas las vacas de train (s)',
               por_modelo(lambda df: stat(df, 't_ajuste_final_s')[:2], nuevo), '0.0', '')
            fx('   Redes (v8+): épocas elegidas', por_modelo(lambda df: stat(df, 'epocas_elegidas')[:2], nuevo), '0.0',
               'Promedio redondeado de las mejores épocas de los 4 grupos')
        viejas = [m for m in redes if m not in nuevo]
        if viejas:
            fx('   Redes (v1–v7): épocas ejecutadas', por_modelo(lambda df: stat(df, 'epocas_ejecutadas')[:2], viejas), '0.0',
               'Hasta el early stopping (máx. 100, paciencia 10)')
            fx('   Redes (v1–v7): época de menor pérdida de validación',
               por_modelo(lambda df: stat(df, 'mejor_epoca')[:2], viejas), '0.0', 'Pesos restaurados a esa época')
        fx('Inferencia por ventana, mediana (ms)', por_modelo(lambda df: stat(df, 'inferencia_ms_mediana')[:2]), '0.000',
           'Desde la señal cruda, batch de 1: SVM = features (o serie aplanada) + escalado + predict; redes = '
           'construcción de la entrada (en la CNN-1D de v10, las features) + normalización + forward')
        fx('Inferencia por ventana, percentil 95 (ms)', por_modelo(lambda df: stat(df, 'inferencia_ms_p95')[:2]), '0.000', '')
        fx('Tamaño del modelo nativo (KB)', por_modelo(lambda df: stat(df, 'tamano_kb_nativo')[:2]), '0.0',
           'SVM: joblib con el escalador. Redes: state_dict (.pt)')
        fx('Tamaño ONNX (KB)', por_modelo(lambda df: stat(df, 'tamano_kb_onnx')[:2]), '0.0', '')
        if 'svm' in ms:
            fx('   SVM: vectores de soporte', por_modelo(lambda df: stat(df, 'n_vectores_soporte')[:2], ['svm']), '#,##0',
               'El modelo crece con los datos de entrenamiento')
        if redes:
            fx('   Redes: parámetros', por_modelo(lambda df: (stat(df, 'n_parametros')[0], np.nan), redes), '#,##0',
               'Fijo por arquitectura')
        for nombre, valores, fmt, nota_ in filas:
            celda(ws, fila, 1, nombre, negrita=not nombre.startswith('   '), fondo=GRIS)
            dec = {'0.000': 3, '0.00': 2, '#,##0': 0}.get(fmt, 1)
            for j, m in enumerate(ms):
                mm, sd = valores.get(m, (np.nan, np.nan))
                celda(ws, fila, 2 + j, txt(mm, sd, dec=dec) if not np.isnan(mm) else '—', alinea='center')
            c = 2 + len(ms)
            if con_dif:
                mc, ms_ = valores.get('cnn', (np.nan, np.nan)), valores.get('svm', (np.nan, np.nan))
                celda(ws, fila, c, num(dif_pct(mc[0], ms_[0])), FPCT, alinea='center')
                c += 1
            celda(ws, fila, c, nota_)
            fila += 1
        fila += 1
        if con_dif:
            titulo(ws, fila, 'Costo contra resultado — % de tiempo contra % de métrica (CNN vs SVM)', 5, 11)
            fila += 1
            encabezado(ws, fila, ['Comparación', 'SVM', 'CNN-1D', 'Diferencia %\n(CNN vs SVM)', 'Nota'])
            ws.row_dimensions[fila].height = 32
            fila += 1
            svm, cnn = datos[esq]['svm'], datos[esq]['cnn']
            pares = [('Tiempo de entrenamiento por fold, 1 semilla (s)', tiempo_total(svm)[0], tiempo_total(cnn)[0], '0.0'),
                     ('Tiempo de inferencia por ventana (ms)', stat(svm, 'inferencia_ms_mediana')[0],
                      stat(cnn, 'inferencia_ms_mediana')[0], '0.000'),
                     ('Tamaño del modelo nativo (KB)', stat(svm, 'tamano_kb_nativo')[0], stat(cnn, 'tamano_kb_nativo')[0], '0.0')]
            for col, nombre in METRICAS_GLOBALES[:3]:
                pares.append((nombre, stat(svm, col)[0], stat(cnn, col)[0], F3))
            for nombre, a, b, fmt in pares:
                celda(ws, fila, 1, nombre, negrita=True, fondo=GRIS)
                celda(ws, fila, 2, num(a), fmt, alinea='center')
                celda(ws, fila, 3, num(b), fmt, alinea='center')
                celda(ws, fila, 4, num(dif_pct(b, a)), FPCT, alinea='center')
                celda(ws, fila, 5, '')
                fila += 1
        fila += 2
    hw = entorno.get('hardware', {})
    nota(ws, fila, 'Hardware: %s, %s núcleos lógicos, %s GB de RAM, %s. Dispositivo: %s. Hilos de PyTorch en las redes: %s. '
                   'La búsqueda de la SVM usa todos los hilos (n_jobs=-1). Cada modelo corrió con su configuración normal, '
                   'sin igualar hilos: la comparación es de costo tal como corre cada uno.' % (
                       hw.get('cpu', '?'), hw.get('nucleos_logicos', '?'), hw.get('ram_gb', '?'),
                       hw.get('sistema_operativo', '?'), hw.get('dispositivo', 'cpu'),
                       primera_red if primera_red is not None else '?'), ncols_max)
    fila += 2
    nota(ws, fila, 'Los tiempos solo son comparables si los scripts se corrieron uno por vez y sin otra carga pesada en la PC. '
                   'Diferencia % = (CNN − SVM) / SVM × 100; negativa = la CNN es menor.', ncols_max)
    anchos(ws, {'A': 48, 'B': 18, 'C': 18, 'D': 18, 'E': 18, 'F': 70, 'G': 70})
    ws.freeze_panes = 'A3'


# ---------------------------------------------------------------- terminal --
def resumen_terminal(exp, datos, ruta, entorno):
    ln = '=' * 96
    print('\n' + ln)
    print('REPORTE %s -> %s' % (exp, ruta))
    print(texto_ventaneo(entorno))
    print(ln)
    for esq, desc in ESQUEMAS.items():
        ms = presentes(datos, esq)
        if not ms:
            print('\n%s: sin resultados' % esq)
            continue
        print('\n%s  (%s)' % (esq, desc))
        print('  %-20s ' % 'metrica' + ' '.join('%-18s' % NOMBRE[m] for m in ms))
        for col, nombre in METRICAS_GLOBALES:
            print('  %-20s ' % nombre + ' '.join('%-18s' % txt(*stat(datos[esq][m], col)[:2]) for m in ms))
        for m in ms:
            t = tiempo_total(datos[esq][m])[0]
            i = stat(datos[esq][m], 'inferencia_ms_mediana')[0]
            print('  %-12s entrenamiento/fold %.1f s%s | inferencia/ventana %.3f ms'
                  % (NOMBRE[m], t, ' por semilla' if m != 'svm' else '', i))
    print('\n' + ln)


# --------------------------------------------------------------------- main --
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--experimento', default=cfg.EXPERIMENTO)
    exp = ap.parse_args().experimento
    carpeta = os.path.join(cfg.OUT_RESULTADOS_RAIZ, exp)
    if not os.path.isdir(carpeta):
        sys.exit('No existe %s' % carpeta)

    datos = {e: {m: cargar(carpeta, m, e) for m in MODELOS} for e in ESQUEMAS}
    if all(datos[e][m] is None for e in ESQUEMAS for m in MODELOS):
        sys.exit('No hay *_por_fold.csv en %s: primero corre 06_svm_cv.py, 07_cnn_cv.py o 13_redes_features_cv.py' % carpeta)
    for e in ESQUEMAS:
        for m in MODELOS:
            if datos[e][m] is not None:
                verificar_contra_resumen(carpeta, m, e, datos[e][m])

    meta_exp = {}
    ruta_exp = os.path.join(cfg.OUT_RESULTADOS_RAIZ, 'experimentos.csv')
    if os.path.exists(ruta_exp):
        d = pd.read_csv(ruta_exp, dtype=str, keep_default_na=False)
        if (d.experimento == exp).any():
            meta_exp = d[d.experimento == exp].iloc[0].to_dict()
    entorno = {}
    ruta_ent = os.path.join(cfg.OUT_REPRO, exp, 'entorno.json')
    if os.path.exists(ruta_ent):
        with open(ruta_ent, encoding='utf-8') as f:
            entorno = json.load(f)

    wb = Workbook()
    hoja_resumen(wb, exp, meta_exp, entorno, datos)
    hoja_por_clase(wb, datos)
    hoja_por_fold(wb, datos)
    hoja_matrices(wb, carpeta, datos)
    hoja_costo(wb, entorno, datos)
    ruta = os.path.join(carpeta, 'reporte_%s.xlsx' % exp)
    wb.save(ruta)
    try:
        ruta_rel = os.path.relpath(ruta, cfg.BASE)
    except ValueError:                 # otra unidad de disco (p. ej. corrida de prueba fuera del proyecto)
        ruta_rel = ruta
    resumen_terminal(exp, datos, ruta_rel, entorno)


if __name__ == '__main__':
    main()
