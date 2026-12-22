"""
Fase 6 - Excel con las grillas de hiperparametros de un experimento. NO entrena nada ni toca resultados.

Uso:   python src/14_grillas_excel.py                       # el experimento de config.EXPERIMENTO
       python src/14_grillas_excel.py --experimento v8
       python src/14_grillas_excel.py --todos               # v1..v10 (los que tengan carpeta en models/)

Lee lo que ya dejaron los scripts de entrenamiento en resultados/models/<vN>/ y escribe
resultados/outputs/resultados/<vN>/grillas_<vN>.xlsx (esquema sgkf5):
    Fold 0..4        SVM: grid_cv_results.csv de cada fold (svm/sgkf5/fold_XX/), con la combinacion
                     separada en columnas (kernel, C, gamma, grado, coef0), mean_test_score,
                     std_test_score y rank_test_score; ordenada por rank, ganadora resaltada
    Resumen SVM      el mejor puntaje de cada kernel en cada fold
    Red <nombre>     redes con validacion cruzada interna (v8-v10): grilla_interna.csv de cada
                     fold y semilla (<red>/sgkf5/fold_XX/seed_YY/); una fila por lr x batch, la
                     exactitud balanceada media de validacion por fold (promediando los 4 grupos
                     internos y las semillas), el promedio y el desvio entre folds y la mejor
                     epoca promedio; mejor combinacion resaltada
Si falta un archivo (corrida a medias, experimento sin SVM o sin grilla interna) la hoja lo dice.
"""
import argparse
import ast
import glob
import os
import sys

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as cfg

ESQUEMA = 'sgkf5'
REDES = {'cnn': 'CNN-1D', 'cnn_literal': 'CNN-1D'}      # v10: la CNN-1D que recibe las 20 features (cnn_literal)
SVM_REUTILIZADA = {'v9': 'v1'}          # v9 no reentrena la SVM (bitácora, "Protocolo nuevo (v8–v10)")
F3 = '0.000'

AZUL = PatternFill('solid', fgColor='1F3864')
GANADORA = PatternFill('solid', fgColor='D9EAD3')
GRIS = PatternFill('solid', fgColor='D9E1F2')
FUENTE_H = Font(bold=True, color='FFFFFF')
FINA = Side(style='thin', color='BFBFBF')
BORDE = Border(left=FINA, right=FINA, top=FINA, bottom=FINA)


def _dir_modelos(exp, *partes):
    return os.path.join(cfg.BASE, 'resultados', 'models', exp, *partes)


def _encabezado(ws, fila, textos):
    for j, t in enumerate(textos):
        c = ws.cell(row=fila, column=1 + j, value=t)
        c.fill, c.font, c.border = AZUL, FUENTE_H, BORDE
        c.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
    ws.row_dimensions[fila].height = 32


def _celda(ws, fila, col, valor, fmt=None, fondo=None, negrita=False):
    if isinstance(valor, float) and np.isnan(valor):
        valor = None
    c = ws.cell(row=fila, column=col, value=valor)
    c.border = BORDE
    c.alignment = Alignment(horizontal='center')
    if fmt:
        c.number_format = fmt
    if fondo:
        c.fill = fondo
    if negrita:
        c.font = Font(bold=True)
    return c


def _mensaje(ws, texto, fila=1):
    c = ws.cell(row=fila, column=1, value=texto)
    c.alignment = Alignment(wrap_text=True, vertical='top')
    ws.column_dimensions['A'].width = 110
    ws.row_dimensions[fila].height = 45


def _titulo(ws, texto):
    ws.cell(row=1, column=1, value=texto).font = Font(bold=True, size=12)


def _nota(ws, fila, texto, ncols=8):
    c = ws.cell(row=fila, column=1, value=texto)
    c.font = Font(italic=True, color='595959')
    c.alignment = Alignment(wrap_text=True, vertical='top')
    ws.merge_cells(start_row=fila, start_column=1, end_row=fila, end_column=ncols)
    ws.row_dimensions[fila].height = 15 * max(2, int(len(texto) / (ncols * 12)) + 1)


# ------------------------------------------------------------------- SVM --
def _separar_params(txt):
    """"{'svc__C': 1, 'svc__gamma': 0.1, 'svc__kernel': 'rbf'}" -> dict sin el prefijo 'svc__'."""
    p = ast.literal_eval(txt)
    return {k.replace('svc__', ''): v for k, v in p.items()}


def leer_grilla_svm(ruta):
    df = pd.read_csv(ruta)
    p = pd.DataFrame([_separar_params(x) for x in df.params])
    for c in ('kernel', 'C', 'gamma', 'degree', 'coef0'):
        if c not in p.columns:
            p[c] = np.nan
    out = pd.concat([p[['kernel', 'C', 'gamma', 'degree', 'coef0']].rename(columns={'degree': 'grado'}),
                     df[['mean_test_score', 'std_test_score', 'rank_test_score']]], axis=1)
    out['orden_grilla'] = np.arange(len(out))
    return out.sort_values(['rank_test_score', 'orden_grilla']).drop(columns='orden_grilla').reset_index(drop=True)


def hojas_svm(wb, exp):
    base = _dir_modelos(exp, 'svm', ESQUEMA)
    resumen = {}                    # fold -> {kernel: mejor puntaje}
    faltan, hay_poly = [], False
    hay_alguno = bool(glob.glob(os.path.join(base, 'fold_*', 'grid_cv_results.csv')))
    for k in range(cfg.K_EXTERNO if hay_alguno else 0):          # sin ningun fold: solo la hoja Resumen con el motivo
        ruta = os.path.join(base, 'fold_%02d' % k, 'grid_cv_results.csv')
        ws = wb.create_sheet('Fold %d' % k)
        if not os.path.exists(ruta):
            faltan.append(k)
            _mensaje(ws, 'Falta %s (el fold %d de la SVM no está entrenado todavía, o este experimento no entrena la SVM).'
                     % (os.path.relpath(ruta, cfg.BASE), k))
            continue
        g = leer_grilla_svm(ruta)
        hay_poly = hay_poly or (g.kernel == 'poly').any()
        resumen[k] = g.groupby('kernel').mean_test_score.max().to_dict()
        _titulo(ws, 'SVM — %s — fold %d — búsqueda en grilla (validación interna agrupada por vaca, BA de validación)' % (exp, k))
        _encabezado(ws, 3, ['Kernel', 'C', 'gamma', 'Grado', 'coef0', 'mean_test_score', 'std_test_score', 'rank_test_score'])
        for i, r in g.iterrows():
            fondo = GANADORA if r.rank_test_score == 1 else None
            vals = [r.kernel, r.C, r.gamma, r.grado, r.coef0, r.mean_test_score, r.std_test_score, r.rank_test_score]
            fmts = [None, 'General', '0.0###', '0', '0', F3, F3, '0']
            for j, (v, f) in enumerate(zip(vals, fmts)):
                _celda(ws, 4 + i, 1 + j, v, f, fondo, negrita=fondo is not None)
        _nota(ws, 5 + len(g), 'Ordenada por rank. Verde = ganadora (rank 1; si hay empate, la que desempata es la primera '
                              'en el orden de la grilla). gamma "scale" = 1 / (n_features × varianza); '
                              'las celdas vacías no aplican a ese kernel.')
        for j, w in enumerate([10, 9, 10, 8, 8, 16, 16, 16]):
            ws.column_dimensions[get_column_letter(1 + j)].width = w
        ws.freeze_panes = 'A4'
    ws = wb.create_sheet('Resumen SVM', 0)
    if not resumen:
        motivo = ('Este experimento no reentrena la SVM: usa la de %s.' % SVM_REUTILIZADA[exp]
                  if exp in SVM_REUTILIZADA else 'No hay grid_cv_results.csv de la SVM en %s.'
                  % os.path.relpath(base, cfg.BASE))
        _mensaje(ws, motivo)
        return False
    kernels = [k for k in ('rbf', 'linear', 'poly') if any(k in r for r in resumen.values())]
    _titulo(ws, 'Resumen SVM — %s — mejor puntaje (BA de validación interna) de cada kernel, por fold' % exp)
    _encabezado(ws, 3, ['Fold'] + kernels + ['Kernel ganador', 'Mejor puntaje'])
    fila = 4
    for k in sorted(resumen):
        r = resumen[k]
        mejor = max(r, key=r.get)
        _celda(ws, fila, 1, k, '0')
        for j, kn in enumerate(kernels):
            _celda(ws, fila, 2 + j, r.get(kn), F3, GANADORA if kn == mejor else None)
        _celda(ws, fila, 2 + len(kernels), mejor)
        _celda(ws, fila, 3 + len(kernels), r[mejor], F3)
        fila += 1
    _celda(ws, fila, 1, 'Media', negrita=True)
    for j, kn in enumerate(kernels):
        v = [r[kn] for r in resumen.values() if kn in r]
        _celda(ws, fila, 2 + j, float(np.mean(v)) if v else None, F3, negrita=True)
    fila += 2
    msg = 'Verde = el kernel que ganó ese fold. '
    if faltan:
        msg += 'Folds sin archivo: %s. ' % ', '.join(map(str, faltan))
    msg += 'Los puntajes son de la validación interna (4 grupos de vacas del train), no del test.'
    _nota(ws, fila, msg, 2 + len(kernels) + 1)
    for j in range(1, 4 + len(kernels)):
        ws.column_dimensions[get_column_letter(j)].width = 15
    return True


# ----------------------------------------------------------------- redes --
def hoja_red(wb, exp, red):
    base = _dir_modelos(exp, red, ESQUEMA)
    tablas, encontrados = [], {}        # encontrados: fold -> semillas con archivo
    for k in range(cfg.K_EXTERNO):
        for s in cfg.SEMILLAS_CNN:
            ruta = os.path.join(base, 'fold_%02d' % k, 'seed_%02d' % s, 'grilla_interna.csv')
            if os.path.exists(ruta):
                t = pd.read_csv(ruta)
                t['fold'], t['semilla'] = k, s
                tablas.append(t)
                encontrados.setdefault(k, []).append(s)
    if not tablas:
        return False
    ws = wb.create_sheet('Red %s' % REDES[red])
    t = pd.concat(tablas, ignore_index=True)
    combos = list(dict.fromkeys(zip(t.lr, t.batch)))            # orden de la grilla
    folds = list(range(cfg.K_EXTERNO))
    _titulo(ws, '%s — %s — validación cruzada interna: BA media de validación por lr × batch' % (REDES[red], exp))
    _encabezado(ws, 3, ['lr', 'batch'] + ['Fold %d' % k for k in folds] + ['Promedio', 'Desvío\nentre folds', 'Mejor época\npromedio'])
    medias = {}
    for (lr, bt) in combos:
        sub = t[(t.lr == lr) & (t.batch == bt)]
        por_fold = [sub[sub.fold == k].ba_val.mean() if (sub.fold == k).any() else np.nan for k in folds]
        medias[(lr, bt)] = (por_fold, float(np.nanmean(por_fold)),
                            float(np.nanstd(por_fold, ddof=1)) if np.sum(~np.isnan(por_fold)) > 1 else np.nan,
                            float(sub.mejor_epoca.mean()))
    mejor = max(medias, key=lambda c: medias[c][1])
    fila = 4
    for (lr, bt) in combos:
        por_fold, prom, sd, ep = medias[(lr, bt)]
        fondo = GANADORA if (lr, bt) == mejor else None
        _celda(ws, fila, 1, lr, '0.0###', fondo, fondo is not None)      # 0.01 / 0.001 / 0.0001, sin redondear
        _celda(ws, fila, 2, int(bt), '0', fondo, fondo is not None)
        for j, v in enumerate(por_fold):
            _celda(ws, fila, 3 + j, v, F3, fondo)
        _celda(ws, fila, 3 + len(folds), prom, F3, fondo, True)
        _celda(ws, fila, 4 + len(folds), sd, F3, fondo)
        _celda(ws, fila, 5 + len(folds), ep, '0.0', fondo)
        fila += 1
    fila += 1
    _celda(ws, fila, 1, 'Archivos', negrita=True)
    ws.merge_cells(start_row=fila, start_column=1, end_row=fila, end_column=2)
    for j, k in enumerate(folds):
        n = len(encontrados.get(k, []))
        _celda(ws, fila, 3 + j, '%d/%d' % (n, len(cfg.SEMILLAS_CNN)), fondo=None if n == len(cfg.SEMILLAS_CNN) else
               PatternFill('solid', fgColor='FCE4D6'))
    fila += 2
    msg = ('Cada celda de fold = promedio de la BA de validación de los 4 grupos internos y de las semillas que haya '
           '(fila "Archivos" = semillas encontradas por fold). Promedio y desvío (ddof=1) entre folds; "Mejor época" = '
           'promedio de la época de menor pérdida de validación en todos los grupos, folds y semillas. Verde = la '
           'combinación con mayor promedio (la que se elegiría mirando todos los folds juntos: en cada corrida, la '
           'elegida es la mejor de ESE fold y semilla, ver la hoja "Por fold" del reporte).')
    faltan = [k for k in folds if k not in encontrados]
    if faltan:
        msg += ' Folds sin ningún archivo: %s.' % ', '.join(map(str, faltan))
    _nota(ws, fila, msg, 5 + len(folds))
    ws.column_dimensions['A'].width = 9
    ws.column_dimensions['B'].width = 8
    for j in range(3, 6 + len(folds)):
        ws.column_dimensions[get_column_letter(j)].width = 12
    ws.freeze_panes = 'C4'
    return True


# ------------------------------------------------------------------ main --
def generar(exp):
    if not os.path.isdir(_dir_modelos(exp)):
        print('%s: no hay resultados/models/%s, se saltea' % (exp, exp))
        return None
    wb = Workbook()
    wb.remove(wb.active)
    con_svm = hojas_svm(wb, exp)
    hojas = ['SVM' if con_svm else 'SVM (sin datos)']
    redes = [r for r in REDES if hoja_red(wb, exp, r)]
    hojas += [REDES[r] for r in redes]
    if not redes:
        ws = wb.create_sheet('Redes')
        _mensaje(ws, 'No hay grilla_interna.csv de ninguna red en resultados/models/%s/ (las redes de v1–v7 usaron el '
                     'protocolo con validación simple: lr y batch fijos, sin grilla; o todavía no se entrenaron).' % exp)
    carpeta = os.path.join(cfg.OUT_RESULTADOS_RAIZ, exp)
    os.makedirs(carpeta, exist_ok=True)
    ruta = os.path.join(carpeta, 'grillas_%s.xlsx' % exp)
    wb.save(ruta)
    print('%s: %s  (%s)' % (exp, os.path.relpath(ruta, cfg.BASE), ', '.join(hojas)))
    return ruta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--experimento', default=cfg.EXPERIMENTO)
    ap.add_argument('--todos', action='store_true', help='v1..v10')
    args = ap.parse_args()
    exps = ['v%d' % i for i in range(1, 11)] if args.todos else [args.experimento]
    hechos = [e for e in exps if generar(e)]
    if not hechos:
        sys.exit('No se generó ningún archivo.')


if __name__ == '__main__':
    main()
