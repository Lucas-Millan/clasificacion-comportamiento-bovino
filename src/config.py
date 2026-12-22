"""
Configuracion unica del proyecto (Fases 5 y 6).

Todas las constantes que afectan un resultado viven aca, para que quien quiera
repetir el ensayo pueda leer un solo archivo. Los scripts de 'src/' importan de
aca; 'como_dict()' vuelca todo a JSON en cada corrida (ver repro.py).

Las constantes del ventaneo (Fase 2) se duplican aca solo como registro: el
script 04_ventanear.py conserva las suyas y 05_folds.py verifica que coincidan.
"""
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, 'resultados', 'outputs')
OUT_FOLDS = os.path.join(OUT, 'folds')
OUT_REPRO = os.path.join(OUT, 'reproducibilidad')      # Fase 5 (folds, entorno)

# ---- EXPERIMENTO -------------------------------------------------------------
# Nombre del experimento de la Fase 6. Todas sus salidas cuelgan de este nombre
# (models/<EXPERIMENTO>/, outputs/resultados/<EXPERIMENTO>/, outputs/logs/<EXPERIMENTO>/,
# outputs/reproducibilidad/<EXPERIMENTO>/), asi que los experimentos anteriores quedan intactos.
# SUBIR ('v2', 'v3', ...) CADA VEZ QUE SE CAMBIA CUALQUIER VALOR QUE AFECTE EL ENTRENAMIENTO
# (semillas, grilla de la SVM, arquitectura o parametros de la CNN, folds, ventaneo...).
# Si se cambia algo y no se sube, los scripts se detienen en vez de mezclar configuraciones.
# Regla de uso: una configuracion se cambia por lo que muestren las curvas de
# entrenamiento/validacion (historial.csv), nunca por las metricas de test.
EXPERIMENTO = 'v10'

# ---- definicion de los experimentos ------------------------------------------
# La BASE es la configuracion de v6 (la final de la primera etapa). Cada experimento define en
# _CAMBIOS solo lo que cambia respecto de la base; 'CNN' se mezcla clave por clave, el resto de las
# claves se reemplaza entero. Para un experimento nuevo: agregar una entrada a _CAMBIOS y poner su
# nombre en EXPERIMENTO. Las entradas v1-v7 reconstruyen esas configuraciones tal cual se
# entrenaron: sus huellas (outputs/resultados/experimentos.csv) tienen que seguir dando igual.
_SVM_GRID_BASE = [
    {'kernel': ['rbf'], 'C': [0.1, 1, 10, 100], 'gamma': [0.001, 0.01, 0.1, 1]},
    {'kernel': ['linear'], 'C': [0.01, 0.1, 1, 10]},
]
# v8: se suma el kernel polinomial (grado {2,3} x C {0,1; 1; 10} = 6; gamma='scale', coef0=1);
# 16 (RBF) + 4 (lineal) + 6 (polinomial) = 26 combinaciones.
_SVM_GRID_POLINOMIAL = [
    {'kernel': ['poly'], 'degree': [2, 3], 'C': [0.1, 1, 10], 'gamma': ['scale'], 'coef0': [1]},
]
_CNN_BASE = {
    'dispositivo': 'cpu',
    'entrada': 'mag_din_cal_gir',
    'aumentacion': None,
    'bloques_canales': [16, 32, 64],    # Conv1d -> BatchNorm -> ReLU -> MaxPool
    'kernel': 5,
    'pooling_global': 'promedio',
    'lr': 1e-3,
    'optimizador': 'Adam',
    'batch': 64,
    'epocas_max': 100,
    'paciencia_early_stopping': 10,     # sobre la perdida ponderada de validacion
    'pesos_clase': 'n_total / (n_clases * n_c), recalculado por fold solo con el train',
    # protocolo de entrenamiento: 'validacion_simple' (v1-v7: un solo split de validacion, lr y
    # batch fijos) | 'cv_interna' (v8+: validacion cruzada interna de K_INTERNO grupos por vaca
    # sobre una grilla lr x batch, epocas = promedio de las mejores, reentreno con todas las
    # vacas de train; ver cnn.seleccionar_y_reentrenar). 'lr' y 'batch' no se usan con 'cv_interna'.
    'protocolo': 'validacion_simple',
    'grilla_lr': [1e-2, 1e-3, 1e-4],
    'grilla_batch': [32, 64, 128],
}
_BASE = {
    'VENTANA_MUESTRAS': 50,
    'PASO_MUESTRAS': 25,
    'VARIANTE_DATOS': 'accel_gir',
    'SVM_ENTRADA': 'features',          # 'features' | 'serie_cruda' (v10)
    'SVM_GRID': _SVM_GRID_BASE,
    'SVM_FEATURES_EXTRA': ['cal_ang_media', 'cal_ang_sd', 'gir_media', 'gir_sd', 'gir_p75',
                           'gir_max', 'gir_pot_05a15'],
    'REDES_FEATURES': None,             # None | {'modelos': [...], 'mlp_capas': [...]} (v10)
    'ESQUEMAS_A_CORRER': ['sgkf5', 'logo'],
    'CNN': _CNN_BASE,
}
_V1_DATOS = {'VARIANTE_DATOS': 'accel', 'SVM_FEATURES_EXTRA': []}        # accel, 20 features
_CAMBIOS = {
    'v1': dict(_V1_DATOS, CNN={'entrada': 'ejes_crudos'}),
    'v2': dict(_V1_DATOS, CNN={'entrada': 'mag_din'}),
    'v3': dict(_V1_DATOS, VENTANA_MUESTRAS=100, PASO_MUESTRAS=50, CNN={'entrada': 'mag_din'}),
    'v4': dict(_V1_DATOS, VENTANA_MUESTRAS=25, PASO_MUESTRAS=12, CNN={'entrada': 'mag_din'}),
    'v5': {'VARIANTE_DATOS': 'accel', 'SVM_FEATURES_EXTRA': ['cal_ang_media', 'cal_ang_sd'],
           'CNN': {'entrada': 'mag_din_cal'}},
    'v6': {},
    'v7': dict(_V1_DATOS, CNN={'entrada': 'ejes_crudos', 'aumentacion': 'rotacion_so3'}),
    # v8: datos de v6 + SVM con kernel polinomial + CNN con el protocolo nuevo (solo sgkf5)
    'v8': {'SVM_GRID': _SVM_GRID_BASE + _SVM_GRID_POLINOMIAL, 'ESQUEMAS_A_CORRER': ['sgkf5'],
           'CNN': {'protocolo': 'cv_interna'}},
    # v9: datos de v1 + CNN con el protocolo nuevo. La SVM es la de v1 (no se reentrena).
    'v9': dict(_V1_DATOS, ESQUEMAS_A_CORRER=['sgkf5'],
               CNN={'entrada': 'ejes_crudos', 'protocolo': 'cv_interna'}),
    # v10 (cruzado): datos de v1; SVM sobre la serie cruda aplanada (4 x 50 = 200 valores), y dos
    # redes sobre las 20 features inv_ (CNN literal 1 x 20 y MLP), con el protocolo nuevo.
    'v10': dict(_V1_DATOS, ESQUEMAS_A_CORRER=['sgkf5'], SVM_ENTRADA='serie_cruda',
                REDES_FEATURES={'modelos': ['cnn_literal', 'mlp'], 'mlp_capas': [64, 32]},
                CNN={'entrada': 'ejes_crudos', 'protocolo': 'cv_interna'}),
}


def _resolver(experimento):
    import copy
    assert experimento in _CAMBIOS, ('definir los cambios de %r en _CAMBIOS (src/config.py)'
                                     % experimento)
    p = copy.deepcopy(_BASE)
    for k, v in _CAMBIOS[experimento].items():
        assert k in _BASE, 'clave desconocida en _CAMBIOS[%r]: %r' % (experimento, k)
        if k == 'CNN':
            p['CNN'].update(copy.deepcopy(v))
        else:
            p[k] = copy.deepcopy(v)
    return p


_P = _resolver(EXPERIMENTO)

OUT_RESULTADOS_RAIZ = os.path.join(OUT, 'resultados')   # aca vive experimentos.csv
OUT_RESULTADOS = os.path.join(OUT_RESULTADOS_RAIZ, EXPERIMENTO)
OUT_LOGS = os.path.join(OUT, 'logs', EXPERIMENTO)
OUT_REPRO_EXP = os.path.join(OUT_REPRO, EXPERIMENTO)
DIR_MODELOS = os.path.join(BASE, 'resultados', 'models', EXPERIMENTO)

# ---- semillas ---------------------------------------------------------------
SEED = 11                      # semilla del proyecto: folds, splits, todo el azar
SEMILLAS_CNN = [11, 6, 27]     # la CNN se entrena una vez por semilla y por fold

# ---- ventaneo (Fase 2 / barrido de ventana, Post-v2) ------------------------
# VENTANA_MUESTRAS y PASO_MUESTRAS entran en HUELLA_CLAVES: cambiarlos sin subir
# EXPERIMENTO hace que los scripts de la Fase 6 se detengan (misma regla que cualquier
# otro valor de la configuracion). El ventaneo "original" (el de la Fase 2, w50_s25) vive
# en outputs/ tal cual estaba; los demas tamanos viven en outputs/ventaneo/w<W>_s<S>/, para
# no tocar los datos de v1/v2 (bitácora, "Resultados de v2 y propuesta de barrido de ventana",
# requisito 1 y 3).
F_MUESTREO_HZ = 10
VENTANA_MUESTRAS = _P['VENTANA_MUESTRAS']   # base = 50 (5 s, el ventaneo elegido al cerrar el barrido,
PASO_MUESTRAS = _P['PASO_MUESTRAS']         # bitácora, "Barrido de ventana — cierre con la CNN de v4"); v3 y v4 lo cambian
BANDAS_ESPECTRALES_HZ = [0.0, 0.5, 1.5, 3.0, 5.0]   # fijas: no cambian con el tamano de ventana

_VENTANEO_ORIGINAL = 'w50_s25'                                    # tamano de ventana original (Fase 2)
NOMBRE_VENTANA = 'w%d_s%d' % (VENTANA_MUESTRAS, PASO_MUESTRAS)     # solo tamano, sin variante de columnas

# ---- variante de datos (v6: + giroscopio) -----------------------------------
# 'accel' (v1-v5): solo BNO055_AX/AY/AZ, es 'datos_limpios.csv'.
# 'accel_gir' (v6): agrega BNO055_GX/GY/GZ, es 'datos_limpios_gir.csv' (generado por
# 01_unificar.py/03_limpiar.py con --con-giroscopio, sin pisar los archivos de v1-v5;
# bitácora, "Orientacion calibrada y giroscopio — sonda y especificacion", v6).
VARIANTE_DATOS = _P['VARIANTE_DATOS']
_SUFIJO_VARIANTE = {'accel': '', 'accel_gir': '_gir'}
assert VARIANTE_DATOS in _SUFIJO_VARIANTE, VARIANTE_DATOS

# el nombre completo (tamano + variante) es lo que nombra la carpeta del ventaneo
NOMBRE_VENTANEO = NOMBRE_VENTANA + _SUFIJO_VARIANTE[VARIANTE_DATOS]
# 'outputs/' tal cual (sin subcarpeta) SOLO para el ventaneo original exacto (tamano Y variante);
# cualquier otro tamano o variante vive en outputs/ventaneo/<NOMBRE_VENTANEO>/, para no tocar
# los datos de v1-v5 (bitácora, "Resultados de v2 y propuesta de barrido de ventana", req. 1 y 3).
_ES_VENTANEO_ORIGINAL = (NOMBRE_VENTANA == _VENTANEO_ORIGINAL and VARIANTE_DATOS == 'accel')
DIR_VENTANEO = OUT if _ES_VENTANEO_ORIGINAL else os.path.join(OUT, 'ventaneo', NOMBRE_VENTANEO)

# ---- entradas (huella SHA-256 en cada corrida) ------------------------------
# 'ENTRADAS_ORIGINAL' es fijo (siempre el ventaneo w50_s25, variante 'accel'): lo usa
# 05_folds.py, que NUNCA tiene que operar sobre otro tamano ni otra variante (generaria una
# particion nueva y distinta). 'ENTRADAS' es el ventaneo del EXPERIMENTO actual: lo usan
# entrenamiento.cargar_datos() y, por lo tanto, 06/07/08/09 y el reporte (10).
ENTRADAS_ORIGINAL = {
    'datos_limpios': os.path.join(BASE, 'datos_limpios.csv'),
    'ventanas_features': os.path.join(OUT, 'ventanas_features.csv'),
    'ventanas_crudas': os.path.join(OUT, 'ventanas_crudas.npz'),
}
ENTRADAS = {
    'datos_limpios': os.path.join(BASE, 'datos_limpios%s.csv' % _SUFIJO_VARIANTE[VARIANTE_DATOS]),
    'ventanas_features': os.path.join(DIR_VENTANEO, 'ventanas_features.csv'),
    'ventanas_crudas': os.path.join(DIR_VENTANEO, 'ventanas_crudas.npz'),
}

# folds: el reparto vaca->fold SIEMPRE sale del canonico (generado una sola vez por
# 05_folds.py sobre w50_s25/accel) y depende SOLO del tamano de ventana, no de que columnas
# se hayan ventaneado ademas: si el tamano es el original, se reusa tal cual (v6 cae aca,
# aunque su variante sea 'accel_gir', porque las ventanas son las mismas exactas — ver la
# verificacion en 04_ventanear.py); para otro tamano, 04_ventanear.py lo copia (mismas vacas
# por fold, mapeado a las ventanas nuevas) a outputs/ventaneo/<tamano>/folds.csv.
RUTA_FOLDS_ORIGINAL = os.path.join(OUT_FOLDS, 'folds.csv')
RUTA_FOLDS_VENTANEO = (RUTA_FOLDS_ORIGINAL if NOMBRE_VENTANA == _VENTANEO_ORIGINAL
                       else os.path.join(OUT, 'ventaneo', NOMBRE_VENTANA, 'folds.csv'))

# ---- clases (orden fijo = orden alfabetico, el que da sklearn en classes_) ---
CLASES = ['Grazing', 'Resting', 'Standing', 'Walking']

# ---- validacion cruzada (Fase 5) --------------------------------------------
K_EXTERNO = 5                  # StratifiedGroupKFold, esquema principal
K_INTERNO = 4                  # StratifiedGroupKFold sobre las vacas de train (grid SVM)
ESQUEMAS = ['sgkf5', 'logo']   # nombres de columna en folds.csv: fold_<esquema>
# esquemas que corren 06/07/13 por defecto (sin --esquema): v1-v7 los dos, v8+ solo sgkf5 (el
# protocolo nuevo multiplica el costo; LOGO queda para despues si hace falta). No entra en la huella.
ESQUEMAS_A_CORRER = _P['ESQUEMAS_A_CORRER']

# ---- SVM (Fase 6) -----------------------------------------------------------
SVM_FEATURES_PREFIJO = 'inv_'  # solo el bloque invariante (20); ori_ queda fuera
SVM_CLASS_WEIGHT = 'balanced'
SVM_GRID = _P['SVM_GRID']      # base: 20 combinaciones (RBF + lineal); v8 suma el polinomial (26)
# Entrada de la SVM: 'features' (las 20 inv_ + SVM_FEATURES_EXTRA) o 'serie_cruda' (v10: la entrada
# de la CNN de ese experimento aplanada, canales x muestras = 4 x 50 = 200 valores por ventana;
# misma pipeline StandardScaler + SVC balanced). Con 'features' la clave no entra en la huella.
SVM_ENTRADA = _P['SVM_ENTRADA']
assert SVM_ENTRADA in ('features', 'serie_cruda'), SVM_ENTRADA
SVM_METRICA_SELECCION = 'balanced_accuracy'
SVM_GRID_N_JOBS = -1           # solo la busqueda en grid se paraleliza; su tiempo se reporta aparte

# ---- CNN-1D (Fase 6) --------------------------------------------------------
# Entrada de la CNN (una sola clave decide los canales):
#   'ejes_crudos' (v1): ax, ay, az, |a|  -> 4 canales. Incluye la orientacion del collar.
#   'mag_din'     (v2-v4): |a| y ||a - media de la ventana|| (VeDBA muestra a muestra) ->
#                       2 canales, invariantes a la orientacion, las mismas senales de las que
#                       salen las features inv_ de la SVM.
#   'mag_din_cal' (v5): mag_din + un tercer canal 'cal_ang' = angulo muestra a muestra entre
#                       a(t) y una referencia de orientacion FIJA POR VACA (ver CAL_BANDA_HZ /
#                       CAL_MIN_VENTANAS abajo y entrenamiento.calcular_referencia_vacas).
#   'mag_din_cal_gir' (v6): mag_din_cal + un cuarto canal 'gir_din' = ||w(t) - media de la
#                       ventana|| del giroscopio crudo (BNO055_GX/GY/GZ), invariante al montaje
#                       y sin el sesgo constante de ~21 grados/s. Requiere VARIANTE_DATOS =
#                       'accel_gir' (el giroscopio crudo tiene que estar en el ventaneo).
# Se calculan al cargar los datos y dentro del tiempo de inferencia (entrenamiento.construir_entrada).
_CANALES_POR_ENTRADA = {'ejes_crudos': 4, 'mag_din': 2, 'mag_din_cal': 3, 'mag_din_cal_gir': 4}

# ---- calibracion de orientacion por vaca (v5) -------------------------------
# Referencia por vaca = direccion mediana de la gravedad (componente estatica de la ventana)
# sobre las ventanas "tipo caminata" de esa vaca (criterio R2 de la sonda, sin usar 'clase'):
# frecuencia dominante en CAL_BANDA_HZ Y VeDBA por encima de la mediana de VeDBA de esa vaca.
# Si hay menos de CAL_MIN_VENTANAS con ese criterio, se relaja a solo la banda de frecuencia;
# si aun asi son pocas, a todas las ventanas con frecuencia dominante > 0 (bitácora,
# "Orientacion calibrada y giroscopio — sonda y especificacion"). Se usan solo si
# CNN['entrada'] == 'mag_din_cal'.
CAL_BANDA_HZ = (0.7, 1.5)
CAL_MIN_VENTANAS = 20

# ---- giroscopio (v6) ---------------------------------------------------------
# Banda de la potencia espectral relativa de gir_din que se agrega como feature de la SVM
# (mismo metodo que las bandas inv_esp_p_* de la Fase 2: FFT, excluye DC, potencia relativa).
GIR_BANDA_POT_HZ = (0.5, 1.5)

# Features extra de la SVM ademas de las 20 inv_: 'cal_ang_media'/'cal_ang_sd' (v5, canal
# cal_ang) y 'gir_media'/'gir_sd'/'gir_p75'/'gir_max'/'gir_pot_05a15' (v6, estadisticos del
# canal gir_din). El mapeo nombre -> (canal, estadistico) esta en entrenamiento._MAPA_EXTRA.
# Vacio en v1-v4, v7, v9 y v10 (la SVM de esos experimentos es la de v1: solo 20 inv_).
SVM_FEATURES_EXTRA = _P['SVM_FEATURES_EXTRA']

# ---- redes sobre las 20 features (v10) ---------------------------------------
# None, o {'modelos': ['cnn_literal', 'mlp'], 'mlp_capas': [64, 32]}: redes que reciben las 20
# features inv_ estandarizadas con el train (13_redes_features_cv.py), con el protocolo nuevo de
# CNN['protocolo'] == 'cv_interna'. 'cnn_literal': la misma arquitectura de la CNN-1D (3 bloques
# conv 16/32/64, kernel 5, padding que conserva el largo) con 1 canal x 20 posiciones. 'mlp':
# 20 -> mlp_capas -> 4 con ReLU.
REDES_FEATURES = _P['REDES_FEATURES']
if REDES_FEATURES is not None:
    assert set(REDES_FEATURES['modelos']) <= {'cnn_literal', 'mlp'}, REDES_FEATURES

# ---- aumentacion de la CNN por rotacion (v7) --------------------------------
# None (v1-v6): sin aumentacion. 'rotacion_so3' (v7): en cada epoca, cada ventana de TRAIN se
# rota con una matriz de rotacion 3D aleatoria uniforme distinta (misma rotacion para sus T
# muestras); |a| no se toca. Nunca se aplica a validacion, test ni inferencia. Solo tiene efecto
# con CNN['entrada'] == 'ejes_crudos' (ver cnn.entrenar / cnn.norma_ejes_crudos_rotados).
# bitácora, "v7 — ejes crudos + rotaciones al azar: especificacion".

# CNN: ver _CNN_BASE y _CAMBIOS arriba (base = v6; cada experimento define solo lo que cambia).
CNN = _P['CNN']
assert CNN['entrada'] in _CANALES_POR_ENTRADA, CNN['entrada']
assert CNN.get('aumentacion') in (None, 'rotacion_so3'), CNN.get('aumentacion')
assert CNN['protocolo'] in ('validacion_simple', 'cv_interna'), CNN['protocolo']
assert SVM_ENTRADA == 'features' or CNN['entrada'] == 'ejes_crudos', 'serie_cruda solo con ejes_crudos (v10)'
CNN['canales_entrada'] = _CANALES_POR_ENTRADA[CNN['entrada']]   # los canales salen de 'entrada'

# ---- medicion de tiempos de inferencia (Fase 6) -----------------------------
TIMING_VENTANAS = 200          # ventanas de test muestreadas (equiespaciadas)
TIMING_REPS = 5                # repeticiones por ventana; se toma la mediana

# ---- metricas (Fase 5) ------------------------------------------------------
METRICAS = ['precision', 'recall', 'f1', 'balanced_accuracy', 'f1_macro', 'mcc',
            'roc_auc', 'pr_auc', 'matriz_confusion']


_RUTAS = {'BASE', 'OUT', 'OUT_FOLDS', 'OUT_REPRO', 'OUT_RESULTADOS_RAIZ', 'OUT_RESULTADOS',
          'OUT_LOGS', 'OUT_REPRO_EXP', 'DIR_MODELOS', 'ENTRADAS', 'ENTRADAS_ORIGINAL',
          'DIR_VENTANEO', 'RUTA_FOLDS_ORIGINAL', 'RUTA_FOLDS_VENTANEO'}

# Lo que entra en la huella de un experimento: todo valor que cambia el modelo entrenado.
# Quedan afuera a proposito lo que no lo cambia (paralelismo de la busqueda, mediciones de
# tiempo, lista de metricas, nombres de esquemas) y el propio nombre del experimento.
HUELLA_CLAVES = ['SEED', 'SEMILLAS_CNN', 'F_MUESTREO_HZ', 'VENTANA_MUESTRAS', 'PASO_MUESTRAS',
                 'BANDAS_ESPECTRALES_HZ', 'VARIANTE_DATOS', 'CLASES', 'K_EXTERNO', 'K_INTERNO',
                 'CAL_BANDA_HZ', 'CAL_MIN_VENTANAS', 'GIR_BANDA_POT_HZ', 'SVM_FEATURES_PREFIJO',
                 'SVM_FEATURES_EXTRA', 'SVM_CLASS_WEIGHT', 'SVM_GRID', 'SVM_METRICA_SELECCION',
                 'SVM_ENTRADA', 'REDES_FEATURES', 'CNN']


def como_dict():
    """Todas las constantes en un dict serializable (rutas excluidas)."""
    return {k: v for k, v in globals().items() if k.isupper() and not k.startswith('_')
            and k not in _RUTAS and k != 'HUELLA_CLAVES'}


def config_huella_dict():
    """Subconjunto de la configuracion que afecta al modelo (lo que se hashea).

    Regla general de compatibilidad: cuando se agrega una clave nueva a HUELLA_CLAVES (o a
    CNN) para una funcionalidad que un experimento viejo no tenia y no usa, esa clave se saca
    del dict ANTES de hashear si vale lo mismo que hubiera valido implicitamente antes de que
    la clave existiera. Asi los experimentos viejos siguen dando la huella con la que se
    registraron, aunque el codigo de hoy tenga mas claves que el de entonces. Sin esto, agregar
    cualquier configuracion nueva correrIa toda la huella de los experimentos anteriores sin que
    nada lo avise (paso con VARIANTE_DATOS/CAL_*: se agregaron a HUELLA_CLAVES sin este cuidado
    y rompieron v1-v4 en silencio hasta que v7 lo verifico a mano contra experimentos.csv)."""
    g = globals()
    d = {k: g[k] for k in HUELLA_CLAVES}
    cnn = dict(d['CNN'])
    entrada = cnn.get('entrada')
    if entrada == 'ejes_crudos':
        # v1 se registro antes de que existiera 'entrada': con 'ejes_crudos' la clave no entra en
        # la huella, asi v1 (y v7, que tambien usa 'ejes_crudos') dan la misma base que v1.
        cnn.pop('entrada', None)
    if cnn.get('aumentacion') is None:
        # v1-v6 se registraron antes de que existiera 'aumentacion': con None (sin aumentacion)
        # la clave no entra en la huella. Solo 'rotacion_so3' (v7) la deja entrar.
        cnn.pop('aumentacion', None)
    if cnn.get('protocolo') == 'validacion_simple':
        # v1-v7 se registraron antes de que existiera el protocolo nuevo: con 'validacion_simple'
        # (lo implicito de antes) ni el protocolo ni su grilla entran en la huella.
        for k in ('protocolo', 'grilla_lr', 'grilla_batch'):
            cnn.pop(k, None)
    d['CNN'] = cnn

    if g['SVM_ENTRADA'] == 'features':
        d.pop('SVM_ENTRADA', None)          # lo implicito antes de v10
    if not g['REDES_FEATURES']:
        d.pop('REDES_FEATURES', None)       # sin redes sobre features = lo implicito antes de v10

    if entrada not in ('mag_din_cal', 'mag_din_cal_gir'):
        # CAL_BANDA_HZ/CAL_MIN_VENTANAS solo importan si 'cal_ang' esta en juego (v5+). Antes de
        # v5 no existian: se sacan salvo que la entrada realmente las use.
        d.pop('CAL_BANDA_HZ', None)
        d.pop('CAL_MIN_VENTANAS', None)
    if entrada != 'mag_din_cal_gir':
        # GIR_BANDA_POT_HZ solo importa con 'gir_din' (v6+).
        d.pop('GIR_BANDA_POT_HZ', None)
    if g['VARIANTE_DATOS'] == 'accel':
        # 'accel' es la variante implicita de antes de que VARIANTE_DATOS existiera (v1-v5):
        # con ese valor la clave no entra en la huella. Solo 'accel_gir' (v6+) la deja entrar.
        d.pop('VARIANTE_DATOS', None)
    if not g['SVM_FEATURES_EXTRA']:
        # lista vacia = lo implicito antes de v5 (no existia la clave). Se saca para que v1-v4
        # den la misma huella que antes de que SVM_FEATURES_EXTRA existiera.
        d.pop('SVM_FEATURES_EXTRA', None)
    return d


def huella_config():
    """SHA-256 de la configuracion que afecta al modelo."""
    import hashlib
    import json
    txt = json.dumps(config_huella_dict(), sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(txt.encode('utf-8')).hexdigest()
