"""
Fase 6 - CNN-1D (modulo importable): red, entrenamiento, exportacion y tiempos.

Arquitectura fija (config.CNN): 3 bloques Conv1d -> BatchNorm -> ReLU -> MaxPool con
16/32/64 canales y kernel 5, global average pooling y una capa densa. Entrada (C, T) segun
cfg.CNN['entrada'] ('ejes_crudos': [ax, ay, az, |a|]; 'mag_din'/'mag_din_cal'/'mag_din_cal_gir':
ver entrenamiento.construir_entrada), normalizada por canal con media/desvio del train de cada
fold (ver norma_canal / norma_ejes_crudos_rotados).
Perdida: CrossEntropyLoss con pesos w_c = n_total / (4 * n_c), recalculados en cada fold
solo con las ventanas que efectivamente entrenan. CPU, hilos por defecto de PyTorch.

El barajado de cada epoca usa un torch.Generator con la semilla de la corrida (equivale
al generador del DataLoader, sin la dependencia). Un ultimo batch de 1 ventana se omite
porque BatchNorm no puede normalizar un solo elemento.

Aumentacion por rotacion (cfg.CNN['aumentacion'] == 'rotacion_so3', v7): en cada epoca, cada
ventana de TRAIN se rota con una matriz de rotacion 3D aleatoria uniforme distinta (misma
rotacion para sus T muestras); |a| no se toca. Nunca se aplica a validacion, test ni inferencia.
Ver rotaciones_aleatorias / aplicar_rotacion.
"""
import copy
import os
import random
import time
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score

import config as cfg
import entrenamiento as ent

N_CLASES = len(cfg.CLASES)


class CNN1D(nn.Module):
    def __init__(self, canales_entrada=None, bloques=None, kernel=None, n_clases=N_CLASES):
        super().__init__()
        canales_entrada = canales_entrada or cfg.CNN['canales_entrada']
        bloques = bloques or cfg.CNN['bloques_canales']
        kernel = kernel or cfg.CNN['kernel']
        capas, c_in = [], canales_entrada
        for c in bloques:
            capas += [nn.Conv1d(c_in, c, kernel, padding=kernel // 2), nn.BatchNorm1d(c),
                      nn.ReLU(), nn.MaxPool1d(2)]
            c_in = c
        self.features = nn.Sequential(*capas)
        self.head = nn.Linear(c_in, n_clases)

    def forward(self, x):                       # x: (B, C, 50) -> logits (B, 4)
        return self.head(self.features(x).mean(dim=-1))


class CNNLiteral(nn.Module):
    """v10: la MISMA arquitectura de CNN1D (3 bloques conv 16/32/64, kernel 5, padding que conserva
    el largo, promedio global y capa densa) sobre las N features como una serie de 1 canal x N
    posiciones. Recibe (B, N)."""
    def __init__(self, n_clases=N_CLASES):
        super().__init__()
        self.red = CNN1D(canales_entrada=1, n_clases=n_clases)

    def forward(self, x):                       # x: (B, N) -> (B, 1, N) -> logits (B, 4)
        return self.red(x.unsqueeze(1))


class MLP(nn.Module):
    """v10: N -> capas -> 4 con ReLU (por defecto 20 -> 64 -> 32 -> 4). Recibe (B, N)."""
    def __init__(self, n_entrada, capas=None, n_clases=N_CLASES):
        super().__init__()
        capas = capas or cfg.REDES_FEATURES['mlp_capas']
        mods, c_in = [], n_entrada
        for c in capas:
            mods += [nn.Linear(c_in, c), nn.ReLU()]
            c_in = c
        mods.append(nn.Linear(c_in, n_clases))
        self.red = nn.Sequential(*mods)

    def forward(self, x):
        return self.red(x)


def configurar_determinismo():
    torch.use_deterministic_algorithms(True)


def fijar_semilla(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def n_parametros(model):
    return int(sum(p.numel() for p in model.parameters()))


def pesos_clase(y_idx):
    """w_c = n_total / (n_clases * n_c) con los conteos del train del fold (0 si n_c = 0)."""
    n = np.bincount(y_idx, minlength=N_CLASES).astype(float)
    with np.errstate(divide='ignore'):
        w = np.where(n > 0, n.sum() / (N_CLASES * n), 0.0)
    return w.astype(np.float32)


def norma_canal(X):
    """Media y desvio por canal sobre todas las muestras de todas las ventanas de X.
    Con CNN['aumentacion'] == 'rotacion_so3' (v7) se delega en norma_ejes_crudos_rotados:
    con rotaciones completas los tres ejes son estadisticamente equivalentes, asi que
    normalizarlos por eje con estadisticas de datos sin rotar seria incoherente con lo que la
    red ve en entrenamiento (bitácora, "v7 — ejes crudos + rotaciones al azar")."""
    if cfg.CNN.get('aumentacion') == 'rotacion_so3':
        return norma_ejes_crudos_rotados(X)
    return X.mean(axis=(0, 2)).astype(np.float32), (X.std(axis=(0, 2)) + 1e-8).astype(np.float32)


def norma_ejes_crudos_rotados(X):
    """X: (N,4,T) = [ax,ay,az,|a|]. ax,ay,az: SIN restar media (una rotacion cambia el signo de
    cada eje; forzar media 0 es lo unico coherente), con UNA escala comun = desvio de todos los
    valores de ax,ay,az juntos (no una por eje). |a| (invariante a la rotacion): media y desvio
    propios, como en cualquier otro canal."""
    ejes = X[:, :3, :]
    escala = float(ejes.std()) + 1e-8
    media = np.array([0.0, 0.0, 0.0, float(X[:, 3, :].mean())], dtype=np.float32)
    desvio = np.array([escala, escala, escala, float(X[:, 3, :].std()) + 1e-8], dtype=np.float32)
    return media, desvio


def normalizar(X, media, desvio):
    return ((X - media[None, :, None]) / desvio[None, :, None]).astype(np.float32)


def norma_features(F):
    """v10: media y desvio de CADA feature (columna) sobre las ventanas de F, (N, n_features)."""
    return F.mean(axis=0).astype(np.float32), (F.std(axis=0) + 1e-8).astype(np.float32)


def normalizar_features(F, media, desvio):
    return ((F - media[None, :]) / desvio[None, :]).astype(np.float32)


# --------------------------------------------------- aumentacion por rotacion (v7) --
def rotaciones_aleatorias(n, rng):
    """n rotaciones 3D uniformes en SO(3), como matrices (n,3,3). Metodo: 4 gaussianas
    estandar normalizadas a norma 1 son un cuaternion unitario uniformemente distribuido en la
    esfera S^3, que mapea a una rotacion uniforme en SO(3) (doble cobertura, sin sesgo)."""
    q = rng.standard_normal((n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((n, 3, 3), dtype=np.float64)
    R[:, 0, 0] = 1 - 2 * (y * y + z * z); R[:, 0, 1] = 2 * (x * y - z * w); R[:, 0, 2] = 2 * (x * z + y * w)
    R[:, 1, 0] = 2 * (x * y + z * w); R[:, 1, 1] = 1 - 2 * (x * x + z * z); R[:, 1, 2] = 2 * (y * z - x * w)
    R[:, 2, 0] = 2 * (x * z - y * w); R[:, 2, 1] = 2 * (y * z + x * w); R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def aplicar_rotacion(X, R):
    """X: (N,4,T) = [ax,ay,az,|a|]. R: (N,3,3) — una matriz de rotacion por ventana, aplicada
    IGUAL a las T muestras de esa ventana (la misma matriz para toda la ventana). |a| no se
    toca: es invariante a la rotacion por construccion."""
    ejes = X[:, :3, :].astype(np.float64)                    # (N,3,T)
    rotados = np.einsum('nij,njt->nit', R, ejes)              # aplica R por ventana, para todo T
    out = X.copy()
    out[:, :3, :] = rotados.astype(X.dtype)
    return out


def entrenar(Xtr, ytr, Xva, yva, semilla, epocas_fijas=None, log=print, etiqueta='',
             lr=None, batch=None, fabrica=None):
    """Entrena una CNN. Xtr/Xva ya normalizados, y_* como indices de clase.
    Con validacion: early stopping (paciencia cfg) sobre la perdida ponderada de validacion,
    y se restauran los pesos de la mejor epoca. Con epocas_fijas (modelo final): entrena
    exactamente ese numero de epocas, sin validacion.
    Con CNN['aumentacion'] == 'rotacion_so3' (v7): en CADA epoca se aplica una rotacion 3D
    aleatoria distinta a cada ventana de Xtr (misma rotacion para sus T muestras), con un
    generador propio sembrado con 'semilla' — reproducible, independiente del barajado de
    batches. Xva/Xte NUNCA se rotan (no hay aumentacion fuera de entrenar()).
    'lr' y 'batch' (por defecto cfg.CNN['lr'] / ['batch']) y 'fabrica' (callable sin argumentos que
    devuelve el modelo; por defecto CNN1D) los usa el protocolo con validacion cruzada interna
    (seleccionar_y_reentrenar); sin ellos el comportamiento es el de siempre.
    Devuelve (modelo, historial, mejor_epoca, epocas_ejecutadas, segundos)."""
    c = cfg.CNN
    lr = c['lr'] if lr is None else lr
    batch = c['batch'] if batch is None else batch
    fijar_semilla(semilla)
    model = (fabrica or CNN1D)()
    w = torch.tensor(pesos_clase(ytr))
    crit = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(semilla)
    aumentar = c.get('aumentacion') == 'rotacion_so3'
    rng_rot = np.random.default_rng(semilla) if aumentar else None
    yt = torch.from_numpy(ytr).long()
    Xt_fijo = None if aumentar else torch.from_numpy(Xtr)
    if Xva is not None:
        Xv, yv = torch.from_numpy(Xva), torch.from_numpy(yva).long()

    n = len(Xtr)
    max_ep = epocas_fijas or c['epocas_max']
    hist, mejor, mejor_ep, sin_mejora, mejor_estado = [], np.inf, 0, 0, None
    t0 = time.perf_counter()
    for ep in range(1, max_ep + 1):
        model.train()
        if aumentar:
            R = rotaciones_aleatorias(n, rng_rot)
            Xt = torch.from_numpy(aplicar_rotacion(Xtr, R))
        else:
            Xt = Xt_fijo
        perm = torch.randperm(n, generator=gen)
        perdidas = []
        for i in range(0, n, batch):
            b = perm[i:i + batch]
            if len(b) < 2:
                continue
            opt.zero_grad()
            loss = crit(model(Xt[b]), yt[b])
            loss.backward()
            opt.step()
            perdidas.append(loss.item())
        fila = {'epoca': ep, 'loss_train': float(np.mean(perdidas))}

        if Xva is not None:
            model.eval()
            with torch.no_grad():
                vl = crit(model(Xv), yv).item()          # media ponderada sobre todo el set de validacion
            fila['loss_val'] = vl
            if vl < mejor:
                mejor, mejor_ep, sin_mejora = vl, ep, 0
                mejor_estado = copy.deepcopy(model.state_dict())
            else:
                sin_mejora += 1
        hist.append(fila)
        if ep == 1 or ep % 5 == 0:
            log('  %s epoca %3d/%d  loss_train %.4f%s' % (
                etiqueta, ep, max_ep, fila['loss_train'],
                '  loss_val %.4f (mejor %.4f @ %d)' % (fila['loss_val'], mejor, mejor_ep) if Xva is not None else ''))
        if Xva is not None and sin_mejora >= c['paciencia_early_stopping']:
            log('  %s early stopping en la epoca %d (mejor: %d)' % (etiqueta, ep, mejor_ep))
            break
    seg = time.perf_counter() - t0
    if mejor_estado is not None:
        model.load_state_dict(mejor_estado)
    model.eval()
    return model, hist, (mejor_ep if Xva is not None else None), len(hist), seg


def predecir(model, Xn, lote=1024):
    """Softmax por clase, (n, 4), en el orden de cfg.CLASES."""
    model.eval()
    salida = []
    with torch.no_grad():
        for i in range(0, len(Xn), lote):
            salida.append(torch.softmax(model(torch.from_numpy(Xn[i:i + lote])), dim=1).numpy())
    return np.concatenate(salida)


# --------------------------------- protocolo con validacion cruzada interna (v8-v10) --
def _silencio(*a, **k):
    pass


def _ba(y_true, y_pred):
    """Exactitud balanceada sobre las clases presentes en y_true (igual que el scoring de la
    busqueda en grid de la SVM). Una clase predicha pero ausente de y_true no cuenta."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return float(balanced_accuracy_score(y_true, y_pred))


def seleccionar_y_reentrenar(Xtr, ytr, gtr, semilla, fn_norma, fn_aplicar, fabrica, log=print, etiqueta=''):
    """Protocolo nuevo de las redes (bitácora, "Protocolo nuevo (v8-v10)", aprobado por la tutora)
    para UN fold externo y UNA semilla. Xtr/ytr/gtr: ventanas de TRAIN del fold externo SIN normalizar
    (Xtr de cualquier forma que 'fabrica' entienda), indices de clase y vaca de cada ventana.
      1. Validacion cruzada interna de K_INTERNO grupos por vaca: el MISMO split que usa la SVM
         (entrenamiento.split_interno).
      2. Grilla cfg.CNN['grilla_lr'] x ['grilla_batch']: cada combinacion se entrena en los 4 grupos
         con early stopping (paciencia y maximo de epocas de cfg.CNN; la 'mejor epoca' es la de menor
         perdida ponderada de validacion, como en el protocolo anterior) y se guarda la exactitud
         balanceada de validacion y la mejor epoca de cada grupo. En cada grupo la normalizacion y los
         pesos de clase salen solo de las ventanas que entrenan.
      3. Se elige la combinacion con mayor exactitud balanceada media de los 4 grupos (empate: la
         primera en el orden de la grilla).
      4. Epocas finales = promedio de las 4 mejores epocas de esa combinacion, redondeado (.5 hacia arriba).
      5. Reentreno desde cero con TODAS las ventanas de train, esa combinacion y esas epocas, sin
         validacion; normalizacion y pesos de clase con todas ellas.
    fn_norma(X) -> (media, desvio) y fn_aplicar(X, media, desvio) -> X normalizado: (norma_canal,
    normalizar) para la CNN-1D sobre la serie, (norma_features, normalizar_features) para las redes
    sobre features. Devuelve un dict con el modelo final, su historial, la normalizacion, la
    combinacion elegida, la tabla completa de la grilla interna (una fila por combinacion y grupo),
    su resumen por combinacion y los tiempos (busqueda / reentreno)."""
    c = cfg.CNN
    splits = ent.split_interno(np.array(cfg.CLASES)[ytr], gtr)
    filas, t0 = [], time.perf_counter()
    for lr in c['grilla_lr']:
        for batch in c['grilla_batch']:
            bas, eps = [], []
            for k, (a, b) in enumerate(splits):
                media, desvio = fn_norma(Xtr[a])
                Xa, Xb = fn_aplicar(Xtr[a], media, desvio), fn_aplicar(Xtr[b], media, desvio)
                model, hist, mejor_ep, n_ep, seg = entrenar(Xa, ytr[a], Xb, ytr[b], semilla, log=_silencio,
                                                            lr=lr, batch=batch, fabrica=fabrica)
                ba = _ba(ytr[b], predecir(model, Xb).argmax(1))
                filas.append({'lr': lr, 'batch': batch, 'grupo': k, 'vacas_validacion': ' '.join(ent.vacas(gtr, b)),
                              'n_validacion': len(b), 'ba_val': ba, 'mejor_epoca': mejor_ep,
                              'epocas_ejecutadas': n_ep, 'loss_val_mejor': min(h['loss_val'] for h in hist),
                              't_s': round(seg, 3)})
                bas.append(ba)
                eps.append(mejor_ep)
            log('%s grilla lr %g batch %3d: BA de validacion %.3f (grupos %s) | mejores epocas %s'
                % (etiqueta, lr, batch, float(np.mean(bas)), ' '.join('%.3f' % x for x in bas), eps))
    t_busqueda = time.perf_counter() - t0

    tabla = pd.DataFrame(filas)
    resumen = (tabla.groupby(['lr', 'batch'], sort=False)
               .agg(ba_media=('ba_val', 'mean'), ba_sd=('ba_val', 'std'), epocas_media=('mejor_epoca', 'mean'),
                    t_s=('t_s', 'sum')).reset_index())
    i = int(np.argmax(resumen.ba_media.to_numpy()))
    fila = resumen.iloc[i]
    epocas_por_grupo = tabla[(tabla.lr == fila.lr) & (tabla.batch == fila.batch)].mejor_epoca.tolist()
    elegida = {'lr': float(fila.lr), 'batch': int(fila.batch), 'epocas': max(1, int(np.floor(fila.epocas_media + 0.5))),
               'ba_cv_interna': float(fila.ba_media), 'epocas_por_grupo': [int(e) for e in epocas_por_grupo]}
    log('%s elegida: lr %g batch %d | BA de validacion %.3f | epocas por grupo %s -> %d'
        % (etiqueta, elegida['lr'], elegida['batch'], elegida['ba_cv_interna'], elegida['epocas_por_grupo'],
           elegida['epocas']))

    media, desvio = fn_norma(Xtr)
    Xn = fn_aplicar(Xtr, media, desvio)
    model, hist, _, n_ep, t_reentreno = entrenar(Xn, ytr, None, None, semilla, epocas_fijas=elegida['epocas'],
                                                 log=log, etiqueta=etiqueta + ' reentreno', lr=elegida['lr'],
                                                 batch=elegida['batch'], fabrica=fabrica)
    return {'model': model, 'hist': hist, 'media': media, 'desvio': desvio, 'elegida': elegida,
            'tabla': tabla, 'resumen': resumen, 't_busqueda': t_busqueda, 't_reentreno': t_reentreno}


# ------------------------------------------------------------------ export --
def exportar(model, carpeta, media, desvio, Xn_verif, canales=None, entrada=None):
    """state_dict (.pt), ONNX (.onnx, solo la red: la normalizacion va en norm.npz) y verificacion
    del ONNX contra PyTorch. Un fallo de exportacion se registra y no aborta la corrida. La forma
    de la entrada del ONNX sale de Xn_verif ((C, T) en la CNN-1D, (n_features,) en las redes sobre
    features de v10); 'canales'/'entrada' por defecto son los de cfg.CNN['entrada']."""
    info = {}
    ruta_pt = os.path.join(carpeta, 'modelo.pt')
    torch.save(model.state_dict(), ruta_pt)
    info['tamano_kb_nativo'] = ent.kb(ruta_pt)
    canales = ent.NOMBRES_CANALES[cfg.CNN['entrada']] if canales is None else canales
    entrada = cfg.CNN['entrada'] if entrada is None else entrada
    np.savez(os.path.join(carpeta, 'norm.npz'), media=media, desvio=desvio,
             canales=np.array(canales), entrada=np.array(entrada),
             aumentacion=np.array(cfg.CNN.get('aumentacion') or 'ninguna'))

    ruta_o = os.path.join(carpeta, 'modelo.onnx')
    try:
        import onnxruntime as ort
        model.eval()
        torch.onnx.export(model, torch.zeros(1, *Xn_verif.shape[1:]), ruta_o,
                          input_names=['entrada'], output_names=['logits'],
                          dynamic_axes={'entrada': {0: 'batch'}, 'logits': {0: 'batch'}},
                          opset_version=17)
        info['tamano_kb_onnx'] = ent.kb(ruta_o)
        sess = ort.InferenceSession(ruta_o, providers=['CPUExecutionProvider'])
        lo = sess.run(None, {'entrada': Xn_verif})[0]
        with torch.no_grad():
            lt = model(torch.from_numpy(Xn_verif)).numpy()
        info['onnx_max_dif_logits'] = float(np.max(np.abs(lo - lt)))
    except Exception as e:                                    # noqa: BLE001
        info['onnx_error'] = '%s: %s' % (type(e).__name__, e)
    return info


# -------------------------------------------------- inferencia desde crudo --
def medir_inferencia(model, X, idx, media, desvio, referencia=None, G=None):
    """Tiempo por ventana del camino completo desde la ventana cruda (4, T) [+ giroscopio (3, T)
    si corresponde]: construccion de la entrada (con 'mag_din' incluye calcular |a| y la
    magnitud dinamica; con 'mag_din_cal' ademas el angulo contra la referencia de la vaca; con
    'mag_din_cal_gir' ademas la magnitud dinamica del giroscopio — igual que en la SVM entra el
    calculo de las features) + normalizacion + pasada hacia adelante + argmax, en batch de 1.
    Misma muestra y repeticiones que la SVM. Con 'ejes_crudos' (v1) la entrada es la ventana tal
    cual y no hay nada que calcular. 'referencia': None, o array (N,3) con la referencia de la
    vaca de CADA ventana de X (desde v5). 'G': None, o array (N,3,T) con el giroscopio crudo de
    CADA ventana de X (desde v6; ver entrenamiento.calcular_referencia_vacas / construir_entrada).
    Devuelve (mediana_ms, p95_ms)."""

    def una(i):
        ref = referencia[i] if referencia is not None else None
        g = G[i] if G is not None else None
        w = ent.construir_entrada(X[i], ref, g)
        x = torch.from_numpy(((w - media[:, None]) / desvio[:, None]).astype(np.float32))[None]
        with torch.inference_mode():
            return int(model(x).argmax(dim=1))

    return _medir(model, una, idx)


def medir_inferencia_features(model, X, idx, cols, media, desvio, referencia=None, G=None):
    """Igual que medir_inferencia pero para las redes sobre features (v10): el camino completo
    desde la ventana cruda es calcular las features (misma funcion que la SVM,
    svm.features_desde_crudo) + estandarizacion con la media/desvio del train + pasada hacia
    adelante + argmax, en batch de 1."""
    import svm

    def una(i):
        f = svm.features_desde_crudo(X[i], cols, referencia[i] if referencia is not None else None,
                                     G[i] if G is not None else None)
        x = torch.from_numpy(((f - media) / desvio).astype(np.float32))[None]
        with torch.inference_mode():
            return int(model(x).argmax(dim=1))

    return _medir(model, una, idx)


def _medir(model, una, idx):
    model.eval()
    n = min(cfg.TIMING_VENTANAS, len(idx))
    muestra = idx[np.linspace(0, len(idx) - 1, n).astype(int)]
    for i in muestra[:20]:
        una(i)
    por_ventana = []
    for i in muestra:
        ts = []
        for _ in range(cfg.TIMING_REPS):
            t0 = time.perf_counter_ns()
            una(i)
            ts.append(time.perf_counter_ns() - t0)
        por_ventana.append(np.median(ts) / 1e6)
    return float(np.median(por_ventana)), float(np.percentile(por_ventana, 95))
