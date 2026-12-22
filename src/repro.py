"""
Reproducibilidad (modulo importable): huellas, entorno, hardware y manifiesto.

Nada de esto decide ni mide resultados: deja escrito con que datos, software y
maquina se corrio, para que otra persona pueda repetir el ensayo y comprobar que
parte de lo mismo.

Escribe en outputs/reproducibilidad/:
    entorno.json          versiones, hardware, hilos, SHA-256 de las entradas, config
    manifiesto_<script>.json   por corrida: script, salidas (con SHA-256), duracion
y requirements.txt en la raiz del proyecto (versiones fijadas).
"""
import datetime
import hashlib
import importlib
import json
import os
import platform
import sys

import config as cfg

_LOG = None


def iniciar_log(nombre):
    """Abre outputs/logs/<nombre>.log (append). log() escribe a terminal y a disco."""
    global _LOG
    os.makedirs(cfg.OUT_LOGS, exist_ok=True)
    _LOG = open(os.path.join(cfg.OUT_LOGS, nombre + '.log'), 'a', encoding='utf-8')
    log('=' * 30 + ' inicio ' + nombre)


def log(msg):
    linea = '[%s] %s' % (datetime.datetime.now().strftime('%H:%M:%S'), msg)
    print(linea, flush=True)
    if _LOG is not None:
        _LOG.write(linea + '\n')
        _LOG.flush()


PAQUETES = ['numpy', 'pandas', 'scipy', 'scikit-learn', 'torch', 'onnx', 'onnxruntime', 'skl2onnx',
            'openpyxl', 'matplotlib']
_IMPORT = {'scikit-learn': 'sklearn'}


def _rel(ruta):
    try:
        return os.path.relpath(ruta, cfg.BASE)
    except ValueError:                 # otra unidad de disco: se deja la ruta absoluta
        return os.path.abspath(ruta)


def sha256(ruta, bloque=1 << 20):
    h = hashlib.sha256()
    with open(ruta, 'rb') as f:
        for b in iter(lambda: f.read(bloque), b''):
            h.update(b)
    return h.hexdigest()


def versiones():
    out = {}
    for p in PAQUETES:
        try:
            out[p] = importlib.import_module(_IMPORT.get(p, p)).__version__
        except Exception:
            out[p] = None          # no instalado: se declara, no se oculta
    return out


def _cpu_nombre():
    try:
        import winreg
        k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                           r'HARDWARE\DESCRIPTION\System\CentralProcessor\0')
        return winreg.QueryValueEx(k, 'ProcessorNameString')[0].strip()
    except Exception:
        return platform.processor() or None


def _ram_gb():
    try:
        import ctypes

        class MEM(ctypes.Structure):
            _fields_ = [('len', ctypes.c_ulong), ('load', ctypes.c_ulong),
                        ('total', ctypes.c_ulonglong), ('avail', ctypes.c_ulonglong),
                        ('tpage', ctypes.c_ulonglong), ('apage', ctypes.c_ulonglong),
                        ('tvirt', ctypes.c_ulonglong), ('avirt', ctypes.c_ulonglong),
                        ('ext', ctypes.c_ulonglong)]
        m = MEM()
        m.len = ctypes.sizeof(MEM)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return round(m.total / 2 ** 30, 1)
    except Exception:
        return None


def hardware():
    hilos_torch = None
    try:
        import torch
        hilos_torch = torch.get_num_threads()
    except Exception:
        pass
    return {
        'cpu': _cpu_nombre(),
        'nucleos_logicos': os.cpu_count(),
        'ram_gb': _ram_gb(),
        'sistema_operativo': '%s %s' % (platform.system(), platform.version()),
        'hilos_torch_por_defecto': hilos_torch,
        'dispositivo': cfg.CNN['dispositivo'],
    }


def huellas_entradas(entradas=None):
    """SHA-256 de cfg.ENTRADAS (el ventaneo del EXPERIMENTO activo) por defecto. 05_folds.py pasa
    cfg.ENTRADAS_ORIGINAL explicitamente: opera siempre sobre el ventaneo original, sin importar
    que ventaneo tenga configurado el EXPERIMENTO en ese momento."""
    entradas = entradas if entradas is not None else cfg.ENTRADAS
    return {nombre: {'ruta': _rel(ruta), 'sha256': sha256(ruta), 'bytes': os.path.getsize(ruta)}
            for nombre, ruta in entradas.items()}


def escribir_entorno(carpeta=None, entradas=None):
    """entorno.json (en 'carpeta', por defecto outputs/reproducibilidad/) + requirements.txt.
    Los scripts de la Fase 6 pasan cfg.OUT_REPRO_EXP para que cada experimento tenga el suyo."""
    carpeta = carpeta or cfg.OUT_REPRO
    os.makedirs(carpeta, exist_ok=True)
    vs = versiones()
    entorno = {
        'fecha': datetime.datetime.now().isoformat(timespec='seconds'),
        'python': sys.version.split()[0],
        'python_ejecutable': sys.executable,
        'paquetes': vs,
        'hardware': hardware(),
        'entradas': huellas_entradas(entradas),
        'config': cfg.como_dict(),
        'huella_config': cfg.huella_config(),
    }
    with open(os.path.join(carpeta, 'entorno.json'), 'w', encoding='utf-8') as f:
        json.dump(entorno, f, indent=2, ensure_ascii=False)
    with open(os.path.join(cfg.BASE, 'requirements.txt'), 'w', encoding='utf-8') as f:
        f.write('# Python %s\n' % entorno['python'])
        for p, v in vs.items():
            if p == 'torch' and v:
                # 'torch==X+cu121' no existe en el indice normal de pip y cortaria
                # 'pip install -r requirements.txt': se deja comentado y se instala aparte
                base = v.split('+')[0]
                f.write('# torch (version usada: %s): instalar aparte, elegir UNA de las dos\n' % v)
                f.write('#   CPU:       pip install torch==%s --index-url https://download.pytorch.org/whl/cpu\n' % base)
                f.write('#   CUDA 12.1: pip install torch==%s --index-url https://download.pytorch.org/whl/cu121\n' % base)
            else:
                f.write('%s==%s\n' % (p, v) if v else '# %s: no instalado\n' % p)
    return entorno


def escribir_manifiesto(script, salidas, segundos, notas=None, carpeta=None, entradas=None):
    """Un manifiesto por corrida: que script, con que huellas de entrada, que salio y cuanto tardo."""
    carpeta = carpeta or cfg.OUT_REPRO
    os.makedirs(carpeta, exist_ok=True)
    man = {
        'script': script,
        'fecha': datetime.datetime.now().isoformat(timespec='seconds'),
        'duracion_s': round(segundos, 2),
        'seed': cfg.SEED,
        'experimento': cfg.EXPERIMENTO,
        'huella_config': cfg.huella_config(),
        'entradas_sha256': {n: v['sha256'] for n, v in huellas_entradas(entradas).items()},
        'salidas': {_rel(r): sha256(r) for r in salidas},
        'notas': notas or [],
    }
    nombre = 'manifiesto_%s.json' % os.path.splitext(os.path.basename(script))[0]
    with open(os.path.join(carpeta, nombre), 'w', encoding='utf-8') as f:
        json.dump(man, f, indent=2, ensure_ascii=False)
    return os.path.join(carpeta, nombre)
