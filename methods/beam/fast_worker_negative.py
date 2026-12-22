"""Initialize the beam estimators in each worker process."""
import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
import sys
sys.dont_write_bytecode = True
import ast
from contextlib import redirect_stdout, redirect_stderr
import gc
import hashlib
import inspect
import json
from pathlib import Path
import pickle
import time
import traceback
from fast_etvm import fixed_etvm_function, load_single_namespace, save_json, sha_file

HERE = Path(__file__).resolve().parent
_CTX = None


def _factory(namespace):
    path = HERE / 'beam_trial.py'
    exec(compile(path.read_text(), str(path), 'exec'), namespace)
    return namespace['run_xjtu_batch30_inline']()


def initialize(settings):
    global _CTX
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=1)
    output = Path(settings['output'])
    setup = output / '_workers' / str(os.getpid())
    setup.mkdir(parents=True, exist_ok=True)
    with (setup / 'initialization.log').open('a') as log, redirect_stdout(log), redirect_stderr(log):
        namespace = load_single_namespace(setup)
        namespace['XJTU_POST_IMPACT_DELAY_S'] = settings['delay_s']
        namespace['XJTU_TOPOLOGY_CACHE_ROOT'] = Path(settings['topology_cache'])
        compatibility = {"allowed": False}
        from negative_polarity_3dfit import install_negative_3dfit
        install_negative_3dfit(namespace)
        fn, cache = fixed_etvm_function(namespace, settings['parameters'], settings['parameter_fingerprint'])
        namespace['xjtu_run_etvm'] = fn
        namespace['BATCH_OUTPUT_ROOT'] = setup
        namespace['BATCH_RESUME'] = bool(settings['resume'])
        context = _factory(namespace)
    _CTX = dict(context=context, namespace=namespace, cache=cache,
                settings=settings, legacy_compatibility=compatibility)


def process_case(job):
    started = time.perf_counter()
    settings = _CTX['settings']
    case = job['case']
    folder = Path(settings['output']) / 'cases' / case['case_id']
    for name in ('signals', 'fallback', 'native_cache'):
        (folder / name).mkdir(parents=True, exist_ok=True)
    completed = folder / 'completed.json'
    if settings['resume'] and completed.exists():
        saved = json.loads(completed.read_text())
        rows = saved.get('rows', [])
        if saved.get('fingerprint') == job['fingerprint'] and len(rows) == 4 and all(r['success'] for r in rows):
            return dict(rows=rows, worker_pid=os.getpid(), resumed=True, runtime_s=time.perf_counter() - started)
    with (folder / 'execution.log').open('a', buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
        for key in ('XJTU_3DFIT_NEGATIVE_FIT','XJTU_3DFIT_NEGATIVE_INPUT_SHA256','XJTU_3DFIT_NEGATIVE_SOURCE'):
            _CTX['namespace'].pop(key,None)
        reused = []
        save_json(folder / 'cache_reuse.json', dict(compatibility=_CTX['legacy_compatibility'], reused=reused))
        context, ns = _CTX['context'], _CTX['namespace']
        ns['XJTU_CASE_ID'] = case['case_id']
        before = _CTX['cache'].counters()
        with context['case_environment'](folder):
            rows = context['evaluate_case'](case, folder, job['fingerprint'])
        for row in rows:
            row.update(calibration_record=case['case_id'] in settings['calibration_cases'],
                       ETVM_parameter_fingerprint=settings['parameter_fingerprint'], worker_pid=os.getpid())
        after = _CTX['cache'].counters()
        save_json(completed, dict(fingerprint=job['fingerprint'], rows=rows,
            case_runtime_s=time.perf_counter() - started, worker_pid=os.getpid(),
            topology_cache={k: after[k] - before[k] for k in before}))
    _CTX['cache'].memory.clear()
    gc.collect()
    return dict(rows=rows, worker_pid=os.getpid(), resumed=False, runtime_s=time.perf_counter() - started)


def smoke(settings):
    return dict(pid=os.getpid(), parameters=settings['parameters'])
