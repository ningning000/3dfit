"""Fixed beam parameters and exact persistent reuse of topology reconstruction."""
import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_key] = '1'
import ast
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import json
import fcntl
from pathlib import Path
import pickle
import time
import types
import numpy as np

HERE = Path(__file__).resolve().parent


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temporary.replace(path)


def load_single_namespace(output):
    """Define frozen single-record functions without running their experiment."""
    source = (HERE / 'single_trial_cell_snapshot.py').read_text()
    ns = dict(__name__='xjtu_beam', XJTU_CODE_ROOT=HERE, XJTU_OUTPUT_ROOT=Path(output),
              XJTU_DATA_ROOT=Path(os.environ['BEAM_DATA']))
    exec(compile(source, str(HERE / 'single_trial_cell_snapshot.py'), 'exec'), ns)
    return ns


class CachedTopology:
    """Reuse exact cluster outputs for identical data, parameters and sources."""
    def __init__(self, namespace):
        self.ns = namespace
        self.original_cluster = namespace['XJTU_TOPO'].cluster_centroids
        self.memory = OrderedDict()
        self.calls = self.memory_hits = self.disk_hits = self.calculations = 0
        self.source_hashes = {name: sha_file(HERE / name)
                              for name in ('topology_snapshot.py', 'etvm_adapter.py')}
        self.folder = None
        self.cache_folder = None

    @contextmanager
    def active(self, folder):
        topo, adapter = self.ns['XJTU_TOPO'], self.ns['XJTU_ETVM']
        previous_cluster, previous_out = topo.cluster_centroids, adapter.OUT
        previous_duration = adapter.OBSERVATION_DURATION_S
        previous_folder = self.folder
        previous_cache_folder = self.cache_folder
        self.folder = Path(folder)
        self.cache_folder = Path(self.ns.get('XJTU_TOPOLOGY_CACHE_ROOT', self.folder / 'topology_cache'))
        self.cache_folder.mkdir(parents=True, exist_ok=True)
        adapter.OUT = self.folder
        adapter.OBSERVATION_DURATION_S = self.ns['XJTU_DURATION_S']
        topo.cluster_centroids = self.cluster
        try:
            yield
        finally:
            topo.cluster_centroids = previous_cluster
            adapter.OUT = previous_out
            adapter.OBSERVATION_DURATION_S = previous_duration
            self.folder = previous_folder
            self.cache_folder = previous_cache_folder

    def cluster(self, events, reference, roi, parameters):
        self.calls += 1
        key = hashlib.sha256(json.dumps(dict(
            event_sha256=hashlib.sha256(events.tobytes()).hexdigest(),
            dtype=repr(events.dtype.descr), reference_us=int(reference),
            roi=tuple(value.item() if isinstance(value, np.generic) else value for value in roi),
            parameters=asdict(parameters), sources=self.source_hashes,
            fs=float(self.ns['XJTU_TOPO'].FS)), sort_keys=True).encode()).hexdigest()
        if key in self.memory:
            self.memory_hits += 1
            self.memory.move_to_end(key)
            return self.memory[key]
        path = self.cache_folder / (key + '.pkl')
        # Separate workers may request the same calibration cache. Compute once.
        with path.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            if path.exists():
                with path.open('rb') as handle:
                    result = pickle.load(handle)
                self.disk_hits += 1
            else:
                result = self.original_cluster(events, reference, roi, parameters)
                temporary = path.with_suffix('.tmp')
                with temporary.open('wb') as handle:
                    pickle.dump(result, handle, protocol=4)
                temporary.replace(path)
                self.calculations += 1
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        self.memory[key] = result
        while len(self.memory) > 2:
            self.memory.popitem(last=False)
        return result

    def counters(self):
        return dict(calls=self.calls, calculations=self.calculations,
                    memory_hits=self.memory_hits, disk_hits=self.disk_hits)


def fixed_etvm_function(namespace, parameters, parameter_fingerprint):
    """Original topology arithmetic; one frozen parameter set for all records."""
    cache = CachedTopology(namespace)

    def run_fixed(events, segment_start_s, search_band_hz):
        started = time.perf_counter()
        positive = namespace['xjtu_pack_events'](events[events['p'] == 1])
        swapped = positive.copy()
        swapped['x'], swapped['y'] = positive['y'].copy(), positive['x'].copy()
        original_roi = namespace['XJTU_ROI']
        roi = (original_roi[2], original_roi[3], original_roi[0], original_roi[1])
        reference = int(round(segment_start_s * 1e6))
        p = namespace['XJTU_TOPO'].Parameters(**parameters)
        folder = Path(namespace['XJTU_OUTPUT_ROOT'])
        stem = namespace.get('XJTU_CASE_ID', 'beam_record')
        before = cache.counters()
        with cache.active(folder):
            metadata = namespace['XJTU_ETVM'].etvm(swapped, reference, roi, p, stem)
        with np.load(folder / 'signals' / (stem + '_ETVM.npz')) as saved:
            times, displacement = saved['time_s'], saved['displacement_px']
            frequencies, magnitude = saved['frequencies_hz'], saved['magnitude']
        valid = np.flatnonzero((frequencies >= search_band_hz[0]) & (frequencies <= search_band_hz[1]))
        peak = int(valid[np.argmax(magnitude[valid])])
        amplitude = 2 * magnitude / max(np.hanning(len(displacement)).sum(), 1e-15)
        metadata.update(fallback_triggered=False, effective_parameters=dict(parameters),
            parameter_policy='one frozen beam calibration for every record; no per-record parameter search',
            parameter_fingerprint=parameter_fingerprint, coordinate_handling='fixed_x_y_swap_without_PCA',
            topology_cache={k: cache.counters()[k] - before[k] for k in before})
        return dict(method='ETVM', times=times, displacement=displacement,
            reported_frequency_hz=metadata['frequency_hz'], event_count=len(positive),
            valid_window_ratio=metadata['time_coverage'], etvm_metadata=metadata,
            runtime_s=time.perf_counter() - started,
            fft=dict(frequencies=frequencies, magnitude=magnitude, amplitude_spectrum=amplitude,
                     peak_index=peak, frequency_hz=metadata['frequency_hz'], amplitude=float(amplitude[peak])))

    # The existing case output context changes function.__globals__.
    # Give this wrapper the same namespace, leaving all original functions intact.
    function = types.FunctionType(run_fixed.__code__, namespace, 'xjtu_run_etvm',
                                  run_fixed.__defaults__, run_fixed.__closure__)
    function.__kwdefaults__ = run_fixed.__kwdefaults__
    return function, cache
