"""Shared estimator settings and FFT amplitude readout for the rod and loudspeaker."""
from dataclasses import replace
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
CODE=ROOT/'methods'
_spec=importlib.util.spec_from_file_location('rod_loudspeaker_kernels',CODE/'methods_snapshot.py')
F=importlib.util.module_from_spec(_spec);sys.modules[_spec.name]=F;_spec.loader.exec_module(F)
F.cv2.setNumThreads(1)
METHOD=replace(F.INTEGER_METHOD,frame_dt_s=.0005,evaluation_dt_s=1/5000.)
SEARCH=replace(F.INTEGER_SEARCH);PERIOD=replace(F.INTEGER_PERIOD);BLOCK=replace(F.INTEGER_BLOCK)
FFT_INTERVAL=(.01,.09)
QUERY=.01+np.arange(400)/5000.

def serial(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,Path):return str(value)
    raise TypeError(type(value).__name__)

def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,default=serial,indent=2,ensure_ascii=False)+'\n');tmp.replace(path)

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def fft_amplitude(curve,frequency):
    spectrum=F.rectangular_amplitude(QUERY,curve,METHOD.frequency_band_hz)
    axis=spectrum['frequencies_hz'];valid=np.flatnonzero((axis>=5)&(axis<=1500)&(axis>0)&(axis<2500))
    peak=int(valid[np.argmin(abs(axis[valid]-frequency))])
    return dict(amplitude_px=float(2*spectrum['magnitude'][peak]/len(curve)),peak_index=peak,
        peak_frequency_hz=float(axis[peak]),peak_magnitude=float(spectrum['magnitude'][peak]),spectrum=spectrum)
