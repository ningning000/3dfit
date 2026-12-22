"""Fig. 3(a): 16 frequencies, 5 px, 200 ms and eight start phases."""
from pathlib import Path
import os, sys, json, hashlib, subprocess, argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from tempfile import TemporaryDirectory
import multiprocessing as mp

D=Path(__file__).resolve().parent
R=D
sys.path.insert(0,str(R))
import run_accuracy as rod
import numpy as np
import pandas as pd
fkey='reference_frequency_hz'
# Allow a complete 200 ms observation after every phase offset (up to 43.75 ms at 20 Hz).
RENDER_US=250000


def prepare(task):
    f,a=task
    case=('frequency',f,a,RENDER_US/1e6,48.)
    case_dir=cache/rod.case_identifier(case)
    case_dir.mkdir(exist_ok=True,parents=True)
    rod.load_case_events(case,case_dir,'both')
    return f,a

def trial(task):
    f,a,duration,p=task
    case=('frequency',f,a,RENDER_US/1e6,48.)
    start=round(p*1e6/(8*f))
    assert duration+start<=RENDER_US
    folder=cache/rod.case_identifier(case)
    full,_=rod.load_case_events(case,folder,'both')
    assert len(full) and full['t'].max() >= start+duration, 'Incomplete simulated record'
    ev=full[(full['t']>=start)&(full['t']<start+duration)].copy()
    ev['t']-=start
    digest=hashlib.sha256(ev.tobytes()).hexdigest()
    record=dict(experiment='frequency',roi=json.dumps(rod.ROI),reference_us=0,polarity='both',
                duration_s=duration/1e6,frame_dt_s=rod.frame_dt_s('frequency',f),
                input_sha256=digest,input_events=len(ev))
    rows=[]
    for method in rod.METHODS:
        row=dict(record,reference_frequency_hz=f,start_us=start,cycles=f*duration/1e6,
                 phase_index=p,method=method,reference_amplitude_px=a)
        try:
            result=rod.measure_with_protocol(method,ev,record,trackers,'both','reflect')
            hz=float(result['frequency_hz'])
            row.update(frequency_hz=hz,err_pct=abs(hz-f)*100/f,reason=result.get('frequency_failure',''))
        except rod.EXPECTED_ERRORS as err:
            row.update(frequency_hz=np.nan,err_pct=np.nan,reason=str(err))
        assert digest==hashlib.sha256(ev.tobytes()).hexdigest()
        rows.append(row)
    return rows

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=12)
    parser.add_argument('--output', type=Path, required=True)
    args=parser.parse_args()
    D=args.output.resolve()
    D.mkdir(parents=True,exist_ok=True)
    args.amplitudes=[5]
    args.durations_ms=[200]
    args.freq=[20,30,40,50,70,100,150,*range(200,1001,100)]
    args.name='frequency'
    haste=Path(os.environ.get('TIMC_HASTE_DIR', str(rod.ROOT/'external/haste')))
    assert subprocess.check_output(['git','-C',str(haste),'rev-parse','HEAD'],text=True).strip()==rod.HASTE_REVISION
    with TemporaryDirectory() as temp:
        cache=Path(os.environ.get('ROD_SWEEP_CACHE',temp))/rod.GENERATOR_HASH[:12]/str(RENDER_US)
        if os.environ.get('HASTE_TRACKERS'):
            trackers={int(k):Path(v) for k,v in json.loads(Path(os.environ['HASTE_TRACKERS']).read_text()).items()}
        else:
            with ThreadPoolExecutor(max_workers=4) as tp:
                bins=tp.map(lambda px:rod.build_haste(haste,Path(temp),px,edge_window=True),rod.PATCH_SIZES_PX)
                trackers=dict(zip(rod.PATCH_SIZES_PX,bins))
        with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('fork')) as pool:
            coords=[(f,a) for a in args.amplitudes for f in args.freq]
            futures=[pool.submit(prepare,item) for item in coords]
            total=[]
            for future in as_completed(futures):
                f,a=future.result()
                total.extend(pool.submit(trial,(f,a,ms*1000,p)) for ms in args.durations_ms for p in range(8))
                print('Prepared',f,a,flush=True)
            rows=[]
            for i,future in enumerate(as_completed(total),1):
                rows.extend(future.result())
                if (i%4==0 or i==len(total)):
                    pd.DataFrame(rows).to_csv(cache/(args.name+'_in_progress.csv'),index=False)
                    print('Completed',i,len(total),flush=True)
    keys=['duration_s','reference_amplitude_px',fkey]
    table=pd.DataFrame(rows).sort_values(keys+['phase_index','method'])
    assert len(table)==len(coords)*len(args.durations_ms)*48
    assert table.groupby(keys+['phase_index']).input_sha256.nunique().eq(1).all()
    assert table.groupby(keys+['method']).size().eq(8).all()
    table.to_csv(D/(args.name+'_trials.csv'),index=False)
    summary=table.groupby(keys+['method']).err_pct.agg(['mean','count','std','max'])
    summary.to_csv(D/(args.name+'_summary.csv'))
    print('Valid trials:',int(table.err_pct.count()),len(table),flush=True)

    assert table.err_pct.notna().all()
    means=table.pivot_table(index=fkey,columns='method',values='err_pct')[list(rod.METHODS)]
    means.to_csv(D/'frequency_error_percent.csv')
