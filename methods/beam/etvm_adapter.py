from pathlib import Path
import numpy as np
import pandas as pd
OUT=Path(".")
OBSERVATION_DURATION_S=.02

def etvm(events,reference,roi,parameters,stem=None):
    import xjtu_current_topology as topo
    nodes,knots,bands,covered,t,y=topo.cluster_centroids(events,reference,roi,parameters)
    frequency,concentration,freq,mag=topo.estimate_frequency(y)
    amp_cv=period_cv=np.nan;cycle_count=0
    try:
        cycles=topo.cycle_amplitudes(t,y,frequency)
        amp=cycles.peak_amplitude_px.to_numpy();amp_cv=float(np.std(amp)/np.mean(amp))
        period_cv=float(cycles.period_s.std(ddof=0)/cycles.period_s.mean());cycle_count=len(cycles)
    except RuntimeError:
        pass
    coverage=float((t[-1]-t[0])/OBSERVATION_DURATION_S)
    # Raw position medians are used only to audit reconstruction fidelity.
    # They do not replace the topology waveform or supply a target frequency.
    bins=((events['t'].astype(np.int64)-reference)//50).astype(int)
    grouped=pd.DataFrame(dict(bin=bins,y=events['y'].astype(float))).groupby('bin').y
    counts=grouped.size();raw_y=grouped.median()[counts>=3]
    raw_t=(raw_y.index.to_numpy()+.5)*.00005
    supported=(raw_t>=t[0])&(raw_t<=t[-1])
    observations=raw_y.to_numpy()[supported];reconstructed=np.interp(raw_t[supported],t,y)
    observations=observations-observations.mean();reconstructed=reconstructed-reconstructed.mean()
    correlation=float(np.corrcoef(observations,reconstructed)[0,1])
    normalized_rmse=float(np.sqrt(np.mean((observations-reconstructed)**2))/max(np.std(observations),1e-12))
    cv_penalty=.1*(amp_cv+period_cv) if np.isfinite(amp_cv+period_cv) else 0.
    metadata=dict(frequency_hz=frequency,centroids=len(nodes),time_coverage=coverage,
        event_cluster_coverage=float(covered.mean()),concentration=concentration,
        amplitude_cv=amp_cv,period_cv=period_cv,complete_cycles=cycle_count,
        raw_position_correlation=correlation,normalized_raw_position_rmse=normalized_rmse,
        quality_score=float(correlation-.25*normalized_rmse+.25*concentration-cv_penalty),
        strict_fidelity_pass=bool(coverage>=.85 and correlation>=.6 and np.isfinite(normalized_rmse)),
        eligible=bool(coverage>=.85 and np.isfinite(correlation) and np.isfinite(normalized_rmse)))
    if stem:
        np.savez_compressed(OUT/'signals'/f'{stem}_ETVM.npz',time_s=t,displacement_px=y,
            frequencies_hz=freq,magnitude=mag)
        for name,table in (('centroids',nodes),('knots',knots),('cover',bands)):
            table.to_csv(OUT/'signals'/f'{stem}_ETVM_{name}.csv',index=False)
    return metadata
