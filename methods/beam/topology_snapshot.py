"""Exploratory implementation of Niwa et al. arXiv:2510.17092v1.

Positive events -> causal background-activity filter -> overlapping y cover
-> HDBSCAN in scaled (t,x,y) -> unweighted cluster centroids -> chronological
(t,y) trajectory -> linear 16 kHz resampling. No sinusoidal trajectory fit.

The paper omits cover/scaling/clustering details in its main text. These are
explicit local choices, not claimed to be the authors' exact implementation.
"""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
from pathlib import Path
from dataclasses import dataclass,asdict
import hashlib
import json
import time
import argparse
import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN
from scipy.signal import detrend,find_peaks
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
RESULTS=HERE/"results"
INPUT_RESULTS=HERE/"results"
FS=16000.
SEARCH=(5.,1500.)

@dataclass(frozen=True)
class Parameters:
    cover_width_px:float
    overlap_fraction:float
    time_scale_px_per_s:float
    min_cluster_size:int
    min_samples:int=5

def activity_filter(events,roi,threshold_us=200):
    """8-neighbour causal support. Rejected raw events also update the surface.

    Same-pixel repetition alone cannot support a hot pixel. This is an explicit
    local realization of the paper's background-activity filtering step.
    """
    x0,x1,y0,y1=roi
    last=np.full((y1-y0+2,x1-x0+2),-10**15,dtype=np.int64)
    keep=np.zeros(len(events),dtype=bool)
    for i,event in enumerate(events):
        x=int(event["x"])-x0+1;y=int(event["y"])-y0+1;t=int(event["t"])
        neighbourhood=last[y-1:y+2,x-1:x+2]
        recent=max(neighbourhood[0].max(),neighbourhood[2].max(),neighbourhood[1,0],neighbourhood[1,2])
        keep[i]=0<=t-int(recent)<=threshold_us
        last[y,x]=t
    return keep

def cluster_centroids(events,reference_us,roi,parameters):
    times=(events["t"].astype(float)-reference_us)*1e-6
    xx=events["x"].astype(float)
    yy=events["y"].astype(float)
    feature=np.column_stack((times*parameters.time_scale_px_per_s,xx-roi[0],yy-roi[2]))
    width=parameters.cover_width_px
    stride=width*(1-parameters.overlap_fraction)
    lower=np.arange(roi[2],roi[3],stride)
    covered=np.zeros(len(events),dtype=bool)
    records=[];interval_records=[];seen=set()
    for band,lo in enumerate(lower):
        indices=np.flatnonzero((yy>=lo)&(yy<lo+width))
        if len(indices)<max(parameters.min_cluster_size,parameters.min_samples):
            interval_records.append(dict(band=band,lower_y=lo,upper_y=lo+width,events=len(indices),clusters=0,noise=len(indices)))
            continue
        labels=HDBSCAN(min_cluster_size=parameters.min_cluster_size,min_samples=parameters.min_samples,
            metric="euclidean",cluster_selection_method="eom",allow_single_cluster=False,n_jobs=1).fit_predict(feature[indices])
        labels_present=np.unique(labels[labels>=0])
        for label in labels_present:
            members=indices[labels==label]
            covered[members]=True
            key=hashlib.sha256(members.tobytes()).digest()
            if key in seen:continue
            seen.add(key)
            records.append(dict(band=band,cluster=int(label),event_count=len(members),
                t_s=float(times[members].mean()),x_px=float(xx[members].mean()),y_px=float(yy[members].mean()),
                t_min_s=float(times[members].min()),t_max_s=float(times[members].max()),
                y_min_px=float(yy[members].min()),y_max_px=float(yy[members].max())))
        interval_records.append(dict(band=band,lower_y=lo,upper_y=lo+width,events=len(indices),
            clusters=len(labels_present),noise=int(np.count_nonzero(labels<0))))
    nodes=pd.DataFrame(records)
    if len(nodes)<10:raise RuntimeError(f"Too few trajectory centroids ({len(nodes)})")
    nodes=nodes.sort_values("t_s").reset_index(drop=True)
    # Overlapping covers can contain exactly identical node timestamps. Their
    # mean yields one interpolation knot, without deleting distinct-time nodes.
    knots=nodes.groupby("t_s",as_index=False).agg(y_px=("y_px","mean"),x_px=("x_px","mean"))
    if len(knots)<10:raise RuntimeError("Too few unique temporal knots")
    first=np.ceil(knots.t_s.iloc[0]*FS)/FS
    last=np.floor(knots.t_s.iloc[-1]*FS)/FS
    grid=np.arange(int(round((last-first)*FS))+1)/FS+first
    if len(grid)<32:raise RuntimeError("Reconstruction support is too short")
    position=np.interp(grid,knots.t_s,knots.y_px)
    return nodes,knots,pd.DataFrame(interval_records),covered,grid,position

def estimate_frequency(position):
    signal=detrend(position,type="linear")
    window=np.hanning(len(signal))
    nfft=1<<int(np.ceil(np.log2(16*len(signal))))
    freq=np.fft.rfftfreq(nfft,1/FS)
    magnitude=np.abs(np.fft.rfft(signal*window,n=nfft))
    valid=np.flatnonzero((freq>=SEARCH[0])&(freq<=SEARCH[1]))
    peak=int(valid[np.argmax(magnitude[valid])])
    estimate=float(freq[peak])
    if 0<peak<len(magnitude)-1:
        a,b,c=np.log(np.maximum(magnitude[peak-1:peak+2],1e-15))
        denominator=a-2*b+c
        if abs(denominator)>1e-15:
            offset=float(np.clip(.5*(a-c)/denominator,-.5,.5))
            refined=freq[peak]+offset*(freq[1]-freq[0])
            if SEARCH[0]<=refined<=SEARCH[1]:estimate=float(refined)
    resolution=FS/len(signal)
    near=(abs(freq-estimate)<=1.5*resolution)&(freq>=SEARCH[0])&(freq<=SEARCH[1])
    concentration=float(np.sum(magnitude[near]**2)/np.sum(magnitude[valid]**2))
    return estimate,concentration,freq,magnitude

def cycle_amplitudes(grid,position,frequency):
    """Peak amplitude = half peak-to-peak in each full reconstructed cycle.

    Cycle boundaries use the data-estimated frequency, never the 200 Hz label.
    No sinusoid is fitted and no amplitude is calculated from raw event extrema.
    """
    period_samples=FS/frequency
    dynamic_range=float(np.percentile(position,95)-np.percentile(position,5))
    peaks,_=find_peaks(position,distance=max(1,int(.7*period_samples)),prominence=.25*dynamic_range)
    rows=[]
    for i,(left,right) in enumerate(zip(peaks[:-1],peaks[1:])):
        duration=(right-left)/FS
        if not .65/frequency<=duration<=1.35/frequency:continue
        section=position[left:right+1]
        rows.append(dict(cycle=i,start_s=float(grid[left]),end_s=float(grid[right]),
            period_s=duration,max_y_px=float(section.max()),min_y_px=float(section.min()),
            peak_amplitude_px=float(.5*(section.max()-section.min()))))
    cycles=pd.DataFrame(rows)
    if len(cycles)<3:raise RuntimeError("Too few complete cycles for amplitude reporting")
    return cycles

def evaluate(events,reference,roi,parameters):
    start=time.perf_counter()
    nodes,knots,bands,covered,grid,position=cluster_centroids(events,reference,roi,parameters)
    frequency,concentration,freq,magnitude=estimate_frequency(position)
    cycles=cycle_amplitudes(grid,position,frequency)
    amplitudes=cycles.peak_amplitude_px.to_numpy()
    amplitude=float(amplitudes.mean())
    amplitude_cv=float(np.std(amplitudes)/max(amplitude,1e-12))
    period_cv=float(cycles.period_s.std(ddof=0)/cycles.period_s.mean())
    metrics=dict(frequency_hz=frequency,peak_amplitude_px=amplitude,peak_to_peak_px=2*amplitude,
        amplitude_std_px=float(np.std(amplitudes)),amplitude_cv=amplitude_cv,
        median_peak_amplitude_px=float(np.median(amplitudes)),complete_cycles=len(cycles),
        period_cv=period_cv,spectral_concentration=concentration,
        centroid_count=len(nodes),unique_time_knots=len(knots),
        event_cluster_coverage=float(covered.mean()),trajectory_time_coverage=float((grid[-1]-grid[0])/.1006),
        largest_centroid_gap_s=float(np.diff(knots.t_s).max()),
        reconstruction_start_s=float(grid[0]),reconstruction_end_s=float(grid[-1]),
        runtime_s=time.perf_counter()-start)
    # Internal selection rule only. No target frequency or amplitude is used.
    metrics["eligible"]=bool(metrics["trajectory_time_coverage"]>=.9 and len(cycles)>=4 and concentration>=.5)
    metrics["selection_score"]=float(concentration-.2*amplitude_cv-.2*period_cv)
    return metrics,(nodes,knots,bands,covered,grid,position,cycles,freq,magnitude)

def plot_result(raw,filtered,reference,roi,metrics,data,output):
    nodes,knots,bands,covered,grid,position,cycles,freq,magnitude=data
    center=float(np.mean(position))
    fig,axes=plt.subplots(3,1,figsize=(9,8.3))
    rt=(raw["t"].astype(float)-reference)*1e-6
    axes[0].scatter(rt,raw["y"].astype(float)-center,s=.7,color=".75",label="Raw positive events",linewidths=0)
    axes[0].scatter(nodes.t_s,nodes.y_px-center,s=7,color="#2166ac",label="Cluster centroids",linewidths=0)
    axes[0].plot(grid,position-center,color="#bd2536",linewidth=.9,label="Linear reconstruction")
    axes[0].set_ylabel("Displacement (px)");axes[0].legend(loc="upper right",fontsize=8)
    axes[0].set_xlim(0,.1006)
    axes[1].plot(grid,position-center,color="#bd2536",linewidth=1.1)
    axes[1].scatter(rt,raw["y"].astype(float)-center,s=.7,color=".75",linewidths=0,zorder=0)
    axes[1].scatter(nodes.t_s,nodes.y_px-center,s=7,color="#2166ac",zorder=3,linewidths=0)
    axes[1].set_xlim(.02,.045);axes[1].set_ylabel("Displacement (px)")
    axes[1].set_xlabel("Time (s)")
    # These are measured reconstructed-cycle amplitudes, not envelope fits.
    for _,row in cycles.iterrows():
        if row.start_s>=.02 and row.end_s<=.045:
            middle=.5*(row.start_s+row.end_s)
            axes[1].annotate("",xy=(middle,row.max_y_px-center),xytext=(middle,row.min_y_px-center),
                arrowprops=dict(arrowstyle="<->",color="#ef8a0c",lw=1))
    axes[1].text(.98,.95,"Orange arrows: cycle peak-to-peak (2A)",
        transform=axes[1].transAxes,ha="right",va="top",fontsize=8)
    scaled=magnitude/max(magnitude.max(),1e-15)
    axes[2].plot(freq,scaled,color="#2166ac",linewidth=1.1)
    axes[2].set_xlim(5,1000);axes[2].set_ylim(-.03,1.08)
    axes[2].axvline(metrics["frequency_hz"],color="#bd2536",linestyle="--",linewidth=1)
    axes[2].set_xlabel("Frequency (Hz)");axes[2].set_ylabel("Normalized magnitude")
    axes[2].text(.98,.92,f"f = {metrics['frequency_hz']:.3f} Hz\nA = {metrics['peak_amplitude_px']:.3f} px",transform=axes[2].transAxes,ha="right",va="top")
    for ax in axes:ax.grid(alpha=.3,linewidth=.6)
    fig.tight_layout();fig.savefig(output,dpi=250)
    fig.savefig(Path(output).with_suffix(".pdf"));plt.close(fig)

def main(geometry_selected=False):
    RESULTS.mkdir(parents=True,exist_ok=True)
    source=np.load(INPUT_RESULTS/"input_positive.npz")
    raw=source["events"];reference=int(source["reference_us"])
    geometry=json.loads((INPUT_RESULTS/"input_inspection.json").read_text())
    if geometry_selected:
        candidates=pd.read_csv(INPUT_RESULTS/"edge_geometry_candidates.csv")
        eligible=candidates[(candidates.events>=3000)&(candidates.occupied_fraction>=.95)&(candidates.median_local_10_90_width_px<=2.+1e-9)]
        if len(eligible)==0:raise RuntimeError("No geometrically thin well-supported ROI")
        chosen_geometry=eligible.sort_values("events",ascending=False).iloc[0]
        geometry["selected_max_count_pixel_xy"]=[int(chosen_geometry.center_x),int(chosen_geometry.center_y)]
        geometry["search_roi"]=json.loads(chosen_geometry.parent)
    cx,cy=geometry["selected_max_count_pixel_xy"]
    roi=(cx-2,cx+3,cy-12,cy+13)
    chosen=raw[(raw["x"]>=roi[0])&(raw["x"]<roi[1])&(raw["y"]>=roi[2])&(raw["y"]<roi[3])]
    keep=activity_filter(chosen,roi,200)
    filtered=chosen[keep]
    np.savez_compressed(RESULTS/"roi_events.npz",raw_positive=chosen,filtered_positive=filtered,keep=keep,roi=roi,reference_us=reference)
    parameters=[Parameters(w,.5,scale,minimum) for w in (1.5,2.,3.) for scale in (5000.,10000.,20000.) for minimum in (10,20)]
    protocol=dict(paper="Niwa et al., arXiv:2510.17092v1, provided six-page PDF",
        duration_s=.1006,source=geometry["source"],reference_us=reference,
        parent_search_roi=geometry["search_roi"],roi=roi,roi_width_px=5,roi_height_px=25,
        roi_selection=("candidate geometry only: >=3000 events, >=95% occupied 0.1ms bins, median local 10-90 width<=2px; highest event count among eligible parents" if geometry_selected else "center at highest positive-event count pixel inside parent search region"),
        positive_events=len(chosen),filtered_events=len(filtered),background_filter_us=200,
        background_filter="causal 8-neighbour support, self excluded, raw timestamps update surface",
        cover_axis="y",resampling_hz=FS,search_band_hz=SEARCH,
        clustering="sklearn 1.3.2 HDBSCAN, eom, Euclidean (t*time_scale,x,y), unweighted centroids",
        candidates=[asdict(p) for p in parameters],
        selection="coverage>=0.9, >=4 complete cycles, concentration>=0.5; maximize concentration - 0.2*amplitude_CV - 0.2*period_CV",
        target_frequency_used_for_selection=False,reference_amplitude_used=False,
        waveform="chronological cluster centroid y, exact duplicate nodes removed, equal-time knots averaged, linear interpolation only",
        frequency="Hann, >=16x zero padding, log-parabolic peak interpolation",
        amplitude="arithmetic mean of reconstructed complete-cycle half peak-to-peak values",
        differences_from_paper="main paper does not specify cover/metric/cluster parameters, duplicate handling or scalar-amplitude readout; these are declared local choices",
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (RESULTS/"protocol.json").write_text(json.dumps(protocol,indent=2))
    rows=[];best=None
    for i,p in enumerate(parameters):
        try:
            metrics,data=evaluate(filtered,reference,roi,p)
            row=dict(candidate=i,**asdict(p),**metrics,success=True,failure_reason="")
            if metrics["eligible"] and (best is None or metrics["selection_score"]>best[0]["selection_score"]):best=(row,data)
        except Exception as exc:
            row=dict(candidate=i,**asdict(p),success=False,eligible=False,failure_reason=f"{type(exc).__name__}: {exc}")
        rows.append(row)
        pd.DataFrame(rows).to_csv(RESULTS/"parameter_pilot.csv",index=False)
        print(f"Candidate {i+1}/{len(parameters)}: "+(f"f={row['frequency_hz']:.3f} Hz, A={row['peak_amplitude_px']:.3f} px, score={row['selection_score']:.3f}" if row["success"] else row["failure_reason"]),flush=True)
    if best is None:raise RuntimeError("No candidate met the predeclared reconstruction criteria; see parameter_pilot.csv")
    selected,data=best
    nodes,knots,bands,covered,grid,position,cycles,freq,magnitude=data
    selected.update(roi=roi,source=geometry["source"],duration_s=.1006,
        raw_positive_events=len(chosen),filtered_positive_events=len(filtered),
        nominal_frequency_hz_for_evaluation=200.,absolute_frequency_error_hz=abs(selected["frequency_hz"]-200),
        relative_frequency_error_percent=100*abs(selected["frequency_hz"]-200)/200)
    (RESULTS/"selected_result.json").write_text(json.dumps(selected,indent=2))
    pd.DataFrame([{key:selected[key] for key in ("frequency_hz","absolute_frequency_error_hz",
        "relative_frequency_error_percent","peak_amplitude_px","peak_to_peak_px",
        "amplitude_std_px","complete_cycles")}]).to_csv(RESULTS/"summary.csv",index=False)
    nodes.to_csv(RESULTS/"cluster_centroids.csv",index=False)
    knots.to_csv(RESULTS/"interpolation_knots.csv",index=False)
    bands.to_csv(RESULTS/"cover_statistics.csv",index=False)
    cycles.to_csv(RESULTS/"per_cycle_amplitudes.csv",index=False)
    pd.DataFrame(dict(time_s=grid,position_px=position,displacement_px=position-position.mean())).to_csv(RESULTS/"reconstructed_waveform.csv",index=False)
    np.savez_compressed(RESULTS/"reconstructed_spectrum.npz",frequency_hz=freq,magnitude=magnitude)
    plot_result(chosen,filtered,reference,roi,selected,data,RESULTS/"Fig_200hz_topology_reconstruction.png")
    print("SELECTED\n"+json.dumps(selected,indent=2))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--geometry-selected",action="store_true")
    args=parser.parse_args()
    if args.geometry_selected:RESULTS=INPUT_RESULTS/"geometry_selected"
    main(args.geometry_selected)
