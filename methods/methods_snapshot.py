"""Numerical kernels and configurations shared by the simulated rod and loudspeaker experiments."""
from dataclasses import dataclass, asdict, replace
import hashlib
import numpy as np
import cv2
from scipy.signal import detrend, find_peaks, czt
from scipy.interpolate import interp1d
from scipy.optimize import minimize
from sklearn.cluster import HDBSCAN
try:
    import finufft
except ImportError:
    finufft = None  # 微秒时间网格CZT回退，仍不读取频率真值


@dataclass(frozen=True)
class MethodConfig:
    frame_dt_s: float = 0.0005  # GPE/ECT实际重建窗口：0.5 ms，0.1 s对应200个输出点
    evaluation_dt_s: float = 0.001  # 公共绘图/FFT采样率1000 Hz；不改变GPE/ECT的0.5 ms计算窗
    gpe_frequency_readout: str = "phase_average"  # 或独立测试版 "pixel_spectrum"
    frequency_band_hz: tuple = (5.0, 1500.0)
    gpe_min_events: int = 6
    ect_min_events: int = 5
    minimum_valid_windows: int = 2
    gpe_kernel_size: tuple = (77, 77)
    gpe_sigma_px: float = 22.0
    gpe_wavelength_px: float = 62.0
    gpe_aspect_ratio: float = 0.5
    gpe_reliable_percentile: float = 70.0
    etvm_cover_width_px: float = 1.0
    etvm_overlap: float = 0.5
    etvm_time_scale: float = 40000.0
    etvm_min_cluster_size: int = 10
    etvm_min_samples: int = 3
    etvm_resampling_hz: float = 16000.0
    nufft_step_hz: float = 0.1273
    nufft_offset_hz: float = 0.017
    nufft_top_candidates: int = 8
    initial_decay_per_s: float = 0.05
    decay_bounds_per_s: tuple = (0.0, 1.0)
    normal_penalty: float = 1e6
    optimizer_maxiter: int = 1000
    optimizer_maxls: int = 50
METHOD_CONFIG = MethodConfig()  # 四方法参数；不根据真实频率自动调参


def prepare_events(events, duration_s, roi, reference_us=0, polarity=1):
    xmin, xmax, ymin, ymax = roi
    relative = (events['t'].astype(float)-reference_us)*1e-6
    selected = ((relative >= 0) & (relative < duration_s)
                & (events['x'] >= xmin) & (events['x'] < xmax)
                & (events['y'] >= ymin) & (events['y'] < ymax))
    if polarity is not None:
        selected &= events['p'] == polarity
    ev = events[selected]
    if len(ev) < 2:
        raise ValueError('所选事件不足')
    return ev, (ev['t'].astype(float)-reference_us)*1e-6


def spectral_readout(times, displacement, band, hann=False, padding=False):
    times = np.asarray(times, float)
    displacement = np.asarray(displacement, float)
    if len(times) < 3 or len(times) != len(displacement) or not np.isfinite(displacement).all():
        raise ValueError('频谱分析需要至少3个有限采样值')
    dt = float(np.median(np.diff(times)))
    if dt <= 0 or not np.allclose(np.diff(times), dt, rtol=1e-6, atol=1e-12):
        raise ValueError('频谱输入必须均匀采样且时间递增')
    signal = detrend(displacement, type='linear')
    if np.ptp(signal) <= 1e-12:
        raise ValueError('去趋势后信号没有可分析的变化')
    window = np.hanning(len(signal)) if hann else np.ones(len(signal))
    nfft = 1 << int(np.ceil(np.log2(16*len(signal)))) if padding else len(signal)
    frequency = np.fft.rfftfreq(nfft, dt)
    magnitude = np.abs(np.fft.rfft(signal*window, n=nfft))
    upper = min(float(band[1]), .5/dt)
    valid = np.flatnonzero((frequency >= band[0]) & (frequency <= upper))
    if not len(valid):
        raise ValueError('搜索范围内没有可观测FFT频点')
    peak = int(valid[np.argmax(magnitude[valid])])
    estimate = float(frequency[peak])
    offset = 0.0
    if 0 < peak < len(magnitude)-1:
        left, center, right = np.log(np.maximum(magnitude[peak-1:peak+2], 1e-15))
        denominator = left-2*center+right
        if abs(denominator) > 1e-15:
            offset = float(np.clip(.5*(left-right)/denominator, -.5, .5))
            refined = frequency[peak]+offset*(frequency[1]-frequency[0])
            if band[0] <= refined <= upper:
                estimate = float(refined)
    return dict(frequency_hz=estimate, fft_peak_hz=float(frequency[peak]),
                peak_index=peak, subbin_offset=offset, frequency_axis_hz=frequency,
                magnitude=magnitude, nfft=nfft, samples=len(signal),
                sampling_hz=1/dt, observable_upper_hz=upper,
                hann=hann, zero_padding=padding)


def frame_coordinates(events, times, duration_s, roi, dt):
    xmin, xmax, ymin, ymax = roi
    M = int(round(duration_s/dt))
    if M < 3:
        raise ValueError('当前窗口长度对应的输出采样不足3个')
    indices = np.floor(times/dt).astype(np.int64)
    inside = (indices >= 0) & (indices < M)
    return (M, indices[inside], events['x'][inside].astype(int)-xmin,
            events['y'][inside].astype(int)-ymin,
            int(np.count_nonzero(~inside)))


def rectangular_amplitude(times, displacement, band):
    signal = detrend(np.asarray(displacement, float), type='linear')
    N = len(signal)
    dt = float(np.median(np.diff(times)))
    frequency = np.fft.rfftfreq(N, dt)
    magnitude = np.abs(np.fft.rfft(signal))
    valid = np.flatnonzero((frequency >= band[0]) & (frequency <= band[1])
                           & (frequency > 0) & (frequency < .5/dt))
    if not len(valid):
        raise ValueError('没有可用于双倍幅值公式的内部正频率峰')
    peak = int(valid[np.argmax(magnitude[valid])])
    return dict(amplitude_px=float(2*magnitude[peak]/N),
                peak_frequency_hz=float(frequency[peak]), peak_magnitude=float(magnitude[peak]),
                samples=N, fft_peak_index=peak, frequencies_hz=frequency,
                magnitude=magnitude, detrended_displacement_px=signal)


def antialias_resample(times, displacement, target_dt):
    """降采样前使用polyphase FIR抗混叠；不改变方法原生频率与原生结果。"""
    from fractions import Fraction
    from scipy.signal import resample_poly
    times = np.asarray(times, float)
    displacement = np.asarray(displacement, float)
    native_dt = float(np.median(np.diff(times)))
    if target_dt <= native_dt*(1+1e-6):
        return times, displacement, False
    ratio = Fraction(native_dt/target_dt).limit_denominator(10000)
    filtered = resample_poly(displacement, ratio.numerator, ratio.denominator,
                             padtype='line')
    filtered_times = times[0] + np.arange(len(filtered))*native_dt*ratio.denominator/ratio.numerator
    supported = filtered_times <= times[-1]+1e-12
    return filtered_times[supported], filtered[supported], True
METHOD_CONFIG_WIDE = replace(METHOD_CONFIG,evaluation_dt_s=1./5000.)


@dataclass(frozen=True)
class WideSearchConfig:
    profile_max_events: int = 20000
    profile_cycles_step: float = 0.25
    refine_candidates: int = 12
WIDE_SEARCH_CONFIG = WideSearchConfig()


@dataclass(frozen=True)
class ETVMBlockConfig:
    core_duration_s: float = 0.020
    halo_s: float = 0.005
ETVM_BLOCK_CONFIG = ETVMBlockConfig()


@dataclass(frozen=True)
class PeriodConsensusConfig:
    pixel_resolution_px: float = 1.0
    maximum_harmonic: int = 4
    minimum_coherence_gain: float = 0.05
PERIOD_CONSENSUS_CONFIG = PeriodConsensusConfig()


def run_3dfit_consensus(events,duration_s,roi,config=METHOD_CONFIG_WIDE,reference_us=0,
                    search=WIDE_SEARCH_CONFIG,period_config=None):
    if period_config is None:period_config=PERIOD_CONSENSUS_CONFIG
    ev,t=prepare_events(events,duration_s,roi,reference_us,polarity=1)
    xc=ev['x'].astype(float)-ev['x'].mean()
    yc=ev['y'].astype(float)-ev['y'].mean()
    _,vectors=np.linalg.eigh(np.cov(np.stack((xc,yc))))
    normal=vectors[:,0]
    if normal[1]<0:normal=-normal
    coordinate=normal[0]*xc+normal[1]*yc
    coordinate-=coordinate.mean()
    scale=float(coordinate.std())
    if scale<=1e-12:raise ValueError('法向投影缺少变化')
    span=max(float(np.ptp(t)),1e-6)
    fmin,fmax=config.frequency_band_hz

    # 1. 保留原NUFFT初始化，输入仍为实际事件时间和法向坐标。
    start=fmin+config.nufft_offset_hz
    grid=np.arange(start,fmax+.5*config.nufft_step_hz,config.nufft_step_hz)
    grid=grid[grid<=fmax]
    weights=np.ascontiguousarray((coordinate/scale).astype(np.complex128))
    if finufft is not None:
        transform=finufft.nufft1d3(np.ascontiguousarray(t),weights,
                                  np.ascontiguousarray(2*np.pi*grid),isign=-1,eps=1e-7,nthreads=1)
        backend='finufft_type3'
    else:
        index=np.rint(t/1e-6).astype(np.int64)
        gridded=np.bincount(index,weights=weights.real)
        transform=czt(gridded,m=len(grid),w=np.exp(-2j*np.pi*config.nufft_step_hz*1e-6),
                      a=np.exp(2j*np.pi*start*1e-6))
        backend='czt_microsecond_grid'
    peaks,_=find_peaks(np.abs(transform),distance=max(1,int(round(max(.5,1/span)/config.nufft_step_hz))))
    if not len(peaks):peaks=np.array([int(np.argmax(abs(transform)))])
    peaks=peaks[np.argsort(abs(transform[peaks]))[::-1]][:config.nufft_top_candidates]
    nufft_candidates=grid[peaks]

    # 2. 宽频拟合残差检查。只在初始化阶段使用确定性覆盖子集，最终精化使用全部事件。
    ids=np.unique(np.linspace(0,len(t)-1,min(len(t),search.profile_max_events)).astype(int))
    tp=t[ids];target=-coordinate[ids]
    def profile(frequency):
        envelope=np.exp(-config.initial_decay_per_s*tp)
        design=np.column_stack((envelope*np.sin(2*np.pi*frequency*tp),
                                envelope*np.cos(2*np.pi*frequency*tp),np.ones(len(tp))))
        beta=np.linalg.lstsq(design,target,rcond=None)[0]
        r=design@beta-target
        return float(np.mean(r*r))
    coarse_step=search.profile_cycles_step/span
    coarse=np.unique(np.r_[np.arange(fmin,fmax,coarse_step),fmax])
    coarse_score=np.array([profile(f) for f in coarse])
    minima,_=find_peaks(-coarse_score)
    local=coarse[np.unique(np.r_[0,minima,len(coarse)-1])]
    # 候选统一包含NUFFT峰、半频、倍频和全范围粗搜索极小值，不读取真值。
    pool=np.unique(np.r_[local,nufft_candidates,.5*nufft_candidates,2*nufft_candidates])
    pool=pool[(pool>=fmin)&(pool<=fmax)]
    scores=np.array([profile(f) for f in pool])
    selected=[]
    for index in np.argsort(scores):
        f=float(pool[index])
        if all(abs(f-g)>=max(.05,.1*coarse_step) for g in selected):selected.append(f)
        if len(selected)>=search.refine_candidates:break

    # 3. 变量投影：给定a,b,f,lambda，线性求解B,C,D，避免相位边界与幅相耦合。
    # a,b归一化惩罚与原版相同；没有额外更改为角度参数化。
    tau=t/span
    def objective(z,gradient=True):
        a,b,cycles,decay_scaled=z
        envelope=np.exp(-decay_scaled*tau)
        angle=2*np.pi*cycles*tau
        sin=np.sin(angle);cos=np.cos(angle)
        design=np.column_stack((envelope*sin,envelope*cos,np.ones(len(t))))
        spatial=a*xc+b*yc
        beta=np.linalg.lstsq(design,-spatial,rcond=None)[0]
        vibration=envelope*(beta[0]*sin+beta[1]*cos)
        residual=spatial+vibration+beta[2]
        norm=max(float(np.hypot(a,b)),1e-12)
        loss=float(np.mean(residual**2)+config.normal_penalty*(norm-1)**2)
        if not gradient:return loss,beta
        penalty=2*config.normal_penalty*(norm-1)/norm
        derivative=np.array([2*np.mean(residual*xc)+penalty*a,
                             2*np.mean(residual*yc)+penalty*b,
                             2*np.mean(residual*envelope*2*np.pi*tau*(beta[0]*cos-beta[1]*sin)),
                             -2*np.mean(residual*tau*vibration)])
        return loss,derivative

    candidates=[];solutions=[];best=None
    for f0 in selected:
        half=max(1/span,.05*f0)
        bounds=[(-1.,1.),(-1.,1.),(max(fmin,f0-half)*span,min(fmax,f0+half)*span),
                (config.decay_bounds_per_s[0]*span,config.decay_bounds_per_s[1]*span)]
        initial=np.array([normal[0],normal[1],f0*span,config.initial_decay_per_s*span])
        fit=minimize(objective,initial,jac=True,method='L-BFGS-B',bounds=bounds,
                     options={'maxiter':config.optimizer_maxiter,'maxls':config.optimizer_maxls,
                              'ftol':1e-13,'gtol':1e-9})
        loss,beta=objective(fit.x,gradient=False)
        candidates.append(dict(initial_frequency_hz=f0,final_frequency_hz=float(fit.x[2]/span),
                               objective=loss,optimizer_success=bool(fit.success),iterations=int(fit.nit),
                               message=str(fit.message)))
        solutions.append((loss,fit.x.copy(),beta.copy(),len(candidates)-1))
        if np.isfinite(loss) and (best is None or loss<best[0]):best=solutions[-1]
    if best is None:raise ValueError('宽频精化没有得到有限结果')
    spatial_best=best
    base_frequency=float(spatial_best[1][2]/span)
    def rate_coherence(frequency):
        return float(abs(np.mean(np.exp(-2j*np.pi*frequency*t))))
    base_coherence=rate_coherence(base_frequency)
    allowance=period_config.pixel_resolution_px**2/12.
    eligible=[]
    for solution in solutions:
        loss_candidate,z_candidate,beta_candidate,candidate_index=solution
        frequency_candidate=float(z_candidate[2]/span)
        coherence=rate_coherence(frequency_candidate)
        candidates[candidate_index]['event_rate_coherence']=coherence
        candidates[candidate_index]['parameters_sincos']=[float(z_candidate[0]),float(z_candidate[1]),
            float(beta_candidate[0]),float(beta_candidate[1]),frequency_candidate,
            float(z_candidate[3]/span),float(beta_candidate[2])]
        order=int(round(base_frequency/frequency_candidate))
        harmonic=(2<=order<=period_config.maximum_harmonic
                  and abs(base_frequency-order*frequency_candidate)<=1/span)
        acceptable=(np.isfinite(loss_candidate) and harmonic
                    and loss_candidate<=spatial_best[0]+allowance
                    and coherence>=base_coherence+period_config.minimum_coherence_gain)
        candidates[candidate_index]['period_consistency_eligible']=bool(acceptable)
        if acceptable:eligible.append((coherence,-loss_candidate,solution))
    if eligible:best=max(eligible,key=lambda value:(value[0],value[1]))[2]
    selection_diagnostics=dict(original_frequency_hz=base_frequency,
        selected_frequency_hz=float(best[1][2]/span),selection_changed=best[3]!=spatial_best[3],
        original_spatial_objective=float(spatial_best[0]),selected_spatial_objective=float(best[0]),
        objective_allowance_px2=allowance,original_event_rate_coherence=base_coherence,
        selected_event_rate_coherence=rate_coherence(float(best[1][2]/span)),
        rule='resolve harmonic ambiguity only when event-rate evidence improves and spatial loss stays within pixel-quantization scale')
    loss,z,beta,index=best
    a,b,cycles,decay_scaled=z;B,C,D=beta
    frequency=float(cycles/span);decay=float(decay_scaled/span)
    norm=float(np.hypot(a,b));amplitude=float(np.hypot(B,C)/norm);phase=float(np.arctan2(C,B))
    times=(np.arange(int(round(duration_s/config.frame_dt_s)))+.5)*config.frame_dt_s
    displacement=-amplitude*np.exp(-decay*times)*np.sin(2*np.pi*frequency*times+phase)
    return dict(method='3DFIT',version='NUFFT + wide profile + sine/cosine + event-period consistency',
                times=times,displacement=displacement,frequency_hz=frequency,
                native_amplitude_A0_px=amplitude,decay_per_s=decay,phase_rad=phase,
                parameters=np.array([a,b,B,C,frequency,decay,D]),objective=loss,
                selected_initial_frequency_hz=candidates[index]['initial_frequency_hz'],
                optimizer_success=candidates[index]['optimizer_success'],candidates=candidates,
                selection_diagnostics=selection_diagnostics,
                nufft_backend=backend,nufft_candidates_hz=nufft_candidates,
                event_count=len(ev),fit_event_count=len(ev),profile_event_count=len(ids),
                input_sha256=hashlib.sha256(ev.tobytes()).hexdigest())
EXP1_METHOD = replace(METHOD_CONFIG_WIDE,frame_dt_s=.0005,evaluation_dt_s=1./5000.)
EXP1_SEARCH = WIDE_SEARCH_CONFIG
EXP1_PERIOD = replace(PERIOD_CONSENSUS_CONFIG)
EXP1_ETVM_BLOCK = replace(ETVM_BLOCK_CONFIG)  # 默认20 ms核心区间、5 ms halo
CONTROL_METHOD=replace(EXP1_METHOD,frame_dt_s=.0005,evaluation_dt_s=1./5000.)
CONTROL_SEARCH=replace(EXP1_SEARCH)
CONTROL_PERIOD=replace(EXP1_PERIOD)
CONTROL_BLOCK=replace(EXP1_ETVM_BLOCK)
FIRSTREF_METHOD=replace(CONTROL_METHOD)


def run_gpe_50_first(events,duration_s,roi,config=FIRSTREF_METHOD,reference_us=0):
    ev,t=prepare_events(events,duration_s,roi,reference_us,polarity=1)
    M,indices,x,y,dropped=frame_coordinates(ev,t,duration_s,roi,config.frame_dt_s)
    counts=np.bincount(indices,minlength=M)
    valid=np.flatnonzero(counts>=max(1,config.gpe_min_events))
    # 沿用仿真的至少两个有效帧门槛。理想正事件存在周期性空窗，
    # 不采用旧真实数据代码要求至少半数有效帧的限制；两版阈值均显式记录。
    if len(valid)<max(2,config.minimum_valid_windows):raise ValueError('GPE有效帧不足')
    xmin,xmax,ymin,ymax=roi
    kernels=[cv2.getGaborKernel(config.gpe_kernel_size,config.gpe_sigma_px,np.pi/2,
        config.gpe_wavelength_px,config.gpe_aspect_ratio,phase) for phase in (0.,np.pi/2)]
    observed=[]
    for index in valid:
        frame=np.zeros((ymax-ymin,xmax-xmin),np.float32)
        inside=indices==index;np.add.at(frame,(y[inside],x[inside]),1.)
        frame=cv2.GaussianBlur(frame,(5,5),0)
        response=cv2.filter2D(frame,cv2.CV_32F,kernels[0])+1j*cv2.filter2D(frame,cv2.CV_32F,kernels[1])
        observed.append(response.astype(np.complex64))
    observed=np.asarray(observed)
    if len(valid)==M:responses=observed
    else:
        responses=interp1d(valid,observed,axis=0,kind='linear',bounds_error=False,
            fill_value=(observed[0],observed[-1]))(np.arange(M)).astype(np.complex64)
    # 旧50 Hz流程：先插值复数响应，再按时间中位响应强度选取可靠像素。
    median_strength=np.median(np.abs(responses),axis=0)
    first=int(valid[0]);reference=responses[first];reference_strength=np.abs(reference)
    reliable=(median_strength>=np.percentile(median_strength,config.gpe_reliable_percentile))&(reference_strength>1e-8)
    if not np.any(reliable):raise ValueError('第一有效帧无可靠相位参考')
    cross=responses[:,reliable]*np.conj(reference[reliable])[None,:]
    # 每帧与第一有效帧比较；逐像素展开后汇总，不做相邻帧增量累加。
    phase=np.unwrap(np.angle(cross),axis=0);phase-=phase[first:first+1]
    weights=np.sqrt(np.abs(responses[:,reliable])*reference_strength[reliable][None,:])
    phase_trace=np.sum(phase*weights,axis=1)/(np.sum(weights,axis=1)+1e-12)
    displacement=phase_trace*config.gpe_wavelength_px/(2*np.pi)
    times=np.arange(M,dtype=float)*config.frame_dt_s
    spectrum=spectral_readout(times,displacement,config.frequency_band_hz,hann=False,padding=False)
    return dict(method='GPE',times=times,displacement=displacement,frequency_hz=spectrum['frequency_hz'],
        spectrum=spectrum,event_count=len(ev),input_sha256=hashlib.sha256(ev.tobytes()).hexdigest(),
        valid_window_ratio=len(valid)/M,valid_window_times=times[valid],reference_time_s=float(times[first]),
        reliable_pixel_count=int(reliable.sum()),dropped_partial_window_events=dropped,
        phase_reference='first observed frame; per-pixel unwrap before spatial aggregation',
        implementation='50Hz complex-response linear interpolation; median-response mask; first-frame relative phase; geometric current/reference weights',
        frequency_readout='rectangular FFT; no padding; log-parabolic interpolation')


def run_ect_50_frames(events,duration_s,roi,config=FIRSTREF_METHOD,reference_us=0):
    ev,t=prepare_events(events,duration_s,roi,reference_us,polarity=1)
    M,indices,_,y,dropped=frame_coordinates(ev,t,duration_s,roi,config.frame_dt_s)
    counts=np.bincount(indices,minlength=M)
    sums=np.bincount(indices,weights=y.astype(float),minlength=M)
    valid=np.flatnonzero(counts>=max(1,config.ect_min_events))
    if len(valid)<max(2,config.minimum_valid_windows):raise ValueError('ECT有效窗口不足')
    centroid=np.interp(np.arange(M,dtype=float),valid.astype(float),sums[valid]/counts[valid])
    displacement=centroid-centroid.mean();times=np.arange(M,dtype=float)*config.frame_dt_s
    spectrum=spectral_readout(times,displacement,config.frequency_band_hz,hann=False,padding=False)
    return dict(method='ECT',times=times,displacement=displacement,frequency_hz=spectrum['frequency_hz'],
        spectrum=spectrum,event_count=len(ev),input_sha256=hashlib.sha256(ev.tobytes()).hexdigest(),
        valid_window_ratio=len(valid)/M,knot_time=times[valid],knot_position_y=sums[valid]/counts[valid],
        dropped_partial_window_events=dropped,
        implementation='50Hz whole-ROI window centroid; linear interpolation on window indices; rectangular FFT')


def spectral_readout_continuous(times,displacement,band):
    # 初选频率仍由全预设搜索范围内的FFT最大峰确定，不读取真值。
    original=spectral_readout(times,displacement,band,hann=False,padding=False)
    signal=detrend(np.asarray(displacement,float),type='linear');times=np.asarray(times,float)
    dt=float(np.median(np.diff(times)));spacing=1./(len(signal)*dt)
    peak=float(original['fft_peak_hz'])
    lower=max(float(band[0]),peak-.5*spacing)
    upper=min(float(band[1]),.5/dt,peak+.5*spacing)
    if upper<=lower:raise ValueError('谱峰精化范围为空')
    from scipy.optimize import minimize_scalar
    def objective(frequency):
        return -float(abs(np.sum(signal*np.exp(-2j*np.pi*frequency*times)))**2)
    optimum=minimize_scalar(objective,bounds=(lower,upper),method='bounded',options={'xatol':1e-8})
    if not optimum.success or not np.isfinite(optimum.x):raise ValueError('连续谱峰精化没有收敛')
    result=original.copy()
    result.update(frequency_hz=float(optimum.x),original_log_parabolic_frequency_hz=original['frequency_hz'],
                  refinement='continuous rectangular-periodogram peak',refinement_bounds_hz=[lower,upper],
                  refinement_success=True,refinement_tolerance_hz=1e-8)
    return result


def run_gpe_first_refined(events,duration_s,roi,config=FIRSTREF_METHOD,reference_us=0):
    result=run_gpe_50_first(events,duration_s,roi,config,reference_us)
    spectrum=spectral_readout_continuous(result['times'],result['displacement'],config.frequency_band_hz)
    result.update(frequency_hz=spectrum['frequency_hz'],spectrum=spectrum,
                  frequency_readout='rectangular FFT peak followed by continuous periodogram refinement; no padding')
    return result


def run_ect_frames_refined(events,duration_s,roi,config=FIRSTREF_METHOD,reference_us=0):
    result=run_ect_50_frames(events,duration_s,roi,config,reference_us)
    spectrum=spectral_readout_continuous(result['times'],result['displacement'],config.frequency_band_hz)
    result.update(frequency_hz=spectrum['frequency_hz'],spectrum=spectrum)
    return result


def run_etvm_block_rect(events,duration_s,roi,config=METHOD_CONFIG,reference_us=0,
                   block_config=None):
    if block_config is None:block_config=ETVM_BLOCK_CONFIG
    ev,t=prepare_events(events,duration_s,roi,reference_us,polarity=1)
    x,y=ev['x'].astype(float),ev['y'].astype(float)
    xmin,xmax,ymin,ymax=roi
    width=config.etvm_cover_width_px
    stride=width*(1-config.etvm_overlap)
    core=float(block_config.core_duration_s);halo=float(block_config.halo_s)
    if width<=0 or stride<=0:raise ValueError('覆盖宽度必须为正，重叠率必须小于1')
    if not np.isfinite(core) or core<=0 or not np.isfinite(halo) or halo<0:
        raise ValueError('核心区间必须为有限正值，时间重叠必须为有限非负值')

    # 所有事件保留；分块改变聚类上下文，不改变特征缩放、聚类参数或输入极性。
    feature=np.column_stack((t*config.etvm_time_scale,x-xmin,y-ymin))
    block_count=max(1,int(np.ceil(duration_s/core-1e-12)))
    blocks=[]
    for index in range(block_count):
        first=index*core;last=min((index+1)*core,duration_s)
        if last<=first:continue
        blocks.append(dict(index=index,core_start_s=first,core_end_s=last,
                           halo_start_s=max(0.,first-halo),halo_end_s=min(duration_s,last+halo),
                           hdbscan_calls=0,cached_cluster_sets=0,accepted_nodes=0,
                           discarded_halo_nodes=0,max_events_per_call=0))
    minimum=max(config.etvm_min_cluster_size,config.etvm_min_samples)
    y_order=np.argsort(y,kind='stable');sorted_y=y[y_order]
    seen_covers=set();seen_clusters=set();nodes=[]
    covered=np.zeros(len(ev),dtype=bool)
    total_covers=eligible_covers=duplicate_covers=cluster_calls=slice_cache_hits=0
    maximum_events_per_call=0

    for lo in np.arange(ymin,ymax,stride):
        total_covers+=1
        begin=int(np.searchsorted(sorted_y,lo,side='left'))
        end=int(np.searchsorted(sorted_y,lo+width,side='left'))
        if end-begin<minimum:continue
        eligible_covers+=1
        if (begin,end) in seen_covers:
            duplicate_covers+=1
            continue
        seen_covers.add((begin,end))
        ids=np.sort(y_order[begin:end],kind='stable')
        # 时间索引只用于选取窗口；聚类前恢复原事件次序。
        time_order=np.argsort(t[ids],kind='stable')
        time_ids=ids[time_order];cover_times=t[time_ids]
        # 仅在当前唯一空间覆盖内缓存相同时间子集，限制峰值内存。
        slice_cache={}
        for info in blocks:
            left=int(np.searchsorted(cover_times,info['halo_start_s'],side='left'))
            right=int(np.searchsorted(cover_times,info['halo_end_s'],side='left'))
            if right-left<minimum:continue
            slice_key=(left,right)
            if slice_key in slice_cache:
                groups=slice_cache[slice_key]
                slice_cache_hits+=1;info['cached_cluster_sets']+=1
            else:
                local_ids=np.sort(time_ids[left:right],kind='stable')
                labels=HDBSCAN(min_cluster_size=config.etvm_min_cluster_size,
                                min_samples=config.etvm_min_samples,metric='euclidean',
                                cluster_selection_method='eom',allow_single_cluster=False,
                                n_jobs=1).fit_predict(feature[local_ids])
                cluster_calls+=1;info['hdbscan_calls']+=1
                count=len(local_ids)
                maximum_events_per_call=max(maximum_events_per_call,count)
                info['max_events_per_call']=max(info['max_events_per_call'],count)
                groups=[]
                valid=labels>=0
                if np.any(valid):
                    selected_labels=labels[valid];selected_ids=local_ids[valid]
                    order=np.argsort(selected_labels,kind='stable')
                    grouped_labels=selected_labels[order];grouped_ids=selected_ids[order]
                    boundaries=np.r_[0,np.flatnonzero(grouped_labels[1:]!=grouped_labels[:-1])+1,
                                     len(grouped_labels)]
                    for start,stop in zip(boundaries[:-1],boundaries[1:]):
                        members=grouped_ids[start:stop]
                        groups.append((float(t[members].mean()),float(y[members].mean()),
                                       members,hashlib.sha256(members.tobytes()).digest()))
                slice_cache[slice_key]=groups
            for node_time,node_y,members,member_key in groups:
                # 以簇平均时间决定归属，只保留本核心区间内的节点。
                # 不能把halo中的节点直接重复拼入最终轨迹。
                if not info['core_start_s']<=node_time<info['core_end_s']:
                    info['discarded_halo_nodes']+=1
                    continue
                covered[members]=True
                if member_key in seen_clusters:continue
                seen_clusters.add(member_key)
                nodes.append((node_time,node_y,len(members)))
                info['accepted_nodes']+=1

    if len(nodes)<10:raise ValueError('ETVM-Block合并后轨迹节点不足10个')
    nodes=np.asarray(nodes)
    knot_time,inverse=np.unique(nodes[:,0],return_inverse=True)
    knot_y=np.bincount(inverse,weights=nodes[:,1])/np.bincount(inverse)
    if len(knot_time)<10:raise ValueError('ETVM-Block不同时间节点不足10个')
    fs=config.etvm_resampling_hz
    first,last=np.ceil(knot_time[0]*fs)/fs,np.floor(knot_time[-1]*fs)/fs
    times=first+np.arange(int(round((last-first)*fs))+1)/fs
    if len(times)<32:raise ValueError('ETVM-Block轨迹采样不足32个')
    position=np.interp(times,knot_time,knot_y)
    displacement=position-position.mean()
    # 合并完整轨迹后才读频率，不对20 ms小段分别估计或平均频率。
    spectrum=spectral_readout(times,displacement,config.frequency_band_hz,hann=False,padding=False)
    return dict(method='ETVM-Block',version='fixed-time cores with halos and core-owned cluster nodes',
                times=times,displacement=displacement,frequency_hz=spectrum['frequency_hz'],spectrum=spectrum,
                event_count=len(ev),input_sha256=hashlib.sha256(ev.tobytes()).hexdigest(),
                nodes=nodes,knot_time=knot_time,knot_position_y=knot_y,
                cluster_event_coverage=float(covered.mean()),time_coverage=float(np.ptp(times)/duration_s),
                axis='raw y, no PCA',readout='rectangular native-length FFT peak after merging full trajectory',
                block_config=asdict(block_config),block_statistics=blocks,
                coverage_statistics=dict(total_intervals=total_covers,eligible_intervals=eligible_covers,
                                         duplicate_intervals_skipped=duplicate_covers,hdbscan_calls=cluster_calls,
                                         temporal_slice_cache_hits=slice_cache_hits,
                                         max_events_per_call=maximum_events_per_call))
INTEGER_METHOD=replace(FIRSTREF_METHOD,frame_dt_s=.0005,evaluation_dt_s=1./5000.)
INTEGER_SEARCH=replace(CONTROL_SEARCH)
INTEGER_PERIOD=replace(CONTROL_PERIOD)
INTEGER_BLOCK=replace(CONTROL_BLOCK)
