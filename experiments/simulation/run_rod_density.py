"""Common signal generation and six-method evaluation for Figs. 4 and 5."""
from functools import lru_cache
import numpy as np
import pandas as pd
import run_accuracy as rod
from weighted_surface import digest as input_digest

CENTERS = (48., 48.25, 48.5, 48.75)
SEEDS = tuple(range(200, 350))
ROOT_SEED = 112909
FREQUENCY_HZ, AMPLITUDE_PX, DURATION_S = 100, 5, .1
FRAME_DT_S = rod.frozen.METHOD.frame_dt_s


def six_summarize(raw, by_level):
    keys = ['level', 'method'] if by_level else ['method']
    summary = raw.groupby(keys, sort=False).size().rename('cases').to_frame()
    for metric, unit in (('frequency','hz'), ('amplitude','px')):
        absolute = f'{metric}_absolute_{unit}'
        relative = f'{metric}_relative_percent'
        errors = raw.groupby(keys, sort=False)[absolute]
        summary[f'{metric}_valid'] = errors.count()
        summary[f'{metric}_mae_{unit}'] = errors.mean()
        summary[f'{metric}_rmse_{unit}'] = np.sqrt(
            raw[absolute].pow(2).groupby([raw[key] for key in keys], sort=False).mean()
        )
        summary[f'{metric}_mre_percent'] = raw.groupby(keys, sort=False)[relative].mean()
    return summary.reset_index()

@lru_cache(maxsize=len(CENTERS))
def clean_events(center, output, threshold_fraction=None, *, frequency_hz=FREQUENCY_HZ):
    case = ('amplitude', frequency_hz, AMPLITUDE_PX, DURATION_S, center)
    folder = output / 'clean' / rod.GENERATOR_HASH[:16]
    if threshold_fraction is not None:
        folder /= f'threshold_{threshold_fraction}'
    folder /= rod.case_identifier(case)
    folder.mkdir(parents=True, exist_ok=True)
    return rod.load_case_events(case, folder, 'both', threshold_fraction=threshold_fraction)[0]


def measure_case(events, record, trackers):
    rows = []
    for method in rod.METHODS:
        try:
            measured = rod.measure_with_protocol(method, events, record, trackers, 'both', 'reflect')
        except rod.EXPECTED_ERRORS as error:
            measured = dict(frequency_hz=np.nan, amplitude_px=np.nan,
                            frequency_failure=str(error), amplitude_failure=str(error))
        rows.append(dict(record, method=method, **measured))
    return rows


def write_summaries(rows, levels, output, trials_per_level):
    raw = pd.DataFrame(rows).sort_values(['level', 'center_y_px', 'seed', 'method'])
    assert len(raw) == trials_per_level * len(levels) * len(rod.METHODS)
    assert raw.groupby(['level', 'method']).size().eq(trials_per_level).all()
    assert raw.groupby('case_id').input_sha256.nunique().eq(1).all()
    assert not raw.duplicated(['case_id', 'method']).any()
    for metric, unit in (('frequency', 'hz'), ('amplitude', 'px')):
        column = f'{metric}_{unit}'
        target = raw[f'reference_{column}']
        raw[f'{metric}_valid'] = np.isfinite(raw[column])
        raw[f'{metric}_absolute_{unit}'] = (raw[column] - target).abs()
        raw[f'{metric}_relative_percent'] = 100 * raw[f'{metric}_absolute_{unit}'] / target
    jointly_valid = raw.frequency_valid & raw.amplitude_valid
    raw.to_csv(output / 'raw_results.csv', index=False)
    raw.loc[~jointly_valid].to_csv(output / 'failures.csv', index=False)
    summary = six_summarize(raw, by_level=True)
    summary.to_csv(output / 'summary.csv', index=False)
    # Check rankings on cases for which all six methods returned both estimates.
    paired = jointly_valid.groupby(raw.case_id).transform('all')
    paired_summary = six_summarize(raw.loc[paired], by_level=True)
    index = pd.MultiIndex.from_product([levels, rod.METHODS], names=['level', 'method'])
    paired_summary = paired_summary.set_index(['level', 'method']).reindex(index)
    count_columns = ['cases', 'frequency_valid', 'amplitude_valid']
    paired_summary[count_columns] = paired_summary[count_columns].fillna(0).astype(int)
    paired_summary.to_csv(output / 'paired_summary.csv')
    return summary
