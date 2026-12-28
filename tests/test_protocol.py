"""Fast checks with synthetic inputs. No recordings or HASTE checkout required."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'methods'), str(ROOT/'methods/beam'), str(ROOT/'experiments/simulation')]
from rod_generator import RodSimulationConfig, generate_rod_events
from refined_negative_3dfit import loss_and_gradient
from run_loudspeaker import add_errors, overall_metrics
from run_accuracy import frame_dt_s, frozen, make_cases
from unittest.mock import patch
from etvm import etvm_trajectory


class ProtocolTest(unittest.TestCase):
    def test_continuous_readout(self):
        from estimation import solve
        for rate, duration in [(2000, .1), (16000, .1), (5000, .08)]:
            t = .01 + np.arange(round(rate * duration)) / rate
            y = 2.4 + 3.33 * np.sin(2*np.pi*103.154*t + .8)
            f, a = solve(t, y)
            self.assertAlmostEqual(f, 103.154, places=5)
            self.assertAlmostEqual(a, 3.33, places=5)

    def test_table1_full_trajectory_pair(self):
        import estimation
        from scipy.signal import detrend
        with TemporaryDirectory() as work, \
                patch.object(estimation, 'solve', wraps=estimation.solve) as fit:
            rows = estimation.trial((10, 48., 200), Path(work))
        estimates = {row['method']: row for row in rows}
        self.assertEqual(fit.call_count, len(estimation.TRACKS))
        for method, call in zip(estimation.TRACKS, fit.call_args_list):
            t, y = call.args
            self.assertLess(t[0], .001)
            self.assertGreater(t[-1], .099)
            # Recompute the spectral amplitude from the exact samples passed to the fit.
            spectrum = np.abs(np.fft.rfft(detrend(y)))
            axis = np.fft.rfftfreq(len(t), np.median(np.diff(t)))
            low, high = frozen.METHOD.frequency_band_hz
            peak = spectrum[(axis >= low) & (axis <= high)].max()
            self.assertAlmostEqual(estimates[method]['amplitude_px'], 2*peak/len(y))

    def test_amplitude_sweep(self):
        cases = [row for row in make_cases() if row[0] == 'amplitude']
        self.assertEqual(len(cases), 19 * 8)
        self.assertEqual({x[2] for x in cases}, set(range(2, 21)))
        self.assertTrue(all(x[1] == 100 and x[3] == .1 for x in cases))

    def test_rectangular_spectrum(self):
        from scipy.signal import detrend
        t = np.arange(129)/1000
        y = np.sin(2*np.pi*82.5*t) + 3*t
        result = frozen.F.spectral_readout(t, y, (5., 450.))
        mag = np.abs(np.fft.rfft(detrend(y)))
        k = np.argmax(mag)
        a,b,c = np.log(mag[k-1:k+2])
        offset = .5*(a-c)/(a-2*b+c)
        self.assertAlmostEqual(result['frequency_hz'], (k+offset)*1000/len(t))
        self.assertEqual(result['nfft'], len(t))
        np.testing.assert_allclose(result['magnitude'], mag)

    def test_etvm_uses_native_fft_and_boundary_events(self):
        events = np.array([(0, 2), (1000, 4)], dtype=[('t', 'i8'), ('y', 'i4')])
        nodes = np.array([[.00025, 5., 2.], [.00075, 1., 2.]])
        with patch.object(frozen.F, 'cluster_event_blocks', return_value=(nodes, 1.)):
            trace = etvm_trajectory(events, .002, (0,10,0,10), 0)
        self.assertEqual(trace['etvm_boundary_nodes'], 2)
        spec = trace['spectrum']
        self.assertEqual(spec['nfft'], len(trace['times']))
        self.assertFalse(spec['hann'] or spec['zero_padding'])

    def test_events_are_ordered_and_reproducible(self):
        cfg = RodSimulationConfig(duration_s=.01, rod_thickness_px=48, maximum_step_s=50e-6)
        trial = generate_rod_events(cfg, batch_steps=41)
        e = trial['events']
        self.assertEqual(set(e['p']), {-1, 1})
        self.assertTrue(np.all(np.diff(e['t'].astype(float)) >= 0))
        self.assertTrue(e['t'][0] >= 0 and e['t'][-1] < 10000)
        np.testing.assert_array_equal(e, generate_rod_events(cfg, batch_steps=87)['events'])

    def test_gpe_ect_windows(self):
        cfg = json.loads((ROOT/'configs/loudspeaker.json').read_text())
        self.assertEqual(len(cfg['recordings']), 16)
        for f, spec in cfg['recordings'].items():
            expected = 1 if int(f)<100 else .25 if int(f)<600 else .125 if int(f)<1000 else .10
            self.assertEqual(spec['frame_ms'], expected)
            self.assertAlmostEqual(frame_dt_s('frequency', int(f)), expected * .001)
            self.assertLess(int(f)*expected, 500)
        self.assertEqual(frame_dt_s('amplitude',100), .001)

    def test_weighted_surface_gradient(self):
        rng = np.random.default_rng(17)
        t = np.linspace(0, 1.5, 200)
        x, y = rng.normal(size=(2,len(t)))
        args = (x,y,t,2*np.pi*t,rng.uniform(.5,1.5,len(t)))
        theta = np.array([.6,.8,3.,7.,.5,.4,-.1])
        _, grad = loss_and_gradient(theta,*args)
        delta = 1e-6
        numeric = [(loss_and_gradient(theta+h,*args)[0]-loss_and_gradient(theta-h,*args)[0])/(2*delta)
                   for h in np.eye(len(theta))*delta]
        np.testing.assert_allclose(grad,numeric,atol=1e-6,rtol=1e-6)

    def test_metrics_and_missing_values(self):
        data = pd.DataFrame(dict(method=['3DFIT']*3, reference_frequency_hz=[100]*3,
                                 reference_amplitude_px=[5.]*3, frequency_hz=[97,104,np.nan],
                                 amplitude_px=[5.,4.,6.]))
        row = overall_metrics(add_errors(data)).loc['3DFIT']
        self.assertEqual(row.valid_frequency, 2)
        self.assertEqual(row.valid_amplitude, 3)
        self.assertAlmostEqual(row.frequency_mae_hz, 3.5)
        self.assertAlmostEqual(row.frequency_rmse_hz, np.sqrt(12.5))
        self.assertAlmostEqual(row.amplitude_mae_px, 2/3)
        self.assertAlmostEqual(row.amplitude_rmse_px, np.sqrt(2/3))


if __name__ == '__main__':
    unittest.main()
