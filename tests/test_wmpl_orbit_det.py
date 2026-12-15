"""Frame, covariance, epoch and HDF5 regressions for the Python WMPL route."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import h5py
import numpy as np

import wmpl_orbit_det as od


class StatisticsTests(unittest.TestCase):
    def test_station_basis(self):
        origin, enu = od.station_geometry()
        np.testing.assert_allclose(enu.T @ enu, np.eye(3), atol=1e-15)
        self.assertAlmostEqual(np.linalg.det(enu), 1.)
        self.assertTrue(6.3e6 < np.linalg.norm(origin) < 6.4e6)

    def test_full_covariance_and_wrap(self):
        nominal = np.ones(16)
        nominal[7] = 180.
        draws = np.ones((2, 16))
        draws[:, 7] = [179., -179.]
        draws[:, 8] = [0., 2.]
        draws[:, 5] = np.nan  # Hyperbolic M is genuinely unavailable.
        cov, sigma, count, quantiles, radius = od.ensemble_statistics(nominal, draws)
        self.assertAlmostEqual(sigma[7], np.sqrt(2.))
        self.assertAlmostEqual(cov[7, 8], 2.)
        self.assertAlmostEqual(quantiles[7, 1], 180.)
        self.assertTrue(np.isnan(sigma[5]))
        self.assertEqual(count[5, 5], 0)
        self.assertEqual(count[7, 8], 2)
        self.assertTrue(np.all(np.isfinite(radius)))

    def test_bad_covariance_is_not_repaired(self):
        covariance = np.eye(6)
        covariance[0, 0] = -0.01
        with self.assertRaisesRegex(ValueError, "positive semidefinite"):
            od.covariance_factor(covariance)
        covariance = np.eye(6)
        covariance[0, 1] = .1
        with self.assertRaisesRegex(ValueError, "symmetric"):
            od.covariance_factor(covariance)

    def test_correlated_covariance_factor(self):
        covariance = np.array([[4., 1.], [1., 2.]])
        factor = od.covariance_factor(covariance)
        np.testing.assert_allclose(factor @ factor.T, covariance, atol=1e-14)

    def test_mixed_units_do_not_hide_bad_covariance(self):
        covariance = np.diag([1e12, 1e-8])
        covariance[0, 1] = covariance[1, 0] = 200.
        with self.assertRaisesRegex(ValueError, "positive semidefinite"):
            od.covariance_factor(covariance)

    def test_reverse_draw_uses_common_epoch(self):
        class Model:
            def reverse_model(self, *args, **kwargs):
                t = -np.arange(5)*.001
                p = np.column_stack([np.arange(5)*10., np.zeros(5), 100000.+np.arange(5)*20000.])
                return t, p, 30000.+np.arange(5)*100., np.array([0., 0., -1.])
        fit = np.array([0., 0., 100000., 0., 0., -30000., .1])
        state, dt = od.atmospheric_state(Model(), fit, fixed_dt=-.0015)
        self.assertEqual(dt, -.0015)
        np.testing.assert_allclose(state, [15., 0., 130000., 0., 0., -30150.])


@unittest.skipUnless(os.environ.get("WMPL_ROOT") and os.environ.get("WMPL_EPHEMERIS"),
                     "set WMPL_ROOT and WMPL_EPHEMERIS for upstream integration")
class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.converter = od.WMPL(os.environ["WMPL_EPHEMERIS"], os.environ["WMPL_ROOT"])

    def test_matches_existing_wmpl_adapter(self):
        state = [0., 0., 100000., -10000., 0., -35000.]
        epoch = 1671062400.
        worker = Path(od.__file__).parent / "rust/reference/wmpl_orbit_worker.py"
        process = subprocess.run([sys.executable, str(worker), "--wmpl-root", os.environ["WMPL_ROOT"],
                                  "--ephemeris", os.environ["WMPL_EPHEMERIS"]],
                                 input=json.dumps({"epoch": epoch, "states": [state]})+"\n",
                                 text=True, capture_output=True, check=True)
        expected = json.loads(process.stdout)["rows"][0]
        np.testing.assert_allclose(self.converter.orbit(state, epoch), expected, rtol=2e-13)

    def test_end_to_end_and_input_unchanged(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder)/"20221215_000000000_event.ud3.h5"
            fit = [0., 0., 100000., -10000., 0., -35000., .1]
            covariance = np.diag([10000., 10000., 10000., 900., 900., 900., .0001])
            with h5py.File(source, "w") as h:
                h["msis_xhat"], h["msis_cov"] = fit, covariance
                h["t0"], h["do_orbit"] = 1671062400., True
            before = hashlib.sha256(source.read_bytes()).digest()
            alias = Path(folder)/"source-alias.h5"
            os.link(source, alias)
            with self.assertRaisesRegex(ValueError, "read-only source"):
                od.od_file(source, output=alias, converter=self.converter)
            path = od.od_file(source, n_samps=64, converter=self.converter, save_samples=True)
            self.assertEqual(before, hashlib.sha256(source.read_bytes()).digest())
            with h5py.File(path, "r") as h:
                self.assertEqual(h["wmpl_mc_valid"][()], 64)
                self.assertEqual(h["wmpl_mc_fit_samples"].shape, (64, 6))
                self.assertEqual(h["wmpl_parameter_cov"].shape, (16, 16))
                self.assertEqual(h["wmpl_detect_t0"][()], h["wmpl_orbit_t0"][()])
                self.assertTrue(h["wmpl_sigma_vg"][()] > 0.)
                self.assertTrue(h["wmpl_sigma_beta"][()] > 0.)
                self.assertEqual(h["wmpl_uncertainty_flags"][()], 0)
                cov = h["wmpl_parameter_cov"][()]
                self.assertTrue(np.allclose(cov, cov.T, equal_nan=True))
                self.assertAlmostEqual(h["wmpl_vg"][()], self.converter.orbit(fit[:6], 1671062400.)[6])
            # Reproducible per-event random stream, independent of batch/MPI rank.
            other = od.od_file(source, n_samps=64, converter=self.converter,
                               output=Path(folder)/"second.h5", save_samples=True)
            with h5py.File(path, "r") as a, h5py.File(other, "r") as b:
                np.testing.assert_array_equal(a["wmpl_mc_fit_samples"], b["wmpl_mc_fit_samples"])
            catalogue = od.write_catalogue([(0, str(source), str(path), "ok"),
                                            (1, "missing_event.h5", None, "failed: test")],
                                           Path(folder)/"catalogue.h5")
            with h5py.File(catalogue, "r") as h:
                self.assertEqual(h["wmpl_kep"].shape, (2, 6))
                np.testing.assert_allclose(h["wmpl_vg"][0], self.converter.orbit(fit[:6], 1671062400.)[6])
                self.assertTrue(np.isnan(h["wmpl_vg"][1]))
                self.assertEqual(h["status"].asstr()[1], "failed: test")

    def test_earth_bound_and_source_overwrite_rejected(self):
        with self.assertRaisesRegex(ValueError, "unbound"):
            self.converter.orbit([0., 0., 100000., 0., 0., -1000.], 1671062400.)
        with self.assertRaisesRegex(ValueError, "read-only source"):
            od.od_file("same.h5", output="same.h5", converter=self.converter)


if __name__ == "__main__":
    unittest.main()
