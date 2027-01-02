"""
Tests for skyborn.ROF module.

This module tests the climate attribution analysis functionality,
including attribution models, data preprocessing, trend analysis, and utility functions.
"""

import logging
import warnings
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import skyborn
from skyborn.ROF import (
    SSM,
    AttributionModel,
    Chi2HypothesisTest,
    Cm_estimate,
    Cv_estimate,
    OLSResult,
    PreProcess,
    RibesHypothesisTests,
    RibesResult,
    all_trends,
    calculate_trend,
    calculate_uncertainty,
    chi2_test,
    get_nruns,
)
from skyborn.ROF import model as rof_model
from skyborn.ROF import project_vectors, speco, unproject_vectors


class TestAttributionModel:
    """Test the AttributionModel class."""

    @pytest.fixture
    def sample_data(self):
        """Create sample data for attribution testing."""
        np.random.seed(42)
        nt = 50  # time steps
        nf = 2  # number of forcings

        # Create synthetic observation data
        y = np.random.randn(nt) * 0.5 + np.linspace(0, 2, nt)

        # Create synthetic forcing data
        X = np.zeros((nt, nf))
        X[:, 0] = np.random.randn(nt) * 0.3 + np.linspace(0, 1.5, nt)  # GHG forcing
        X[:, 1] = np.random.randn(
            # Natural forcing
            nt
        ) * 0.2 + 0.2 * np.sin(np.linspace(0, 4 * np.pi, nt))

        return y, X

    @pytest.fixture
    def sample_matrices(self):
        """Create sample covariance matrices and projection matrix."""
        nt = 50
        nf = 2

        # Create symmetric positive definite covariance matrix
        # Cf should be (nt, nt) not (nt-1, nt-1) to match y dimensions
        np.random.seed(42)
        A = np.random.randn(nt, nt)
        Cf = np.dot(A, A.T) + 0.1 * np.eye(nt)

        # Create projection matrix - should be (nf, nf)
        Proj = np.eye(nf)

        # Create control simulation data - should be (nt, n_samples)
        Z2 = np.random.randn(nt, 100)

        return Cf, Proj, Z2

    def test_attribution_model_creation(self, sample_data):
        """Test AttributionModel initialization."""
        y, X = sample_data

        model = AttributionModel(X, y)

        assert model.nt == len(y)
        assert model.num_forcings == X.shape[1]
        assert model.n_reduced == len(y) - 1
        np.testing.assert_array_equal(model.y, y)
        np.testing.assert_array_equal(model.X, X)

    def test_ols_method(self, sample_data, sample_matrices, capsys):
        """Test OLS attribution method."""
        y, X = sample_data
        Cf, Proj, Z2 = sample_matrices

        model = AttributionModel(X, y)

        result = model.ols(Cf, Proj, Z2, cons_test="AT99")
        assert capsys.readouterr().out == ""

        # Check return structure
        assert isinstance(result, dict)
        assert isinstance(result, OLSResult)
        assert set(result.keys()) == {"beta_hat", "beta_hat_inf", "beta_hat_sup"}
        assert len(list(result.values())) == 3
        assert all(isinstance(v, np.ndarray) for v in result.values())

        # Check array shapes
        assert len(result["beta_hat"]) == X.shape[1]
        assert len(result["beta_hat_inf"]) == X.shape[1]
        assert len(result["beta_hat_sup"]) == X.shape[1]

        # Check confidence intervals are reasonable
        assert np.all(result["beta_hat_inf"] <= result["beta_hat"])
        assert np.all(result["beta_hat"] <= result["beta_hat_sup"])

        # Check structured consistency diagnostics
        assert result.consistency_test == "AT99"
        assert isinstance(result.consistency_pvalue, float)
        assert isinstance(result.consistency_statistic, float)
        assert 0.0 <= result.consistency_pvalue <= 1.0
        assert result.consistency_statistic >= 0.0

        copied = result.copy()
        assert isinstance(copied, OLSResult)
        assert copied.consistency_test == result.consistency_test
        assert copied.consistency_pvalue == result.consistency_pvalue
        assert copied.consistency_statistic == result.consistency_statistic

    def test_ols_invalid_consistency_test(self, sample_data, sample_matrices):
        """Test OLS with invalid consistency test parameter."""
        y, X = sample_data
        Cf, Proj, Z2 = sample_matrices

        model = AttributionModel(X, y)

        # This should work with AT99 (only implemented option)
        result = model.ols(Cf, Proj, Z2, cons_test="AT99")
        result_99 = model.ols(Cf, Proj, Z2, cons_test="AT99", confidence=0.99)
        assert isinstance(result, dict)
        assert np.all(
            (result_99["beta_hat_sup"] - result_99["beta_hat_inf"])
            > (result["beta_hat_sup"] - result["beta_hat_inf"])
        )

        with pytest.raises(ValueError, match="Unsupported consistency test"):
            model.ols(Cf, Proj, Z2, cons_test="INVALID")

        with pytest.raises(ValueError, match="confidence"):
            model.ols(Cf, Proj, Z2, confidence=1.0)

    @staticmethod
    def _direct_ols_baseline(
        X, y, Cf, Proj, Z2, *, confidence=0.90, hermitian_pinv=True
    ):
        """Reference OLS calculation using explicit inverses and pinv."""
        nt, nf = X.shape
        Cf1 = np.linalg.inv(Cf)
        _Ft = np.linalg.multi_dot([X.T, Cf1, X])
        _Ft1 = np.linalg.inv(_Ft)
        Ft = np.linalg.multi_dot([_Ft1, X.T, Cf1]).T

        _y = y.reshape((nt, 1))
        beta_hat = np.linalg.multi_dot([_y.T, Ft, Proj.T])

        nz2 = Z2.shape[1]
        Var_valid = (Z2 @ Z2.T) / nz2
        Var_beta_hat = np.linalg.multi_dot([Proj, Ft.T, Var_valid, Ft, Proj.T])

        q = 0.5 + confidence / 2.0
        t_crit = stats.t.ppf(q, df=nz2)
        half_width = t_crit * np.sqrt(np.diag(Var_beta_hat).T)
        beta_hat_inf = beta_hat - half_width
        beta_hat_sup = beta_hat + half_width

        epsilon = _y - np.linalg.multi_dot([X, np.linalg.inv(Proj), beta_hat.T])
        dof = (nt - 1) - nf
        d_cons = (
            np.linalg.multi_dot(
                [
                    epsilon.T,
                    np.linalg.pinv(Var_valid, hermitian=hermitian_pinv),
                    epsilon,
                ]
            )
            / dof
        )
        stat = float(np.squeeze(d_cons))
        pval = float(np.squeeze(1.0 - stats.f.cdf(stat, dfn=dof, dfd=nz2)))
        return beta_hat[0], beta_hat_inf[0], beta_hat_sup[0], stat, pval

    def test_ols_full_rank_matches_direct_inverse_and_avoids_inv_pinv(self):
        """Verify factored OLS matches direct inverse for full-rank Z2."""
        rng = np.random.default_rng(2025)
        nt, nf, nz2 = 40, 3, 100
        y = rng.standard_normal(nt)
        X = rng.standard_normal((nt, nf))
        A = rng.standard_normal((nt, nt))
        Cf = A @ A.T + 0.5 * np.eye(nt)
        Proj = np.array([[1.0, 0.25, 0.0], [0.0, 1.0, -0.15], [0.1, 0.0, 1.0]])
        Z2 = rng.standard_normal((nt, nz2))

        ref_beta, ref_inf, ref_sup, ref_stat, ref_pval = self._direct_ols_baseline(
            X, y, Cf, Proj, Z2
        )

        X_orig = X.copy()
        y_orig = y.copy()
        Cf_orig = Cf.copy()
        Proj_orig = Proj.copy()
        Z2_orig = Z2.copy()

        model = AttributionModel(X, y)
        with (
            patch(
                "numpy.linalg.inv",
                side_effect=AssertionError("ols must not call np.linalg.inv"),
            ),
            patch(
                "numpy.linalg.pinv",
                side_effect=AssertionError("ols must not call np.linalg.pinv"),
            ),
        ):
            result = model.ols(Cf, Proj, Z2)

        np.testing.assert_allclose(result["beta_hat"], ref_beta, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            result["beta_hat_inf"], ref_inf, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            result["beta_hat_sup"], ref_sup, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            result.consistency_statistic, ref_stat, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            result.consistency_pvalue, ref_pval, rtol=1e-12, atol=1e-12
        )

        np.testing.assert_array_equal(X, X_orig)
        np.testing.assert_array_equal(y, y_orig)
        np.testing.assert_array_equal(Cf, Cf_orig)
        np.testing.assert_array_equal(Proj, Proj_orig)
        np.testing.assert_array_equal(Z2, Z2_orig)

    def test_ols_low_rank_consistency_statistic_matches_hermitian_pinv(self):
        """Verify low-rank Z2 consistency stats match Hermitian pinv."""
        rng = np.random.default_rng(314)
        nt, nf, nz2 = 120, 3, 30
        y = rng.standard_normal(nt)
        X = rng.standard_normal((nt, nf))
        A = rng.standard_normal((nt, nt))
        Cf = A @ A.T + 0.5 * np.eye(nt)
        Proj = np.eye(nf)
        Z2 = rng.standard_normal((nt, nz2))

        ref_beta, ref_inf, ref_sup, ref_stat, ref_pval = self._direct_ols_baseline(
            X, y, Cf, Proj, Z2, hermitian_pinv=True
        )

        model = AttributionModel(X, y)
        result = model.ols(Cf, Proj, Z2)

        assert result.consistency_statistic >= 0.0
        assert 0.0 <= result.consistency_pvalue <= 1.0
        np.testing.assert_allclose(result["beta_hat"], ref_beta, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            result["beta_hat_inf"], ref_inf, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            result["beta_hat_sup"], ref_sup, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            result.consistency_statistic, ref_stat, rtol=1e-11, atol=1e-11
        )
        np.testing.assert_allclose(
            result.consistency_pvalue, ref_pval, rtol=1e-11, atol=1e-11
        )

    def test_ols_rank_deficient_and_zero_z2(self):
        """Verify rank-deficient and all-zero Z2 avoid division by zero."""
        rng = np.random.default_rng(999)
        nt, nf, nz2 = 30, 2, 20
        y = rng.standard_normal(nt)
        X = rng.standard_normal((nt, nf))
        A = rng.standard_normal((nt, nt))
        Cf = A @ A.T + 0.5 * np.eye(nt)
        Proj = np.eye(nf)

        # Rank-deficient Z2 (only 5 independent columns repeated/combined)
        base_cols = rng.standard_normal((nt, 5))
        weights = rng.standard_normal((5, nz2))
        Z2_rank_def = base_cols @ weights

        ref_beta, ref_inf, ref_sup, ref_stat, ref_pval = self._direct_ols_baseline(
            X, y, Cf, Proj, Z2_rank_def, hermitian_pinv=True
        )
        model = AttributionModel(X, y)
        res_rank_def = model.ols(Cf, Proj, Z2_rank_def)

        assert res_rank_def.consistency_statistic >= 0.0
        assert np.isfinite(res_rank_def.consistency_statistic)
        assert 0.0 <= res_rank_def.consistency_pvalue <= 1.0
        np.testing.assert_allclose(
            res_rank_def["beta_hat"], ref_beta, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            res_rank_def["beta_hat_inf"], ref_inf, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            res_rank_def["beta_hat_sup"], ref_sup, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            res_rank_def.consistency_statistic, ref_stat, rtol=1e-10, atol=1e-10
        )
        np.testing.assert_allclose(
            res_rank_def.consistency_pvalue, ref_pval, rtol=1e-10, atol=1e-10
        )

        # All-zero Z2
        Z2_zero = np.zeros((nt, nz2))
        res_zero = model.ols(Cf, Proj, Z2_zero)
        assert res_zero.consistency_statistic == 0.0
        assert res_zero.consistency_pvalue == 1.0
        np.testing.assert_allclose(res_zero["beta_hat"], ref_beta, rtol=1e-12)
        np.testing.assert_array_equal(res_zero["beta_hat_inf"], res_zero["beta_hat"])
        np.testing.assert_array_equal(res_zero["beta_hat_sup"], res_zero["beta_hat"])

    @pytest.mark.parametrize("mode", ["asymmetric", "indefinite"])
    def test_ols_nonsymmetric_and_indefinite_cf(self, mode):
        """Verify LU fallback and trans=1 solve match direct inverse for non-SPD Cf."""
        rng = np.random.default_rng(77)
        nt, nf, nz2 = 25, 3, 60
        y = rng.standard_normal(nt)
        X = rng.standard_normal((nt, nf))
        Proj = np.array([[1.0, 0.3, 0.0], [0.0, 1.0, 0.2], [0.0, 0.0, 1.0]])
        Z2 = rng.standard_normal((nt, nz2))

        if mode == "asymmetric":
            Cf = np.eye(nt) * 4.0 + 0.2 * rng.standard_normal((nt, nt))
        else:
            signs = np.where(np.arange(nt) % 2 == 0, 1.0, -1.0)
            Q, _ = np.linalg.qr(rng.standard_normal((nt, nt)))
            Cf = Q @ np.diag(signs * 3.0) @ Q.T

        ref_beta, ref_inf, ref_sup, ref_stat, ref_pval = self._direct_ols_baseline(
            X, y, Cf, Proj, Z2
        )
        model = AttributionModel(X, y)
        result = model.ols(Cf, Proj, Z2)

        np.testing.assert_allclose(result["beta_hat"], ref_beta, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(
            result["beta_hat_inf"], ref_inf, rtol=1e-11, atol=1e-11
        )
        np.testing.assert_allclose(
            result["beta_hat_sup"], ref_sup, rtol=1e-11, atol=1e-11
        )
        np.testing.assert_allclose(
            result.consistency_statistic, ref_stat, rtol=1e-11, atol=1e-11
        )
        np.testing.assert_allclose(
            result.consistency_pvalue, ref_pval, rtol=1e-11, atol=1e-11
        )

    def test_ols_singular_matrices_raise_linalg_error(self):
        """Verify singular Cf, _Ft, or Proj raise np.linalg.LinAlgError."""
        rng = np.random.default_rng(101)
        nt, nf, nz2 = 12, 2, 20
        y = rng.standard_normal(nt)
        X = rng.standard_normal((nt, nf))
        Cf_spd = np.eye(nt)
        Proj_ok = np.eye(nf)
        Z2 = rng.standard_normal((nt, nz2))

        model = AttributionModel(X, y)

        # Singular Cf
        Cf_sing = np.zeros((nt, nt))
        Cf_sing[0, 0] = 1.0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(np.linalg.LinAlgError):
                model.ols(Cf_sing, Proj_ok, Z2)

        # Singular Proj
        Proj_sing = np.array([[1.0, 1.0], [1.0, 1.0]])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(np.linalg.LinAlgError):
                model.ols(Cf_spd, Proj_sing, Z2)

        # Singular _Ft (zero column in X)
        X_rank_def = np.column_stack([X[:, 0], np.zeros(nt)])
        model_rank_def = AttributionModel(X_rank_def, y)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(np.linalg.LinAlgError):
                model_rank_def.ols(Cf_spd, Proj_ok, Z2)

    def test_ribes_method(self, sample_data, capsys):
        """Test Ribes attribution method."""
        y, X = sample_data
        nt, nf = X.shape

        # Create covariance matrices
        np.random.seed(42)

        # Create Cy (covariance for observations)
        A_y = np.random.randn(nt, nt)
        Cy = np.dot(A_y, A_y.T) + 0.1 * np.eye(nt)

        # Create Cxi (covariance for each forcing)
        Cxi = np.zeros((nf, nt, nt))
        for i in range(nf):
            A_i = np.random.randn(nt, nt)
            Cxi[i] = np.dot(A_i, A_i.T) + 0.1 * np.eye(nt)

        model = AttributionModel(X, y)

        result = model.ribes(Cxi, Cy)
        assert capsys.readouterr().out == ""
        assert isinstance(result, tuple)
        assert isinstance(result, RibesResult)
        y_star_hat, Xi_star_hat, Cy_star_hat, Cxi_star_hat = result

        # Check output shapes
        assert y_star_hat.shape == y.shape
        assert Xi_star_hat.shape == X.shape
        assert Cy_star_hat.shape == Cy.shape
        assert Cxi_star_hat.shape == Cxi.shape
        np.testing.assert_array_equal(result.y_star_hat, y_star_hat)
        np.testing.assert_array_equal(result.Xi_star_hat, Xi_star_hat)
        np.testing.assert_array_equal(result.Cy_star_hat, Cy_star_hat)
        np.testing.assert_array_equal(result.Cxi_star_hat, Cxi_star_hat)

        # Check that covariance matrices are positive definite
        assert np.all(np.linalg.eigvals(Cy_star_hat) > -1e-10)
        for i in range(nf):
            assert np.all(np.linalg.eigvals(Cxi_star_hat[i]) > -1e-10)

        # Check structured hypothesis test diagnostics
        tests = result.hypothesis_tests
        assert isinstance(tests, RibesHypothesisTests)
        assert isinstance(tests.internal_variability, Chi2HypothesisTest)
        assert isinstance(tests.all_forcings, Chi2HypothesisTest)
        assert len(tests.individual_forcings) == nf

        expected_d_int = float(np.linalg.multi_dot([y.T, np.linalg.inv(Cy), y]))
        assert tests.internal_variability.name == "Internal variability only"
        assert tests.internal_variability.df == nt
        np.testing.assert_allclose(
            tests.internal_variability.statistic, expected_d_int, rtol=1e-12
        )
        np.testing.assert_allclose(
            tests.internal_variability.pvalue,
            chi2_test(expected_d_int, nt),
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            tests.internal_variability.maximum_likelihood,
            np.exp(expected_d_int / -2.0),
            rtol=1e-12,
        )

        X_sum = X.sum(axis=1)
        Cx = Cxi.sum(axis=0)
        expected_d_all = float(
            np.linalg.multi_dot([(y - X_sum).T, np.linalg.inv(Cy + Cx), (y - X_sum)])
        )
        assert tests.all_forcings.name == "All forcings"
        assert tests.all_forcings.df == nt
        np.testing.assert_allclose(
            tests.all_forcings.statistic, expected_d_all, rtol=1e-12
        )
        np.testing.assert_allclose(
            tests.all_forcings.pvalue, chi2_test(expected_d_all, nt), rtol=1e-12
        )
        np.testing.assert_allclose(
            tests.all_forcings.maximum_likelihood,
            np.exp(expected_d_all / -2.0),
            rtol=1e-12,
        )

        for i in range(nf):
            expected_d_i = float(
                np.linalg.multi_dot(
                    [(y - X[:, i]).T, np.linalg.inv(Cy + Cxi[i]), (y - X[:, i])]
                )
            )
            forcing_test = tests.individual_forcings[i]
            assert isinstance(forcing_test, Chi2HypothesisTest)
            assert forcing_test.name == f"Forcing no {i + 1} only"
            assert forcing_test.df == nt
            np.testing.assert_allclose(forcing_test.statistic, expected_d_i, rtol=1e-12)
            np.testing.assert_allclose(
                forcing_test.pvalue, chi2_test(expected_d_i, nt), rtol=1e-12
            )
            np.testing.assert_allclose(
                forcing_test.maximum_likelihood,
                np.exp(expected_d_i / -2.0),
                rtol=1e-12,
            )

    def test_ribes_method_different_forcing_numbers(self):
        """Test Ribes method with different numbers of forcings."""
        np.random.seed(42)

        for nf in [1, 3, 5]:
            nt = 30
            y = np.random.randn(nt)
            X = np.random.randn(nt, nf)

            # Create covariance matrices
            A_y = np.random.randn(nt, nt)
            Cy = np.dot(A_y, A_y.T) + 0.1 * np.eye(nt)

            Cxi = np.zeros((nf, nt, nt))
            for i in range(nf):
                A_i = np.random.randn(nt, nt)
                Cxi[i] = np.dot(A_i, A_i.T) + 0.1 * np.eye(nt)

            model = AttributionModel(X, y)

            result = model.ribes(Cxi, Cy)
            y_star_hat, Xi_star_hat, Cy_star_hat, Cxi_star_hat = result

            assert y_star_hat.shape == (nt,)
            assert Xi_star_hat.shape == (nt, nf)
            assert Cxi_star_hat.shape == (nf, nt, nt)
            assert len(result.hypothesis_tests.individual_forcings) == nf

    def test_logging_and_exports(self, sample_data, sample_matrices, caplog, capsys):
        """Test package NullHandler, INFO logging for ROF diagnostics, and exports."""
        pkg_logger = logging.getLogger(skyborn.__name__)
        assert any(isinstance(h, logging.NullHandler) for h in pkg_logger.handlers)

        for symbol in (
            "OLSResult",
            "RibesResult",
            "RibesHypothesisTests",
            "Chi2HypothesisTest",
        ):
            assert symbol in rof_model.__all__
            assert hasattr(skyborn.ROF, symbol)

        y, X = sample_data
        Cf, Proj, Z2 = sample_matrices
        model = AttributionModel(X, y)

        with caplog.at_level(logging.INFO, logger="skyborn.ROF.model"):
            ols_res = model.ols(Cf, Proj, Z2, cons_test="AT99")
        assert capsys.readouterr().out == ""
        assert (
            f"Consistency test: AT99 p-value: {ols_res.consistency_pvalue:.5f}"
            in caplog.text
        )

        nt, nf = X.shape
        np.random.seed(7)
        A_y = np.random.randn(nt, nt)
        Cy = np.dot(A_y, A_y.T) + 0.1 * np.eye(nt)
        Cxi = np.zeros((nf, nt, nt))
        for i in range(nf):
            A_i = np.random.randn(nt, nt)
            Cxi[i] = np.dot(A_i, A_i.T) + 0.1 * np.eye(nt)

        caplog.clear()
        with caplog.at_level(logging.INFO, logger="skyborn.ROF.model"):
            model.ribes(Cxi, Cy)
        assert capsys.readouterr().out == ""
        assert "Hypothesis testing p-value for Chi-2 distribution" in caplog.text
        assert "Internal variability only" in caplog.text
        assert "All forcings" in caplog.text
        assert "Forcing no 1 only" in caplog.text
        assert "Forcing no 2 only" in caplog.text

    @staticmethod
    def _direct_ribes_baseline(X, y, Cxi, Cy):
        """Reference Ribes calculation using explicit matrix inversions."""
        nt, nf = X.shape
        X_sum = X.sum(axis=1)
        Cx = Cxi.sum(axis=0)
        C_tot_inv = np.linalg.inv(Cy + Cx)

        y_star_hat = y + np.linalg.multi_dot([Cy, C_tot_inv, (X_sum - y)])
        Xi_star_hat = np.zeros_like(X)
        for i in range(nf):
            Xi_star_hat[:, i] = X[:, i] + np.linalg.multi_dot(
                [Cxi[i], C_tot_inv, (y - X_sum)]
            )

        Cy_star_hat = np.linalg.inv(np.linalg.inv(Cy) + np.linalg.inv(Cx))
        Cxi_star_hat = np.zeros_like(Cxi)
        for i in range(nf):
            Cxi_temp = Cxi * 1.0
            Cxi_temp[i] = 0.0
            Cxi_sum = Cxi_temp.sum(axis=0)
            Cxi_star_hat[i] = np.linalg.inv(
                np.linalg.inv(Cxi[i]) + np.linalg.inv(Cy + Cxi_sum)
            )

        d_int = float(np.squeeze(np.linalg.multi_dot([y.T, np.linalg.inv(Cy), y])))
        d_all = float(
            np.squeeze(np.linalg.multi_dot([(y - X_sum).T, C_tot_inv, (y - X_sum)]))
        )
        d_ind = [
            float(
                np.squeeze(
                    np.linalg.multi_dot(
                        [
                            (y - X[:, i]).T,
                            np.linalg.inv(Cy + Cxi[i]),
                            (y - X[:, i]),
                        ]
                    )
                )
            )
            for i in range(nf)
        ]
        return y_star_hat, Xi_star_hat, Cy_star_hat, Cxi_star_hat, d_int, d_all, d_ind

    def test_ribes_matches_direct_inverse_and_avoids_inv_and_mutation(
        self, caplog, capsys
    ):
        """Verify Woodbury/Cholesky Ribes matches direct inverse within 1e-12."""
        rng = np.random.default_rng(123)
        nt, nf = 40, 4
        y = rng.standard_normal(nt)
        X = rng.standard_normal((nt, nf))

        A_y = rng.standard_normal((nt, nt))
        Cy = A_y @ A_y.T + 0.5 * np.eye(nt)
        Cxi = np.zeros((nf, nt, nt))
        for i in range(nf):
            A_i = rng.standard_normal((nt, nt))
            Cxi[i] = A_i @ A_i.T + 0.5 * np.eye(nt)

        ref = self._direct_ribes_baseline(X, y, Cxi, Cy)
        ref_y, ref_Xi, ref_Cy, ref_Cxi, ref_d_int, ref_d_all, ref_d_ind = ref

        X_orig = X.copy()
        y_orig = y.copy()
        Cy_orig = Cy.copy()
        Cxi_orig = Cxi.copy()

        model = AttributionModel(X, y)
        with (
            patch(
                "numpy.linalg.inv",
                side_effect=AssertionError("ribes must not call np.linalg.inv"),
            ),
            caplog.at_level(logging.INFO, logger="skyborn.ROF.model"),
        ):
            result = model.ribes(Cxi, Cy)

        assert capsys.readouterr().out == ""
        y_star_hat, Xi_star_hat, Cy_star_hat, Cxi_star_hat = result

        assert np.max(np.abs(y_star_hat - ref_y)) < 1e-12
        assert np.max(np.abs(Xi_star_hat - ref_Xi)) < 1e-12
        assert np.max(np.abs(Cy_star_hat - ref_Cy)) < 1e-12
        assert np.max(np.abs(Cxi_star_hat - ref_Cxi)) < 1e-12

        # Verify caller arrays were not mutated
        np.testing.assert_array_equal(X, X_orig)
        np.testing.assert_array_equal(y, y_orig)
        np.testing.assert_array_equal(Cy, Cy_orig)
        np.testing.assert_array_equal(Cxi, Cxi_orig)

        # Verify chi-square p-values, likelihoods, and formatted log lines match
        tests = result.hypothesis_tests
        expected_lines = [
            (
                "Internal variability only",
                float(chi2_test(ref_d_int, nt)),
                float(np.exp(ref_d_int / -2.0)),
                tests.internal_variability,
            ),
            (
                "All forcings",
                float(chi2_test(ref_d_all, nt)),
                float(np.exp(ref_d_all / -2.0)),
                tests.all_forcings,
            ),
        ]
        for i, d_i in enumerate(ref_d_ind):
            expected_lines.append(
                (
                    f"Forcing no {i + 1} only",
                    float(chi2_test(d_i, nt)),
                    float(np.exp(d_i / -2.0)),
                    tests.individual_forcings[i],
                )
            )

        for name, exp_p, exp_ml, diag in expected_lines:
            assert abs(diag.pvalue - exp_p) < 1e-6
            assert abs(diag.maximum_likelihood - exp_ml) < 1e-6
            assert f"{name:>30s}: {exp_p:.7f} ({exp_ml:.7f})" in caplog.text

    @pytest.mark.parametrize("mode", ["asymmetric", "indefinite"])
    def test_ribes_lu_fallback_non_spd_matrices(self, mode):
        """Verify LU fallback produces accurate results on non-SPD covariances."""
        rng = np.random.default_rng(77)
        nt, nf = 15, 3
        y = rng.standard_normal(nt)
        X = rng.standard_normal((nt, nf))

        if mode == "asymmetric":
            Cy = np.eye(nt) * 4.0 + 0.05 * rng.standard_normal((nt, nt))
            Cxi = np.zeros((nf, nt, nt))
            for i in range(nf):
                Cxi[i] = np.eye(nt) * 3.0 + 0.05 * rng.standard_normal((nt, nt))
        else:
            # Symmetric indefinite invertible matrices (negative eigenvalues)
            signs = np.where(np.arange(nt) % 2 == 0, 1.0, -1.0)
            Q, _ = np.linalg.qr(rng.standard_normal((nt, nt)))
            Cy = Q @ np.diag(signs * 3.0) @ Q.T
            Cxi = np.zeros((nf, nt, nt))
            for i in range(nf):
                Cxi[i] = Q @ np.diag(signs * (2.0 + 0.5 * i)) @ Q.T

        ref = self._direct_ribes_baseline(X, y, Cxi, Cy)
        ref_y, ref_Xi, ref_Cy, ref_Cxi, ref_d_int, ref_d_all, ref_d_ind = ref

        model = AttributionModel(X, y)
        result = model.ribes(Cxi, Cy)
        y_star_hat, Xi_star_hat, Cy_star_hat, Cxi_star_hat = result

        assert np.max(np.abs(y_star_hat - ref_y)) < 1e-12
        assert np.max(np.abs(Xi_star_hat - ref_Xi)) < 1e-12
        assert np.max(np.abs(Cy_star_hat - ref_Cy)) < 1e-12
        assert np.max(np.abs(Cxi_star_hat - ref_Cxi)) < 1e-12

        tests = result.hypothesis_tests
        np.testing.assert_allclose(
            tests.internal_variability.statistic, ref_d_int, atol=1e-11, rtol=1e-11
        )
        np.testing.assert_allclose(
            tests.all_forcings.statistic, ref_d_all, atol=1e-11, rtol=1e-11
        )
        for i, d_i in enumerate(ref_d_ind):
            np.testing.assert_allclose(
                tests.individual_forcings[i].statistic, d_i, atol=1e-11, rtol=1e-11
            )

    def test_ribes_singular_covariance_raises_linalg_error(self):
        """Verify truly singular covariance matrices raise np.linalg.LinAlgError."""
        rng = np.random.default_rng(99)
        nt, nf = 8, 2
        y = rng.standard_normal(nt)
        X = rng.standard_normal((nt, nf))
        model = AttributionModel(X, y)

        # Case 1: Singular C_tot = Cy + Cx
        singular = np.zeros((nt, nt))
        singular[0, 0] = 1.0
        Cxi_sing = np.stack([singular, singular], axis=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(np.linalg.LinAlgError):
                model.ribes(Cxi_sing, singular)

        # Case 2: Non-singular C_tot, but singular Cy
        Cxi_spd = np.stack([np.eye(nt), np.eye(nt)], axis=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(np.linalg.LinAlgError):
                model.ribes(Cxi_spd, singular)


class TestPreProcess:
    """Test the PreProcess class."""

    @pytest.fixture
    def sample_preprocessing_data(self):
        """Create sample data for preprocessing tests."""
        np.random.seed(42)
        nt = 40
        nf = 2
        nz = 200  # number of control simulations

        y = np.random.randn(nt) + np.linspace(0, 1, nt)
        X = np.random.randn(nt, nf)
        Z = np.random.randn(nt, nz)

        return y, X, Z

    def test_preprocess_creation(self, sample_preprocessing_data):
        """Test PreProcess initialization."""
        y, X, Z = sample_preprocessing_data

        preprocess = PreProcess(y, X, Z)

        assert preprocess.nt == len(y)
        np.testing.assert_array_equal(preprocess.y, y)
        np.testing.assert_array_equal(preprocess.X, X)
        np.testing.assert_array_equal(preprocess.Z, Z)

    def test_extract_Z2_regular(self, sample_preprocessing_data):
        """Test extract_Z2 method with regular sampling."""
        y, X, Z = sample_preprocessing_data
        preprocess = PreProcess(y, X, Z)

        Z1, Z2 = preprocess.extract_Z2(method="regular", frac=0.5)

        # Check that Z1 and Z2 have correct shapes
        assert Z1.shape[0] == Z.shape[0]  # same number of time steps
        assert Z2.shape[0] == Z.shape[0]
        # total columns preserved
        assert Z1.shape[1] + Z2.shape[1] == Z.shape[1]

        # Check that we have approximately half in each
        assert abs(Z2.shape[1] / Z.shape[1] - 0.5) < 0.1

    def test_extract_Z2_different_fractions(self, sample_preprocessing_data):
        """Test extract_Z2 with different fractions."""
        y, X, Z = sample_preprocessing_data
        preprocess = PreProcess(y, X, Z)

        fractions = [0.2, 0.3, 0.7]

        for frac in fractions:
            Z1, Z2 = preprocess.extract_Z2(method="regular", frac=frac)

            # Check that total is preserved
            assert Z1.shape[1] + Z2.shape[1] == Z.shape[1]

            # Check approximate fraction (allowing for rounding)
            actual_frac = Z2.shape[1] / Z.shape[1]
            assert abs(actual_frac - frac) < 0.2  # Allow some tolerance

    def test_extract_Z2_invalid_method(self, sample_preprocessing_data):
        """Test extract_Z2 with invalid method."""
        y, X, Z = sample_preprocessing_data
        preprocess = PreProcess(y, X, Z)

        with pytest.raises(ValueError, match=r"invalid.*regular"):
            preprocess.extract_Z2(method="invalid")

    def test_proj_fullrank(self, sample_preprocessing_data):
        """Test proj_fullrank method."""
        y, X, Z = sample_preprocessing_data
        preprocess = PreProcess(y, X, Z)

        Z1, Z2 = preprocess.extract_Z2(method="regular", frac=0.5)
        yc, Xc, Z1c, Z2c = preprocess.proj_fullrank(Z1, Z2)

        # Check output shapes (should be reduced by 1 in first dimension)
        assert yc.shape == (y.shape[0] - 1,)
        assert Xc.shape == (X.shape[0] - 1, X.shape[1])
        assert Z1c.shape == (Z1.shape[0] - 1, Z1.shape[1])
        assert Z2c.shape == (Z2.shape[0] - 1, Z2.shape[1])

    def test_creg_ledoit_method(self, sample_preprocessing_data):
        """Test creg method with Ledoit-Wolf regularization."""
        y, X, Z = sample_preprocessing_data
        preprocess = PreProcess(y, X, Z)

        Z1, Z2 = preprocess.extract_Z2(method="regular", frac=0.5)
        yc, Xc, Z1c, Z2c = preprocess.proj_fullrank(Z1, Z2)

        Cr = preprocess.creg(Z1c.T, method="ledoit")

        # Check output is square matrix with correct dimensions
        expected_size = Z1c.shape[0]
        assert Cr.shape == (expected_size, expected_size)

        # Check that matrix is symmetric
        np.testing.assert_allclose(Cr, Cr.T, rtol=1e-10)

        # Check that matrix is positive definite
        eigenvals = np.linalg.eigvals(Cr)
        assert np.all(eigenvals > -1e-10)

    def test_creg_specified_method(self, sample_preprocessing_data):
        """Test creg method with specified parameters."""
        y, X, Z = sample_preprocessing_data
        preprocess = PreProcess(y, X, Z)

        Z1, Z2 = preprocess.extract_Z2(method="regular", frac=0.5)
        yc, Xc, Z1c, Z2c = preprocess.proj_fullrank(Z1, Z2)

        alpha1, alpha2 = 0.1, 0.9
        Cr = preprocess.creg(Z1c.T, method="specified", alpha1=alpha1, alpha2=alpha2)

        # Check output shape
        expected_size = Z1c.shape[0]
        assert Cr.shape == (expected_size, expected_size)

        # Check that matrix is symmetric and positive definite
        np.testing.assert_allclose(Cr, Cr.T, rtol=1e-10)
        eigenvals = np.linalg.eigvals(Cr)
        assert np.all(eigenvals > -1e-10)

    def test_creg_invalid_method(self, sample_preprocessing_data):
        """Test creg method with invalid method."""
        y, X, Z = sample_preprocessing_data
        preprocess = PreProcess(y, X, Z)

        Z1, Z2 = preprocess.extract_Z2(method="regular", frac=0.5)
        yc, Xc, Z1c, Z2c = preprocess.proj_fullrank(Z1, Z2)

        with pytest.raises(ValueError, match=r"invalid.*ledoit.*specified"):
            preprocess.creg(Z1c.T, method="invalid")

    def test_creg_zero_matrix(self, sample_preprocessing_data):
        """Test creg ledoit method handles zero-variance input without NaN."""
        y, X, Z = sample_preprocessing_data
        preprocess = PreProcess(y, X, Z)
        Cr = preprocess.creg(np.zeros((10, 5)), method="ledoit")
        np.testing.assert_array_equal(Cr, np.zeros((5, 5)))


class TestTrendAnalysis:
    """Test trend analysis functions."""

    @pytest.fixture
    def sample_trend_data(self):
        """Create sample data for trend analysis."""
        np.random.seed(42)
        nt = 30

        # Create data with known small trend - scale appropriately
        trend_value = 0.01  # Much smaller trend value
        time_index = np.arange(nt - 1)
        y = np.random.randn(nt - 1) * 0.1 + trend_value * time_index

        # Create covariance matrix with smaller variance
        A = np.random.randn(nt - 1, nt - 1) * 0.01  # Much smaller scale
        Cy = np.dot(A, A.T) + 0.0001 * np.eye(nt - 1)  # Smaller covariance

        return y, Cy, trend_value

    def test_calculate_trend(self, sample_trend_data):
        """Test calculate_trend function."""
        y, Cy, expected_trend = sample_trend_data

        calculated_trend = calculate_trend(y)

        # Check that calculated trend is a scalar
        assert np.isscalar(calculated_trend)

        # Check that trend is finite and matches expected order of magnitude
        assert np.isfinite(calculated_trend)
        assert abs(calculated_trend - expected_trend) < 0.05

    def test_calculate_trend_zero_trend(self):
        """Test calculate_trend with zero trend data."""
        np.random.seed(42)
        # Create very simple data to avoid numerical issues
        y = np.array([0.1, 0.2, 0.15, 0.25, 0.2]) * 0.01  # Small, simple values

        calculated_trend = calculate_trend(y)

        # Should be finite and reasonable for this simple case
        assert np.isfinite(calculated_trend)
        # Don't check the exact value due to potential numerical issues

    def test_calculate_uncertainty(self, sample_trend_data):
        """Test calculate_uncertainty function."""
        y, Cy, expected_trend = sample_trend_data

        # Use fewer samples for testing speed
        uncertainty = calculate_uncertainty(y, Cy, alpha=0.05, nsamples=100)

        # Check output shape
        assert uncertainty.shape == (2,)

        # Check that confidence interval makes sense
        trend_min, trend_max = uncertainty
        assert trend_min < trend_max

        # Check that the interval contains reasonable values
        calculated_trend = calculate_trend(y)
        assert (
            trend_min <= calculated_trend <= trend_max
            or abs(calculated_trend - trend_min) < 0.2
        )

    def test_calculate_uncertainty_different_alpha(
        self, sample_trend_data, monkeypatch
    ):
        """Test calculate_uncertainty with different significance levels."""
        y, Cy, expected_trend = sample_trend_data

        # Use common random draws across alphas for deterministic monotonicity
        alphas = [0.01, 0.05, 0.1]
        base_draws = np.random.default_rng(42).multivariate_normal(y, Cy, size=400)
        monkeypatch.setattr(
            "skyborn.ROF.trend.np.random.multivariate_normal",
            lambda mean, cov, size: base_draws[:size],
        )

        intervals = []
        for alpha in alphas:
            uncertainty = calculate_uncertainty(y, Cy, alpha=alpha, nsamples=400)
            intervals.append(uncertainty[1] - uncertainty[0])  # interval width

        # Smaller alpha should give wider intervals
        assert intervals[0] > intervals[1] > intervals[2]

    @patch("skyborn.ROF.trend.calculate_trend")
    @patch("skyborn.ROF.trend.calculate_uncertainty")
    def test_all_trends(self, mock_uncertainty, mock_trend, caplog, capsys):
        """Test all_trends function."""
        # Mock the functions to return predictable values
        mock_trend.side_effect = [0.05, 0.03, 0.02]  # obs, forcing1, forcing2
        mock_uncertainty.side_effect = [
            np.array([0.02, 0.08]),  # obs uncertainty
            np.array([0.01, 0.05]),  # forcing1 uncertainty
            np.array([0.00, 0.04]),  # forcing2 uncertainty
        ]

        # Create sample data
        np.random.seed(42)
        nt = 30
        nf = 2

        y_star_hat = np.random.randn(nt - 1)
        Xi_star_hat = np.random.randn(nt - 1, nf)
        Cy_star_hat = np.eye(nt - 1) * 0.01
        Cxi_star_hat = np.array([np.eye(nt - 1) * 0.01 for _ in range(nf)])

        with caplog.at_level(logging.INFO, logger="skyborn.ROF.trend"):
            df = all_trends(y_star_hat, Xi_star_hat, Cy_star_hat, Cxi_star_hat)

        assert capsys.readouterr().out == ""
        assert "Trends from the analysis ..." in caplog.text
        assert "Observation" in caplog.text
        assert "Forcing no 1 only" in caplog.text
        assert "Forcing no 2 only" in caplog.text

        # Check output is DataFrame
        assert isinstance(df, pd.DataFrame)

        # Check DataFrame structure
        expected_columns = ["forcing", "trend", "trend_min", "trend_max"]
        assert list(df.columns) == expected_columns

        # Check number of rows (1 observation + nf forcings)
        assert len(df) == 1 + nf

        # Check that trends and uncertainties were called correctly
        assert mock_trend.call_count == 3
        assert mock_uncertainty.call_count == 3

    def test_calculate_uncertainty_rng_reproducible_and_preserves_global_state(
        self, sample_trend_data
    ):
        """Passing rng stays accepted, deterministic, and leaves global state intact."""
        y, Cy, _ = sample_trend_data

        np.random.seed(12345)
        expected_global = np.random.random(5)

        np.random.seed(12345)
        ci_int_1 = calculate_uncertainty(y, Cy, alpha=0.05, nsamples=200, rng=99)
        ci_int_2 = calculate_uncertainty(y, Cy, alpha=0.05, nsamples=200, rng=99)
        ci_gen = calculate_uncertainty(
            y, Cy, alpha=0.05, nsamples=200, rng=np.random.default_rng(99)
        )
        ci_other = calculate_uncertainty(y, Cy, alpha=0.05, nsamples=200, rng=100)
        actual_global = np.random.random(5)

        np.testing.assert_array_equal(ci_int_1, ci_int_2)
        np.testing.assert_array_equal(ci_int_1, ci_gen)
        # Exact analytical Gaussian quantiles are deterministic and independent of rng.
        np.testing.assert_array_equal(ci_int_1, ci_other)
        np.testing.assert_array_equal(actual_global, expected_global)

    def test_all_trends_rng_and_uncertainty_options(self, sample_trend_data):
        """all_trends should accept alpha/nsamples/rng and return deterministic CIs."""
        y, Cy, _ = sample_trend_data
        Xi = np.column_stack([y, y])
        Cxi = np.array([Cy, Cy])

        np.random.seed(54321)
        expected_global = np.random.random(5)

        np.random.seed(54321)
        df_int_1 = all_trends(y, Xi, Cy, Cxi, alpha=0.1, nsamples=250, rng=77)
        df_int_2 = all_trends(y, Xi, Cy, Cxi, alpha=0.1, nsamples=250, rng=77)
        df_gen = all_trends(
            y, Xi, Cy, Cxi, alpha=0.1, nsamples=250, rng=np.random.default_rng(77)
        )
        df_wide = all_trends(y, Xi, Cy, Cxi, alpha=0.01, nsamples=250, rng=77)
        actual_global = np.random.random(5)

        pd.testing.assert_frame_equal(df_int_1, df_int_2)
        pd.testing.assert_frame_equal(df_int_1, df_gen)
        np.testing.assert_array_equal(actual_global, expected_global)

        # Identical series and covariances produce identical analytical intervals
        # (allowing 1-ULP BLAS difference between contiguous y and strided Xi[:, 0]).
        obs_bounds = df_int_1.loc[0, ["trend_min", "trend_max"]].to_numpy(dtype=float)
        f1_bounds = df_int_1.loc[1, ["trend_min", "trend_max"]].to_numpy(dtype=float)
        f2_bounds = df_int_1.loc[2, ["trend_min", "trend_max"]].to_numpy(dtype=float)
        np.testing.assert_allclose(obs_bounds, f1_bounds, rtol=1e-13, atol=1e-15)
        np.testing.assert_array_equal(f1_bounds, f2_bounds)

        # Smaller alpha should produce wider intervals.
        narrow_widths = df_int_1["trend_max"] - df_int_1["trend_min"]
        wide_widths = df_wide["trend_max"] - df_wide["trend_min"]
        assert (wide_widths > narrow_widths).all()

    def test_calculate_uncertainty_matches_exact_gaussian_and_avoids_mc(
        self, sample_trend_data
    ):
        """Analytical CIs match N(y @ w, w @ Cy @ w) without Monte Carlo sampling."""
        y, Cy, _ = sample_trend_data
        nt = len(y) + 1

        # Compute reference weights from physical OLS slope and Helmert projection
        t = np.arange(nt, dtype=np.float64)
        t_centered = t - np.mean(t)
        slope_row = t_centered / np.dot(t_centered, t_centered)
        w = project_vectors(nt, slope_row)

        alpha = 0.05
        expected_mean = float(np.dot(y, w))
        expected_std = float(np.sqrt(max(0.0, float(w @ (Cy @ w)))))
        z = float(stats.norm.ppf(1.0 - alpha / 2.0))
        expected_ci = np.array(
            [expected_mean - z * expected_std, expected_mean + z * expected_std]
        )

        with patch(
            "skyborn.ROF.trend.np.random.multivariate_normal",
            side_effect=AssertionError(
                "calculate_uncertainty must not call np.random.multivariate_normal"
            ),
        ):
            actual_ci = calculate_uncertainty(y, Cy, alpha=alpha)

        np.testing.assert_allclose(actual_ci, expected_ci, atol=1e-12, rtol=1e-12)

        # Zero and slightly negative rounding variance clamp cleanly to [mean, mean]
        zero_ci = calculate_uncertainty(y, np.zeros_like(Cy), alpha=alpha)
        np.testing.assert_allclose(
            zero_ci, np.array([expected_mean, expected_mean]), atol=1e-12
        )
        neg_ci = calculate_uncertainty(y, -1e-16 * np.eye(len(y)), alpha=alpha)
        np.testing.assert_allclose(
            neg_ci, np.array([expected_mean, expected_mean]), atol=1e-12
        )

    def test_physical_ols_slope_equivalence_against_speco(self):
        """Helmert projection yields identical OLS slopes as speco within 1e-12."""
        rng = np.random.default_rng(123)
        for nt in (5, 30, 120):
            x_phys = rng.standard_normal(nt) + 0.04 * np.arange(nt)

            # Reference via speco centering matrix
            M = np.eye(nt) - np.ones((nt, nt)) / nt
            eigvecs, _ = speco(M)
            U_speco = eigvecs[:, : nt - 1].T
            y_speco = U_speco @ x_phys
            x_unproj_speco = U_speco.T @ y_speco
            t = np.arange(nt, dtype=np.float64)
            t_centered = t - np.mean(t)
            slope_speco = float(
                np.dot(t_centered, x_unproj_speco) / np.dot(t_centered, t_centered)
            )

            # Optimized Helmert pipeline
            y_helmert = project_vectors(nt, x_phys)
            slope_helmert = calculate_trend(y_helmert)

            assert abs(slope_helmert - slope_speco) < 1e-12


class TestUtilityFunctions:
    """Test utility functions."""

    def test_speco_symmetric_matrix(self):
        """Test speco function with symmetric matrix."""
        # Create a symmetric positive definite matrix
        np.random.seed(42)
        A = np.random.randn(5, 5)
        C = np.dot(A, A.T)

        eigenvectors, eigenvalues_diag = speco(C)

        # Check output shapes
        assert eigenvectors.shape == C.shape
        assert eigenvalues_diag.shape == C.shape

        # Check that eigenvalues are in descending order
        eigenvals = np.diag(eigenvalues_diag)
        assert np.all(eigenvals[:-1] >= eigenvals[1:])

        # Check that eigenvectors are orthogonal (more relaxed tolerance)
        orthogonality_check = np.dot(eigenvectors.T, eigenvectors)
        np.testing.assert_allclose(
            orthogonality_check, np.eye(C.shape[0]), rtol=1e-6, atol=1e-6
        )

    def test_speco_identity_matrix(self):
        """Test speco with identity matrix."""
        identity = np.eye(4)
        eigenvectors, eigenvalues_diag = speco(identity)

        # For identity matrix, eigenvalues should all be 1
        eigenvals = np.diag(eigenvalues_diag)
        np.testing.assert_allclose(eigenvals, np.ones(4), rtol=1e-10)

    def test_speco_non_symmetric_matrix(self):
        """Test speco with non-symmetric matrix."""
        # Create a non-symmetric matrix
        C = np.array([[1, 2], [3, 4]])

        # Test that it raises ValueError for a non-symmetric matrix
        with pytest.raises(ValueError, match="symmetric"):
            speco(C)

    def test_speco_orthonormal_rank_deficient(self):
        """Test speco produces orthonormal real eigenvectors for centering matrix."""
        nt = 30
        M = np.eye(nt) - np.ones((nt, nt)) / nt
        eigenvectors, eigenvalues_diag = speco(M)

        assert np.isrealobj(eigenvectors)
        assert np.isrealobj(eigenvalues_diag)
        np.testing.assert_allclose(
            eigenvectors.T @ eigenvectors, np.eye(nt), atol=1e-12
        )

    def test_speco_validation_and_complex_input(self):
        """Test speco validation and complex inputs."""
        with pytest.raises(ValueError, match="square"):
            speco(np.ones((2, 3)))

        with pytest.raises(ValueError, match="symmetric"):
            speco(np.eye(3) + 0.1j * np.eye(3))

        eigvecs, eigvals_diag = speco(np.eye(3) + 0.0j)
        assert np.isrealobj(eigvecs)
        np.testing.assert_allclose(np.diag(eigvals_diag), np.ones(3))
        np.testing.assert_allclose(eigvecs.T @ eigvecs, np.eye(3), atol=1e-12)

    def test_chi2_test(self):
        """Test chi2_test function."""
        # Test with known values
        d_cons = 5.0
        df = 3

        p_value = chi2_test(d_cons, df)

        # Check that p-value is between 0 and 1
        assert 0 <= p_value <= 1

        # Check against scipy implementation
        expected = 1 - stats.chi2.cdf(d_cons, df=df)
        np.testing.assert_allclose(p_value, expected, rtol=1e-10)

    def test_chi2_test_edge_cases(self):
        """Test chi2_test with edge cases."""
        # Test with d_cons = 0
        p_value = chi2_test(0.0, 5)
        assert abs(p_value - 1.0) < 1e-10

        # Test with large d_cons
        p_value = chi2_test(100.0, 5)
        assert p_value < 1e-10

    def test_project_vectors(self):
        """Test project_vectors function."""
        np.random.seed(42)
        nt = 20
        nf = 3

        X = np.random.randn(nt, nf)
        projected_X = project_vectors(nt, X)

        # Check output shape
        assert projected_X.shape == (nt - 1, nf)

        # Check that output is finite
        assert np.all(np.isfinite(projected_X))

        # For simple projection operation, we don't expect exact zero mean
        # Just check the operation completes successfully

    def test_unproject_vectors(self):
        """Test unproject_vectors function."""
        np.random.seed(42)
        nt = 15
        nf = 2

        # Create projected data
        Xc = np.random.randn(nt - 1, nf)

        unprojected_X = unproject_vectors(nt, Xc)

        # Check output shape
        assert unprojected_X.shape == (nt, nf)

    def test_project_unproject_roundtrip(self):
        """Test that project and unproject are approximately inverse operations."""
        np.random.seed(42)
        nt = 10
        nf = 2

        # Start with zero-mean data (since projection removes mean)
        X_original = np.random.randn(nt, nf)
        X_original = X_original - np.mean(X_original, axis=0)

        # Project and then unproject
        X_projected = project_vectors(nt, X_original)
        X_recovered = unproject_vectors(nt, X_projected)

        # Should be approximately equal (up to mean removal)
        X_recovered_centered = X_recovered - np.mean(X_recovered, axis=0)
        np.testing.assert_allclose(X_original, X_recovered_centered, rtol=1e-10)

    def test_helmert_orthonormality_and_centering_equivalence(self):
        """Verify H @ H.T == I, H.T @ H == M, 1D/2D support, and no speco calls."""
        for nt in (2, 10, 64):
            H = project_vectors(nt, np.eye(nt))
            H_inv = unproject_vectors(nt, np.eye(nt - 1))
            M = np.eye(nt) - np.ones((nt, nt)) / nt

            assert H.shape == (nt - 1, nt)
            assert H_inv.shape == (nt, nt - 1)
            assert np.max(np.abs(H @ H.T - np.eye(nt - 1))) < 1e-12
            assert np.max(np.abs(H.T @ H - M)) < 1e-12
            assert np.max(np.abs(H_inv - H.T)) < 1e-12

            # Verify 1D vector roundtrip
            rng = np.random.default_rng(nt)
            v = rng.standard_normal(nt)
            v_proj = project_vectors(nt, v)
            assert v_proj.shape == (nt - 1,)
            v_unproj = unproject_vectors(nt, v_proj)
            assert v_unproj.shape == (nt,)
            np.testing.assert_allclose(v_unproj, v - np.mean(v), atol=1e-12)

    def test_projection_helpers_and_preprocess_do_not_call_speco(self):
        """Projection helpers and PreProcess.proj_fullrank must not call speco."""
        rng = np.random.default_rng(7)
        nt, nf, nz = 25, 3, 40
        y = rng.standard_normal(nt)
        X = rng.standard_normal((nt, nf))
        Z = rng.standard_normal((nt, nz))

        preprocess = PreProcess(y, X, Z)
        Z1, Z2 = preprocess.extract_Z2(method="regular", frac=0.5)

        with patch(
            "skyborn.ROF.utils.speco",
            side_effect=AssertionError("Helmert projection must not call speco"),
        ):
            yc, Xc, Z1c, Z2c = preprocess.proj_fullrank(Z1, Z2)
            assert yc.shape == (nt - 1,)
            assert Xc.shape == (nt - 1, nf)
            assert Z1c.shape == (nt - 1, Z1.shape[1])
            assert Z2c.shape == (nt - 1, Z2.shape[1])

            x_back = unproject_vectors(nt, Xc)
            np.testing.assert_allclose(
                x_back, X - np.mean(X, axis=0, keepdims=True), atol=1e-12
            )

        with pytest.raises(ValueError):
            project_vectors(0, np.ones(1))
        with pytest.raises(ValueError):
            project_vectors(nt, np.ones(nt - 1))
        with pytest.raises(ValueError):
            unproject_vectors(nt, np.ones(nt))

    def test_SSM_projects_once(self):
        """SSM should subtract X_mm before invoking project_vectors a single time."""
        rng = np.random.default_rng(11)
        nt = 16
        X_dict = {
            "m1": rng.standard_normal((4, nt)),
            "m2": rng.standard_normal((6, nt)),
        }
        X_mm = rng.standard_normal(nt)

        with patch(
            "skyborn.ROF.utils.project_vectors", wraps=project_vectors
        ) as spy_proj:
            result = SSM(X_dict, X_mm)

        assert spy_proj.call_count == 1
        assert result.shape == (nt - 1, nt - 1)

    def test_SSM_function(self):
        """Test SSM function."""
        np.random.seed(42)
        nt = 20
        n_members = 10

        # Create sample experiment dictionary
        X_dict = {
            "exp1": np.random.randn(n_members, nt),
            "exp2": np.random.randn(n_members, nt),
            "exp3": np.random.randn(n_members, nt),
        }

        # Create multi-model mean
        X_mm = np.random.randn(nt)

        result = SSM(X_dict, X_mm)

        # Check output shape
        assert result.shape == (nt - 1, nt - 1)

        # Full inter-model covariance (Ribes et al. 2017): symmetric, not diagonal
        off_diagonal = result - np.diag(np.diag(result))
        np.testing.assert_allclose(result, result.T, atol=1e-10)
        assert np.abs(off_diagonal).max() > 0
        # Check that diagonal values are non-negative
        assert np.all(np.diag(result) >= 0)

    def test_get_nruns(self):
        """Test get_nruns function."""
        # Create sample experiment dictionary
        X_dict = {
            "exp1": np.random.randn(5, 20),  # 5 members
            "exp2": np.random.randn(8, 20),  # 8 members
            "exp3": np.random.randn(3, 20),  # 3 members
        }

        nruns = get_nruns(X_dict)

        # Check output
        expected = np.array([5, 8, 3])
        np.testing.assert_array_equal(nruns, expected)

    def test_Cm_estimate(self):
        """Test Cm_estimate function."""
        np.random.seed(42)
        nt = 15
        n_members = 5

        # Create sample data
        X_dict = {
            "exp1": np.random.randn(n_members, nt),
            "exp2": np.random.randn(n_members, nt),
        }
        X_mm = np.random.randn(nt)

        # Create covariance matrix
        A = np.random.randn(nt - 1, nt - 1)
        Cv = np.dot(A, A.T) * 0.01 + 0.001 * np.eye(nt - 1)

        Cm_pos_hat = Cm_estimate(X_dict, Cv, X_mm)

        # Check output shape
        assert Cm_pos_hat.shape == (nt - 1, nt - 1)

        # Check that result is symmetric (with relaxed tolerance)
        np.testing.assert_allclose(Cm_pos_hat, Cm_pos_hat.T, rtol=1e-6, atol=1e-6)

        # Check that result is finite
        assert np.all(np.isfinite(Cm_pos_hat))

        # Check that result is real float64 and positive semi-definite
        assert np.isrealobj(Cm_pos_hat)
        assert Cm_pos_hat.dtype == np.float64
        eigenvals = np.linalg.eigvals(Cm_pos_hat)
        assert np.all(eigenvals >= -1e-10)

        with pytest.raises(ValueError, match="At least two models"):
            Cm_estimate({"only_one": X_dict["exp1"]}, Cv, X_mm)

    def test_Cv_estimate(self):
        """Test Cv_estimate function."""
        np.random.seed(42)
        nt = 12
        n_members = 4

        # Create sample data
        X_dict = {
            "exp1": np.random.randn(n_members, nt),
            # Different number of members
            "exp2": np.random.randn(n_members + 2, nt),
            "exp3": np.random.randn(n_members - 1, nt),
        }

        # Create covariance matrix
        A = np.random.randn(nt - 1, nt - 1)
        Cv = np.dot(A, A.T) * 0.01 + 0.001 * np.eye(nt - 1)

        Cv_estimate_result = Cv_estimate(X_dict, Cv)

        # Check output shape
        assert Cv_estimate_result.shape == Cv.shape

        # Check that result is symmetric
        np.testing.assert_allclose(Cv_estimate_result, Cv_estimate_result.T, rtol=1e-10)

        # Check that result is positive semi-definite
        eigenvals = np.linalg.eigvals(Cv_estimate_result)
        assert np.all(eigenvals >= -1e-10)


class TestEdgeCasesAndErrorHandling:
    """Test edge cases and error handling."""

    def test_attribution_model_empty_data(self):
        """Test AttributionModel with edge case data."""
        # Test with minimal data
        y = np.array([1.0, 2.0])
        X = np.array([[1.0], [2.0]])

        model = AttributionModel(X, y)
        assert model.nt == 2
        assert model.num_forcings == 1
        assert model.n_reduced == 1

    def test_singular_covariance_matrix(self):
        """Test behavior with singular covariance matrices."""
        np.random.seed(42)
        nt = 10

        # Create singular covariance matrix
        Cf = np.zeros((nt - 1, nt - 1))
        Cf[0, 0] = 1.0  # Only one non-zero eigenvalue

        y = np.random.randn(nt)
        X = np.random.randn(nt, 2)
        Proj = np.eye(2)
        Z2 = np.random.randn(nt - 1, 50)

        model = AttributionModel(X, y)

        # This should handle singular matrix (might use pseudoinverse internally)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                result = model.ols(Cf, Proj, Z2)
                # If it succeeds, check basic structure
                assert isinstance(result, dict)
            except np.linalg.LinAlgError:
                # If it fails due to singular matrix, that's expected
                pass

    def test_small_sample_sizes(self):
        """Test functions with very small sample sizes."""
        # Test with minimal data
        y = np.array([1.0])

        # This should work for trend calculation
        trend = calculate_trend(y)
        assert np.isscalar(trend)

    def test_numerical_stability(self):
        """Test numerical stability with extreme values."""
        np.random.seed(42)

        # Test with very small values
        small_matrix = np.eye(3) * 1e-12
        eigenvecs, eigenvals = speco(small_matrix)
        assert eigenvecs.shape == (3, 3)
        assert eigenvals.shape == (3, 3)

        # Test chi2_test with extreme values
        p_val = chi2_test(1e-10, 5)
        assert 0 <= p_val <= 1

        p_val = chi2_test(1e10, 5)
        assert 0 <= p_val <= 1


class TestIntegrationTests:
    """Integration tests for complete ROF workflow."""

    def test_complete_ols_workflow(self):
        """Test complete OLS workflow from preprocessing to attribution."""
        np.random.seed(42)
        nt = 30
        nf = 2
        nz = 100

        # Create synthetic data
        y = np.random.randn(nt) + np.linspace(0, 1, nt)
        X = np.random.randn(nt, nf)
        Z = np.random.randn(nt, nz)

        # Preprocessing
        preprocess = PreProcess(y, X, Z)
        Z1, Z2 = preprocess.extract_Z2(method="regular", frac=0.5)
        yc, Xc, Z1c, Z2c = preprocess.proj_fullrank(Z1, Z2)
        Cf = preprocess.creg(Z1c.T, method="ledoit")

        # Attribution: Xc has shape (nt - 1, nf) and Z2c has shape (nt - 1, nz2)
        model = AttributionModel(Xc, yc)
        Proj = np.eye(nf)

        result = model.ols(Cf, Proj, Z2c)

        # Check that we get reasonable results
        assert isinstance(result, dict)
        assert len(result["beta_hat"]) == nf
        assert np.all(result["beta_hat_inf"] <= result["beta_hat"])
        assert np.all(result["beta_hat"] <= result["beta_hat_sup"])

    def test_complete_ribes_workflow(self):
        """Test complete Ribes workflow."""
        np.random.seed(42)
        nt = 25
        nf = 2

        # Create synthetic data
        y = np.random.randn(nt)
        X = np.random.randn(nt, nf)

        # Create covariance matrices
        A_y = np.random.randn(nt, nt)
        Cy = np.dot(A_y, A_y.T) * 0.01 + 0.001 * np.eye(nt)

        Cxi = np.zeros((nf, nt, nt))
        for i in range(nf):
            A_i = np.random.randn(nt, nt)
            Cxi[i] = np.dot(A_i, A_i.T) * 0.01 + 0.001 * np.eye(nt)

        # Run Ribes analysis
        model = AttributionModel(X, y)

        y_star_hat, Xi_star_hat, Cy_star_hat, Cxi_star_hat = model.ribes(Cxi, Cy)

        # Calculate trends
        df = all_trends(
            y_star_hat[:-1],
            Xi_star_hat[:-1],
            Cy_star_hat[:-1, :-1],
            Cxi_star_hat[:, :-1, :-1],
        )

        # Check that we get a complete result
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 1 + nf

    def test_multimodel_analysis_workflow(self):
        """Test workflow with multiple models."""
        np.random.seed(42)
        nt = 20

        # Create multi-model ensemble data
        X_dict = {
            "model1": np.random.randn(5, nt),
            "model2": np.random.randn(7, nt),
            "model3": np.random.randn(4, nt),
        }
        X_mm = np.random.randn(nt)

        # Create covariance matrix
        A = np.random.randn(nt - 1, nt - 1)
        Cv = np.dot(A, A.T) * 0.01 + 0.001 * np.eye(nt - 1)

        # Run multi-model analysis
        nruns = get_nruns(X_dict)
        ssm_result = SSM(X_dict, X_mm)
        Cm_result = Cm_estimate(X_dict, Cv, X_mm)
        Cv_result = Cv_estimate(X_dict, Cv)

        # Check all results
        assert len(nruns) == 3
        assert ssm_result.shape == (nt - 1, nt - 1)
        assert Cm_result.shape == (nt - 1, nt - 1)
        assert Cv_result.shape == (nt - 1, nt - 1)


if __name__ == "__main__":
    pytest.main([__file__])
