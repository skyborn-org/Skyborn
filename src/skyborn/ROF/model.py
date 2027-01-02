"""
This script is designed to support optimal fingerprinting attribution analysis by providing essential data processing and analysis functions.

Qianye Su
suqianye2000@gmail.com

Reference
 - ROF:
     https://github.com/pinplex/PyDnA
     https://github.com/rafaelcabreu/attribution, by Rafael Abreu
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import scipy.linalg as linalg
import scipy.stats as stats

from .utils import chi2_test

logger = logging.getLogger(__name__)

__all__ = [
    "AttributionModel",
    "Chi2HypothesisTest",
    "OLSResult",
    "RibesHypothesisTests",
    "RibesResult",
]


class OLSResult(dict[str, np.ndarray]):
    """Dictionary-compatible OLS attribution result with consistency diagnostics.

    Preserves the ``{"beta_hat", "beta_hat_inf", "beta_hat_sup"}`` keys while
    exposing Allen & Tett (1999) consistency test metadata as attributes.
    """

    consistency_test: str
    consistency_pvalue: float
    consistency_statistic: float

    def __init__(
        self,
        *,
        beta_hat: np.ndarray,
        beta_hat_inf: np.ndarray,
        beta_hat_sup: np.ndarray,
        consistency_test: str,
        consistency_pvalue: float,
        consistency_statistic: float,
    ) -> None:
        super().__init__(
            beta_hat=beta_hat,
            beta_hat_inf=beta_hat_inf,
            beta_hat_sup=beta_hat_sup,
        )
        self.consistency_test = consistency_test
        self.consistency_pvalue = float(consistency_pvalue)
        self.consistency_statistic = float(consistency_statistic)

    def copy(self) -> OLSResult:
        """Return a shallow copy preserving consistency test attributes."""
        return OLSResult(
            beta_hat=self["beta_hat"],
            beta_hat_inf=self["beta_hat_inf"],
            beta_hat_sup=self["beta_hat_sup"],
            consistency_test=self.consistency_test,
            consistency_pvalue=self.consistency_pvalue,
            consistency_statistic=self.consistency_statistic,
        )


@dataclass(frozen=True)
class Chi2HypothesisTest:
    """Chi-square hypothesis test diagnostic from Ribes et al. (2017)."""

    name: str
    statistic: float
    pvalue: float
    maximum_likelihood: float
    df: int


@dataclass(frozen=True)
class RibesHypothesisTests:
    """Structured chi-square hypothesis test results from ``AttributionModel.ribes()``."""

    internal_variability: Chi2HypothesisTest
    all_forcings: Chi2HypothesisTest
    individual_forcings: tuple[Chi2HypothesisTest, ...]


class RibesResult(tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]):
    """Tuple-compatible Ribes attribution result with hypothesis test diagnostics.

    Unpacks into ``(y_star_hat, Xi_star_hat, Cy_star_hat, Cxi_star_hat)`` while
    exposing structured chi-square test results via ``hypothesis_tests``.
    """

    hypothesis_tests: RibesHypothesisTests

    def __new__(
        cls,
        y_star_hat: np.ndarray,
        Xi_star_hat: np.ndarray,
        Cy_star_hat: np.ndarray,
        Cxi_star_hat: np.ndarray,
        *,
        hypothesis_tests: RibesHypothesisTests,
    ) -> RibesResult:
        instance = super().__new__(
            cls, (y_star_hat, Xi_star_hat, Cy_star_hat, Cxi_star_hat)
        )
        instance.hypothesis_tests = hypothesis_tests
        return instance

    @property
    def y_star_hat(self) -> np.ndarray:
        return self[0]

    @property
    def Xi_star_hat(self) -> np.ndarray:
        return self[1]

    @property
    def Cy_star_hat(self) -> np.ndarray:
        return self[2]

    @property
    def Cxi_star_hat(self) -> np.ndarray:
        return self[3]


_FactorizedMatrix = tuple[Literal["cholesky", "lu"], tuple[np.ndarray, Any]]


def _is_symmetric(matrix: np.ndarray) -> bool:
    """Return True if a 2D matrix is symmetric within tight floating-point tolerance."""
    if np.array_equal(matrix, matrix.T):
        return True
    max_diff = float(np.max(np.abs(matrix - matrix.T)))
    max_val = float(np.max(np.abs(matrix)))
    return max_diff <= 1e-14 + 1e-12 * max_val


def _factor_covariance(
    matrix: np.ndarray, *, symmetric: bool | None = None
) -> _FactorizedMatrix:
    """Factor a covariance matrix using Cholesky when symmetric PD, else LU.

    Raises ``np.linalg.LinAlgError`` if the matrix is singular.
    """
    is_sym = _is_symmetric(matrix) if symmetric is None else symmetric
    if is_sym:
        try:
            cho = linalg.cho_factor(
                matrix, lower=True, overwrite_a=False, check_finite=True
            )
            return ("cholesky", cho)
        except linalg.LinAlgError:
            pass

    lu, piv = linalg.lu_factor(matrix, overwrite_a=False, check_finite=True)
    if np.any(np.diag(lu) == 0.0):
        raise np.linalg.LinAlgError("Singular matrix")
    return ("lu", (lu, piv))


def _solve_factored(
    factored: _FactorizedMatrix, rhs: np.ndarray, *, trans: Literal[0, 1, 2] = 0
) -> np.ndarray:
    """Solve ``A x = rhs`` (or ``A^T x = rhs`` when ``trans=1``) using a precomputed factorization."""
    method, factor = factored
    if method == "cholesky":
        return np.asarray(
            linalg.cho_solve(factor, rhs, overwrite_b=False, check_finite=False)
        )
    return np.asarray(
        linalg.lu_solve(factor, rhs, trans=trans, overwrite_b=False, check_finite=False)
    )


def _woodbury_posterior_cov(
    cov: np.ndarray,
    total_factored: _FactorizedMatrix,
    *,
    symmetric: bool | None = None,
) -> np.ndarray:
    """Compute ``cov - cov @ C_tot^-1 @ cov`` from a shared factorization of ``C_tot``."""
    method, factor = total_factored
    if method == "cholesky":
        is_sym = _is_symmetric(cov) if symmetric is None else symmetric
        if is_sym:
            chol_lower = factor[0]
            z = linalg.solve_triangular(
                chol_lower, cov, lower=True, overwrite_b=False, check_finite=False
            )
            return np.asarray(cov - z.T @ z)
    return np.asarray(cov - cov @ _solve_factored(total_factored, cov))


def _quadratic_form(
    vec: np.ndarray, cov: np.ndarray, *, symmetric: bool | None = None
) -> float:
    """Compute ``vec^T @ cov^-1 @ vec`` via Cholesky triangular solve or LU fallback."""
    method, factor = _factor_covariance(cov, symmetric=symmetric)
    if method == "cholesky":
        chol_lower = factor[0]
        z = linalg.solve_triangular(
            chol_lower, vec, lower=True, overwrite_b=False, check_finite=False
        )
        return float(np.dot(z, z))
    solved = linalg.lu_solve(factor, vec, overwrite_b=False, check_finite=False)
    return float(np.dot(vec, solved))


class AttributionModel:
    """
    A class for attribution models. The OLS implementation is heavily based on Aurelien Ribes (CNRM-GAME) scilab code
    (see more in 'preprocess.py'). Also, Aurelien Ribes model proposed in 2017 is implemented following the reference:
        Ribes, Aurelien, et al. (2017) A new statistical approach to climate change detection and attribution.
        Climate Dynamics.

    :attribute X: numpy.ndarray
        Array of size nt x nf, where nf is the number of forcings, with the model output as a timeseries
    :attribute y: numpy.ndarray
        Array of size nt with observations as a timeseries

    :method ols(self, Cf, Proj, Z2, cons_test='AT99'):
        Ordinary Least Square (OLS) estimation of beta from the linear model y = beta * X + epsilon
    """

    def __init__(self, X: np.ndarray, y: np.ndarray):
        """
        :param X: numpy.ndarray
            Array of size nt x nf, where nf is the number of forcings, with the model output as a timeseries
        :param y: numpy.ndarray
            Array of size nt with observations as a timeseries
        """
        self.y = y
        self.X = X
        self.nt = y.shape[0]  # Number of time steps
        # 1 stands for the number of spatial patterns (dealing only with timeseries)
        self.n_reduced = self.nt - 1  # Number of reduced dimensions
        self.num_forcings = X.shape[1]  # Number of forcing factors

    def ols(
        self,
        Cf: np.ndarray,
        Proj: np.ndarray,
        Z2: np.ndarray,
        cons_test: Literal["AT99"] = "AT99",
        confidence: float = 0.90,
    ) -> OLSResult:
        """
        Ordinary Least Square (OLS) estimation of beta from the linear model y = beta * X + epsilon as discussed in the
        following reference:
            Allen, Myles R., and Simon FB Tett (1999) Checking for model consistency in optimal fingerprinting.
            Climate Dynamics.
        :param Cf: numpy.ndarray
            Covariance matrix. Be sure that Cf is invertible to use this model (look at PreProcess class)
        :param Proj: numpy.ndarray
            Array of zeros and ones, indicating which forcings in each simulation
        :param Z2: numpy.ndarray
            Array of size (nz1 x p) of control simulation used to compute consistency test
        :param cons_test: str
            Which consistency test to be used
            - 'AT99' the formula provided by Allen & Tett (1999) (default)
        :param confidence: float
            Two-sided confidence level in (0, 1) (default 0.90 for 5-95% interval)
        :return:
        Beta_hat: OLSResult
            Dictionary subclass with estimation of beta_hat and the upper and lower confidence intervals,
            plus ``consistency_test``, ``consistency_pvalue``, and ``consistency_statistic`` attributes.
        """
        if cons_test != "AT99":
            raise ValueError(
                f"Unsupported consistency test: {cons_test!r}. Expected 'AT99'."
            )
        if not 0.0 < confidence < 1.0:
            raise ValueError(f"confidence must be between 0 and 1, got {confidence!r}.")

        # Solve Cf * W = X and _Ft * Ft^T = X^T * Cf^-1 without explicit inverses
        cf_sym = _is_symmetric(Cf)
        cf_factor = _factor_covariance(Cf, symmetric=cf_sym)
        W = _solve_factored(cf_factor, self.X)
        _Ft = self.X.T @ W
        W_t = W if cf_sym else _solve_factored(cf_factor, self.X, trans=1)
        ft_factor = _factor_covariance(_Ft)
        Ft = _solve_factored(ft_factor, W_t.T).T

        _y = self.y.reshape((self.nt, 1))
        beta_hat = np.linalg.multi_dot([_y.T, Ft, Proj.T])

        # 1-D confidence interval without materializing dense (nt, nt) Var_valid
        nz2 = Z2.shape[1]
        proj_ft_z2 = (Proj @ Ft.T) @ Z2
        Var_beta_hat = (proj_ft_z2 @ proj_ft_z2.T) / nz2

        q = 0.5 + confidence / 2.0
        t_crit = stats.t.ppf(q, df=nz2)
        half_width = t_crit * np.sqrt(np.diag(Var_beta_hat).T)
        beta_hat_inf = beta_hat - half_width
        beta_hat_sup = beta_hat + half_width

        # consistency check
        proj_factor = _factor_covariance(Proj)
        epsilon = _y - self.X @ _solve_factored(proj_factor, beta_hat.T)

        # AT99 formula provided by Allen & Tett (1999) via thin SVD of Z2
        U, s, _ = np.linalg.svd(Z2, full_matrices=False)
        if s.size == 0 or s[0] == 0.0:
            quad = 0.0
        else:
            keep = (s * s) > 1e-15 * (s[0] * s[0])
            scaled = (U[:, keep].T @ epsilon[:, 0]) / s[keep]
            quad = nz2 * float(np.dot(scaled, scaled))

        dof = self.n_reduced - self.num_forcings
        d_cons = quad / dof
        consistency_statistic = float(d_cons)
        rien = stats.f.cdf(d_cons, dfn=dof, dfd=nz2)
        pv_cons = float(np.squeeze(1 - rien))

        logger.info("Consistency test: %s p-value: %.5f", cons_test, pv_cons)

        return OLSResult(
            beta_hat=beta_hat[0],
            beta_hat_inf=beta_hat_inf[0],
            beta_hat_sup=beta_hat_sup[0],
            consistency_test=cons_test,
            consistency_pvalue=pv_cons,
            consistency_statistic=consistency_statistic,
        )

    def ribes(self, Cxi: np.ndarray, Cy: np.ndarray) -> RibesResult:
        """
        Aurelien Ribes model proposed in 2017 is implemented following the reference:
        Ribes, Aurelien, et al. (2017) A new statistical approach to climate change detection and attribution.
        Climate Dynamics. It considers the following set of equations:

            Y_star = sum(X_star_i) for i from 1 to nf where nf is the number of forcings
            Y = Y_star + epsilon_y
            Xi = X_star_i + epsilon_xi

        Where epislon_y ~ N(0, Cy) and epislon_xi ~ N(0, Cxi)

        :param Cxi: numpy.ndarray
            Covariance matrix for each of the forcings Xi. Should be a 3D array (nt, nt, nf)
        :param Cy: numpy.ndarray
            Covariance matrix for the observations.
        :return:
        RibesResult
            4-tuple subclass ``(y_star_hat, Xi_star_hat, Cy_star_hat, Cxi_star_hat)`` with
            structured chi-square diagnostics on ``hypothesis_tests``.
        """
        X = self.X.sum(axis=1)
        Cx = Cxi.sum(axis=0)
        C_tot = Cy + Cx

        cy_sym = _is_symmetric(Cy)
        cxi_sym = [_is_symmetric(Cxi[i]) for i in range(Cxi.shape[0])]
        c_tot_sym = True if (cy_sym and all(cxi_sym)) else None

        c_tot_factor = _factor_covariance(C_tot, symmetric=c_tot_sym)
        diff = self.y - X
        w = _solve_factored(c_tot_factor, diff)

        # Estimate the true state of variables (y) and (Xi) y_star and X_star_i using the MLE y_star_hat and
        # Xi_star_hat, respectively
        y_star_hat = self.y - Cy @ w
        Xi_star_hat = self.X + (Cxi @ w).T

        # calculates variance for Y_star_hat using Woodbury identity: Cy - Cy (Cy + Cx)^-1 Cy
        Cy_star_hat = _woodbury_posterior_cov(Cy, c_tot_factor, symmetric=cy_sym)

        # calculates variance for Xi_star_hat using Woodbury identity: Cxi[i] - Cxi[i] (Cy + Cx)^-1 Cxi[i]
        Cxi_star_hat = np.zeros_like(Cxi, dtype=float)
        for i in range(Cxi.shape[0]):
            Cxi_star_hat[i] = _woodbury_posterior_cov(
                Cxi[i], c_tot_factor, symmetric=cxi_sym[i]
            )

        # hypothesis test: compare with chi-square distribution
        logger.info("#" * 60)
        logger.info(
            "Hypothesis testing p-value for Chi-2 distribution and Maximum Likelihood ..."
        )

        # (internal variability only)
        d_cons = _quadratic_form(self.y, Cy, symmetric=cy_sym)
        internal_test = Chi2HypothesisTest(
            name="Internal variability only",
            statistic=d_cons,
            pvalue=float(chi2_test(d_cons, self.nt)),
            maximum_likelihood=float(np.exp(d_cons / -2.0)),
            df=self.nt,
        )
        logger.info(
            "%30s: %.7f (%.7f)",
            internal_test.name,
            internal_test.pvalue,
            internal_test.maximum_likelihood,
        )

        # (all forcings)
        d_cons = float(np.dot(diff, w))
        all_forcings_test = Chi2HypothesisTest(
            name="All forcings",
            statistic=d_cons,
            pvalue=float(chi2_test(d_cons, self.nt)),
            maximum_likelihood=float(np.exp(d_cons / -2.0)),
            df=self.nt,
        )
        logger.info(
            "%30s: %.7f (%.7f)",
            all_forcings_test.name,
            all_forcings_test.pvalue,
            all_forcings_test.maximum_likelihood,
        )

        # (individual forcings)
        individual_tests: list[Chi2HypothesisTest] = []
        for i in range(self.X.shape[1]):
            cov_i_sym = True if (cy_sym and cxi_sym[i]) else None
            d_cons = _quadratic_form(
                self.y - self.X[:, i], Cy + Cxi[i], symmetric=cov_i_sym
            )
            forcing_test = Chi2HypothesisTest(
                name=f"Forcing no {i + 1} only",
                statistic=d_cons,
                pvalue=float(chi2_test(d_cons, self.nt)),
                maximum_likelihood=float(np.exp(d_cons / -2.0)),
                df=self.nt,
            )
            individual_tests.append(forcing_test)
            logger.info(
                "%30s: %.7f (%.7f)",
                forcing_test.name,
                forcing_test.pvalue,
                forcing_test.maximum_likelihood,
            )

        hypothesis_tests = RibesHypothesisTests(
            internal_variability=internal_test,
            all_forcings=all_forcings_test,
            individual_forcings=tuple(individual_tests),
        )

        return RibesResult(
            y_star_hat,
            Xi_star_hat,
            Cy_star_hat,
            Cxi_star_hat,
            hypothesis_tests=hypothesis_tests,
        )


if __name__ == "__main__":
    pass
