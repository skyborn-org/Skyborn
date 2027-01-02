from functools import lru_cache
import logging

import numpy as np
import pandas as pd
from scipy import stats

from .utils import project_vectors

logger = logging.getLogger(__name__)

__all__ = ["calculate_trend", "calculate_uncertainty", "all_trends"]


@lru_cache(maxsize=64)
def _trend_weights(nt: int) -> np.ndarray:
    """Precompute linear weights mapping projected series (nt - 1,) to OLS trend."""
    t = np.arange(nt, dtype=np.float64)
    t_centered = t - np.mean(t)
    slope_row = t_centered / np.dot(t_centered, t_centered)
    weights = project_vectors(nt, slope_row)
    weights.setflags(write=False)
    return weights


@lru_cache(maxsize=64)
def _normal_quantile(alpha: float) -> float:
    """Compute two-sided standard normal critical value for significance level alpha."""
    return float(stats.norm.ppf(1.0 - alpha / 2.0))


def calculate_trend(y: np.ndarray) -> float:
    """
    Calculate the trend by unprojecting a vector to the nt subspace and the using OLS estimation
    :param y: numpy.ndarray
        nt -1 array used to calculate the trend
    :return:
    beta_hat: float
        value of the scaling factor of the OLS adjustment
    """
    nt = len(y) + 1
    w = _trend_weights(nt)
    return float(np.dot(y, w))  # only return the trend


def calculate_uncertainty(
    y: np.ndarray,
    Cy: np.ndarray,
    alpha: float = 0.05,
    nsamples: int = 4000,
    rng: (
        int
        | np.random.Generator
        | np.random.BitGenerator
        | np.random.SeedSequence
        | None
    ) = None,
) -> np.ndarray:
    """
    Calculate trend uncertainty by generating multiple series and the calculating the confidence interval
    :param y: numpy.ndarray
        nt -1 array used to calculate the trend
    :param Cy: numpy.ndarray
        nt -1 x nt -1 covariance matrix from the y vector
    :param alpha: float
        significance level
    :param nsamples: int
        number of repetitions
    :param rng: int, numpy.random.Generator, numpy.random.BitGenerator, numpy.random.SeedSequence, or None, optional
        random number generator or seed for reproducible sampling. When None,
        uses the global numpy.random state for backwards compatibility.
    :return:
    np.array([trend_min, trend_max]): np.ndarray
        array with the minimum and maximum values from the confidence interval
    """
    w = _trend_weights(len(y) + 1)
    mean = float(np.dot(y, w))
    var = max(0.0, float(w @ (Cy @ w)))
    half_width = _normal_quantile(float(alpha)) * float(np.sqrt(var))
    return np.array([mean - half_width, mean + half_width], dtype=np.float64)


def all_trends(
    y_star_hat: np.ndarray,
    Xi_star_hat: np.ndarray,
    Cy_star_hat: np.ndarray,
    Cxi_star_hat: np.ndarray,
    alpha: float = 0.05,
    nsamples: int = 4000,
    rng: (
        int
        | np.random.Generator
        | np.random.BitGenerator
        | np.random.SeedSequence
        | None
    ) = None,
) -> pd.DataFrame:
    """
    Calculate all trends (observations and each individual forcing) and save it to a csv file
    :param y_star_hat: np.ndarray
        vector of observations
    :param Xi_star_hat: np.ndarray
        nt -1 x nf matrix of forcings where nt is the number of time steps and nf is the number of forcings
    :param Cy_star_hat: np.ndarray
        nt -1 x nt -1 covariance matrix for the observations
    :param Cxi_star_hat: np.ndarray
        nf x nt -1 x nt -1 covariance matrix for each individual forcing
    :param alpha: float, optional
        significance level forwarded to calculate_uncertainty
    :param nsamples: int, optional
        number of Monte Carlo repetitions forwarded to calculate_uncertainty
    :param rng: int, numpy.random.Generator, numpy.random.BitGenerator, numpy.random.SeedSequence, or None, optional
        random number generator or seed shared across observation and forcing
        uncertainty draws. When None, uses the global numpy.random state.
    :return:
    df: pandas.DataFrame
        dataframe with the trend for the observations and each of the forcings
    """
    generator = None if rng is None else np.random.default_rng(rng)
    trends_list: list[list[str | float]] = []

    trend = calculate_trend(y_star_hat)
    confidence_interval = calculate_uncertainty(
        y_star_hat, Cy_star_hat, alpha=alpha, nsamples=nsamples, rng=generator
    )

    trends_list.append(
        ["Observation", trend, confidence_interval[0], confidence_interval[1]]
    )

    logger.info("-" * 60)
    logger.info("Trends from the analysis ...")
    logger.info(
        "%30s: %.3f (%.3f, %.3f)",
        "Observation",
        trend,
        confidence_interval[0],
        confidence_interval[1],
    )

    nf = Xi_star_hat.shape[1]
    for i in range(nf):
        trend = calculate_trend(Xi_star_hat[:, i])
        confidence_interval = calculate_uncertainty(
            Xi_star_hat[:, i],
            Cxi_star_hat[i],
            alpha=alpha,
            nsamples=nsamples,
            rng=generator,
        )
        logger.info(
            "%30s: %.3f (%.3f, %.3f)",
            f"Forcing no {i + 1} only",
            trend,
            confidence_interval[0],
            confidence_interval[1],
        )

        trends_list.append(
            [
                "Forcing no %d only" % (i + 1),
                trend,
                confidence_interval[0],
                confidence_interval[1],
            ]
        )

    # save data as csv
    df = pd.DataFrame(
        trends_list, columns=["forcing", "trend", "trend_min", "trend_max"]
    )
    # df.to_csv('trends.csv', index=False)

    return df
