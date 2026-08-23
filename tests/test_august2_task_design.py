"""Tests for the August 2 task design: target, loss and feature set.

Every test here exists because a specific way of getting this wrong was either
found by measurement during the design, or would silently produce a plausible
but incorrect four-day run. The comments say which.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from src.common.data.features import compute_features_and_target, FEATURE_NAMES
from src.common.data.feature_sets import (
    CROSS_SECTIONAL_FEATURE_NAMES,
    LEVEL_FEATURE_NAMES,
    SHAPE_FEATURE_NAMES,
    ThreePartFeatureSet,
    ZScoreFeatureSet,
)
from src.common.data.targets import AbsoluteVolatilityTarget, LogRatioTarget
from src.common.data.task_design import AUGUST_1, AUGUST_2, get_task_design
from src.common.training.losses import (
    MAELoss,
    MSELogLoss,
    QLIKELogRatioLoss,
    qlike_from_levels,
)

H = 5


def _ohlcv(n_days: int = 900, seed: int = 0) -> pd.DataFrame:
    """A synthetic but well-formed OHLCV frame with a business-day index."""
    rng = np.random.default_rng(seed)
    r = rng.standard_normal(n_days) * 0.015
    close = 100.0 * np.exp(np.cumsum(r))
    spread = np.abs(rng.standard_normal(n_days)) * 0.01 + 0.002
    return pd.DataFrame(
        {
            "open": close * (1.0 - spread / 2),
            "high": close * (1.0 + spread),
            "low": close * (1.0 - spread),
            "close": close,
            "volume": rng.integers(1_000_000, 9_000_000, n_days).astype(float),
        },
        index=pd.bdate_range("2014-01-01", periods=n_days),
    )


def _log_return(ohlcv: pd.DataFrame) -> pd.Series:
    return np.log(ohlcv["close"] / ohlcv["close"].shift(1))


# ---------------------------------------------------------------------------
# 1. The August 1 path must not move. This is the registered protocol.
# ---------------------------------------------------------------------------


def test_august1_design_reproduces_the_registered_builder_exactly():
    """The refactor must be a no-op for the registered experiment.

    If this fails, the August 1 run that is currently on the cluster and the
    code in the repository no longer describe the same experiment.
    """
    ohlcv = _ohlcv()
    original = compute_features_and_target(ohlcv)
    rebuilt = AUGUST_1.build_panel({"AAA": ohlcv})["AAA"]

    assert list(rebuilt.columns) == list(original.columns)
    pd.testing.assert_frame_equal(rebuilt, original, check_exact=True)


def test_august1_feature_names_are_unchanged_and_in_order():
    """The feature cube is stacked in this order and every tier's first weight
    matrix is indexed by it. Reordering silently permutes the inputs."""
    assert AUGUST_1.feature_names == FEATURE_NAMES == SHAPE_FEATURE_NAMES
    assert AUGUST_1.in_dim == 6


def test_august1_needs_no_head_change():
    assert AUGUST_1.requires_real_valued_head is False


# ---------------------------------------------------------------------------
# 2. Target algebra and the information set.
# ---------------------------------------------------------------------------


def test_log_ratio_target_recovers_the_absolute_level_exactly():
    """RV_fwd = RV_trail * exp(y). This is the answer to "the prediction is
    useless": the deliverable is still an absolute volatility forecast."""
    ohlcv = _ohlcv()
    frame = LogRatioTarget(H).build(_log_return(ohlcv)).dropna()

    recovered = LogRatioTarget.recover_level(
        frame["target"].to_numpy(), frame["trailing_rv"].to_numpy()
    )
    forward = np.sqrt(
        (_log_return(ohlcv) ** 2).shift(-1).rolling(H).sum().shift(-(H - 1))
    ).loc[frame.index]

    assert np.allclose(recovered, forward.to_numpy(), rtol=0, atol=1e-12)


def test_log_ratio_target_forward_component_matches_august1_target():
    """Both designs forecast the same physical quantity. Only the framing
    differs. If these diverge, the two experiments are not measuring the same
    thing and the descriptive side-by-side is invalid."""
    ohlcv = _ohlcv()
    lr = _log_return(ohlcv)

    august1 = AbsoluteVolatilityTarget(H).build(lr)["target"]
    august2 = LogRatioTarget(H).build(lr)
    implied_forward = august2["trailing_rv"] * np.exp(august2["target"])

    both = august1.notna() & implied_forward.notna()
    assert both.sum() > 500
    assert np.allclose(
        august1[both].to_numpy(), implied_forward[both].to_numpy(), atol=1e-12
    )


def test_log_ratio_label_does_not_see_beyond_the_target_window():
    """Perturbation proof of the information set.

    y(t) may depend only on returns in [t-H+1, t+H]. Perturbing a return at
    t+H+1 must leave y(t) bit-identical. A shift-by-one error in either
    component would break this and would otherwise be invisible.
    """
    ohlcv = _ohlcv()
    lr = _log_return(ohlcv)
    origin = 500

    base = LogRatioTarget(H).build(lr)["target"]

    perturbed_returns = lr.copy()
    perturbed_returns.iloc[origin + H + 1] += 5.0
    perturbed = LogRatioTarget(H).build(perturbed_returns)["target"]

    assert base.iloc[origin] == perturbed.iloc[origin]
    # and the origin that legitimately covers the perturbed day must change,
    # otherwise the test would also pass on a target that ignores its inputs
    assert base.iloc[origin + 1] != perturbed.iloc[origin + 1]


def test_log_ratio_trailing_component_is_observable_at_the_origin():
    """The trailing side must not reach past t. Perturbing t+1 must leave
    RV_trail(t) unchanged."""
    ohlcv = _ohlcv()
    lr = _log_return(ohlcv)
    origin = 400

    base = LogRatioTarget(H).build(lr)["trailing_rv"]
    perturbed_returns = lr.copy()
    perturbed_returns.iloc[origin + 1] += 3.0
    perturbed = LogRatioTarget(H).build(perturbed_returns)["trailing_rv"]

    assert base.iloc[origin] == perturbed.iloc[origin]


def test_log_ratio_label_is_negative_about_half_the_time():
    """The reason the Softplus head has to go.

    Roughly half of all labels are negative. A strictly positive head cannot
    represent any of them, so it could never predict falling volatility.
    """
    ohlcv = _ohlcv(n_days=4000)
    y = LogRatioTarget(H).build(_log_return(ohlcv))["target"].dropna()

    negative_share = float((y < 0).mean())
    assert 0.4 < negative_share < 0.6, negative_share
    assert AUGUST_2.requires_real_valued_head is True


def test_degenerate_trailing_window_produces_no_label():
    """A stock whose closes do not move gives RV_trail = 0 and an undefined
    ratio. It must become NaN and be dropped, never floored into a fabricated
    label."""
    flat = pd.Series(np.zeros(60), index=pd.bdate_range("2020-01-01", periods=60))
    frame = LogRatioTarget(H).build(flat)
    assert frame["target"].isna().all()
    assert frame["trailing_rv"].isna().all()


# ---------------------------------------------------------------------------
# 3. The loss. Every one of these caught a real failure mode during design.
# ---------------------------------------------------------------------------


def test_qlike_closed_form_equals_variance_space_qlike():
    """The whole numerical argument rests on RV_trail cancelling exactly.

    If this fails, the loss being optimised is not QLIKE and the primary metric
    in the pre-registration is not what is being minimised.
    """
    g = torch.Generator().manual_seed(7)
    trail = torch.rand(500, generator=g, dtype=torch.float64) * 0.05 + 0.005
    y = torch.randn(500, generator=g, dtype=torch.float64) * 0.4
    y_hat = torch.randn(500, generator=g, dtype=torch.float64) * 0.4

    literal = qlike_from_levels(trail * torch.exp(y_hat), trail * torch.exp(y))
    closed = QLIKELogRatioLoss(clamp=0.0)

    assert torch.allclose(literal.mean(), closed(y_hat, y), atol=1e-12)
    assert torch.allclose(literal, closed.validation_error(y_hat, y), atol=1e-12)


def test_qlike_minimiser_is_the_conditional_mean_of_variance():
    """QLIKE must be mean-seeking, not median-seeking.

    This is the property MAE lacked and the reason the registered design
    collapsed to a pooled forecast. On a right-skewed variance distribution the
    mean and the median are far apart, so a median-seeking loss would land
    unmistakably on the wrong one.
    """
    g = torch.Generator().manual_seed(11)
    variance = torch.distributions.LogNormal(0.0, 0.6).sample(
        (200_000,)
    ) ** 2

    grid = torch.linspace(0.3, 4.0, 2000, dtype=torch.float64)
    v = variance.to(torch.float64)
    curve = torch.stack([(v / c - torch.log(v / c) - 1.0).mean() for c in grid])
    argmin = grid[curve.argmin()].item()

    mean_variance = v.mean().item()
    median_variance = v.median().item()

    assert abs(argmin - mean_variance) / mean_variance < 0.02
    assert abs(argmin - median_variance) / median_variance > 0.5


def test_qlike_gradient_is_finite_and_correctly_signed_over_the_label_range():
    """The three floor schemes that fail, measured.

    Real labels live in roughly [-3, 3]. Across a range five times wider the
    gradient must stay finite and must point the right way: when the forecast
    is too low the loss must decrease as the forecast rises.
    """
    loss = QLIKELogRatioLoss()
    for residual in [-15.0, -3.0, -0.5, 0.0, 0.5, 3.0, 15.0]:
        y_hat = torch.zeros(1, requires_grad=True)
        y = torch.full((1,), residual)
        loss(y_hat, y).backward()
        g = y_hat.grad.item()

        assert np.isfinite(g)
        if residual > 0:  # forecast too low, must be pushed up
            assert g < 0, (residual, g)
        elif residual < 0:  # forecast too high, must be pushed down
            assert g > 0, (residual, g)


def test_qlike_does_not_nan_or_invert_at_the_overflow_boundary():
    """exp overflows float32 near d = 88. Without a guard the loss NaNs and a
    job dies four days into a run. With the wrong guard the gradient sign
    INVERTS and the run looks healthy while training backwards.

    The sign assertion here is the important half. A guard that clamps only the
    exponential and leaves the linear term unclamped produces a finite, plausible
    gradient of the wrong sign, which no finiteness check would ever catch. It
    was found by measuring the sign, so it is the sign that is asserted.
    """
    for residual in (60.0, -60.0):  # d = +/-120, far past float32 overflow
        loss = QLIKELogRatioLoss()
        y_hat = torch.zeros(1, dtype=torch.float32, requires_grad=True)
        y = torch.full((1,), residual, dtype=torch.float32)

        value = loss(y_hat, y)
        value.backward()
        g = y_hat.grad.item()

        assert torch.isfinite(value), residual
        assert np.isfinite(g), residual
        assert loss.clamp_binds == 1, "a bound overflow guard must be reported"

        # Saturation may flatten the gradient to zero, but it must never point
        # the wrong way. Wrong-way is worse than dead, because it trains.
        if residual > 0:  # forecast far too low
            assert g <= 0.0, f"gradient inverted at d=+120: {g}"
        else:  # forecast far too high
            assert g >= 0.0, f"gradient inverted at d=-120: {g}"


def test_qlike_clamp_does_not_bind_on_realistic_residuals():
    """The guard must be a backstop, not part of normal operation. If it binds
    on ordinary data the bound is wrong and the loss is being distorted."""
    loss = QLIKELogRatioLoss()
    g = torch.Generator().manual_seed(3)
    y = torch.randn(10_000, generator=g) * 0.5
    y_hat = torch.randn(10_000, generator=g) * 0.5

    loss(y_hat, y)
    assert loss.clamp_binds == 0


def test_mae_loss_is_identical_to_the_hardcoded_august1_expressions():
    """Routing August 1 through a strategy object must change no number.

    Compared against the exact expressions currently inline in the four
    trainers: F.l1_loss for training, (pred - y).abs() for validation.
    """
    g = torch.Generator().manual_seed(5)
    pred = torch.randn(326, generator=g)
    target = torch.randn(326, generator=g)

    mae = MAELoss()
    assert torch.equal(mae(pred, target), torch.nn.functional.l1_loss(pred, target))
    assert torch.equal(mae.validation_error(pred, target), (pred - target).abs())


def test_mse_log_is_squared_error_on_the_same_residual():
    g = torch.Generator().manual_seed(9)
    pred = torch.randn(100, generator=g)
    target = torch.randn(100, generator=g)
    assert torch.allclose(MSELogLoss()(pred, target), ((pred - target) ** 2).mean())


def test_every_loss_reduces_to_a_scalar_and_validation_is_elementwise():
    """Shape contract. Early stopping concatenates validation errors across
    days before reducing, so the per-element shape must be preserved."""
    pred = torch.randn(326)
    target = torch.randn(326)
    for loss in (MAELoss(), QLIKELogRatioLoss(), MSELogLoss()):
        assert loss(pred, target).shape == ()
        assert loss.validation_error(pred, target).shape == (326,)


# ---------------------------------------------------------------------------
# 4. The feature set. The arm-1 collapse must not be able to recur silently.
# ---------------------------------------------------------------------------


def _panel(n_tickers: int = 12) -> dict[str, pd.DataFrame]:
    return {f"T{i:02d}": _ohlcv(seed=i) for i in range(n_tickers)}


def test_three_part_feature_set_has_ten_features_in_a_fixed_order():
    fs = ThreePartFeatureSet()
    assert fs.feature_names == (
        SHAPE_FEATURE_NAMES + LEVEL_FEATURE_NAMES + CROSS_SECTIONAL_FEATURE_NAMES
    )
    assert AUGUST_2.in_dim == 10
    # the shape block must keep its August 1 indices so the two designs differ
    # by addition only, never by permutation
    assert fs.feature_names[:6] == SHAPE_FEATURE_NAMES


def _ohlcv_with_volatility(scale: float, n_days: int = 900, seed: int = 0):
    """A stock with a deliberately fixed volatility scale."""
    rng = np.random.default_rng(seed)
    r = rng.standard_normal(n_days) * scale
    close = 100.0 * np.exp(np.cumsum(r))
    spread = np.abs(rng.standard_normal(n_days)) * 0.01 + 0.002
    return pd.DataFrame(
        {
            "open": close * (1.0 - spread / 2),
            "high": close * (1.0 + spread),
            "low": close * (1.0 - spread),
            "close": close,
            "volume": rng.integers(1_000_000, 9_000_000, n_days).astype(float),
        },
        index=pd.bdate_range("2014-01-01", periods=n_days),
    )


def test_level_features_separate_a_quiet_stock_from_a_wild_one():
    """The August 1 failure, made impossible to reproduce silently.

    This is the single most important test in the file, so it is written to
    fail if the level features are ever normalised per stock.

    A per-stock z-score rescales every stock to its own history, so a
    persistently quiet stock and a persistently wild stock come out
    indistinguishable. Measuring the spread across stocks on one day does NOT
    detect that, because z-scores still differ from each other day to day. The
    property that actually matters is whether the feature carries the stock's
    LEVEL: averaged over time, a stock with five times the volatility of another
    must present systematically larger level features.

    The z-scored shape features are asserted NOT to have that property, as the
    contrast that makes the test meaningful.
    """
    quiet = _ohlcv_with_volatility(0.004, seed=1)
    wild = _ohlcv_with_volatility(0.020, seed=2)
    built = AUGUST_2.build_panel({"QUIET": quiet, "WILD": wild})

    for column in LEVEL_FEATURE_NAMES:
        quiet_mean = built["QUIET"][column].mean()
        wild_mean = built["WILD"][column].mean()
        # log scale, so a 5x volatility ratio is a gap of about log(5) = 1.6
        assert wild_mean - quiet_mean > 1.0, (
            column, quiet_mean, wild_mean,
            "level features have lost the between-stock level; a per-stock "
            "normalisation has been reintroduced",
        )

    # contrast: the z-scored shape features carry no such separation, which is
    # exactly why the level block had to be added
    for column in ("rolling_hist_vol_20d", "garman_klass_vol"):
        gap = abs(built["WILD"][column].mean() - built["QUIET"][column].mean())
        assert gap < 0.5, (column, gap)

    # and the cross-sectional rank must order them the right way round
    xs = CROSS_SECTIONAL_FEATURE_NAMES[0]
    assert built["WILD"][xs].mean() > built["QUIET"][xs].mean()


def test_cross_sectional_rank_is_a_proper_rank_within_each_day():
    """Ranks must be a permutation over the stocks present on that day, in
    (0, 1], and must actually order by trailing volatility."""
    built = AUGUST_2.build_panel(_panel())
    xs = CROSS_SECTIONAL_FEATURE_NAMES[0]
    day = sorted(set.intersection(*(set(df.index) for df in built.values())))[-50]

    ranks = {t: df.loc[day, xs] for t, df in built.items()}
    levels = {t: df.loc[day, LEVEL_FEATURE_NAMES[0]] for t, df in built.items()}

    assert all(0.0 < r <= 1.0 for r in ranks.values())
    by_rank = [t for t, _ in sorted(ranks.items(), key=lambda kv: kv[1])]
    by_level = [t for t, _ in sorted(levels.items(), key=lambda kv: kv[1])]
    assert by_rank == by_level


def test_cross_sectional_rank_uses_only_day_t_information():
    """Leak check on the one feature that looks across stocks.

    Perturbing a stock's price AFTER day t must not change any stock's rank on
    day t. If the rank were computed from a window that reached forward, or
    after an uneven NaN drop, this would fail.
    """
    universe = _panel(n_tickers=8)
    xs = CROSS_SECTIONAL_FEATURE_NAMES[0]

    before = AUGUST_2.build_panel(universe)
    day = sorted(set.intersection(*(set(df.index) for df in before.values())))[-200]

    perturbed = {t: df.copy() for t, df in universe.items()}
    victim = "T03"
    future = perturbed[victim].index > day
    for column in ("open", "high", "low", "close"):
        perturbed[victim].loc[future, column] *= 1.5

    after = AUGUST_2.build_panel(perturbed)

    for ticker in universe:
        assert before[ticker].loc[day, xs] == after[ticker].loc[day, xs], ticker


def test_level_features_use_only_past_and_present_returns():
    """Same perturbation proof for the three level features."""
    ohlcv = _ohlcv()
    fs = ThreePartFeatureSet()
    base = fs.build_per_ticker(ohlcv)

    perturbed_ohlcv = ohlcv.copy()
    cut = 600
    perturbed_ohlcv.iloc[cut + 1 :, :] *= 1.5
    perturbed = fs.build_per_ticker(perturbed_ohlcv)

    for column in LEVEL_FEATURE_NAMES:
        assert base[column].iloc[cut] == perturbed[column].iloc[cut], column


def test_panel_build_emits_features_target_and_carried_columns():
    built = AUGUST_2.build_panel(_panel(4))
    for frame in built.values():
        for column in AUGUST_2.feature_names:
            assert column in frame.columns
        assert "target" in frame.columns
        assert "trailing_rv" in frame.columns
        assert not frame.isna().any().any()

    assert AUGUST_2.carried_columns == ("trailing_rv",)
    assert AUGUST_1.carried_columns == ()


# ---------------------------------------------------------------------------
# 5. Selection. A typo must not silently run a different experiment.
# ---------------------------------------------------------------------------


def test_missing_task_design_defaults_to_the_registered_experiment():
    assert get_task_design(None) is AUGUST_1
    assert get_task_design("august1") is AUGUST_1
    assert get_task_design("AUGUST_2".lower().replace("_", "")) is AUGUST_2


def test_unknown_task_design_is_an_error_not_a_fallback():
    with pytest.raises(ValueError, match="unknown task_design"):
        get_task_design("august3")
