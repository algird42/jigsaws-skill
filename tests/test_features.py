import numpy as np
import pytest

from jigsaws.features import FS, extract_features, remove_jumps


def make_trial(n=600, speed=0.02):
    """Left tool moves at constant speed along x; right tool moves sinusoidally."""
    t = np.arange(n) / FS
    x = np.zeros((n, 76))
    x[:, 38] = speed * t
    x[:, 50] = speed
    x[:, 57] = 0.01 * np.sin(2 * np.pi * 0.5 * t)
    x[:, 69] = 0.01 * np.pi * np.cos(2 * np.pi * 0.5 * t)
    x[:, 56] = 0.3
    return x


def test_known_motion():
    f = extract_features(make_trial())
    assert f["duration"] == pytest.approx(20.0)
    assert f["left_speed_mean"] == pytest.approx(0.02, rel=1e-6)
    assert f["left_path_length"] == pytest.approx(0.4, rel=1e-6)
    assert f["left_idle_fraction"] == 0
    assert f["left_grip_mean"] == pytest.approx(0.3)
    assert 0 < f["right_idle_fraction"] < 0.3


def test_frozen_padding_is_ignored():
    x = make_trial()
    padded = np.vstack([np.repeat(x[:1], 50, axis=0), x, np.repeat(x[-1:], 200, axis=0)])
    a, b = extract_features(x), extract_features(padded)
    assert a == pytest.approx(b)


def test_position_jump_is_removed_but_fast_motion_is_kept():
    x = make_trial()
    pos, vel = x[:, 38:41], x[:, 50:53]
    jumped = pos.copy()
    jumped[300:] += 0.02  # 0.6 m/s implied, 0.02 m/s recorded
    moved = np.abs(remove_jumps(jumped, vel) - pos).max()
    assert moved <= 0.02 / FS + 1e-12  # at most the one dropped frame step
    fast = pos * 12  # 0.24 m/s, consistent with the recorded velocity
    assert remove_jumps(fast, vel * 12) == pytest.approx(fast)
