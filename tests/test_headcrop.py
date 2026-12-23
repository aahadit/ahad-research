import numpy as np

from btgate.data import preprocess as v1
from btgate.data.headcrop import head_mask, preprocess


def _tight_head_with_bright_tumor(n=300):
    """Head fills the frame, brain is dark grey, tumor is near white: version 1's failure case."""
    yy, xx = np.mgrid[:n, :n]
    img = np.full((n, n), 55.0) + 8 * np.sin(xx / 12) * np.cos(yy / 15)
    img[((yy - 200) / 50) ** 2 + ((xx - 210) / 55) ** 2 < 1] = 245
    return img.astype(np.uint8)


def _head(n=300, bg=0, inside=120, r=80):
    yy, xx = np.mgrid[:n, :n]
    return np.where((yy - 150) ** 2 + ((xx - 140) / 0.8) ** 2 < r ** 2, inside + 20 * np.sin(yy / 9), bg).astype(np.uint8)


def test_bright_tumor_does_not_replace_the_head():
    g = _tight_head_with_bright_tumor()
    assert v1.crop_info(g)["crop_area_share"] < 0.25            # documents the bug
    out, _, info = preprocess(g, 128)
    assert info["crop_area_share"] > 0.95
    assert np.median(out) > 5                                    # brain not blackened


def test_small_head_is_cropped_on_black_and_on_grey_background():
    for bg in (0, 22):
        out, _, info = preprocess(_head(bg=bg), 128)
        assert info["crop_area_share"] < 0.45, bg
        assert out.shape == (128, 128)


def test_corner_text_is_ignored():
    g = _head()
    g[5:15, 280:290] = 255
    assert not head_mask(g)[:20, 270:].any()


def test_framing_and_brightness_do_not_matter():
    a = _head()
    x = preprocess(a, 128)[0].astype(float)
    y = preprocess(np.pad(a, ((40, 10), (5, 90))), 128)[0].astype(float)
    z = preprocess((a * 0.6).astype(np.uint8), 128)[0].astype(float)
    assert np.abs(x - y).mean() < 5 and np.abs(x - z).mean() < 5


def test_blank_image_does_not_crash():
    assert preprocess(np.zeros((50, 70), np.uint8), 64)[0].shape == (64, 64)
