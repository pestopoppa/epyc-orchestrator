"""MM-5: VL image normalisation + vision token estimate."""

import base64
import io

from PIL import Image

from src.vision.analyzers.vl_describe import encode_image_for_vl, vision_token_estimate


def _img(tmp_path, w, h, name="a.png"):
    p = tmp_path / name
    Image.new("RGB", (w, h), (10, 120, 200)).save(p)
    return p


def _decode(b64):
    return Image.open(io.BytesIO(base64.b64decode(b64))).size


def test_resize_4000x3000(tmp_path):
    b64, mime, (w, h) = encode_image_for_vl(_img(tmp_path, 4000, 3000), 200000)
    assert w * h <= 200000 and w % 28 == 0 and h % 28 == 0
    assert mime == "image/png"


def test_none_returns_raw(tmp_path):
    p = _img(tmp_path, 4000, 3000)
    b64, _, size = encode_image_for_vl(p, None)
    assert base64.b64decode(b64) == p.read_bytes()
    assert size == (4000, 3000)


def test_decoded_dims_match(tmp_path):
    b64, _, size = encode_image_for_vl(_img(tmp_path, 4000, 3000), 200000)
    assert _decode(b64) == size


def test_extreme_aspect(tmp_path):
    for w, h in ((4000, 100), (100, 4000)):
        b64, _, (nw, nh) = encode_image_for_vl(_img(tmp_path, w, h, f"{w}.png"), 784)
        assert nw > 0 and nh > 0 and nw % 28 == 0 and nh % 28 == 0
        assert nw * nh <= 784
        assert _decode(b64) == (nw, nh)


def test_token_estimate():
    assert vision_token_estimate(896, 896) == 1024
