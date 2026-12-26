"""Unit tests for base64 image normalization, transcoding, caching, and corruption handling."""
import base64
import io
import logging
from unittest.mock import patch

import pytest
from PIL import Image

import provider.features as features
from provider.features import (
    IMAGE_LIMIT,
    clear_image_normalize_cache,
    normalize_image_data_url,
    prepare_request,
)


def _encode_image(img: Image.Image, fmt: str, **save_kwargs) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt, **save_kwargs)
    return buf.getvalue()


def _make_data_url(raw: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


def _decode_data_url(url: str) -> tuple[str, bytes]:
    assert url.startswith("data:")
    header, payload = url.split(",", 1)
    assert header.endswith(";base64")
    assert "\n" not in payload and "\r" not in payload and " " not in payload
    mime = header[5:-7]
    return mime, base64.b64decode(payload, validate=True)


@pytest.fixture(autouse=True)
def _reset_image_cache():
    clear_image_normalize_cache()
    yield
    clear_image_normalize_cache()


def test_supported_formats_passthrough_without_reencode():
    png_raw = _encode_image(Image.new("RGBA", (6, 6), (10, 20, 30, 128)), "PNG")
    jpg_raw = _encode_image(Image.new("RGB", (6, 6), (200, 100, 50)), "JPEG", quality=85)
    gif_raw = _encode_image(Image.new("RGB", (6, 6), (0, 128, 255)), "GIF")

    assert normalize_image_data_url(_make_data_url(png_raw, "image/png")) == _make_data_url(png_raw, "image/png")
    assert normalize_image_data_url(_make_data_url(jpg_raw, "image/jpeg")) == _make_data_url(jpg_raw, "image/jpeg")
    assert normalize_image_data_url(_make_data_url(gif_raw, "image/gif")) == _make_data_url(gif_raw, "image/gif")


def test_mime_mismatch_fixed_without_reencoding():
    jpg_raw = _encode_image(Image.new("RGB", (4, 4), (12, 34, 56)), "JPEG")
    png_raw = _encode_image(Image.new("RGB", (4, 4), (78, 90, 12)), "PNG")

    # image/jpg -> image/jpeg
    mime_jpg, out_jpg = _decode_data_url(normalize_image_data_url(_make_data_url(jpg_raw, "image/jpg")))
    assert mime_jpg == "image/jpeg"
    assert out_jpg == jpg_raw

    # PNG bytes mislabeled as image/webp -> image/png without re-encoding
    mime_png, out_png = _decode_data_url(normalize_image_data_url(_make_data_url(png_raw, "image/webp")))
    assert mime_png == "image/png"
    assert out_png == png_raw


def test_base64_cleaning_whitespace_urlsafe_padding_and_params():
    # Choose image bytes whose standard base64 contains '+', '/', and '=' padding
    raw = None
    for seed in range(256):
        candidate = _encode_image(Image.new("RGB", (5, 5), (seed, (seed * 7) % 256, (seed * 13) % 256)), "PNG")
        b64 = base64.b64encode(candidate).decode("ascii")
        if "+" in b64 and "/" in b64 and b64.endswith("="):
            raw = candidate
            break
    assert raw is not None

    urlsafe_no_pad = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    # Inject CRLF, LF, tabs, spaces
    messy_chunks = [urlsafe_no_pad[i : i + 17] for i in range(0, len(urlsafe_no_pad), 17)]
    messy_payload = " \r\n\t".join(messy_chunks) + "\r\n  "
    messy_url = f"DATA:image/png;charset=utf-8;BASE64,{messy_payload}"

    result = normalize_image_data_url(messy_url)
    assert result == _make_data_url(raw, "image/png")


def test_webp_rgba_and_rgb_and_animated_transcode_to_png():
    # 1) WebP RGBA with real transparency
    rgba_img = Image.new("RGBA", (8, 8), (40, 80, 120, 100))
    rgba_webp = _encode_image(rgba_img, "WEBP", lossless=True)
    mime, out_bytes = _decode_data_url(normalize_image_data_url(_make_data_url(rgba_webp, "image/webp")))
    assert mime == "image/png"
    with Image.open(io.BytesIO(out_bytes)) as decoded:
        assert decoded.format == "PNG"
        assert decoded.mode == "RGBA"
        assert decoded.size == (8, 8)
        assert decoded.getpixel((0, 0))[3] == 100

    # 2) WebP RGB
    rgb_img = Image.new("RGB", (8, 8), (10, 200, 30))
    rgb_webp = _encode_image(rgb_img, "WEBP", lossless=True)
    mime2, out_bytes2 = _decode_data_url(normalize_image_data_url(_make_data_url(rgb_webp, "image/webp")))
    assert mime2 == "image/png"
    with Image.open(io.BytesIO(out_bytes2)) as decoded2:
        assert decoded2.format == "PNG"
        assert decoded2.mode == "RGB"
        assert decoded2.getpixel((0, 0)) == (10, 200, 30)

    # 3) WebP bytes mislabeled as image/png still get transcoded to real PNG
    mime3, out_bytes3 = _decode_data_url(normalize_image_data_url(_make_data_url(rgb_webp, "image/png")))
    assert mime3 == "image/png"
    assert out_bytes3 == out_bytes2

    # 4) Animated WebP -> first frame PNG
    f1 = Image.new("RGBA", (6, 6), (255, 0, 0, 255))
    f2 = Image.new("RGBA", (6, 6), (0, 255, 0, 255))
    anim_buf = io.BytesIO()
    f1.save(anim_buf, format="WEBP", save_all=True, append_images=[f2], duration=80, loop=0)
    mime4, out_bytes4 = _decode_data_url(normalize_image_data_url(_make_data_url(anim_buf.getvalue(), "image/webp")))
    assert mime4 == "image/png"
    with Image.open(io.BytesIO(out_bytes4)) as decoded4:
        assert decoded4.format == "PNG"
        assert decoded4.size == (6, 6)


def test_bmp_tiff_cmyk_ico_and_palette_transcode():
    bmp_raw = _encode_image(Image.new("RGB", (6, 6), (11, 22, 33)), "BMP")
    tiff_cmyk_raw = _encode_image(Image.new("CMYK", (6, 6), (10, 20, 30, 40)), "TIFF")
    ico_raw = _encode_image(Image.new("RGBA", (16, 16), (99, 88, 77, 150)), "ICO")

    for raw, declared in [
        (bmp_raw, "image/bmp"),
        (tiff_cmyk_raw, "image/tiff"),
        (ico_raw, "image/x-icon"),
    ]:
        mime, out_bytes = _decode_data_url(normalize_image_data_url(_make_data_url(raw, declared)))
        assert mime == "image/png"
        with Image.open(io.BytesIO(out_bytes)) as img:
            assert img.format == "PNG"


def test_large_opaque_transcode_falls_back_to_deterministic_jpeg(monkeypatch):
    # Create a noisy image where PNG is larger than JPEG q=92
    img = Image.effect_noise((96, 96), 40).convert("RGB")
    bmp_raw = _encode_image(img, "BMP")
    url = _make_data_url(bmp_raw, "image/bmp")

    # Lower the 4 MiB threshold to force JPEG fallback in a fast unit test
    monkeypatch.setattr(features, "PNG_TRANSCODE_JPEG_THRESHOLD", 100)
    out1 = normalize_image_data_url(url)
    clear_image_normalize_cache()
    out2 = normalize_image_data_url(url)

    assert out1 == out2
    mime, out_bytes = _decode_data_url(out1)
    assert mime == "image/jpeg"
    with Image.open(io.BytesIO(out_bytes)) as decoded:
        assert decoded.format == "JPEG"
        assert decoded.mode == "RGB"


def test_transcode_over_image_limit_flattens_rgba_to_white_jpeg(monkeypatch):
    # Semi-transparent noisy RGBA image whose PNG exceeds mocked IMAGE_LIMIT but JPEG fits
    noise = Image.effect_noise((128, 128), 60).convert("L")
    alpha = Image.new("L", (128, 128), 128)
    rgba = Image.merge("RGBA", (noise, noise, noise, alpha))
    webp_raw = _encode_image(rgba, "WEBP", quality=75)
    png_size = len(_encode_image(rgba, "PNG"))

    # Pick a limit strictly between JPEG size and PNG size (and above raw webp size)
    bg = Image.new("RGB", rgba.size, (255, 255, 255))
    bg.paste(rgba, mask=rgba.getchannel("A"))
    jpeg_size = len(_encode_image(bg, "JPEG", quality=92))
    assert len(webp_raw) < jpeg_size < png_size

    monkeypatch.setattr(features, "IMAGE_LIMIT", (jpeg_size + png_size) // 2)
    out = normalize_image_data_url(_make_data_url(webp_raw, "image/webp"))
    mime, out_bytes = _decode_data_url(out)
    assert mime == "image/jpeg"
    assert len(out_bytes) < features.IMAGE_LIMIT


def test_prefix_cache_determinism_and_lru_hit_and_eviction():
    webp_raw = _encode_image(Image.new("RGBA", (12, 12), (55, 66, 77, 180)), "WEBP", lossless=True)
    url = _make_data_url(webp_raw, "image/webp")

    first = normalize_image_data_url(url)
    # Second call should hit cache without calling Pillow Image.open
    with patch("provider.features.Image.open", side_effect=AssertionError("should have hit cache")):
        second = normalize_image_data_url(url)
    assert first == second

    # Even after clearing cache, transcoding is 100% byte-identical
    clear_image_normalize_cache()
    third = normalize_image_data_url(url)
    assert third == first

    # Verify bounded LRU eviction
    for i in range(features._IMAGE_CACHE_MAX_ENTRIES + 8):
        raw_i = _encode_image(Image.new("RGB", (2, 2), (i % 256, (i * 3) % 256, 0)), "PNG")
        normalize_image_data_url(_make_data_url(raw_i, "image/png"))
    assert len(features._IMAGE_NORMALIZE_CACHE) <= features._IMAGE_CACHE_MAX_ENTRIES


@pytest.mark.parametrize(
    "bad_url",
    [
        "data:image/png;base64",  # missing comma
        "data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg'/>",  # non-base64
        "data:image/png;base64,",  # empty payload
        "data:image/png;base64,not!!valid**base64",  # invalid chars
        "data:image/png;base64,abcde",  # impossible base64 length (5 % 4 == 1)
        "data:text/plain;base64," + base64.b64encode(b"hello world").decode("ascii"),
        "data:image/svg+xml;base64," + base64.b64encode(b"<svg><rect width='10' height='10'/></svg>").decode("ascii"),
    ],
)
def test_corrupt_and_unsupported_urls_current_vs_history(bad_url, caplog):
    with pytest.raises(ValueError):
        normalize_image_data_url(bad_url, is_history=False)

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="provider.features"):
        result = normalize_image_data_url(bad_url, is_history=True)
    assert result is None
    assert any("omitting invalid historical image" in rec.getMessage() for rec in caplog.records)
    # Never log raw base64 payload
    if "," in bad_url and len(bad_url.split(",", 1)[1]) >= 8:
        payload = bad_url.split(",", 1)[1]
        assert all(payload not in rec.getMessage() for rec in caplog.records)


def test_truncated_and_crc_corrupt_images_rejected():
    img = Image.new("RGB", (16, 16), (12, 34, 56))
    png_full = _encode_image(img, "PNG")
    jpg_full = _encode_image(img, "JPEG")
    gif_full = _encode_image(img, "GIF")
    webp_full = _encode_image(img, "WEBP")

    corrupt_png_crc = bytearray(png_full)
    corrupt_png_crc[-15] ^= 0xFF

    bad_cases = [
        _make_data_url(png_full[: int(len(png_full) * 0.85)], "image/png"),
        _make_data_url(bytes(corrupt_png_crc), "image/png"),
        _make_data_url(jpg_full[: int(len(jpg_full) * 0.85)], "image/jpeg"),
        _make_data_url(gif_full[: int(len(gif_full) * 0.85)], "image/gif"),
        _make_data_url(webp_full[: int(len(webp_full) * 0.85)], "image/webp"),
    ]
    for bad in bad_cases:
        with pytest.raises(ValueError, match="unsupported or corrupt image data"):
            normalize_image_data_url(bad, is_history=False)
        assert normalize_image_data_url(bad, is_history=True) is None


def test_over_20mib_limit_rejected():
    oversized_b64 = "A" * (IMAGE_LIMIT * 4 // 3 + 16)
    oversized_url = f"data:image/png;base64,{oversized_b64}"
    with pytest.raises(ValueError, match="20 MiB"):
        normalize_image_data_url(oversized_url, is_history=False)
    assert normalize_image_data_url(oversized_url, is_history=True) is None


def test_http_urls_passthrough_untouched():
    http_url = "https://example.com/assets/diagram.webp?v=1"
    assert normalize_image_data_url(http_url, is_history=False) == http_url
    assert normalize_image_data_url(http_url, is_history=True) == http_url

    msgs = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Earlier"},
                {"type": "image_url", "image_url": {"url": "http://example.com/old.webp"}},
            ],
        },
        {"role": "assistant", "content": "Noted."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Now"},
                {"type": "image_url", "image_url": {"url": http_url}},
            ],
        },
    ]
    prepared, opts = prepare_request(msgs, "deepseek-pro", None, {}, "chat")
    assert opts["imageUrls"] == [http_url]
    assert opts["imageUrl"] == http_url
    assert prepared[0]["content"][1]["image_url"]["url"] == "http://example.com/old.webp"


def test_prepare_request_history_corrupt_degrades_and_webp_transcodes(caplog):
    webp_raw = _encode_image(Image.new("RGBA", (8, 8), (1, 2, 3, 200)), "WEBP", lossless=True)
    webp_url = _make_data_url(webp_raw, "image/webp")
    corrupt_b64 = base64.b64encode(b"NOT_A_REAL_IMAGE_PAYLOAD_SECRET").decode("ascii")
    corrupt_url = f"data:image/png;base64,{corrupt_b64}"

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Historical broken image"},
                {"type": "image_url", "image_url": {"url": corrupt_url}},
            ],
        },
        {"role": "assistant", "content": "Okay"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Historical webp screenshot"},
                {"type": "image_url", "image_url": {"url": webp_url}},
            ],
        },
        {"role": "assistant", "content": "Got it"},
        {"role": "user", "content": "Continue task"},
    ]

    with caplog.at_level(logging.WARNING, logger="provider.features"):
        prepared, opts = prepare_request(messages, "deepseek-pro", None, {}, "chat")

    # msg[0]: corrupt image degraded to deterministic placeholder text (no image_url part left)
    assert isinstance(prepared[0]["content"], str)
    assert "Historical broken image" in prepared[0]["content"]
    assert "[historical image omitted: unsupported or corrupt image data]" in prepared[0]["content"]
    assert all(corrupt_b64 not in rec.getMessage() for rec in caplog.records)

    # msg[2]: historical webp transcoded to valid PNG and kept
    assert isinstance(prepared[2]["content"], list)
    assert prepared[2]["content"][0] == {"type": "text", "text": "Historical webp screenshot"}
    hist_img_url = prepared[2]["content"][1]["image_url"]["url"]
    mime, decoded_bytes = _decode_data_url(hist_img_url)
    assert mime == "image/png"
    with Image.open(io.BytesIO(decoded_bytes)) as img:
        assert img.format == "PNG"

    # Re-running on a later turn yields byte-identical historical content (Prefix Cache)
    prepared_next, _ = prepare_request(
        messages + [{"role": "assistant", "content": "Done"}, {"role": "user", "content": "Next"}],
        "deepseek-pro",
        None,
        {},
        "chat",
    )
    assert prepared_next[0] == prepared[0]
    assert prepared_next[2] == prepared[2]
    assert "chatGroupId" in opts  # msg[2] has a valid kept image


def test_prepare_request_only_dropped_historical_image_does_not_count_as_image():
    corrupt_url = "data:image/svg+xml;base64," + base64.b64encode(b"<svg/>").decode("ascii")
    messages = [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": corrupt_url}}]},
        {"role": "assistant", "content": "Ok"},
        {"role": "user", "content": "Hello"},
    ]
    prepared, opts = prepare_request(messages, "deepseek-pro", None, {}, "chat")
    assert prepared[0]["content"] == "[historical image omitted: unsupported or corrupt image data]"
    assert "chatGroupId" not in opts
    assert opts["imageUrls"] == []


def test_prepare_request_current_turn_corrupt_raises_value_error():
    corrupt_url = "data:image/png;base64," + base64.b64encode(b"garbage").decode("ascii")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Check this"},
                {"type": "image_url", "image_url": {"url": corrupt_url}},
            ],
        }
    ]
    with pytest.raises(ValueError, match="unsupported or corrupt image data"):
        prepare_request(messages, "deepseek-pro", None, {}, "chat")


def test_prepare_request_current_turn_empty_text_with_valid_webp():
    webp_raw = _encode_image(Image.new("RGB", (4, 4), (100, 150, 200)), "WEBP")
    webp_url = _make_data_url(webp_raw, "image/webp")
    messages = [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": webp_url}}]},
    ]
    prepared, opts = prepare_request(messages, "deepseek-pro", None, {}, "chat")
    assert prepared[0]["content"].startswith("请分析所附内容。")
    assert len(opts["imageUrls"]) == 1
    assert opts["imageUrl"] == opts["imageUrls"][0]
    mime, _ = _decode_data_url(opts["imageUrl"])
    assert mime == "image/png"


def test_prepare_request_anthropic_base64_webp_block_transcoded():
    webp_raw = _encode_image(Image.new("RGB", (4, 4), (1, 2, 3)), "WEBP")
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/webp",
                        "data": base64.b64encode(webp_raw).decode("ascii"),
                    },
                },
                {"type": "text", "text": "Describe"},
            ],
        }
    ]
    _, opts = prepare_request(messages, "deepseek-pro", None, {}, "anthropic")
    assert len(opts["imageUrls"]) == 1
    mime, _ = _decode_data_url(opts["imageUrls"][0])
    assert mime == "image/png"


def test_split_cache_handles_400_images_without_lru_thrashing():
    """380 张直通 PNG + 20 张转码 WebP（远超原 64 上限）：二刷 100% 命中缓存，零 Pillow / 零 base64 解码。"""
    png_urls = []
    for i in range(380):
        raw = _encode_image(Image.new("RGB", (2, 2), (i % 256, i // 256, (i * 11) % 256)), "PNG")
        png_urls.append(_make_data_url(raw, "image/png"))

    webp_urls = []
    for i in range(20):
        raw = _encode_image(Image.new("RGB", (4, 4), ((i * 13) % 256, (i * 7) % 256, 200)), "WEBP", lossless=True)
        webp_urls.append(_make_data_url(raw, "image/webp"))

    # Turn 1: populate split caches
    out_pngs = [normalize_image_data_url(u) for u in png_urls]
    out_webps = [normalize_image_data_url(u) for u in webp_urls]
    assert out_pngs == png_urls
    # 合法直通 PNG 不占转码结果缓存，只进轻量直通表；20 张 WebP 进转码结果表
    assert len(features._IMAGE_PASSTHROUGH_CACHE) == 380
    assert len(features._IMAGE_NORMALIZE_CACHE) == 20
    assert len(features._IMAGE_URL_ALIAS_CACHE) == 20

    # Turn 2: 全部 400 张图均从 fast-path 命中，不触碰 Pillow 也不触碰 base64.b64decode
    with (
        patch("provider.features.Image.open", side_effect=AssertionError("should have hit split cache")),
        patch("provider.features.base64.b64decode", side_effect=AssertionError("should have skipped b64decode")),
    ):
        assert [normalize_image_data_url(u) for u in png_urls] == out_pngs
        assert [normalize_image_data_url(u) for u in webp_urls] == out_webps

    # 同一 PNG 字节带错误 MIME / 换行时命中 _IMAGE_RAW_PASSTHROUGH_MIME，仍跳过 Pillow
    mislabeled = png_urls[0].replace("data:image/png;base64,", "data:image/webp;base64,\n")
    with patch("provider.features.Image.open", side_effect=AssertionError("should have hit raw passthrough mime cache")):
        assert normalize_image_data_url(mislabeled) == png_urls[0]


def test_split_cache_bounded_eviction_for_both_tiers(monkeypatch):
    monkeypatch.setattr(features, "_IMAGE_PASSTHROUGH_MAX_ENTRIES", 5)
    monkeypatch.setattr(features, "_IMAGE_CACHE_MAX_ENTRIES", 4)

    for i in range(10):
        raw_png = _encode_image(Image.new("RGB", (2, 2), (i, 0, 0)), "PNG")
        normalize_image_data_url(_make_data_url(raw_png, "image/png"))
    assert len(features._IMAGE_PASSTHROUGH_CACHE) == 5
    assert len(features._IMAGE_RAW_PASSTHROUGH_MIME) == 5
    assert len(features._IMAGE_NORMALIZE_CACHE) == 0

    for i in range(8):
        raw_webp = _encode_image(Image.new("RGB", (4, 4), (0, i * 20, 0)), "WEBP", lossless=True)
        normalize_image_data_url(_make_data_url(raw_webp, "image/webp"))
    assert len(features._IMAGE_NORMALIZE_CACHE) == 4
    assert len(features._IMAGE_URL_ALIAS_CACHE) <= 5
