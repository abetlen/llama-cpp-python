import hashlib
import io
import sys
from unittest.mock import Mock

import pytest
from PIL import Image

from llama_cpp.llama_chat_format import Llava15ChatHandler, MTMDChatHandler


@pytest.fixture(params=[Llava15ChatHandler, MTMDChatHandler])
def handler(request):
    handler = object.__new__(request.param)
    handler._mtmd_cpp = Mock()
    handler.mtmd_ctx = object()
    handler.verbose = True
    return handler


def test_webp_fallback_preserves_pixels_and_bitmap_id(handler):
    image = Image.frombytes("RGBA", (2, 1), b"\x12\x34\x56\x80\xfe\xdc\xba\xff")
    encoded = io.BytesIO()
    image.save(encoded, format="WEBP", lossless=True)
    data = encoded.getvalue()
    mtmd = handler._mtmd_cpp
    mtmd.mtmd_helper_bitmap_init_from_buf.return_value = None

    bitmap = handler._create_bitmap_from_bytes(data)

    width, height, pixels = mtmd.mtmd_bitmap_init.call_args.args
    assert (width, height) == image.size
    assert bytes(pixels) == image.convert("RGB").tobytes()
    assert bitmap is mtmd.mtmd_bitmap_init.return_value
    mtmd.mtmd_bitmap_set_id.assert_called_once_with(
        bitmap, hashlib.sha256(data).hexdigest().encode()
    )


def test_native_webp_decoder_succeeds_without_pillow(handler, monkeypatch):
    monkeypatch.setitem(sys.modules, "PIL", None)
    mtmd = handler._mtmd_cpp
    data = b"RIFF\x04\x00\x00\x00WEBP"
    assert handler._create_bitmap_from_bytes(data) is (
        mtmd.mtmd_helper_bitmap_init_from_buf.return_value
    )
    mtmd.mtmd_bitmap_init.assert_not_called()


def test_missing_pillow_only_changes_webp_error(handler, monkeypatch):
    monkeypatch.setitem(sys.modules, "PIL", None)
    handler._mtmd_cpp.mtmd_helper_bitmap_init_from_buf.return_value = None
    with pytest.raises(ValueError, match="Install Pillow"):
        handler._create_bitmap_from_bytes(b"RIFF\x04\x00\x00\x00WEBP")
    with pytest.raises(ValueError, match="Failed to create bitmap"):
        handler._create_bitmap_from_bytes(b"RIFF\x04\x00\x00\x00WAVE")


def test_corrupt_webp_preserves_bitmap_error(handler):
    handler._mtmd_cpp.mtmd_helper_bitmap_init_from_buf.return_value = None
    with pytest.raises(ValueError, match="Failed to create bitmap"):
        handler._create_bitmap_from_bytes(b"RIFF\x04\x00\x00\x00WEBP")
