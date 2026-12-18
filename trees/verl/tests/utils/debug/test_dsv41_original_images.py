"""Image decoding must not introduce another model family's resize contract."""

import io

import pytest
from PIL import Image

from verl.utils.tokenizer.deepseek_v41_vl import DeepSeekV41VLProcessor


def test_original_dimensions_and_rgb_pixels_survive_decode():
    original = Image.new("RGBA", (17, 19), (40, 70, 90, 128))
    messages = [{"role": "user", "content": [{"type": "image", "image": original}]}]
    images, videos, audios = DeepSeekV41VLProcessor.process_multi_modal_info(messages)
    assert images[0].size == original.size
    assert images[0].tobytes() == original.convert("RGB").tobytes()
    assert videos is None and audios is None


def test_embedded_and_local_png_match_original_pixels(tmp_path):
    original = Image.new("RGB", (17, 19), (40, 70, 90))
    stream = io.BytesIO()
    original.save(stream, format="PNG")
    path = tmp_path / "image.png"
    path.write_bytes(stream.getvalue())
    messages = [
        {
            "role": "user",
            "content": [{"type": "image", "bytes": stream.getvalue()}, {"type": "image", "path": str(path)}],
        }
    ]
    images, _, _ = DeepSeekV41VLProcessor.process_multi_modal_info(messages)
    assert len(images) == 2
    assert all(image.size == original.size and image.tobytes() == original.tobytes() for image in images)


@pytest.mark.parametrize(
    "part", [{"type": "video"}, {"type": "audio"}, {"type": "image", "image": "https://example.invalid/x.png"}]
)
def test_unsupported_sources_are_rejected_before_processing(part):
    with pytest.raises(ValueError):
        DeepSeekV41VLProcessor.process_multi_modal_info([{"role": "user", "content": [part]}])
