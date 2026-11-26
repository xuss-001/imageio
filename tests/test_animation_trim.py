import hashlib
import io

import imageio.v3 as iio
import numpy as np
import pytest
from PIL import Image


def _write_apng(path, frames, durations, loop=0):
    images = [Image.fromarray(frame, mode="RGBA") for frame in frames]
    images[0].save(
        path,
        format="PNG",
        save_all=True,
        append_images=images[1:],
        duration=durations,
        loop=loop,
    )


def _read_animation(uri):
    frames = []
    durations = []
    with Image.open(uri) as image:
        for index in range(image.n_frames):
            image.seek(index)
            frames.append(np.asarray(image.convert("RGBA")))
            durations.append(image.info.get("duration"))

    return frames, durations


def _make_local_update_frames():
    transparent = np.zeros((12, 10, 4), dtype=np.uint8)

    frame_0 = transparent.copy()
    frame_0[1:5, 1:5] = [255, 0, 0, 255]

    frame_1 = frame_0.copy()
    frame_1[7:10, 5:9] = [0, 255, 0, 255]

    frame_2 = transparent.copy()
    frame_2[7:10, 5:9] = [0, 255, 0, 255]
    frame_2[5, 8] = [0, 0, 255, 255]

    frame_3 = frame_2.copy()
    frame_3[0, 0] = [255, 255, 0, 255]

    return [frame_0, frame_1, frame_2, frame_3]


def test_imtrim_uses_playback_time_and_preserves_local_updates(tmp_path):
    source = tmp_path / "source.apng"
    output = tmp_path / "clip.apng"
    frames = _make_local_update_frames()
    _write_apng(source, frames, durations=[100, 200, 300, 400], loop=2)
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()

    with Image.open(source) as image:
        image.seek(1)
        assert image.info["bbox"] != (0, 0, image.width, image.height)

    result = iio.imtrim(source, output, start_time=0.15, end_time=0.55)
    assert result is None

    source_frames, _ = _read_animation(source)
    clip_frames, clip_durations = _read_animation(output)

    assert len(clip_frames) == 2
    assert clip_durations == pytest.approx([150, 250])
    assert sum(clip_durations) == pytest.approx(400)
    assert np.array_equal(clip_frames[0], source_frames[1])
    assert np.array_equal(clip_frames[1], source_frames[2])

    red = np.array([255, 0, 0, 255], dtype=np.uint8)
    assert not np.any(np.all(clip_frames[1] == red, axis=-1))

    with Image.open(output) as image:
        assert image.info["loop"] == 2
        assert image.info["blend"] == 0
        for index in range(image.n_frames):
            image.seek(index)
            assert image.info["bbox"] == (0, 0, image.width, image.height)

    assert hashlib.sha256(source.read_bytes()).hexdigest() == source_hash


def test_imtrim_single_frame_clip_is_still_an_apng(tmp_path):
    source = tmp_path / "source.apng"
    output = tmp_path / "single.apng"
    frames = _make_local_update_frames()
    _write_apng(source, frames, durations=[100, 200, 300, 400], loop=0)

    source_frames, _ = _read_animation(source)
    iio.imtrim(source, output, start=0.12, end=0.28)
    clip_frames, clip_durations = _read_animation(output)

    assert len(clip_frames) == 1
    assert clip_durations == pytest.approx([160])
    assert np.array_equal(clip_frames[0], source_frames[1])

    with Image.open(output) as image:
        assert image.n_frames == 1
        assert image.info["duration"] == pytest.approx(160)


def test_imtrim_exact_frame_boundaries(tmp_path):
    source = tmp_path / "source.apng"
    output = tmp_path / "boundaries.apng"
    frames = _make_local_update_frames()
    _write_apng(source, frames, durations=[100, 200, 300, 400])

    source_frames, _ = _read_animation(source)
    iio.imtrim(source, output, start_time=0.1, end_time=0.6)
    clip_frames, clip_durations = _read_animation(output)

    assert clip_durations == pytest.approx([200, 300])
    assert np.array_equal(clip_frames[0], source_frames[1])
    assert np.array_equal(clip_frames[1], source_frames[2])


def test_imtrim_gif_input_and_bytes_output(tmp_path):
    source = tmp_path / "source.gif"
    frames = _make_local_update_frames()
    images = [Image.fromarray(frame, mode="RGBA") for frame in frames]
    images[0].save(
        source,
        format="GIF",
        save_all=True,
        append_images=images[1:],
        duration=[80, 120, 160, 200],
        loop=0,
        disposal=2,
    )

    source_frames, _ = _read_animation(source)
    encoded = iio.imtrim(source, start=0.1, end=0.45)
    clip_frames, clip_durations = _read_animation(io.BytesIO(encoded))

    assert encoded.startswith(b"\x89PNG\r\n\x1a\n")
    assert clip_durations == pytest.approx([100, 160, 90])
    assert np.array_equal(clip_frames[0], source_frames[1])
    assert np.array_equal(clip_frames[1], source_frames[2])
    assert np.array_equal(clip_frames[2], source_frames[3])

    alias_frames = iio.imclip(source, start_time=0.1, end_time=0.45)
    assert alias_frames == encoded


def test_imtrim_rejects_invalid_requests(tmp_path):
    source = tmp_path / "source.apng"
    _write_apng(source, _make_local_update_frames(), durations=[100, 200, 300, 400])
    static = tmp_path / "not-animation.png"
    Image.fromarray(_make_local_update_frames()[0], mode="RGBA").save(static)

    with pytest.raises(ValueError, match="source path"):
        iio.imtrim(source, source, start=0.1, end=0.2)

    with pytest.raises(ValueError, match="start_time"):
        iio.imtrim(source, start=-0.1, end=0.2)

    with pytest.raises(ValueError, match="end_time"):
        iio.imtrim(source, start=0.1, end=1.1)

    with pytest.raises(ValueError, match="greater than"):
        iio.imtrim(source, start=0.2, end=0.2)

    with pytest.raises(ValueError, match="GIF and APNG"):
        iio.imtrim(static, start=0, end=0.1)
