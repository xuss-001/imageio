import math
import os
import struct
import zlib
from fractions import Fraction
from io import BytesIO
from numbers import Real
from pathlib import Path

import numpy as np

from .core.imopen import imopen
from .core.request import Request


def imread(uri, *, index=None, plugin=None, extension=None, format_hint=None, **kwargs):
    """Read an ndimage from a URI.

    Opens the given URI and reads an ndimage from it. The exact behavior
    depends on both the file type and plugin used to open the file. To learn
    about the exact behavior, check the documentation of the relevant plugin.
    Typically, imread attempts to read all data stored in the URI.

    Parameters
    ----------
    uri : {str, pathlib.Path, bytes, file}
        The resource to load the image from, e.g. a filename, pathlib.Path,
        http address or file object, see the docs for more info.
    index : {int, Ellipsis, None}
        If the ImageResource contains multiple ndimages, and index is an
        integer, select the index-th ndimage from among them and return it. If
        index is an ellipsis (...), read all ndimages in the file and stack them
        along a new batch dimension. If index is None, let the plugin decide.
    plugin : {str, None}
        The plugin to use. If set to None (default) imread will perform a
        search for a matching plugin. If not None, this takes priority over
        the provided format hint  (if present).
    extension : str
        If not None, treat the provided ImageResource as if it had the given
        extension. This affects the order in which backends are considered.
    format_hint : str
        Deprecated. Use `extension` instead.
    **kwargs :
        Additional keyword arguments will be passed to the plugin's read call.

    Returns
    -------
    image : ndimage
        The ndimage located at the given URI.
    """

    plugin_kwargs = {
        "legacy_mode": False,
        "plugin": plugin,
        "format_hint": format_hint,
        "extension": extension,
    }

    call_kwargs = kwargs
    if index is not None:
        call_kwargs["index"] = index

    with imopen(uri, "r", **plugin_kwargs) as img_file:
        return np.asarray(img_file.read(**call_kwargs))


def imiter(uri, *, plugin=None, extension=None, format_hint=None, **kwargs):
    """Read a sequence of ndimages from a URI.

    Returns an iterable that yields ndimages from the given URI. The exact
    behavior depends on both, the file type and plugin used to open the file.
    To learn about the exact behavior, check the documentation of the relevant
    plugin.

    Parameters
    ----------
    uri : {str, pathlib.Path, bytes, file}
        The resource to load the image from, e.g. a filename, pathlib.Path,
        http address or file object, see the docs for more info.
    plugin : {str, None}
        The plugin to use. If set to None (default) imiter will perform a
        search for a matching plugin. If not None, this takes priority over
        the provided format hint (if present).
    extension : str
        If not None, treat the provided ImageResource as if it had the given
        extension. This affects the order in which backends are considered.
    format_hint : str
        Deprecated. Use `extension` instead.
    **kwargs :
        Additional keyword arguments will be passed to the plugin's ``iter``
        call.

    Yields
    ------
    image : ndimage
        The next ndimage located at the given URI.

    """

    with imopen(
        uri,
        "r",
        legacy_mode=False,
        plugin=plugin,
        format_hint=format_hint,
        extension=extension,
    ) as img_file:
        for image in img_file.iter(**kwargs):
            # Note: casting to ndarray here to ensure compatibility
            # with the v2.9 API
            yield np.asarray(image)


def _coerce_seconds(value, name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"`{name}` must be a real number of seconds.")

    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"`{name}` must be finite.")

    return value


def _same_file(uri, out_uri):
    if uri is out_uri:
        return True

    if not isinstance(uri, (str, Path)) and isinstance(
        getattr(uri, "name", None), (str, Path)
    ):
        uri = uri.name
    if not isinstance(out_uri, (str, Path)) and isinstance(
        getattr(out_uri, "name", None), (str, Path)
    ):
        out_uri = out_uri.name

    if not isinstance(uri, (str, Path)) or not isinstance(out_uri, (str, Path)):
        return False

    uri = os.fspath(uri)
    out_uri = os.fspath(out_uri)

    if uri.startswith(("http://", "https://", "ftp://", "ftps://", "imageio:")):
        return False

    try:
        return Path(uri).resolve() == Path(out_uri).resolve()
    except OSError:
        return False


def _read_animation(uri, plugin=None, extension=None):
    """Read an animation as composited RGBA frames and their timings."""

    with imopen(
        uri,
        "r",
        legacy_mode=False,
        plugin=plugin,
        extension=extension,
    ) as image_file:
        image = getattr(image_file, "_image", None)
        if image is None:
            raise ValueError("The selected plugin does not expose animation frames.")

        source_format = image.format
        is_apng = getattr(image, "custom_mimetype", None) == "image/apng"
        if source_format != "GIF" and not (source_format == "PNG" and is_apng):
            raise ValueError("`imtrim` only supports GIF and APNG inputs.")

        frame_count = getattr(image, "n_frames", 1)
        global_meta = image_file.metadata(index=..., exclude_applied=False)

        default_loop = 1 if source_format == "GIF" else 0
        loop = int(global_meta.get("loop", default_loop))
        if not 0 <= loop <= 0xFFFFFFFF:
            raise ValueError(f"Invalid animation loop count: {loop!r}.")

        frames = []
        durations = []
        for index in range(frame_count):
            frames.append(image_file.read(index=index, mode="RGBA"))

            metadata = image_file.metadata(index=index, exclude_applied=False)
            duration = float(metadata.get("duration", 0.0))
            if not math.isfinite(duration) or duration < 0:
                raise ValueError(
                    f"Frame {index} has an invalid duration: {duration!r}."
                )
            durations.append(duration)

    return frames, durations, loop


def _png_chunks(image, **kwargs):
    data = BytesIO()
    image.save(data, format="PNG", **kwargs)
    data = data.getvalue()

    chunks = []
    offset = 8
    while offset < len(data):
        length = struct.unpack(">I", data[offset : offset + 4])[0]
        chunk_type = data[offset + 4 : offset + 8]
        chunk_data = data[offset + 8 : offset + 8 + length]
        chunks.append((chunk_type, chunk_data))
        offset += length + 12

    return chunks


def _png_chunk(chunk_type, chunk_data):
    checksum = zlib.crc32(chunk_type + chunk_data) & 0xFFFFFFFF
    return (
        struct.pack(">I", len(chunk_data))
        + chunk_type
        + chunk_data
        + struct.pack(">I", checksum)
    )


def _frame_delay(duration_ms):
    delay = (Fraction(str(duration_ms)) / 1000).limit_denominator(65535)
    if delay.numerator > 65535:
        raise ValueError(f"Cannot encode a frame duration of {duration_ms}ms.")
    return delay.numerator, delay.denominator


def _encode_apng(frames, durations_ms, loop, **kwargs):
    """Encode full RGBA frames as a self-contained APNG."""

    from PIL import Image

    frame_pngs = []
    png_kwargs = {
        key: value
        for key, value in kwargs.items()
        if key
        not in {
            "append_images",
            "blend",
            "default_image",
            "disposal",
            "duration",
            "loop",
            "save_all",
        }
    }

    for frame in frames:
        image = Image.fromarray(frame, mode="RGBA")
        frame_pngs.append(_png_chunks(image, **png_kwargs))

    ihdr = next(data for chunk_type, data in frame_pngs[0] if chunk_type == b"IHDR")
    width, height = struct.unpack(">II", ihdr[:8])

    output = bytearray(b"\x89PNG\r\n\x1a\n")
    output += _png_chunk(b"IHDR", ihdr)
    output += _png_chunk(b"acTL", struct.pack(">II", len(frames), loop))

    sequence = 0
    delay_num, delay_den = _frame_delay(durations_ms[0])
    output += _png_chunk(
        b"fcTL",
        struct.pack(
            ">IIIIIHHBB",
            sequence,
            width,
            height,
            0,
            0,
            delay_num,
            delay_den,
            0,
            0,
        ),
    )
    sequence += 1

    first_idat = b"".join(
        data for chunk_type, data in frame_pngs[0] if chunk_type == b"IDAT"
    )
    output += _png_chunk(b"IDAT", first_idat)

    for frame_data, duration_ms in zip(frame_pngs[1:], durations_ms[1:]):
        delay_num, delay_den = _frame_delay(duration_ms)
        output += _png_chunk(
            b"fcTL",
            struct.pack(
                ">IIIIIHHBB",
                sequence,
                width,
                height,
                0,
                0,
                delay_num,
                delay_den,
                0,
                0,
            ),
        )
        sequence += 1

        idat = b"".join(
            data for chunk_type, data in frame_data if chunk_type == b"IDAT"
        )
        output += _png_chunk(b"fdAT", struct.pack(">I", sequence) + idat)
        sequence += 1

    output += _png_chunk(b"IEND", b"")
    return bytes(output)


def _write_apng(out_uri, data):
    if out_uri == "<bytes>":
        return data

    request = Request(out_uri, "w", extension=".png")
    try:
        request.get_file().write(data)
    finally:
        request.finish()

    return request.get_result()


def imtrim(
    uri,
    out_uri=None,
    start_time=None,
    end_time=None,
    *,
    start=None,
    end=None,
    stop=None,
    output=None,
    plugin=None,
    extension=None,
    **kwargs,
):
    """Export a time-based clip from a GIF or APNG as a new APNG.

    The input animation is flattened into composited RGBA frames before the
    clip is written. This means that clipping into an animation that only
    updates parts of its canvas still produces a standalone clip with the
    correct background, transparency, and no stale pixels from discarded
    frames.

    Parameters
    ----------
    uri : {str, pathlib.Path, bytes, file}
        The GIF or APNG to read.
    out_uri : {str, pathlib.Path, file, "<bytes>", None}
        Destination for the new APNG. If omitted (or if time bounds are passed
        as the second and third positional arguments), encoded bytes are
        returned. ``"<bytes>"`` also returns encoded bytes.
    start_time : float
        Clip start in seconds from the beginning of the animation. Defaults to
        the beginning when omitted.
    end_time : float
        Clip end in seconds from the beginning of the animation. Defaults to
        the end of the animation when omitted.
    start, end, stop : float
        Aliases for ``start_time`` and ``end_time``.
    output : {str, pathlib.Path, file, "<bytes>"}
        Alias for ``out_uri``.
    plugin : {str, None}
        Plugin used to read the source. APNG writing always uses Pillow.
    extension : str
        Optional extension hint for reading the source.
    **kwargs :
        Additional keyword arguments passed to Pillow's PNG encoder for each
        frame (for example ``compress_level``).

    Returns
    -------
    encoded_image : bytes or None
        Encoded APNG bytes when writing to ``"<bytes>"`` or when ``out_uri``
        is omitted. Otherwise ``None``.

    Notes
    -----
    Frame durations are interpreted in milliseconds as stored by Pillow. A
    clip may start or end partway through a source frame; the first and last
    output frame durations are shortened accordingly so that the clip's total
    playback time is ``end_time - start_time`` (up to APNG's rational timing
    precision). The source file is opened read-only and is never modified.
    """

    if output is not None:
        if out_uri is not None:
            raise TypeError("Specify either `out_uri` or `output`, not both.")
        out_uri = output

    if isinstance(out_uri, Real) and not isinstance(out_uri, bool):
        if start_time is not None and end_time is not None:
            raise TypeError("Too many positional arguments for `imtrim`.")
        if end_time is not None:
            start_time, end_time = out_uri, start_time
        elif start_time is not None:
            start_time, end_time = out_uri, start_time
        else:
            start_time = out_uri
        out_uri = "<bytes>"

    if start is not None:
        if start_time is not None and float(start_time) != float(start):
            raise TypeError("Specify either `start_time` or `start`, not both.")
        start_time = start

    if end is not None:
        if end_time is not None and float(end_time) != float(end):
            raise TypeError("Specify either `end_time` or `end`, not both.")
        end_time = end

    if stop is not None:
        if end_time is not None and float(end_time) != float(stop):
            raise TypeError("Specify either `end_time` or `stop`, not both.")
        end_time = stop

    if out_uri is None:
        out_uri = "<bytes>"

    if _same_file(uri, out_uri):
        raise ValueError("The output path must differ from the source path.")

    frames, durations_ms, loop = _read_animation(
        uri, plugin=plugin, extension=extension
    )

    frame_durations = [duration / 1000.0 for duration in durations_ms]
    total_duration = float(sum(frame_durations))
    if total_duration <= 0:
        raise ValueError("The source animation has no positive playback duration.")

    tolerance = 1e-9
    start_time = (
        0.0 if start_time is None else _coerce_seconds(start_time, "start_time")
    )
    end_time = (
        total_duration
        if end_time is None
        else _coerce_seconds(end_time, "end_time")
    )

    if start_time < -tolerance:
        raise ValueError("`start_time` must be non-negative.")
    if start_time >= total_duration - tolerance:
        raise ValueError("`start_time` must be before the end of the animation.")
    if end_time > total_duration + tolerance:
        raise ValueError("`end_time` exceeds the animation duration.")
    if end_time <= start_time + tolerance:
        raise ValueError("`end_time` must be greater than `start_time`.")

    start_time = max(0.0, start_time)
    end_time = min(total_duration, end_time)

    clip_frames = []
    clip_durations = []
    frame_start = 0.0
    for frame, frame_duration in zip(frames, frame_durations):
        frame_end = frame_start + frame_duration

        clip_start = max(start_time, frame_start)
        clip_end = min(end_time, frame_end)
        clip_duration = clip_end - clip_start

        if clip_duration > tolerance:
            clip_frames.append(frame)
            clip_durations.append(clip_duration * 1000.0)

        frame_start = frame_end

    if not clip_frames:
        raise ValueError("The requested time range does not contain any frames.")

    encoded = _encode_apng(clip_frames, clip_durations, loop, **kwargs)
    return _write_apng(out_uri, encoded)


def imclip(*args, **kwargs):
    """Alias for :func:`imtrim`."""

    return imtrim(*args, **kwargs)


trim_animation = imtrim


def imwrite(uri, image, *, plugin=None, extension=None, format_hint=None, **kwargs):
    """Write an ndimage to the given URI.

    The exact behavior depends on the file type and plugin used. To learn about
    the exact behavior, check the documentation of the relevant plugin.

    Parameters
    ----------
    uri : {str, pathlib.Path, bytes, file}
        The resource to save the image to, e.g. a filename, pathlib.Path,
        http address or file object, check the docs for more info.
    image : np.ndarray
        The image to write to disk.
    plugin : {str, None}
        The plugin to use. If set to None (default) imwrite will perform a
        search for a matching plugin. If not None, this takes priority over
        the provided format hint (if present).
    extension : str
        If not None, treat the provided ImageResource as if it had the given
        extension. This affects the order in which backends are considered, and
        may also influence the format used when encoding.
    format_hint : str
        Deprecated. Use `extension` instead.
    **kwargs :
        Additional keyword arguments will be passed to the plugin's ``write``
        call.

    Returns
    -------
    encoded_image : None or Bytes
        Returns ``None`` in all cases, except when ``uri`` is set to ``<bytes>``.
        In this case it returns the encoded ndimage as a bytes string.

    """

    with imopen(
        uri,
        "w",
        legacy_mode=False,
        plugin=plugin,
        format_hint=format_hint,
        extension=extension,
    ) as img_file:
        encoded = img_file.write(image, **kwargs)

    return encoded


def improps(uri, *, index=None, plugin=None, extension=None, **kwargs):
    """Read standardized metadata.

    Opens the given URI and reads the properties of an ndimage from it. The
    properties represent standardized metadata. This means that they will have
    the same name regardless of the format being read or plugin/backend being
    used. Further, any field will be, where possible, populated with a sensible
    default (may be `None`) if the ImageResource does not declare a value in its
    metadata.

    Parameters
    ----------
    index : int
        If the ImageResource contains multiple ndimages, and index is an
        integer, select the index-th ndimage from among them and return its
        properties. If index is an ellipsis (...), read all ndimages in the file
        and stack them along a new batch dimension and return their properties.
        If index is None, let the plugin decide.
    plugin : {str, None}
        The plugin to be used. If None, performs a search for a matching
        plugin.
    extension : str
        If not None, treat the provided ImageResource as if it had the given
        extension. This affects the order in which backends are considered.
    **kwargs :
        Additional keyword arguments will be passed to the plugin's ``properties``
        call.

    Returns
    -------
    properties : ImageProperties
        A dataclass filled with standardized image metadata.

    Notes
    -----
    Where possible, this will avoid loading pixel data.

    See Also
    --------
    imageio.core.v3_plugin_api.ImageProperties

    """

    plugin_kwargs = {"legacy_mode": False, "plugin": plugin, "extension": extension}

    call_kwargs = kwargs
    if index is not None:
        call_kwargs["index"] = index

    with imopen(uri, "r", **plugin_kwargs) as img_file:
        properties = img_file.properties(**call_kwargs)

    return properties


def immeta(
    uri, *, index=None, plugin=None, extension=None, exclude_applied=True, **kwargs
):
    """Read format-specific metadata.

    Opens the given URI and reads metadata for an ndimage from it. The contents
    of the returned metadata dictionary is specific to both the image format and
    plugin used to open the ImageResource. To learn about the exact behavior,
    check the documentation of the relevant plugin. Typically, immeta returns a
    dictionary specific to the image format, where keys match metadata field
    names and values are a field's contents.

    Parameters
    ----------
    uri : {str, pathlib.Path, bytes, file}
        The resource to load the image from, e.g. a filename, pathlib.Path, http
        address or file object, see the docs for more info.
    index : {int, None}
        If the ImageResource contains multiple ndimages, and index is an
        integer, select the index-th ndimage from among them and return its
        metadata. If index is an ellipsis (...), return global metadata. If
        index is None, let the plugin decide the default.
    plugin : {str, None}
        The plugin to be used. If None (default), performs a search for a
        matching plugin.
    extension : str
        If not None, treat the provided ImageResource as if it had the given
        extension. This affects the order in which backends are considered.
    **kwargs :
        Additional keyword arguments will be passed to the plugin's metadata
        method.

    Returns
    -------
    metadata : dict
        A dictionary of format- and plugin-specific metadata for the selected
        ndimage (or the global metadata when ``index`` is an ellipsis). Keys are
        metadata field names and values are the fields' contents.

    """

    plugin_kwargs = {"legacy_mode": False, "plugin": plugin, "extension": extension}

    call_kwargs = kwargs
    call_kwargs["exclude_applied"] = exclude_applied
    if index is not None:
        call_kwargs["index"] = index

    with imopen(uri, "r", **plugin_kwargs) as img_file:
        metadata = img_file.metadata(**call_kwargs)

    return metadata


__all__ = [
    "imopen",
    "imread",
    "imwrite",
    "imiter",
    "imtrim",
    "imclip",
    "trim_animation",
    "improps",
    "immeta",
]
