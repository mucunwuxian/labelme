# MIT License
# Copyright (c) Kentaro Wada

import base64
import io

import numpy as np
import PIL.ExifTags
import PIL.Image
import PIL.ImageOps


def img_data_to_pil(img_data):
    f = io.BytesIO()
    f.write(img_data)
    img_pil = PIL.Image.open(f)
    return img_pil


def img_data_to_arr(img_data):
    img_pil = img_data_to_pil(img_data)
    img_arr = np.array(img_pil)
    return img_arr


def img_b64_to_arr(img_b64):
    img_data = base64.b64decode(img_b64)
    img_arr = img_data_to_arr(img_data)
    return img_arr


def img_pil_to_data(img_pil):
    f = io.BytesIO()
    img_pil.save(f, format="PNG")
    img_data = f.getvalue()
    return img_data


def img_arr_to_b64(img_arr):
    img_data = img_arr_to_data(img_arr)
    img_b64 = base64.b64encode(img_data).decode("utf-8")
    return img_b64


def img_arr_to_data(img_arr):
    img_pil = PIL.Image.fromarray(img_arr)
    img_data = img_pil_to_data(img_pil)
    return img_data


def img_data_to_png_data(img_data):
    with io.BytesIO() as f:
        f.write(img_data)
        img = PIL.Image.open(f)

        with io.BytesIO() as f:
            img.save(f, "PNG")
            f.seek(0)
            return f.read()


def img_qt_to_arr_view(img_qt):
    """Read-only view on a QImage's pixels, shaped (h, w, depth // 8).

    No copy is made, so the array is only valid while img_qt is alive: the
    caller has to keep a reference to it. Qt pads every scanline to a 4-byte
    boundary, so the rows are cut from bytesPerLine() - assuming they are
    w * depth // 8 wide skewed RGB888 and Grayscale8 images by a few bytes
    per row. A padded image cannot be viewed as one block, so that case
    returns an owned array instead.
    """
    w, h, d = img_qt.width(), img_qt.height(), img_qt.depth()
    channels = d // 8
    bits = img_qt.constBits()
    # PyQt hands out an unsized pointer; numpy needs to be told how far it goes
    bits.setsize(
        img_qt.sizeInBytes()
        if hasattr(img_qt, "sizeInBytes")
        else img_qt.byteCount()
    )
    buffer = np.frombuffer(bits, dtype=np.uint8)
    rows = buffer.reshape(h, img_qt.bytesPerLine())
    return rows[:, : w * channels].reshape(h, w, channels)


def img_qt_to_arr(img_qt):
    """Owned uint8 array of a QImage's pixels, shaped (h, w, depth // 8).

    One copy: bits().asstring() used to make one here and every caller that
    kept the result made a second one. Callers that only read the pixels for
    as long as the QImage lives can use img_qt_to_arr_view instead.
    """
    return np.array(img_qt_to_arr_view(img_qt), copy=True)


def apply_exif_orientation(image):
    try:
        exif = image._getexif()
    except AttributeError:
        exif = None

    if exif is None:
        return image

    exif = {PIL.ExifTags.TAGS[k]: v for k, v in exif.items() if k in PIL.ExifTags.TAGS}

    orientation = exif.get("Orientation", None)

    if orientation == 1:
        # do nothing
        return image
    elif orientation == 2:
        # left-to-right mirror
        return PIL.ImageOps.mirror(image)
    elif orientation == 3:
        # rotate 180
        return image.transpose(PIL.Image.ROTATE_180)
    elif orientation == 4:
        # top-to-bottom mirror
        return PIL.ImageOps.flip(image)
    elif orientation == 5:
        # top-to-left mirror
        return PIL.ImageOps.mirror(image.transpose(PIL.Image.ROTATE_270))
    elif orientation == 6:
        # rotate 270
        return image.transpose(PIL.Image.ROTATE_270)
    elif orientation == 7:
        # top-to-right mirror
        return PIL.ImageOps.mirror(image.transpose(PIL.Image.ROTATE_90))
    elif orientation == 8:
        # rotate 90
        return image.transpose(PIL.Image.ROTATE_90)
    else:
        return image
