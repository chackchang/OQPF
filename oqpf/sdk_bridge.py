"""Reserved bridge to the VzNL RGB point-cloud SDK.

The SDK is not shipped with this repository yet.  The only function needed by
the pipeline is the 3D -> 2D lookup that gives the image pixel of a 3D point::

    int VzNL_Find2DPosFrom3DPointForRGBCloudPointTool(
        VZNLRGBCLOUDPOINTTOOL hRGBCloudPointTool,
        const SVzNL3DPoint    s3DPoint,
        SVzNL2DPoint*         p2DPoint);

    returns 0 on success.

Until the header / shared library is available, :class:`RGBCloudPointSDK`
raises a clear ``RuntimeError``.  Fill in ``_bind`` with the real struct layout
if it differs from the double-precision layout assumed here (field names and
order are intentionally kept in one place).
"""

from __future__ import annotations

import ctypes
import os
from typing import Iterable, Optional, Sequence, Tuple

import numpy as np


class SVzNL3DPoint(ctypes.Structure):
    """Placeholder layout: three double-precision coordinates."""

    _fields_ = [
        ("x", ctypes.c_double),
        ("y", ctypes.c_double),
        ("z", ctypes.c_double),
    ]


class SVzNL2DPoint(ctypes.Structure):
    """Placeholder layout: two double-precision pixel coordinates."""

    _fields_ = [
        ("x", ctypes.c_double),
        ("y", ctypes.c_double),
    ]


# Opaque tool handle (pointer).
VZNLRGBCLOUDPOINTTOOL = ctypes.c_void_p


class RGBCloudPointSDK:
    """Thin, lazily-loaded wrapper around the SDK function.

    Typical use once the SDK is available::

        sdk = RGBCloudPointSDK()
        sdk.load("C:/path/to/VzNL_xxx.dll")
        sdk.set_handle(handle_from_scanner)      # VZNLRGBCLOUDPOINTTOOL
        uv = sdk.find_2d_pos_from_3d_point(x, y, z)

    The returned coordinates are in the RGB image pixel frame.  ``None`` means
    the SDK reported failure (or the point is not covered by the RGB image).
    """

    FUNC_NAME = "VzNL_Find2DPosFrom3DPointForRGBCloudPointTool"

    def __init__(self, lib_path: Optional[str] = None, handle: Optional[int] = None):
        self._lib = None
        self._func = None
        self._handle: Optional[int] = None
        if lib_path:
            self.load(lib_path)
        if handle is not None:
            self.set_handle(handle)

    # ------------------------------------------------------------------ #
    # configuration
    # ------------------------------------------------------------------ #
    def load(self, lib_path: str) -> "RGBCloudPointSDK":
        """Load the shared library and bind the 3D -> 2D function."""
        if not os.path.isfile(lib_path):
            raise FileNotFoundError(f"SDK library not found: {lib_path}")
        self._lib = ctypes.CDLL(lib_path)
        self._bind()
        return self

    def _bind(self) -> None:
        """Bind the C function.  Adjust the argument types if the header differs."""
        if self._lib is None:
            return
        func = getattr(self._lib, self.FUNC_NAME)
        func.argtypes = [
            VZNLRGBCLOUDPOINTTOOL,      # handle
            SVzNL3DPoint,               # 3D point
            ctypes.POINTER(SVzNL2DPoint),  # out 2D point
        ]
        func.restype = ctypes.c_int
        self._func = func

    def set_handle(self, handle: int) -> "RGBCloudPointSDK":
        self._handle = handle
        return self

    @property
    def available(self) -> bool:
        return self._func is not None and self._handle is not None

    # ------------------------------------------------------------------ #
    # queries
    # ------------------------------------------------------------------ #
    def find_2d_pos_from_3d_point(
        self, x: float, y: float, z: float
    ) -> Optional[Tuple[float, float]]:
        """Return ``(u, v)`` in the RGB image or ``None`` if the SDK fails."""
        if not self.available:
            raise RuntimeError(
                "RGBCloudPointSDK is not configured. Load the SDK library and "
                "set the RGB cloud point tool handle before calling "
                f"{self.FUNC_NAME}."
            )
        p3d = SVzNL3DPoint(float(x), float(y), float(z))
        p2d = SVzNL2DPoint()
        status = self._func(self._handle, p3d, ctypes.byref(p2d))
        if status != 0:
            return None
        return float(p2d.x), float(p2d.y)

    def find_2d_pos_from_3d_points(
        self, points: Iterable[Sequence[float]]
    ) -> list[Optional[Tuple[float, float]]]:
        """Project a sequence of 3D points, keeping ``None`` for failures."""
        return [
            self.find_2d_pos_from_3d_point(float(p[0]), float(p[1]), float(p[2]))
            for p in points
        ]

    def project_numpy(self, points: np.ndarray) -> np.ndarray:
        """Project ``[N,3]`` points to ``[N,2]``; failed points become ``NaN``."""
        points = np.asarray(points, dtype=np.float64)
        out = np.full((points.shape[0], 2), np.nan, dtype=np.float64)
        for i, p in enumerate(points):
            uv = self.find_2d_pos_from_3d_point(*p.tolist())
            if uv is not None:
                out[i] = uv
        return out


_DEFAULT_SDK: Optional[RGBCloudPointSDK] = None


def get_default_sdk() -> RGBCloudPointSDK:
    """Process-wide default instance; configure it once at start-up."""
    global _DEFAULT_SDK
    if _DEFAULT_SDK is None:
        _DEFAULT_SDK = RGBCloudPointSDK()
    return _DEFAULT_SDK
