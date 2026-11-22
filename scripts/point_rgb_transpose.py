"""RGB <-> point-cloud alignment using the VzNL SDK calibration.

Only the calibration path verified against the SDK is kept:

1. ``VZNL_GetRGBCalibParamDirect`` returns the official
   ``fIntrinsic[9]`` / ``fCalibMatrix[16]`` and ``ppMapData``;
2. the K/M projection gives rectified pixels;
3. ``ppMapData`` converts them to the raw RGB pixels returned by
   ``VzNL_Find2DPosFrom3DPointForRGBCloudPointTool``.

Verified result: 0.0 px median/max difference against ``Find2D`` on all three
captures in ``data/``.

The saved calibration is::

    calib.npz       intrinsic [3,3], calib [4,4]
    calib_map.npy   uint16[W*H, 2], column-major: map[u*H + v] = (raw_x, raw_y)

Examples
--------
Online (device in use)::

    from point_rgb_transpose import VzNLSdk, save_calib, run_alignment_test
    sdk = VzNLSdk(r"...\\VZ_SDK\\Release")
    h = sdk.open_first_device()
    K, M, map_data = sdk.get_calib(h, 3120, 4096)
    save_calib("calib.npz", K, M)
    import numpy as np
    np.save("calib_map.npy", map_data)
    sdk.close()

    # optional end-to-end check
    run_alignment_test(h, pcd_path, png_path, sdk_dir=r"...\\Release")

Offline::

    python scripts/build_aligned_sample.py ... \\
        --calib calib.npz --calib-map calib_map.npy ...
"""

from __future__ import annotations

import ctypes
import json
import os
import sys
from pathlib import Path
from typing import Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataset.classes import ClassConfig, load_classes  # noqa: E402


# --------------------------------------------------------------------------- #
# ctypes definitions (oqpf/VZ_SDK/Inc/VZNL_Types.h)
# --------------------------------------------------------------------------- #


class SVzVideoResolution(ctypes.Structure):
    _fields_ = [("nFrameWidth", ctypes.c_uint), ("nFrameHeight", ctypes.c_uint)]


class SVzNL2DPoint(ctypes.Structure):
    _fields_ = [("x", ctypes.c_int), ("y", ctypes.c_int)]


class SVzNL2DPointShortU(ctypes.Structure):
    _fields_ = [("x", ctypes.c_ushort), ("y", ctypes.c_ushort)]


class SVzNL3DPoint(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_double),
        ("y", ctypes.c_double),
        ("z", ctypes.c_double),
    ]


class SVzNLConfigParam(ctypes.Structure):
    _fields_ = [("nDeviceTimeOut", ctypes.c_uint)]


class SVzNLOpenDeviceParam(ctypes.Structure):
    _fields_ = [
        ("eEyeResolution", ctypes.c_int),
        ("eSDKType", ctypes.c_int),
        ("bStopStream", ctypes.c_ubyte),
    ]


class SVzNLEyeCBInfo(ctypes.Structure):
    _fields_ = [
        ("nSize", ctypes.c_uint),
        ("eDeviceType", ctypes.c_int),
        ("szDeviceName", ctypes.c_char * 64),
        ("byServerIP", ctypes.c_char * 16),
        ("byMAC", ctypes.c_char * 18),
        ("szGUID", ctypes.c_char * 64),
        ("szDeviceID", ctypes.c_char * 64),
        ("szDesc", ctypes.c_char * 256),
        ("bValidDevice", ctypes.c_ubyte),
    ]


VZNLHANDLE = ctypes.c_void_p
VZNLRGBCLOUDPOINTTOOL = ctypes.c_void_p


# --------------------------------------------------------------------------- #
# SDK wrapper
# --------------------------------------------------------------------------- #


class VzNLSdk:
    """Minimal wrapper for the calibration + sparse 3D->2D lookup."""

    # NOTE: the RGB calibration exports use an uppercase VZNL_ prefix in
    # VzNLDetect.dll, while most other exports use VzNL_.  GetProcAddress is
    # case-sensitive.
    CALIB_FUNC = "VZNL_GetRGBCalibParamDirect"
    RELEASE_MAP_FUNC = "VZNL_ReleaseRGBMapData"

    def __init__(self, sdk_dir: str | os.PathLike | None = None,
                 lib_name: str = "VzNLDetect.dll"):
        self.sdk_dir = Path(sdk_dir) if sdk_dir else None
        self.lib_name = lib_name
        self.lib = None
        self._dll_dir = None
        self._initialized = False
        self._bind()

    # -- loading -------------------------------------------------------- #
    def _bind(self) -> None:
        if self.sdk_dir is not None:
            # Dependent DLLs (VzKernel, VzLog, ...) live next to VzNLDetect.
            self._dll_dir = os.add_dll_directory(str(self.sdk_dir))
            os.environ["PATH"] = (
                str(self.sdk_dir) + os.pathsep + os.environ.get("PATH", "")
            )
            lib_path = self.sdk_dir / self.lib_name
        else:
            lib_path = Path(self.lib_name)
        self.lib = ctypes.CDLL(str(lib_path))

        p_float = ctypes.POINTER(ctypes.c_float)
        p_map = ctypes.POINTER(ctypes.POINTER(SVzNL2DPointShortU))

        self._sdk_init = self._fn(
            "VzNL_Init", [ctypes.POINTER(SVzNLConfigParam)], ctypes.c_int
        )
        self._sdk_destroy = self._fn_optional("VzNL_Destroy", [], None)
        self._research = self._fn(
            "VzNL_ResearchDevice", [ctypes.c_uint], ctypes.c_int
        )
        self._get_eye_info = self._fn(
            "VzNL_GetEyeCBDeviceInfo",
            [ctypes.POINTER(SVzNLEyeCBInfo), ctypes.POINTER(ctypes.c_int)],
            ctypes.c_int,
        )
        self._open_device = self._fn(
            "VzNL_OpenDevice",
            [
                ctypes.POINTER(SVzNLEyeCBInfo),
                ctypes.POINTER(SVzNLOpenDeviceParam),
                ctypes.POINTER(ctypes.c_int),
            ],
            VZNLHANDLE,
        )
        self._get_calib = self._fn(
            self.CALIB_FUNC,
            [VZNLHANDLE, SVzVideoResolution, p_float, p_float, p_map],
            ctypes.c_int,
        )
        self._release_rgb_map = self._fn(
            self.RELEASE_MAP_FUNC,
            [VZNLHANDLE, p_map],
            ctypes.c_int,
        )
        self._create_tool = self._fn(
            "VzNL_CreateRGBCloudPointTool", [VZNLHANDLE], VZNLRGBCLOUDPOINTTOOL
        )
        self._destroy_tool = self._fn(
            "VzNL_DestroyRGBCloudPointTool", [VZNLRGBCLOUDPOINTTOOL], ctypes.c_int
        )
        self._find_2d = self._fn(
            "VzNL_Find2DPosFrom3DPointForRGBCloudPointTool",
            [VZNLRGBCLOUDPOINTTOOL, SVzNL3DPoint, ctypes.POINTER(SVzNL2DPoint)],
            ctypes.c_int,
        )

    def _fn(self, name: str, argtypes, restype):
        try:
            fn = getattr(self.lib, name)
        except AttributeError as exc:
            raise AttributeError(
                f"function {name} not found in {self.lib_name}; check the SDK "
                "library / architecture (64-bit Python + 64-bit DLL)."
            ) from exc
        fn.argtypes = argtypes
        fn.restype = restype
        return fn

    def _fn_optional(self, name: str, argtypes, restype):
        try:
            fn = getattr(self.lib, name)
        except AttributeError:
            return None
        fn.argtypes = argtypes
        fn.restype = restype
        return fn

    @staticmethod
    def _handle(h):
        if h is None:
            raise ValueError("a live VZNLHANDLE is required")
        return h if isinstance(h, ctypes.c_void_p) else ctypes.c_void_p(int(h))

    @staticmethod
    def _tool(h):
        if h is None:
            raise ValueError("a live VZNLRGBCLOUDPOINTTOOL is required")
        return h if isinstance(h, ctypes.c_void_p) else ctypes.c_void_p(int(h))

    def init(self, timeout_ms: int = 5000) -> None:
        """Call ``VzNL_Init`` once. Required before Research/OpenDevice."""
        if self._initialized:
            return
        cfg = SVzNLConfigParam(int(timeout_ms))
        status = self._sdk_init(ctypes.byref(cfg))
        if status != 0:
            raise RuntimeError(f"VzNL_Init failed: {status}")
        self._initialized = True

    def close(self) -> None:
        if self._initialized and self._sdk_destroy is not None:
            self._sdk_destroy()
        self._initialized = False

    def open_first_device(
        self, resolution: int = 5, search_flag: int = 0x001F
    ):
        """Research and open the first device.

        ``resolution=5`` is ``keVzNLEyeResolution_1300W`` (3120x4096 RGB).
        """
        self.init()
        status = self._research(search_flag)
        if status != 0:
            print(f"[sdk] VzNL_ResearchDevice returned {status}")
        count = ctypes.c_int(0)
        status = self._get_eye_info(None, ctypes.byref(count))
        if status != 0:
            raise RuntimeError(f"VzNL_GetEyeCBDeviceInfo(count) failed: {status}")
        if count.value <= 0:
            raise RuntimeError(
                "no VzNL device found; make sure the scanner is online and "
                "not exclusively held by another process"
            )
        infos = (SVzNLEyeCBInfo * count.value)()
        for i in range(count.value):
            infos[i].nSize = ctypes.sizeof(SVzNLEyeCBInfo)
        status = self._get_eye_info(infos, ctypes.byref(count))
        if status != 0:
            raise RuntimeError(f"VzNL_GetEyeCBDeviceInfo(data) failed: {status}")

        errors = []
        for i in range(count.value):
            if not infos[i].bValidDevice:
                continue
            for sdk_type in (0, 2):
                param = SVzNLOpenDeviceParam(int(resolution), sdk_type, 1)
                err = ctypes.c_int(0)
                h = self._open_device(
                    ctypes.byref(infos[i]), ctypes.byref(param), ctypes.byref(err)
                )
                if h:
                    return h
                errors.append(int(err.value))
        raise RuntimeError(f"could not open a VzNL device (error codes: {errors})")

    # -- calibration ---------------------------------------------------- #
    def get_calib(
        self, h_device, width: int, height: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return official ``(intrinsic[3,3], calib[4,4], map[W*H,2])``.

        ``map`` is the ``ppMapData`` remap table in column-major order:
        ``map[u*H + v] = (raw_x, raw_y)``.  K/M project to rectified pixels;
        the map converts them to raw RGB pixels.
        """
        h = self._handle(h_device)
        intrinsic = (ctypes.c_float * 9)()
        calib = (ctypes.c_float * 16)()
        map_ptr = ctypes.POINTER(SVzNL2DPointShortU)()
        status = self._get_calib(
            h,
            SVzVideoResolution(int(width), int(height)),
            intrinsic,
            calib,
            ctypes.byref(map_ptr),
        )
        if status != 0:
            raise RuntimeError(f"{self.CALIB_FUNC} failed: {status}")
        if not map_ptr:
            raise RuntimeError(f"{self.CALIB_FUNC} returned a NULL ppMapData")

        n = int(width) * int(height)
        map_data = (
            np.ctypeslib.as_array(
                ctypes.cast(map_ptr, ctypes.POINTER(ctypes.c_ushort)),
                shape=(2 * n,),
            )
            .copy()
            .reshape(n, 2)
        )
        self._release_rgb_map(h, ctypes.byref(map_ptr))
        K = np.ctypeslib.as_array(intrinsic).copy().reshape(3, 3)
        M = np.ctypeslib.as_array(calib).copy().reshape(4, 4)
        return K, M, map_data

    # -- RGB tool ------------------------------------------------------- #
    def create_rgb_tool(self, h_device) -> int:
        tool = self._create_tool(self._handle(h_device))
        if not tool:
            raise RuntimeError("VzNL_CreateRGBCloudPointTool returned NULL")
        return tool

    def destroy_rgb_tool(self, h_tool) -> None:
        if h_tool:
            self._destroy_tool(self._tool(h_tool))

    def find_2d(self, h_tool, x: float, y: float, z: float):
        out = SVzNL2DPoint()
        status = self._find_2d(
            self._tool(h_tool), SVzNL3DPoint(x, y, z), ctypes.byref(out)
        )
        if status != 0:
            return None
        return int(out.x), int(out.y)


# --------------------------------------------------------------------------- #
# Projection (official K/M + ppMapData)
# --------------------------------------------------------------------------- #


def project_3d_to_rgb_with_map(
    points_3d: np.ndarray,
    f_intrinsic: np.ndarray,
    f_calib_matrix: np.ndarray,
    map_data: np.ndarray,
    img_width: int,
    img_height: int,
):
    """Project 3D scan-head points to raw RGB pixels using official K/M + map.

    ``map_data`` is ``uint16[W*H, 2]`` column-major:
    ``map[u*H + v] = (raw_x, raw_y)``.

    Returns ``(raw_uv[N,2], in_raw[N])``; NaNs mark invalid points.
    """
    if map_data is None:
        raise ValueError("ppMapData is required for raw-pixel alignment")

    map_arr = np.asarray(map_data)
    expected = int(img_width) * int(img_height)
    if map_arr.ndim != 2 or map_arr.shape[1] < 2:
        raise ValueError(
            f"ppMapData must be [W*H,2], got shape {map_arr.shape}"
        )
    if map_arr.shape[0] != expected:
        raise ValueError(
            f"ppMapData has {map_arr.shape[0]} entries, but the RGB image is "
            f"{img_width}x{img_height} ({expected} entries). The cached "
            "calibration was captured at a different RGB resolution; "
            "recalibrate or use images at the calibration resolution."
        )

    points_3d = np.asarray(points_3d, dtype=np.float64)
    K = np.asarray(f_intrinsic, dtype=np.float64).reshape(3, 3)
    M = np.asarray(f_calib_matrix, dtype=np.float64).reshape(4, 4)
    if np.allclose(M[:3, 3], 0) and not np.allclose(M[3, :3], 0):
        M = M.T
    R, T = M[:3, :3], M[:3, 3]

    # Scan-head frame -> RGB camera frame.
    p_cam = points_3d @ R.T + T
    z = p_cam[:, 2]
    valid_z = z > 1e-6

    u = np.full(points_3d.shape[0], np.nan, dtype=np.float64)
    v = np.full(points_3d.shape[0], np.nan, dtype=np.float64)
    u[valid_z] = K[0, 0] * (p_cam[valid_z, 0] / z[valid_z]) + K[0, 2]
    v[valid_z] = K[1, 1] * (p_cam[valid_z, 1] / z[valid_z]) + K[1, 2]

    raw = np.full((points_3d.shape[0], 2), np.nan, dtype=np.float64)
    in_raw = np.zeros(points_3d.shape[0], dtype=bool)

    valid = (
        valid_z
        & np.isfinite(u) & np.isfinite(v)
        & (u >= 0) & (u < img_width)
        & (v >= 0) & (v < img_height)
    )
    if not valid.any():
        return raw, in_raw

    ui = np.floor(u[valid]).astype(np.int64)
    vi = np.floor(v[valid]).astype(np.int64)
    idx = ui * img_height + vi
    entries = map_arr[idx]
    ru = entries[:, 0].astype(np.float64)
    rv = entries[:, 1].astype(np.float64)
    ok = (ru >= 0) & (ru < img_width) & (rv >= 0) & (rv < img_height)

    sel = np.nonzero(valid)[0][ok]
    raw[sel, 0] = ru[ok]
    raw[sel, 1] = rv[ok]
    in_raw[sel] = True
    return raw, in_raw


# --------------------------------------------------------------------------- #
# Calibration files + offline splatting
# --------------------------------------------------------------------------- #


def save_calib(
    path: str | os.PathLike,
    intrinsic: np.ndarray,
    calib: np.ndarray,
) -> None:
    np.savez(
        str(path),
        intrinsic=np.asarray(intrinsic, dtype=np.float32),
        calib=np.asarray(calib, dtype=np.float32),
    )


def load_calib(path: str | os.PathLike) -> Tuple[np.ndarray, np.ndarray]:
    data = np.load(str(path))
    return (
        np.asarray(data["intrinsic"], dtype=np.float64),
        np.asarray(data["calib"], dtype=np.float64),
    )


def points_to_organized(
    points: np.ndarray,
    f_intrinsic: np.ndarray,
    f_calib_matrix: np.ndarray,
    img_width: int,
    img_height: int,
    size: int,
    labels: np.ndarray | None = None,
    colors: np.ndarray | None = None,
    map_data: np.ndarray | None = None,
    classes: ClassConfig | None = None,
) -> Tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Splat a point cloud into ``[size,size,3]`` xyz (+label/color) maps.

    The official K/M + ``ppMapData`` is used, so the projected pixels are the
    raw RGB pixels.
    """
    points = np.asarray(points, dtype=np.float64)
    uv, in_image = project_3d_to_rgb_with_map(
        points, f_intrinsic, f_calib_matrix, map_data,
        img_width, img_height,
    )
    valid = np.isfinite(uv[:, 0]) & in_image
    u = np.floor(uv[valid, 0] * size / img_width).astype(np.int64)
    v = np.floor(uv[valid, 1] * size / img_height).astype(np.int64)
    inside = (u >= 0) & (u < size) & (v >= 0) & (v < size)
    u, v = u[inside], v[inside]
    pts = points[valid][inside]

    n = size * size
    cell = v * size + u
    count = np.bincount(cell, minlength=n).astype(np.float64)
    xyz_sum = np.zeros((n, 3), dtype=np.float64)
    for k in range(3):
        xyz_sum[:, k] = np.bincount(cell, weights=pts[:, k], minlength=n)
    xyz = np.zeros((n, 3), dtype=np.float32)
    nz = count > 0
    xyz[nz] = (xyz_sum[nz] / count[nz, None]).astype(np.float32)

    label_map = None
    if labels is not None:
        cfg = classes or load_classes()
        labels = np.asarray(labels).reshape(-1)[valid][inside]
        label_map = np.zeros(n, dtype=np.uint8)
        # Higher priority classes are written last, so they win when several
        # labelled points fall into the same 224 cell.
        for cdef in cfg.sorted_by_priority():
            if cdef.id == 0:
                continue
            sel = labels == cdef.id
            if bool(sel.any()):
                label_map[cell[sel]] = cdef.id
        label_map = label_map.reshape(size, size)

    color_map = None
    if colors is not None:
        colors = np.asarray(colors).reshape(-1, 3)[valid][inside].astype(np.float64)
        color_sum = np.zeros((n, 3), dtype=np.float64)
        for k in range(3):
            color_sum[:, k] = np.bincount(cell, weights=colors[:, k], minlength=n)
        color_map = np.zeros((n, 3), dtype=np.uint8)
        color_map[nz] = (color_sum[nz] / count[nz, None]).round().astype(np.uint8)
        color_map = color_map.reshape(size, size, 3)

    return xyz.reshape(size, size, 3), label_map, color_map


# --------------------------------------------------------------------------- #
# File readers
# --------------------------------------------------------------------------- #


def read_image_rgb(path: str | os.PathLike) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(str(path)).convert("RGB"))


def _read_pcd_manual(path: Path):
    """PCD reader for ``FIELDS x y z rgb`` binary/ascii exports."""
    with path.open("rb") as f:
        header = {}
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"unexpected EOF in PCD header: {path}")
            if line.startswith(b"#") or not line.strip():
                continue
            parts = line.decode("ascii", errors="ignore").split()
            if not parts:
                continue
            key = parts[0].upper()
            header[key] = parts[1:]
            if key == "DATA":
                break
        payload = f.read()

    fields = [s.lower() for s in header.get("FIELDS", [])]
    sizes = [int(s) for s in header.get("SIZE", [])]
    types = [s.upper() for s in header.get("TYPE", [])]
    counts = [int(s) for s in header.get("COUNT", ["1"] * len(fields))]
    n_points = int(header.get("POINTS", [len(payload) // 16])[0])
    data_kind = header.get("DATA", ["binary"])[0].lower()

    if not {"x", "y", "z"}.issubset(set(fields)):
        raise ValueError(f"unsupported PCD fields: {fields}")

    if data_kind == "ascii":
        arr = np.loadtxt(payload.decode("ascii", errors="ignore").splitlines())
        if arr.ndim == 1:
            arr = arr[None, :]
        idx = {name: fields.index(name) for name in ("x", "y", "z")}
        points = arr[:, [idx["x"], idx["y"], idx["z"]]].astype(np.float64)
        colors = None
        if "rgb" in fields and arr.shape[1] > fields.index("rgb"):
            rgb = arr[:, fields.index("rgb")].astype(np.uint32)
            colors = np.stack(
                [(rgb >> 16) & 255, (rgb >> 8) & 255, rgb & 255], axis=1
            ).astype(np.uint8)
        return points, colors, None

    np_types = {"F": "f", "U": "u", "I": "i"}
    dtype_fields = []
    for name, size, typ, count in zip(fields, sizes, types, counts):
        np_type = np_types.get(typ)
        if np_type is None:
            raise ValueError(f"unsupported PCD TYPE '{typ}' for field '{name}'")
        if count == 1:
            dtype_fields.append((name, f"<{np_type}{size}"))
        else:
            dtype_fields.append((name, f"<{np_type}{size}", (count,)))
    dtype = np.dtype(dtype_fields)
    arr = np.frombuffer(
        payload[: n_points * dtype.itemsize], dtype=dtype, count=n_points
    )

    points = np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype(np.float64)
    colors = None
    if "rgb" in fields:
        rgb = np.asarray(arr["rgb"]).reshape(-1).astype(np.uint32)
        colors = np.stack(
            [(rgb >> 16) & 255, (rgb >> 8) & 255, rgb & 255], axis=1
        ).astype(np.uint8)
    return points, colors, None



def read_pointcloud(
    path: str | os.PathLike,
    classes: ClassConfig | None = None,
):
    """Return ``(points[N,3], colors[N,3] or None, labels[N] or None)``."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".pcd", ".ply"}:
        if suffix == ".pcd":
            try:
                return _read_pcd_manual(path)
            except Exception:
                pass
        import open3d as o3d

        pcd = o3d.io.read_point_cloud(str(path))
        points = np.asarray(pcd.points, dtype=np.float64)
        colors = None
        if pcd.has_colors():
            colors = (
                np.asarray(pcd.colors) * 255.0
            ).round().clip(0, 255).astype(np.uint8)
        return points, colors, None

    if suffix == ".npy":
        arr = np.load(path)
        if arr.ndim == 1:
            arr = arr[None, :]
        points = arr[:, :3].astype(np.float64)
        colors = arr[:, 3:6].astype(np.uint8) if arr.shape[1] >= 6 else None
        labels = None
        if arr.shape[1] >= 7:
            cfg = classes or load_classes()
            labels = cfg.map_point_values(arr[:, 6])
        return points, colors, labels

    if suffix in {".txt", ".xyz"}:
        first = path.open("r", encoding="utf-8", errors="ignore").readline()
        skip = 1 if first.lstrip().startswith("//") else 0
        arr = np.loadtxt(str(path), skiprows=skip)
        if arr.ndim == 1:
            arr = arr[None, :]
        points = arr[:, :3].astype(np.float64)
        colors = arr[:, 3:6].astype(np.uint8) if arr.shape[1] >= 6 else None
        labels = None
        if arr.shape[1] >= 7:
            cfg = classes or load_classes()
            labels = cfg.map_point_values(arr[:, 6])
        return points, colors, labels

    raise ValueError(f"unsupported point cloud format: {path.suffix}")


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #


def validate_projection(
    h_device,
    points: np.ndarray,
    image_width: int,
    image_height: int,
    intrinsic: np.ndarray | None = None,
    calib: np.ndarray | None = None,
    map_data: np.ndarray | None = None,
    sample_index: int | None = None,
    sdk: VzNLSdk | None = None,
    tolerance_px: float = 1.5,
) -> dict:
    """Compare ``Find2D`` with official K/M + ppMapData."""
    sdk = sdk or VzNLSdk()
    if intrinsic is None or calib is None or map_data is None:
        intrinsic, calib, map_data = sdk.get_calib(
            h_device, image_width, image_height
        )

    uv_all, in_image = project_3d_to_rgb_with_map(
        points, intrinsic, calib, map_data, image_width, image_height
    )
    if sample_index is None:
        candidates = np.nonzero(in_image)[0]
        if candidates.size == 0:
            raise RuntimeError("no point projects inside the RGB image")
        centre = np.array([image_width / 2.0, image_height / 2.0])
        d2 = ((uv_all[candidates] - centre) ** 2).sum(axis=1)
        sample_index = int(candidates[np.argmin(d2)])
    sample_index = int(sample_index)
    p = points[sample_index]

    h_tool = sdk.create_rgb_tool(h_device)
    try:
        sdk_uv = sdk.find_2d(h_tool, *p.tolist())
    finally:
        sdk.destroy_rgb_tool(h_tool)

    manual_uv = uv_all[sample_index]
    diff = (
        float("inf")
        if sdk_uv is None
        else float(np.linalg.norm(np.asarray(sdk_uv) - manual_uv))
    )
    return {
        "sample_index": sample_index,
        "point": p.tolist(),
        "manual_uv": manual_uv.tolist(),
        "sdk_uv": None if sdk_uv is None else list(sdk_uv),
        "difference_px": diff,
        "success": diff <= tolerance_px,
    }


# --------------------------------------------------------------------------- #
# End-to-end check + offline frame helper
# --------------------------------------------------------------------------- #


def run_alignment_test(
    h_device,
    pcd_path: str | os.PathLike,
    image_path: str | os.PathLike,
    sdk_dir: str | os.PathLike | None = None,
    out_dir: str | os.PathLike = "alignment_test",
    n_samples: int = 20,
    size: int = 224,
    tolerance_px: float = 1.5,
    resolution: int = 5,
    classes_path: str | os.PathLike | None = None,
) -> dict:
    """Check official K/M + ppMapData against ``Find2D`` and save the maps."""
    from PIL import Image

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    cfg = load_classes(classes_path) if classes_path else load_classes()
    sdk = VzNLSdk(sdk_dir) if sdk_dir else VzNLSdk()
    if h_device is None:
        h_device = sdk.open_first_device(resolution=resolution)

    rgb = read_image_rgb(image_path)
    height, width = rgb.shape[:2]
    points, colors, labels = read_pointcloud(pcd_path, classes=cfg)

    intrinsic, calib, calib_map = sdk.get_calib(h_device, width, height)
    np.save(out / "calib_map.npy", calib_map)
    save_calib(out / "calib.npz", intrinsic, calib)

    uv_all, in_image = project_3d_to_rgb_with_map(
        points, intrinsic, calib, calib_map, width, height
    )
    candidates = np.nonzero(in_image)[0]
    if candidates.size == 0:
        raise RuntimeError("no point projects inside the RGB image")
    n = min(int(n_samples), int(candidates.size))
    sample_idx = candidates[
        np.linspace(0, candidates.size - 1, n).astype(np.int64)
    ]

    h_tool = sdk.create_rgb_tool(h_device)
    per_point = []
    try:
        for idx in sample_idx:
            p = points[idx]
            uv_sdk = sdk.find_2d(h_tool, *p.tolist())
            uv_manual = uv_all[idx]
            diff = (
                float("inf")
                if uv_sdk is None
                else float(np.linalg.norm(np.asarray(uv_sdk) - uv_manual))
            )
            per_point.append(
                {
                    "index": int(idx),
                    "point": p.tolist(),
                    "manual_uv": uv_manual.tolist(),
                    "sdk_uv": None if uv_sdk is None else list(uv_sdk),
                    "difference_px": diff,
                }
            )
    finally:
        sdk.destroy_rgb_tool(h_tool)
        sdk.close()

    finite = [
        r["difference_px"]
        for r in per_point
        if np.isfinite(r["difference_px"])
    ]
    matrix_stats = {
        "samples": n,
        "sdk_successes": len(finite),
        "median_px": float(np.median(finite)) if finite else None,
        "max_px": float(np.max(finite)) if finite else None,
        "success": bool(finite) and float(np.median(finite)) <= tolerance_px,
    }

    xyz_off, label_off, _ = points_to_organized(
        points, intrinsic, calib, width, height, size,
        labels=labels, colors=colors, map_data=calib_map, classes=cfg,
    )
    np.save(out / "offline_xyz.npy", xyz_off)
    if label_off is not None:
        Image.fromarray(label_off, mode="L").save(out / "offline_label.png")

    offline_info = {
        "size": size,
        "class_px": {
            cdef.name: int((label_off == cdef.id).sum())
            for cdef in cfg.classes.values()
            if cdef.id > 0 and label_off is not None
        },
    }

    verdict = (
        f"official K/M + ppMapData matches Find2D within "
        f"{matrix_stats['median_px']:.3f} px; use calib.npz + calib_map.npy "
        "for offline conversion."
        if matrix_stats["success"]
        else "matrix projection does NOT match Find2D; check the SDK "
        "resolution and ppMapData."
    )
    result = {
        "image": {"width": width, "height": height},
        "points": int(points.shape[0]),
        "calibration_source": "VZNL_GetRGBCalibParamDirect + ppMapData",
        "intrinsic": intrinsic.tolist(),
        "calib": calib.tolist(),
        "matrix_vs_sdk": matrix_stats,
        "per_point": per_point,
        "offline": offline_info,
        "verdict": verdict,
    }
    (out / "alignment_test.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[test] output: {out}")
    print(
        f"[test] matrix vs SDK: median={matrix_stats['median_px']} px, "
        f"max={matrix_stats['max_px']} px, success={matrix_stats['success']}"
    )
    print(f"[test] offline: {offline_info}")
    print(f"[test] {verdict}")
    return result


def align_frame_offline(
    image_path: str | os.PathLike,
    pcd_path: str | os.PathLike,
    calib_path: str | os.PathLike,
    map_path: str | os.PathLike,
    size: int = 224,
    classes_path: str | os.PathLike | None = None,
):
    """Offline conversion with cached official K/M + ppMapData."""
    from PIL import Image

    cfg = load_classes(classes_path) if classes_path else load_classes()
    rgb = Image.open(str(image_path)).convert("RGB")
    w, h = rgb.size
    rgb_arr = np.asarray(rgb.resize((size, size), Image.BICUBIC))

    points, colors, labels = read_pointcloud(pcd_path, classes=cfg)
    intrinsic, calib = load_calib(calib_path)
    map_data = np.load(str(map_path))
    xyz, label_map, color_map = points_to_organized(
        points, intrinsic, calib, w, h, size,
        labels=labels, colors=colors, map_data=map_data, classes=cfg,
    )
    return rgb_arr, xyz, label_map, color_map


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def _main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="VzNL RGB/point alignment helpers")
    p.add_argument("--sdk-dir", default="",
                   help="directory containing VzNLDetect.dll")
    p.add_argument("--pcd", default="", help="point cloud (.pcd/.ply/.txt/.npy)")
    p.add_argument("--image", default="", help="RGB image")
    p.add_argument("--calib", default="", help="cached calib.npz")
    p.add_argument("--calib-map", default="", help="cached calib_map.npy")
    p.add_argument("--classes", default="",
                   help="class config YAML (default: configs/classes.yaml)")
    p.add_argument("--size", default=224, type=int)
    p.add_argument("--out-xyz", default="", help="write organized xyz .npy")
    p.add_argument("--out-label", default="", help="write organized label .png")
    p.add_argument("--test", action="store_true",
                   help="online test: official K/M + map vs Find2D")
    p.add_argument("--out-dir", default="alignment_test")
    p.add_argument("--n-samples", default=20, type=int)
    p.add_argument("--tolerance-px", default=1.5, type=float)
    p.add_argument("--handle", default=0, type=int,
                   help="existing VZNLHANDLE (0 = open the first device)")
    p.add_argument("--resolution", default=5, type=int)
    args = p.parse_args()

    if args.test:
        if not (args.pcd and args.image):
            p.error("--test requires --pcd and --image")
        run_alignment_test(
            args.handle or None,
            args.pcd,
            args.image,
            sdk_dir=args.sdk_dir or None,
            out_dir=args.out_dir,
            n_samples=args.n_samples,
            size=args.size,
            tolerance_px=args.tolerance_px,
            resolution=args.resolution,
            classes_path=args.classes or None,
        )
        return

    if args.pcd and args.image and args.calib:
        if not args.calib_map:
            p.error("--calib-map is required together with --calib")
        cfg = load_classes(args.classes or None)
        rgb, xyz, label_map, color_map = align_frame_offline(
            args.image, args.pcd, args.calib, args.calib_map, args.size,
            classes_path=args.classes or None,
        )
        if args.out_xyz:
            np.save(args.out_xyz, xyz)
            print(f"saved {args.out_xyz} {xyz.shape}")
        if args.out_label and label_map is not None:
            from PIL import Image

            Image.fromarray(label_map, mode="L").save(args.out_label)
            print(f"saved {args.out_label}")
        counts = {
            cdef.name: int((label_map == cdef.id).sum())
            for cdef in cfg.classes.values()
            if cdef.id > 0 and label_map is not None
        }
        print("rgb", rgb.shape, "xyz", xyz.shape, "classes", counts)
        return

    print(
        "Online calibration:\n"
        "  sdk = VzNLSdk(r'...\\VZ_SDK\\Release')\n"
        "  h = sdk.open_first_device()\n"
        "  K, M, map_data = sdk.get_calib(h, 3120, 4096)\n"
        "  save_calib('calib.npz', K, M); np.save('calib_map.npy', map_data)\n"
        "  sdk.close()\n\n"
        "Online test:\n"
        "  python scripts/point_rgb_transpose.py --test --sdk-dir ... "
        "--pcd ... --image ...\n\n"
        "Offline:\n"
        "  python scripts/point_rgb_transpose.py --pcd ... --image ... "
        "--calib calib.npz --calib-map calib_map.npy --out-xyz xyz.npy"
    )


if __name__ == "__main__":
    _main()
