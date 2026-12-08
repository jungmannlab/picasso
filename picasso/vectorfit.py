"""
picasso.vectorfit
~~~~~~~~~~~~~~~~~

Fits spots with a vectorial PSF model, using the VectorFit library through
its Python bindings, ``vectorfit_py``. Its CPU build is ``pip install
picassosr[vectorfit]``; its GPU (CUDA) build is the ``vectorfit-py-cu12``
package, which installs the same ``vectorfit_py`` module. Both exist for
Windows and Linux only.

``vectorfit-py-cu12`` is built with CUDA 12 (driver 525 or newer). On a
driver too old for its CUDA version its GPU fit crashes the process,
so :func:`gpu_unavailable_reason` checks the binary against the driver and
the GPU before VectorFit touches the GPU. The GPU build needs the NVIDIA
driver to be imported at all, even for its CPU fit.

The vectorial model describes the PSF from the optics (numerical aperture,
emission wavelength, refractive indices) rather than from a measured
calibration, and recovers ``z`` directly for the 3D model.

The spots are fitted in batches; within a batch VectorFit parallelizes over
its own threads, or over the GPU, so no worker processes are started here.

References
----------
Droste, I. et al. "Calibration-free estimation of field-dependent
aberrations for single-molecule localization microscopy across large
fields of view." Optica 12, 1220-1229 (2025).
https://doi.org/10.1364/OPTICA.560721

:author: Thomas Bonte, 2026
"""

from __future__ import annotations

import functools
import importlib
import importlib.util
import numbers
import re
import struct
from pathlib import Path
from typing import Callable, Iterable, Iterator, Literal, NamedTuple

import numpy as np
import pandas as pd

from . import lib

#: Whether the VectorFit bindings can be imported. Probed without importing
#: them, so that importing Picasso stays fast without VectorFit.
VECTORFIT_AVAILABLE = importlib.util.find_spec("vectorfit_py") is not None

#: VectorFit device of the GPU fit: Fourier transforms in single precision,
#: as VectorFit's authors recommend ("gpu" would run them in double
#: precision).
GPU_DEVICE = "gpu-lowaccuracy"

#: Oldest NVIDIA driver of each CUDA major version (machine code built with
#: any of its minor versions runs on it, see :func:`gpu_unavailable_reason`).
_MIN_DRIVER = {11: 450, 12: 525, 13: 580}

#: Magic number of a CUDA fat binary, the container in which NVCC embeds a
#: library's GPU code: per GPU architecture, machine code (SASS) and/or PTX,
#: which the driver compiles for GPUs without machine code of their own.
_FATBIN_MAGIC = struct.pack("<I", 0xBA55ED50)
#: Kinds of fat binary entries.
_FATBIN_PTX = 1
_FATBIN_SASS = 2

#: Default convergence schedule, Vermeer's. Tighter than the defaults of
#: ``vectorfit_py.FitParams`` (1e-6, 30), which stop small boxes after a
#: single iteration, far from the optimum.
TOLERANCE = 5e-10
MAX_ITERATIONS = 20

#: Spots handed to VectorFit at once; bounds the memory of one batch and
#: sets how often progress is reported and an abort is checked.
SPOTS_PER_BATCH = 20_000

#: Fit box sizes VectorFit supports and the pupil sampling each needs: the
#: chirp-z transform requires ``box + n_pupil - 1`` to be a power of 2 or
#: three times one.
N_PUPIL = {
    5: 44,
    7: 42,
    9: 40,
    11: 54,
    13: 52,
    15: 50,
    17: 48,
    19: 46,
    21: 44,
    27: 38,
}

#: VectorFit model of each "Fit model" setting.
_MODELS = {"2D": "xy_constaberrations", "3D": "xyz_constaberrations"}

#: Optical and model settings of a VectorFit fit, with their defaults. Keys
#: are written to the metadata as they are, prefixed by "VectorFit".
#:
#: - "Fit model": "2D" (x, y, photons, bg) or "3D" (adds z).
#: - "Wavelength": peak emission wavelength (nm).
#: - "NA": numerical aperture of the objective.
#: - "Refractive index medium", "Refractive index cover slip",
#:   "Refractive index immersion": of the sample medium, the cover slip
#:   and the immersion fluid.
#: - "Refractive index immersion (nominal)": of the immersion fluid the
#:   objective is designed for (e.g. 1.52 for an oil objective used with
#:   water); None, the default, takes "Refractive index immersion".
#: - "Vertical astigmatism" (Z_2^2), "Oblique astigmatism" (Z_2^-2),
#:   "Horizontal coma" (Z_3^1), "Vertical coma" (Z_3^-1), "Spherical
#:   aberration" (Z_4^0): fixed primary aberrations (nm).
#: - "Discard outliers": drop the spots VectorFit flags as outliers (not
#:   converged, final merit more than 3 standard deviations below the
#:   batch mean, or fitted position far from the box center), as its own
#:   ``localize`` script does. ``localize.fit`` records how many were
#:   discarded in the metadata, as "VectorFit outliers discarded".
#: - "Mirror z after fitting": multiply the fitted z by -1 (3D model only).
#:   The model cannot tell z from -z (see :func:`locs_from_fits`), so
#:   which way z points depends on the setup; by default, z is VectorFit's.
#: - "Estimate aberrations": estimate the field-dependent aberrations from
#:   the spots before the fit (see ``picasso.vectorfit_aberrations``),
#:   instead of using the primary aberrations above, which are then
#:   ignored (the 3D model needs none of them). ``localize.fit`` records
#:   the estimate in the metadata, as "VectorFit estimated aberrations".
#: - "Aberration estimation spots": number of spots, selected uniformly
#:   over the field of view, the estimation uses; each global update (the
#:   fit of the aberrations) uses a random fifth of them.
#: - "Aberration estimation max total iterations": most alternations
#:   between fitting the spots and fitting the aberrations.
#: - "Aberration estimation total tolerance": the alternation stops once
#:   the summed log-likelihood of the spots changes by less than this,
#:   relative to its magnitude.
#: - "Aberration estimation max global iterations": most iterations of
#:   one global update, at least 2: the first one evaluates the starting
#:   aberrations, each further one tries a step. Its tolerance, and the
#:   tolerance and most
#:   iterations of the fits of the spots, are the fit's own convergence
#:   criterion and maximum number of iterations.
DEFAULT_PARAMETERS = {
    "Fit model": "2D",
    "Wavelength": 680.0,
    "NA": 1.5,
    "Refractive index medium": 1.406,
    "Refractive index cover slip": 1.525,
    "Refractive index immersion": 1.515,
    "Refractive index immersion (nominal)": None,
    "Vertical astigmatism": 0.0,
    "Oblique astigmatism": 0.0,
    "Horizontal coma": 0.0,
    "Vertical coma": 0.0,
    "Spherical aberration": 0.0,
    "Discard outliers": True,
    "Mirror z after fitting": False,
    "Estimate aberrations": False,
    "Aberration estimation spots": 1000,
    "Aberration estimation max total iterations": 20,
    "Aberration estimation total tolerance": 1e-6,
    "Aberration estimation max global iterations": 20,
}

#: The integer settings of the aberration estimation and their minimum.
_ESTIMATION_INTEGERS = {
    "Aberration estimation spots": 50,
    "Aberration estimation max total iterations": 1,
    "Aberration estimation max global iterations": 2,
}

#: The settings of the aberration estimation, which only apply with
#: "Estimate aberrations" (see :func:`applicable_parameters`).
_ESTIMATION_KEYS = (
    "Aberration estimation spots",
    "Aberration estimation max total iterations",
    "Aberration estimation total tolerance",
    "Aberration estimation max global iterations",
)

#: Number of VectorFit's Legendre (nodal aberration theory) coefficients
#: for ``NAT_order=1``.
_N_LEGENDRE = 13

#: What each of VectorFit's Legendre coefficients ("gammas") describes:
#: the Zernike aberration it contributes to and how that varies over the
#: normalized field coordinates (x, y in [-1, 1]; VectorFit's x is the
#: first axis of the frame, i.e. Picasso's y). Constant ones are the
#: average aberration over the field of view.
LEGENDRE_LABELS = (
    "Defocus",
    "Defocus, linear in x",
    "Defocus, linear in y",
    "Field curvature",
    "Vertical astigmatism",
    "Oblique astigmatism",
    "Astigmatism, linear: x*Z(2,2) + y*Z(2,-2)",
    "Astigmatism, linear: x*Z(2,-2) - y*Z(2,2)",
    "Astigmatism, quadratic",
    "Horizontal coma",
    "Vertical coma",
    "Coma, linear: x*Z(3,1) + y*Z(3,-1)",
    "Spherical aberration",
)

#: Metadata key ``localize.fit`` records an aberration estimate under: the
#: Legendre coefficients (nm) keyed by ``LEGENDRE_LABELS``.
ESTIMATED_ABERRATIONS_KEY = "VectorFit estimated aberrations"

#: Index of each primary aberration among the Legendre coefficients.
_PRIMARY_ABERRATIONS = {
    "Vertical astigmatism": 4,
    "Oblique astigmatism": 5,
    "Horizontal coma": 9,
    "Vertical coma": 10,
    "Spherical aberration": 12,
}

#: The aberrations that make ``z`` measurable. Without aberrations the PSF
#: is the same above and below focus, so the sign of ``z`` is undetermined
#: and a spot in focus carries no information on ``z``. Astigmatism (the
#: cylindrical lens) and spherical aberration make the two sides differ;
#: coma does not, as it mirrors the spot sideways only.
Z_ABERRATIONS = (
    "Vertical astigmatism",
    "Oblique astigmatism",
    "Spherical aberration",
)


def z_measurable(parameters: dict | None) -> bool:
    """Whether the aberrations of VectorFit ``parameters`` make ``z``
    measurable, i.e. whether one of ``Z_ABERRATIONS`` is non-zero. The 3D
    model needs this; :func:`parameters_with_defaults` rejects it
    otherwise.

    Parameters
    ----------
    parameters : dict or None
        VectorFit settings, see ``DEFAULT_PARAMETERS``; missing ones take
        their defaults.

    Returns
    -------
    measurable : bool
    """
    parameters = DEFAULT_PARAMETERS | dict(parameters or {})
    return any(parameters[key] != 0 for key in Z_ABERRATIONS)


#: Metadata key ``localize.fit`` records the number of discarded outliers
#: under.
OUTLIERS_KEY = "VectorFit outliers discarded"


def outliers_discarded(info: dict | list[dict]) -> int | None:
    """How many outliers a VectorFit fit discarded, from its metadata.

    Unlike ``lib.get_from_metadata``, a count of 0 is returned as such.

    Parameters
    ----------
    info : dict or list of dict
        Fit or localization metadata.

    Returns
    -------
    n_outliers : int or None
        None if the metadata does not come from a VectorFit fit.
    """
    for entry in [info] if isinstance(info, dict) else info[::-1]:
        if OUTLIERS_KEY in entry:
            return entry[OUTLIERS_KEY]
    return None


def _import_vectorfit():
    """Import the VectorFit bindings, with an install hint if missing or
    broken."""
    try:
        return importlib.import_module("vectorfit_py")
    except ImportError as e:
        if isinstance(e, ModuleNotFoundError) and e.name == "vectorfit_py":
            raise ImportError(
                "Fitting with VectorFit requires the optional 'vectorfit-py' "
                "package. Install it with 'pip install picassosr[vectorfit]'."
            ) from e
        # typically the GPU build without an NVIDIA driver: its library
        # links against the driver's (nvcuda.dll, libcuda.so.1)
        raise ImportError(
            f"VectorFit is installed but cannot be loaded ({e}). Its GPU "
            "build (vectorfit-py-cu12) needs an NVIDIA driver, even to fit "
            "on the CPU; without one, install the CPU build instead with "
            "'pip uninstall vectorfit-py vectorfit-py-cu12' followed by "
            "'pip install vectorfit-py'."
        ) from e


def _binary_paths() -> list[Path]:
    """The compiled files of the installed ``vectorfit_py`` package, found
    without importing it: its extension module and, on Linux, the library
    beside it that holds the GPU code (``libVectorFitter_lib.so``)."""
    spec = importlib.util.find_spec("vectorfit_py")
    if spec is None or not spec.submodule_search_locations:
        return []
    return sorted(
        path
        for directory in spec.submodule_search_locations
        if Path(directory).is_dir()
        for path in Path(directory).iterdir()
        if path.is_file()
        and re.search(r"\.(pyd|dll|dylib|so)(\.[\d.]+)?$", path.name)
    )


class _CudaBuild(NamedTuple):
    """The GPU code of VectorFit's binaries, see :func:`_cuda_build`."""

    #: CUDA version the code needs, (major, minor): that of its PTX, or of
    #: NVCC without PTX; None if neither is known.
    cuda: tuple[int, int] | None
    #: GPU architectures with machine code, as compute capabilities
    #: written as ints (86 for 8.6).
    sass: frozenset[int]
    #: GPU architectures with PTX.
    ptx: frozenset[int]


def _fatbin_entries(data: bytes) -> Iterator[tuple[int, tuple[int, int], int]]:
    """``(kind, version, arch)`` of every entry of the CUDA fat binaries
    in ``data``: ``_FATBIN_PTX`` or ``_FATBIN_SASS``, the entry's version
    ((major, minor), for PTX its ISA version) and the GPU architecture
    (e.g. 86). The PTX itself is usually compressed, so it is not read;
    the entry headers are not."""
    start = data.find(_FATBIN_MAGIC)
    while 0 <= start <= len(data) - 16:
        # container header: magic, version, header size, size of entries
        _, version, header_size, size = struct.unpack_from(
            "<IHHQ", data, start
        )
        if version == 1 and header_size == 16:
            position = start + header_size
            end = min(position + size, len(data))
            # entry header: kind, ?, header size, payload size, ...,
            # version (minor, major) at 24 and architecture at 28
            while position + 64 <= end:
                kind, _, entry_size, payload = struct.unpack_from(
                    "<HHIQ", data, position
                )
                if kind not in (_FATBIN_PTX, _FATBIN_SASS) or entry_size < 64:
                    break
                minor, major, arch = struct.unpack_from(
                    "<HHI", data, position + 24
                )
                yield kind, (major, minor), arch
                position += entry_size + payload
        start = data.find(_FATBIN_MAGIC, start + 4)


def _cuda_build(paths: Iterable[Path]) -> _CudaBuild | None:
    """The GPU code in VectorFit's binaries ``paths`` (see
    :func:`_binary_paths`); None for a CPU build.

    The two builds install the same module, ``vectorfit_py`` (with both
    installed, the one installed last wins) and neither reports which one
    it is, so the binaries themselves are read: the headers of the fat
    binaries NVCC embeds give each entry's architecture and, for PTX, its
    ISA version. PTX ISA 7.x, 8.x and 9.x came with CUDA 11, 12 and 13, and
    needs a driver of at least the CUDA version with the same minor (ISA
    8.5 needs CUDA 12.5). Without PTX, the CUDA version is that of NVCC if
    it left it in plain text."""
    sass, ptx, isa, nvcc = set(), set(), [], []
    for path in paths:
        data = Path(path).read_bytes()
        for kind, version, arch in _fatbin_entries(data):
            if kind == _FATBIN_PTX:
                ptx.add(arch)
                isa.append(version)
            else:
                sass.add(arch)
        release = re.search(
            rb"Cuda compilation tools, release (\d+)\.(\d+)", data
        )
        if release is not None:
            nvcc.append((int(release[1]), int(release[2])))
    if not sass and not ptx:
        return None
    if isa:
        major, minor = max(isa)
        cuda = (major + 4, minor)
    else:
        cuda = max(nvcc, default=None)
    return _CudaBuild(cuda, frozenset(sass), frozenset(ptx))


def _cuda_device() -> tuple[tuple[int, int], tuple[int, int]] | None:
    """The CUDA version the NVIDIA driver supports and the compute
    capability of the first GPU, the one VectorFit fits on, as
    ``numba.cuda`` reports them; None without a CUDA GPU."""
    from numba import cuda

    if not cuda.is_available():
        return None
    return (
        tuple(cuda.cudadrv.driver.driver.get_version()),
        tuple(cuda.list_devices()[0].compute_capability),
    )


@functools.cache
def gpu_unavailable_reason() -> str | None:
    """Why VectorFit cannot fit on the GPU, or None if it can.

    The checks run before VectorFit touches the GPU because its GPU build,
    on a driver too old for the CUDA it was compiled with, crashes the
    process rather than raising an error. They need the GPU build of
    VectorFit (``vectorfit-py-cu12``), a CUDA GPU it has code for, and a
    driver that runs that code. Machine code for the GPU's generation (the
    same major compute capability, at most its minor) runs on any driver of
    the CUDA major version it was built with, CUDA's minor version
    compatibility. Otherwise the driver compiles the PTX of an older
    architecture, which needs a driver of at least the PTX's CUDA version.
    Cached: the answer cannot change while Picasso runs.

    Returns
    -------
    reason : str or None
        A sentence for the user, or None if the GPU fit can run.
    """
    if not VECTORFIT_AVAILABLE:
        return (
            "VectorFit is not installed; install its GPU build with "
            "'pip install vectorfit-py-cu12'."
        )
    build = _cuda_build(_binary_paths())
    if build is None:
        # The builds share their files, so uninstalling one deletes the
        # other's too: both go before the GPU build is installed.
        return (
            "The installed VectorFit is its CPU build. Install the GPU "
            "build instead with 'pip uninstall vectorfit-py "
            "vectorfit-py-cu12' followed by 'pip install vectorfit-py-cu12'."
        )
    try:
        device = _cuda_device()
    except Exception as e:  # a broken CUDA setup
        return f"The CUDA GPU could not be queried ({e})."
    if device is None:
        return "No CUDA-capable GPU was found."
    driver, (major, minor) = device
    capability = 10 * major + minor
    native = any(
        arch // 10 == major and arch <= capability for arch in build.sass
    )
    if not native and not any(arch <= capability for arch in build.ptx):
        lowest = min(build.sass | build.ptx)
        return (
            "The GPU build of VectorFit needs a GPU of compute capability "
            f"{lowest // 10}.{lowest % 10} or higher, but the GPU has "
            f"{major}.{minor}."
        )
    if build.cuda is None:
        return None  # nothing to check the driver against
    return _driver_reason(build.cuda, native, driver, (major, minor))


def _driver_reason(
    cuda: tuple[int, int],
    native: bool,
    driver: tuple[int, int],
    capability: tuple[int, int],
) -> str | None:
    """Why the NVIDIA driver, supporting CUDA ``driver``, cannot run GPU
    code of CUDA version ``cuda`` on a GPU of compute ``capability``, or
    None if it can; ``native`` if the code has machine code for the GPU,
    else the driver compiles its PTX. See :func:`gpu_unavailable_reason`."""
    if native:
        needed = (cuda[0], 0)
        need = f"needs CUDA {needed[0]}"
        newer = (
            f"to version {_MIN_DRIVER[needed[0]]} or newer"
            if needed[0] in _MIN_DRIVER
            else f"to one supporting CUDA {needed[0]}"
        )
    else:
        needed = cuda
        need = (
            f"has no machine code for this GPU (compute capability "
            f"{capability[0]}.{capability[1]}); compiling its PTX code for "
            f"it needs CUDA {needed[0]}.{needed[1]}"
        )
        newer = f"to one supporting CUDA {needed[0]}.{needed[1]} or newer"
    if tuple(driver) >= needed:
        return None
    return (
        f"The GPU build of VectorFit {need}, but the NVIDIA driver supports "
        f"CUDA {driver[0]}.{driver[1]} only. Update the NVIDIA driver "
        f"{newer}, or fit on the CPU."
    )


def gpu_available() -> bool:
    """Whether VectorFit can fit on the GPU, see
    :func:`gpu_unavailable_reason`."""
    return gpu_unavailable_reason() is None


def check_gpu() -> None:
    """Raise a RuntimeError if VectorFit cannot fit on the GPU, saying
    why (see :func:`gpu_unavailable_reason`)."""
    reason = gpu_unavailable_reason()
    if reason is not None:
        raise RuntimeError(f"VectorFit cannot fit on the GPU. {reason}")


def parameters_with_defaults(parameters: dict | None = None) -> dict:
    """Validate VectorFit settings and fill in the missing ones.

    Parameters
    ----------
    parameters : dict or None, optional
        Any subset of ``DEFAULT_PARAMETERS``. Default None (all defaults).

    Returns
    -------
    parameters : dict
        A new dict with every key of ``DEFAULT_PARAMETERS``.

    Raises
    ------
    ValueError
        If a key is unknown or a value is out of range, or if the 3D model
        is asked for without an aberration that makes ``z`` measurable
        (see :func:`z_measurable`).
    """
    parameters = dict(parameters or {})
    unknown = set(parameters) - set(DEFAULT_PARAMETERS)
    if unknown:
        raise ValueError(
            f"Unknown VectorFit parameter(s): {', '.join(sorted(unknown))}. "
            f"Known ones are: {', '.join(DEFAULT_PARAMETERS)}."
        )
    parameters = DEFAULT_PARAMETERS | parameters
    if parameters["Fit model"] not in _MODELS:
        raise ValueError(
            f"VectorFit 'Fit model' must be one of {', '.join(_MODELS)}, "
            f"not {parameters['Fit model']!r}."
        )
    for key in (
        "Wavelength",
        "NA",
        "Refractive index medium",
        "Refractive index cover slip",
        "Refractive index immersion",
    ):
        if not parameters[key] > 0:
            raise ValueError(f"VectorFit '{key}' must be positive.")
    nominal = parameters["Refractive index immersion (nominal)"]
    if nominal is not None:
        if (
            isinstance(nominal, bool)
            or not isinstance(nominal, numbers.Real)
            or not nominal > 0
        ):
            raise ValueError(
                "VectorFit 'Refractive index immersion (nominal)' must be "
                "positive, or None for the immersion index."
            )
        parameters["Refractive index immersion (nominal)"] = float(nominal)
    if not isinstance(parameters["Mirror z after fitting"], (bool, np.bool_)):
        raise ValueError(
            "VectorFit 'Mirror z after fitting' must be True or False."
        )
    if not isinstance(parameters["Estimate aberrations"], (bool, np.bool_)):
        raise ValueError(
            "VectorFit 'Estimate aberrations' must be True or False."
        )
    for key, minimum in _ESTIMATION_INTEGERS.items():
        value = parameters[key]
        if (
            isinstance(value, bool)
            or not isinstance(value, numbers.Real)
            or not float(value).is_integer()
            or value < minimum
        ):
            raise ValueError(
                f"VectorFit '{key}' must be an integer of at least {minimum}."
            )
        parameters[key] = int(value)
    tolerance = parameters["Aberration estimation total tolerance"]
    if (
        isinstance(tolerance, bool)
        or not isinstance(tolerance, numbers.Real)
        or not 0 < tolerance < 1
    ):
        raise ValueError(
            "VectorFit 'Aberration estimation total tolerance' must be "
            "between 0 and 1."
        )
    parameters["Aberration estimation total tolerance"] = float(tolerance)
    if (
        parameters["Fit model"] == "3D"
        and not parameters["Estimate aberrations"]
        and not z_measurable(parameters)
    ):
        raise ValueError(
            "The VectorFit 3D model needs the vertical or oblique "
            "astigmatism or the spherical aberration: without them the PSF "
            "is the same above and below focus, so z cannot be measured. "
            "Set the aberration of your setup (e.g. the astigmatism of the "
            "cylindrical lens), estimate the aberrations from the data, or "
            "fit in 2D."
        )
    return parameters


def applicable_parameters(parameters: dict | None) -> dict:
    """The VectorFit settings that apply to a fit with ``parameters``,
    e.g. for its metadata: the primary aberrations only with manual
    aberrations, the estimation settings only with "Estimate aberrations",
    "Mirror z after fitting" only for the 3D model.

    Parameters
    ----------
    parameters : dict or None
        VectorFit settings, see ``DEFAULT_PARAMETERS``.

    Returns
    -------
    parameters : dict
        The validated settings without those that do not apply.
    """
    parameters = parameters_with_defaults(parameters)
    if parameters["Estimate aberrations"]:
        skip = set(_PRIMARY_ABERRATIONS)
    else:
        skip = set(_ESTIMATION_KEYS)
    if parameters["Fit model"] != "3D":
        skip.add("Mirror z after fitting")
    return {k: v for k, v in parameters.items() if k not in skip}


def supported_boxes_text() -> str:
    """The fit box sizes VectorFit supports (``N_PUPIL``) as ranges of
    odd sizes, e.g. "odd sizes from 5 to 21, or 27"."""
    runs = []
    for box in sorted(N_PUPIL):
        if runs and box == runs[-1][-1] + 2:
            runs[-1].append(box)
        else:
            runs.append([box])
    parts = [
        (
            f"from {run[0]} to {run[-1]}"
            if len(run) > 2
            else " or ".join(str(_) for _ in run)
        )
        for run in runs
    ]
    return "odd sizes " + ", or ".join(parts)


def check_box(box: int) -> None:
    """Raise a ValueError if VectorFit does not support the fit ``box``."""
    if box not in N_PUPIL:
        raise ValueError(
            f"VectorFit does not support a box size of {box}. Supported "
            f"box sizes are {supported_boxes_text()}."
        )


def fit_params(
    parameters: dict,
    *,
    box: int,
    pixelsize: float,
    image_shape: tuple[int, int],
    tolerance: float | None = None,
    max_iterations: int | None = None,
    n_threads: int = 1,
    model: str | None = None,
):
    """Build the ``vectorfit_py.FitParams`` of a fit.

    Parameters
    ----------
    parameters : dict
        VectorFit settings, see ``DEFAULT_PARAMETERS``.
    box : int
        Side length of the fitted spots (camera pixels), one of ``N_PUPIL``.
    pixelsize : float
        Effective camera pixel size (nm).
    image_shape : tuple of int
        ``(height, width)`` of the movie frames (camera pixels).
    tolerance, max_iterations : float, int or None, optional
        Convergence schedule; None picks ``TOLERANCE`` / ``MAX_ITERATIONS``.
    n_threads : int, optional
        Number of CPU threads VectorFit fits on. Default 1.
    model : str or None, optional
        VectorFit fit model, overriding the one of ``parameters["Fit
        model"]`` (e.g. "xyz_aberrations" for the aberration estimation).
        Default None.

    Returns
    -------
    params : vectorfit_py.FitParams
    """
    vectorfit_py = _import_vectorfit()
    parameters = parameters_with_defaults(parameters)
    check_box(box)
    params = vectorfit_py.FitParams(
        vectorfit_py.FitParams.get_fitmodel_from_string(
            _MODELS[parameters["Fit model"]] if model is None else model
        )
    )
    params.imgSizeY, params.imgSizeX = (int(_) for _ in image_shape)

    # optics
    params.NA = parameters["NA"]
    params.RefMed = parameters["Refractive index medium"]
    params.RefCov = parameters["Refractive index cover slip"]
    params.RefImm = parameters["Refractive index immersion"]
    nominal = parameters["Refractive index immersion (nominal)"]
    params.RefImmNom = params.RefImm if nominal is None else nominal
    params.Depth = 0
    params.Lambda = parameters["Wavelength"]
    params.PupilSize = params.NA / params.Lambda

    # sampling
    params.PixelSizeX = params.PixelSizeY = pixelsize
    params.SamplingDistanceX = params.SamplingDistanceY = pixelsize
    params.Mx = params.My = box
    params.Mz = params.K = 1  # single images, not a z-stack
    params.NPupil = N_PUPIL[box]
    params.XRange = params.YRange = pixelsize * box / 2

    # axial range, emitter and excitation model
    params.ZRange = [-800, 800]
    params.ZSpread = [-1000, 1000]
    params.ZType = vectorfit_py.ZTypeEnum.stage
    params.Excitation = vectorfit_py.ExcitationEnum.constant
    params.DipoleType = vectorfit_py.DipoleTypeEnum.free
    params.DoeType = vectorfit_py.DoeTypeEnum.none
    params.Alpha = params.Beta = 0
    params.FlagOTF = False

    # fit
    params.initialization = vectorfit_py.InitializationMethod.phasor
    params.Tollim = TOLERANCE if tolerance is None else tolerance
    params.NiterMax = (
        MAX_ITERATIONS if max_iterations is None else max_iterations
    )
    params.NumThreads = int(n_threads)
    params.Varfit = 0
    params.ReadNoiseStd = params.ReadNoiseVariance = 0
    return params


def _aberrations(vectorfit_py, orders: np.ndarray):
    """``(n, 3)`` (radial order, azimuthal order, coefficient) rows as a
    ``vectorfit_py.aberrationArray1D``."""
    aberrations = vectorfit_py.aberrationArray1D(len(orders))
    for i, (radial, azimuthal, coefficient) in enumerate(orders):
        aberration = vectorfit_py.Aberration()
        aberration.radial_order = int(radial)
        aberration.azimuthal_order = int(azimuthal)
        aberration.coefficient = float(coefficient)
        aberrations.set(aberration, (i,))
    return aberrations


def _fixed_aberrations(
    vectorfit_py, params, parameters: dict
) -> tuple[np.ndarray, np.ndarray]:
    """The constant aberrations of the fit, set by the primary aberrations
    of ``parameters``: the Legendre coefficients (``gammas``, nm) and the
    ``(n, 3)`` Zernike aberrations (radial order, azimuthal order,
    coefficient) of the model."""
    gammas = np.zeros(_N_LEGENDRE)
    for key, index in _PRIMARY_ABERRATIONS.items():
        gammas[index] = parameters[key]
    orders = np.array(params.InitialAberrationOrders, dtype=np.float64)
    # the Zernike coefficients the Legendre ones give
    orders[:, 2] = np.array(
        vectorfit_py.compute_xy_gamma_legendre(
            vectorfit_py.doubleArray1D(1),
            vectorfit_py.doubleArray1D(1),
            vectorfit_py.doubleArray1D(gammas),
            _aberrations(vectorfit_py, orders),
        )
    )[0]
    return gammas, orders


def _log_likelihood(spots: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """Per-spot Poisson log-likelihood as Picasso reports it, i.e. minus
    half the deviance against the saturated model (see
    ``localize.reduced_chi_square``)."""
    spots = spots.reshape(len(spots), -1)
    mu = np.maximum(mu.reshape(len(mu), -1), 1e-12)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_ratio = np.where(spots > 0, spots * np.log(spots / mu), 0.0)
    return -np.sum(mu - spots + log_ratio, axis=1)


def _fit_batch(
    vectorfit_py,
    spots: np.ndarray,
    roi_yx: np.ndarray,
    params,
    gammas: np.ndarray,
    orders: np.ndarray,
    result: dict,
    device: str = "cpu",
) -> None:
    """Fit one batch of spots with VectorFit on ``device`` ("cpu" or
    ``GPU_DEVICE``) and append its results to the lists in ``result`` (see
    :func:`fit_spots`)."""
    # float64 to match VectorFit's (MATLAB) double precision
    batch = np.maximum(np.asarray(spots, np.float64), 1e-3)
    fitter = vectorfit_py.Fitter(
        vectorfit_py.doubleArray4D(np.ascontiguousarray(batch[..., None])),
        vectorfit_py.doubleArray2D(np.ascontiguousarray(roi_yx)),
        params,
        device,
    )
    fitter.update_zernike_coefficients(
        vectorfit_py.doubleArray1D(gammas),
        _aberrations(vectorfit_py, orders),
    )
    fitter.init()
    fitter.update()
    # theta also holds the fixed aberrations, after the fit parameters
    theta = np.array(fitter.theta())[:, : -len(orders)]
    result["theta"].append(theta)
    result["crlb"].append(np.array(fitter.fisher_crlb()).T)
    result["iterations"].append(np.array(fitter.num_iters()))
    mu = np.array(fitter.mu())
    result["log_likelihood"].append(_log_likelihood(batch, mu))
    outlier = np.zeros(len(batch), dtype=bool)
    outlier[np.asarray(fitter.get_outliers(), dtype=np.int64)] = True
    result["outlier"].append(outlier)


def box_centers(identifications: pd.DataFrame) -> np.ndarray:
    """``(2, n)`` 1-based (y, x) of the box centers of the
    identifications (camera pixels), as VectorFit indexes the frame: its
    x axis is the first axis of the frame, Picasso's y."""
    return np.stack(
        [
            identifications["y"].to_numpy(dtype=np.float64) + 1,
            identifications["x"].to_numpy(dtype=np.float64) + 1,
        ]
    )


def fit_spots(
    spots: lib.FloatArray3D,
    identifications: pd.DataFrame,
    *,
    parameters: dict,
    pixelsize: float,
    image_shape: tuple[int, int],
    tolerance: float | None = None,
    max_iterations: int | None = None,
    n_threads: int | None = None,
    use_gpu: bool = False,
    progress: lib.Progress | Literal["console"] | None = None,
    abort_callback: Callable[[], bool] | None = None,
    gammas: np.ndarray | None = None,
) -> dict | None:
    """Fit a vectorial PSF model to each spot, on the CPU or the GPU.

    Parameters
    ----------
    spots : lib.FloatArray3D
        ``(n_spots, box, box)`` photon counts. Values below 1e-3 are
        clipped to it, since the Poisson likelihood needs a positive mean.
    identifications : pd.DataFrame
        The identifications the spots were cut from; their ``x`` / ``y``
        (the box centers) place each spot in the field of view.
    parameters : dict
        VectorFit settings, see ``DEFAULT_PARAMETERS``.
    pixelsize : float
        Effective camera pixel size (nm).
    image_shape : tuple of int
        ``(height, width)`` of the movie frames (camera pixels).
    tolerance, max_iterations : float, int or None, optional
        Convergence schedule; None picks ``TOLERANCE`` / ``MAX_ITERATIONS``.
    n_threads : int or None, optional
        CPU threads to fit on; None uses ``lib.n_workers()``.
    use_gpu : bool, optional
        Fit on the GPU (device ``GPU_DEVICE``), which needs the GPU build
        of VectorFit, see :func:`gpu_unavailable_reason`. Default False.
    progress : lib.Progress, "console" or None, optional
        Progress tracker, see ``picasso.lib.Progress``. Reports one phase,
        "Fitting spots", over the spots, advanced after every batch.
        Default None.
    abort_callback : callable or None, optional
        Checked before every batch; returning True stops the fit. Default
        None.
    gammas : np.ndarray or None, optional
        The 13 Legendre coefficients (nm, see ``LEGENDRE_LABELS``) of
        field-dependent aberrations, e.g. estimated by
        ``vectorfit_aberrations.estimate_aberrations``, used instead of
        the fixed primary aberrations of ``parameters``. Default None.

    Returns
    -------
    result : dict or None
        None if aborted. Otherwise, with one entry per spot:

        - "theta": ``(n_spots, n_parameters)`` fitted y, x (nm, relative to
          the center of the box), z (nm, 3D only, VectorFit's sign),
          photons and background (photons per pixel);
        - "crlb": ``(n_spots, n_parameters)`` their Cramer-Rao lower
          bounds, as standard deviations;
        - "iterations": iterations of each fit;
        - "log_likelihood": Poisson log-likelihood at the optimum;
        - "outlier": whether VectorFit flags the spot as an outlier.

    Raises
    ------
    RuntimeError
        If ``use_gpu`` but VectorFit cannot fit on the GPU.
    """
    if use_gpu:
        check_gpu()
    vectorfit_py = _import_vectorfit()
    parameters = parameters_with_defaults(parameters)
    box = spots.shape[-1]
    if n_threads is None:
        n_threads = lib.n_workers()
    params = fit_params(
        parameters,
        box=box,
        pixelsize=pixelsize,
        image_shape=image_shape,
        tolerance=tolerance,
        max_iterations=max_iterations,
        n_threads=n_threads,
    )
    fixed, orders = _fixed_aberrations(vectorfit_py, params, parameters)
    if gammas is None:
        gammas = fixed
    else:
        gammas = np.asarray(gammas, dtype=np.float64)
        if gammas.shape != (_N_LEGENDRE,) or not np.all(np.isfinite(gammas)):
            raise ValueError(
                f"gammas must be {_N_LEGENDRE} finite Legendre coefficients."
            )
    roi_yx = box_centers(identifications)

    n_spots = len(spots)
    keys = ("theta", "crlb", "iterations", "log_likelihood", "outlier")
    result = {key: [] for key in keys}
    with lib.tracked_progress(progress, "Fitting spots", "spot") as progress:
        lib.start_phase(progress, "Fitting spots", n_spots, unit="spot")
        for start in range(0, n_spots, SPOTS_PER_BATCH):
            if callable(abort_callback) and abort_callback():
                return None
            stop = min(start + SPOTS_PER_BATCH, n_spots)
            _fit_batch(
                vectorfit_py,
                spots[start:stop],
                roi_yx[:, start:stop],
                params,
                gammas,
                orders,
                result,
                GPU_DEVICE if use_gpu else "cpu",
            )
            progress.set_value(stop)
        progress.set_value(n_spots)
    if n_spots == 0:
        n_parameters = 5 if parameters["Fit model"] == "3D" else 4
        return {
            "theta": np.zeros((0, n_parameters)),
            "crlb": np.zeros((0, n_parameters)),
            "iterations": np.zeros(0, dtype=np.int32),
            "log_likelihood": np.zeros(0),
            "outlier": np.zeros(0, dtype=bool),
        }
    return {key: np.concatenate(value) for key, value in result.items()}


def locs_from_fits(
    identifications: pd.DataFrame,
    result: dict,
    *,
    pixelsize: float,
    em: bool,
    discard_outliers: bool = True,
    spots: np.ndarray | None = None,
    mirror_z: bool = False,
) -> pd.DataFrame:
    """Convert VectorFit results into a data frame of localizations.

    The sign of z: the PSF of an emitter at z with aberrations of even
    azimuthal order (astigmatism, spherical aberration) A is the same as at
    -z with -A. The likelihood thus has two equal maxima, and which one is
    the real orientation of the sample depends on the setup (e.g. the
    orientation of the cylindrical lens and the camera), which the fit
    cannot know. ``z`` is VectorFit's by default; ``mirror_z`` turns it
    over.

    Parameters
    ----------
    identifications : pd.DataFrame
        The identifications the spots were cut from.
    result : dict
        The output of :func:`fit_spots`.
    pixelsize : float
        Effective camera pixel size (nm), placing the box centers, which
        are in camera pixels, in nm.
    em : bool
        Whether EMCCD was used. Its excess noise doubles the variance of
        every estimate, as in the other fits.
    discard_outliers : bool, optional
        Drop the spots VectorFit flags as outliers. Default True.
    spots : np.ndarray or None, optional
        The fitted spots in photons; with them, the ``reduced_chi_square``
        column is added (see ``localize.reduced_chi_square``). Default
        None.
    mirror_z : bool, optional
        Multiply the fitted z by -1 (3D model only). Default False.

    Returns
    -------
    locs : pd.DataFrame
        The localizations, sorted by frame, with ``frame``, ``x``, ``y``,
        ``photons``, ``bg``, ``lpx``, ``lpy``, ``net_gradient``,
        ``photons_unc``, ``bg_unc``, ``log_likelihood``, ``iterations`` and
        ``reduced_chi_square`` (with ``spots``), plus ``z`` and ``lpz`` for
        the 3D model. Every length is in nm.
    """
    from .localize import _fit_statistic_columns

    pixelsize = float(pixelsize)
    if not np.isfinite(pixelsize) or pixelsize <= 0:
        raise ValueError(
            f"The camera pixel size must be positive, got {pixelsize} nm."
        )
    theta = result["theta"]
    crlb = result["crlb"] * (np.sqrt(2.0) if em else 1.0)
    is_3d = theta.shape[1] == 5
    # VectorFit fits in nm, relative to the center of the box
    x = theta[:, 1] + identifications["x"].to_numpy(np.float64) * pixelsize
    y = theta[:, 0] + identifications["y"].to_numpy(np.float64) * pixelsize
    columns = {
        "frame": identifications["frame"].to_numpy().astype(np.uint32),
        "x": x.astype(np.float32),
        "y": y.astype(np.float32),
        "photons": theta[:, -2].astype(np.float32),
        "bg": theta[:, -1].astype(np.float32),
        "lpx": crlb[:, 1].astype(np.float32),
        "lpy": crlb[:, 0].astype(np.float32),
        **lib.net_gradient_column(identifications),
    }
    if is_3d:
        # z or -z describe the data equally well (see the docstring)
        z = -theta[:, 2] if mirror_z else theta[:, 2]
        columns["z"] = z.astype(np.float32)
        columns["lpz"] = crlb[:, 2].astype(np.float32)
    columns["photons_unc"] = crlb[:, -2].astype(np.float32)
    columns["bg_unc"] = crlb[:, -1].astype(np.float32)
    columns.update(
        _fit_statistic_columns(
            spots,
            theta.shape[1],
            em,
            log_likelihood=result["log_likelihood"],
            iterations=result["iterations"],
            chi_square=None,
            variance=None,
        )
    )
    locs = pd.DataFrame(columns)
    if discard_outliers:
        locs = locs[~result["outlier"]]
    locs = locs.sort_values(by="frame", kind="quicksort")
    return locs.reset_index(drop=True)
