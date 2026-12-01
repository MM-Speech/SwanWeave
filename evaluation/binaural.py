"""Four-channel HRTF binaural decoding shared by evaluation and listening.

World axes: +x right, +y up, -z front. FOA order: W,Y,Z,X; W gain 1/sqrt(2).
First-order least-squares projection of measured HRIRs retains all four channels.
Default HRTF: MIT KEMAR normal pinna, downloaded once into the user cache.
Data: Bill Gardner and Keith Martin, MIT Media Lab (1994/1995).
https://sound.media.mit.edu/resources/KEMAR.html
Dependencies: numpy, scipy, h5py.
"""

import math
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen

import numpy as np
from scipy.signal import oaconvolve, resample_poly


SOFA_FILENAME = "mit_kemar_normal_pinna.sofa"
SOFA_URL = f"https://sofacoustics.org/data/database/mit/{SOFA_FILENAME}"


def default_sofa_path() -> Path:
    """Cache only the HRTF data; no project files or audio are changed."""
    cache_root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    path = cache_root / "swanweave" / "hrtf" / SOFA_FILENAME
    if path.is_file():
        return path
    with urlopen(SOFA_URL, timeout=60) as response:
        data = response.read()
    if not data.startswith(b"\x89HDF\r\n\x1a\n"):
        raise ValueError("The downloaded HRTF is not a SOFA/HDF5 file")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def attribute_text(value) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def load_binaural_filters(sample_rate: int, sofa_path: str | Path | None = None) -> np.ndarray:
    """Fit measured HRIRs to the project's FOA basis; return [4, 2, taps]."""
    if not isinstance(sample_rate, (int, np.integer)) or sample_rate <= 0:
        raise ValueError("Sample rate must be a positive integer")
    try:
        import h5py
    except ImportError as error:
        raise RuntimeError("SOFA loading requires h5py: pip install h5py") from error

    path = Path(sofa_path).expanduser() if sofa_path is not None else default_sofa_path()
    with h5py.File(path, "r") as sofa:
        convention = attribute_text(sofa.attrs.get("SOFAConventions", ""))
        if convention != "SimpleFreeFieldHRIR":
            raise ValueError("Expected a SimpleFreeFieldHRIR SOFA file")
        hrir = np.asarray(sofa["Data.IR"], dtype=np.float64)
        positions = np.asarray(sofa["SourcePosition"], dtype=np.float64)
        rates = np.unique(np.asarray(sofa["Data.SamplingRate"]))
        position_type = attribute_text(sofa["SourcePosition"].attrs.get("Type", "spherical"))
        units = attribute_text(sofa["SourcePosition"].attrs.get("Units", "degree, degree, metre"))
        if hrir.ndim != 3 or hrir.shape[1] != 2 or hrir.shape[2] == 0:
            raise ValueError("SOFA Data.IR must have shape [directions, 2 ears, taps]")
        if positions.shape != (len(hrir), 3):
            raise ValueError("SOFA SourcePosition must match the HRIR directions")
        if len(rates) != 1 or not np.isfinite(rates[0]) or rates[0] <= 0:
            raise ValueError("SOFA must use one positive sampling rate")
        hrtf_rate = int(round(float(rates[0])))
        if not np.all(np.isfinite(hrir)) or not np.all(np.isfinite(positions)):
            raise ValueError("SOFA contains non-finite HRIRs or positions")

        # These positions are interpreted in the standard listener frame.
        for name, expected in (
            ("ListenerPosition", [0.0, 0.0, 0.0]),
            ("ListenerView", [1.0, 0.0, 0.0]),
            ("ListenerUp", [0.0, 0.0, 1.0]),
        ):
            if name in sofa and not np.allclose(np.asarray(sofa[name]), expected, atol=1e-6):
                raise ValueError("SOFA must use an origin-centred, x-forward, z-up listener")
        if "Data.Delay" in sofa and not np.allclose(np.asarray(sofa["Data.Delay"]), 0.0, atol=1e-8):
            raise ValueError("Use SOFA HRIRs with delays embedded in Data.IR; separate Data.Delay is unsupported")

        if "ReceiverPosition" in sofa:
            receiver = np.asarray(sofa["ReceiverPosition"], dtype=np.float64)
            while receiver.ndim > 2:
                receiver = receiver[..., 0]
            receiver_type = attribute_text(sofa["ReceiverPosition"].attrs.get("Type", "cartesian"))
            if receiver_type != "cartesian" or receiver.shape != (2, 3):
                raise ValueError("SOFA receivers must use two cartesian ear positions")
            if not np.all(np.isfinite(receiver)) or np.isclose(receiver[0, 1], receiver[1, 1]):
                raise ValueError("SOFA must distinguish left and right receiver positions")
            # SOFA +y is left: receiver ordering need not already be left/right.
            hrir = hrir[:, np.argsort(-receiver[:, 1]), :]

    if position_type == "spherical":
        angle_units = units.split(",")[0].strip().lower()
        if angle_units.startswith("degree"):
            azimuth, elevation = np.deg2rad(positions[:, :2]).T
        elif angle_units.startswith("radian"):
            azimuth, elevation = positions[:, :2].T
        else:
            raise ValueError("SOFA spherical angles must use degrees or radians")
        directions = np.column_stack((
            np.cos(elevation) * np.cos(azimuth),
            np.cos(elevation) * np.sin(azimuth),
            np.sin(elevation),
        ))
    elif position_type == "cartesian":
        lengths = np.linalg.norm(positions, axis=1, keepdims=True)
        if np.any(lengths <= 0):
            raise ValueError("SOFA source directions cannot be at the listener")
        directions = positions / lengths
    else:
        raise ValueError(f"Unsupported SOFA source position type: {position_type}")

    # SOFA axes [front, left, up] = world [-z, -x, +y].
    # This exactly matches the renderer's [W,Y,Z,X] gains, including W scaling.
    basis = np.column_stack((
        np.full(len(directions), 1.0 / math.sqrt(2.0)),
        directions[:, 1],
        directions[:, 2],
        directions[:, 0],
    ))
    coefficients, _, rank, _ = np.linalg.lstsq(basis, hrir.reshape(len(hrir), -1), rcond=None)
    if rank != 4:
        raise ValueError("HRTF measurements must span horizontal and vertical directions")
    filters = coefficients.reshape(4, 2, hrir.shape[-1])
    if not np.any(np.abs(filters[2]) > 1e-10):
        raise ValueError("The HRTF data has no vertical response for the Z channel")

    if sample_rate != hrtf_rate:
        divisor = math.gcd(sample_rate, hrtf_rate)
        filters = resample_poly(filters, sample_rate // divisor, hrtf_rate // divisor, axis=-1)
        # An FIR's coefficients are summed, not played as an ordinary waveform.
        filters *= hrtf_rate / sample_rate
    return filters.astype(np.float32)


def _convolve(foa, filters):
    stereo = np.zeros((len(foa) + filters.shape[-1] - 1, 2), dtype=np.float32)
    for channel in range(4):
        for ear in range(2):
            stereo[:, ear] += oaconvolve(foa[:, channel], filters[channel, ear], mode="full")
    if not np.isfinite(stereo).all():
        raise ValueError("Binaural decoding produced NaN or Inf")
    return stereo


class BinauralDecoder:
    """Reusable linear decoder; cache the four-channel FIRs per sample rate.

    Four-channel inputs are SwanWeave WYZX FOA, with world -z front and +y up.
    Native L/R stereo passes through without filtering. Keep the full HRIR tail.
    No peak/loudness normalization, additional room RIR or signal time alignment.
    """

    def __init__(self, sofa_path=None):
        self.sofa_path = Path(sofa_path).expanduser() if sofa_path is not None else None
        self._filters = {}

    def decode(self, audio, sample_rate):
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim != 2 or audio.shape[1] not in (2, 4) or len(audio) == 0:
            raise ValueError("Expected nonempty [samples, 4] WYZX FOA or [samples, 2] L/R stereo")
        if not np.isfinite(audio).all():
            raise ValueError("Input audio contains NaN or Inf")
        if not isinstance(sample_rate, (int, np.integer)) or sample_rate <= 0:
            raise ValueError("Sample rate must be a positive integer")
        if audio.shape[1] == 2:
            return audio
        if sample_rate not in self._filters:
            if self.sofa_path is None:
                self.sofa_path = default_sofa_path()
            self._filters[sample_rate] = load_binaural_filters(sample_rate, self.sofa_path)
        return _convolve(audio, self._filters[sample_rate])


def foa_to_stereo(foa, sample_rate=44100, sofa_path=None):
    """Decode four-channel WYZX FOA to binaural L/R, including the HRIR tail."""
    foa = np.asarray(foa)
    if foa.ndim != 2 or foa.shape[1] != 4:
        raise ValueError(f"Expected four FOA channels in W,Y,Z,X order, got {foa.shape}")
    return BinauralDecoder(sofa_path).decode(foa, sample_rate)
