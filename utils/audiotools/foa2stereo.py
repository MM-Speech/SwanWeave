#!/usr/bin/env python3
"""Decode SwanWeave FOA [W,Y,Z,X] to binaural headphone audio using HRTFs.

World coordinates: +x right, +y up, -z front.
FOA channels: W omnidirectional, Y left, Z up, X front; W gain is 1/sqrt(2).
A first-order least-squares HRTF projection supplies a left/right FIR for every
FOA channel, including Z. This is not the old horizontal stereo downmix.

Usage:
    python utils/audiotools/foa2stereo.py input_foa.flac
    python utils/audiotools/foa2stereo.py input_foa.flac --sofa /path/to/hrtf.sofa

The default MIT KEMAR normal-pinna SOFA is downloaded once to the user cache.
HRTF data: Bill Gardner and Keith Martin, MIT Media Lab (1994/1995).
https://sound.media.mit.edu/resources/KEMAR.html
Dependencies: numpy, scipy, soundfile, h5py.
"""

import argparse
from pathlib import Path
import sys

import numpy as np
import soundfile as sf

# Keep the documented direct-file command usable outside the project directory.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.binaural import default_sofa_path, load_binaural_filters, foa_to_stereo


def convert_file(
    input_path: str | Path,
    output_path: str | Path | None = None,
    *,
    sofa_path: str | Path | None = None,
) -> Path:
    """Save binaural WAV; apply one shared scale only to avoid clipping."""
    input_path = Path(input_path)
    output_path = (Path(output_path) if output_path is not None
                   else input_path.with_name(input_path.stem + "_stereo.wav"))
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Output must be different from the input file")
    if output_path.suffix.lower() != ".wav":
        raise ValueError("Output must have a .wav extension")

    foa, sample_rate = sf.read(input_path, dtype="float32", always_2d=True)
    stereo = foa_to_stereo(foa, sample_rate, sofa_path)
    peak = float(np.max(np.abs(stereo)))
    if peak > 1.0:
        stereo *= 0.99 / peak
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_path, stereo, sample_rate, subtype="PCM_24")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Input four-channel SwanWeave FOA audio")
    parser.add_argument("-o", "--output", type=Path, help="Output WAV; default: <input_stem>_stereo.wav")
    parser.add_argument("--sofa", type=Path, help="Local SimpleFreeFieldHRIR SOFA; default: cached MIT KEMAR")
    args = parser.parse_args()
    try:
        output_path = convert_file(args.input, args.output, sofa_path=args.sofa)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(output_path)


if __name__ == "__main__":
    main()
