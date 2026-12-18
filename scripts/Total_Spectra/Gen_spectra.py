import subprocess
import sys
from pathlib import Path
import numpy as np
import Parameters as p

EXECUTABLE_SUFFIX = ".exe" if sys.platform == "win32" else ""
UNIFORM_EXE = p.BUILD_DIR / f"uniform{EXECUTABLE_SUFFIX}"
EXPONENTIAL_EXE = p.BUILD_DIR / f"exponential{EXECUTABLE_SUFFIX}"


def spectra_generation(TAU_PLUS, A_PLUS, TAU_MINUS, A_MINUS, BASELINE, DATA_DIR):
    data_dir = Path(DATA_DIR)
    uniform_output = data_dir / "uniform_spectra"
    exponential_plus_output = data_dir / "exponential_plus_spectra"
    exponential_minus_output = data_dir / "exponential_minus_spectra"

    commands = [
        [
            str(UNIFORM_EXE),
            str(p.NO_CHANNELS),
            str(BASELINE),
            str(p.NO_SPECTRA),
            str(uniform_output),
        ],
        [
            str(EXPONENTIAL_EXE),
            str(p.NO_CHANNELS),
            str(int(round(TAU_PLUS * A_PLUS))),
            str(TAU_PLUS),
            str(p.NO_SPECTRA),
            str(exponential_plus_output),
        ],
        [
            str(EXPONENTIAL_EXE),
            str(p.NO_CHANNELS),
            str(int(round(TAU_MINUS * A_MINUS))),
            str(TAU_MINUS),
            str(p.NO_SPECTRA),
            str(exponential_minus_output),
        ],
    ]

    processes = [subprocess.Popen(cmd) for cmd in commands]
    for cmd, proc in zip(commands, processes):
        retcode = proc.wait()
        if retcode != 0:
            raise subprocess.CalledProcessError(retcode, cmd)

    return uniform_output, exponential_plus_output, exponential_minus_output


def load_spectra(directory):
    directory = Path(directory)
    spectra = np.empty((p.NO_SPECTRA, p.NO_CHANNELS), dtype=np.uint32)
    for index in range(p.NO_SPECTRA):
        file_path = directory / f"spectrum{index}.bin"
        spectrum = np.fromfile(file_path, dtype="<u4")
        if spectrum.size != p.NO_CHANNELS:
            raise ValueError(
                f"Expected {p.NO_CHANNELS} channels in '{file_path}', found {spectrum.size}."
            )
        spectra[index] = spectrum
    return spectra


def build_total_spectra(DATA_DIR, save_bin=False):
    data_dir = Path(DATA_DIR)
    uniform_spectra = load_spectra(data_dir / "uniform_spectra")
    expo_plus_spectra = load_spectra(data_dir / "exponential_plus_spectra")
    expo_minus_spectra = load_spectra(data_dir / "exponential_minus_spectra")

    total_spectra = (uniform_spectra.astype(np.uint64) + expo_plus_spectra + expo_minus_spectra)
    if np.max(total_spectra) > np.iinfo(np.uint32).max:
        raise OverflowError("Combined spectrum exceeds the uint32 binary format capacity.")

    total_spectra = total_spectra.astype(np.uint32)
    gen_spectra_dir = data_dir / "GEN_SPECTRA"
    gen_spectra_dir.mkdir(parents=True, exist_ok=True)

    total_path = gen_spectra_dir / "total_spectra.npy"
    np.save(total_path, total_spectra)

    if save_bin:
        for index, spectrum in enumerate(total_spectra):
            spectrum.tofile(gen_spectra_dir / f"spectra{index}.bin")

    return total_spectra, total_path


def main(TAU_PLUS, A_PLUS, TAU_MINUS, A_MINUS, BASELINE, DATA_DIR, save_bin=False):
    print("Generating spectra...")
    uniform_output, exponential_plus_output, exponential_minus_output = spectra_generation(TAU_PLUS, A_PLUS, TAU_MINUS, A_MINUS, BASELINE, DATA_DIR)
    print("Building combined spectra...")
    _, total_path = build_total_spectra(DATA_DIR, save_bin=save_bin)
    print("Spectra generated and saved to:")
    print(f"  Uniform spectra:          {uniform_output}")
    print(f"  Exponential plus spectra: {exponential_plus_output}")
    print(f"  Exponential minus spectra:{exponential_minus_output}")
    print(f"  Combined spectra (.npy):  {total_path}")