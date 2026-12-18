"""Check six RTL configurations with an independent synthetic fixture."""

from pathlib import Path
import shutil
import subprocess
import tempfile


HARDWARE = Path(__file__).resolve().parents[1] / "hardware"
SOURCES = (
    "YOLO_DIRECT_LAYER.v",
    "YOLO_WINOGRAD_LEGACY.v",
    "YOLO_WINOGRAD_FINAL.v",
    "tb_winograd_final.sv",
)
CASES = (
    ("Direct", 1, 1, 0),
    ("Aligned Winograd", 2, 1, 0),
    ("Final, product register off", 0, 1, 0),
    ("Final, one lane", 0, 1, 1),
    ("Final, two lanes", 0, 2, 1),
    ("Final, four lanes", 0, 4, 1),
)


def main():
    with tempfile.TemporaryDirectory() as work:
        for source in SOURCES:
            shutil.copyfile(HARDWARE / source, Path(work) / source)
        for label, baseline, lanes, pipeline in CASES:
            print(label, flush=True)
            subprocess.run(
                ["iverilog", "-g2012", "-s", "tb_winograd_final",
                 f"-Ptb_winograd_final.BASELINE={baseline}",
                 f"-Ptb_winograd_final.LANES={lanes}",
                 f"-Ptb_winograd_final.PIPELINED={pipeline}",
                 "-o", "check.vvp", *SOURCES],
                cwd=work, check=True, timeout=60,
            )
            subprocess.run(["vvp", "check.vvp"], cwd=work, check=True, timeout=60)


if __name__ == "__main__":
    main()
