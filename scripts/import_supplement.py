"""Import the seven analysis inputs from the publisher's Supplementary Code S1."""
import argparse
import hashlib
import io
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
SHA256 = "d906b3740a699df76d6d64e3d1b8aa03377eeaf24f4df916c96d8eb6ea2402f2"
INPUTS = (
    "cache/all_damage_sweep_modal_features.npz",
    "cache/ds1_sweep_modal_features.npz",
    "cache/healthy_p2_noise_frf_audit.npz",
    "cache/p2_noise_frf_dataset.npz",
    "cache/p2_noise_modal_features.npz",
    "outputs/ds1_sweep_validation.json",
    "topology/hbta_physical_edge_list.csv",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    data = args.archive.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        parser.error("Expected the original TSP_SDHM_92616-s001.zip. Check the download.")
    with ZipFile(io.BytesIO(data)) as outer:
        packed = outer.read("TSP_SDHM_92616-s001/SDHM_92616-s001.zip")
    with ZipFile(io.BytesIO(packed)) as inner:
        files = {ROOT / name: inner.read("code_repository/hbta_physics_informed_frf/" + name)
                 for name in INPUTS}
    for path, content in files.items():
        if path.exists() and path.read_bytes() != content:
            parser.error(f"Existing file differs: {path}. Use a fresh checkout.")
    for path, content in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            with path.open("xb") as stream:
                stream.write(content)
    print("Verified all seven inputs from Supplementary Code S1.")


if __name__ == "__main__":
    main()
