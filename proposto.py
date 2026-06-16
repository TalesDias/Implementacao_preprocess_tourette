from pathlib import Path
from time import perf_counter
import shutil
import subprocess
import glob


# Remember to change to diferentiate between studies
OUTPUT_PATH = "out_proposto"

def process_patient(target_dir: Path) -> str:

    # Run bet skull stripping
    run_cmd(
        target_dir,
        ["bet", "orig.nii.gz", "bet.nii.gz", "-f", "0.6"]
    )

    # Run fslsplit
    vols_dir = target_dir / "vols"
    vols_dir.mkdir(exist_ok=True)
    run_cmd(
        target_dir, 
        ["fslsplit", "func.nii.gz", "vols/vol_", "-t"]
    )
    
    # Copy the specific volume file
    src_file = vols_dir / "vol_0080.nii.gz"
    dst_file = target_dir / "vol_0080.nii.gz"
    shutil.copy(src_file, dst_file)

    # Creating folders for registering
    registered_dir = target_dir / "registered"
    registered_dir.mkdir(exist_ok=True)

    c_regs_dir = target_dir / "c_regs"
    c_regs_dir.mkdir(exist_ok=True)

    # Registering volumes on the middle volume
    start = perf_counter()
    flirt_cmd = """
    for v in vols/*.nii.gz; do
        base=$(basename "$v" .nii.gz)
        flirt \
            -in "$v" \
            -ref vol_0080.nii.gz \
            -out "registered/${base}_reg.nii.gz" \
            -omat "c_regs/${base}.mat" \
            -dof 6 \
            -interp trilinear
    done
    """
    run_cmd(target_dir, flirt_cmd, bash=True, verbose=False)
    end = perf_counter()
    print(f">> Registration time: {end - start:.3f} seconds.")

    # Merging the volumes
    reg_files = sorted(glob.glob(str(target_dir / "registered" / "*_reg.nii.gz")))
    run_cmd(
        target_dir,
        ["fslmerge", "-t", "registered_func.nii.gz"] + reg_files,
        verbose=False
    )

    # Run flirt registration on structural image
    run_cmd(
        target_dir,
        [
            "flirt",
            "-in", "bet.nii.gz",
            "-ref", "registered_func.nii.gz",
            "-out", "high_reg_func.nii.gz",
            "-omat", "high_reg_func.mat",
            "-dof", "6"
        ]
    )

    # Creating a mask
    run_cmd(
        target_dir,
        ["fslmaths", "func.nii.gz", "-mas", "high_reg_func.nii.gz", "masked_func.nii.gz"]
    )

    # Performing slice time correction
    run_cmd(
        target_dir,
        ["slicetimer", "-i", "masked_func.nii.gz", "-o", "stc_func.nii.gz"]
    )

    # registration for motion correction in 4D
    run_cmd(
        target_dir,
        ["mcflirt", "-in", "masked_func.nii.gz", "-out", "mc_func.nii.gz", "-plots"]
    )

    # Smoothing
    run_cmd(
        target_dir,
        ["fslmaths", "mc_func.nii.gz", "-s", "2.55", "smooth_func.nii.gz"]
    )

    # High pass filter
    run_cmd(
        target_dir,
        ["fslmaths", "smooth_func.nii.gz", "-bptf", "25", "-1", "func_hp.nii.gz"]
    )

    # Calculate Temporal Mean (Checks anatomical registration boundaries)
    run_cmd(
        target_dir,
        ["fslmaths", "func_hp.nii.gz", "-Tmean", "visual_mean.nii.gz"]
    )

    # Calculate Temporal Standard Deviation (Checks noise/motion cleanup effectiveness)
    run_cmd(
        target_dir,
        ["fslmaths", "func_hp.nii.gz", "-Tstd", "visual_std.nii.gz"]
    )

    return "visual_std.nii.gz"


def run_cmd(cwd, cmd, bash = False, verbose = True):
    if verbose:
        if bash:
            print(f">> Running (bash): {cmd}")
        else:
            print(f">> Running: {' '.join(cmd)}")

    if bash:
        cmd = ["bash", "-c", cmd]

    result = subprocess.run(
        cmd,
        cwd=cwd,
        text=True,
        capture_output=True
    )

    if result.returncode != 0:
        error_msg = f"\n{'='*70}\n"
        error_msg += f"Command FAILED with return code {result.returncode}\n"
        error_msg += f"Working directory: {cwd}\n"
        error_msg += f"Command: {' '.join(cmd)}\n"
        if result.stdout:
            error_msg += f"\nStdout:\n{result.stdout}\n"
        if result.stderr:
            error_msg += f"\nStderr:\n{result.stderr}\n"
        error_msg += f"{'='*70}\n"

        raise RuntimeError(error_msg)


def process_dataset(input_root: Path, output_root: Path) -> None:
    if not input_root.exists() or not input_root.is_dir():
        raise FileNotFoundError(f"Input folder not found: {input_root}")

    for patient_dir in sorted(input_root.iterdir()):
        if not patient_dir.is_dir():
            continue

        target_dir = output_root / patient_dir.name
        target_dir.mkdir(parents=True, exist_ok=True)

        done_file = target_dir / "DONE.txt"
        if done_file.exists():
            print(f"Skipping: {patient_dir.name} already done.")
            continue

        #Check if necessary files exist
        functional_file = patient_dir / "func.nii.gz"
        info_file       = patient_dir / "func.json"
        structural_file = patient_dir / "orig.nii.gz"
        
        if (not functional_file.exists()) or (not info_file.exists()) or (not structural_file.exists()):
            print(f"WARNING: Missing files for {patient_dir.name}, skipping")
            continue    

        else:
            shutil.copy(functional_file, target_dir / "func.nii.gz")
            shutil.copy(info_file, target_dir / "func.json")
            shutil.copy(structural_file, target_dir / "orig.nii.gz")

            print("Processing patient:", patient_dir.name)
            res_name = process_patient(target_dir)
            res_suffix = "".join(Path(res_name).suffixes)
            
            res_dest_file = output_root / (patient_dir.name + "_RES" + res_suffix)
            shutil.copy(target_dir / res_name, res_dest_file)

            done_file.touch()


def main() -> None:
    base = Path(__file__).resolve().parent
    dataset_root = "Dataset_mini"
    input_root = base / dataset_root
    output_root = base / (OUTPUT_PATH + "_" + dataset_root)

    print(f"Reading from: {input_root}")
    print(f"Writing results to: {output_root}")
    start = perf_counter()
    process_dataset(input_root, output_root)
    end = perf_counter()
    print(f"Done. Processing time: {end - start:.3f} seconds.")

if __name__ == "__main__":
    main()
