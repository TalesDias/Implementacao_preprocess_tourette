from pathlib import Path
from time import perf_counter
import shutil
import subprocess
import glob
import numpy as np
import os
import json


import build_nuisance_matrix as bnm

# Remember to change to diferentiate between studies
OUTPUT_PATH = "out_lou"
FSL_DIR = os.environ.get("FSLDIR")

mni_brain = os.path.join(FSL_DIR, "data", "standard", "MNI152_T1_2mm_brain.nii.gz")
mni_skull = os.path.join(FSL_DIR, "data", "standard", "MNI152_T1_2mm.nii.gz")
mni_white_prior = os.path.join(FSL_DIR, "data", "standard", "tissuepriors", "avg152T1_white.nii.gz")
mni_csf_prior   = os.path.join(FSL_DIR, "data", "standard", "tissuepriors", "avg152T1_csf.nii.gz")


def process_patient(target_dir: Path) -> None:
    
    # Discard the first 10 volumes 
    run_cmd(
        target_dir,
        [
            "fslroi",
            "func.nii.gz",
            "func_roi.nii.gz",
            "10",
            "-1"
        ]
    )

    # Generating timing files
    with open(target_dir / "func.json", "r") as f:
        data = json.load(f)
        # slicettimer takes timings relative to tr
        tr   = data["RepetitionTime"] 
        sts  = [str(st/tr) for st in data["SliceTiming"]]  

        with open(target_dir / "slice_timings.txt", "w") as f2:
            f2.write("\n".join(sts))

    # Slice time correction
    run_cmd(
        target_dir,
        [
            "slicetimer", 
            "-i", "func_roi.nii.gz", 
            "-o", "func_stc.nii.gz",
            "-r", "2.0",
            "--tcustom=slice_timings.txt"
        ]
    )

    # Register volumens for movement correction
    run_cmd(
        target_dir,
        [
            "mcflirt", 
            "-in", "func_stc.nii.gz", 
            "-out", "func_mc.nii.gz", 
            "-plots",
        ]
    )

    # Fails this patient if head movements are bigger than 3mm or 3◦
    motion_data = np.loadtxt(target_dir / "func_mc.nii.gz.par")
    
    max_rot_rad = np.max(np.abs(motion_data[:, 0:3]))
    max_rot_deg = max_rot_rad * (180.0 / np.pi)

    max_trans_mm = np.max(np.abs(motion_data[:, 3:6]))

    if max_trans_mm > 3.0 or max_rot_deg > 3.0:
        print(f">> Patient parameters above threshold.\nMax_trans:{max_trans_mm}\nMax_rot:{max_rot_deg}")
        
        result_file = target_dir / "result.txt"
        result_file.write_text(
            "Patient failed due to excessive movement, check func_mc.nii.gz.par for details"
        )   
        return "result.txt"
    else:
        print(">> Patient head movement under threshold.")
    


    # Use the mni template as a clean mask
    run_cmd(
        target_dir,
        ["bet", "orig.nii.gz", "bet.nii.gz", "-f", "0.6"]
    )

    # Get reference volume
    run_cmd(
        target_dir,
        ["fslroi", "func_mc.nii.gz", "func_ref.nii.gz", "0", "1"]
    )

    # Registering onto structural for alignment
    run_cmd(
        target_dir,
        [
            "flirt",
            "-in", "func_ref.nii.gz",
            "-ref", "bet.nii.gz",
            "-out", "func2struct.nii.gz",
            "-omat", "func2struct.mat",
            "-dof", "6",
            "-cost", "mutualinfo"  
        ]
    )

    # Initial linear registration to MNI
    run_cmd(
        target_dir,
        [
            "flirt",
            "-in", "bet.nii.gz",
            "-ref", mni_brain,
            "-out", "struct2mni_linear.nii.gz",
            "-omat", "struct2mni_linear.mat",
            "-dof", "12"
        ]
    )

    # Calculate non-linear warp
    run_cmd(
        target_dir,
        [
            "fnirt",
            "--in=orig.nii.gz",
            "--aff=struct2mni_linear.mat",
            f"--ref={mni_skull}",
            "--cout=struct2mni_nonlinear_warp.nii.gz",
            "--config=T1_2_MNI152_2mm"
        ]
    )

    # Concatenate the coregistration matrix and non-linear warp field
    run_cmd(
        target_dir,
        [
            "convertwarp",
            f"--ref={mni_skull}",
            "--premat=func2struct.mat",
            "--warp1=struct2mni_nonlinear_warp.nii.gz",
            "--out=func2mni_warp.nii.gz"
        ]
    )


    # Warp the whole 4D data to MNI
    run_cmd(
        target_dir,
        [
            "applywarp",
            "--in=func_mc.nii.gz",
            f"--ref={mni_skull}",
            "--warp=func2mni_warp.nii.gz",
            "--out=func_mni.nii.gz",
            "--interp=spline",
            "-d", "float"
        ]
    )

    # Use the mni template as a clean mask
    run_cmd(
        target_dir,
        ["fslmaths", mni_brain, "-bin", "global_mask.nii.gz"]
    )

    run_cmd(
        target_dir,
        [
            "fslmeants",
            "-i", "func_mni.nii.gz",
            "-m", "global_mask.nii.gz",
            "-o", "global_signal.txt"
        ]
    )

    # Get white mask from MNI
    run_cmd(
        target_dir,
        [
            "fslmaths",
            mni_white_prior,
            "-thr", "100",
            "-bin",
            "-ero",
            "wm_mask_pure.nii.gz"
        ]
    )

    # Extract masked white matter signal
    run_cmd(
        target_dir,
        [
            "fslmeants",
            "-i", "func_mni.nii.gz",
            "-m", "wm_mask_pure.nii.gz",
            "-o", "wm_signal.txt"
        ]
    )

    # Get CSF mask from mni
    run_cmd(
        target_dir,
        [
            "fslmaths",
            mni_csf_prior,
            "-thr", "50",
            "-bin",
            "-ero",
            "csf_mask_pure.nii.gz"
        ]
    )

    # Extract masked CSF signal
    run_cmd(
        target_dir,
        [
            "fslmeants",
            "-i", "func_mni.nii.gz",
            "-m", "csf_mask_pure.nii.gz",
            "-o", "csf_signal.txt"
        ]
    )

    bnm.build_nuisance_design_matrix(target_dir, "func_mc.nii.gz.par")

    # Actually perform the nuisance regression
    run_cmd(
        target_dir,
        [
            "fsl_glm",
            "-i", "func_mni.nii.gz",
            "-d", "nuisance_design_matrix.txt",
            "--out_res=func_residuals.nii.gz",
            "--demean"
        ]
    )


    # Ressample so that the voxels are 3x3x3mm
    run_cmd(
        target_dir,
        [
            "flirt",
            "-in", "func_residuals.nii.gz",
            "-ref", mni_brain, 
            "-applyisoxfm", "3",
            "-out", "func_3x3x3.nii.gz",
        ]
    )

    run_cmd(
        target_dir,
        [
            "fslmaths", "func_3x3x3.nii.gz",
            "-s", "2.548",
            "func_smooth.nii.gz",
            "-odt", "float"
        ]
    )

    # Calculate Temporal Mean (Checks anatomical registration boundaries)
    run_cmd(
        target_dir,
        ["fslmaths", "func_smooth.nii.gz", "-Tmean", "visual_diagnostic_mean.nii.gz"]
    )

    # Calculate Temporal Standard Deviation (Checks noise/motion cleanup effectiveness)
    run_cmd(
        target_dir,
        ["fslmaths", "func_smooth.nii.gz", "-Tstd", "visual_diagnostic_std.nii.gz"]
    )

    return "visual_diagnostic_std.nii.gz"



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
        if done_file.exists() and False:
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

