import os
import numpy as np
import pandas as pd

def build_nuisance_design_matrix(target_dir, origin_name):
    """
    Builds the complete General Linear Model (GLM) nuisance matrix matching 
    Zhang et al. (2025): Friston 24 + Global + WM + CSF + FD Censoring.
    """
    print(f"[{target_dir}] Assembling nuisance design matrix...")
    
    # 1. Load the original 6 motion parameters from mcflirt (.par file)
    # The columns are usually: rot_x, rot_y, rot_z, trans_x, trans_y, trans_z
    par_file = os.path.join(target_dir, origin_name)
    motion_6 = np.loadtxt(par_file)
    
    # --- Compute Friston 24 Parameters ---
    # R: current parameters (6)
    R = motion_6
    
    # R^2: current squared (6)
    R_sq = motion_6 ** 2
    
    # R_prev: lagged by 1 timepoint (6)
    # The first volume has no previous volume, so we backfill/pad with zeros
    R_prev = np.vstack([np.zeros((1, 6)), motion_6[:-1, :]])
    
    # R_prev^2: lagged squared (6)
    R_prev_sq = R_prev ** 2
    
    # Concatenate horizontally to form the Friston 24 matrix (shape: N_volumes x 24)
    friston_24 = np.hstack([R, R_sq, R_prev, R_prev_sq])
    
    # --- Compute Framewise Displacement (FD) & Censoring Regressors ---
    # Standard Power et al. (2012) formulation: sum of absolute differences of backward differences
    # Rotations (first 3 columns in FSL) are converted from radians to mm using a 50mm head radius
    motion_diff = np.vstack([np.zeros((1, 6)), np.diff(motion_6, axis=0)])
    motion_diff[:, :3] = motion_diff[:, :3] * 50.0  # Convert radians to mm translation equivalent
    fd = np.sum(np.abs(motion_diff), axis=1)
    
    # Save FD values for auditing/logging if needed
    np.savetxt(os.path.join(target_dir, "framewise_displacement.txt"), fd, fmt="%.4f")
    
    # Find volumes with excessive motion (FD > 0.5 mm)
    bad_volumes = np.where(fd > 0.5)[0]
    print(f"[{target_dir}] Found {len(bad_volumes)} volumes with FD > 0.5 mm to censor.")
    
    # Build the scrubbing/censoring dummy columns (One-Hot Encoding)
    # Each bad volume gets its own dedicated column containing a '1' at that specific volume index
    censor_columns = []
    for val in bad_volumes:
        col = np.zeros(len(fd))
        col[val] = 1.0
        censor_columns.append(col)
        
    # --- Load Tissue Signals ---
    global_sig = np.loadtxt(os.path.join(target_dir, "global_signal.txt")).reshape(-1, 1)
    wm_sig = np.loadtxt(os.path.join(target_dir, "wm_signal.txt")).reshape(-1, 1)
    csf_sig = np.loadtxt(os.path.join(target_dir, "csf_signal.txt")).reshape(-1, 1)
    tissue_signals = np.hstack([global_sig, wm_sig, csf_sig])
    
    # --- Compile Everything into One DataFrame ---
    # Combine Friston 24 and Tissue Signals
    base_matrix = np.hstack([friston_24, tissue_signals])
    
    # Give columns standard names for easier debugging
    col_names = [f"Friston_{i+1}" for i in range(24)] + ["Global_Signal", "WM_Signal", "CSF_Signal"]
    df = pd.DataFrame(base_matrix, columns=col_names)
    
    # Append the censoring columns if bad volumes exist
    if len(censor_columns) > 0:
        censor_df = pd.DataFrame(np.array(censor_columns).T, columns=[f"Censor_Vol_{v}" for v in bad_volumes])
        df = pd.concat([df, censor_df], axis=1)
        
    # 5. Save out the final matrix as a space-separated text file (no header, no index)
    # FSL requires raw numeric matrices without text labels
    matrix_output_path = os.path.join(target_dir, "nuisance_design_matrix.txt")
    np.savetxt(matrix_output_path, df.values, fmt="%.6f")
    
    print(f"[{target_dir}] Design matrix created successfully. Matrix size: {df.shape}")
    return matrix_output_path