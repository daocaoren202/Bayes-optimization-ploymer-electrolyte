from utils.load_input_data import load_config, mean_variance_scaler_custom
from utils.bayes_opt_pure_math import Bayes_Optimization_Pure_Math, rbf_kernel
from utils.bayes_opt_gpy import Bayes_Optimization_Gpy
from utils.load_input_data import Load_Input_Data
from utils.post_process import post_process
import pandas as pd
import numpy as np
import os


# Not in package form, but as a module
def create_dataframe_with_dynamic_columns(all_points, column_names=None):
    """
    Args:
        all_points: NumPy array containing data.
    Returns:
        pandas.DataFrame or None (if all_points is empty).
    """
    if all_points is None or all_points.size == 0:
        return None

    n_cols = all_points.shape[1]
    if column_names and len(column_names) == n_cols:
        columns = column_names
    else:
        columns = [f"P{i+1}" for i in range(n_cols)]
    results = pd.DataFrame(all_points, columns=columns)
    return results

# 1. Load data
# Using class
def main():
    config = load_config()
    file_name = config["input_file_name"]
    if config["exp_round"] !=0:
        name, ext = os.path.splitext(config["input_file_name"])
        file_name = f"{name}_round{config['exp_round']}{ext}"
    output_prefix, _ = os.path.splitext(file_name)
    # 1. Load input data
    data_loader = Load_Input_Data(config=config,file_name=file_name)
    params = data_loader.params
    new_targets = data_loader.new_targets
    all_points = data_loader.all_points
    input_col_names = config.get("input_columns", [])
    if len(new_targets.shape) > 1 and new_targets.shape[1] > 1:
        print("Multi-objective detected: Mixing Relative (Cond/Win) & Absolute (Imp)")
        
        # 1. Data extraction
        cond = new_targets[:, 0].astype(float)
        window = new_targets[:, 1].astype(float)
        impedance = new_targets[:, 2].astype(float)
        
        # 2. Define relative normalization function
        #  Function: Stretch the current data to between 0~1
        def norm_relative(x): 
            return (x - x.min()) / (x.max() - x.min() + 1e-6)

        # 3. Calculation of score
        
        # --- Conductivity (relative normalization) ---
        # The highest value in the current batch of data is 1.0, and the lowest value is 0.0
        norm_cond = norm_relative(cond)
        
        # --- Window (relative normalization) ---
        # The widest value in current batch of data is 1.0, and the narrowest value is 0.0
        norm_window = norm_relative(window)
        
        # --- Impedance ( physical boundaries + penalty points) ---
        RCT_THRESHOLD = 1000.0
        # logic：(1000 - Rct) / 1000
        # 0ohm=1，1000ohm=0，1200ohm=-0.2
        norm_impedance = (RCT_THRESHOLD - impedance) / RCT_THRESHOLD
        
        # 4.weighted sum
        # weight：Cond(1.0), Window(1.0), Rct(2.0)
        # Because the first two are relative (there must be a perfect score of 1.0), Rct is absolute. Giving Rct a high weight can suppress bad pixels.
        combined_score = (1.0 * norm_cond) + (1.0 * norm_window) + (2.0 * norm_impedance)
        
        # 5. Hard Veto
        penalty_mask = impedance > RCT_THRESHOLD
        if np.any(penalty_mask):
            num_bad = np.sum(penalty_mask)
            print(f"⚠️ Warning: Found {num_bad} samples > 1000 Ohm. Applying penalty -10.0.")
            combined_score[penalty_mask] = -10.0
            
        # 6. Assign the calculated scores back
        new_targets = combined_score.reshape(-1, 1)
        
        # Debug print
        print("\n--- Score Debug ---")
        for i in range(len(combined_score)):
            print(f"Sample {i}: C(Rel)={norm_cond[i]:.2f}, W(Rel)={norm_window[i]:.2f}, R(Abs)={norm_impedance[i]:.2f} -> Total={combined_score[i]:.4f}")
        print("---------------------------\n")
    results = create_dataframe_with_dynamic_columns(all_points, column_names=input_col_names)
    # 2. Optimize using Bayes_Optimization
    if config.get("use_gpy", True):
        bayes_opt = Bayes_Optimization_Gpy(results)
    else:
        bayes_opt = Bayes_Optimization_Pure_Math(results)
    bayes_opt.define_model(params, new_targets)
    # 3. Predict data points and post-process
    means, variances = bayes_opt.predict_points(all_points)
    results["mean"] = means
    results["variance"] = variances.diagonal()
    best_value = new_targets.max()
    first_col_name = input_col_names[0] if input_col_names else "P1"
    if first_col_name in results.columns:
        results[first_col_name] = results[first_col_name].round().astype(int)
    post_process(results, best_value, params, bayes_opt,config,output_prefix)
    print(f"Execution finished! Results saved to output folder with prefix: {output_prefix}")


if __name__ == "__main__":
    main()
