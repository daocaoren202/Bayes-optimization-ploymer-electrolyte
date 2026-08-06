import numpy as np
import pandas as pd
from pandas import DataFrame
import matplotlib.pyplot as plt
import os

from utils.bayes_opt_pure_math import Bayes_Optimization_Pure_Math, rbf_kernel, expected_improvement, probability_improvement, upper_confidence_bound, rbf_kernel
from utils.bayes_opt_gpy import Bayes_Optimization_Gpy

def post_process(results, best_value, params, bayes_opt, config, output_prefix):
    input_cfg = config["input_columns"]
    if isinstance(input_cfg, list):
        n_params = len(input_cfg)    
        param_cols = input_cfg       
    else:
        n_params = input_cfg
        param_cols = [f"P{i+1}" for i in range(n_params)]

    results["contained_before"] = results.apply(
        lambda row: [int(x) for x in row[:n_params]] in [[int(x) for x in sublist] for sublist in params], axis=1
    )

    sigma = np.sqrt(results['variance'])
    results['ei'] = expected_improvement(results['mean'], sigma, best_value)
    results['pi'] = probability_improvement(results['mean'], sigma, best_value)
    results['ucb'] = upper_confidence_bound(results['mean'], sigma, kappa=1.96)

    output_dir = "output/data"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    output_path = f"{output_dir}/af_results_{output_prefix}.csv"
    results.to_csv(output_path, index=False) 

    top_ei_points = results.nlargest(4, 'ei')
    top_pi_points = results.nlargest(4, 'pi')
    top_ucb_points = results.nlargest(4, 'ucb')
    

    if config.get("use_gpy", True) and hasattr(bayes_opt, 'm'):
        thompson_raw = bayes_opt.m.posterior_samples_f(results.iloc[:, :n_params].values, size=1)
        thompson_points = pd.DataFrame(thompson_raw, columns=["ts"])
        results['ts'] = thompson_points['ts']
        top_ts_points = results.nlargest(4, 'ts')
    else:
        top_ts_points = pd.DataFrame()

    print(f"Top 4 points with highest EI values:\n{top_ei_points}")
    print(f"Top 4 points with highest PI values:\n{top_pi_points}")
    print(f"Top 4 points with highest UCB values:\n{top_ucb_points}")

    weights = config["acquisition_function_weights"]
    top_ei_points['weight'] = weights[0]
    top_pi_points['weight'] = weights[1]
    top_ucb_points['weight'] = weights[2]
    
    frames = [top_ei_points, top_pi_points, top_ucb_points]
    
    if not top_ts_points.empty:
        ts_weight = weights[3] if len(weights) > 3 else 1
        top_ts_points['weight'] = ts_weight
        frames.append(top_ts_points)

    cols_to_keep = param_cols + ['weight']
    
    object_function_results = pd.concat([df[cols_to_keep] for df in frames], axis=0)

    object_function_results["category"] = object_function_results[param_cols].astype(str).agg('_'.join, axis=1)
    
    print(object_function_results["category"])
    print("count", object_function_results["category"].value_counts())

    object_function_df = (
        object_function_results
        .groupby("category", as_index=False)
        .agg(weight_sum=("weight", "sum"), count=("category", "size"))
        .sort_values("weight_sum", ascending=False)
    )
    print("Grouped results:\n", object_function_df)
    
    object_function_df.to_csv(f"{output_dir}/object_grouped_{output_prefix}.csv", index=False)
    
    if n_params <= 10:
        fig, axs = plt.subplots(3, n_params, figsize=(20, 25), squeeze=False)
        metrics = ['ei', 'pi', 'ucb']
        parameters = param_cols 

        for i, metric in enumerate(metrics):
            for j, param in enumerate(parameters):
                axs[i, j].scatter(results[param], results[metric], alpha=0.5)
                
                axs[i, j].set_ylabel(metric.upper(), fontsize=12)
                axs[i, j].set_title(f'{metric.upper()} vs {param}')

        plot_dir = "output/figs"
        if not os.path.exists(plot_dir):
            os.makedirs(plot_dir)
            
        plt.subplots_adjust(wspace=0.4)
        plt.savefig(f"{plot_dir}/af_results_{output_prefix}.png")
        print(f"Figures saved to {plot_dir}")
