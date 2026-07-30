import numpy as np
import pandas as pd
from pandas import DataFrame
import matplotlib.pyplot as plt
import os

# 【这里完全保持你原来的引用，一个都不改】
from utils.bayes_opt_pure_math import Bayes_Optimization_Pure_Math, rbf_kernel, expected_improvement, probability_improvement, upper_confidence_bound, rbf_kernel
from utils.bayes_opt_gpy import Bayes_Optimization_Gpy

def post_process(results, best_value, params, bayes_opt, config, output_prefix):
    # ---------------------------------------------------------
    # 修复点 1：智能解析 Config，算出 n_params (数字) 和 param_cols (名字列表)
    # ---------------------------------------------------------
    input_cfg = config["input_columns"]
    if isinstance(input_cfg, list):
        n_params = len(input_cfg)    # 算出变量个数 (例如 4)
        param_cols = input_cfg       # 拿出列名列表
    else:
        n_params = input_cfg
        param_cols = [f"P{i+1}" for i in range(n_params)]

    # ---------------------------------------------------------
    # 修复点 2：把写死的 [:4] 改成动态的 [:n_params]
    # ---------------------------------------------------------
    results["contained_before"] = results.apply(
        lambda row: [int(x) for x in row[:n_params]] in [[int(x) for x in sublist] for sublist in params], axis=1
    )

    # 计算采集函数 (保持原样)
    sigma = np.sqrt(results['variance'])
    results['ei'] = expected_improvement(results['mean'], sigma, best_value)
    results['pi'] = probability_improvement(results['mean'], sigma, best_value)
    results['ucb'] = upper_confidence_bound(results['mean'], sigma, kappa=1.96)

    # 保存采集函数结果
    output_dir = "output/data"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    output_path = f"{output_dir}/af_results_{output_prefix}.csv"
    results.to_csv(output_path, index=False) 

    # 排序选出前4名
    top_ei_points = results.nlargest(4, 'ei')
    top_pi_points = results.nlargest(4, 'pi')
    top_ucb_points = results.nlargest(4, 'ucb')
    
    # Thompson Sampling
    # 如果 config 里开启了 GPy 且模型存在
    if config.get("use_gpy", True) and hasattr(bayes_opt, 'm'):
        # 使用 iloc 切片，确保只取参数列
        thompson_raw = bayes_opt.m.posterior_samples_f(results.iloc[:, :n_params].values, size=1)
        # 给 TS 结果加上列名 "ts"
        thompson_points = pd.DataFrame(thompson_raw, columns=["ts"])
        # 将 TS 分数拼回 results
        results['ts'] = thompson_points['ts']
        # 选出 TS 前 4 名
        top_ts_points = results.nlargest(4, 'ts')
    else:
        top_ts_points = pd.DataFrame()

    print(f"Top 4 points with highest EI values:\n{top_ei_points}")
    print(f"Top 4 points with highest PI values:\n{top_pi_points}")
    print(f"Top 4 points with highest UCB values:\n{top_ucb_points}")

    # 给不同算法的推荐加权
    weights = config["acquisition_function_weights"]
    top_ei_points['weight'] = weights[0]
    top_pi_points['weight'] = weights[1]
    top_ucb_points['weight'] = weights[2]
    
    # 准备合并列表
    frames = [top_ei_points, top_pi_points, top_ucb_points]
    
    if not top_ts_points.empty:
        # 如果权重不够，就默认给 1，防止报错
        ts_weight = weights[3] if len(weights) > 3 else 1
        top_ts_points['weight'] = ts_weight
        frames.append(top_ts_points)

    # 只需要参数列和权重列
    cols_to_keep = param_cols + ['weight']
    
    # 合并
    object_function_results = pd.concat([df[cols_to_keep] for df in frames], axis=0)

    # 生成 Category 字符串 (用下划线连接看起来更清楚，你也可以改回无分隔符)
    object_function_results["category"] = object_function_results[param_cols].astype(str).agg('_'.join, axis=1)
    
    print(object_function_results["category"])
    print("count", object_function_results["category"].value_counts())

    # 统计汇总
    object_function_df = (
        object_function_results
        .groupby("category", as_index=False)
        .agg(weight_sum=("weight", "sum"), count=("category", "size"))
        .sort_values("weight_sum", ascending=False)
    )
    print("Grouped results:\n", object_function_df)
    
    object_function_df.to_csv(f"{output_dir}/object_grouped_{output_prefix}.csv", index=False)
    
    # ---------------------------------------------------------
    # 修复点 3：画图时使用 n_params (数字)，而不是 config[...]
    # ---------------------------------------------------------
    if n_params <= 10:
        # 这里的 config["input_columns"] 必须换成 n_params
        fig, axs = plt.subplots(3, n_params, figsize=(20, 25), squeeze=False)
        metrics = ['ei', 'pi', 'ucb']
        parameters = param_cols # 使用我们可以确定的列名列表

        # plot figures
        for i, metric in enumerate(metrics):
            for j, param in enumerate(parameters):
                # 散点图
                axs[i, j].scatter(results[param], results[metric], alpha=0.5)
                
                axs[i, j].set_ylabel(metric.upper(), fontsize=12)
                axs[i, j].set_title(f'{metric.upper()} vs {param}')

        plot_dir = "output/figs"
        if not os.path.exists(plot_dir):
            os.makedirs(plot_dir)
            
        plt.subplots_adjust(wspace=0.4)
        plt.savefig(f"{plot_dir}/af_results_{output_prefix}.png")
        print(f"Figures saved to {plot_dir}")