## Introduction

This project focuses on selecting optimal electrolyte composition parameters using Bayesian optimization. The prior distribution is modeled as a Gaussian process regression, which is iteratively updated based on observed values. The variables involved in this article are all discrete values.

![Bayesian Optimization Process](img/bayesian_optimization_process.drawio.svg)

> **Note**: This repository is adapted from  https://github.com/WangGroupFDU/Bayes_
optimization. 
> Modifications include adapting the code for custom input variables, extending it to support multi-objective scoring (conductivity, electrochemical window, and impedance) with domain-informed weighting, and minor improvements to output formatting.
>
> For the original implementation, please refer to the source repository above.

## Project Overview

This project conducts Bayesian optimization for electrolyte formula screening, using four acquisition functions (EI, UI, PCB, and Thompson Sampling) to evaluate and rank candidate parameters based on weighted scores. Two rounds of optimization were performed in this study; for the detailed results and their interpretation, please refer to the article.


**The optimization results of the in this work can be obtained as follows**:
First round of experiments: Run `python main.py` directly using the default config.
The subsequent round of experiments: Modify the `config.json` file by setting `epoch` to `the corresponding number of rounds` for eample(second round the `epoch` to `2`), and run `python main.py` again.

## Installation & Usage

1. Clone the repository via `git clone `
2. Install the required packages via `pip install -r requirements.txt`
3. Run the script via `python main.py` with default config.
4. The output files are located in the `output` folder.

### Obtain the Best Experimental Formula Using Your Own Files
1. Place your input files in the `input/data` folder and modify the `input_file_name` in `config.json`.
2. If your file has input and output columns different from the default setting (4 and 3 in this project), modify the `input_columns` and `output_columns` in `config.json`.
3. **We provide both a pure mathematical implementation of Bayesian optimization and a Bayesian optimization implementation based on the Gpy library**. Except for the Thompson sampling method (see  [Note](#note), as the sampling objects are different), the results are identical. You can modify the `use_gpy` parameter in `config.json` to choose the specific implementation method.

## Note:
- Bayesian optimization is implemented using both Gpy and pure mathematics. 
- The model-based prediction results are the same for both, but the results of Thompson sampling differ. 
- This is because the sampling objects are different. 
    - The former is based on the posterior distribution (excluding noise values), while the latter is based on the predicted object values.
