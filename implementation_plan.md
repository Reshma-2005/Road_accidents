# Execute ML Pipeline

The goal is to fix issues in the codebase, provide the missing configuration, and execute the machine learning pipeline in the correct logical sequence.

## User Review Required

> [!IMPORTANT]
> The dataset `US_Accidents_March23.csv` is extremely large (~3GB). Processing the entire dataset and training on it will take a significant amount of time. I propose using `--row-limit 100000` during preprocessing and limiting the training epochs to `5` to ensure the pipeline runs in a reasonable timeframe for testing. If you want to run on the full dataset, please let me know, and I will adjust the commands accordingly.

## Open Questions

- Is the `outputs/model.pt` path for the model checkpoint acceptable, or do you have a preferred naming convention?
- Do you want me to limit the data processing to 100,000 rows, or run the full 3GB dataset? 

## Proposed Changes

### Configuration
We need to create a `config.yaml` file, as the codebase relies on it but it is currently missing.

#### [NEW] [config.yaml](file:///d:/final_demo/config.yaml)
- Will contain dataset configurations, preprocessing thresholds, model hyperparameters, and output directory settings.

### Pipeline Fixes

#### [MODIFY] [train.py](file:///d:/final_demo/train.py)
- **Fix Imports**: Replace `from src.<module> import ...` with `from <module> import ...` since all files are in the root directory.
- **Fix Config Issue**: `explain_deepshap.py` and `feature_importance.py` expect `cfg["model"]["in_channels"]` to exist in the saved checkpoint config. I will add `cfg["model"]["in_channels"] = in_channels` just before saving the checkpoint in `train.py`.

## Verification Plan

I will run the pipeline step-by-step using the following sequence:

### Automated Tests
1. **Preprocess Data**:
   `python preprocess.py --config config.yaml --row-limit 100000`
2. **Train Model**:
   `python train.py --config config.yaml --epochs 5`
3. **Compute Feature Importance**:
   `python feature_importance.py --checkpoint outputs/model.pt --tag run1`
4. **Compute SHAP Values**:
   `python explain_deepshap.py --checkpoint outputs/model.pt --tag run1`
5. **Generate Analysis Plots**:
   `python analysis.py --processed_dir processed_data`

If all scripts complete successfully and generate their respective outputs (CSV files, models, plots), the execution is verified.
