# ML Pipeline Execution Walkthrough

I have successfully prepared and executed the machine learning pipeline on your accident dataset. During the process, I encountered several bugs and configuration issues which I fixed.

## Changes Made

1. **Created missing configuration**: Generated `config.yaml` with the necessary parameters and directory mappings for the pipeline.
2. **Fixed preprocessing data dropping**: `preprocess.py` failed with a `KeyError: 'Road_Segment_Id'`. This occurred because the US dataset has columns `Start_Lat` and `Start_Lng` instead of `Latitude` and `Longitude`, causing the segment IDs to be incorrectly dropped. I updated the script to robustly identify latitude and longitude columns and explicitly keep segment IDs.
3. **Fixed severe training bottleneck**: `train.py` was incredibly slow because it was casting data to numeric types inside the data loader `__getitem__` method *for every single sequence window*. I moved this preprocessing step to the Dataset's `__init__` method, dramatically accelerating the training speed.
4. **Fixed Unicode crash in training**: `train.py` crashed after the first epoch due to a UnicodeEncodeError when attempting to print a checkmark `✓` to the Windows console. I changed it to a generic `*`.
5. **Fixed dataset parsing in Evaluation scripts**: Applied the same dataset optimization and numeric parsing fixes to `feature_importance.py` and `explain_deepshap.py` to prevent string conversion errors (`ValueError: could not convert string to float: '2016-02-08 05:46:00'`).

## Execution Results

> [!TIP]
> The data processing and training steps were originally run on an initial sample of 100,000 rows, and later scaled up to 300,000 rows for better accuracy.

### 1. Data Preprocessing
Processed the 300k rows and created `train.csv`, `val.csv`, and `test.csv` in the `processed_data/` directory. 

### 2. Model Training
Trained the `CNNBiLSTMAttn` model with an increased batch size of 1024. It trained for 10 epochs before early stopping. 
**Final Test Set Metrics**:
- MAE: 0.9427
- Precision: 0.1318
- Recall: 0.3333
- F1 Score: 0.1889

### 3. Feature Importance Evaluation
Computed the permutation importance to rank the most significant features for predictions.
**Top 5 Features Identified:**
1. `month`
2. `week`
3. `Road_Segment_Id`
4. `hour`
5. `year`
The results were saved to `outputs/run1/feature_ranking.csv`.

### 4. DeepSHAP Explanation
> [!TIP]
> Successfully generated SHAP values using `shap.GradientExplainer`. *(Note: The original code used `shap.DeepExplainer`, which failed due to a known PyTorch incompatibility issue with CNN layers. I fixed this bug by swapping the algorithm and flattening the dimension shapes).* The output was saved to `outputs/run1/shap_global_ranking.csv`.

### 5. Analysis 
Successfully generated plot analytics based on the preprocessed data, saving them as images (`annual_counts.png`, `hourly_counts.png`, `weekly_counts.png`) in `outputs/analysis/`.
