# Codebase Analysis Report

## 1. Complete Execution Flow (Input to Output)

The machine learning pipeline flows sequentially from raw dataset ingestion to final analytics and feature evaluation. 

**Input:** `US_Accidents_March23.csv` (Raw tabular data).

* **Step 1: Data Preprocessing (`preprocess.py`)**
  * Reads the raw dataset (up to the defined `--row-limit`).
  * **Cleaning:** Drops columns with high missing value percentages and removes near-zero variance features (where almost all rows have the same value).
  * **Feature Engineering:** Extracts temporal features (`year`, `month`, `week`, `hour`) from the `Start_Time` string. It generates geographic grid identifiers (`Road_Segment_Id`) using a 0.01-degree lat/lon bucket logic.
  * **Target Construction:** Standardizes accident severity into a 1-3 risk scale.
  * **Splitting:** Chronologically sorts the data and splits it into `train` (70%), `validation` (15%), and `test` (15%) subsets, saving them to `processed_data/`.

* **Step 2: Model Training (`train.py`)**
  * Reads the preprocessed `.csv` splits.
  * Parses the data into sequences of length 5 (e.g., looking at the previous 4 time steps to predict the 5th) using the `SeqDataset` class.
  * Feeds the sequences into the primary Deep Learning architecture.
  * Trains over `N` epochs using Adam Optimizer and a custom Weighted Mean Squared Error (MSE) loss function to penalize misclassification of severe accidents.
  * Implements Early Stopping using the validation dataset to prevent overfitting.
  * Tests on the unseen `test.csv` split, then saves the model checkpoints to the `outputs/` folder.

* **Step 3: Feature Evaluation (`feature_importance.py`)**
  * Loads the newly trained model weights from the checkpoint.
  * Evaluates which columns influenced the model the most and outputs the rankings to the `outputs/run1/` directory.

* **Step 4: Data Visualization (`analysis.py`)**
  * Reads the processed CSV splits and uses seaborn/matplotlib to generate bar graphs indicating the distribution of accidents by year, month, and hour. Outputs them to `outputs/analysis/`.

---

## 2. Logic Behind Major Functions & Algorithms

### **Deep Learning Model (`model.py` - `CNNBiLSTMAttn`)**
This is the core algorithm, designed specifically for spatio-temporal time-series forecasting.
* **1D Convolutional Neural Network (CNN):** Acts as a feature extractor. It scans across the input features to identify local, spatial patterns (e.g., combinations of bad weather and specific road segments).
* **Bidirectional LSTM:** A Recurrent Neural Network (RNN) that reads the 5-step time sequences both forwards and backwards. This captures the temporal dependencies (e.g., how traffic building up over the last 4 hours impacts the current hour).
* **Attention Mechanism:** Learns to assign "weights" to specific time steps, allowing the model to focus heavily on the most critical moments rather than treating all 5 time steps equally.

### **Permutation Feature Importance (`feature_importance.py`)**
Instead of relying on the model to self-report importance, this algorithm calculates it empirically:
1. It records the model's baseline Mean Absolute Error (MAE) on a dataset.
2. It takes one specific feature column (e.g., `Weather_Condition`) and randomly shuffles all its values across the dataset.
3. It asks the model to predict again. 
4. The drop in accuracy (increase in MAE) indicates the importance of the feature. If shuffling it completely breaks the model's predictions, the feature is highly important. 

### **SMOTE & Resampling (`train.py`)**
Though currently disabled in the config, the code includes logic for Synthetic Minority Over-sampling Technique (SMOTE). Because severe accidents (Risk level 3) are much rarer than minor ones, the model naturally biases toward predicting low risk. SMOTE artificially generates synthetic "severe" accident rows by interpolating between existing severe accidents in the feature space, balancing the classes.

---

## 3. Main Result Generation Locations

All primary outcomes are isolated in structured output directories:

* **Preprocessed Datasets:** Saved as `train.csv`, `val.csv`, `test.csv` in `processed_data/`.
* **Model State & Checkpoints:** Saved as `model.pt` in `outputs/`.
* **Training Metrics Log:** Saved as `metrics_log.csv` and visualized in `mae_curves.png` in `outputs/`.
* **Feature Importance Results:** Saved as `feature_ranking.csv` and a plaintext `top15_features.txt` inside `outputs/run1/`.
* **Visual Analytics:** Saved as `.png` images in `outputs/analysis/`.

---

## 4. Unused and Redundant Code

1. **The Web & API Files:** Previously moved to the `unused_files/` folder, scripts like `heatmap_api.py`, `historical_service.py`, and `traffic_service.py` contain mocked endpoints and simulation data exclusively targeting Indian cities. They are completely disjointed from the core ML pipeline which operates on the US dataset.
2. **`explain_deepshap.py`:** This script is entirely redundant. It attempts to use the `shap.DeepExplainer` to interpret the model, but DeepSHAP has a known, unresolvable PyTorch incompatibility with the 1D Max Pool layers used in the CNN architecture. It will consistently crash and cannot be used without entirely rewriting the model's architecture.
3. **`extract_from_pdf.py` & `filter_features.py`:** These are dead files never imported or invoked anywhere within the primary execution pipeline.
4. **Data Augmentation Block (`train.py`):** The `TimeSeriesAugmenter` class (which handles time warping, scaling, and jittering) is a massive block of code that is never utilized because `use_augmentation` is false in the configuration. 
