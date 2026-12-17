# UVE-Based Spectral Feature Selection
A Python implementation of spectral feature selection using Uninformative Variable Elimination (UVE), variance filtering, and multicollinearity reduction.

# Overview
This repository provides a feature selection workflow for spectral regression data.
Three complementary feature selection techniques are implemented:
- Variance Filtering: Removes spectral variables with insufficient variability across samples.
- Multicollinearity Filtering: Identifies and removes highly correlated spectral wavelengths to reduce redundant information.
- Uninformative Variable Elimination (UVE): Uses PLS regression coefficients and random noise variables to identify stable and informative spectral features.

# Features
- Variance-based feature filtering.
- Pairwise correlation-based redundancy reduction.
- UVE using PLS regression.
- Random noise variable generation.
- Feature stability calculation.
- Automatic selection threshold based on random variables.
- Nested Cross-Validation.
- Hyperparameter optimization using GridSearchCV.
- Excel export of selected features and validation results.

# Input Data Format
The input Excel file must contain:
- First column: Sample identifier.
- Middle columns: Spectral features (wavelengths).
- Last column: Response variable.

# Requirements
Python 3.9 or later.
Install the required packages:
pip install pandas numpy scikit-learn openpyxl


# Configuration
The main configurable parameters include:
- `INPUT_FILE`: Input Excel file path.
- `OUTPUT_FILE`: Output Excel file path.
- `VARIANCE_THRESHOLD`: Minimum variance required to retain a feature.
- `CORRELATION_THRESHOLD`: Maximum allowed absolute correlation between two retained features.
- `N_COMPONENTS`: Number of PLS components used in UVE.
- `UVE_SPLITS`: Number of folds used to estimate coefficient stability.
- `NOISE_SCALE`: Scale of generated random noise variables.
- `MIN_FEATURES`: Minimum number of features to retain.
- `OUTER_SPLITS`: Number of outer cross-validation folds.
- `INNER_SPLITS`: Number of inner cross-validation folds.
- `UVE_COMPONENTS_GRID`: Candidate UVE component numbers.
- `RANDOM_STATE`: Random seed for reproducibility.

## Methodology
# 1. Variance Filtering
Removes features with variance below a predefined threshold.
# 2. Multicollinearity Filtering
Removes redundant features based on pairwise absolute Pearson correlation.
# 3. Uninformative Variable Elimination (UVE)
Adds random noise variables to the spectral dataset and evaluates the stability of PLS regression coefficients across multiple training splits.
Features with stability values exceeding the maximum stability of random noise variables are retained.

# Nested Cross-Validation
The complete preprocessing and feature selection workflow is integrated into a Scikit-learn Pipeline.
Nested Cross-Validation is used to prevent data leakage:
- Inner Cross-Validation: Hyperparameter selection.
- Outer Cross-Validation: Independent model performance evaluation.
All preprocessing and feature selection steps are fitted exclusively on the corresponding training data.

# Output
The generated Excel file contains:
- `UVE_Ranking`: Feature stability scores and selection status.
- `Nested_CV`: Outer validation results, including R², RMSE, and MAE.
- `Selected_Data`: Sample identifiers, selected spectral wavelengths, and response values.

# Limitations
Feature selection results depend on the PLS model configuration, sample size, noise level, and correlation thresholds.
UVE evaluates coefficient stability and does not guarantee that the selected features represent the globally optimal subset.
Variance and correlation filtering may also remove potentially informative spectral wavelengths.
# Contribution
Suggestions, bug reports, and improvements are welcome.
If you identify an issue or have ideas for improving this implementation, please open an issue or submit a pull request.

