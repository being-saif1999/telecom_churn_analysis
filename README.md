# Telecom Customer Churn Analysis

This notebook walks through predicting customer churn for telecom companies. I've put together a complete pipeline that covers everything from cleaning the data to training models and understanding what drives churn predictions.

## What's Inside

I'm working with two different telecom datasets here:
- An Iranian churn dataset (`uci_iranian_churn_synthetic.xlsx`)
- A larger KDD-style dataset (`kdd_large_like_15000rows_230features.csv`)

The goal is to build models that can predict which customers are likely to churn, and then dig into what features actually matter.

## What This Does

The notebook handles the full workflow:
- **Cleaning up the data**: Fills in missing values, converts categories to numbers, and scales everything properly
- **Dealing with imbalanced classes**: Uses SMOTE to balance out the churn vs non-churn examples
- **Trying different models**: Tests out Logistic Regression, Random Forest, and Gradient Boosting to see which works best
- **Measuring performance**: Looks at AUC, F1-score, and Recall to see how well each model does
- **Understanding predictions**: Uses SHAP to show which features actually drive the churn predictions
- **Cross-testing**: Trains on one dataset and tests on the other to see how well models generalize

## Getting Started

First, you'll need to install the required packages:

pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn shap openpyxlMake sure you have both dataset files in the same folder as the notebook:
- `uci_iranian_churn_synthetic.xlsx`
- `kdd_large_like_15000rows_230features.csv`

Both files need a column called `churn` that marks whether a customer churned or not.

## How It Works

The notebook runs through these steps:

1. **Loads the data** and takes a quick look at what we're working with
2. **Cleans everything up**: Handles missing values, converts text categories to numbers, and scales the features. For the KDD dataset, it also removes features with very low variance since they're not useful
3. **Balances the classes**: Uses SMOTE to create synthetic examples of the minority class (churners) so the models have enough examples to learn from
4. **Trains the models**: Runs three different algorithms and compares how they perform
5. **Picks the winner**: Chooses the best model based on AUC score
6. **Explains the results**: Uses SHAP to visualize which features matter most for predictions
7. **Tests generalization**: Trains on one dataset and tests on the other to see if the model can work across different data sources

## Running It

Just make sure your data files are in the right place, then run all the cells in order. The notebook will show you:
- How each model performs
- Which features are most important (via SHAP plots)
- How well models trained on one dataset work on the other

## A Few Notes

- The KDD dataset gets filtered to remove features with almost no variation (they're not helpful for predictions)
- Both datasets get balanced with SMOTE since churn is usually a minority class
- In my experience, Random Forest tends to work best on these kinds of problems
- The cross-dataset testing is really useful for seeing if your model will work in the real world or if it's just memorizing patterns from one specific dataset
