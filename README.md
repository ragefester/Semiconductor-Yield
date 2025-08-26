# Semiconductor Yield Prediction Project

## Overview

This project focuses on predicting semiconductor manufacturing yield using machine learning classification models. The goal is to determine whether a semiconductor production batch will be successful or unsuccessful based on sensor data features, ultimately enabling accurate yield predictions for manufacturing processes.

## Project Hypothesis

- **H1**: Given the feature scores, we can accurately predict if the production will be successful and thus accurately predict the yield for a batch of semiconductors
- **H0**: Given a dataset of features, we cannot make any meaningful assumptions


## Dataset

The project utilises semiconductor sensor data from Kaggle:
- **Training Data**: 1,763 rows × 1,559 columns
- **Test Data**: 756 rows × 1,558 columns
- **Target Variable**: Binary classification (0 = unsuccessful, 1 = successful)
- **Features**: Sensor readings from semiconductor manufacturing processes

## Data Preprocessing

### Data Cleansing
- **Missing Values**: Dataset contains no missing values, eliminating the need for imputation
- **Data Types**: All features are integers except feature 3
- **Column Naming**: Simplified column headers for better readability
- **Feature Scaling**: Implemented Z-score normalisation and min-max scaling for model comparison

## Machine Learning Models

### 1. Logistic Regression
- **Purpose**: Binary classification of semiconductor yield success/failure
- **Implementation**: Both scaled and unscaled versions for comparison
- **Performance**: Achieved ~90% accuracy on test data
- **Key Insights**: 
  - Better at predicting unsuccessful cases (True Negatives)
  - Struggles with minority class (successful cases)
  - Hyperparameter tuning shows trade-offs between True Positives and True Negatives

### 2. Random Forest Classifier
- **Purpose**: Ensemble-based classification using decision trees
- **Implementation**: Uses Gini criterion for impurity measurement
- **Advantages**: Handles non-linear relationships and feature interactions
- **Hyperparameters**: Optimised for classification tasks

### 3. Support Vector Classification (SVC)
- **Purpose**: Classification using support vector machines
- **Dataset**: Uses wafer dataset with different characteristics
- **Challenge**: Imbalanced dataset (20:1 ratio of classes)
- **Data Handling**: Missing values filled with zeros

## Model Evaluation Metrics

### Accuracy Measurements
1. **Overall Accuracy**: (TP + TN) / (TP + TN + FP + FN)
2. **Classification Report**: Precision, Recall, F1-Score
3. **Confusion Matrix**: Visual representation of predictions

### Performance Analysis
- **Class Imbalance**: 322 unsuccessful vs 31 successful cases
- **True Negatives**: High accuracy in identifying unsuccessful cases
- **False Positives/Negatives**: Trade-offs observed during hyperparameter tuning

## Project Structure

```
wafer_proj/
├── Data_files/
│   ├── Cleansed/          # Processed datasets
│   └── Dirty/             # Raw datasets
├── Data_Management/        # Data preprocessing scripts
├── Models/                 # Machine learning implementations
│   ├── Logistic_Regression/
│   ├── Random_Forest_Classifier/
│   └── Support_Vector_Classification/
└── README.md
```

## Key Findings

1. **Feature Importance**: First 4 features dominate the dataset due to scale differences
2. **Model Performance**: Logistic regression achieves 90%+ accuracy but struggles with minority class
3. **Data Quality**: Clean dataset with no missing values, requiring minimal preprocessing
4. **Class Imbalance**: Significant skew towards unsuccessful cases affects model performance

## Future Improvements

- Implement techniques to handle class imbalance (SMOTE, class weights)
- Explore additional algorithms (Neural Networks, Gradient Boosting)
- Feature engineering to improve minority class prediction
- Cross-validation for more robust model evaluation

## Dependencies

- pandas
- scikit-learn
- plotly
- numpy

## Usage

1. Ensure data files are in the `Data_files/` directory
2. Run data cleansing scripts in `Data_Management/`
3. Execute model training scripts in respective `Models/` subdirectories

## Contributing

This project serves as a learning exercise in machine learning for semiconductor manufacturing. Contributions and improvements are welcome, particularly in areas of:
- Understanding Integrated Circuit Manufacturing
- Model optimisation
- Feature engineering
- Performance metrics analysis
