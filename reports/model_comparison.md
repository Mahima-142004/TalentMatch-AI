
# Model Comparison Report

## 1. Objective
The objective was to compare different machine learning classification algorithms for predicting resume-job suitability.

## 2. Algorithms Evaluated

### Logistic Regression
A linear classification algorithm used as a baseline model for the three suitability categories.

### Linear Support Vector Machine
A margin-based classifier that learns decision boundaries between suitability categories.

### Random Forest
An ensemble learning algorithm that combines multiple decision trees to produce a classification prediction.

## 3. Validation Performance

| Model | Accuracy | Macro F1 | Weighted F1 | Balanced Accuracy |
|---|---:|---:|---:|---:|
| Logistic Regression | 70.83% | 55.71% | 73.39% | 63.17% |
| Linear SVM | 76.38% | 54.27% | 74.87% | 57.76% |
| Random Forest | 81.63% | 65.03% | 80.68% | 62.97% |

## 4. Selected Model
Random Forest was selected because it achieved the highest validation accuracy and macro F1-score among the three evaluated models.

## 5. Final Test Performance
The selected model achieved:
- Accuracy: 66.30%
- Macro F1: 48.26%
- Weighted F1: 61.52%
- Balanced Accuracy: 46.83%

## 6. Interpretation
The test performance is lower than the validation performance. This suggests that the model does not generalize equally well to the testing data.

The model performs best on the No Fit category. Its recall for Good Fit and Potential Fit is considerably lower.

## 7. Conclusion
Random Forest is the selected model for the current prototype. Further improvements require more representative training data, better class balance, and evaluation on independently verified real-world examples.

Accuracy alone is insufficient to assess this multi-class classification problem. Macro F1 and per-class performance are also important.
