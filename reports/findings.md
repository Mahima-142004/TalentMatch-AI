
# TalentMatch AI – Experimental Findings

## 1. Dataset Observations
The project uses 12,000 training records and 3,000 testing records from a Resume-Job Fit dataset.

The target classes are No Fit, Potential Fit, and Good Fit.

The dataset has class imbalance, with No Fit being the most represented category. Training and testing label distributions also differ.

## 2. Model Comparison
Three machine learning algorithms were evaluated:
- Logistic Regression
- Linear Support Vector Machine
- Random Forest

Random Forest achieved the highest validation accuracy and macro F1-score among the evaluated models.

## 3. Validation Results

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Logistic Regression | 70.83% | 55.71% |
| Linear SVM | 76.38% | 54.27% |
| Random Forest | 81.63% | 65.03% |

## 4. Final Test Results
The selected Random Forest model achieved:

- Accuracy: 66.30%
- Macro F1-score: 48.26%
- Weighted F1-score: 61.52%
- Balanced Accuracy: 46.83%

## 5. Baseline Comparison
The majority-class baseline achieved:
- Accuracy: 61.43%
- Macro F1-score: 25.37%

Random Forest improved accuracy by approximately 4.87 percentage points and macro F1 by approximately 22.89 percentage points over this baseline.

## 6. Important Observations
- The model performs better on the No Fit class than on the other two classes.
- Good Fit and Potential Fit have lower recall.
- The difference between validation and test performance indicates generalization challenges.
- Class imbalance and differences in dataset distributions may affect predictions.

## 7. Conclusion
Random Forest was selected as the best model based on validation performance. However, final test results show that the model has limitations, particularly in identifying Good Fit and Potential Fit candidates.

The model should be used as an experimental screening aid, with human review and verification of candidate information.
