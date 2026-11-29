
# TalentMatch AI
## Intelligent Resume Screening and Job Suitability Evaluation System

### 1. Project Overview
TalentMatch AI is a machine learning-based resume screening prototype that evaluates how well a candidate's resume matches a job description.

The system allows recruiters to upload a PDF resume or enter resume text and provide a job description. It extracts relevant information, identifies skills, predicts a suitability category using a Random Forest model, and generates an explainable compatibility assessment.

The system is designed to work with different candidates and job roles rather than relying on a fixed resume or job description.

### 2. Project Objectives
- Automate initial resume screening.
- Extract skills and relevant information from resumes.
- Identify mandatory and preferred job requirements.
- Compare candidate evidence against job requirements.
- Predict candidate suitability using machine learning.
- Provide an explainable compatibility score.
- Highlight missing or unverified information.

### 3. Key Features
- PDF resume upload and text input.
- Job description analysis.
- Resume text extraction.
- Skill extraction and matching.
- Mandatory and preferred requirement identification.
- TF-IDF-based text similarity.
- Machine learning classification.
- Explainable compatibility scoring.
- Identification of skills not evidenced in the resume.
- Web-based recruiter interface.

### 4. Technologies Used
- **Programming Language:** Python
- **Web Framework:** Flask
- **Machine Learning:** Scikit-learn
- **NLP:** TF-IDF and text preprocessing
- **Data Processing:** Pandas, NumPy
- **PDF Processing:** PyMuPDF
- **Model Storage:** Joblib
- **Visualization:** Matplotlib
- **Frontend:** HTML, CSS, JavaScript

### 5. System Workflow
1. Recruiter uploads a candidate resume.
2. Recruiter enters the job description.
3. The system extracts text from the resume.
4. The job description is analyzed to identify requirements.
5. Skills are extracted from both documents.
6. Candidate skills are compared with job requirements.
7. TF-IDF features are generated for text similarity.
8. The trained Random Forest model predicts a suitability category.
9. The scoring module calculates an explainable compatibility score.
10. The result page displays the prediction, score, matching evidence, and limitations.

### 6. Project Structure
```text
TalentMatch-AI/
│
├── app/
│   ├── app.py
│   ├── templates/
│   └── static/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── best_model.joblib
│   └── tfidf_vectorizer.joblib
│
├── notebooks/
│
├── reports/
│   ├── figures/
│   ├── error_analysis.md
│   ├── final_test_evaluation.txt
│   └── model_comparison.md
│
├── src/
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── job_parser.py
│   ├── resume_parser.py
│   ├── skill_extractor.py
│   ├── scoring.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── tests/
├── requirements.txt
├── README.md
└── .gitignore
```

### 7. Dataset
The project uses the Resume-Job Fit dataset available on Hugging Face:

https://huggingface.co/datasets/med2425/resume-job-fit-merged-v1

The dataset contains resume and job-description examples with suitability labels.

- Training dataset: 12,000 records.
- Testing dataset: 3,000 records.
- Prediction categories: No Fit, Potential Fit, and Good Fit.

The dataset contains generated or synthetic labels. Therefore, the model's predictions should be interpreted as experimental screening assistance rather than verified hiring decisions.

### 8. Machine Learning Algorithms
Three classification algorithms were trained and compared:

1. Logistic Regression
2. Linear Support Vector Machine
3. Random Forest Classifier

Random Forest was selected based on its validation performance.

### 9. Model Evaluation

**Validation results:**

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Logistic Regression | 70.83% | 55.71% |
| Linear SVM | 76.38% | 54.27% |
| Random Forest | 81.63% | 65.03% |

**Final test results for Random Forest:**

- Accuracy: 66.30%
- Macro F1-score: 48.26%
- Weighted F1-score: 61.52%
- Balanced Accuracy: 46.83%

The difference between validation and test performance indicates generalization challenges and possible distribution differences between the datasets.

### 10. Machine Learning Prediction and Compatibility Score
The project provides two separate evaluation outputs:

**Machine Learning Prediction:** The trained Random Forest model predicts No Fit, Potential Fit, or Good Fit.

**Compatibility Score:** An explainable assessment compares the resume evidence against job requirements using mandatory skills, preferred skills, text similarity, and available education evidence.

The system does not treat missing resume evidence as proof that a candidate lacks a skill. Experience or education that cannot be verified is identified separately.

Neither output represents the probability of hiring success.

### 11. Installation

Clone or download the project and navigate to its root directory.

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### 12. Running the Application

From the project root directory, execute:

```bash
python -m app.app
```

Open the following address in a browser:

```text
http://127.0.0.1:5000/
```

Upload a resume, enter a job description, and submit the details to view the assessment.

### 13. Model Training and Evaluation

To train the machine learning models:

```bash
python -m src.train
```

To evaluate the trained model:

```bash
python -m src.evaluate
```

To run prediction from the command line:

```bash
python -m src.predict
```

### 14. Limitations
- Dataset labels are generated or synthetic and may not represent actual recruiter decisions.
- Model performance differs between validation and final test data.
- Resume formatting can affect text extraction.
- Skill matching depends on the available skill vocabulary and aliases.
- Experience and education may require manual verification.
- A model prediction cannot independently determine a candidate's suitability for employment.

### 15. Responsible Use
TalentMatch AI is intended as a decision-support prototype. It should not be used as the sole basis for hiring or rejecting candidates. Recruiters should review original resumes, verify candidate information, and make final decisions through human evaluation.

### 16. AI and Development Tools Disclosure
AI-assisted tools were used during parts of development for coding assistance, debugging, documentation, and explanation. Dataset processing, model implementation, evaluation, and application integration were carried out as part of the project workflow.

### 17. Future Enhancements
- Improve model generalization using more representative real-world data.
- Improve extraction of skills and experience from different resume formats.
- Add more advanced NLP-based requirement extraction.
- Improve explainability of machine learning predictions.
- Add recruiter feedback and candidate review functionality.
- Evaluate fairness and performance across different job roles.

---

## Application Screenshots

### 1. Home Page
Upload a candidate resume and enter the job description.

![TalentMatch AI Home Page](screenshots/home-page.jpg)

### 2. Candidate Assessment Report
View the compatibility score and machine learning prediction.

![Candidate Assessment Report](screenshots/assessment-report.jpg)

### 3. Detailed Candidate Analysis
Review matched skills, missing evidence, and suitability explanations.

![Detailed Candidate Analysis](screenshots/detailed-analysis.jpg)
