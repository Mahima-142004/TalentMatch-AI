
# Dataset Documentation

## Dataset Source
The project uses the Resume-Job Fit dataset from Hugging Face:

https://huggingface.co/datasets/med2425/resume-job-fit-merged-v1

## Dataset Description
The dataset contains resume and job description examples labelled according to candidate-job suitability.

## Dataset Split
- Training records: 12,000
- Testing records: 3,000

## Target Classes
- No Fit
- Potential Fit
- Good Fit

## Preprocessing
The project performs data inspection, text cleaning, feature preparation, and TF-IDF-based feature extraction before model training.

Processed datasets are stored in the `processed/` directory.

## Important Data Considerations
- Dataset labels are generated or synthetic.
- Training and testing label distributions differ.
- Dataset patterns may not fully represent real recruitment decisions.
- Model results should be interpreted with these limitations in mind.

## Usage
The dataset is used for exploratory data analysis, model training, model comparison, testing, and error analysis in TalentMatch AI.
