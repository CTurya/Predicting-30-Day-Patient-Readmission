# Predicting 30-Day Hospital Readmission Using Machine Learning

### Turning healthcare data into insights through Python, statistical analysis and predictive modelling.

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Predictive%20Analytics-6A5ACD?style=for-the-badge)

##  Project Overview

Can machine learning help identify patients at risk of returning to hospital within 30 days of discharge?

This project explores that question through an end-to-end machine learning case study, using patient admission data to investigate patterns associated with hospital readmission and evaluate the predictive capabilities of different classification algorithms.

The project follows a structured data science workflow, from data quality assessment and exploratory analysis to feature selection, model development, hyperparameter tuning and independent model evaluation.

Rather than focusing solely on model accuracy, the study examines whether the models can meaningfully distinguish between readmitted and non-readmitted patients — an important consideration in healthcare applications where prediction errors can have practical consequences.

##  Project Objectives

- Assess and prepare patient admission data for machine learning.
- Explore patterns and relationships between patient characteristics and readmission.
- Identify relevant predictors using statistical and model-based feature selection.
- Develop and compare multiple classification algorithms.
- Address class imbalance and investigate classification threshold optimisation.
- Evaluate model performance using cross-validation and an independent test dataset.
- Assess model limitations and the implications of using predictive analytics in healthcare.

## Dataset

The analysis uses a dataset containing **3,000 patient admission records and 10 columns**.

The target variable is `Readmission`, indicating whether a patient was readmitted within 30 days.

| Variable | Description |
|---|---|
| Age | Patient age |
| Gender | Patient gender |
| Admission Type | Elective or emergency |
| Length of Stay | Number of hospital days |
| Number of Diagnoses | Number of recorded diagnoses |
| Blood Pressure | Patient blood pressure |
| Blood Sugar Levels | Patient blood sugar measurement |
| Previous Admissions | Number of previous admissions |
| Patient ID | Unique record identifier |
| Readmission | Target variable |

**Target distribution:**

- Not readmitted: 2,134 records (71.13%)
- Readmitted: 866 records (28.87%)

The dataset was assessed for missing values, duplicates, inconsistent categorical values and numerical validity before modelling.

## Technical Approach

The project follows an end-to-end machine learning workflow.

### 1. Data Preprocessing
- Data inspection and quality assessment.
- Duplicate and missing-value checks.
- Categorical data standardisation.
- Numerical and categorical preprocessing.
- Median and most-frequent-value imputation within preprocessing pipelines.
- Feature scaling and one-hot encoding.
- Stratified 80:20 train-test split.

### 2. Exploratory Data Analysis (EDA)
- Descriptive statistical analysis.
- Target variable distribution.
- Numerical feature distributions.
- Categorical variable analysis.
- Readmission patterns across patient characteristics.
- Correlation analysis.

### 3. Feature Selection
Multiple techniques were investigated to assess predictor relevance:

- Statistical hypothesis testing.
- Mann–Whitney U testing.
- Point-biserial correlation.
- Chi-square testing and Cramér's V.
- Mutual information.
- Random Forest feature importance.
- Permutation importance.
- Cross-validated feature set comparisons.

Seven predictors were retained for the final modelling process. Patient ID was excluded as an identifier, while Gender was excluded because it did not provide meaningful predictive improvement in the feature-set comparison.

### 4. Model Development

Three supervised classification algorithms were developed and compared:

- Logistic Regression
- Decision Tree
- Random Forest

The modelling process included:

- Class-weighted model comparisons.
- Stratified five-fold cross-validation.
- ROC-AUC and average precision evaluation.
- Hyperparameter optimisation using GridSearchCV.
- Classification threshold analysis.

### 5. Model Evaluation

The final models were evaluated on an independent test dataset using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Average Precision
- Confusion Matrix
- ROC Curves
- Precision–Recall Curves

## Key Findings

The tuned Decision Tree achieved the strongest cross-validation ROC-AUC among the selected tuned models.

However, independent test evaluation revealed that the models struggled to distinguish between patients who would be readmitted and those who would not.

**Final test-set comparison:**

| Model | Test ROC-AUC | Test Recall |
|---|---:|---:|
| Logistic Regression | 0.498 | 0.468 |
| Decision Tree | 0.504 | 0.364 |
| Random Forest | 0.479 | 0.104 |

### Threshold optimisation

A classification threshold of 0.48 was selected using out-of-fold training predictions to target at least 70% recall.

On the independent test dataset, the Decision Tree achieved:

| Metric | Result |
|---|---:|
| Recall | 0.694 |
| Precision | 0.282 |
| F1-score | 0.401 |
| Accuracy | 0.403 |
| ROC-AUC | 0.504 |

Although threshold adjustment improved recall, it also increased false-positive predictions.

**The central finding:** The models did not demonstrate meaningful predictive performance beyond chance on the independent test data.

This is an important result. A machine learning project should not be judged only by whether a model produces predictions, but by whether those predictions are reliable, useful and appropriate for the intended application.

## Challenges and Learning Outcomes

This case study provided practical experience in:

- Building an end-to-end machine learning workflow.
- Working with imbalanced classification datasets.
- Applying statistical methods to feature selection.
- Understanding the difference between training, cross-validation and test performance.
- Investigating overfitting and model generalisation.
- Optimising classification thresholds beyond the default 0.50.
- Interpreting precision, recall and ROC-AUC in a healthcare context.
- Recognising the importance of data quality, representativeness, fairness and responsible AI.

One of the most important lessons was that sophisticated algorithms cannot compensate for weak predictive information in the underlying dataset.

## Limitations and Responsible Use

The dataset demonstrated weak relationships between the available predictors and the readmission outcome. Additional clinical and contextual information may be needed to develop more reliable models.

The study also highlighted the importance of:

- Representative clinical datasets.
- Patient privacy and data protection.
- Fairness across patient groups.
- External model validation.
- Human clinical oversight.

**This project is an educational machine learning case study. The models are not suitable for clinical deployment or independent patient-care decisions.**

## Tools and Technologies

| Technology | Application |
|---|---|
| Python | Programming and analysis |
| Pandas | Data manipulation |
| NumPy | Numerical computing |
| Matplotlib / Seaborn | Data visualisation |
| Scikit-learn | Machine learning and model evaluation |
| Jupyter Notebook / Databricks | Development environment |
| GitHub | Version control and project documentation |

## Repository Structure

```text
Patient_Readmission_ML_Case_Study/
│
├── README.md
│
├── notebook/ data processing
│   └── Readmission_Notebook_Charlotte_Turya_corrected.ipynb
│
├── final report
│   └── Patient_Readmission_Report.pdf
│
├── project planning/
│   └── pipeline.png
│
└── data description and raw data
    └── Project brief and Expanded_Patient_Readmission_Data_(1)
```

## Future Improvements

Potential areas for further research include:

1. Incorporating more clinically informative patient variables.
2. Evaluating the models using larger and more representative datasets.
3. Investigating additional classification algorithms.
4. Conducting external validation across different healthcare institutions.
5. Assessing model fairness and clinical usefulness across patient groups.

##  Author

**Charlotte Turya**

Information Management | Data Analytics | Machine Learning

This project forms part of my ongoing development in data science, predictive analytics and information management, building on my background in information management and financial services.



---

*Exploring the intersection of data, technology and meaningful real-world problems.*
