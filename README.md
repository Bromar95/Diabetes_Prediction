# 🩺 Diabetes Prediction with Machine Learning and Deployment

🚀 **Live App:** [pima-diabetes-prediction.streamlit.app](https://pima-diabetes-prediction.streamlit.app/)

## 📌 Project Overview

This project predicts diabetes from routine clinical measurements using Python and scikit-learn, then deploys the model as an interactive Streamlit app. It uses the Pima Indians Diabetes dataset: 768 women aged 21 to 81, with 8 measurements each (pregnancies, 2-hour glucose, diastolic blood pressure, skin fold thickness, insulin, BMI, diabetes pedigree function, and age) and a diabetes outcome.

The base project scales the data, trains a linear Support Vector Machine (SVM) and a Random Forest, and predicts whether one patient is diabetic. I then expanded it to ask the questions a clinician would ask before trusting the model. Are the measurements clinically possible? Does the model beat a single glucose cutoff? How many diabetics does it miss? I added a clinical plausibility audit, leak-free cross-validation, simple baselines, threshold tuning for screening, permutation importance, and a deployed app that gives a risk estimate instead of a diagnosis. The audit found that **48.7% of insulin values and 29.6% of skin thickness values were recorded as 0**, which is impossible in a living patient. I also found that **one question, "Is glucose 140 or higher?", came within 3 points of the best model's accuracy**.

## 🎯 Key Features

✅ Clinical Plausibility Audit: Counts impossible zeros for glucose, blood pressure, skin thickness, insulin, and BMI, and flags extreme values. <br>
✅ Exploratory Charts: Outcome split, feature distributions by outcome, and a correlation heatmap with zeros treated as missing.<br>
✅ Model Comparison: Linear SVM, Logistic Regression, and Random Forest, scored on accuracy, precision, recall, F1, and ROC AUC.<br>
✅ Simple Baselines: "Always predict non-diabetic" and a one-question glucose ≥ 140 mg/dL rule.<br>
✅ Leak-Free Pipeline: Missing values are filled and data is scaled using training patients only, inside 5-fold stratified cross-validation.<br>
✅ Threshold Tuning: Finds the cutoff that catches at least 80% of diabetics and shows the cost in false alarms.<br>
✅ Permutation Importance: Ranks which measurements the model relies on.<br>
✅ Reduced Model: Tests whether insulin and skin thickness can be dropped without losing accuracy.<br>
✅ Streamlit App: Patient risk check with realistic input limits, a model performance tab with an adjustable cutoff, and a data quality tab.<br>

## 📂 Repository Files

| File | Description |
|:---|:---|
| `diabetes_prediction.ipynb` | Jupyter Notebook with the full analysis, models, and outputs |
| `app.py` | Streamlit app for risk screening, model performance, and data quality |
| `diabetes.csv` | Raw dataset: 768 rows and 9 columns |
| `requirements.txt` | Packages used to deploy the app |
| `*.png` | Charts saved from the notebook |

## 🧹 Data Preparation

- Loaded the data with `pd.read_csv()` using a relative file path, so the notebook and app run on any computer and on Streamlit Cloud.
- Confirmed there were no duplicate rows and that the outcome was reasonably balanced: 500 non-diabetic and 268 diabetic (34.9%).
- **Flagged a clinical plausibility issue.** The dataset has no blank cells, but it uses 0 for measurements that were never taken:

| Measurement | Recorded as 0 | Percent |
|:---|---:|---:|
| Insulin | 374 | 48.7% |
| Skin thickness | 227 | 29.6% |
| Blood pressure | 35 | 4.6% |
| BMI | 11 | 1.4% |
| Glucose | 5 | 0.7% |

- Every patient with a zero skin thickness (227 of 227) also had a zero insulin, so these were tests not done, not low results.
- 44 patients had a zero glucose, blood pressure, or BMI, and 33 were missing blood pressure, skin thickness, and insulin together.
- Converted these zeros to missing values and filled them with the median from the training patients only, inside a pipeline.
- Moved scaling inside the same pipeline. The base version fit the scaler on all 768 patients before splitting, which lets test patients shape the training data.

![Impossible zeros](zero_audit.png)

## 🛠️ Skills & Tools Applied

- **Language and Environment:** Python, Visual Studio Code, Jupyter Notebook
- **Libraries:** pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Plotly, joblib, Streamlit
- **Machine Learning:** SVM, Logistic Regression, Random Forest, pipelines, median imputation, standard scaling
- **Evaluation:** Stratified 5-fold cross-validation, confusion matrices, precision, recall, F1, ROC AUC, threshold tuning, permutation importance
- **Deployment:** GitHub and Streamlit Community Cloud
- **Clinical Knowledge:** Oral glucose tolerance test cutoffs, BMI categories, screening trade-offs between missed cases and false alarms

## 📈 Business Questions Answered

This project provides insights into:

- Can routine measurements predict diabetes?
- Are the measurements clinically possible, and how should missing values be handled?
- Does machine learning beat a single glucose cutoff?
- How many diabetics does the model miss, and what does catching more of them cost?
- Which measurements matter most?
- Can the model work with fewer measurements?

## 💡 Key Insights

### Base Model (single train/test split)

- The linear SVM reached **77.3% test accuracy** (78.7% on training data), with 75.7% precision and **51.9% recall**.
- The Random Forest scored 100% on training data but 73.4% on test data, a clear sign of overfitting.
- Predicting "non-diabetic" for everyone already scores **65.1%**, so accuracy alone overstates what the model adds.

### Honest Evaluation (5-fold cross-validation, zeros treated as missing)

| Approach | Accuracy | Precision | Recall | ROC AUC |
|:---|---:|---:|---:|---:|
| Glucose ≥ 140 rule | 74.6% | 68.5% | 50.4% | n/a |
| Linear SVM | 77.1% | 72.7% | 56.4% | 0.837 |
| Logistic Regression | 77.2% | 72.6% | 57.1% | 0.837 |
| Random Forest | 76.4% | 68.6% | 60.1% | 0.826 |

- **A one-question glucose rule came within 3 points of every model.** Of the 197 patients with glucose of 140 or higher, 68.5% had diabetes, compared with 23.1% below 140.
- **Fixing the zeros and the scaling leak barely changed the results.** Logistic Regression AUC moved from 0.830 to 0.837, and the SVM's test accuracy stayed at 77.3%. The audit still matters: a model is only trustworthy if its inputs are possible.
- Missing insulin was not a strong signal on its own: 36.9% of patients with missing insulin had diabetes, compared with 33.0% of those with a value.

![ROC curves](roc_curves.png)

### Screening Trade-Off

At the default 50% cutoff, the model missed **115 of 268 diabetics (43%)**. For screening, a missed case costs more than a false alarm.

| Cutoff | Diabetics Found | Missed | False Alarms |
|:---|---:|---:|---:|
| 50% (default) | 57.1% | 115 | 60 |
| 25% (screening) | 83.6% | 44 | 174 |

- **Lowering the cutoff to 25% found 71 more diabetics**, at the cost of 114 more false alarms. The app uses this screening cutoff.

### What the Model Relies On

- **Glucose was by far the strongest predictor**, followed by BMI, pregnancies, and family history (diabetes pedigree function).
- Insulin and skin thickness added almost nothing. A model without them scored the same (AUC 0.838 vs. 0.837), so the app asks for 6 measurements instead of 8.

![Permutation importance](permutation_importance.png)

### A Dataset Boundary

- **No patient had a 2-hour glucose of 200 mg/dL or higher**, the value that meets the diagnostic threshold for diabetes on its own. The app warns users when they enter a value outside the range the model was trained on.

*Note: This dataset covers only Pima women aged 21 and older. The model should not be applied to men or other populations without new validation. This project is not a clinical tool.*

## 🚀 Learning Outcomes

Building this project strengthened my skills in:

📌 Building a machine learning pipeline from raw data to a deployed app<br>
📌 Checking a dataset for clinical plausibility before trusting the results<br>
📌 Preventing data leakage with pipelines and cross-validation<br>
📌 Comparing models against simple clinical baselines<br>
📌 Choosing a decision threshold based on the cost of missed cases<br>
📌 Explaining models with permutation importance<br>
📌 Designing an app that gives a risk estimate instead of a diagnosis and rejects impossible inputs<br>
📌 Deploying a Python app with GitHub and Streamlit Community Cloud<br>

## 🔮 Next Steps

- Add fasting glucose and HbA1c, the tests used to confirm diabetes in practice.
- Calibrate the predicted probabilities so a 30% risk means about 30 in 100 similar patients.
- Validate the model on a larger, more diverse dataset that includes men and other populations.
- Compare the model with an established risk score, such as the ADA diabetes risk test.

## 🙌 Acknowledgment

This project taught me that a good accuracy score is the start of the evaluation, not the end. Asking whether the measurements were possible, whether a single glucose cutoff could do the same job, and how many diabetics the model would miss turned a classifier into a screening tool I could explain to a clinician.

## 👨‍💻 Author

**Omar Shazley**: Data Analyst | Python, Excel, SQL, and healthcare data analytics

💼 [LinkedIn](https://www.linkedin.com/in/omar-shazley-914a16b1/)
💻 [GitHub Portfolio](https://github.com/Bromar95)
📧 Email: [omarshazley@gmail.com](mailto:omarshazley@gmail.com)

✨ If you like this project, don't forget to ⭐ star the repo!
