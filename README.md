# Student Performance Predictor

A machine learning project that predicts whether a student will **Pass or Fail** based on their study habits, attendance, sleep, and past scores — using **Logistic Regression**.

---

## What It Does

- Takes student data as input (study hours, attendance %, sleep, previous score, etc.)
- Trains a Logistic Regression model to classify students as **Pass** or **Fail**
- Visualizes key patterns in the data (EDA plots, confusion matrix, feature importance)
- Predicts the outcome for a new student with pass/fail probability

---

## Project Structure

```
student-performance-predictor/
│
├── student_performance.py   # Main ML script
├── requirements.txt         # Python dependencies
├── README.md                # Project documentation
├── eda_plots.png            # Generated EDA visualizations
├── confusion_matrix.png     # Model evaluation plot
└── feature_importance.png   # Feature importance chart
```

---

##  ML Concepts Used

| Concept | Details |
|---|---|
| Algorithm | Logistic Regression |
| Libraries | scikit-learn, pandas, numpy, matplotlib, seaborn |
| Evaluation | Accuracy, Precision, Recall, F1-Score, Confusion Matrix |
| Preprocessing | StandardScaler (feature scaling) |
| Split | 80% Train / 20% Test with stratification |

---

##  Features Used

| Feature | Description |
|---|---|
| `study_hours_per_day` | Average daily study hours |
| `attendance_percent` | Class attendance percentage |
| `sleep_hours` | Average sleep per night |
| `previous_score` | Score in previous exam |
| `extracurricular` | Participates in activities (0/1) |
| `internet_access` | Has internet access at home (0/1) |

---

##  How to Run

**1. Clone the repository**
```bash
git clone https://github.com/YOUR_USERNAME/student-performance-predictor.git
cd student-performance-predictor
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Run the script**
```bash
python student_performance.py
```

---

##  Sample Prediction

```
Student Input:
  study_hours_per_day  : 5.0
  attendance_percent   : 85.0
  sleep_hours          : 7.0
  previous_score       : 72.0
  extracurricular      : 1
  internet_access      : 1

   Prediction   :  PASS
   Pass Probability : 89.3%
   Fail Probability : 10.7%
```

---

## Output Plots

- **EDA Plots** — Pass/Fail distribution, Study hours & Attendance boxplots, Correlation heatmap
- **Confusion Matrix** — Visual breakdown of correct and incorrect predictions
- **Feature Importance** — Which features influence the prediction most

---

##  Author

**Angeline Praisy**  
B.Voc Software Development & Machine Learning  
Auroville Institute of Applied Technology, Pondicherry University  

---

##  License

This project is open source and available under the [MIT License](LICENSE).
