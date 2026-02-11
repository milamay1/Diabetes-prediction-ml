# Diabetes Prediction using Machine Learning

## 📋 Project Description

A comprehensive Machine Learning pipeline for diabetes prediction using medical data. This project implements multiple ML algorithms, featuring data preprocessing, model training, evaluation, and an interactive prediction interface.

**Academic Project** - Master 1 Artificial Intelligence, University Abderrahmane Mira, Béjaïa, Algeria

## 🎯 Features

- **Data Exploration & Visualization** - Statistical analysis and data visualization
- **Data Preprocessing** - Feature engineering, handling missing values, normalization
- **Model Training & Evaluation** - Multiple ML algorithms comparison
- **Interactive Interface** - User-friendly system for diabetes prediction

## 📁 Project Structure

```
Projet_Machine_Learning/
├── 01_exploration_visualisation.py    # Data exploration and visualization
├── 02_pretraitement_donnees.py        # Data preprocessing pipeline
├── 03_entrainement_evaluation.py      # Model training and evaluation
├── 04_interface_systeme.py            # Interactive prediction interface
├── diabetes.csv                        # Dataset
└── README.md                          # Project documentation
```

## 🔬 Machine Learning Models Implemented

- **Random Forest Classifier**
- **Logistic Regression**
- **K-Nearest Neighbors (KNN)**
- **Support Vector Machine (SVM)**
- **Decision Tree**

## 📊 Dataset Features

The dataset includes the following medical indicators:
- Pregnancies
- Glucose level
- Blood Pressure
- Skin Thickness
- Insulin level
- BMI (Body Mass Index)
- Diabetes Pedigree Function
- Age

**Target Variable:** Outcome (0 = No Diabetes, 1 = Diabetes)

## 🚀 Technologies Used

- **Python 3.x**
- **Scikit-learn** - Machine Learning algorithms
- **Pandas** - Data manipulation
- **NumPy** - Numerical computing
- **Matplotlib & Seaborn** - Data visualization
- **Joblib** - Model persistence

## 📈 Model Performance

The models are evaluated using multiple metrics:
- **Accuracy** - Overall correctness
- **Precision** - Positive prediction accuracy
- **Recall (Sensitivity)** - True positive rate (most important for medical diagnosis)
- **F1-Score** - Harmonic mean of precision and recall
- **ROC-AUC** - Area Under the Curve
- **Specificity** - True negative rate

## 💻 How to Run

### Prerequisites
```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib
```

### Execute the Pipeline

**Step 1: Data Exploration**
```bash
python 01_exploration_visualisation.py
```

**Step 2: Data Preprocessing**
```bash
python 02_pretraitement_donnees.py
```

**Step 3: Model Training & Evaluation**
```bash
python 03_entrainement_evaluation.py
```

**Step 4: Interactive Prediction Interface**
```bash
python 04_interface_systeme.py
```

## 🎓 Key Learning Outcomes

- Data preprocessing techniques for medical datasets
- Handling imbalanced datasets
- Model comparison and selection
- Feature engineering and scaling
- Cross-validation strategies
- Performance metrics for healthcare applications

## 👨‍💻 Author

**MAY Thamila**  
Master 1 - Artificial Intelligence  
University Abderrahmane Mira, Béjaïa, Algeria

## 📝 Academic Context

This project was developed as part of the Machine Learning curriculum, demonstrating:
- Complete ML pipeline implementation
- Medical data analysis
- Model evaluation and comparison
- Practical application of ML theory

## 📄 License

This project is for educational purposes.

---

**Note:** This project focuses on educational ML implementation. For real medical diagnosis, consult qualified healthcare professionals.
