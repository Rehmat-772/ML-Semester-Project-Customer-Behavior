# Intelligent Customer Behavior Analysis and Dynamic Marketing Strategy

**GitHub Repository:** [https://github.com/ZayniBaloch/ML-Semester-Project-Customer-Behavior](https://github.com/ZayniBaloch/ML-Semester-Project-Customer-Behavior)

This repository contains the Semester Project for Machine Learning Fundamentals (LAB Final) at COMSATS University Islamabad, Abbottabad Campus.

The project implements a complete, data-driven customer marketing recommendation pipeline using PCA, LDA, supervised classification and regression, and Tabular/Deep Q-Learning Reinforcement Learning, complete with an interactive Streamlit GUI dashboard.

---

## Folder Structure

```
project-root/
 ├── data/
 │    ├── download_data.py             # Script to download raw Online Retail.xlsx
 │    ├── cleaned_transactions.csv     # Cleaned transaction data (generated)
 │    ├── customer_features.csv        # Engineered customer-level RFM features (generated)
 │    ├── train_features.csv           # Training split features (generated)
 │    ├── val_features.csv             # Validation split features (generated)
 │    └── test_features.csv            # Test split features (generated)
 ├── notebooks/
 │    ├── 01_data_preprocessing.ipynb  # Cleaning and feature engineering
 │    ├── 02_pca_lda.ipynb             # Dimensionality reduction (PCA and LDA)
 │    ├── 03_classification.ipynb      # Supervised learning: Classification models
 │    ├── 04_regression.ipynb          # Supervised learning: Spend Regression models
 │    └── 05_qlearning_dqn.ipynb       # Tabular Q-Learning and DQN training
 ├── src/
 │    ├── __init__.py
 │    ├── preprocessing.py             # Data processing library
 │    ├── models.py                    # PyTorch Neural Network definitions
 │    └── rl_env.py                    # RL environment & agents
 ├── models/                           # Saved .pkl and .pt model artifacts (generated)
 ├── app.py                            # Streamlit GUI dashboard
 ├── category_map.json                 # Keyword-to-category mapping JSON
 ├── requirements.txt                  # Python dependencies
 ├── README.md                         # This file
 ├── generate_report.py                # Script to compile report.pdf
 └── report.pdf                        # Final written report PDF (generated)
```

---

## Installation & Setup

1. **Clone the repository** (or unzip the copy).
2. **Install the dependencies**:
   ```bash
   pip install -r requirements.txt
   pip install fpdf2
   ```

---

## Execution Guide

### Step 1: Run the Training Notebooks (Pipeline)
You can run the Jupyter notebooks in order from `01` to `05` using any Jupyter server, or run the automated pipeline command:
```bash
python generate_notebooks.py
python -c "import os; [os.system(f'jupyter nbconvert --to notebook --execute notebooks/{f} --inplace') for f in sorted(os.listdir('notebooks')) if f.endswith('.ipynb')]"
```

Alternatively, run them inside Jupyter Lab / VS Code. They will generate all cleaned datasets (`data/`), train all classifiers, regressors, and RL policies, and save them to the `models/` directory.

### Step 2: Run the Streamlit Dashboard
Launch the interactive marketing GUI dashboard:
```bash
streamlit run app.py
```
This launches a browser window showing customer profiles, dimensionality reduction plots, and the RL agent's recommended marketing action.

### Step 3: Compile the PDF Report
To build the final written project report (`report.pdf`), run:
```bash
python generate_report.py
```
This compiles the report including the tables, discussion, and generated plots.
