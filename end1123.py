#!/usr/bin/env python
# coding: utf-8

# In[1]:


#Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix,precision_score
from sklearn.metrics import recall_score,f1_score
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB


# In[2]:


#Load Dataset
df = pd.read_csv("heart.csv")
df.head()


# In[3]:


#Dataset Shape
print("Dataset shape:", df.shape)


# In[4]:


#Column Names
print("Columns:")
print(df.columns)


# In[5]:


#Dataset Information
df.info()


# In[6]:


#Check Missing Values
print("Missing Values:")
print(df.isnull().sum())

#Check Duplicates
print("Number of Duplicates:", df.duplicated().sum())


# In[7]:


#Check Hidden Zeros (Cholesterol problem)
print("Cholesterol = 0:", (df["Cholesterol"] == 0).sum())
print("RestingBP = 0:", (df["RestingBP"] == 0).sum())


# In[8]:


#Handle RestingBP (remove the row with 0)
df = df[df["RestingBP"] != 0]

#Mark missing Cholesterol before changing it
df["Chol_missing"] = (df["Cholesterol"] == 0).astype(int)

#Replace 0 with NaN, then fill with median
df["Cholesterol"] = df["Cholesterol"].replace(0, np.nan)
df["Cholesterol"] = df["Cholesterol"].fillna(df["Cholesterol"].median())


# In[9]:


#Encoding
df = pd.get_dummies(df, drop_first=True)


# In[11]:


#Select Features and Target
X = df.drop("HeartDisease", axis=1)
y = df["HeartDisease"]


# In[12]:


#Check Target
print(y.value_counts())


# In[13]:


import matplotlib.pyplot as plt

y.value_counts().plot(
    kind="bar",
    rot=0
)

plt.title("heart deasese Distribution")
plt.xlabel("heart deasese")
plt.ylabel("Number of Samples")
plt.show()


# In[14]:


#Split the Data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# In[15]:


#Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# In[16]:


#KNN
knn_model = KNeighborsClassifier(n_neighbors=7)
knn_model.fit(X_train_scaled, y_train)
y_pred_knn = knn_model.predict(X_test_scaled)


# In[17]:


print("Train Accuracy:", knn_model.score(X_train_scaled, y_train))
print("Accuracy:", accuracy_score(y_test, y_pred_knn))
print("Precision:", precision_score(y_test, y_pred_knn))
print("Recall:", recall_score(y_test, y_pred_knn))
print("F1-score:", f1_score(y_test, y_pred_knn))
print(classification_report(y_test, y_pred_knn))


# In[18]:


cm = confusion_matrix(y_test, y_pred_knn)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["No Disease", "Disease"],
            yticklabels=["No Disease", "Disease"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("KNN Confusion Matrix")
plt.show()


# In[19]:


#Decision Tree
dt_model = DecisionTreeClassifier(max_depth=4, min_samples_leaf=4, random_state=42)
dt_model.fit(X_train, y_train)
y_pred_dt = dt_model.predict(X_test)


# In[20]:


print("Train Accuracy:", dt_model.score(X_train, y_train))
print("Accuracy:", accuracy_score(y_test, y_pred_dt))
print("Precision:", precision_score(y_test, y_pred_dt))
print("Recall:", recall_score(y_test, y_pred_dt))
print("F1-score:", f1_score(y_test, y_pred_dt))
print(classification_report(y_test, y_pred_dt))


# In[21]:


cm = confusion_matrix(y_test, y_pred_dt)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["No Disease", "Disease"],
            yticklabels=["No Disease", "Disease"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Decision Tree Confusion Matrix")
plt.show()


# In[22]:


#Decision Tree Plot
plt.figure(figsize=(22, 10))
plot_tree(dt_model,
          feature_names=X.columns,
          class_names=["No Disease", "Disease"],
          filled=True,
          rounded=True,
          fontsize=9)
plt.title("Decision Tree")
plt.show()


# In[23]:


#Random Forest
rf_model = RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_leaf=4, random_state=42)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)


# In[24]:


print("Train Accuracy:", rf_model.score(X_train, y_train))
print("Accuracy:", accuracy_score(y_test, y_pred_rf))
print("Precision:", precision_score(y_test, y_pred_rf))
print("Recall:", recall_score(y_test, y_pred_rf))
print("F1-score:", f1_score(y_test, y_pred_rf))
print(classification_report(y_test, y_pred_rf))


# In[25]:


cm = confusion_matrix(y_test, y_pred_rf)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["No Disease", "Disease"],
            yticklabels=["No Disease", "Disease"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Random Forest Confusion Matrix")
plt.show()


# In[26]:


#Decision Tree Plot
plt.figure(figsize=(22, 10))
plot_tree(dt_model,
          feature_names=X.columns,
          class_names=["No Disease", "Disease"],
          filled=True,
          rounded=True,
          fontsize=9)
plt.title("Decision Tree")
plt.show()


# In[27]:


#Random Forest Feature Importance
plt.figure(figsize=(10, 6))
plt.barh(X.columns, rf_model.feature_importances_)
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.title("Random Forest Feature Importance")
plt.show()


# In[28]:


#Random Forest - Plot One Tree
plt.figure(figsize=(22, 10))
plot_tree(rf_model.estimators_[0],
          max_depth=3,
          feature_names=X.columns,
          class_names=["No Disease", "Disease"],
          filled=True,
          rounded=True,
          fontsize=9)
plt.title("Random Forest - Tree Number 1 (first 3 levels)")
plt.show()


# In[31]:


#Naive Bayes
nb_model = GaussianNB()
nb_model.fit(X_train_scaled, y_train)
y_pred_nb = nb_model.predict(X_test_scaled)


# In[32]:


print("Train Accuracy:", nb_model.score(X_train_scaled, y_train))
print("Accuracy:", accuracy_score(y_test, y_pred_nb))
print("Precision:", precision_score(y_test, y_pred_nb))
print("Recall:", recall_score(y_test, y_pred_nb))
print("F1-score:", f1_score(y_test, y_pred_nb))
print(classification_report(y_test, y_pred_nb))


# In[33]:


cm = confusion_matrix(y_test, y_pred_nb)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["No Disease", "Disease"],
            yticklabels=["No Disease", "Disease"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Naive Bayes Confusion Matrix")
plt.show()


# In[34]:


# Compare All Models

preds = {
    "KNN": y_pred_knn,
    "Naive Bayes": y_pred_nb,
    "Decision Tree": y_pred_dt,
    "Random Forest": y_pred_rf
}

comparison = pd.DataFrame({
    "Accuracy": [accuracy_score(y_test, p) for p in preds.values()],
    "Precision": [precision_score(y_test, p, zero_division=0) for p in preds.values()],
    "Recall": [recall_score(y_test, p, zero_division=0) for p in preds.values()],
    "F1-score": [f1_score(y_test, p, zero_division=0) for p in preds.values()]
}, index=preds.keys())

print(comparison.round(3))

comparison.plot(kind="bar", figsize=(11, 6))

plt.title("Models Comparison")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=30)
plt.legend(loc="lower right")
plt.show()


# In[35]:


# Cross-Validation Comparison
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

cv_models = {
    "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7)),
    "Naive Bayes": make_pipeline(StandardScaler(), GaussianNB()),
    "Decision Tree": DecisionTreeClassifier(max_depth=4, min_samples_leaf=4, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_leaf=4, random_state=42)
}

cv_results = {}

for name, m in cv_models.items():
    s = cross_val_score(m, X, y, cv=cv)
    cv_results[name] = s.mean()
    print(f"{name:20s} Mean: {s.mean():.3f} (+/- {s.std():.3f})")

pd.Series(cv_results).sort_values().plot(kind="barh", figsize=(8, 5))

plt.title("Cross-Validation Accuracy")
plt.xlabel("Accuracy")
plt.xlim(0, 1)
plt.show()


# In[36]:


#pip install gradio


# In[39]:


# ==========================================================
# HEART DISEASE PREDICTION - COMPLETE PROJECT
# Preprocessing + Training + Evaluation + Gradio GUI
# ==========================================================

# 1. IMPORT LIBRARIES
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import gradio as gr

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ==========================================================
# 2. LOAD DATA
# ==========================================================

df = pd.read_csv("heart.csv")

print("Original Dataset:", df.shape)
print(df.head())

# ==========================================================
# 3. DATA PREPROCESSING
# ==========================================================

# Remove invalid RestingBP rows
df = df[df["RestingBP"] != 0].copy()

# Cholesterol missing indicator
df["Chol_missing"] = (df["Cholesterol"] == 0).astype(int)

# Calculate median
chol_median = df.loc[
    df["Cholesterol"] != 0, "Cholesterol"
].median()

# Replace zero with median
df["Cholesterol"] = df["Cholesterol"].replace(
    0, chol_median
)

# Separate features and target
X_raw = df.drop("HeartDisease", axis=1)
y = df["HeartDisease"]

# One Hot Encoding
categorical_columns = [
    "Sex",
    "ChestPainType",
    "RestingECG",
    "ExerciseAngina",
    "ST_Slope"
]

X = pd.get_dummies(
    X_raw,
    columns=categorical_columns,
    dtype=int
)

# ==========================================================
# 4. TRAIN TEST SPLIT
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)

# ==========================================================
# 5. DEFINE MODELS
# ==========================================================

models = {

    "KNN": Pipeline([
        ("scaler", StandardScaler()),
        ("model", KNeighborsClassifier(n_neighbors=7))
    ]),

    "Naive Bayes": Pipeline([
        ("scaler", StandardScaler()),
        ("model", GaussianNB())
    ]),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=4,
        min_samples_leaf=4,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=6,
        min_samples_leaf=4,
        random_state=42
    )
}

# ==========================================================
# 6. TRAIN MODELS AND EVALUATION
# ==========================================================

predictions = {}
comparison_rows = []
cv_rows = []

for name, model in models.items():

    print("Training:", name)

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    predictions[name] = y_pred

    comparison_rows.append({

        "Model": name,

        "Accuracy": accuracy_score(
            y_test, y_pred
        ),

        "Precision": precision_score(
            y_test, y_pred, zero_division=0
        ),

        "Recall": recall_score(
            y_test, y_pred, zero_division=0
        ),

        "F1-score": f1_score(
            y_test, y_pred, zero_division=0
        )
    })

    # Cross Validation
    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=5,
        scoring="accuracy"
    )

    cv_rows.append({

        "Model": name,
        "Mean": scores.mean(),
        "Std": scores.std()

    })

# Comparison DataFrame
comparison = pd.DataFrame(
    comparison_rows
).set_index("Model")

# Cross Validation DataFrame
cv_df = pd.DataFrame(
    cv_rows
).set_index("Model")

print("\nMODEL COMPARISON")
print(comparison)

print("\nCROSS VALIDATION")
print(cv_df)

# ==========================================================
# 7. HELPER FUNCTIONS
# ==========================================================

def get_estimator(model):

    if hasattr(model, "named_steps"):
        return list(model.named_steps.values())[-1]

    return model


def prepare_input(
    age, sex, cp, bp, chol,
    fbs, ecg, maxhr, angina, oldpeak, slope
):

    chol_missing = 0

    if chol == 0:
        chol = chol_median
        chol_missing = 1

    row = {

        "Age": age,
        "RestingBP": bp,
        "Cholesterol": chol,
        "FastingBS": int(fbs),
        "MaxHR": maxhr,
        "Oldpeak": oldpeak,
        "Chol_missing": chol_missing

    }

    categories = {

        "Sex": sex,
        "ChestPainType": cp,
        "RestingECG": ecg,
        "ExerciseAngina": angina,
        "ST_Slope": slope

    }

    for feature, category in categories.items():

        dummy = f"{feature}_{category}"

        if dummy in X.columns:
            row[dummy] = 1

    return pd.DataFrame(
        [[row.get(col, 0) for col in X.columns]],
        columns=X.columns
    )


# ==========================================================
# 8. PREDICTION FUNCTION
# ==========================================================

def predict(
    model_choice,
    age, sex, cp, bp, chol,
    fbs, ecg, maxhr, angina, oldpeak, slope
):

    fig_cm = None
    fig_pie = None
    fig_importance = None
    fig_tree = None
    fig_comp = None
    fig_cv = None

    try:

        values = [
            age, sex, cp, bp, chol,
            fbs, ecg, maxhr, angina, oldpeak, slope
        ]

        if any(v is None for v in values):
            raise ValueError("Please fill in all inputs.")

        if age <= 0 or bp <= 0 or maxhr <= 0:
            raise ValueError("Invalid input values.")

        if chol < 0 or oldpeak < 0:
            raise ValueError("Invalid input values.")

        # Prepare patient data
        input_df = prepare_input(
            age, sex, cp, bp, chol,
            fbs, ecg, maxhr, angina, oldpeak, slope
        )

        # Selected model
        model = models[model_choice]

        # Prediction
        prediction = int(model.predict(input_df)[0])

        estimator = get_estimator(model)

        # Probability
        probabilities = model.predict_proba(input_df)[0]

        classes = list(estimator.classes_)

        disease_prob = float(
            probabilities[classes.index(1)]
        )

        no_disease_prob = 1 - disease_prob

        result = (
            "Heart Disease"
            if prediction == 1
            else "No Heart Disease"
        )

        # Result Text
        result_text = (

            f"Selected Model: {model_choice}\n"

            f"Prediction: {result}\n"

            f"Disease Probability: {disease_prob:.2%}\n"

            f"Accuracy: {comparison.loc[model_choice, 'Accuracy']:.2%}\n"

            f"Precision: {comparison.loc[model_choice, 'Precision']:.2%}\n"

            f"Recall: {comparison.loc[model_choice, 'Recall']:.2%}\n"

            f"F1-Score: {comparison.loc[model_choice, 'F1-score']:.2%}"

        )

        probability_output = {

            "Heart Disease": disease_prob,
            "No Heart Disease": no_disease_prob

        }

        # ==================================================
        # 9. CONFUSION MATRIX
        # ==================================================

        cm = confusion_matrix(
            y_test,
            predictions[model_choice],
            labels=[0, 1]
        )

        fig_cm, ax = plt.subplots(figsize=(5, 4))

        ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=["No Disease", "Disease"]
        ).plot(
            ax=ax,
            cmap="Blues",
            colorbar=False
        )

        ax.set_title(
            f"{model_choice} - Confusion Matrix"
        )

        fig_cm.tight_layout()

        # ==================================================
        # 10. PIE CHART
        # ==================================================

        fig_pie, ax = plt.subplots(figsize=(5, 4))

        ax.pie(
            [disease_prob, no_disease_prob],
            labels=[
                "Heart Disease",
                "No Heart Disease"
            ],
            autopct="%1.1f%%",
            startangle=90
        )

        ax.set_title(
            f"{model_choice} - Prediction Probability"
        )

        fig_pie.tight_layout()

        show_importance = False
        show_tree = False

        # ==================================================
        # 11. DECISION TREE
        # ==================================================

        if model_choice == "Decision Tree":

            show_tree = True

            dt = get_estimator(model)

            fig_tree, ax = plt.subplots(
                figsize=(18, 9)
            )

            plot_tree(
                dt,
                feature_names=list(X.columns),
                class_names=[
                    "No Disease",
                    "Disease"
                ],
                filled=True,
                rounded=True,
                ax=ax,
                fontsize=8
            )

            ax.set_title("Decision Tree")

            fig_tree.tight_layout()

        # ==================================================
        # 12. RANDOM FOREST
        # ==================================================

        elif model_choice == "Random Forest":

            show_tree = True
            show_importance = True

            rf = get_estimator(model)

            # Feature Importance
            importance = pd.Series(
                rf.feature_importances_,
                index=X.columns
            ).sort_values()

            fig_importance, ax = plt.subplots(
                figsize=(8, 6)
            )

            importance.plot(
                kind="barh",
                ax=ax
            )

            ax.set_title(
                "Random Forest Feature Importance"
            )

            ax.set_xlabel("Importance")

            fig_importance.tight_layout()

            # One Tree from Random Forest
            fig_tree, ax = plt.subplots(
                figsize=(18, 9)
            )

            plot_tree(
                rf.estimators_[0],
                feature_names=list(X.columns),
                class_names=[
                    "No Disease",
                    "Disease"
                ],
                filled=True,
                rounded=True,
                max_depth=3,
                ax=ax,
                fontsize=7
            )

            ax.set_title(
                "One Tree from Random Forest"
            )

            fig_tree.tight_layout()

        # ==================================================
        # 13. MODEL COMPARISON
        # ==================================================

        fig_comp, ax = plt.subplots(
            figsize=(9, 5)
        )

        comparison[
            ["Accuracy", "Precision", "Recall", "F1-score"]
        ].plot(
            kind="bar",
            ax=ax
        )

        ax.set_title(
            "Model Performance Comparison"
        )

        ax.set_ylabel("Score")
        ax.set_ylim(0, 1)
        ax.tick_params(axis="x", rotation=20)

        ax.legend(loc="lower right")

        fig_comp.tight_layout()

        # ==================================================
        # 14. CROSS VALIDATION COMPARISON
        # ==================================================

        fig_cv, ax = plt.subplots(
            figsize=(8, 5)
        )

        sorted_cv = cv_df["Mean"].sort_values()

        sorted_cv.plot(
            kind="barh",
            ax=ax,
            xerr=cv_df.loc[
                sorted_cv.index, "Std"
            ],
            capsize=4
        )

        ax.set_title(
            "Cross Validation Accuracy"
        )

        ax.set_xlabel("Mean Accuracy")
        ax.set_xlim(0, 1)

        fig_cv.tight_layout()

        # ==================================================
        # 15. RETURN OUTPUTS
        # ==================================================

        return (

            result_text,
            probability_output,

            gr.update(
                value=fig_cm,
                visible=True
            ),

            gr.update(
                value=fig_pie,
                visible=True
            ),

            gr.update(
                value=fig_importance,
                visible=show_importance
            ),

            gr.update(
                value=fig_tree,
                visible=show_tree
            ),

            fig_comp,
            fig_cv

        )

    except Exception as e:

        return (

            f"ERROR: {str(e)}",
            {},

            gr.update(value=None, visible=False),
            gr.update(value=None, visible=False),
            gr.update(value=None, visible=False),
            gr.update(value=None, visible=False),

            None,
            None

        )


# ==========================================================
# 16. GRADIO INTERFACE
# ==========================================================

with gr.Blocks(
    title="Heart Disease Prediction"
) as demo:

    gr.Markdown(
        """
        # ❤️ Heart Disease Prediction

        ### Machine Learning Classification System

        Select your model and enter patient information.
        """
    )

    model_choice = gr.Dropdown(
        choices=list(models.keys()),
        label="Select Model",
        value="KNN"
    )

    gr.Markdown("## Patient Information")

    with gr.Row():

        with gr.Column():

            age = gr.Number(
                label="Age",
                value=50
            )

            sex = gr.Dropdown(
                ["M", "F"],
                label="Sex",
                value="M"
            )

            cp = gr.Dropdown(
                ["ATA", "NAP", "ASY", "TA"],
                label="Chest Pain Type",
                value="ASY"
            )

            bp = gr.Number(
                label="Resting BP",
                value=130
            )

            chol = gr.Number(
                label="Cholesterol (0 = Unknown)",
                value=200
            )

            fbs = gr.Dropdown(
                [0, 1],
                label="Fasting BS",
                value=0
            )

        with gr.Column():

            ecg = gr.Dropdown(
                ["Normal", "ST", "LVH"],
                label="Resting ECG",
                value="Normal"
            )

            maxhr = gr.Number(
                label="Max Heart Rate",
                value=140
            )

            angina = gr.Dropdown(
                ["N", "Y"],
                label="Exercise Angina",
                value="N"
            )

            oldpeak = gr.Number(
                label="Oldpeak",
                value=1.0
            )

            slope = gr.Dropdown(
                ["Up", "Flat", "Down"],
                label="ST Slope",
                value="Flat"
            )

    btn = gr.Button(
        "Predict",
        variant="primary"
    )

    gr.Markdown("## Prediction Result")

    out_text = gr.Textbox(
        label="Model Result",
        lines=7
    )

    out_label = gr.Label(
        label="Prediction Probability"
    )

    gr.Markdown(
        "## Selected Model Visualizations"
    )

    out_cm = gr.Plot(
        label="Confusion Matrix"
    )

    out_pie = gr.Plot(
        label="Prediction Pie Chart"
    )

    out_importance = gr.Plot(
        label="Random Forest Feature Importance",
        visible=False
    )

    out_tree = gr.Plot(
        label="Decision Tree",
        visible=False
    )

    gr.Markdown("---")

    gr.Markdown(
        "## Comparison Between All Models"
    )

    out_comparison = gr.Plot(
        label="Accuracy, Precision, Recall and F1-score"
    )

    out_cv = gr.Plot(
        label="Cross Validation Comparison"
    )

    # Button Click
    btn.click(

        fn=predict,

        inputs=[
            model_choice,
            age, sex, cp, bp, chol,
            fbs, ecg, maxhr, angina,
            oldpeak, slope
        ],

        outputs=[
            out_text,
            out_label,
            out_cm,
            out_pie,
            out_importance,
            out_tree,
            out_comparison,
            out_cv
        ]

    )

    gr.Markdown(
        """
        ---
        **Educational Project:** Predictions are experimental
        and are not intended for medical diagnosis.
        """
    )


# ==========================================================
# 17. LAUNCH
# ==========================================================

print("All Models Trained Successfully!")
print("Starting Gradio Interface...")

demo.launch(
    theme=gr.themes.Soft()
)

