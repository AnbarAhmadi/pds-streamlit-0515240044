# -*- coding: utf-8 -*-
"""
@title: E-Commerce Shipping - Late Delivery Classification
@dataset: E-Commerce Shipping Data (Prachi Gopalani, Kaggle)
"""

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


# ==============================
# 1. App configuration
# ==============================
st.set_page_config(
    page_title="E-Commerce Shipping Delay Prediction",
    layout="wide"
)

st.title("E-Commerce Shipping Delay Prediction")

# ==============================
# 2. Load dataset
# ==============================
@st.cache_data
def load_data():
    return pd.read_csv("data/ecommerce_shipping.csv", encoding="utf-8-sig")

df = load_data()
df = df.drop(columns=["ID"])  # ID is only a row number

target = "Reached.on.Time_Y.N"
target_names = {0: "On time (0)", 1: "Not on time (1)"}

X = df.drop(columns=[target])
y = df[target]

# ==============================
# 3. Train / test split (BEFORE encoding)
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=1903,
    stratify=y
)

# ==============================
# 4. One-hot encoding (learned from X_train only)
# ==============================
X_train_enc = pd.get_dummies(X_train, drop_first=True, dtype=int)

# X_test follows the columns of X_train
X_test_enc = pd.get_dummies(X_test, dtype=int)
X_test_enc = X_test_enc.reindex(columns=X_train_enc.columns, fill_value=0)

# ==============================
# 5. Model training
# ==============================
@st.cache_resource
def train_model(X_train_enc, y_train):
    model = RandomForestClassifier(n_estimators=100, random_state=1903)
    model.fit(X_train_enc, y_train)  # fit on the training data only
    return model

model = train_model(X_train_enc, y_train)

test_pred = model.predict(X_test_enc)
accuracy = accuracy_score(y_test, test_pred)
error_rate = 1 - accuracy

# ==============================
# 6. Sidebar: model performance
# ==============================
st.sidebar.header("Model Performance")
st.sidebar.metric("Test Accuracy", f"{accuracy:.2%}")
st.sidebar.metric("Test Error Rate", f"{error_rate:.2%}")
st.sidebar.write("Random Forest, evaluated on the 30% test set.")

# ==============================
# 7. Tabs
# ==============================
tab0, tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "Introduction",
    "1. Data Overview",
    "2. Visualization",
    "3. Pre-processing",
    "4. Feature Importance",
    "5. Model",
    "6. Prediction"
])

# ==============================
# 7.1 Tab 0: Introduction
# ==============================
with tab0:
    st.header("Introduction")

    st.write(
        """
        **Aim of the project:** This app predicts whether an online order will arrive
        **on time or late**. It uses order information such as shipment mode, product weight,
        discount and customer care calls.

        **Why it matters:** Online shopping keeps growing, and late deliveries make customers
        unhappy and cost companies money. If a company knows early which orders are risky,
        it can warn the customer, choose a faster shipment mode or check the warehouse
        before a problem happens. This tool can help e-commerce companies and logistics teams.
        """
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Orders in the dataset", f"{df.shape[0]:,}")
    col2.metric("Predictive variables", X.shape[1])
    col3.metric("Test accuracy", f"{accuracy:.2%}")

    st.subheader("How the app works")
    st.write(
        """
        The app follows a complete data science workflow, one tab per step:

        1. **Data Overview** - the dataset, its variables and the class distribution.
        2. **Visualization** - histogram, box plot and scatter plot with explanations.
        3. **Pre-processing** - missing values, correlation, one-hot encoding and scale check.
        4. **Feature Importance** - which variables matter most for the prediction.
        5. **Model** - Random Forest classifier, train/test split and test results.
        6. **Prediction** - enter a new order and get a prediction.

        The model's accuracy and error rate are always visible in the sidebar.
        """
    )

    st.subheader("Methods at a glance")
    st.write(
        """
        - **Task:** binary classification (target `Reached.on.Time_Y.N`: 1 = late, 0 = on time)
        - **Algorithm:** Random Forest (100 decision trees)
        - **Evaluation:** hold-out method, stratified 70% training / 30% test split, accuracy and error rate
        - **Data leakage prevention:** everything the model learns comes from the training data only
        """
    )

    st.caption("Dataset: E-Commerce Shipping Data (Prachi Gopalani, Kaggle). Programming for Data Science term project.")

# ==============================
# 8. Tab 1: Data Overview
# ==============================
with tab1:
    st.header("Data Overview")

    st.write(
        """
        **Source:** [E-Commerce Shipping Data (Prachi Gopalani, Kaggle)](https://www.kaggle.com/datasets/prachi13/customer-analytics)

        **Problem:** Predict whether an order will reach the customer **on time or not**.
        Late deliveries hurt customer satisfaction, so a company that can spot risky
        shipments early can act before the customer is disappointed.

        **One row** is one shipped product order. The **target** is `Reached.on.Time_Y.N`
        (1 = NOT on time, 0 = on time). The **predictors** are the other columns:
        warehouse block, mode of shipment, customer care calls, customer rating,
        product cost, prior purchases, product importance, gender, discount and weight.
        The `ID` column is dropped because it is only a row number.
        """
    )

    st.subheader("Data Preview")
    rows_to_show = st.slider("Select number of rows to display:", 5, 50, 10)
    st.dataframe(df.head(rows_to_show), width="stretch")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Shape")
        st.write(f"**Rows:** {df.shape[0]}")
        st.write(f"**Columns:** {df.shape[1]} (including the target)")

    with col2:
        st.subheader("Data Types")
        dtypes_df = pd.DataFrame({
            "Column": df.columns,
            "Data Type": df.dtypes.astype(str)
        })
        st.dataframe(dtypes_df, width="stretch")

    st.subheader("Summary Statistics")
    st.write(
        """
        `describe(include="all")` summarizes numeric and text columns together.
        For text columns it shows the number of unique values and the most frequent one.
        """
    )
    st.dataframe(df.describe(include="all"), width="stretch")

    st.subheader("Class Distribution")
    class_counts = y.value_counts().sort_index()

    col1, col2 = st.columns([2, 1])

    with col1:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar([target_names[i] for i in class_counts.index], class_counts.values)
        ax.set_xlabel("Delivery Result")
        ax.set_ylabel("Number of Orders")
        ax.set_title("Class Distribution of the Target")
        st.pyplot(fig)

    with col2:
        st.write(
            f"""
            About **{class_counts[1] / len(y):.1%}** of the orders are NOT on time
            and **{class_counts[0] / len(y):.1%}** are on time. The classes are
            fairly balanced, so accuracy is a reasonable metric. A model that always
            predicts "not on time" would already be right about 60% of the time.
            """
        )

# ==============================
# 9. Tab 2: Visualization
# ==============================
with tab2:
    st.header("Visualization")

    numeric_cols = X.select_dtypes(include="number").columns.tolist()

    # Histogram
    st.subheader("Histogram")
    col1, col2 = st.columns([2, 1])

    with col1:
        hist_var = st.selectbox("Select a numeric variable:", numeric_cols, key="hist_var")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(data=df, x=hist_var, bins=30, ax=ax)
        ax.set_xlabel(hist_var)
        ax.set_ylabel("Number of Orders")
        ax.set_title(f"Histogram of {hist_var}")
        st.pyplot(fig)

    with col2:
        st.write(
            """
            A histogram shows how the values of one variable are spread out.
            Look at the shape: is it symmetric, skewed, or does it have gaps?
            For example, `Discount_offered` is strongly skewed to the right
            (most orders get a small discount), while `Customer_rating` is almost flat.
            """
        )

    # Box plot
    st.subheader("Box Plot (Numeric Variable vs Target)")
    col1, col2 = st.columns([2, 1])

    with col1:
        box_var = st.selectbox("Select a numeric variable:", numeric_cols, key="box_var")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.boxplot(data=df, x=target, y=box_var, ax=ax)
        ax.set_xticks([0, 1])
        ax.set_xticklabels([target_names[0], target_names[1]])
        ax.set_xlabel("Delivery Result")
        ax.set_ylabel(box_var)
        ax.set_title(f"{box_var} by Delivery Result")
        st.pyplot(fig)

    with col2:
        st.write(
            """
            The box plot compares the variable for on-time and late orders.
            If the two boxes sit at clearly different heights, the variable helps
            separate the classes. `Discount_offered` and `Weight_in_gms` show the
            clearest difference: late orders tend to have higher discounts and lower weights.
            """
        )

    # Scatter plot
    st.subheader("Scatter Plot (Colored by Target)")
    col1, col2 = st.columns([2, 1])

    with col1:
        x_var = st.selectbox("Select the x variable:", numeric_cols, index=numeric_cols.index("Discount_offered"), key="x_var")
        y_var = st.selectbox("Select the y variable:", numeric_cols, index=numeric_cols.index("Weight_in_gms"), key="y_var")
        plot_df = df.copy()
        plot_df["Delivery Result"] = plot_df[target].map(target_names)
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.scatterplot(data=plot_df, x=x_var, y=y_var, hue="Delivery Result", alpha=0.4, ax=ax)
        ax.set_xlabel(x_var)
        ax.set_ylabel(y_var)
        ax.set_title(f"{y_var} vs {x_var}")
        st.pyplot(fig)

    with col2:
        st.write(
            """
            The scatter plot shows two variables at once and colors each point by the result.
            With the default choice, orders with a discount above about 10 are almost all late,
            while orders with small discounts are mixed. Many points overlap because
            several variables have only a few distinct values.
            """
        )

# ==============================
# 10. Tab 3: Pre-processing
# ==============================
with tab3:
    st.header("Pre-processing")

    # Missing values
    st.subheader("Missing Values Check")
    missing_df = pd.DataFrame({
        "Column": df.columns,
        "Missing Values": df.isnull().sum().values
    })

    col1, col2 = st.columns([2, 1])

    with col1:
        st.dataframe(missing_df, width="stretch")

    with col2:
        if df.isnull().sum().sum() == 0:
            st.write("**There are no missing values** in any column, so no imputation or row removal is needed.")
        else:
            st.write("**Some columns have missing values** and they must be handled before modelling.")

    # Correlation heatmap (training data only)
    st.subheader("Correlation Heatmap")
    train_df = X_train.copy()
    train_df[target] = y_train
    corr_matrix = train_df.select_dtypes(include="number").corr()

    col1, col2 = st.columns([2, 1])

    with col1:
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5, ax=ax)
        ax.set_title("Correlation Heatmap of Numeric Variables (Training Data)")
        st.pyplot(fig)

    with col2:
        st.write(
            """
            The heatmap uses the **training data only**. The target has its strongest
            correlation with `Discount_offered` (about +0.39) and `Weight_in_gms` (about -0.28);
            all other correlations with the target are close to 0.
            Predictors are mostly weakly related to each other, so there is little redundancy.
            Correlation only captures linear relations, so we also check feature importance.
            """
        )

    # One-hot encoding
    st.subheader("One-Hot Encoding")
    st.write(
        """
        Random Forest in scikit-learn needs numbers, so the text columns are converted with
        `pd.get_dummies(drop_first=True, dtype=int)`. `drop_first=True` removes one category per
        column to avoid duplicated information. The encoding is learned from `X_train`, and
        `X_test` is then aligned to the same columns with `reindex`.
        """
    )

    col1, col2 = st.columns(2)

    with col1:
        st.write(f"**Before encoding** (X_train, {X_train.shape[1]} columns)")
        st.dataframe(X_train.head(), width="stretch")

    with col2:
        st.write(f"**After encoding** (X_train, {X_train_enc.shape[1]} columns)")
        st.dataframe(X_train_enc.head(), width="stretch")

    # Scale check
    st.subheader("Scale Check")
    scale_df = X_train.select_dtypes(include="number").describe().T[["min", "max", "mean", "std"]]

    col1, col2 = st.columns([2, 1])

    with col1:
        st.dataframe(scale_df, width="stretch")

    with col2:
        st.write(
            """
            The numeric variables are on very different scales (ratings from 1 to 5,
            weight up to about 7800 grams). **We do not scale them.** A Random Forest splits
            on thresholds of one variable at a time, so the scale does not change the result.
            Scaling would only matter for distance-based models such as KNN.
            """
        )

# ==============================
# 11. Tab 4: Feature Importance
# ==============================
with tab4:
    st.header("Feature Importance")

    importance_df = pd.DataFrame({
        "Feature": X_train_enc.columns,
        "Importance": model.feature_importances_
    }).sort_values("Importance", ascending=False).reset_index(drop=True)

    st.write(
        """
        The importance values come from the Random Forest fitted on **X_train only**.
        Each value shows how much a feature reduces impurity in the trees, and all values add up to 1.
        """
    )

    col1, col2 = st.columns([1, 2])

    with col1:
        st.dataframe(importance_df, width="stretch")

    with col2:
        fig, ax = plt.subplots(figsize=(7, 6))
        sns.barplot(data=importance_df, x="Importance", y="Feature", ax=ax)
        ax.set_xlabel("Importance")
        ax.set_ylabel("Feature")
        ax.set_title("Random Forest Feature Importance")
        st.pyplot(fig)

    st.write(
        """
        **Interpretation:** `Weight_in_gms`, `Discount_offered` and `Cost_of_the_Product` are the
        most important features and together carry most of the importance. The encoded
        categories (warehouse block, shipment mode, gender, product importance) have low
        importance. This agrees with the correlation heatmap, where discount and weight were the
        strongest variables. Note that importance shows which features the model uses,
        not that they cause late deliveries.
        """
    )

# ==============================
# 12. Tab 5: Model
# ==============================
with tab5:
    st.header("Model")

    st.write(
        """
        **Why Random Forest?** It combines many decision trees, handles numeric and encoded
        categorical variables without scaling, can capture non-linear relations, and gives
        feature importance. It is also a model we used in class, so it is easy to explain.
        """
    )

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Setup")
        st.write(f"**Training rows:** {X_train.shape[0]} (70%)")
        st.write(f"**Test rows:** {X_test.shape[0]} (30%)")
        st.write("**Split:** `train_test_split(test_size=0.3, random_state=1903, stratify=y)`")
        st.write("**Model:** `RandomForestClassifier(n_estimators=100, random_state=1903)`")
        st.write(
            "The split is done **before** encoding, so the test data never influences "
            "the encoding or the model (no data leakage)."
        )

    with col2:
        st.subheader("Test Results")
        st.write(f"**Test accuracy:** {accuracy:.2%}")
        st.write(f"**Test error rate:** {error_rate:.2%}")
        baseline = y_train.value_counts(normalize=True).max()
        st.write(f"**Baseline (always predict the most common class):** {baseline:.2%}")
        st.write(
            "The model is better than the baseline, but the improvement is modest, "
            "so late deliveries are only partly explained by these variables."
        )

# ==============================
# 13. Tab 6: Prediction
# ==============================
with tab6:
    st.header("Prediction")

    st.write(
        """
        Enter the details of an order and the model predicts whether it will arrive on time.
        The input is encoded in the same way as the training data.
        """
    )

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            warehouse = st.selectbox("Warehouse block", sorted(X_train["Warehouse_block"].unique()))
            mode = st.selectbox("Mode of shipment", sorted(X_train["Mode_of_Shipment"].unique()))
            importance = st.selectbox("Product importance", sorted(X_train["Product_importance"].unique()))
            gender = st.selectbox("Gender", sorted(X_train["Gender"].unique()))

        with col2:
            calls = st.number_input("Customer care calls", int(X_train["Customer_care_calls"].min()), int(X_train["Customer_care_calls"].max()), int(X_train["Customer_care_calls"].median()))
            rating = st.number_input("Customer rating", int(X_train["Customer_rating"].min()), int(X_train["Customer_rating"].max()), int(X_train["Customer_rating"].median()))
            prior = st.number_input("Prior purchases", int(X_train["Prior_purchases"].min()), int(X_train["Prior_purchases"].max()), int(X_train["Prior_purchases"].median()))

        with col3:
            cost = st.number_input("Cost of the product", int(X_train["Cost_of_the_Product"].min()), int(X_train["Cost_of_the_Product"].max()), int(X_train["Cost_of_the_Product"].median()))
            discount = st.number_input("Discount offered", int(X_train["Discount_offered"].min()), int(X_train["Discount_offered"].max()), int(X_train["Discount_offered"].median()))
            weight = st.number_input("Weight (grams)", int(X_train["Weight_in_gms"].min()), int(X_train["Weight_in_gms"].max()), int(X_train["Weight_in_gms"].median()))

        submitted = st.form_submit_button("Predict")

    if submitted:
        input_df = pd.DataFrame({
            "Warehouse_block": [warehouse],
            "Mode_of_Shipment": [mode],
            "Customer_care_calls": [calls],
            "Customer_rating": [rating],
            "Cost_of_the_Product": [cost],
            "Prior_purchases": [prior],
            "Product_importance": [importance],
            "Gender": [gender],
            "Discount_offered": [discount],
            "Weight_in_gms": [weight]
        })

        # no drop_first here: reindex removes the baseline columns
        input_enc = pd.get_dummies(input_df, dtype=int)
        input_enc = input_enc.reindex(columns=X_train_enc.columns, fill_value=0)

        pred_class = model.predict(input_enc)[0]
        probs = model.predict_proba(input_enc)[0]

        st.subheader("Result")
        if pred_class == 1:
            st.error(f"Predicted class: **{target_names[1]}** - this order is likely to be late.")
        else:
            st.success(f"Predicted class: **{target_names[0]}** - this order is likely to arrive on time.")

        prob_df = pd.DataFrame({
            "Class": [target_names[c] for c in model.classes_],
            "Probability": [f"{p:.2%}" for p in probs]
        })
        st.table(prob_df)

    st.info(f"Model test accuracy: {accuracy:.2%} | Test error rate: {error_rate:.2%}")
