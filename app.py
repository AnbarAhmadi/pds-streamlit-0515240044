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
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.feature_selection import chi2
from sklearn.preprocessing import MinMaxScaler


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
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "1. Data Overview",
    "2. Visualization",
    "3. Pre-processing",
    "4. Feature Importance",
    "5. Model",
    "6. Prediction"
])

# ==============================
# 8. Tab 1: Data Overview
# ==============================
with tab1:
    st.header("Data Overview")

    st.write(
        """
        - **Dataset:** E-Commerce Shipping Data (10,999 orders, 12 columns)
        - **Source:** [Kaggle - Prachi Gopalani](https://www.kaggle.com/datasets/prachi13/customer-analytics),
          data from an international e-commerce company that sells electronic products
        - **Problem:** predict whether an online order will reach the customer **on time or late**,
          using order information such as shipment mode, product weight, discount and customer care calls
          (a **binary classification** problem)
        - **Why it matters today:** online shopping keeps growing and customers expect fast delivery.
          Late orders lead to unhappy customers, complaints and lost sales. If a company knows early
          which orders are risky, it can warn the customer, choose a faster shipment mode or check
          the warehouse. This classifier can help e-commerce companies and logistics teams.
        - **One row:** one shipped customer order
        - **Target variable:** `Reached.on.Time_Y.N` (categorical, binary): **1 = NOT on time (late)**, **0 = on time**
        - **Predictive variables (10):**
            - *Categorical:* `Warehouse_block` (A, B, C, D, F), `Mode_of_Shipment` (Ship, Flight, Road),
              `Product_importance` (low, medium, high), `Gender` (F, M)
            - *Numeric:* `Customer_care_calls`, `Customer_rating` (1-5), `Cost_of_the_Product` (USD),
              `Prior_purchases`, `Discount_offered`, `Weight_in_gms`
            - The `ID` column is dropped because it is only a row number.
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

    st.write("**Numeric columns** - `df.describe()`")
    st.dataframe(df.describe(), width="stretch")
    st.write(
        """
        For each numeric column: count, mean, standard deviation (std), minimum,
        quartiles (25%, 50% = median, 75%) and maximum. The count is 10,999 everywhere,
        so there are no missing values. The ranges are very different (e.g. rating 1-5,
        weight up to about 7,800 grams), which is checked again in the scale check.
        """
    )

    st.write("**Categorical columns** - `df.describe(include=\"object\")`")
    st.dataframe(df.describe(include="object").astype(str), width="stretch")
    st.write(
        """
        For each categorical column: count, number of different categories (unique),
        the most frequent category (top) and how often it appears (freq).
        """
    )

    st.subheader("Class Distribution")
    class_counts = y.value_counts().sort_index()

    col1, col2, col3 = st.columns([1.2, 1, 0.8])  # col3 stays empty so the chart is smaller

    with col1:
        class_table = pd.DataFrame({
            "Delivery Result": [target_names[i] for i in class_counts.index],
            "Orders": class_counts.values,
            "Share": (class_counts.values / len(y)).round(3)
        })
        st.dataframe(class_table, width="stretch", hide_index=True)

        st.info(
            f"""
            The classes are only slightly imbalanced: about **{class_counts[1] / len(y):.0%}**
            of the orders are late and **{class_counts[0] / len(y):.0%}** are on time.
            Accuracy is still a fair metric here, but a model that always predicts
            "not on time" would already be right about 60% of the time, so the model
            is compared with this baseline.
            """
        )

    with col2:
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.bar(
            [target_names[i] for i in class_counts.index],
            class_counts.values,
            color=["#4C72B0", "#C44E52"]
        )
        ax.set_xlabel("Delivery Result")
        ax.set_ylabel("Number of Orders")
        ax.set_title("Class Distribution of the Target")
        st.pyplot(fig)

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
        st.info(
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
        st.info(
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
        st.info(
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
            st.write(
                """
                **There are no missing values** in any column, so no imputation or row removal is needed.
                If there were missing values, the fill value (median for numeric, mode for categorical
                columns) would be calculated on the **training set only** to avoid data leakage.
                """
            )
        else:
            st.warning("**Some columns have missing values** and they must be handled before modelling.")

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
        st.info(
            """
            The heatmap uses the **training data only**.

            - **With the target:** the strongest correlations are `Discount_offered` (about +0.39)
              and `Weight_in_gms` (about -0.28). All other correlations with the target are close to 0.
            - **Strongest pairs of predictors:** `Discount_offered` and `Weight_in_gms` (about -0.37),
              and `Customer_care_calls` and `Cost_of_the_Product` (about +0.32).
            - **Redundant variables:** no pair is strongly correlated (none above about 0.7), so no
              variable repeats the information of another. **All predictors are kept.**

            Correlation only captures linear relations, so we also check feature importance in Tab 4.
            """
        )

    # One-hot encoding
    st.subheader("One-Hot Encoding")
    st.write(
        """
        Random Forest in scikit-learn needs numbers, so the text columns are converted with
        `pd.get_dummies(drop_first=True, dtype=int)`. `drop_first=True` removes one category per
        column to avoid duplicated information. The encoding is learned from `X_train`, and
        `X_test` is then aligned to the same columns with `reindex`. If the test set or the user's
        input in Tab 6 contains a category that was not in the training data, it gets 0 in all
        columns (`reindex(..., fill_value=0)`), similar to `handle_unknown='ignore'`.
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
        st.success(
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
    st.header("Feature Importance & Selection")

    st.write(
        f"""
        To find out which predictive variables contribute most to classifying an order as
        **on time or late** without causing data leakage, the dataset is split into a
        **70% training set ({X_train.shape[0]:,} orders)** and a **30% test set ({X_test.shape[0]:,} orders)**
        before computing any target-based importance scores. With about 11,000 orders, a 70/30 split
        gives the model enough data to learn from while keeping a large unseen sample for a reliable
        evaluation. **Stratified sampling** keeps the original class distribution (about 60% late,
        40% on time) the same in both sets. **All scores below are computed on the training set only.**
        """
    )

    st.subheader("Why These Two Techniques?")
    st.write(
        """
        The predictors are a mix of **6 numeric** and **4 categorical** (one-hot encoded) variables,
        so two techniques are used to look at feature relevance from two different angles:

        - **Random Forest importance (embedded method):** Random Forest importance was chosen because
          it ranks numeric and encoded categorical predictors in one list, is not affected by the
          different scales, considers all features together, and comes from the same model used in
          Tab 5, so it shows what our model actually relies on.
        - **Chi-squared test (filter method):** a statistical test that checks each predictor on its own
          against the target. It is well suited to categorical variables and gives a **p-value**, so it
          shows which features are statistically related to late delivery, independently of any model.
        """
    )

    # ------------------------------
    # Random Forest importance
    # ------------------------------
    st.subheader("1. Random Forest Feature Importance")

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
        st.dataframe(importance_df.round(3), width="stretch")

    with col2:
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.barplot(data=importance_df, x="Importance", y="Feature", ax=ax)
        ax.set_xlabel("Importance")
        ax.set_ylabel("Feature")
        ax.set_title("Random Forest Feature Importance")
        st.pyplot(fig)

    st.info(
        """
        **Interpretation:** `Weight_in_gms`, `Discount_offered` and `Cost_of_the_Product` are the
        most important features and together carry most of the importance. The encoded
        categories (warehouse block, shipment mode, gender, product importance) have low
        importance. This matches what we saw in Tab 2: in the box plots and the scatter plot,
        late orders had clearly **higher discounts** and **lower weights**, and orders with a
        discount above about 10 were almost all late. It also agrees with the correlation heatmap
        in Tab 3. Importance shows which features the model uses, not that they cause late deliveries.
        """
    )

    # ------------------------------
    # Chi-squared test
    # ------------------------------
    st.subheader("2. Chi-Squared Test")

    # chi2 needs non-negative values, so the scaler is fitted on the training data only
    chi_scaler = MinMaxScaler()
    X_train_scaled = chi_scaler.fit_transform(X_train_enc)

    chi_scores, p_values = chi2(X_train_scaled, y_train)

    chi2_df = pd.DataFrame({
        "Feature": X_train_enc.columns,
        "Chi2 Score": chi_scores,
        "p-value": p_values
    }).sort_values("Chi2 Score", ascending=False).reset_index(drop=True)

    st.write(
        """
        The chi-squared test needs non-negative values, so the encoded training data is first
        scaled to [0, 1] with `MinMaxScaler` (fitted on **X_train only**), as in the course example.
        A higher score means a stronger relationship with the target. A **p-value below 0.05**
        means the relationship is statistically significant.
        """
    )

    col1, col2 = st.columns([1, 2])

    with col1:
        st.dataframe(chi2_df.round(4), width="stretch")

    with col2:
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.barplot(data=chi2_df, x="Chi2 Score", y="Feature", ax=ax)
        ax.set_xlabel("Chi-Squared Score")
        ax.set_ylabel("Feature")
        ax.set_title("Chi-Squared Scores (Training Data)")
        st.pyplot(fig)

    significant = chi2_df[chi2_df["p-value"] < 0.05]["Feature"].tolist()

    st.info(
        f"""
        **Interpretation:** `Discount_offered` has by far the highest score, followed by
        `Weight_in_gms`. Only **{len(significant)}** features are significant at the 5% level:
        {", ".join("`" + f + "`" for f in significant)}. All other features, including every
        categorical variable, have p-values above 0.05, so on their own they show no clear
        relationship with late delivery.
        """
    )

    # ------------------------------
    # Comparison
    # ------------------------------
    st.subheader("Comparison of the Two Techniques")
    st.success(
        """
        Both techniques agree that **discount and weight** are the strongest predictors and that the
        categorical variables add very little. The order differs: the chi-squared test ranks
        **discount** clearly first, while Random Forest ranks **weight** slightly above discount and also
        gives `Cost_of_the_Product` a high importance even though its chi-squared score is low.
        This difference is expected: the chi-squared test looks at each feature alone, while Random Forest
        uses features together and can find thresholds in variables with many different values (such as
        weight and cost). Together, the two methods give a consistent picture of what drives late deliveries.
        """
    )

    # ------------------------------
    # PCA decision
    # ------------------------------
    st.subheader("Why PCA Is Not Used")
    st.write(
        """
        PCA (Principal Component Analysis) is useful when there are **many numeric variables that are
        strongly correlated**, because it combines them into fewer new components and removes repeated
        information. This dataset does not need it:

        - There are only **6 numeric predictors**, so the number of variables is already small.
        - The correlation heatmap in Tab 3 shows **no strongly correlated pairs**: the strongest is
          `Discount_offered` and `Weight_in_gms` at about -0.37, far below a typical threshold of 0.7.
          So there is little repeated information to remove.
        - PCA components are **combinations of the original variables**, so they are hard to interpret.
          Keeping the original features lets us explain clearly that discount and weight drive the prediction.
        - Random Forest already handles this number of features well, so reducing dimensions would bring
          no real benefit and could lose useful information.

        For these reasons, the model uses the original (encoded) features without PCA.
        """
    )

# ==============================
# 12. Tab 5: Model
# ==============================
with tab5:
    st.header("Classification Model: Random Forest")

    # ------------------------------
    # Setup
    # ------------------------------
    st.write(
        f"""
        **Train/test split:** 70/30 (`train_test_split`, `stratify=y`, `random_state=1903`):
        {X_train.shape[0]:,} orders for training, {X_test.shape[0]:,} for testing. Stratifying keeps the
        60/40 late/on-time ratio the same in both sets, and the fixed `random_state` makes the split
        reproducible. The split is done **before** any encoding, so the test orders stay truly unseen.
        """
    )
    st.write(
        """
        **Why Random Forest:** the predictors mix numeric values with very different scales and one-hot
        encoded categories. kNN is distance-based, so it would need scaling, and the 9 one-hot 0/1 columns
        would distort the distances. A forest needs no scaling (see the Tab 3 decision), gives feature
        importances (Tab 4) and is stable because 100 trees vote together.
        """
    )
    st.write(
        """
        **Pipeline (no leakage):** `pd.get_dummies(X_train, drop_first=True)` → `RandomForestClassifier(n_estimators=100, random_state=1903)`.
        The encoding columns and the model are learned from the **training orders only**. The test set and the
        user input in Tab 6 are encoded the same way and aligned to the training columns with
        `reindex(columns=X_train_enc.columns, fill_value=0)`. No imputation or scaling was needed, so nothing
        else learns from the data.
        """
    )

    # ------------------------------
    # Model results
    # ------------------------------
    st.subheader("Model Results")

    baseline = y_train.value_counts(normalize=True).max()

    m1, m2, m3 = st.columns(3)
    m1.metric("Test Accuracy", f"{accuracy:.2%}")
    m2.metric("Test Error Rate", f"{error_rate:.2%}")
    m3.metric("Baseline (always 'late')", f"{baseline:.2%}")

    st.success(
        "The model is better than the baseline, but the improvement is modest, "
        "so late deliveries are only partly explained by these variables."
    )

    st.subheader("Pipeline Summary")
    pipeline_steps = [
        ("1. Raw data", f"{df.shape[0]:,} orders"),
        ("2. Drop ID", "row number only"),
        ("3. Split", "70/30, stratified"),
        ("4. Encode", "one-hot, learned from X_train"),
        ("5. Train", "Random Forest on X_train"),
        ("6. Evaluate", "accuracy on the test set"),
        ("7. Predict", "new orders in Tab 6")
    ]
    step_cols = st.columns(len(pipeline_steps))
    for col, (step, detail) in zip(step_cols, pipeline_steps):
        with col:
            with st.container(border=True):
                st.markdown(f"**{step}**")
                st.caption(detail)

    st.write("**Confusion matrix and precision / recall (test set)**")

    cm = confusion_matrix(y_test, test_pred, labels=[0, 1])
    class_labels = ["On time", "Late"]

    col1, col2 = st.columns([1.2, 1])

    with col1:
        fig, ax = plt.subplots(figsize=(4.5, 3.5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                    xticklabels=class_labels, yticklabels=class_labels, ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title("Confusion Matrix (Test Set)")
        st.pyplot(fig)

    with col2:
        pr_df = pd.DataFrame({
            "Class": class_labels,
            "Precision": precision_score(y_test, test_pred, average=None, labels=[0, 1]),
            "Recall": recall_score(y_test, test_pred, average=None, labels=[0, 1]),
            "Test orders": [int((y_test == 0).sum()), int((y_test == 1).sum())]
        })
        st.dataframe(pr_df.round(3), width="stretch", hide_index=True)

        st.info(
            f"""
            Out of **{cm.sum():,}** test orders, **{cm[0, 0] + cm[1, 1]:,}** were predicted correctly.
            The model caught **{cm[1, 1]:,}** of the **{cm[1].sum():,}** late orders
            (recall **{cm[1, 1] / cm[1].sum():.0%}**), and when it says "late" it is right
            **{cm[1, 1] / cm[:, 1].sum():.0%}** of the time (precision).
            The main weakness: **{cm[1, 0]:,}** late orders were predicted as on time,
            so the company would not be warned about them.
            """
        )

    # ------------------------------
    # Key decisions
    # ------------------------------
    st.subheader("Key Decisions")

    high_discount = df["Discount_offered"] > 10
    mid_weight = df["Weight_in_gms"].between(2000, 4000)
    clear_rule = high_discount | mid_weight
    recall_on_time = cm[0, 0] / cm[0].sum()
    recall_late = cm[1, 1] / cm[1].sum()
    train_accuracy = model.score(X_train_enc, y_train)

    st.write(
        f"""
        - **Why Accuracy Is ~{accuracy:.0%}:** Only part of the data follows a clear pattern. Orders with a
          discount above `10` are `{df.loc[high_discount, target].mean():.0%}` late, and orders weighing
          `2,000-4,000` grams are `{df.loc[mid_weight, target].mean():.1%}` late. Together these are only about
          `{clear_rule.mean():.0%}` of all orders. For the remaining `{(~clear_rule).sum():,}` orders, only
          `{df.loc[~clear_rule, target].mean():.0%}` are late, which is close to a coin flip, and the other variables
          are not significantly related to delays (chi-squared test in Tab 4). Important factors such as delivery
          distance, traffic or weather are **not in the data**. This creates overlap in the confusion matrix
          (`{cm[1, 0]:,}` of `{cm[1].sum():,}` actual late orders are predicted as on time).
        - **Handling Class Imbalance:** The classes are only slightly imbalanced (`{y.mean():.0%}` late,
          `{1 - y.mean():.0%}` on time), so no class weights or oversampling were needed. Stratified sampling keeps
          this ratio in both sets, and the model is compared with the `{baseline:.1%}` baseline of always predicting
          "late". The model does not ignore the smaller class: recall is `{recall_on_time:.1%}` for on-time and
          `{recall_late:.1%}` for late orders.
        - **Why No Normalization, Imputation or PCA:** Random Forest uses thresholds, so different scales do not
          change the result (Tab 3). The dataset has `0` missing values, and with only `6` numeric predictors and
          no strongly correlated pairs (strongest about `-0.37`), PCA would not help (Tab 4).
        - **Training vs. Test Accuracy:** The model reaches `{train_accuracy:.0%}` on the training set but
          `{accuracy:.1%}` on the test set, because fully grown trees also memorize random noise in the training
          data. The test result is the one reported, because it shows how the model performs on new orders.
        """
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
