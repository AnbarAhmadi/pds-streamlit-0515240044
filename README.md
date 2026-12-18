# E-Commerce Shipping Delay Prediction

A Streamlit classification app that predicts whether an e-commerce order will reach the customer on time, using a Random Forest classifier.

**Name:** Anberin Ahmadi

**Student number:** 0515240044 

## App Link

https://e-commerce-shipping-delay-prediction.streamlit.app/

## problem 

Late deliveries make customers unhappy, so if a company knows early which orders are risky, it can act before the customer complains.

## Dataset

- **Dataset Name:** E-Commerce Shipping Data
- **Source:** Kaggle, Prachi Gopalani: https://www.kaggle.com/datasets/prachi13/customer-analytics
- **Origin:** Order and shipping records from an international e-commerce company that sells electronic products. Each row is one shipped customer order.
- **Size:** 10,999 rows (orders) × 12 columns (10 predictors + ID + target). There are no missing values.
- **Target Variable:** `Reached.on.Time_Y.N`, which is categorical (binary):
  - **1** = not on time (late), about 59.7%
  - **0** = on time, about 40.3%
- **Predictive Variables (10):**
  - **Categorical (4):**
    - `Warehouse_block`: warehouse section (A, B, C, D, F)
    - `Mode_of_Shipment`: Ship, Flight or Road
    - `Product_importance`: low, medium or high
    - `Gender`: customer gender (F, M)
  - **Numeric (6):**
    - `Customer_care_calls`: number of calls the customer made about the order
    - `Customer_rating`: customer's rating of the company (1 = worst, 5 = best)
    - `Cost_of_the_Product`: product price (in US dollars)
    - `Prior_purchases`: number of previous purchases by the customer
    - `Discount_offered`: discount given on the product
    - `Weight_in_gms`: product weight in grams


## App structure

1. Data Overview
2. Visualization
3. Pre-processing
4. Feature Importance
5. Model
6. Prediction

## How to Run

```
pip install -r requirements.txt
streamlit run app.py
```

Run the commands from the project folder so that the relative path `data/ecommerce_shipping.csv` works.

## References

- Gopalani, P. E-Commerce Shipping Data, Kaggle. https://www.kaggle.com/datasets/prachi13/customer-analytics
- Kartal, E. Course materials, Data Science (W9 Data Preprocessing, W10 Streamlit, W11 Feature Selection).
- Streamlit documentation: https://docs.streamlit.io
- scikit-learn documentation: https://scikit-learn.org
- seaborn documentation: https://seaborn.pydata.org

## AI Use Statement

Claude (Anthropic, via Claude Code in VS Code) was used as a coding and concept-explanation assistant for the Streamlit, pandas, and scikit-learn pipeline. I chose the dataset and design, reviewed and corrected all AI outputs, verified metrics against `data/ecommerce_shipping.csv` , project guidelines  and course slides (data leakage, pre-processing, feature selection, Random Forest), and tested every tab locally with `streamlit run app.py` before deployment.
