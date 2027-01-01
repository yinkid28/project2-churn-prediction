# Customer Churn Prediction

A Streamlit app that estimates how likely a telecom customer is to leave, and shows how much churned customers had already spent.

It compares three models (Logistic Regression, Random Forest and XGBoost) trained on the public IBM Telco Customer Churn dataset.

[Watch the video demo](https://www.loom.com/share/db0aa7aa9cc74f0fb3e3ce39f0a628d3)

## What the app does

- **Predict Churn:** enter a customer's details and see the churn probability from each model, plus the average of all three.
- **Model Performance:** compare the models' scores.
- **CLV Analysis:** see churn and customer value by segment.

## Results

Scores on 1,409 test customers that were not used for training or tuning, with a 0.5 cut-off:

| Model | Precision | Recall | F1 | AUC |
|---|---|---|---|---|
| Logistic Regression | 0.51 | **0.81** | **0.63** | 0.84 |
| Random Forest | **0.68** | 0.50 | 0.57 | 0.84 |
| XGBoost | 0.67 | 0.51 | 0.58 | 0.84 |
| Average of all three | 0.61 | 0.64 | 0.62 | **0.85** |

- All three models rank customers about equally well (AUC 0.84).
- Logistic Regression finds the most churners (81%), but about half of the customers it flags would have stayed.
- Random Forest and XGBoost raise fewer false alarms, but miss about half of the churners.

The best choice depends on the cost of each mistake. If a retention offer is cheap, Logistic Regression is the better fit.

![Model comparison](model_comparison.png)

## What the data shows

Overall, 26.5% of the 7,043 customers churned.

| Contract | Churn rate |
|---|---|
| Month-to-month | 42.7% |
| One year | 11.3% |
| Two year | 2.8% |

Customer value here is **monthly charge × months as a customer**. It measures what a customer has spent so far, not a forecast. Customers are split into four equal groups:

| Group | Value so far | Churn rate |
|---|---|---|
| Low | Up to $394 | 43.0% |
| Medium | $395 to $1,394 | 25.6% |
| High | $1,394 to $3,785 | 23.1% |
| Premium | $3,787 and above | 14.5% |

Premium customers leave least often, but those who left had spent the most in total: about $1.41M of the $2.86M spent by all churned customers.

## How it works

1. **Clean:** convert `TotalCharges` to numbers and fill the missing values.
2. **Add features:** tenure group, number of services, customer value, and flags such as fiber internet without online security.
3. **Split:** 60% training, 20% validation, 20% test, keeping the same churn rate in each.
4. **Train:** tune each model on the validation set with `GridSearchCV`, using AUC.
5. **Evaluate:** score the final models once on the test set.

## Run it locally

Use Python 3.11.

```bash
git clone https://github.com/yinkid28/project2-churn-prediction.git
cd project2-churn-prediction
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The trained models are included. To rebuild them from the original data:

```bash
python src/data_prep.py
python src/train_models.py
```

XGBoost scores may change slightly after retraining.

## Project structure

```
app.py                    Streamlit app
src/data_prep.py          Cleaning, features and data split
src/train_models.py       Training, tuning and evaluation
src/clv_analysis.py       Customer value analysis
src/interpretability.py   Feature importance
src/predict.py            Prediction helpers
data/processed/           Training, validation and test data
models/                   Saved models and encoders
model_results.csv         Test scores
```

## Limitations

- The app's form doesn't ask about multiple phone lines, online backup, device protection or streaming. It assumes the customer has none of them, so predictions are less reliable for customers who do.
- The app estimates total charges as monthly charge × months, while training used the real billed total. On the test set, this moved 11 of 1,409 customers to a different risk level.
- The data is one snapshot of one telecom company, so the results may not carry over to other businesses.
- Customer value looks backwards and doesn't predict future spending.

## Use of AI

I built this project with help from an AI assistant. [AI_USAGE.md](AI_USAGE.md) explains where and how.

## Author

Adeyinka Adedayo: [GitHub](https://github.com/yinkid28) | [LinkedIn](https://www.linkedin.com/in/adeyinka-adedayo-931548263/)
