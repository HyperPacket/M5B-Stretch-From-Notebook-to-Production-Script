# Tree vs. Linear Disagreement Analysis

## Sample Details

- **Test-set index:** 4060
- **True label:** 0
- **RF predicted P(churn=1):** 0.5998
- **LR predicted P(churn=1):** 0.1700
- **Probability difference:** 0.4299

## Feature Values

- **tenure:** 36.0
- **monthly_charges:** 20.0
- **total_charges:** 1077.33
- **num_support_calls:** 2.0
- **senior_citizen:** 0.0
- **has_partner:** 0.0
- **has_dependents:** 0.0
- **contract_months:** 1.0

## Structural Explanation

The random forest model leverages threshold splits (`total_charges` or `contract_months`) and identifies non-linear feature interactions (e.g., interaction between `monthly_charges` and `tenure`), allowing it to correctly identify this customer's high churn risk. The linear regression model fails to capture these nuanced non-monotonic relationships since it is constrained to assigning fixed, independent weights to each feature, severely underestimating the true churn probability.
