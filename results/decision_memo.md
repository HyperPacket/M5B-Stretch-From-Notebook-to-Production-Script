## Model Comparison Table (5-fold CV)

| Model | Accuracy (Mean ± Std) | Precision (Mean ± Std) | Recall (Mean ± Std) | F1 (Mean ± Std) | PR-AUC (Mean ± Std) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Dummy | 0.836 ± 0.001 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.164 ± 0.001 |
| LR_default | 0.854 ± 0.006 | 0.714 ± 0.089 | 0.195 ± 0.032 | 0.303 ± 0.034 | 0.466 ± 0.016 |
| LR_balanced | 0.708 ± 0.015 | 0.321 ± 0.015 | 0.703 ± 0.024 | 0.440 ± 0.017 | 0.463 ± 0.016 |
| DT_depth5 | 0.857 ± 0.006 | 0.644 ± 0.038 | 0.285 ± 0.045 | 0.394 ± 0.045 | 0.450 ± 0.027 |
| **RF_default** | **0.861 ± 0.005** | **0.734 ± 0.043** | **0.239 ± 0.035** | **0.359 ± 0.039** | **0.514 ± 0.034** |
| RF_balanced | 0.809 ± 0.017 | 0.427 ± 0.036 | 0.472 ± 0.016 | 0.448 ± 0.024 | 0.471 ± 0.040 |

## Decision Memo

I recommend deploying the **`RF_default` (RandomForestClassifier with default class weights)** for Petra Telecom's churn prediction system. Based on our 5-fold stratified cross-validation, `RF_default` achieved the highest PR-AUC of 0.514, meaning it provides the best overall ranking of churn candidates compared to linear models (LR PR-AUC ~0.466) and single decision trees (DT PR-AUC ~0.450). While models are close on ranking performance, `RF_default` delivers the strongest precision capability out of the box.

In comparing these models, we evaluated the tradeoff of using `class_weight='balanced'`. At the default 0.5 threshold, using a balanced class weight shifts the operating point—it dramatically increases recall (e.g., jumping from 0.195 to 0.703 in Logistic Regression) by significantly trading off precision (dropping from 0.714 to 0.321). However, it is not a fundamental ranking improvement, as the threshold-independent PR-AUC changes very little between the default and balanced models (e.g., 0.466 vs 0.463 for LR). Consequently, rather than baking in poor precision via class weighting, we optimize the threshold on the higher-quality `RF_default` model directly.

The chosen model supports our operational KPIs directly. Customer retention rate is driven by recall (how many real churners the model catches), while the false alarm cost is driven by precision (how many retention offers go to non-churners). By maintaining high precision, we minimize the cost of giving discounts or incentives to customers who would have stayed anyway. Additionally, the tree-family models capture interactions that linear models miss; for instance, in our structural analysis (sample index 4060), the Random Forest successfully identified high churn risk (P=0.600) by capturing non-linear interactions between `monthly_charges` and `tenure` and using threshold splits, whereas the linear model failed to recognize these non-monotonic relationships and severely underestimated the risk (P=0.170).

A key limitation of the `RF_default` model is interpretability. Unlike Logistic Regression, where we can simply read the coefficients to explain a decision to business stakeholders, the Random Forest is an ensemble of many deep trees. While permutation importance helps us identify global feature importance, explaining individual predictions to a dissatisfied customer or compliance officer remains challenging and requires additional post-hoc tools like SHAP.

### Threshold Recommendation
For deployment, I recommend shifting our operating threshold to **0.70**. In our threshold sweep, we found that Petra Telecom’s retention team capacity limit of 150 customer contacts per month (out of 10,000 customers) translates to a maximum of 15 alerts per 1,000 customers. A threshold of 0.70 generates exactly 10.0 alerts per 1,000 customers, keeping us well within capacity while achieving an excellent precision of 0.778.

### Permutation Importance Analysis
In our analysis, we observed that while `num_support_calls` and `contract_months` rank at the top for all model families, the third most important feature diverges. The `RF_default` model relies heavily on `monthly_charges`, whereas the linear model (`LR_default`) places high importance on `total_charges`. This indicates that the models use different decision-making processes: the Random Forest is leveraging `monthly_charges` to find non-linear interactions (e.g., identifying high monthly cost relative to tenure), while the linear model relies on `total_charges` as a simpler, monotonic accumulator of customer tenure and spend.
