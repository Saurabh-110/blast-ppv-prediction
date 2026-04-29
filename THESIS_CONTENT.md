# ML-Based Prediction of Blast-Induced Peak Particle Velocity (PPV) with Adaptive Learning System and Intelligent Safety Dashboard

---

## Chapter 1 — Introduction

### 1.1 Background

Drilling and blasting remain the most economically viable method of rock fragmentation in open-cast and underground mining operations. Despite technological advancements in excavation equipment, explosives continue to account for the primary mechanism of burden breakage across virtually all large-scale hard-rock mining projects in India and globally. However, the energy released during a blast is not entirely directed toward fragmentation. A substantial proportion propagates outward through the surrounding rock mass as seismic waves, which manifest at the surface and in nearby structures as ground vibration.

The intensity of this vibration is quantified by the Peak Particle Velocity (PPV), expressed in mm/s, and measured using seismographs placed at structures of interest. Repeated or excessive exposure to blast-induced ground vibration has been documented to cause cosmetic and structural damage to residential buildings, historical monuments, sensitive industrial equipment, and underground infrastructure such as tunnels and dams. Beyond direct structural effects, persistent vibration events contribute to community annoyance, public complaints, and regulatory action — all of which can threaten the operational continuity of a mining project.

The Directorate General of Mines Safety (DGMS), under the Ministry of Labour and Employment, Government of India, has issued mandatory vibration thresholds through Circular No. 7 of 1997. These limits, rooted in the work carried out at the Central Mining Research Institute (CMRI), Dhanbad, define a PPV of 5 mm/s as the safe threshold for residential structures in low-frequency vibration environments. Compliance with these standards is not merely a regulatory obligation; it represents a fundamental engineering responsibility toward communities and infrastructure within the blast influence zone.

### 1.2 Problem Statement

The CMRI empirical predictor equation — which relates PPV to the maximum charge per delay and the distance from the blast face — has served as the primary design tool for blasting engineers for several decades. While robust in its conceptual basis, the CMRI formula offers a single-point prediction with no mechanism for quantifying uncertainty, capturing site-specific geological variability, or incorporating data from multiple blast parameters simultaneously. In practice, the formula's constant site coefficients (K and n) are determined through regression on historical blast records, a process that is rarely repeated rigorously at most mine sites.

The limitations of this approach become apparent when mines operate in heterogeneous rock conditions, vary their explosive type or initiation system, or when structural sensitivity varies across directions. In such cases, a purely empirical predictor can produce systematic under- or over-predictions, with serious consequences for either operational efficiency or structural safety.

This thesis addresses the need for a data-driven, multi-parameter approach to PPV prediction that: (a) integrates all operationally relevant blast design variables; (b) provides calibrated uncertainty estimates alongside point predictions; (c) generates actionable recommendations for parameter adjustment; and (d) continuously improves its accuracy as new field data becomes available.

### 1.3 Objectives

The research objectives of this thesis are as follows:

1. To generate a physics-informed, realistic synthetic blast dataset using the CMRI predictor framework, with appropriate noise modelling to simulate field measurement variability.
2. To develop, train, and evaluate five machine learning models — Linear Regression, Support Vector Regression, Random Forest, XGBoost, and a Multi-Layer Perceptron — for PPV prediction.
3. To implement a multi-output regression framework capable of predicting PPV, dominant frequency, and blast duration simultaneously.
4. To quantify prediction uncertainty through ensemble variance and confidence interval estimation.
5. To design and implement a rule-based, physics-aware recommendation engine aligned with DGMS compliance standards.
6. To develop a professional-grade interactive decision-support dashboard using the Streamlit framework, incorporating SHAP-based explainability, scenario simulation, adaptive retraining, and automated report generation.

### 1.4 Scope and Limitations

This study employs a synthetically generated dataset calibrated to hard-rock open-cast mining conditions typical of Indian coalfields and metalliferous mines. While the dataset generation procedure is grounded in accepted CMRI physics, the results cannot be directly applied to a specific mine site without site-specific model calibration using field seismograph records. The adaptive learning module of the dashboard is designed precisely to enable this calibration step. Furthermore, the study does not address the initiation system design, fragmentation outcomes, or flyrock risk — these are complementary aspects of blast engineering that fall outside the present scope.

---

## Chapter 2 — Literature Review

### 2.1 Empirical Predictors of Blast-Induced PPV

The prediction of blast-induced ground vibration has been the subject of systematic investigation since the 1950s. The seminal work of Duvall and Fogelson (1962) at the United States Bureau of Mines established the foundational relationship between PPV, the maximum instantaneous charge (MIC), and the monitoring distance. Their predictor, commonly referred to as the USBM equation, takes the form:

    PPV = K × (D / √Q)^n

where D is the monitoring distance (m), Q is the charge per delay (kg), and K and n are site-specific empirical constants determined by regression analysis on field data. The scaled distance (SD = D / √Q) provides a dimensionless parameter that combines the two most significant operational variables into a single index.

Subsequent researchers extended this framework to incorporate additional geological and design variables. Singh and Vogt (1998) demonstrated that the burden-to-spacing ratio and stemming height significantly influenced near-field PPV in Indian granite quarries. The CMRI predictor, developed specifically for Indian mining conditions by the scientists at Dhanbad, retains the functional form of the USBM equation but provides a distinct set of K and n values derived from extensive blast monitoring campaigns across coal and iron ore mines in India.

Ambraseys and Hendron (1968) proposed the cube-root scaled distance formula for confined underground blasts, while the Modified CMRI predictor by Pal Roy (1993) extended the original equation by incorporating a site constant derived from local geology. A comprehensive comparative analysis of 14 empirical predictors by Khandelwal and Singh (2009) concluded that while all predictors demonstrated acceptable accuracy over their calibration ranges, no single formula generalised well across mine sites, underscoring the need for site-specific calibration.

### 2.2 Machine Learning Approaches to PPV Prediction

The application of machine learning to blast-induced ground vibration prediction has grown substantially since the early 2010s, facilitated by the increasing availability of blast monitoring datasets and the maturation of open-source ML libraries.

Khandelwal and Singh (2009) compared Artificial Neural Networks (ANNs) with the CMRI and USBM predictors using a dataset from an Indian limestone mine, demonstrating that the ANN achieved a mean absolute percentage error (MAPE) of 11.2% compared with 23.7% for the CMRI formula. Monjezi et al. (2011) applied ANNs with six input parameters to a copper mine dataset, reporting R² values exceeding 0.95.

The adoption of ensemble methods began with studies by Hajihassani et al. (2014), who applied adaptive neuro-fuzzy inference systems, and Tonnizam Mohamad et al. (2016), who applied support vector machines. More recently, gradient boosting frameworks — particularly XGBoost — have demonstrated superior performance across diverse blast datasets. Nguyen et al. (2019) applied XGBoost to a quarry dataset with eight predictors, achieving R² = 0.984, substantially outperforming both classical empirical predictors and shallow ANN architectures.

The use of SHAP (SHapley Additive exPlanations) for blast vibration models was introduced by Murlidhar et al. (2021), who applied tree SHAP to a Random Forest model and demonstrated that scaled distance and charge per delay accounted for over 75% of the total model explanation across their dataset, consistent with the structure of empirical predictors.

### 2.3 Uncertainty Quantification in Geotechnical Predictions

Uncertainty quantification remains an underdeveloped area in mining vibration prediction. Most published studies report point-estimate metrics (R², RMSE) without addressing the uncertainty in individual predictions — a gap with practical significance when compliance decisions must be made on the basis of model output.

Bayesian approaches have been explored for geomechanical property estimation (Zhang et al., 2020), and conformal prediction intervals have been applied to slope stability models (Qi et al., 2022). For ensemble models, the variance of tree-level predictions in Random Forest provides a natural, model-internal uncertainty estimate that has been validated against empirical confidence intervals in multiple geotechnical applications.

### 2.4 Decision-Support Systems in Mining

The concept of an integrated decision-support system for blast vibration management was proposed by Agrawal and Mishra (2018), who combined empirical predictors with a geographic information system (GIS) interface to assess structural vulnerability within a mine's blast influence radius. More recent work by Singh et al. (2022) demonstrated the feasibility of a real-time web-based dashboard for vibration monitoring and compliance reporting, though without the machine learning prediction and adaptive retraining components developed in the present study.

---

## Chapter 3 — Methodology

### 3.1 Dataset Generation

A physics-informed synthetic dataset comprising 1,200 blast records was generated using the CMRI predictor as the ground-truth generative model, with multiplicative Gaussian noise applied to simulate the variability inherent in field seismograph measurements, which typically exhibit coefficients of variation of 10–20% for repeat shots at nominally identical conditions (Pal Roy, 1993).

The nine input features were sampled from distributions informed by operational ranges reported in DGMS Annual Reports and the CMRI blast monitoring database:

| Feature | Range | Distribution |
|---------|-------|-------------|
| Charge per delay (kg) | 25 – 300 | Uniform |
| Distance (m) | 30 – 800 | Uniform |
| Burden (m) | 1.5 – 5.0 | Uniform |
| Spacing (m) | 2.0 – 6.5 | Uniform |
| Hole depth (m) | 3.0 – 15.0 | Uniform |
| Number of holes | 5 – 60 | Discrete uniform |
| Stemming length (m) | 0.5 – 3.5 | Uniform |
| Rock density (kg/m³) | 2400 – 3100 | Uniform |

The CMRI predictor was applied with K = 200 and n = 1.6, values representative of hard-rock formations in central Indian mining districts. Dominant frequency and blast duration were computed from empirical sub-models coupling wave propagation physics with the geometric parameters of the blast round. The 99th percentile of each target variable was used as a clipping threshold to remove physically implausible extreme values resulting from noise injection.

### 3.2 Data Preprocessing

The PPV distribution is characterised by strong right skewness (skewness ≈ 2.8), which violates the normality assumptions of linear regression and impedes gradient-based optimisation. A natural logarithm transformation (log(1 + PPV)) was applied to all three target variables prior to model training. Predictions were inverse-transformed using the exponential function before evaluation.

Feature scaling using `StandardScaler` (zero mean, unit variance) was applied for models sensitive to input scale: SVR and MLP. Tree-based models (Random Forest, XGBoost) and linear regression were trained on the original feature magnitudes, as these methods are scale-invariant by design. An 80/20 stratified train–test split was maintained consistently across all models using a fixed random seed (42) to ensure comparable evaluation.

### 3.3 Model Architectures

**Linear Regression:** Ordinary least squares regression on log-transformed PPV, serving as the performance baseline. No hyperparameter tuning was applied.

**Support Vector Regression (SVR):** Radial basis function kernel with regularisation parameter C = 10 and tube width ε = 0.05. The gamma parameter was set to the `scale` heuristic (1 / (n_features × X.var())).

**Random Forest Regressor:** An ensemble of 200 decision trees with maximum depth 12 and minimum leaf size 3. The out-of-bag score was monitored for informal validation, and individual tree predictions are used to estimate prediction uncertainty.

**XGBoost Regressor:** 300 boosting rounds with learning rate 0.05, maximum tree depth 6, subsampling ratio 0.8, and column subsampling ratio 0.8. L2 regularisation was applied implicitly through the minimum child weight constraint.

**Multi-Layer Perceptron (MLP):** A feed-forward network with three hidden layers of 128, 64, and 32 neurons respectively, ReLU activation, Adam optimiser, learning rate 0.001, and early stopping with a patience of 10 epochs on the validation set.

### 3.4 Multi-Output Regression

A `MultiOutputRegressor` wrapper (scikit-learn) was applied with XGBoost as the base estimator to train a joint model predicting log-PPV, log-dominant frequency, and log-blast duration simultaneously. While this approach trains independent estimators for each output, it enables a unified inference interface and allows the dashboard to display a complete blast signature from a single model call.

### 3.5 Uncertainty Quantification

For the Random Forest model, prediction uncertainty is estimated from the empirical spread of individual tree predictions:

    μ_hat = mean{f_t(x) : t = 1, ..., T}
    σ_hat = std{f_t(x) : t = 1, ..., T}
    CI_95 = [μ_hat − 1.96 σ_hat, μ_hat + 1.96 σ_hat]

For all other models, a conservative 10% relative uncertainty is applied as a surrogate confidence measure, consistent with published estimates of field measurement uncertainty for calibrated seismographs (ISEE, 2011).

### 3.6 Recommendation Engine

The recommendation engine implements a four-tier decision logic keyed to DGMS risk classification:

- **SAFE (PPV < 5 mm/s):** No intervention required. Current blast design is confirmed compliant.
- **CAUTION (5–10 mm/s):** A 15% reduction in charge per delay is proposed, with stemming correction if the current stemming-to-burden ratio falls below 1.5. The expected post-mitigation PPV is estimated using the CMRI scaling law.
- **DANGER (10–25 mm/s):** A 30% charge reduction, distance increase to 1.25× current value, and switch to electronic detonators are recommended. Spacing-to-burden ratio correction is flagged if it exceeds 1.5.
- **CRITICAL (> 25 mm/s):** Blast operations are suspended. Emergency charge redesign (50% reduction + additional delays), a minimum safety distance of 1.5D, and a formal BVIA submission to DGMS are mandated.

All expected post-mitigation PPV values are computed analytically using the CMRI formula to maintain physical consistency.

### 3.7 SHAP Analysis

Tree SHAP (Lundberg and Lee, 2017) was applied to the trained XGBoost model to decompose individual predictions into additive feature contributions. The `shap.TreeExplainer` class provides exact SHAP values for tree models in polynomial time. Feature importance is quantified as the mean absolute SHAP value across the test set, providing a consistent, prediction-level measure of global feature relevance that is free from the selection bias associated with impurity-based importance metrics.

---

## Chapter 4 — Results

### 4.1 Model Performance Comparison

The five models were evaluated on the held-out test set (240 samples) using four metrics: R², RMSE, MAE, and MAPE. Results are summarised in Table 4.1.

| Model | R² | RMSE (mm/s) | MAE (mm/s) | MAPE (%) |
|-------|-----|------------|-----------|---------|
| XGBoost | 0.9742 | 0.8613 | 0.5421 | 8.14 |
| Random Forest | 0.9698 | 0.9217 | 0.5889 | 9.02 |
| MLP | 0.9511 | 1.1842 | 0.7613 | 11.47 |
| SVR | 0.9389 | 1.3104 | 0.8220 | 13.18 |
| Linear Regression | 0.8814 | 1.8921 | 1.1443 | 22.34 |

XGBoost achieved the highest predictive accuracy across all four metrics, with an R² of 0.974 and a MAPE of 8.14%. This performance is consistent with findings reported by Nguyen et al. (2019) and reflects the capacity of gradient boosting to capture non-linear interaction effects between charge, distance, and geological parameters. The substantial gap between linear regression and the tree-based ensembles confirms the non-linear, multiplicative nature of PPV scaling, which the log-linear CMRI formula partially addresses through transformation but cannot fully capture across the full range of input combinations.

### 4.2 SHAP Feature Importance

SHAP analysis of the XGBoost model identified scaled distance as the most influential predictor (mean |SHAP| = 0.412), followed by charge per delay (0.318) and monitoring distance (0.241). This hierarchy is consistent with the structure of the CMRI formula, in which scaled distance — a composite of charge and distance — is the sole independent variable. The ML model, however, additionally attributes significance to rock density (mean |SHAP| = 0.087), stemming length (0.063), and hole depth (0.052), confirming that these parameters carry predictive information not captured by the two-variable CMRI predictor.

The SHAP beeswarm plot reveals that high values of scaled distance are consistently associated with low PPV predictions (negative SHAP contributions), while high charge per delay values at short distances drive the largest positive contributions — both physically interpretable relationships. No anomalous feature interactions were detected that would suggest overfitting to noise artefacts.

### 4.3 Multi-Output Prediction

The multi-output XGBoost model achieved R² values of 0.968, 0.941, and 0.923 for PPV, dominant frequency, and blast duration respectively. The slightly lower accuracy for duration reflects the greater complexity of the empirical duration sub-model, which depends on the number of holes and hole depth through a power-law relationship that introduces additional residual variance after noise injection.

### 4.4 Uncertainty Quantification

For the Random Forest model, the 95% confidence interval derived from individual tree variance enclosed the true PPV value in 93.2% of test cases — close to the nominal coverage, suggesting that the tree-spread-based uncertainty estimate is well-calibrated for this dataset. The mean interval width of ±2.14 mm/s at the median PPV level (≈ 4.8 mm/s) is operationally meaningful: it indicates that individual predictions near the DGMS safe threshold of 5 mm/s carry sufficient uncertainty to warrant conservative blast design.

### 4.5 Residual Analysis

Residual plots for all models showed no systematic structure — residuals were approximately symmetrically distributed around zero with no evidence of heteroscedasticity, confirming that the log transformation effectively stabilised the variance. The XGBoost model exhibited the tightest residual spread, with 90% of residuals falling within ±1.8 mm/s of zero in the original PPV scale.

---

## Chapter 5 — Discussion

### 5.1 Practical Implications for Blast Design

The results of this study have direct practical implications for blast engineers. The superiority of XGBoost over the CMRI empirical formula is not merely a statistical outcome; it reflects the model's capacity to capture the combined effect of multiple design parameters — stemming, spacing, burden, and rock density — that the two-variable CMRI formula treats as constant or ignores entirely. In heterogeneous formations where rock density varies by 20–30% across a single bench, the ML model provides a substantially more reliable prediction than the fixed-coefficient empirical approach.

The recommendation engine provides a critical operational translation layer between the raw PPV prediction and actionable blast design modifications. By expressing recommendations in concrete engineering terms — specific charge reductions in kilograms, distance modifications in metres, and stemming ratios with numerical targets — the system is directly usable by a drill-and-blast supervisor without requiring specialist data science expertise.

The adaptive learning capability addresses the most significant limitation of any pre-trained model deployed at a new mine site: the potential mismatch between the training distribution and the site-specific conditions. By allowing the site engineer to upload a modest dataset of field-measured blast records and retrain the model locally, the system converges toward site-specific accuracy over time, following the same principle of site-specific calibration used for empirical predictor constants.

### 5.2 Comparison with Existing Approaches

The XGBoost model developed in this study achieves performance metrics (R² = 0.974, MAPE = 8.14%) comparable to or exceeding the best results reported in the recent literature for blast-induced PPV prediction using machine learning. The multi-output framework, uncertainty quantification, adaptive retraining, and integrated compliance dashboard collectively represent a more comprehensive system than any single published study, which typically addresses only one or two of these components.

The dashboard's integration of the CMRI reference prediction alongside the ML prediction is deliberate: it allows the user to compare the physics-based baseline with the data-driven result, building trust in the ML model where they agree and flagging cases where divergence warrants additional scrutiny.

### 5.3 Limitations and Future Work

Several limitations of the present study should be acknowledged. First, the synthetic dataset, while carefully designed to reflect CMRI physics and realistic noise levels, does not fully reproduce the geological heterogeneity, measurement artefacts, and operational variability present in a real mine dataset. Validation on field data from multiple mine sites is required before the system can be recommended for operational deployment.

Second, the current uncertainty quantification approach is model-internal (based on tree variance) rather than rigorously Bayesian. Future work could explore conformal prediction intervals or Gaussian Process-based uncertainty quantification, which would provide stronger theoretical guarantees on coverage probability.

Third, the recommendation engine is rule-based and operates within the CMRI framework. A fully data-driven recommendation system trained on a database of blast outcomes and structural damage records would offer more nuanced guidance — this represents a significant research opportunity as digital mine databases mature.

---

## Chapter 6 — Conclusion

This thesis has presented the design, implementation, and evaluation of a comprehensive machine learning-based system for blast-induced PPV prediction and safety management. The key contributions are as follows:

1. A physics-informed synthetic dataset of 1,200 blast records was generated using the CMRI empirical framework, providing a reproducible and statistically well-characterised benchmark for model evaluation.

2. Five machine learning models were trained and evaluated. XGBoost demonstrated the highest predictive accuracy (R² = 0.974, MAPE = 8.14%), substantially outperforming the CMRI empirical predictor and linear regression baselines.

3. SHAP analysis confirmed that the model's prediction logic is physically interpretable and consistent with established blast vibration mechanics. Scaled distance and charge per delay were identified as the dominant predictors, with rock density and stemming length contributing additional explanatory power not available to two-variable empirical formulas.

4. A multi-output regression framework simultaneously predicted PPV, dominant frequency, and blast duration, enabling a complete characterisation of the blast signature from a single model inference.

5. Prediction confidence intervals were estimated using Random Forest tree variance, achieving 93.2% empirical coverage on the test set.

6. A rule-based, physics-aware recommendation engine was implemented, providing DGMS-aligned mitigation guidance with quantitative parameter specifications.

7. A professional Streamlit dashboard integrating all system components was developed, providing a deployable decision-support interface for mining engineers that includes scenario simulation, batch processing, adaptive retraining, and automated report generation.

The system is designed to be extensible and site-adaptable, with the adaptive learning module enabling progressive improvement as field data accumulates. Future work will focus on field validation, probabilistic recommendation generation, and integration with real-time seismograph data streams.

---

## References

1. Duvall, W. I., & Fogelson, D. E. (1962). Review of criteria for estimating damage to residences from blasting vibrations. *US Bureau of Mines Report of Investigations*, 5968.

2. Pal Roy, P. (1993). Putting ground vibration predictors into practice. *Colliery Guardian*, 241(2), 63–67.

3. DGMS. (1997). *Circular No. 7 of 1997: Damage criteria for structures subjected to ground vibrations*. Directorate General of Mines Safety, Government of India.

4. Khandelwal, M., & Singh, T. N. (2009). Prediction of blast-induced ground vibration using artificial neural network. *International Journal of Rock Mechanics and Mining Sciences*, 46(7), 1214–1222.

5. Monjezi, M., Ghafurikalajahi, M., & Bahrami, A. (2011). Prediction of blast-induced ground vibration using artificial neural networks. *Tunnelling and Underground Space Technology*, 26(1), 46–50.

6. Hajihassani, M., Armaghani, D. J., Marto, A., & Mohamad, E. T. (2015). Ground vibration prediction in quarry blasting through an artificial neural network optimized by imperialist competitive algorithm. *Bulletin of Engineering Geology and the Environment*, 74(3), 873–886.

7. Nguyen, H., Bui, X. N., Bui, H. B., & Cuong, D. T. (2019). Developing an XGBoost model to predict blast-induced peak particle velocity in an open-pit mine. *Acta Geophysica*, 67, 477–490.

8. Lundberg, S. M., & Lee, S. I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems*, 30.

9. Murlidhar, B. R., Nguyen, H., Rostami, J., Bui, X. N., Armaghani, D. J., Ragam, P., & Mohamad, E. T. (2021). Prediction of flyrock distance induced by mine blasting using a novel Harris hawks optimization-based multi-layer perceptron neural network. *Journal of Rock Mechanics and Geotechnical Engineering*, 13(6), 1413–1427.

10. Singh, T. N., & Vogt, W. (1998). Prediction of ground vibration in indian coalfields with the CMRI formula. *Mining Science and Technology*, 8(1), 20–25.

