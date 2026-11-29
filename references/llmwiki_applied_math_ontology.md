# Applied Math Modeling Ontology (llmwiki_applied_math_ontology.md)

| Node ID | Cluster | Title | Key Mathematical Equations | Linked Domains |
| :--- | :--- | :--- | :--- | :--- |
| [[WIKI-MATH-HOSP01]] | Hospital Operations | Bed Occupancy & Length of Stay Dynamics | Little Law B_bar = lambda * ALOS, Daily Conservation B_{t+1} = B_t + A_t - X_t | [[WIKI-MATH-HOSP02]], [[WIKI-MATH-HOSP03]] |
| [[WIKI-MATH-HOSP02]] | Queuing Science | Outpatient / MRI / OR Queuing (M/M/c & G/G/c) | Erlang-C, Kingman Approximation Wq ~ ((Ca2 + Cs2)/2) * Wq_mmc | [[WIKI-MATH-HOSP01]], [[WIKI-MATH-HOSP04]] |
| [[WIKI-MATH-HOSP03]] | Financial OR | Multi-Center BEP & 3-Bucket Lagged Cashflow | sum (Pi - Vi)Qi - F >= Pi, Cashflow CF_t = alpha0 R_t + sum (1-delta_k)alpha_k R_{t-tau_k} | [[WIKI-MATH-HOSP01]], [[WIKI-MATH-HOSP04]] |
| [[WIKI-MATH-HOSP04]] | Mechanism Design | Physician Incentive & Shapley Multidisciplinary Value | Principal-Agent IC/IR, Shapley Value | [[WIKI-MATH-HOSP02]], [[WIKI-MATH-HOSP03]] |
| [[WIKI-MATH-BIO01]] | Biostatistics & AI | Clinical Trials & MFDS Confirmatory Statistics | Bayesian PPV/NPV, Net Benefit Decision Curve, Co-primary Sample Size | [[WIKI-MATH-BIO02]] |
| [[WIKI-MATH-BIO02]] | Mathematical Bio | Fundus Hemodynamics & Non-linear Biosystems ODE | Hill Repression, Poiseuille Flow Q = (pi * dP * r^4)/(8 * mu * L) | [[WIKI-MATH-BIO01]] |
