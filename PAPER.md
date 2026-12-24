# Underwriting across two recessions · v2

**A controlled simulation of conformal coverage, missed credit loss and fair capital allocation**

## Abstract

We evaluate six underwriting systems across 20 independent synthetic paths and two shifted credit datasets. Each path contains 52,800 test applications and 13,200 additional observations. The adaptive system achieves 91.74% mean coverage against 83.61% for split conformal. Its mean worst-group coverage is 89.59%. Six-month label delays lower adaptive coverage to 89.09%. A simulated delinquency proxy restores it to 91.81% under known signal quality. The systems differ in both prediction and allocation. The observed differences are descriptive.

## 1. Population, information and protocol

Seeds 42 through 61 each generate 1,100 independent applicants conditional on each month's macro state. Months −11 through −5 fit models, −4 and −3 fit Platt scaling, and −2 through 0 supply 3,300 calibration scores. Months 1–48 form the evaluation stream. The first recession spans 12–17 and the deeper second spans 33–40. The synthetic binary group has probability 0.43 of group 1. It shifts normalized income by −0.52 and debt by +0.45. The group is available for auditing, Mondrian calibration and parity constraints. The PD models see income, debt, utilization and arrears.

For shock magnitude $s$ equal to 0, 1 or 1.45 and cycle $c=0.18\sin(t/5)$ after warm-up, GDP growth, rates and unemployment are $2+c-4s$, $3-c+2s$ and $5-c+3s$ in percentage points. GDP shifts income and rates shift debt. Conditional default log odds are

$$
-3.35-0.55I+0.62D+1.2(U-0.5)+0.65A+0.31(\mathrm{unemployment}-5)+0.15sD.
$$

Hidden macro factors therefore alter both $P(X)$ and $P(Y\mid X)$. EAD, LGD and net margin are independent uniforms on [5000,15000], [0.25,0.55] and [0.025,0.075]. We use one-period default events as annual PD proxies and reset capital for each vintage. In the primary comparison all labels, including declines, arrive before the next vintage. A live annual model needs delayed feedback, censoring treatment and validation on matured loans. We fit separate UCI models in Section 6.

We compare histogram GBDT, a logistic recalibration of its logits, five independently initialized three-hidden-layer networks averaged in probability space, fixed split, density-weighted Mondrian, and ACI plus loss control and allocation. The last three use the same Platt PD. For the first three, take the highest-probability labels until at least 90% mass is represented. Such model-based sets can be large. All strategies refer empty sets and ambiguous sets with PD at least 15% for review. Only sets containing repayment can be funded. Baselines rank eligible borrowers by predicted net margin rate and take up to 300. The optimizer uses dollar earnings per capital. All reported coverage and calibration metrics include every applicant.

## 2. What is guaranteed?

### Finite-sample rank argument

Let $S_i=1-\hat p_{Y_i}(X_i)$ for a predictor fixed independently of calibration. Add $+\infty$ to the $n$ calibration scores and take order statistic $k=\lceil(n+1)(1-\alpha)\rceil$. Include each candidate label whose score is at most this threshold.

**Theorem.** Conditional on training, if the calibration and test pairs are exchangeable, marginal coverage is at least $1-\alpha$. With distinct scores it is exactly $k/(n+1)$. Given a fixed partition, within-group exchangeability gives the same statement conditional on group, replacing $n$ by the group count.

**Proof.** Randomly break ties among all $n+1$ scores. Permutation symmetry makes the test rank uniform. Every rank through $k$ passes the inclusive threshold. Ties can only add accepted labels. Apply the same argument conditional on group membership and counts. An unseen group receives the full set. This statement concerns a draw from that group before selection.

### Covariate weighting

Within each group suppose source pairs follow $P$, test pairs follow $Q$, $Q_X\ll P_X$, and the conditional label law is invariant. Write $w=dQ_X/dP_X$. Assign each calibration score mass $w_i/(\sum_jw_j+w_*)$ and infinity mass $w_*/(\sum_jw_j+w_*)$. Conditional on the unordered sample the probability of each possible test index is proportional to its likelihood ratio. The weighted quantile thus contains at least $1-\alpha$ test mass, and moving the held-out score to infinity can only increase its threshold. We estimate weights by logistic domain odds times the source-to-target sample count ratio, clipping log odds at ±20. Estimation and concept drift remove the exact guarantee in this experiment.

### Adaptive miscoverage

Let $e_t$ be the error fraction for ACI alone, before adding CRC labels. We use $\alpha_{t+1}=\alpha_t+0.35(\alpha-e_t)$. A nonpositive level returns both labels, and a level at least one returns neither. For initialization in [0,1] this confines the level to $[-0.35,1.35]$. Telescoping gives

$$
\bar e_T-\alpha=(\alpha_1-\alpha_{T+1})/(0.35T).
$$

This pathwise result allows arbitrary shifts with immediate batch feedback. Adding labels only lowers error. The guarantee applies to a time average and permits severe individual shock months.

### Loss-sensitive control

Let $d_i=EAD_i LGD_i$, $M=8250$ and $\ell_i(q)=Y_i(d_i/M)\mathbf1\{1-p_i>q\}$. Its expectation replaces $Y_i$ by the true conditional PD, giving normalized expected default loss missed by the set. Loan size and severity matter. Full modeled ECL of a booked portfolio is separately $\sum_i x_i p_i d_i$. We target missed loss because total defaults are unaffected by enlarging prediction sets.

For calibration choose the smallest $q\in[0,1]$ satisfying $(1+\sum_i\ell_i(q))/(n+1)\le b$ with $b=0.035$, falling back to 1. Under exchangeability, replacing the held-out loss by its upper bound yields a threshold at least as large as the symmetric full-sample threshold. Monotonicity and symmetry bound expected test loss by the full-sample mean at that threshold, at most $b$. This is the corrected bounded-loss CRC argument.

Our **online extension** initializes there, unions the default label into ACI when $1-p_i\le q_t$, and updates $q_{t+1}=\max(0,q_t+3(L_t-b))$ using the monthly mean CRC-only loss $L_t$. Since loss vanishes above one, $q_t\le4$. Summing the lower bound on increments yields $\bar L_T\le b+(4-q_1)/(3T)$. The final union can only reduce missed loss. This feedback rule extends batch CRC with an integral update. Across the 20 immediate-feedback paths the union averaged 3.49% normalized missed loss. No per-month ECL cap follows from this result.

## 3. Capital and allocation

We approximate Basel III other-retail IRB for performing unsecured exposures. With $p$ floored at 0.0005, LGD floored at 0.30 for capital, $\Phi$ the standard Gaussian CDF and $G$ its inverse, use

$$
R=0.03+0.13\frac{e^{-35p}-e^{-35}}{1-e^{-35}},\qquad
K=LGD\left[\Phi\left(\frac{G(p)+\sqrt R G(0.999)}{\sqrt{1-R}}\right)-p\right].
$$

$RWA=12.5 K\,EAD$ and minimum capital $c=0.08 RWA$. Portfolio buffers, output floors, provisioning adjustments, defaulted assets, regulatory approvals and jurisdiction-specific rules fall outside this proxy. We use raw simulated LGD for economic losses.

For binary decisions $x_i$ maximize $\sum x_i EAD_i(m_i-p_i LGD_i)/\sum x_i c_i$ under eligibility, 300 originations, $\sum x_i c_i\le114000$, absolute group approval-rate difference $\le\epsilon$ and

$$
B(x)=\sum_i x_i d_i\mathbf1\{1\in C_i\}+bNM\le1280000.
$$

For labels inside their sets the sum is the worst simultaneous default loss on booked loans. The reserve covers up to $bNM$ additional loss from excluded defaults across all $N$ applicants. For any realization the portfolio loss is bounded by $B(x)+NM(\bar\ell_{\rm union}-b)_+$. Thus the scenario bound is conditional on the missed-loss allowance. Marginal coverage alone cannot certify simultaneous portfolio protection. Empty sets are excluded from allocation.

**Two fairness policies.** For an applicant with estimated default probability $p_i$, define weights $w_i^+=1-p_i$ and $w_i^-=p_i$. Positive denotes repayment and the decision is approval. Within group $g$ the soft TPR and FPR are

$$
r_g^k=\frac{\sum_{i:G_i=g}w_i^k x_i}{\sum_{i:G_i=g}w_i^k},\qquad k\in\{+,-\}.
$$

The equalized odds option constrains both absolute contrasts by $\epsilon$ in place of the parity constraint. Denominators are fixed before selection, so these inequalities are linear. The ratios use Platt probabilities, without access to decision-time outcomes. Calibration drift can separate them from realized outcome-conditional rates.

Dinkelbach iterations maximize predicted earnings minus the current ratio times capital and update to the achieved ratio. With positive capital the exact maximum difference crosses zero at the optimal ratio. HiGHS uses a relative MIP gap of $10^{-4}$ and we stop at a ratio change below $10^{-6}$. For the EO grid only we also allow a 100 monetary-unit absolute MIP gap and residual tolerance to bound compute near zero. This makes the frontiers approximate. We recheck each integer solution against its constraints. Infeasible batches halt lending and have undefined RAROC.

## 4. Replicated synthetic results

Each independent replicate fixes its own data stream and shares it across methods. Model initialization seeds and macro paths remain fixed. For each method and metric, average over 48 months within seed. Report the mean of those 20 values ± the two-sided 95% Student half-width $t_{0.975,19}s/\sqrt{20}$. This quantifies simulation variation conditional on the scenario. Intervals are pointwise and unadjusted for multiple comparisons. The effective sample size for these intervals is 20.

Worst group is the lower coverage of the two groups each month. ECE sums absolute predicted versus observed default count differences over ten equal-width bins divided by applicants. Gap includes referrals as unapproved. Realized RAROC substitutes default indicators for PD in earnings. Shortfall is positive excess minimum capital above 114,000. Units are fractions except for monetary shortfall.

| method            | coverage        | worst_group     | ece             | gap             | raroc           | shortfall             |
|:------------------|:----------------|:----------------|:----------------|:----------------|:----------------|:----------------------|
| Adaptive + fair   | 0.9174 ± 0.0010 | 0.8959 ± 0.0016 | 0.0637 ± 0.0009 | 0.0381 ± 0.0001 | 1.1024 ± 0.0379 | 0.0000 ± 0.0000       |
| Deep ensemble     | 0.9539 ± 0.0016 | 0.9482 ± 0.0016 | 0.0612 ± 0.0010 | 0.1335 ± 0.0027 | 1.0830 ± 0.0200 | 5434.6009 ± 1388.9683 |
| GBDT              | 0.9474 ± 0.0015 | 0.9415 ± 0.0015 | 0.0653 ± 0.0008 | 0.1218 ± 0.0027 | 1.1399 ± 0.0269 | 901.9944 ± 404.7855   |
| Platt             | 0.9511 ± 0.0025 | 0.9456 ± 0.0027 | 0.0637 ± 0.0009 | 0.1241 ± 0.0034 | 1.0043 ± 0.0218 | 6238.3888 ± 1488.2133 |
| Split             | 0.8361 ± 0.0029 | 0.7848 ± 0.0044 | 0.0637 ± 0.0009 | 0.1241 ± 0.0034 | 1.0041 ± 0.0218 | 6240.3928 ± 1488.8735 |
| Weighted Mondrian | 0.8577 ± 0.0038 | 0.8477 ± 0.0041 | 0.0637 ± 0.0009 | 0.1241 ± 0.0034 | 1.0041 ± 0.0218 | 6240.3928 ± 1488.8735 |

![Coverage and calibration across 20 paths](reports/figures/cycle.png)

Weighted Mondrian improves mean worst-group coverage over split by about 6.29 percentage points. Platt and its three conformal derivatives share PD calibration errors. The adaptive book has no observed capital shortfall under its modeled capital constraint. Changes in set size and abstention mean high coverage alone is insufficient for ranking methods.

### Means by economic regime

| phase   | method            |   coverage |   worst_group |    ece |    gap |   raroc |   shortfall |
|:--------|:------------------|-----------:|--------------:|-------:|-------:|--------:|------------:|
| I       | Adaptive + fair   |     0.8919 |        0.8751 | 0.1317 | 0.0382 |  0.5944 |      0.0000 |
| I       | Deep ensemble     |     0.9279 |        0.9207 | 0.1259 | 0.1434 |  0.6398 |  10339.3515 |
| I       | GBDT              |     0.9165 |        0.9093 | 0.1279 | 0.1321 |  0.5918 |   1847.2007 |
| I       | Platt             |     0.9228 |        0.9157 | 0.1317 | 0.1316 |  0.5316 |  11054.4610 |
| I       | Split             |     0.7395 |        0.6650 | 0.1317 | 0.1316 |  0.5316 |  11062.4630 |
| I       | Weighted Mondrian |     0.7941 |        0.7784 | 0.1317 | 0.1316 |  0.5316 |  11062.4630 |
| II      | Adaptive + fair   |     0.9119 |        0.9001 | 0.2206 | 0.0380 |  0.0710 |      0.0000 |
| II      | Deep ensemble     |     0.9059 |        0.8951 | 0.2118 | 0.1483 |  0.1967 |  12462.3922 |
| II      | GBDT              |     0.8894 |        0.8804 | 0.2128 | 0.1333 |  0.0371 |   3824.5138 |
| II      | Platt             |     0.8982 |        0.8897 | 0.2206 | 0.1326 |  0.0364 |  12968.4404 |
| II      | Split             |     0.6387 |        0.5530 | 0.2206 | 0.1324 |  0.0351 |  12974.4165 |
| II      | Weighted Mondrian |     0.7239 |        0.7080 | 0.2206 | 0.1324 |  0.0351 |  12974.4165 |
| Normal  | Adaptive + fair   |     0.9232 |        0.8986 | 0.0147 | 0.0381 |  1.4348 |      0.0000 |
| Normal  | Deep ensemble     |     0.9697 |        0.9656 | 0.0144 | 0.1283 |  1.3697 |   2915.4588 |
| Normal  | GBDT              |     0.9665 |        0.9616 | 0.0196 | 0.1173 |  1.4961 |     47.5416 |
| Normal  | Platt             |     0.9686 |        0.9641 | 0.0147 | 0.1208 |  1.3154 |   3804.9522 |
| Normal  | Split             |     0.8996 |        0.8605 | 0.0147 | 0.1208 |  1.3154 |   3804.9631 |
| Normal  | Weighted Mondrian |     0.9004 |        0.8928 | 0.0147 | 0.1208 |  1.3154 |   3804.9631 |

### Two empirical frontiers

![Parity and soft equalized odds on the same vintages](reports/figures/frontier.png)

| fairness           |   epsilon |    gap |   tpr_gap |   fpr_gap |   disparity |   coverage |   raroc |   forecast | efficient   |
|:-------------------|----------:|-------:|----------:|----------:|------------:|-----------:|--------:|-----------:|:------------|
| demographic_parity |    0.0050 | 0.0030 |    0.0056 |    0.0094 |      0.0030 |     0.9142 |  1.0596 |     1.2827 | True        |
| demographic_parity |    0.0200 | 0.0181 |    0.0103 |    0.0068 |      0.0181 |     0.9142 |  1.0638 |     1.2885 | True        |
| demographic_parity |    0.0400 | 0.0382 |    0.0316 |    0.0113 |      0.0382 |     0.9142 |  1.0713 |     1.2952 | True        |
| demographic_parity |    0.0800 | 0.0781 |    0.0737 |    0.0311 |      0.0781 |     0.9142 |  1.0845 |     1.3056 | True        |
| demographic_parity |    0.1600 | 0.1444 |    0.1439 |    0.0652 |      0.1444 |     0.9142 |  1.0987 |     1.3142 | True        |
| demographic_parity |    0.3000 | 0.1529 |    0.1529 |    0.0695 |      0.1529 |     0.9142 |  1.0942 |     1.3146 | False       |
| equalized_odds     |    0.0050 | 0.0118 |    0.0034 |    0.0032 |      0.0043 |     0.9142 |  1.0578 |     1.2855 | True        |
| equalized_odds     |    0.0200 | 0.0263 |    0.0188 |    0.0086 |      0.0188 |     0.9142 |  1.0685 |     1.2912 | True        |
| equalized_odds     |    0.0400 | 0.0452 |    0.0388 |    0.0153 |      0.0388 |     0.9142 |  1.0713 |     1.2972 | True        |
| equalized_odds     |    0.0800 | 0.0829 |    0.0787 |    0.0346 |      0.0787 |     0.9142 |  1.0839 |     1.3064 | True        |
| equalized_odds     |    0.1600 | 0.1445 |    0.1440 |    0.0653 |      0.1440 |     0.9142 |  1.0995 |     1.3142 | True        |
| equalized_odds     |    0.3000 | 0.1529 |    0.1530 |    0.0695 |      0.1530 |     0.9142 |  1.0942 |     1.3146 | False       |

The auxiliary frontier study uses seed 42, three coverage targets, six tolerances and both policies across 48 months. The table focuses on 90%. Each policy minimizes its own mean gap and maximizes mean realized RAROC. For soft EO, disparity is the mean of the monthly maximum of the two contrasts. For parity, disparity is the mean absolute approval gap. The right panel audits both policies with a common approval gap. Crosses indicate dominated grid points. At the 4-point limit the average unconditional gap is 3.82 points under parity and 4.52 under soft EO. The latter satisfies its own maximum soft contrast with a 3.88-point average. Both round to 1.0713 realized RAROC. The optimizer uses forecast earnings, so realized frontier membership is retrospective.

## 5. Delayed feedback and censoring

A vintage originated at $t$ reveals its final outcome before decisions at $t+d$. The last $d$ vintages remain pending at the month-48 decision. We keep those outcomes exclusively for retrospective evaluation. No pending case is imputed as a repayment. This experiment replays the same Platt predictions for coverage and loss control without refitting the portfolio optimizer.

**Early-delinquency channel.** A common independent uniform draw per loan gives nested 30-day and 60-day delinquency signals at ages one and two months. Conditional probabilities (default, repayment) are (0.78, 0.09) and (0.63, 0.025), respectively. These are simulation assumptions. At each age strictly before maturity, invert the signal $D$ as $z=(D-f)/(s-f)$ with sensitivity $s$ and false-positive rate $f$. Replace the label by $z$ in the affine error $(1-z)1_{0\notin C}+z1_{1\notin C}$ for the original ACI set and the severity-weighted missed loss for the original CRC threshold. Clip each batch mean to [0,1]. The inversion is unbiased before clipping under the assumed channel.

The first observation credits the target once. Each subsequent observation, including final maturity, applies only the difference from the previous estimated error or loss. This avoids counting one vintage repeatedly. The nonnegative projection on $q$ can make trajectories path dependent. Immediate-feedback bounds in Section 2 do not establish the same finite-horizon guarantees here. With one-month delay, maturity precedes any proxy update.

|   delay | proxy   | coverage        | ambiguous       | missed          |
|--------:|:--------|:----------------|:----------------|:----------------|
|       1 | False   | 0.9174 ± 0.0010 | 0.1707 ± 0.0038 | 0.0349 ± 0.0003 |
|       1 | True    | 0.9174 ± 0.0010 | 0.1707 ± 0.0038 | 0.0349 ± 0.0003 |
|       3 | False   | 0.9133 ± 0.0007 | 0.3415 ± 0.0071 | 0.0343 ± 0.0002 |
|       3 | True    | 0.9175 ± 0.0011 | 0.1762 ± 0.0056 | 0.0348 ± 0.0004 |
|       6 | False   | 0.8909 ± 0.0014 | 0.4763 ± 0.0056 | 0.0427 ± 0.0006 |
|       6 | True    | 0.9181 ± 0.0012 | 0.1830 ± 0.0060 | 0.0345 ± 0.0004 |

![Delayed recovery with and without proxy updates](reports/figures/delay.png)

**Recovery** requires two successive months at or above 90% realized coverage within the recession. Wait is the elapsed time from onset through the second qualifying observation, with the onset indexed zero. If no confirmation occurs, charge the full horizon (six or eight months) and flag censoring. This estimates a restricted waiting time. The censoring column is the fraction of 20 runs without confirmation. A case still below target at the end has an unknown unrestricted recovery time.

|   onset |   delay | proxy   |   wait |   censored |
|--------:|--------:|:--------|-------:|-----------:|
|      12 |       1 | False   | 3.2000 |     0.1000 |
|      12 |       1 | True    | 3.2000 |     0.1000 |
|      12 |       3 | False   | 4.8000 |     0.0000 |
|      12 |       3 | True    | 3.3000 |     0.0500 |
|      12 |       6 | False   | 6.0000 |     1.0000 |
|      12 |       6 | True    | 3.3000 |     0.0500 |
|      33 |       1 | False   | 2.5000 |     0.0000 |
|      33 |       1 | True    | 2.5000 |     0.0000 |
|      33 |       3 | False   | 4.0000 |     0.0000 |
|      33 |       3 | True    | 3.3000 |     0.0500 |
|      33 |       6 | False   | 7.6500 |     0.9500 |
|      33 |       6 | True    | 3.0000 |     0.0500 |

Paired seed-level differences (maturity-only minus early update) use the same Student interval. Positive numbers indicate earlier confirmation.

|   onset |   delay | months_saved    |
|--------:|--------:|:----------------|
|      12 |       1 | 0.0000 ± 0.0000 |
|      12 |       3 | 1.5000 ± 0.5579 |
|      12 |       6 | 2.7000 ± 0.5900 |
|      33 |       1 | 0.0000 ± 0.0000 |
|      33 |       3 | 0.7000 ± 0.8736 |
|      33 |       6 | 4.6500 ± 1.0329 |

At six months of delay, 100% and 95% of maturity-only runs fail to confirm recovery during the respective recessions. With proxies, both fractions fall to 5%. At the second onset with a three-month delay, the estimated gain of 0.70 months has an interval spanning zero. The improvement depends on reliable early information. The UCI data below provide no prospective validation of the assumed proxy channel.

## 6. Shifted UCI credit experiments

We use all 30,000 Taiwan and 1,000 German records. For each dataset, seed 42 draws a 30% held-out sample without replacement with fourfold sampling weight for amounts at or below the full feature median. Amount means card limit in Taiwan and loan amount in Germany. The remaining 70% is randomly partitioned into training (40% of all records), Platt validation (10%) and conformal calibration (20%). The target has 9,000 and 300 observations respectively. Taiwan labels are next-month defaults. German labels indicate bad credit. The table gives original monetary units and observed event rates.

| dataset   |      total |   train_amount |   test_amount |   train_default |   test_default |
|:----------|-----------:|---------------:|--------------:|----------------:|---------------:|
| german    |  1000.0000 |      3737.9500 |     2235.7167 |          0.2925 |         0.3000 |
| taiwan    | 30000.0000 |    191518.6400 |   112552.8889 |          0.2107 |         0.2492 |

The group variable uses Taiwan SEX or the sex encoded by German A9 personal status (A92/A95 versus remaining codes). Both fields are excluded from predictors. We one-hot encode categorical inputs using training categories and standardize domain classifier features on training rows. Neural networks allow 600 epochs for these datasets. We evaluate five equal Taiwan batches and three equal German batches in sampled order, revealing outcomes after each batch. This is a cross-sectional shift experiment with artificial batching.

Actual losses and pricing are unavailable. For comparability we assign $EAD=5000+10000\min(1,\mathrm{amount}/(2\,\mathrm{training\ median}))$, LGD 40% and net margin 6.5%. Each batch targets 10% approvals and refers ambiguous cases at PD of 40% or more. Capital and loss limits are 1,200 per planned approval and 5,500 per planned approval plus the missed-loss reserve. The adaptive policy uses four-point demographic parity. Means below weight batches equally.

| dataset   | method            |   coverage |   worst_group |    ece |    gap |   raroc |   shortfall |
|:----------|:------------------|-----------:|--------------:|-------:|-------:|--------:|------------:|
| german    | Adaptive + fair   |     0.9067 |        0.8862 | 0.0628 | 0.0131 |  1.0382 |      0.0000 |
| german    | Deep ensemble     |     0.8800 |        0.8410 | 0.1898 | 0.0319 | 13.7886 |      0.0000 |
| german    | GBDT              |     0.9100 |        0.8862 | 0.1664 | 0.0595 |  4.2959 |      0.0000 |
| german    | Platt             |     0.9900 |        0.9857 | 0.0628 | 0.0595 |  1.0395 |      0.0000 |
| german    | Split             |     0.8533 |        0.8316 | 0.0628 | 0.0595 |  1.0395 |      0.0000 |
| german    | Weighted Mondrian |     0.9233 |        0.8949 | 0.0628 | 0.0595 |  1.0395 |      0.0000 |
| taiwan    | Adaptive + fair   |     0.9088 |        0.8995 | 0.0171 | 0.0130 |  0.8489 |      0.0000 |
| taiwan    | Deep ensemble     |     0.9817 |        0.9779 | 0.0209 | 0.0154 |  0.9965 |      0.0000 |
| taiwan    | GBDT              |     0.9862 |        0.9837 | 0.0179 | 0.0125 |  0.8458 |      0.0000 |
| taiwan    | Platt             |     0.9852 |        0.9826 | 0.0171 | 0.0125 |  0.8492 |      0.0000 |
| taiwan    | Split             |     0.8872 |        0.8738 | 0.0171 | 0.0125 |  0.8492 |      0.0000 |
| taiwan    | Weighted Mondrian |     0.8954 |        0.8934 | 0.0171 | 0.0125 |  0.8492 |      0.0000 |

The Taiwan shift raises the default fraction from 21.08% to 24.92%. Adaptive coverage reaches 90.88%, compared with 88.72% for split. For Germany the corresponding figures are 90.67% and 85.33%. The German books contain only ten loans per batch. Extreme modeled RAROC there reflects a small capital denominator and unstable outcomes. Economic metrics use assumed exposures and cannot be interpreted as observed bank profitability.

## 7. Scope

Synthetic outcomes are available even for declined cases. Delayed feedback models administrative censoring and omits selective label observation. Macro shocks, proxy parameters and budget choices remain fixed. Independent external validation would require matured cohorts, real recovery amounts, observed delinquency processes, legally reviewed group use and jurisdiction-specific capital calculations. The synthetic confidence intervals do not transfer to either single UCI split.

## References

- Vovk, Gammerman and Shafer (2005). [Algorithmic Learning in a Random World](https://doi.org/10.1007/b106715).
- Tibshirani et al. (2019). [Conformal Prediction Under Covariate Shift](https://arxiv.org/abs/1904.06019).
- Gibbs and Candès (2021). [Adaptive Conformal Inference Under Distribution Shift](https://arxiv.org/abs/2106.00170).
- Angelopoulos et al. (2024). [Conformal Risk Control](https://arxiv.org/abs/2208.02814).
- Basel Committee. [CRE31 risk weights](https://www.bis.org/basel_framework/chapter/CRE/31.htm) and [CRE32 risk components](https://www.bis.org/basel_framework/chapter/CRE/32.htm).
- Dinkelbach (1967). [On Nonlinear Fractional Programming](https://doi.org/10.1287/mnsc.13.7.492).
- UCI [Default of Credit Card Clients](https://doi.org/10.24432/C55S3H) and [German Credit](https://doi.org/10.24432/C5NC77), CC BY 4.0.
