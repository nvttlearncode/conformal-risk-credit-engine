# Underwriting across two recessions

**A controlled simulation of conformal coverage, missed credit loss and fair capital allocation**

## Abstract

A frozen score faces shifts in both borrower characteristics and conditional default risk. We evaluate 52,800 applications from 48 synthetic vintages, using 13,200 additional observations for training and calibration. At the 90% target, adaptive coverage averages 91.42% versus 83.35% for fixed split conformal. The average monthly minimum across groups remains below target at 89.15%. Demographic parity at four percentage points costs approximately 2.74 points of realized RAROC relative to a 16-point limit. These are descriptive comparisons from one simulated path. The adaptive strategy changes the allocator as well as prediction sets.

## 1. Population, information and protocol

Seed 42 generates 1,100 independent applicants conditional on each month's macro state. Months −11 through −5 fit models, −4 and −3 fit Platt scaling, and −2 through 0 supply 3,300 calibration scores. Months 1–48 form the evaluation stream. The first recession spans 12–17 and the deeper second spans 33–40. The synthetic binary group has probability 0.43 of group 1. It shifts normalized income by −0.52 and debt by +0.45. The group is available for auditing, Mondrian calibration and parity constraints. The PD models see income, debt, utilization and arrears.

For shock magnitude $s$ equal to 0, 1 or 1.45 and cycle $c=0.18\sin(t/5)$ after warm-up, GDP growth, rates and unemployment are $2+c-4s$, $3-c+2s$ and $5-c+3s$ in percentage points. GDP shifts income and rates shift debt. Conditional default log odds are

$$
-3.35-0.55I+0.62D+1.2(U-0.5)+0.65A+0.31(\mathrm{unemployment}-5)+0.15sD.
$$

Hidden macro factors therefore alter both $P(X)$ and $P(Y\mid X)$. EAD, LGD and net margin are independent uniforms on [5000,15000], [0.25,0.55] and [0.025,0.075]. We use one-period default events as annual PD proxies and reset capital for each vintage. All labels, including declines, arrive before the next vintage. A live annual model needs delayed feedback, censoring treatment and validation on matured loans. UCI German and Taiwan support independent cross-sectional loading tests. They contribute no synthetic time labels or fitted parameters.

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

Our **online extension** initializes there, unions the default label into ACI when $1-p_i\le q_t$, and updates $q_{t+1}=\max(0,q_t+3(L_t-b))$ using the monthly mean CRC-only loss $L_t$. Since loss vanishes above one, $q_t\le4$. Summing the lower bound on increments yields $\bar L_T\le b+(4-q_1)/(3T)$. The final union can only reduce missed loss. This feedback rule extends batch CRC with an integral update. Over 48 months CRC alone averaged 3.68% and the union 3.58%, both above 3.5%. No per-month ECL cap follows from this result.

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

Fixed count makes parity an integer interval on group-0 approvals. Dinkelbach iterations solve a SciPy/HiGHS MILP for earnings minus the current ratio times capital, then update to the achieved ratio. With positive capital the exact maximum difference crosses zero at the optimal ratio. We use relative MIP gap $10^{-4}$ and ratio tolerance $10^{-6}$, recheck feasibility and halt lending on infeasibility. The study uses demographic parity. Outcome-conditional fairness would require separate analysis.

## 4. Results

The display uses fractions except monetary shortfall. Each month has equal weight. Worst group is the smaller coverage in that month. ECE sums absolute predicted versus observed default count differences over ten equal-width bins divided by applicant count. Gap includes review cases as unapproved. Realized RAROC replaces PD by the observed default indicator in the numerator. Shortfall is positive excess minimum capital above 114,000. Large ratios reflect small IRB denominators and simulated spreads. Ambiguous and empty are fractions of prediction sets.

@SUMMARY@

![Coverage and calibration through two downturns](reports/figures/cycle.png)

Platt's broad sets reach high coverage while leaving over a third of applications ambiguous on average. Weighting within groups raises average worst-group coverage relative to split by about 6.25 percentage points. The remaining conditional shift is visible in the second contraction. Equal ECE for methods sharing Platt scores follows from their common probabilities. Enlarging sets leaves the PD calibration error intact.

### Shock response

@SHOCKS@

Coverage falls to 75.3% and 68.5% at the two onsets. Month 34's full coverage comes with a surge in referrals. Across recession months the review rate averages 24.23%, versus 4.37% elsewhere. The adaptive strategy's realized RAROC turns negative in month 39. This exposes staffing and capital planning risks hidden by whole-cycle means.

@PHASES@

### Empirical Pareto frontier

![Fairness, coverage and realized return](reports/figures/frontier.png)

@SWEEP@

Each row averages 48 independent monthly allocations for one target and parity cap. Efficient points minimize realized gap and maximize realized RAROC within each target on this grid. Forecast uses model PD. Increasing the cap from 16 to 30 percentage points at 90% buys no realized improvement. At fixed 4-point parity, moving from 85% to 95% nominal coverage changes realized returns only slightly. Set expansion often affects applicants outside the selected book. These ex-post comparisons cannot identify the next cycle's best policy.

## 5. Limits and reproduction

The scenario uses one seed, synthetic groups, observed outcomes for rejected applicants and stylized capital budgets chosen during exploratory runs. Neither the path nor the grid is an independent policy validation sample. Group membership affects allocation directly. Any real deployment needs legal review of that use, independent model validation, local capital mapping and monitoring of selection bias. The dashboard exposes synthetic decision records for reconciliation. The README gives the exact commands to regenerate tables, charts and the audit.

## References

- Vovk, Gammerman and Shafer (2005). [Algorithmic Learning in a Random World](https://doi.org/10.1007/b106715).
- Tibshirani et al. (2019). [Conformal Prediction Under Covariate Shift](https://arxiv.org/abs/1904.06019).
- Gibbs and Candès (2021). [Adaptive Conformal Inference Under Distribution Shift](https://arxiv.org/abs/2106.00170).
- Angelopoulos et al. (2024). [Conformal Risk Control](https://arxiv.org/abs/2208.02814).
- Basel Committee. [CRE31 risk weights](https://www.bis.org/basel_framework/chapter/CRE/31.htm) and [CRE32 risk components](https://www.bis.org/basel_framework/chapter/CRE/32.htm).
- Dinkelbach (1967). [On Nonlinear Fractional Programming](https://doi.org/10.1287/mnsc.13.7.492).
