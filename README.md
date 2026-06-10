# From Correlation to Cause: What Actually Drives Hotel Booking Cancellations

> A causal inference project using DoWhy. We go beyond predicting *who* cancels to uncover *what causes* cancellation, *for whom*, and *what a business can actually do about it*.

---

Imagine you're a data scientist at a large ecommerce platform. Your dashboard lights up red - cancellation rates jumped 20% this quarter. Your manager asks: "Fix it."

You do what any good data scientist does. You train an XGBoost model. 94% accuracy. Beautiful ROC curve. You present it proudly: "I can predict which customers will cancel."

Your manager asks: "Great. So what do we _do_ about it?"

You look at feature importances. `deposit_type` is #1. `lead_time` is #2. `customer_type` is #3.

Your manager says: "So we should... change deposit types? Make people book closer to their stay? Change what type of customer they are?"

You realize the problem. **Prediction tells you who will cancel. It doesn't tell you why.** And if you don't know why, you can't intervene. And this is exactly where causal inference begins.

This is not a toy problem. Across two real Portuguese hotels, more than a third of all bookings are cancelled, and the city hotel runs far hotter than the resort:

![Cancellation rate overview](images/01_headline_cancellation.png)

---

### The Gap Between Correlation and Action

Consider a concrete example from this dataset. Customers who receive a **different room than what they booked** cancel more often. The correlation is clear in the data.

But is this causal? Two very different stories could explain this correlation:

**Story A (Causal):** The customer booked a sea-view room. The hotel gave them a parking-lot-view room. They got angry and cancelled. The room switch _caused_ the cancellation. If we fix this, cancellations drop.

**Story B (Confounded):** Customers who book through discount travel agencies tend to get reassigned more often (hotels prioritize direct bookings). These same discount-agency customers also cancel more often because they're price-sensitive bargain hunters who booked five hotels and will cancel four. The room switch didn't cause anything - both the switch and the cancellation share a common cause (booking channel).

If Story A is true, the intervention is clear: keep room assignments stable. If Story B is true, that intervention would cost money and accomplish nothing.

**A prediction model cannot distinguish between these two stories. A causal model can.**

---

### What We'll Do in This Project

We will use the **DoWhy** causal inference framework to go beyond prediction and answer genuine causal questions about hotel booking cancellations. The hotel booking domain maps directly to ecommerce: bookings are orders, cancellations are churn, and the business question is identical - _what levers can we pull to retain customers?_

Our journey follows the three stages of causal analysis:

**Stage 1 - Modeling:** We'll encode our domain knowledge as a causal graph (DAG), making our assumptions explicit and testable. Unlike a black-box ML model, every relationship in our model has a stated reason.

![Assumed causal graph](images/02_causal_dag.png)

**Stage 2 - Identification:** We'll use the backdoor criterion to determine whether our causal question is answerable from observational data, and find the correct set of variables to adjust for - avoiding the traps of conditioning on colliders, mediators, or post-treatment variables.

**Stage 3 - Estimation & Validation:** We'll estimate the causal effect using multiple methods (regression, propensity scores, Double Machine Learning), then stress-test our findings with refutation tests. If our estimate survives placebo treatments, random confounders, and sensitivity analysis, we can be confident it's real.

We'll then go further:

**Heterogeneous Effects:** The average causal effect hides important variation. We'll estimate how the effect differs across customer segments - enabling _targeted_ interventions instead of one-size-fits-all policies.

**Causal vs Predictive:** We'll train a predictive model side-by-side and show exactly where feature importance diverges from causal effect - revealing which "important predictors" are actually useless as intervention targets, and which low-ranked features are hidden causal levers.

**Root-Cause Analysis:** Finally, we'll fit a Graphical Causal Model (GCM) and demonstrate how to diagnose _why_ a metric shifted - attributing a cancellation spike to specific upstream causes, the way a Shopee analyst would diagnose a sudden drop in conversion rate.

---

### Why This Matters for Ecommerce

Every concept in this project translates directly:

|Hotel Domain|Ecommerce Translation|
|---|---|
|Booking cancellation|Order cancellation / cart abandonment|
|Room reassignment|Product substitution / out-of-stock replacement|
|Lead time|Time between browse and purchase|
|Market segment|Customer acquisition channel|
|Deposit type|Payment method / voucher usage|
|Special requests|Customization / gift wrapping|
|Cancellation spike diagnosis|Conversion rate drop root-cause analysis|

The tools and thinking are identical. The domain changes; the causal reasoning doesn't.

---

### A Preview of the Results

The whole point of the project lives in one chart: the gap between what a variable **correlates** with and what it **causes**. Where the two bars agree, you have a real lever. Where they diverge, you have a trap.

![Raw correlation versus adjusted causal effect](images/02_raw_vs_adjusted.png)

Two of the loudest correlations turn out to be mirages once the graph does its work:

![The two causal traps](images/02_causal_traps.png)

* **Room mismatch** looks strongly protective in the raw data, but its adjusted causal effect is essentially zero. The mismatch is a consequence of showing up, not a cause of staying.
* **The Non Refund deposit** stays large and positive even after adjustment, which is backwards for a deposit. Adjustment cannot rescue it, so the variable itself is suspect rather than informative.

Special requests, lead time, and repeat-guest loyalty, by contrast, survive every refutation test and become the levers worth acting on.

---

### Notebooks in This Project

| Notebook | What it does |
|---|---|
| `01_understand_the_stories.ipynb` | Story-first EDA. Introduces the data, the variables, and the seven hypotheses through visualization. |
| `02_from_correlation_to_cause.ipynb` | The causal pipeline. Builds the DAG, identifies and estimates each lever, refutes the estimates, and separates real levers from traps. |

### Setup

```bash
pip install -r requirements.txt
jupyter notebook
```

The notebooks cache the dataset locally as `hotel_bookings.csv` on first run, so they work offline afterward.

---

### The Bottom Line

By the end of this notebook, we will have answered not just "_what_ predicts cancellation" but "_what causes_ cancellation, _for whom_, and _what should we do about it_." That's the difference between a dashboard and a decision.