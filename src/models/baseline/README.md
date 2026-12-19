# Majority-class baseline

`DummyClassifier(strategy="prior")` gives every person the same probability: the share of at-risk
people in the training data (44.7%). It learns nothing from the features, so it ranks no one above
anyone else.

**Why it matters:** every real model must beat it. On the Set B test set it scores ROC-AUC 0.500,
PR-AUC 0.447 and Brier 0.247. Predicting "low risk" for everyone would give
accuracy 0.553.

There is no `grid.py`: the baseline has nothing to tune.
