import pandas as pd

from japan_claims_anti_fraud.ml.explainability import (
    local_explanation,
    model_feature_importance,
    permutation_importance,
)
from japan_claims_anti_fraud.ml.models import get_model, make_tabular_pipeline


def test_transformed_feature_names_match_coefficients_with_categorical_expansion():
    X = pd.DataFrame(
        {
            "numeric": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            "category": ["a", "b", "c", "a", "b", "c"],
        }
    )
    y = pd.Series([0, 0, 1, 0, 1, 1])
    model = make_tabular_pipeline(get_model("LogisticRegression"), X)
    model.fit(X, y)

    importance = model_feature_importance(model, list(X.columns))
    transformed = model.named_steps["preprocess"].get_feature_names_out()

    assert len(importance) == len(transformed)
    assert set(importance["feature"]) == set(transformed)
    assert set(importance["status"]) == {"AVAILABLE"}
    assert importance["feature"].str.contains("cat__category_").any()


def test_explanations_are_truthfully_named_repeated_or_local_perturbations():
    X = pd.DataFrame({"numeric": list(range(10)), "category": ["a", "b"] * 5})
    y = pd.Series([0, 1] * 5)
    model = make_tabular_pipeline(get_model("LogisticRegression"), X)
    model.fit(X, y)

    permutation = permutation_importance(model, X, y, n_repeats=3)
    local = local_explanation(model, X.iloc[[0]], claim_id="C0", background=X)

    assert set(permutation["n_repeats"]) == {3}
    assert {"importance", "importance_std", "baseline_metric"}.issubset(permutation.columns)
    assert set(local["method"]) == {"single_feature_reference_replacement"}
    assert "score_delta" in local.columns
