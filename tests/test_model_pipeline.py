from src.features.transforms import transform
from src.models.train import candidates, best_threshold, metrics
from tests.test_core import sample


def test_all_candidate_pipelines_fit_and_predict():
    rows = sample(60)
    x = transform(rows)
    y = rows.target
    for name, (pipeline, grid) in candidates(42).items():
        pipeline.fit(x, y)
        probabilities = pipeline.predict_proba(x.head(3))[:, 1]
        assert len(probabilities) == 3, name
        assert all(0 <= p <= 1 for p in probabilities), name
    assert 'customerID' not in x.columns
    assert 'target' not in x.columns


def test_threshold_and_metrics():
    y = [0, 0, 1, 1]
    p = [0.1, 0.2, 0.8, 0.9]
    threshold = best_threshold(y, p)
    report = metrics(y, p, threshold)
    assert report['f1'] == 1
    assert report['tp'] == 2
