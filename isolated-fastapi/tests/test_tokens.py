from app.evaluator.tokens import criteria_batch_size, output_tokens_for_criteria


def test_output_tokens_scale_with_criteria(monkeypatch):
    monkeypatch.setattr("app.config.settings.evaluator_max_new_tokens", 4096)
    monkeypatch.setattr("app.config.settings.evaluator_tokens_per_criterion", 160)
    monkeypatch.setattr("app.config.settings.evaluator_max_new_tokens_cap", 24576)

    small = output_tokens_for_criteria(5)
    large = output_tokens_for_criteria(40)
    assert large > small
    assert output_tokens_for_criteria(200) <= 24576


def test_batch_size_minimum():
    assert criteria_batch_size() >= 5
