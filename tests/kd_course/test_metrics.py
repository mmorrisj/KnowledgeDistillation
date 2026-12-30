import pytest

np = pytest.importorskip("numpy")

from kd_course.metrics import (  # noqa: E402
    accuracy,
    bootstrap_ci,
    describe_gap,
    gap_closed,
    macro_f1,
    paired_bootstrap,
    per_class_f1,
)


def test_accuracy():
    assert accuracy([0, 1, 1, 0], [0, 1, 0, 0]) == 0.75


def test_accuracy_counts_missing_predictions_as_wrong():
    assert accuracy([0, 1], [0, None]) == 0.5


def test_per_class_f1():
    # class 0: precision 2/3, recall 1 -> 0.8 ; class 1: precision 1, recall 1/2 -> 2/3
    scores = per_class_f1([0, 0, 1, 1], [0, 0, 0, 1], n_classes=2)
    assert scores == pytest.approx([0.8, 2 / 3])


def test_macro_f1_is_the_plain_average_over_classes():
    assert macro_f1([0, 0, 1, 1], [0, 0, 0, 1], n_classes=2) == pytest.approx((0.8 + 2 / 3) / 2)


def test_macro_f1_punishes_ignoring_a_rare_class():
    y_true = [0] * 95 + [1] * 5
    always_zero = [0] * 100
    assert accuracy(y_true, always_zero) == 0.95
    assert macro_f1(y_true, always_zero, n_classes=2) < 0.5


def test_a_class_never_predicted_and_never_present_scores_zero_not_nan():
    assert per_class_f1([0, 0], [0, 0], n_classes=2) == [1.0, 0.0]


def test_metrics_reject_mismatched_lengths():
    with pytest.raises(ValueError, match="length"):
        accuracy([0, 1], [0])


def test_metrics_reject_empty_input():
    with pytest.raises(ValueError, match="empty"):
        accuracy([], [])


def test_bootstrap_ci_brackets_the_point_estimate():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, size=400).tolist()
    y_pred = [t if rng.random() < 0.8 else 1 - t for t in y_true]
    low, high = bootstrap_ci(accuracy, y_true, y_pred, seed=0)
    assert low < accuracy(y_true, y_pred) < high
    assert 0.03 < high - low < 0.12


def test_bootstrap_ci_narrows_with_more_data():
    rng = np.random.default_rng(1)

    def width(n):
        y_true = rng.integers(0, 2, size=n).tolist()
        y_pred = [t if rng.random() < 0.8 else 1 - t for t in y_true]
        low, high = bootstrap_ci(accuracy, y_true, y_pred, seed=0)
        return high - low

    assert width(2000) < width(200)


def test_bootstrap_ci_is_repeatable_with_a_seed():
    y_true, y_pred = [0, 1] * 50, [0, 0, 1, 1] * 25
    assert bootstrap_ci(accuracy, y_true, y_pred, seed=3) == bootstrap_ci(
        accuracy, y_true, y_pred, seed=3
    )


def test_paired_bootstrap_detects_a_clear_improvement():
    y_true = [0, 1] * 250
    worse = [t if i % 5 else 1 - t for i, t in enumerate(y_true)]  # 80% right
    better = [t if i % 20 else 1 - t for i, t in enumerate(y_true)]  # 95% right
    result = paired_bootstrap(accuracy, y_true, worse, better, seed=0)
    assert result.difference == pytest.approx(0.15)
    assert result.low > 0
    assert result.probability_b_better > 0.99


def test_paired_bootstrap_is_unsure_about_identical_models():
    y_true = [0, 1] * 100
    predictions = [t if i % 5 else 1 - t for i, t in enumerate(y_true)]
    result = paired_bootstrap(accuracy, y_true, predictions, predictions, seed=0)
    assert result.difference == 0
    assert result.low <= 0 <= result.high


def test_gap_closed():
    assert gap_closed(baseline=0.60, distilled=0.72, teacher=0.80) == pytest.approx(0.6)


def test_gap_closed_can_exceed_one_or_go_negative():
    assert gap_closed(0.60, 0.85, 0.80) == pytest.approx(1.25)
    assert gap_closed(0.60, 0.55, 0.80) == pytest.approx(-0.25)


def test_gap_closed_is_undefined_when_the_teacher_is_no_better_than_the_baseline():
    assert gap_closed(0.80, 0.82, 0.80) is None
    assert gap_closed(0.80, 0.82, 0.75) is None


def right_on(share: float, n: int = 1000) -> list[int]:
    """Predictions that are right (0) on the first `share` of messages and wrong on the rest."""
    right = round(share * n)
    return [0] * right + [1] * (n - right)


def test_describe_gap_gives_a_percentage_when_the_teacher_is_clearly_ahead():
    text = describe_gap([0] * 1000, right_on(0.33), right_on(0.76), right_on(0.92))
    assert text == "73% of the gap closed; student +43.0 points against the baseline"


def test_describe_gap_says_when_there_is_no_gap():
    text = describe_gap([0] * 1000, right_on(0.70), right_on(0.68), right_on(0.64))
    assert text.startswith("no gap to close (teacher -6.0 points)")
    assert "student -2.0 points against the baseline" in text


def test_describe_gap_gives_no_percentage_when_the_teachers_lead_could_be_luck():
    # The teacher is right on different messages from the baseline, and barely ahead overall.
    teacher = right_on(0.708)[::-1]
    text = describe_gap([0] * 1000, right_on(0.70), right_on(0.736), teacher)
    assert text.startswith("gap too small for a percentage (teacher +0.8 points")
    assert "student +3.6 points" in text
    assert "%" not in text


def test_describe_gap_says_when_the_student_beat_a_clearly_better_teacher():
    text = describe_gap([0] * 1000, right_on(0.60), right_on(0.85), right_on(0.80))
    assert "the student beat the teacher" in text
    assert "%" not in text


def test_summarize_reports_scores_intervals_and_unanswered_share():
    from kd_course.metrics import summarize

    y_true = [0, 1, 0, 1] * 50
    y_pred = [0, 1, 0, None] * 50
    summary = summarize(y_true, y_pred, n_classes=2, seed=0)
    assert summary["n"] == 200
    assert summary["accuracy"] == 0.75
    assert summary["unanswered"] == 0.25
    assert summary["accuracy_ci"][0] < 0.75 < summary["accuracy_ci"][1]
    assert summary["macro_f1_ci"][0] < summary["macro_f1"] < summary["macro_f1_ci"][1]
    assert all(isinstance(v, float) for v in summary["accuracy_ci"])


def test_teacher_verdict_better_when_the_gap_is_clear():
    from kd_course.metrics import teacher_verdict

    assert teacher_verdict(teacher=0.80, baseline=0.60, n=308).startswith("better")


def test_teacher_verdict_worse_when_the_teacher_is_clearly_behind():
    from kd_course.metrics import teacher_verdict

    assert teacher_verdict(teacher=0.45, baseline=0.65, n=308).startswith("worse")


def test_teacher_verdict_unclear_when_the_gap_is_inside_the_margin():
    from kd_course.metrics import teacher_verdict

    assert teacher_verdict(teacher=0.62, baseline=0.60, n=308).startswith("unclear")


def test_teacher_verdict_without_a_baseline_says_so():
    from kd_course.metrics import teacher_verdict

    assert teacher_verdict(teacher=0.62, baseline=None, n=308).startswith("unknown")


def test_paired_mean_difference_detects_a_clear_gain():
    from kd_course.metrics import paired_mean_difference

    a = [0.2, 0.4, 0.3, 0.5] * 50
    b = [value + 0.2 for value in a]
    result = paired_mean_difference(a, b, seed=0)
    assert result.difference == pytest.approx(0.2)
    assert result.low > 0.19
    assert result.probability_b_better == 1.0


def test_paired_mean_difference_is_unsure_when_nothing_changed():
    from kd_course.metrics import paired_mean_difference

    a = [0.2, 0.4, 0.3, 0.5] * 50
    result = paired_mean_difference(a, a, seed=0)
    assert result.difference == 0
    assert result.low <= 0 <= result.high


def test_paired_mean_difference_rejects_mismatched_or_empty_input():
    from kd_course.metrics import paired_mean_difference

    with pytest.raises(ValueError, match="length"):
        paired_mean_difference([0.1], [0.1, 0.2])
    with pytest.raises(ValueError, match="empty"):
        paired_mean_difference([], [])
