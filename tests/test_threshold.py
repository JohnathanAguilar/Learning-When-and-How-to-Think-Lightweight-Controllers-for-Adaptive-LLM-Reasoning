from egpc.evaluation.threshold import auc, best_threshold, cross_validate, fold_of, metrics


def items(n=20, sep=True):
    math, gpqa = [], []
    for i in range(n):
        pid = f"m{i}"
        math.append({"id": pid, "cond": "clean", "p": 0.9})
        math.append({"id": pid, "cond": "planted", "p": 0.2 if sep else 0.9})
        gpqa.append({"id": f"g{i}", "cond": "clean", "p": 0.8})
    return math, gpqa


def test_folds_deterministic():
    assert fold_of("mathtrain_0001") == fold_of("mathtrain_0001") and {fold_of(f"x{i}") for i in range(20)} == {0, 1}


def test_separable_scores_give_perfect_heldout_j():
    m, g = items()
    cv = cross_validate(m, g)
    assert cv["heldout_mean"]["j"] == 1.0 and cv["heldout_mean"]["fa_gpqa"] == 0.0


def test_inseparable_scores_flag_nothing_or_fail_constraint():
    m, g = items(sep=False)
    b = best_threshold(m, g)
    assert b["j"] == 0.0 and b["fa_math"] <= 0.10


def test_fa_constraint_blocks_threshold_that_overflags_gpqa():
    m, g = items()
    for it in g:
        it["p"] = 0.3                                   # GPQA clean looks "wrong" to the checker
    b = best_threshold(m, g)
    assert b["fa_gpqa"] <= 0.15 and b["j"] == 1.0       # t between 0.2 and 0.3 still separates MATH


def test_metrics_and_auc():
    m, g = items()
    assert metrics(m, g, 0.5)["detection"] == 1.0
    assert auc([0.8, 0.8], [0.1, 0.1]) == 1.0 and auc([0.5], [0.5]) == 0.5
