#!/usr/bin/env python3
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data/VisDrone2019/test_dev"
DATA_REPORT_ROOT = PROJECT_ROOT / "reports/conflict_moe_learned_value_data"
REPORT_ROOT = PROJECT_ROOT / "reports/conflict_moe_learned_value_50f"
MODEL_ROOT = REPORT_ROOT / "models"
LOG_ROOT = DATA_REPORT_ROOT / "logs/100f"

SEQS = [
    "uav0000297_00000_v",
    "uav0000119_02301_v",
    "uav0000009_03358_v",
    "uav0000249_02688_v",
    "uav0000188_00000_v",
]

NUMERIC_FEATURES = [
    "base_top_gap", "conflict_base_gap", "conflict_close_count",
    "conflict_competing_tracks", "conflict_ambiguity_score",
    "conflict_detection_score_gap", "det_count", "frame_norm",
    "conflict_expert_conf", "top1_top2_gap", "max_score",
    "conflict_delta_norm", "conflict_delta_min", "conflict_delta_max",
    "conflict_alpha", "residual_magnitude", "direction_consistency",
    "flow_conf", "base_top1_cost", "base_top2_cost", "prior_top_gap",
    "final_top_gap", "prior_cost_delta_top1", "final_cost_delta_top1",
    "conflict_leverage_score", "conflict_confidence_scale",
    "track_state", "unmatched_track",
]
CATEGORICAL_FEATURES = ["seq", "stage", "conflict_selected_expert", "conflict_flow_expert", "cls_id"]
FEATURES = list(dict.fromkeys(NUMERIC_FEATURES + CATEGORICAL_FEATURES))
THRESHOLDS = [0.2, 0.3, 0.4, 0.5, 0.6]
LAMBDA_NEG = 0.70
LAMBDA_NONE = 0.25
MULTICLASS_LABEL_TO_CODE = {
    "positive": 0,
    "negative": 1,
    "no_effect_or_useless": 2,
}
MULTICLASS_CODE_TO_LABEL = {v: k for k, v in MULTICLASS_LABEL_TO_CODE.items()}


def import_ml():
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import precision_score, recall_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    import joblib
    try:
        from xgboost import XGBClassifier
    except Exception:
        XGBClassifier = None
    return {
        "ColumnTransformer": ColumnTransformer,
        "HistGradientBoostingClassifier": HistGradientBoostingClassifier,
        "RandomForestClassifier": RandomForestClassifier,
        "SimpleImputer": SimpleImputer,
        "LogisticRegression": LogisticRegression,
        "Pipeline": Pipeline,
        "OneHotEncoder": OneHotEncoder,
        "StandardScaler": StandardScaler,
        "precision_score": precision_score,
        "recall_score": recall_score,
        "joblib": joblib,
        "XGBClassifier": XGBClassifier,
    }


def result_file(kind, seq, frames=100):
    return DATA_ROOT / "results" / "learned_value_{}_{}f_{}".format(kind, frames, seq) / "{}.txt".format(seq)


def read_mot(path):
    cols = ["frame", "track_id", "x", "y", "w", "h", "score", "cls", "a", "b"]
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=cols)
    return pd.read_csv(path, header=None, names=cols)


def read_gt(seq, frames=100):
    cols = ["frame", "track_id", "x", "y", "w", "h", "score", "cls", "trunc", "occ"]
    gt = pd.read_csv(DATA_ROOT / "annotations" / "{}.txt".format(seq), header=None, names=cols)
    return gt[gt["frame"] <= frames].copy()


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=float)
    ax1, ay1 = a[:, 0], a[:, 1]
    ax2, ay2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx1, by1 = b[:, 0], b[:, 1]
    bx2, by2 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    ix1 = np.maximum(ax1[:, None], bx1[None, :])
    iy1 = np.maximum(ay1[:, None], by1[None, :])
    ix2 = np.minimum(ax2[:, None], bx2[None, :])
    iy2 = np.minimum(ay2[:, None], by2[None, :])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-12)


def frame_errors(gt_frame, pred_frame, thresh=0.5):
    gt_boxes = gt_frame[["x", "y", "w", "h"]].to_numpy(dtype=float)
    pred_boxes = pred_frame[["x", "y", "w", "h"]].to_numpy(dtype=float)
    ious = iou_matrix(gt_boxes, pred_boxes)
    used_g, used_p = set(), set()
    if ious.size > 0:
        order = np.dstack(np.unravel_index(np.argsort(-ious.ravel()), ious.shape))[0]
        for gi, pi in order:
            if ious[gi, pi] < thresh:
                break
            if int(gi) in used_g or int(pi) in used_p:
                continue
            used_g.add(int(gi))
            used_p.add(int(pi))
    tp = len(used_g)
    return tp, len(pred_boxes) - tp, len(gt_boxes) - tp


def frame_effect(seq, frames=100):
    gt = read_gt(seq, frames)
    old = read_mot(result_file("old", seq, frames))
    conflict = read_mot(result_file("conflict", seq, frames))
    rows = []
    for frame in range(1, frames + 1):
        old_tp, old_fp, old_fn = frame_errors(gt[gt["frame"] == frame], old[old["frame"] == frame])
        cf_tp, cf_fp, cf_fn = frame_errors(gt[gt["frame"] == frame], conflict[conflict["frame"] == frame])
        old_err = old_fp + old_fn
        cf_err = cf_fp + cf_fn
        effect = "positive" if cf_err < old_err else ("negative" if cf_err > old_err else "no_effect")
        rows.append({"seq": seq, "frame": frame, "frame_effect": effect})
    return pd.DataFrame(rows)


def build_dataset(frames=100):
    parts = []
    missing_summary = []
    for seq in SEQS:
        old_path = LOG_ROOT / seq / "old_assignment_debug.csv"
        conflict_path = LOG_ROOT / seq / "conflict_assignment_debug.csv"
        old_df = pd.read_csv(old_path, low_memory=False)
        cf_df = pd.read_csv(conflict_path, low_memory=False)
        key = ["frame", "cls_id", "stage", "track_id"]
        old_cols = key + ["matched", "assigned_det_index", "final_top1_det"]
        keep_cols = list(dict.fromkeys(key + [
            "track_row", "track_state", "det_count", "unmatched_track",
            "conflict_selected_expert", "conflict_enabled", "conflict_ambiguous",
            "conflict_stopped_by_safe", "conflict_ambiguity_score", "conflict_base_gap",
            "conflict_close_count", "conflict_competing_tracks", "conflict_detection_score_gap",
            "conflict_expert_conf", "conflict_flow_expert", "conflict_delta_norm",
            "conflict_delta_min", "conflict_delta_max", "conflict_alpha",
            "top1_top2_gap", "max_score", "residual_magnitude", "direction_consistency",
            "flow_conf", "base_top1_cost", "base_top2_cost", "base_top_gap",
            "prior_top_gap", "final_top_gap", "prior_cost_delta_top1",
            "final_cost_delta_top1", "prior_changed_top1", "final_changed_top1",
            "base_top1_det", "final_top1_det", "assigned_det_index",
            "matched", "conflict_leverage_score", "conflict_confidence_scale",
        ]))
        for col in keep_cols:
            if col not in cf_df.columns:
                cf_df[col] = 0 if col not in ("stage", "conflict_selected_expert", "conflict_flow_expert") else ""
        merged = pd.merge(old_df[old_cols], cf_df[keep_cols], on=key, how="inner", suffixes=("_old", "_conflict"))
        merged["seq"] = seq
        merged["frame_norm"] = merged["frame"] / float(frames)
        merged = pd.merge(merged, frame_effect(seq, frames), on=["seq", "frame"], how="left")
        merged["assignment_changed_vs_old"] = (
            (merged["matched_old"] != merged["matched_conflict"]) |
            (merged["assigned_det_index_old"] != merged["assigned_det_index_conflict"])
        ).astype(int)
        merged["top1_changed_vs_old"] = (
            merged["final_top1_det_old"] != merged["final_top1_det_conflict"]
        ).astype(int)
        merged["expert_top1_differs_old"] = (merged.get("conflict_expert_top1_det", -1) != merged["base_top1_det"]).astype(int) \
            if "conflict_expert_top1_det" in merged.columns else 0
        merged["final_top1_differs_old"] = merged["top1_changed_vs_old"]
        label = np.full(len(merged), "safe_other", dtype=object)
        changed = merged["assignment_changed_vs_old"] > 0
        label[changed & (merged["frame_effect"] == "positive")] = "positive"
        label[changed & (merged["frame_effect"] == "negative")] = "negative"
        label[changed & (merged["frame_effect"] == "no_effect")] = "no_effect"
        label[(~changed) & (merged["top1_changed_vs_old"] > 0)] = "top1_only"
        label[(~changed) & (merged["top1_changed_vs_old"] == 0) & (merged["conflict_enabled"] > 0)] = "enabled_no_top1"
        merged["label"] = label
        merged["binary_label"] = (merged["label"] == "positive").astype(int)
        merged["multiclass_label"] = merged["label"].replace({
            "no_effect": "no_effect_or_useless",
            "top1_only": "no_effect_or_useless",
            "enabled_no_top1": "no_effect_or_useless",
            "safe_other": "safe_other",
        })
        merged["multiclass_code"] = merged["multiclass_label"].map(MULTICLASS_LABEL_TO_CODE)
        merged["train_sample"] = merged["label"].isin([
            "positive", "negative", "no_effect", "top1_only", "enabled_no_top1"
        ]).astype(int)
        parts.append(merged)
        for col in FEATURES:
            if col in merged.columns:
                missing_summary.append({"seq": seq, "feature": col, "missing_ratio": float(merged[col].isna().mean())})
            else:
                missing_summary.append({"seq": seq, "feature": col, "missing_ratio": 1.0})
    df = pd.concat(parts, ignore_index=True)
    for col in FEATURES:
        if col not in df.columns:
            df[col] = 0 if col not in CATEGORICAL_FEATURES else ""
    return df, pd.DataFrame(missing_summary)


def sample_weight(labels):
    weights = {
        "positive": 8.0,
        "negative": 5.0,
        "no_effect": 2.0,
        "top1_only": 1.5,
        "enabled_no_top1": 0.5,
    }
    return np.asarray([weights.get(x, 0.0) for x in labels], dtype=float)


def make_preprocessor(ml):
    return ml["ColumnTransformer"]([
        ("num", ml["Pipeline"]([
            ("imputer", ml["SimpleImputer"](strategy="median")),
            ("scaler", ml["StandardScaler"]()),
        ]), NUMERIC_FEATURES),
        ("cat", ml["Pipeline"]([
            ("imputer", ml["SimpleImputer"](strategy="most_frequent")),
            ("onehot", ml["OneHotEncoder"](handle_unknown="ignore", sparse_output=False)),
        ]), CATEGORICAL_FEATURES),
    ], remainder="drop")


def make_model(ml, model_type, target):
    Pipeline = ml["Pipeline"]
    if model_type == "logistic":
        clf = ml["LogisticRegression"](max_iter=1000, class_weight="balanced", multi_class="auto")
    elif model_type == "random_forest":
        clf = ml["RandomForestClassifier"](
            n_estimators=160, max_depth=7, min_samples_leaf=3,
            class_weight="balanced_subsample", random_state=13, n_jobs=-1)
    elif model_type == "hist_gbdt":
        clf = ml["HistGradientBoostingClassifier"](
            max_iter=120, learning_rate=0.06, max_leaf_nodes=15,
            l2_regularization=0.05, random_state=13)
    elif model_type == "xgboost" and ml["XGBClassifier"] is not None:
        objective = "binary:logistic" if target == "binary" else "multi:softprob"
        eval_metric = "logloss" if target == "binary" else "mlogloss"
        clf = ml["XGBClassifier"](
            n_estimators=120, max_depth=3, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9, reg_lambda=2.0,
            objective=objective, eval_metric=eval_metric, random_state=13,
            n_jobs=2)
    else:
        return None
    return Pipeline([("pre", make_preprocessor(ml)), ("model", clf)])


def fit_model(pipe, X, y, weights):
    pipe.fit(X, y, model__sample_weight=weights)
    return pipe


def score_values(pipe, X, target):
    proba = pipe.predict_proba(X)
    classes = list(pipe.named_steps["model"].classes_)
    if target == "binary":
        if 1 in classes:
            return proba[:, classes.index(1)]
        return np.zeros((len(X),), dtype=float)
    if 0 in classes:
        p_pos = proba[:, classes.index(MULTICLASS_LABEL_TO_CODE["positive"])]
        p_neg = proba[:, classes.index(MULTICLASS_LABEL_TO_CODE["negative"])] if MULTICLASS_LABEL_TO_CODE["negative"] in classes else np.zeros((len(X),), dtype=float)
        p_none = proba[:, classes.index(MULTICLASS_LABEL_TO_CODE["no_effect_or_useless"])] if MULTICLASS_LABEL_TO_CODE["no_effect_or_useless"] in classes else np.zeros((len(X),), dtype=float)
    else:
        p_pos = proba[:, classes.index("positive")] if "positive" in classes else np.zeros((len(X),), dtype=float)
        p_neg = proba[:, classes.index("negative")] if "negative" in classes else np.zeros((len(X),), dtype=float)
        p_none = proba[:, classes.index("no_effect_or_useless")] if "no_effect_or_useless" in classes else np.zeros((len(X),), dtype=float)
    return p_pos - LAMBDA_NEG * p_neg - LAMBDA_NONE * p_none


def eval_prediction(y_label, scores, threshold):
    pred = scores >= threshold
    positive = y_label == "positive"
    negative = y_label == "negative"
    no_effect = np.isin(y_label, ["no_effect", "top1_only", "enabled_no_top1"])
    tp = int(np.sum(pred & positive))
    fp = int(np.sum(pred & ~positive))
    precision = tp / float(max(np.sum(pred), 1))
    recall = tp / float(max(np.sum(positive), 1))
    neg_filter = float(np.sum((~pred) & negative) / max(np.sum(negative), 1))
    none_filter = float(np.sum((~pred) & no_effect) / max(np.sum(no_effect), 1))
    density = precision
    return {
        "precision": precision,
        "recall": recall,
        "positive_recall": recall,
        "negative_filter_rate": neg_filter,
        "no_effect_filter_rate": none_filter,
        "predicted_positive_count": int(np.sum(pred)),
        "true_positive_count": int(np.sum(positive)),
        "value_density": density,
    }


def choose_threshold(ml, train_df, model_type, target):
    seqs = sorted(train_df["seq"].unique())
    scores_by_t = {t: [] for t in THRESHOLDS}
    for inner_seq in seqs:
        inner_train = train_df[train_df["seq"] != inner_seq]
        inner_val = train_df[train_df["seq"] == inner_seq]
        if inner_train["label"].nunique() < 2 or len(inner_val) == 0:
            continue
        pipe = make_model(ml, model_type, target)
        if pipe is None:
            return None
        if target == "multiclass":
            inner_train = inner_train[inner_train["multiclass_label"] != "safe_other"]
            y = inner_train["multiclass_code"].astype(int)
        else:
            y = inner_train["binary_label"]
        weights = sample_weight(inner_train["label"])
        try:
            fit_model(pipe, inner_train[FEATURES], y, weights)
            scores = score_values(pipe, inner_val[FEATURES], target)
        except Exception:
            continue
        for t in THRESHOLDS:
            m = eval_prediction(inner_val["label"].to_numpy(), scores, t)
            objective = 2.0 * m["positive_recall"] + m["value_density"] + 0.4 * m["negative_filter_rate"] + 0.2 * m["no_effect_filter_rate"]
            if m["predicted_positive_count"] < max(1, 0.15 * m["true_positive_count"]):
                objective -= 0.8
            scores_by_t[t].append(objective)
    best_t = 0.5
    best_score = -1e9
    for t, vals in scores_by_t.items():
        if len(vals) == 0:
            continue
        s = float(np.mean(vals))
        if s > best_score:
            best_score = s
            best_t = t
    return best_t


def loso_train(df, ml):
    train_df = df[df["train_sample"] > 0].copy()
    rows = []
    debug_parts = []
    importances = []
    MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    model_specs = [("logistic", "binary"), ("random_forest", "binary"), ("hist_gbdt", "binary"),
                   ("logistic", "multiclass"), ("random_forest", "multiclass"), ("hist_gbdt", "multiclass")]
    if ml["XGBClassifier"] is not None:
        model_specs.extend([("xgboost", "binary"), ("xgboost", "multiclass")])
    for heldout_seq in SEQS:
        fit_train = train_df[train_df["seq"] != heldout_seq].copy()
        val = train_df[train_df["seq"] == heldout_seq].copy()
        for model_type, target in model_specs:
            local_train = fit_train.copy()
            if target == "multiclass":
                local_train = local_train[local_train["multiclass_label"] != "safe_other"]
            if local_train["label"].nunique() < 2 or len(val) == 0:
                continue
            threshold = choose_threshold(ml, local_train, model_type, target)
            if threshold is None:
                continue
            pipe = make_model(ml, model_type, target)
            if pipe is None:
                continue
            y = local_train["binary_label"] if target == "binary" else local_train["multiclass_code"].astype(int)
            weights = sample_weight(local_train["label"])
            try:
                fit_model(pipe, local_train[FEATURES], y, weights)
                scores = score_values(pipe, val[FEATURES], target)
            except Exception as exc:
                rows.append({"heldout_seq": heldout_seq, "model_type": "{}_{}".format(model_type, target),
                             "threshold": threshold, "error": repr(exc)})
                continue
            metrics = eval_prediction(val["label"].to_numpy(), scores, threshold)
            row = {"heldout_seq": heldout_seq, "model_type": "{}_{}".format(model_type, target), "threshold": threshold}
            row.update(metrics)
            rows.append(row)
            pred = scores >= threshold
            dbg = val[["seq", "frame", "track_id", "stage", "cls_id", "label", "conflict_selected_expert",
                       "conflict_alpha", "assignment_changed_vs_old", "top1_changed_vs_old"]].copy()
            dbg["model_type"] = "{}_{}".format(model_type, target)
            dbg["p_positive"] = scores if target == "binary" else np.nan
            dbg["value_score"] = scores
            dbg["threshold"] = threshold
            dbg["enabled"] = pred.astype(int)
            dbg["alpha_before"] = dbg["conflict_alpha"].fillna(0.0)
            dbg["alpha_after"] = dbg["alpha_before"] * np.maximum(scores, 0.0) * pred.astype(float)
            dbg["predicted_label"] = np.where(pred, "enable", "safe_keep_old")
            dbg["assignment_effect"] = dbg["label"]
            debug_parts.append(dbg)
            artifact = {
                "pipeline": pipe,
                "features": FEATURES,
                "numeric_features": NUMERIC_FEATURES,
                "categorical_features": CATEGORICAL_FEATURES,
                "target": target,
                "threshold": threshold,
                "model_type": model_type,
                "lambda_neg": LAMBDA_NEG,
                "lambda_none": LAMBDA_NONE,
                "heldout_seq": heldout_seq,
            }
            ml["joblib"].dump(artifact, MODEL_ROOT / "{}_{}_{}.joblib".format(model_type, target, heldout_seq))
            importances.extend(feature_importance_rows(pipe, "{}_{}".format(model_type, target), heldout_seq))
    loso = pd.DataFrame(rows)
    runtime_debug = pd.concat(debug_parts, ignore_index=True) if debug_parts else pd.DataFrame()
    importance = pd.DataFrame(importances)
    return loso, runtime_debug, importance


def feature_importance_rows(pipe, model_name, heldout_seq):
    rows = []
    try:
        names = pipe.named_steps["pre"].get_feature_names_out()
        model = pipe.named_steps["model"]
        if hasattr(model, "feature_importances_"):
            vals = model.feature_importances_
        elif hasattr(model, "coef_"):
            vals = np.abs(model.coef_).mean(axis=0) if model.coef_.ndim > 1 else np.abs(model.coef_)
        else:
            return rows
        for name, val in zip(names, vals):
            rows.append({"model_type": model_name, "heldout_seq": heldout_seq, "feature": name, "importance": float(val)})
    except Exception:
        pass
    return rows


def assignment_gain_from_debug(debug):
    if debug.empty:
        return pd.DataFrame()
    kept = debug[debug["enabled"] > 0].copy()
    rows = []
    for (seq, model), part in debug.groupby(["seq", "model_type"]):
        k = kept[(kept["seq"] == seq) & (kept["model_type"] == model)]
        positive = int((k["label"] == "positive").sum())
        negative = int((k["label"] == "negative").sum())
        no_effect = int((k["label"] == "no_effect").sum())
        top1_only = int((k["label"] == "top1_only").sum())
        enabled_no_top1 = int((k["label"] == "enabled_no_top1").sum())
        assignment_changed = positive + negative + no_effect
        top1_changed = assignment_changed + top1_only
        assignment_denom = max(assignment_changed, 1)
        row_denom = max(assignment_changed + top1_only + enabled_no_top1, 1)
        rows.append({
            "seq": seq,
            "config": "learned_{}".format(model),
            "positive": positive,
            "negative": negative,
            "no_effect": no_effect,
            "top1_only": top1_only,
            "enabled_no_top1": enabled_no_top1,
            "top1_changed": top1_changed,
            "assignment_changed": assignment_changed,
            "value_density": positive / float(assignment_denom),
            "row_value_density": positive / float(row_denom),
        })
    return pd.DataFrame(rows)


def write_dataset_summary(df, missing):
    active = df[df["train_sample"] > 0]
    per_seq = df.groupby(["seq", "label"]).size().reset_index(name="rows")
    missing_top = missing.groupby("feature")["missing_ratio"].mean().reset_index().sort_values("missing_ratio", ascending=False)
    cache_note = []
    for seq in SEQS:
        depth_dir = PROJECT_ROOT / "reports/geo_crossseq_50f/cache/old_rebuilt_default" / seq / seq / "depth"
        pose_dir = PROJECT_ROOT / "reports/geo_crossseq_50f/cache/old_rebuilt_default" / seq / seq / "pose"
        cache_note.append("- {}: depth files {}, pose files {} for 100-frame run; missing cache falls back through existing tracker logic.".format(
            seq,
            len(list(depth_dir.glob("*"))) if depth_dir.exists() else 0,
            len(list(pose_dir.glob("*"))) if pose_dir.exists() else 0,
        ))
    lines = [
        "# Conflict Value Dataset Summary",
        "",
        "- Frames: `5x100`",
        "- Total rows: `{}`".format(len(df)),
        "- Training rows: `{}`".format(len(active)),
        "- Positive rows: `{}`".format(int((df["label"] == "positive").sum())),
        "- Negative rows: `{}`".format(int((df["label"] == "negative").sum())),
        "- No-effect rows: `{}`".format(int((df["label"] == "no_effect").sum())),
        "- Top1-only rows: `{}`".format(int((df["label"] == "top1_only").sum())),
        "- Enabled-no-top1 rows: `{}`".format(int((df["label"] == "enabled_no_top1").sum())),
        "",
        "## Per-Sequence Class Distribution",
        "",
        per_seq.to_markdown(index=False),
        "",
        "## Cache Coverage Note",
        "",
        "\n".join(cache_note),
        "",
        "## Missing Feature Ratio",
        "",
        missing_top.to_markdown(index=False),
    ]
    (DATA_REPORT_ROOT / "dataset_summary.md").write_text("\n".join(lines) + "\n")


def write_training_report(loso, assignment_gain, importance):
    totals = assignment_gain.groupby("config").agg(
        positive=("positive", "sum"),
        negative=("negative", "sum"),
        no_effect=("no_effect", "sum"),
        top1_changed=("top1_changed", "sum"),
        assignment_changed=("assignment_changed", "sum"),
    ).reset_index() if not assignment_gain.empty else pd.DataFrame()
    if not totals.empty:
        totals["value_density"] = totals["positive"] / (totals["positive"] + totals["negative"] + totals["no_effect"]).clip(lower=1)
    metric_loso = loso[loso["positive_recall"].notna()].copy() if "positive_recall" in loso.columns else pd.DataFrame()
    best = metric_loso.sort_values(["positive_recall", "precision"], ascending=False).head(10) if not metric_loso.empty else pd.DataFrame()
    lines = [
        "# Learned Conflict Value Scorer Training Report",
        "",
        "Scope: lightweight conflict-level value scorer only. Detector/backbone are unchanged.",
        "",
        "## LOSO Validation",
        "",
        loso.to_markdown(index=False) if not loso.empty else "No validation rows.",
        "",
        "## Top LOSO Rows",
        "",
        best.to_markdown(index=False) if not best.empty else "No valid model rows.",
        "",
        "## Offline Replay Assignment Gain",
        "",
        totals.to_markdown(index=False) if not totals.empty else "No replay rows.",
        "",
        "## Interpretation",
        "",
        "- `learned_value_runtime_debug.csv` is an offline replay of row gating decisions, not a tracker runtime result.",
        "- If LOSO positive recall/value density is poor or unstable, runtime integration is not justified yet.",
        "- Positive labels are still sparse even after 5x100, so overfitting risk remains high.",
    ]
    (REPORT_ROOT / "learned_value_training_report.md").write_text("\n".join(lines) + "\n")


def main():
    DATA_REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    ml = import_ml()
    df, missing = build_dataset(frames=100)
    df.to_csv(DATA_REPORT_ROOT / "conflict_value_dataset.csv", index=False)
    write_dataset_summary(df, missing)
    loso, runtime_debug, importance = loso_train(df, ml)
    loso.to_csv(REPORT_ROOT / "learned_value_loso_validation.csv", index=False)
    importance.to_csv(REPORT_ROOT / "learned_value_feature_importance.csv", index=False)
    runtime_debug.to_csv(REPORT_ROOT / "learned_value_runtime_debug.csv", index=False)
    assignment_gain = assignment_gain_from_debug(runtime_debug)
    assignment_gain.to_csv(REPORT_ROOT / "assignment_gain_learned_value.csv", index=False)
    # Runtime tracker metrics are not produced in this training/replay step.
    pd.DataFrame(columns=["seq", "config", "MOTA", "IDF1", "IDs", "FP", "FN", "precision", "recall"]).to_csv(
        REPORT_ROOT / "metrics_learned_value_50f.csv", index=False)
    write_training_report(loso, assignment_gain, importance)
    print("dataset={}".format(DATA_REPORT_ROOT / "conflict_value_dataset.csv"))
    print("report={}".format(REPORT_ROOT / "learned_value_training_report.md"))


if __name__ == "__main__":
    main()
