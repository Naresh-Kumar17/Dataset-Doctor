"""
Dataset Doctor: Data Leakage Plain-English Explanations & Badge Formatters (Phase 11).
"""
from typing import Any, Optional
from doctor.base import Issue


def explain_leakage_issue(issue: Issue) -> str:
    """
    Generates a clear plain-English explanation of why the detected feature is a data leak.
    """
    ev = issue.evidence or {}
    col = issue.column or "column"
    target = ev.get("target_column", "target")
    subtype = ev.get("subtype", "leakage")
    corr = ev.get("correlation")

    corr_text = f" (correlation: {corr:.3f})" if corr is not None else ""

    if issue.certainty == "possible" and corr is not None and subtype != "nonlinear_proxy":
        return (
            f"Feature {col!r} is associated with {target!r}{corr_text}. "
            "Check its source and timestamp. Exclude it if it depends on the outcome "
            "or becomes available after prediction time."
        )

    if subtype == "target_copy":
        return (
            f"**Critical Target Leak in '{col}':**\n"
            f"This column exactly matches target '{target}' in the observed rows. "
            "Exclude it from training unless its independent source and prediction-time availability are verified."
        )
    elif subtype == "target_inverted":
        return (
            f"**Inverted Target Leak in '{col}':**\n"
            f"This column is an exact inverted clone (1 - target) of '{target}'. "
            f"Models will trivially memorize the flipped labels, giving the dangerous illusion of predictive power.\n\n"
            f"**Remediation:** Drop '{col}' from the feature set immediately."
        )
    elif subtype in ("target_scaled", "perfect_predictor"):
        return (
            f"**Near-Perfect Predictor / Post-Event Leak in '{col}'{corr_text}:**\n"
            f"Features that correlate above 0.95 with the target outcome are almost always populated "
            f"AFTER the target event occurs (e.g. payout amount after a claim is approved, or hospital discharge notes). "
            f"In production, this field is not yet known at decision time.\n\n"
            f"**Remediation:** Drop '{col}' unless you have mathematical proof that it is strictly known before the event."
        )
    elif subtype == "index_leak":
        return (
            f"**Row Sequence / Index Leak in '{col}'{corr_text}:**\n"
            f"This feature reflects dataset sorting order that leaks the target outcome. "
            f"A tree model will simply split on row position rather than learning genuine causal patterns.\n\n"
            f"**Remediation:** Drop '{col}' or shuffle the dataset order before partitioning."
        )
    elif subtype == "nonlinear_proxy":
        nmi = ev.get("nmi")
        cv_s = ev.get("cv_score")
        metric_parts = []
        if nmi is not None:
            metric_parts.append(f"Normalized Mutual Information: {nmi:.2f}")
        if cv_s is not None:
            metric_parts.append(f"3-fold CV score: {cv_s:.3f}")
        metrics_str = f" ({', '.join(metric_parts)})" if metric_parts else corr_text
        return (
            f"**Non-Linear Target Proxy in '{col}'{metrics_str}:**\n"
            f"Linear correlation alone missed this relationship, but non-linear mutual information and single-feature "
            f"decision tree probes show '{col}' strongly predicts '{target}' on its own. "
            f"Check the source of '{col}' and whether it is available at prediction time."
        )
    elif subtype == "categorical_proxy":
        u_val = ev.get("theils_u")
        cv_s = ev.get("cv_score")
        if u_val is not None and cv_s is not None:
            metrics = f" (Theil's U: {u_val:.2f}, CV balanced accuracy: {cv_s:.1%})"
        else:
            metrics = f" (CV R²: {cv_s:.3f})" if cv_s is not None else ""
        return (
            f"**Categorical Target Proxy in '{col}'{metrics}:**\n"
            f"Category values in '{col}' predict '{target}' in this sample. "
            "Check the feature source and whether the categories are available at prediction time."
        )
    elif subtype == "group_leak_risk":
        n_ent = ev.get("entity_count", "multiple")
        rep = ev.get("repeated_row_share")
        rep_str = f" ({rep:.0%} repeated entity rows across {n_ent} entities)" if rep is not None else ""
        return (
            f"**Entity / Group Overlap Risk in '{col}'{rep_str}:**\n"
            f"The same entity identifier repeats across multiple records. "
            f"Random row-level splitting allows a model to memorize entity baselines rather than generalizing to unseen entities.\n\n"
            f"**Remediation:** Partition train and test splits by group (`GroupShuffleSplit` / `GroupKFold`) on '{col}'."
        )
    elif subtype == "time_order_risk":
        direction = ev.get("direction", "chronological")
        return (
            f"**Temporal Ordering Risk in '{col}' ({direction}):**\n"
            f"This column represents a {direction.replace('_', ' ')} time series. "
            f"Applying random k-fold or random train/test splits lets future records predict past events, "
            f"violating causality and producing misleadingly high validation scores.\n\n"
            f"**Remediation:** Partition the data using a strict chronological time-split."
        )
    else:
        return (
            f"**Suspicious Feature Correlation in '{col}'{corr_text}:**\n"
            f"Examine whether this feature is legitimately available at prediction time."
        )


def format_leakage_badge(item: Any) -> str:
    """
    Renders a Neo-Brutalist HTML badge token for leakage severity.
    Accepts string severity, Issue object, or evidence dictionary.
    """
    if isinstance(item, str):
        severity = item
        subtype = ""
    elif hasattr(item, "severity") and hasattr(item, "evidence"):
        severity = item.severity
        subtype = item.evidence.get("subtype", "")
    elif isinstance(item, dict):
        subtype = item.get("subtype", "")
        severity = (
            "high"
            if subtype in (
                "target_copy",
                "target_scaled",
                "target_inverted",
                "index_leak",
                "perfect_predictor",
                "nonlinear_proxy",
                "categorical_proxy",
            )
            else "medium"
        )
    else:
        severity = "low"
        subtype = ""

    if subtype == "time_order_risk":
        return '<span class="chip medium" style="background:#FEF3C7;color:#92400E;">TIME-SPLIT RISK</span>'
    elif subtype == "group_leak_risk":
        return '<span class="chip medium" style="background:#FEF3C7;color:#92400E;">GROUP-SPLIT RISK</span>'
    elif subtype == "nonlinear_proxy":
        chip_cls = "high" if severity == "high" else "medium"
        return f'<span class="chip {chip_cls}" style="background:#FEE2E2;color:#991B1B;">NON-LINEAR PROXY</span>'
    elif subtype == "categorical_proxy":
        chip_cls = "high" if severity == "high" else "medium"
        return f'<span class="chip {chip_cls}" style="background:#FEE2E2;color:#991B1B;">CATEGORICAL PROXY</span>'
    elif severity == "high":
        return '<span class="chip high" style="background:#FEE2E2;color:#991B1B;">CRITICAL LEAK</span>'
    elif severity == "medium":
        return '<span class="chip medium" style="background:#FEF3C7;color:#92400E;">SUSPICIOUS LEAK</span>'
    return '<span class="chip low" style="background:#EBFBEE;color:#065F46;">LEAK-FREE</span>'
