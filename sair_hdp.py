"""SAIR-HDP metric dictionary, data loading, representation and classifier."""
from __future__ import annotations

import csv
import math
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Union

import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from scipy.io import arff
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler


def normalize(name):
    return re.sub(r"[^a-z0-9]+", "", str(name).lower())


# Separate units and aggregation operators even when names look similar.
# These are name-level correspondences, not externally certified equivalences.
RULES = {
    "loc": ("loc", "total_loc", "loc_total", "countline", "number_of_lines", "numberoflinesofcode"),
    "executable_lines": ("loc_executable", "executable_loc", "loc_code", "loccode", "locode", "countlinecodeexe"),
    "code_lines": ("countlinecode",),
    "blank": ("blank_loc", "loc_blank", "countlineblank", "loblank"),
    "blank_mean": ("avglineblank",),
    "comment": ("comment_loc", "loc_comments", "countlinecomment", "loccomment", "locomment"),
    "comment_mean": ("avglinecomment",),
    "comment_percent": ("percent_comments",),
    "comment_code_ratio": ("ratiocommenttocode",),
    "code_comment": ("code_and_comment_loc", "loc_code_and_comment", "loccodeandcomment"),
    "declaration_lines": ("countlinecodedecl",),
    "statements": ("countstmt",),
    "executable_statements": ("countstmtexe",),
    "declaration_statements": ("countstmtdecl",),
    "branch": ("branch_count", "branchcount"),
    "cyclomatic": ("cyclomatic_complexity", "vg"),
    "cyclomatic_mean": ("avgcyclomatic", "avg_cc"),
    "cyclomatic_max": ("maxcyclomatic", "max_cc"),
    "cyclomatic_sum": ("sumcyclomatic",),
    "cyclomatic_strict_mean": ("avgcyclomaticstrict",),
    "cyclomatic_strict_max": ("maxcyclomaticstrict",),
    "cyclomatic_strict_sum": ("sumcyclomaticstrict",),
    "cyclomatic_modified_mean": ("avgcyclomaticmodified",),
    "cyclomatic_modified_max": ("maxcyclomaticmodified",),
    "cyclomatic_modified_sum": ("sumcyclomaticmodified",),
    "cyclomatic_density": ("cyclomatic_density",),
    "cyclomatic_normalized": ("normalized_cyclomatic_complexity", "normalized_cylomatic_complexity"),
    "essential": ("essential_complexity", "evg"),
    "essential_mean": ("avgessential",),
    "essential_sum": ("sumessential",),
    "essential_density": ("essential_density",),
    "design": ("design_complexity", "ivg"),
    "design_density": ("design_density",),
    "condition": ("condition_count",),
    "condition_modified": ("modified_condition_count",),
    "condition_multiple": ("multiple_condition_count",),
    "decision": ("decision_count",),
    "decision_density": ("decision_density",),
    "call_pairs": ("call_pairs",),
    "parameters": ("parameter_count", "formal_parameters"),
    "halstead_vocab": ("halstead_vocabulary", "n"),
    "unique_operators": ("unique_operators", "num_unique_operators", "uniq_op"),
    "unique_operands": ("unique_operands", "num_unique_operands", "uniq_opnd"),
    "total_operators": ("total_operators", "num_operators", "total_op"),
    "total_operands": ("total_operands", "num_operands", "total_opnd"),
    "halstead_length": ("halstead_length",),
    "halstead_volume": ("halstead_volume", "v"),
    "halstead_level": ("halstead_level", "l"),
    "halstead_difficulty": ("halstead_difficulty", "d"),
    "halstead_effort": ("halstead_effort", "e"),
    "halstead_error": ("halstead_error", "halstead_error_est", "b"),
    "halstead_time": ("halstead_time", "halstead_prog_time", "t"),
    "halstead_content": ("halstead_content", "i"),
    "wmc": ("wmc",), "dit": ("dit", "maxinheritancetree"),
    "noc": ("noc", "countclassderived"), "base_classes": ("countclassbase",),
    "cbo": ("cbo", "countclasscoupled"), "rfc": ("rfc",),
    "lcom": ("lcom",), "lcom3": ("lcom3",),
    "lack_cohesion_percent": ("percentlackofcohesion",),
    "ca": ("ca",), "ce": ("ce",),
    "npm": ("npm", "numberofpublicmethods", "countdeclmethodpublic"),
    "private_methods": ("numberofprivatemethods", "countdeclmethodprivate"),
    "methods": ("numberofmethods", "countdeclmethod"),
    "functions": ("countdeclfunction",),
    "instance_methods": ("countdeclinstancemethod",),
    "class_methods": ("countdeclclassmethod",),
    "attributes": ("numberofattributes",),
    "public_attributes": ("numberofpublicattributes",),
    "private_attributes": ("numberofprivateattributes",),
    "class_variables": ("countdeclclassvariable",),
    "instance_variables": ("countdeclinstancevariable",),
    "dam": ("dam",), "moa": ("moa",), "mfa": ("mfa",),
    "cam": ("cam",), "ic": ("ic",), "cbm": ("cbm",), "amc": ("amc",),
    "fanin": ("fanin",), "fanout": ("fanout",),
    "input_max": ("countinputmax",), "input_mean": ("countinputmean",),
    "input_min": ("countinputmin",), "output_max": ("countoutputmax",),
    "output_mean": ("countoutputmean",), "output_min": ("countoutputmin",),
    "path_max": ("countpathmax",), "path_mean": ("countpathmean",),
    "path_min": ("countpathmin",), "maintenance": ("maintenance_severity",),
    "entropy": ("cvsentropy",), "weighted_entropy": ("cvswentropy",),
    "log_entropy": ("cvslogentropy",), "line_entropy": ("cvslinentropy",),
    "exp_entropy": ("cvsexpentropy",),
}


def build_lookup(rules):
    result = {}
    for anchor, aliases in rules.items():
        for alias in aliases:
            key = normalize(alias)
            if key in result and result[key] != anchor:
                raise ValueError(f"Conflicting metric alias: {alias}")
            result[key] = anchor
    return result


LOOKUP = build_lookup(RULES)
PREFIXES = ("ckoo",)


def metric_anchor(name):
    key = normalize(name)
    if key in LOOKUP:
        return LOOKUP[key]
    # WCHU and LDHH denote historical operators, not static snapshot metrics.
    # Only the static CK/OO extractor prefix preserves this correspondence.
    for prefix in PREFIXES:
        if key.startswith(prefix):
            return LOOKUP.get(key[len(prefix):])
    return None


def software_system(name):
    key = str(name).strip().lower().replace("_", "-")
    aliases = {"eq": "equinox", "jdt": "eclipse-jdt", "pde": "eclipse-pde"}
    return aliases.get(key, re.split(r"-\d", key, maxsplit=1)[0])


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    recall = recall_score(y_true, y_pred, zero_division=0)
    pf = _safe(fp, fp + tn)
    precision = precision_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    specificity = _safe(tn, tn + fp)
    g_mean = float(np.sqrt(max(0.0, recall * specificity)))
    # A single-class evaluation cannot measure discrimination.
    auc = roc_auc_score(y_true, y_prob) if np.unique(y_true).size == 2 else float("nan")
    return {
        "auc": float(auc),
        "g_mean": float(g_mean),
        "recall": float(recall),
        "pd": float(recall),
        "pf": float(pf),
        "precision": float(precision),
        "f1": float(f1),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


def _safe(num: float, den: float) -> float:
    return float(num / den) if den else 0.0


VALID_GROUPS = ("AEEEM", "NASA", "PROMISE", "JIRA", "DVG")

VALID_PROJECTS = {
    "AEEEM": {"EQ", "JDT", "Lucene", "Mylyn", "PDE"},
    "NASA": {"cm1", "mw1", "PC1", "PC3", "PC4", "KC1"},
    "PROMISE": {
        "ant-1.3",
        "camel-1.6",
        "ivy-2.0",
        "jedit-4.1",
        "log4j-1.2",
        "poi-2.0",
        "prop-6",
        "synapse-1.2",
        "tomcat",
        "velocity-1.4",
        "velocity-1.6",
        "xalan-2.4",
        "xerces-1.2",
        "lucene-2.4",
        "poi-3.0",
    },
    "JIRA": {"activemq-5.0.0", "derby-10.5.1.1", "groovy-1_6_BETA_1", "hbase-0.94.0", "hive-0.9.0"},
    "DVG": {
        "activemq-5.1.0",
        "activemq-5.2.0",
        "activemq-5.3.0",
        "camel-1.4.0",
        "groovy-1.6Beta2",
        "jruby-1.1",
        "jruby-1.4.0",
        "lucene-2.3.0",
        "lucene-2.9.0",
    },
}

FORMAL_TARGETS = tuple(
    f"{group}/{name}" for group in VALID_GROUPS for name in sorted(VALID_PROJECTS[group])
)


@dataclass(frozen=True)
class ProjectData:
    group: str
    name: str
    path: Path
    x: np.ndarray
    y: np.ndarray
    feature_names: tuple[str, ...]

    @property
    def key(self) -> str:
        return f"{self.group}/{self.name}"


@dataclass(frozen=True)
class ExperimentSplit:
    labeled_idx: np.ndarray
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray


def discover_projects(dataset_root: Union[str, Path], groups: Iterable[str] = VALID_GROUPS) -> list[dict]:
    root = Path(dataset_root)
    projects: list[dict] = []
    for group in groups:
        if group not in VALID_GROUPS:
            raise ValueError(f"Dataset group is outside the fixed inventory: {group}")
        group_dir = root / group
        if not group_dir.exists():
            continue
        paths = sorted([*group_dir.glob("*.arff"), *group_dir.glob("*.csv")])
        valid_names = VALID_PROJECTS.get(group)
        for path in paths:
            if valid_names is not None and path.stem not in valid_names:
                continue
            projects.append({"group": group, "name": path.stem, "path": str(path.resolve())})
    return projects


def load_project(item: Union[dict, str, Path]) -> ProjectData:
    if isinstance(item, dict):
        path = Path(item["path"])
        group = item.get("group") or path.parent.name
        name = item.get("name") or path.stem
    else:
        path = Path(item)
        group = path.parent.name
        name = path.stem

    df = _load_frame(path)
    label_col = _find_label_column(df)
    y = normalize_labels(df[label_col].to_numpy())
    features = df.drop(columns=_leakage_columns(df, label_col), errors="ignore")
    features = features.loc[:, ~features.columns.duplicated()]
    feature_names = tuple(str(c) for c in features.columns)
    x = _to_float_matrix(features)
    # Preserve missingness until the training-only imputer is fitted.
    x[~np.isfinite(x)] = np.nan
    return ProjectData(group=group, name=name, path=path, x=x, y=y, feature_names=feature_names)


def normalize_labels(values: Iterable) -> np.ndarray:
    labels = []
    for value in values:
        if isinstance(value, bytes):
            value = value.decode("utf-8")
        if isinstance(value, str):
            clean = value.strip().strip("'\"").lower()
            if clean in {"buggy", "defect", "defective", "true", "yes", "y", "1"}:
                labels.append(1)
            elif clean in {"clean", "non-defect", "nondefect", "false", "no", "n", "0"}:
                labels.append(0)
            else:
                try:
                    labels.append(1 if float(clean) > 0 else 0)
                except ValueError as exc:
                    raise ValueError(f"Unrecognized label value: {value!r}") from exc
        else:
            labels.append(1 if float(value) > 0 else 0)
    y = np.asarray(labels, dtype=np.int64)
    if len(np.unique(y)) < 2:
        raise ValueError("Project labels contain only one class after normalization")
    return y


def build_split(
    y: np.ndarray,
    seed: int,
    labeled_ratio: float = 0.2,
    val_ratio_within_labeled: float = 0.3,
) -> ExperimentSplit:
    y = np.asarray(y, dtype=np.int64)
    all_idx = np.arange(len(y))
    # Keep row order: saved indices refer to the exact files in data/manifest.csv.
    labeled_arr, test_arr = train_test_split(
        all_idx,
        train_size=labeled_ratio,
        random_state=seed,
        stratify=y,
    )
    train_arr, val_arr = train_test_split(
        labeled_arr,
        test_size=val_ratio_within_labeled,
        random_state=seed + 17,
        stratify=y[labeled_arr],
    )
    return ExperimentSplit(labeled_arr, train_arr, val_arr, test_arr)


def candidate_sources(projects: list[ProjectData], target: ProjectData, cross_group_only: bool = True) -> list[ProjectData]:
    out = []
    for project in projects:
        if project.key == target.key:
            continue
        if cross_group_only and project.group == target.group:
            continue
        out.append(project)
    return out


def light_balance(
    x: np.ndarray,
    y: np.ndarray,
    ratio: Optional[Union[float, str]],
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if ratio is None or ratio == "none":
        return x, y
    ratio = float(ratio)
    if ratio <= 0:
        return x, y

    y = np.asarray(y, dtype=np.int64)
    counts = np.bincount(y, minlength=2)
    if counts.min() == 0:
        return x, y
    minority = int(np.argmin(counts))
    majority = int(np.argmax(counts))
    desired_minority = int(round(counts[majority] * ratio))
    if desired_minority <= counts[minority]:
        return x, y

    sampler = RandomOverSampler(
        sampling_strategy={minority: desired_minority},
        random_state=seed,
    )
    return sampler.fit_resample(x, y)


def _load_frame(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
        if df.empty:
            raise ValueError(f"No data rows found in {path}")
        return df
    if path.suffix.lower() == ".arff":
        return _load_arff_frame(path)
    raise ValueError(f"Unsupported dataset format: {path}")


def _load_arff_frame(path: Path) -> pd.DataFrame:
    data, _ = arff.loadarff(path)
    df = pd.DataFrame(data)
    if df.empty:
        raise ValueError(f"No data rows found in {path}")
    return df


def _find_label_column(df: pd.DataFrame) -> str:
    candidates = {"realbugcount", "defects", "bug", "buggy", "defective", "class", "label"}
    for col in df.columns:
        if str(col).strip().lower() in candidates:
            return col
    return df.columns[-1]


def _leakage_columns(df: pd.DataFrame, label_col: str) -> list[str]:
    leak_names = {
        str(label_col).strip().lower(),
        "realbugcount",
        "label",
        "defective",
        "bug",
        "buggy",
        "defects",
        "filename",
        "file",
        "v_num",
        "version",
        "name",
        "id",
    }
    import re
    out = []
    for col in df.columns:
        name = str(col).strip().lower()
        base = re.sub(r"\.\d+$", "", name)
        compact = re.sub(r"[^a-z0-9]", "", base)
        historical_bug_count = compact.startswith("numberof") and "bugsfounduntil" in compact
        if base in leak_names or historical_bug_count:
            out.append(col)
    return out


def _to_float_matrix(features: pd.DataFrame) -> np.ndarray:
    converted = pd.DataFrame(index=features.index)
    for col in features.columns:
        series = features[col]
        if series.dtype == object:
            series = series.map(lambda v: v.decode("utf-8") if isinstance(v, bytes) else v)
        numeric = pd.to_numeric(series, errors="coerce")
        if numeric.isna().all() and series.notna().any():
            raise ValueError(f"Non-numeric predictor requires an explicit schema: {col}")
        converted[col] = numeric.astype(float)
    return converted.to_numpy(dtype=np.float64)


warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

METHOD_NAME = "SAIR-HDP"
METRICS = ("auc", "g_mean", "recall", "pf", "precision", "f1")
COUNT_METRICS = ("tp", "tn", "fp", "fn")




@dataclass(frozen=True)
class SAIRConfig:
    method_name: str = METHOD_NAME
    anchor_count: int = 20
    source_relevance_weight: float = 0.75
    target_relevance_weight: float = 0.25
    coverage_weight: float = 0.10
    max_sources: int = 10
    min_common_anchors: int = 4
    labeled_ratio: float = 0.2
    val_ratio_within_labeled: float = 0.3
    source_sampling_ratio: Union[float, str] = "none"
    source_weight_power: float = 1.5
    source_global_weight: float = 0.40
    top_k: Union[int, str] = "all"
    target_weight: float = 6.0
    class_weight_power: float = 0.0
    use_target_domain_profile: bool = True
    use_rank_view: bool = True
    view_mode: str = "raw_z_rank"
    cross_group_only: bool = False
    threshold_metric: str = "oob_laplace"
    threshold_scale: float = 0.90
    directional_anchors: bool = True
    min_direction_strength: float = 0.05
    anchor_direction_power: float = 1.0
    min_samples_leaf: int = 4
    semantic_mode: str = "anchor"
    use_defect_anchor_selection: bool = True
    anchor_selection_mode: str = "defect_relevance"
    use_source_reliability: bool = True
    source_pool_mode: str = "ranked_topk"
    classifier_type: str = "extra_trees"
    classifier_training: str = "joint"
    logistic_c: float = 1.0
    seed: int = 42
    exclude_same_system: bool = False


def default_config(seed: int = 42) -> SAIRConfig:
    return SAIRConfig(seed=seed)


def run_sair_hdp(projects: list[ProjectData], target: ProjectData, cfg: SAIRConfig,
                 validation_only: bool = False, split=None, prediction_sink=None) -> tuple[dict, list[dict], list[dict]]:
    split = split or build_split(
        target.y,
        cfg.seed,
        labeled_ratio=cfg.labeled_ratio,
        val_ratio_within_labeled=cfg.val_ratio_within_labeled,
    )
    # Same-system exclusion also covers releases stored under another dataset group.
    target_map = canonical_feature_map(target, cfg.semantic_mode)
    sources = candidate_sources(projects, target, cfg.cross_group_only)
    if cfg.exclude_same_system:
        sources = [source for source in sources if software_system(source.name) != software_system(target.name)]
    candidates = rank_sources_for_target(sources, target, split.train_idx)

    source_items = []
    for source in candidates:
        if normalize_release_id(source.name) == normalize_release_id(target.name):
            continue
        source_map = canonical_feature_map(source, cfg.semantic_mode)
        common = sorted(set(source_map) & set(target_map))
        if len(common) >= cfg.min_common_anchors:
            source_items.append((source, common, source_map))
        if cfg.source_pool_mode != "all" and len(source_items) >= cfg.max_sources:
            break
    if not source_items:
        raise ValueError(f"No usable source project for {target.key}")

    all_anchors = sorted(set(target_map).union(*[set(common) for _, common, _ in source_items]))
    xt_all = canonical_matrix_filled(target, target_map, all_anchors)

    reliability_inputs = []
    source_raw_all = []
    for source, _common, source_map in source_items:
        xs_all = canonical_matrix_filled(source, source_map, all_anchors)
        source_raw_all.append(xs_all)
        xs_gap, xt_gap = fill_pair(xs_all, xt_all[split.train_idx])
        reliability_inputs.append(
            {
                "val_score": 0.5,
                "distribution_gap": distribution_gap(xs_gap, xt_gap),
                "stability": 0.5,
            }
        )

    if cfg.use_source_reliability:
        source_weights = transferability_weights(reliability_inputs, 0.0, 1.0, 0.0, cfg.top_k)
        source_weights = np.power(source_weights + 1e-8, cfg.source_weight_power)
        source_weights = source_weights / source_weights.sum()
        source_weights = refine_source_weights_by_semantics(
            source_weights,
            source_items,
            source_raw_all,
            all_anchors,
            xt_all,
            target.y,
            split.train_idx,
            cfg,
        )
    else:
        source_weights = np.full(len(source_items), 1.0 / len(source_items), dtype=np.float64)

    anchor_scores = score_anchors(
        all_anchors,
        source_items,
        source_raw_all,
        source_weights,
        xt_all,
        target.y,
        split,
        cfg,
    )
    if cfg.use_defect_anchor_selection:
        selected_anchors = [name for name, _score in anchor_scores[: min(cfg.anchor_count, len(anchor_scores))]]
    else:
        if cfg.anchor_selection_mode == "coverage_only":
            coverage_scores = anchor_coverage_scores(all_anchors, source_items, source_weights)
            selected_anchors = [
                name for name, _score in sorted(
                    zip(all_anchors, coverage_scores),
                    key=lambda item: item[1],
                    reverse=True,
                )[: min(cfg.anchor_count, len(all_anchors))]
            ]
        else:
            selected_anchors = list(all_anchors)
    if len(selected_anchors) < cfg.min_common_anchors:
        selected_anchors = all_anchors

    xt_raw = canonical_matrix_filled(target, target_map, selected_anchors)
    # The full target feature matrix is available, including unlabeled test rows.
    # Only features enter this transductive profile.
    profile_rows = xt_raw if cfg.use_target_domain_profile else xt_raw[split.labeled_idx]
    target_profile = fit_domain_profile(profile_rows)
    xt_view = make_view(xt_raw, target_profile, cfg.use_rank_view, cfg.view_mode)

    x_parts, y_parts, w_parts = [], [], []
    source_rows = []
    for idx, (source, _common, source_map) in enumerate(source_items):
        xs_raw = canonical_matrix_filled(source, source_map, selected_anchors)
        xs_view = make_view(xs_raw, fit_domain_profile(xs_raw), cfg.use_rank_view, cfg.view_mode)
        xb, yb = light_balance(xs_view, source.y, cfg.source_sampling_ratio, cfg.seed + 1009 * idx)
        x_parts.append(xb)
        y_parts.append(yb)
        w_parts.append(np.full(len(yb), source_weights[idx], dtype=np.float64))
        source_rows.append(
            {
                "method": cfg.method_name,
                "target": target.key,
                "seed": cfg.seed,
                "source": source.key,
                "source_group": source.group,
                "weight": float(source_weights[idx]),
                "n_source_samples": int(len(source.y)),
                "distribution_gap": float(reliability_inputs[idx]["distribution_gap"]),
            }
        )

    x_source = np.vstack(x_parts)
    y_source = np.concatenate(y_parts).astype(np.int64)
    w_source = np.concatenate(w_parts) * cfg.source_global_weight
    # Source weights are per observation. They do not equalize total project mass.
    head_idx = split.train_idx if validation_only else split.labeled_idx
    evaluate_idx = split.val_idx if validation_only else split.test_idx
    x_target = xt_view[head_idx]
    y_target = target.y[head_idx].astype(np.int64)

    if cfg.classifier_training not in {"joint", "target_only", "source_only"}:
        raise ValueError(f"Unknown classifier_training: {cfg.classifier_training}")
    if cfg.classifier_training == "target_only":
        # Retain source-derived representation evidence, remove head samples only.
        x_source, y_source, w_source = x_source[:0], y_source[:0], w_source[:0]

    x_train = np.vstack([x_source, x_target])
    y_train = np.concatenate([y_source, y_target])
    target_weight = np.full(len(y_target), cfg.target_weight, dtype=np.float64)
    sample_weight = np.concatenate([w_source, target_weight])
    if cfg.classifier_training == "source_only":
        x_train, y_train = x_source, y_source
        sample_weight = w_source
    sample_weight = apply_class_weights(sample_weight, y_train, cfg.class_weight_power)

    classifier = make_classifier(cfg)
    classifier.fit(x_train, y_train, classifier__sample_weight=sample_weight)

    test_prob = positive_probability(classifier, xt_view[evaluate_idx])
    if validation_only:
        # Validation selection never computes a test prediction or metric.
        target_oob = positive_probability(classifier, x_target)
    elif cfg.classifier_training == "source_only":
        target_oob = positive_probability(classifier, x_target)
    elif cfg.classifier_type == "logistic":
        target_oob = crossfit_logistic_target(x_source, y_source, w_source, x_target, y_target, cfg)
    else:
        head = classifier.named_steps["classifier"]
        if len(head.classes_) == 1:
            target_oob = np.full(len(y_target), float(head.classes_[0]))
        else:
            oob_prob = head.oob_decision_function_[:, list(head.classes_).index(1)].astype(np.float64)
            target_oob = np.nan_to_num(oob_prob[len(y_source) :], nan=0.5)
    threshold = float(np.clip(cfg.threshold_scale * select_threshold(y_target, target_oob, cfg.threshold_metric), 0.0, 1.0))

    val_metrics = compute_metrics(y_target, (target_oob >= threshold).astype(np.int64), target_oob)
    test_metrics = compute_metrics(target.y[evaluate_idx], (test_prob >= threshold).astype(np.int64), test_prob)
    if prediction_sink is not None:
        prediction_sink.extend({"index": int(index), "probability": float(prob),
                                "prediction": int(prob >= threshold), "label": int(target.y[index])}
                               for index, prob in zip(evaluate_idx, test_prob))

    row = {
        "method": cfg.method_name,
        "target": target.key,
        "group": target.group,
        "seed": cfg.seed,
        "threshold": float(threshold),
        "n_sources": int(len(source_items)),
        "n_anchors": int(len(selected_anchors)),
        "n_source_classifier_samples": int(len(y_source)),
        "n_target_classifier_samples": int(len(y_target) if cfg.classifier_training != "source_only" else 0),
        "n_evaluation_samples": int(len(evaluate_idx)),
    }
    row.update({metric: test_metrics[metric] for metric in METRICS})
    row.update({metric: test_metrics[metric] for metric in COUNT_METRICS})
    row.update({f"val_{metric}": val_metrics[metric] for metric in METRICS})

    selected = set(selected_anchors)
    anchor_rows = []
    for rank, (anchor, score) in enumerate(anchor_scores, start=1):
        anchor_rows.append(
            {
                "method": cfg.method_name,
                "target": target.key,
                "seed": cfg.seed,
                "anchor": anchor,
                "rank": int(rank),
                "score": float(score),
                "selected": bool(anchor in selected),
            }
        )
    return row, source_rows, anchor_rows


def make_classifier(cfg: SAIRConfig):
    if cfg.classifier_type == "logistic":
        model = LogisticRegression(C=cfg.logistic_c, solver="liblinear", max_iter=5000, random_state=cfg.seed)
    elif cfg.classifier_type == "random_forest":
        model = RandomForestClassifier(
            n_estimators=500,
            max_features="sqrt",
            min_samples_leaf=cfg.min_samples_leaf,
            bootstrap=True,
            oob_score=True,
            class_weight=None,
            n_jobs=-1,
            random_state=cfg.seed,
        )
    else:
        model = ExtraTreesClassifier(
            n_estimators=1 if cfg.classifier_type == "single_extra_tree" else 500,
            max_features="sqrt",
            min_samples_leaf=cfg.min_samples_leaf,
            bootstrap=True,
            oob_score=True,
            class_weight=None,
            n_jobs=-1,
            random_state=cfg.seed,
        )
    return Pipeline(
        [
            ("simpleimputer", SimpleImputer(strategy="median")),
            ("robustscaler", RobustScaler()),
            ("classifier", model),
        ]
    )


def positive_probability(classifier, x):
    classes = list(classifier.classes_)
    if 1 not in classes:
        return np.zeros(len(x), dtype=np.float64)
    return classifier.predict_proba(x)[:, classes.index(1)].astype(np.float64)


def crossfit_logistic_target(x_source, y_source, w_source, x_target, y_target, cfg):
    """Hold out target head rows for calibration; keep the transfer map fixed."""
    counts = np.bincount(y_target, minlength=2)
    if counts.min() < 2:
        return np.full(len(y_target), 0.5, dtype=np.float64)
    folds = StratifiedKFold(n_splits=int(min(5, counts.min())), shuffle=True, random_state=cfg.seed)
    probability = np.empty(len(y_target), dtype=np.float64)
    for train, held in folds.split(x_target, y_target):
        x = np.vstack([x_source, x_target[train]])
        y = np.concatenate([y_source, y_target[train]])
        w = apply_class_weights(np.r_[w_source, np.full(len(train), cfg.target_weight)], y, cfg.class_weight_power)
        estimator = make_classifier(cfg)
        estimator.fit(x, y, classifier__sample_weight=w)
        probability[held] = estimator.predict_proba(x_target[held])[:, 1]
    return probability


def apply_class_weights(sample_weight: np.ndarray, labels: np.ndarray, power: float) -> np.ndarray:
    labels = np.asarray(labels, dtype=np.int64)
    if power <= 0:
        weighted = np.asarray(sample_weight, dtype=np.float64)
        return weighted / max(float(np.mean(weighted)), 1e-12)
    counts = np.bincount(labels, minlength=2).astype(np.float64)
    class_weights = np.asarray(
        [
            0.5 * counts.sum() / max(counts[0], 1.0),
            0.5 * counts.sum() / max(counts[1], 1.0),
        ],
        dtype=np.float64,
    )
    class_weights = np.power(class_weights, power)
    weighted = np.asarray(sample_weight, dtype=np.float64) * class_weights[labels]
    return weighted / max(float(np.mean(weighted)), 1e-12)


def anchor_coverage_scores(
    anchor_names: list[str],
    source_items: list[tuple[ProjectData, list[str], dict[str, list[int]]]],
    source_weights: np.ndarray,
) -> np.ndarray:
    """Score anchors only by cross-source availability for a controlled ablation."""
    coverage = np.zeros(len(anchor_names), dtype=np.float64)
    for idx, anchor in enumerate(anchor_names):
        for source_idx, (_source, _common, source_map) in enumerate(source_items):
            if anchor in source_map:
                coverage[idx] += float(source_weights[source_idx])
    return coverage


def score_anchors(
    anchor_names: list[str],
    source_items: list[tuple[ProjectData, list[str], dict[str, list[int]]]],
    source_raw_all: list[np.ndarray],
    source_weights: np.ndarray,
    xt_all: np.ndarray,
    yt: np.ndarray,
    split,
    cfg: SAIRConfig,
) -> list[tuple[str, float]]:
    target_scores = [
        signed_univariate_strength(xt_all[split.train_idx, col], yt[split.train_idx])
        for col in range(len(anchor_names))
    ]
    source_scores, coverage_scores = [], []
    for col, anchor in enumerate(anchor_names):
        target_value = target_scores[col]
        target_abs = abs(target_value)
        target_dir = 1.0 if target_value >= 0 else -1.0
        weighted = 0.0
        coverage = 0.0
        for idx, (source, _common, source_map) in enumerate(source_items):
            if anchor in source_map:
                source_value = signed_univariate_strength(source_raw_all[idx][:, col], source.y)
                if cfg.directional_anchors and target_abs >= cfg.min_direction_strength:
                    contribution = max(0.0, target_dir * source_value)
                else:
                    contribution = abs(source_value)
                weighted += source_weights[idx] * contribution
                coverage += source_weights[idx]
        source_scores.append(weighted)
        coverage_scores.append(coverage)

    total = (
        cfg.source_relevance_weight * np.asarray(source_scores)
        + cfg.target_relevance_weight * np.abs(np.asarray(target_scores))
        + cfg.coverage_weight * np.asarray(coverage_scores)
    )
    return sorted(zip(anchor_names, total), key=lambda item: item[1], reverse=True)


def refine_source_weights_by_semantics(
    weights: np.ndarray,
    source_items: list[tuple[ProjectData, list[str], dict[str, list[int]]]],
    source_raw_all: list[np.ndarray],
    anchor_names: list[str],
    xt_all: np.ndarray,
    yt: np.ndarray,
    target_train_idx: np.ndarray,
    cfg: SAIRConfig,
) -> np.ndarray:
    refined = np.asarray(weights, dtype=np.float64).copy()
    if cfg.anchor_direction_power > 0:
        target_strength = np.asarray(
            [signed_univariate_strength(xt_all[target_train_idx, col], yt[target_train_idx]) for col in range(len(anchor_names))],
            dtype=np.float64,
        )
        direction_scores = []
        for idx, (source, _common, source_map) in enumerate(source_items):
            source_strength = np.asarray(
                [
                    signed_univariate_strength(source_raw_all[idx][:, col], source.y) if anchor in source_map else 0.0
                    for col, anchor in enumerate(anchor_names)
                ],
                dtype=np.float64,
            )
            direction_scores.append(anchor_direction_agreement(target_strength, source_strength))
        refined *= np.power(np.asarray(direction_scores, dtype=np.float64) + 1e-8, cfg.anchor_direction_power)
    if not np.isfinite(refined).all() or refined.sum() <= 0:
        refined = np.ones_like(refined)
    return refined / refined.sum()


def anchor_direction_agreement(target_strength: np.ndarray, source_strength: np.ndarray) -> float:
    mask = (np.abs(target_strength) >= 0.03) & (np.abs(source_strength) >= 0.03)
    if int(np.sum(mask)) < 2:
        return 0.50
    aligned = target_strength[mask] * source_strength[mask]
    weights = np.sqrt(np.abs(target_strength[mask] * source_strength[mask]))
    score = float(np.sum(weights * (aligned > 0)) / (np.sum(weights) + 1e-12))
    return float(np.clip(0.10 + 0.90 * score, 0.10, 1.00))


def univariate_strength(values: np.ndarray, labels: np.ndarray) -> float:
    return abs(signed_univariate_strength(values, labels))


def signed_univariate_strength(values: np.ndarray, labels: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    mask = np.isfinite(values)
    if mask.sum() < 6 or len(np.unique(labels[mask])) < 2:
        return 0.0
    try:
        auc = roc_auc_score(labels[mask], values[mask])
    except ValueError:
        return 0.0
    return float((auc - 0.5) * 2.0)


def fit_domain_profile(x: np.ndarray) -> dict[str, object]:
    x = np.asarray(x, dtype=np.float64)
    med = np.zeros(x.shape[1], dtype=np.float64)
    q25 = np.zeros(x.shape[1], dtype=np.float64)
    q75 = np.ones(x.shape[1], dtype=np.float64)
    sorted_cols = []
    for col in range(x.shape[1]):
        finite = x[np.isfinite(x[:, col]), col]
        if len(finite) == 0:
            sorted_cols.append(np.asarray([], dtype=np.float64))
        else:
            med[col] = float(np.median(finite))
            q25[col] = float(np.percentile(finite, 25))
            q75[col] = float(np.percentile(finite, 75))
            sorted_cols.append(np.sort(finite.astype(np.float64)))
    scale = q75 - q25
    scale[~np.isfinite(scale) | (scale < 1e-6)] = 1.0
    return {"median": med, "scale": scale, "sorted": sorted_cols}


def make_view(
    x: np.ndarray,
    profile: dict[str, object],
    use_rank_view: bool = True,
    view_mode: str = "raw_z_rank",
) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    z = (x - profile["median"]) / profile["scale"]
    mode = str(view_mode).lower()
    parts = []
    if mode in {"raw", "raw_z", "raw_rank", "raw_z_rank"}:
        parts.append(x)
    if mode in {"z", "raw_z", "z_rank", "raw_z_rank"}:
        parts.append(z)
    if use_rank_view and mode in {"rank", "raw_rank", "z_rank", "raw_z_rank"}:
        parts.append(percentile_rank(x, profile["sorted"]))
    if not parts:
        parts = [x]
    return np.hstack(parts).astype(np.float64)


def percentile_rank(x: np.ndarray, sorted_cols: list[np.ndarray]) -> np.ndarray:
    # Right-sided insertion gives tied values their upper empirical percentile.
    out = np.full_like(x, np.nan, dtype=np.float64)
    for col, reference in enumerate(sorted_cols):
        finite = np.isfinite(x[:, col])
        if len(reference) == 0:
            out[:, col] = 0.5
        else:
            out[finite, col] = np.searchsorted(reference, x[finite, col], side="right") / max(1, len(reference))
            out[~finite, col] = 0.5
    return out


def canonical_feature_map(project: ProjectData, semantic_mode: str = "anchor") -> dict[str, list[int]]:
    out = {}
    for idx, name in enumerate(project.feature_names):
        canon = canonical_name(name) if semantic_mode == "anchor" else exact_metric_name(name)
        if canon:
            out.setdefault(canon, []).append(idx)
    return out


def canonical_name(name: str) -> Optional[str]:
    return metric_anchor(name)


def exact_metric_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name).lower())


def normalize_release_id(name: str) -> str:
    return str(name).strip().lower().replace("_", "-")


def canonical_matrix_filled(project: ProjectData, fmap: dict[str, list[int]], anchors: list[str]) -> np.ndarray:
    cols = []
    for name in anchors:
        if name in fmap:
            values = project.x[:, fmap[name]]
            cols.append(np.nanmean(values, axis=1))
        else:
            cols.append(np.full(len(project.y), np.nan))
    return np.vstack(cols).T.astype(np.float64)


def fill_pair(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    both = np.vstack([a, b]).astype(np.float64)
    med = np.nanmedian(both, axis=0)
    med[~np.isfinite(med)] = 0.0
    inds = np.where(~np.isfinite(both))
    both[inds] = med[inds[1]]
    return both[: len(a)], both[len(a) :]


def distribution_gap(xs: np.ndarray, xt: np.ndarray) -> float:
    scaler = StandardScaler()
    both = scaler.fit_transform(np.vstack([xs, xt]))
    a = both[: len(xs)]
    b = both[len(xs) :]
    return float(np.linalg.norm(a.mean(axis=0) - b.mean(axis=0)))


def rank_sources_for_target(sources: list[ProjectData], target: ProjectData, train_idx: np.ndarray) -> list[ProjectData]:
    target_prior = float(np.mean(target.y[train_idx]))
    max_size = max([len(s.y) for s in sources] + [1])

    def score(source: ProjectData) -> float:
        prior_gap = abs(float(np.mean(source.y)) - target_prior)
        size_bonus = np.log1p(len(source.y)) / np.log1p(max_size)
        balance = 1.0 - abs(float(np.mean(source.y)) - 0.5) * 2.0
        return prior_gap - 0.15 * size_bonus - 0.10 * balance

    return sorted(sources, key=score)


def transferability_weights(
    branches: list[dict],
    validation_weight: float,
    distribution_weight: float,
    stability_weight: float,
    top_k: Union[int, str],
) -> np.ndarray:
    val = np.asarray([b["val_score"] for b in branches], dtype=np.float64)
    gaps = np.asarray([b["distribution_gap"] for b in branches], dtype=np.float64)
    stability = np.asarray([b["stability"] for b in branches], dtype=np.float64)
    raw = validation_weight * minmax(val) + distribution_weight * (1.0 - minmax(gaps)) + stability_weight * minmax(stability)
    if np.all(raw <= 1e-12):
        raw = np.ones_like(raw)
    selected = select_top_k(raw, top_k)
    weights = np.zeros_like(raw)
    weights[selected] = raw[selected]
    if weights.sum() <= 0:
        weights[selected] = 1.0
    return weights / weights.sum()


def minmax(values: np.ndarray) -> np.ndarray:
    lo = float(np.min(values))
    hi = float(np.max(values))
    if hi - lo < 1e-12:
        return np.ones_like(values)
    return (values - lo) / (hi - lo)


def select_top_k(scores: np.ndarray, top_k: Union[int, str]) -> np.ndarray:
    if top_k == "all":
        return np.arange(len(scores))
    k = min(int(top_k), len(scores))
    return np.argsort(scores)[-k:]


def select_threshold(y_true: np.ndarray, prob: np.ndarray, metric: str = "balanced") -> float:
    # The pipeline supplies held-fold scores here. The name is retained for
    # compatibility with the recorded configuration. No test scores set the cutoff.
    if metric == "oob_laplace":
        rate = (float(np.sum(y_true)) + 1.0) / (len(y_true) + 2.0)
        return quantile_for_rate(prob, rate)
    best_threshold = 0.5
    best_score = -math.inf
    for threshold in np.linspace(0.05, 0.95, 91):
        pred = (prob >= threshold).astype(np.int64)
        scores = compute_metrics(y_true, pred, prob)
        score = selection_score(scores, metric)
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    return best_threshold


def quantile_for_rate(prob: np.ndarray, rate: float) -> float:
    prob = np.asarray(prob, dtype=np.float64)
    if len(prob) == 0:
        return 0.5
    rate = float(np.clip(rate, 1.0 / (len(prob) + 1.0), 1.0 - 1.0 / (len(prob) + 1.0)))
    return float(np.quantile(prob, 1.0 - rate))


def selection_score(scores: dict, metric: str) -> float:
    key = metric.lower()
    if key == "balanced":
        return float(0.5 * scores.get("f1", 0.0) + 0.5 * scores.get("g_mean", 0.0))
    return float(scores.get(key, 0.0))



def append_csv(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    if exists:
        with path.open(encoding="utf-8", newline="") as handle:
            columns = next(csv.reader(handle))
        if columns != list(row):
            raise ValueError(f"CSV schema changed for {path}; use a new output directory or --overwrite")
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)
