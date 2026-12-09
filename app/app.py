"""Web Demo Streamlit - Topic 05: CIC-MalMem-2022 Forensic Memory Analysis.

Tệp app tự chứa đầy đủ (Self-Contained) cho TV5 bàn giao nhóm trưởng:
- Hỗ trợ toàn diện 4 mô hình theo model/configs/inference.json:
  + Task A (Binary Triage): 02_binary_lightgbm (Mặc định, tau=0.95), 01_binary_random_forest (tau=0.95)
  + Task B (Multiclass Threat Family): 04_multiclass_lightgbm (Mặc định, tau=0.80), 03_multiclass_random_forest (tau=0.70)
- Tự động dò tìm thư mục gốc dự án (hoạt động tốt dù đặt ở root hay trong thư mục app/)
- Xác thực hợp đồng dữ liệu nghiêm ngặt (55 features, bắt lỗi rỗng, trùng cột header, thiếu/dư cột, phi số, vô cực, tự động loại bỏ cột nhãn Class/Category/multiclass nếu nạp file thô)
- Suy luận xác suất, so sánh p_max >= tau trước khi làm tròn số, cơ chế từ chối Uncertain
- Giải thích cục bộ Local Top-3:
  + LightGBM: pred_contrib, đảo dấu Benign cho Binary, trích xuất khối cho Multiclass, kiểm chứng sai số khớp raw margin (|Δ| < 1e-4)
  + Random Forest: thông báo trạng thái chưa hỗ trợ theo đúng đặc tả bàn giao
- Giao diện High-Tech White SOC Cyberpunk với font Chakra Petch & JetBrains Mono hỗ trợ tiếng Việt.
"""
import collections
import csv
import io
import json
import os
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Bỏ qua các cảnh báo minor scikit-learn unpickle
warnings.filterwarnings("ignore", category=UserWarning)
try:
    from sklearn.exceptions import InconsistentVersionWarning
    warnings.filterwarnings("ignore", category=InconsistentVersionWarning)
except ImportError:
    pass


# =============================================================================
# 1. HỆ THỐNG XÁC ĐỊNH PROJECT ROOT & IMPORT TƯƠNG THÍCH
# =============================================================================
def get_project_root() -> Path:
    """Tìm thư mục gốc của dự án (nơi chứa model/configs/inference.json)."""
    curr = Path(__file__).resolve().parent
    for p in [curr] + list(curr.parents):
        if (p / "model" / "configs" / "inference.json").exists():
            return p
    return curr

ROOT_DIR = get_project_root()
# Thêm ROOT_DIR và preprocessing_data vào sys.path để unpickler nhận diện module
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
prep_dir = ROOT_DIR / "preprocessing_data"
if prep_dir.exists() and str(prep_dir) not in sys.path:
    sys.path.insert(0, str(prep_dir))

# Import preprocessing (nếu có) để hỗ trợ unpickle pipeline
try:
    import preprocessing  # noqa: F401
except ImportError:
    pass


# =============================================================================
# 2. MODULE TRIAGE & NẠP MODEL
# =============================================================================
def load_inference_config(config_path: Union[str, Path] = "model/configs/inference.json") -> Dict[str, Any]:
    """Đọc file cấu hình inference.json."""
    p = Path(config_path)
    if not p.is_absolute():
        p = ROOT_DIR / p
    if not p.exists():
        raise FileNotFoundError(f"Không tìm thấy file cấu hình: {p}")
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def load_model_report(report_path: Union[str, Path] = "model/reports/model_report.json") -> Dict[str, Any]:
    """Đọc file báo cáo chuẩn hóa model_report.json."""
    p = Path(report_path)
    if not p.is_absolute():
        p = ROOT_DIR / p
    if not p.exists():
        return {}
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def load_pipeline_for_model(model_id: str, config: Optional[Dict[str, Any]] = None) -> Tuple[Any, Dict[str, Any]]:
    """Nạp fitted pipeline và thông số của model_id."""
    if config is None:
        config = load_inference_config()

    models_cfg = config.get("models", {})
    if model_id not in models_cfg:
        raise ValueError(f"Model ID '{model_id}' không tồn tại trong cấu hình inference.json.")

    model_info = dict(models_cfg[model_id])
    model_info["model_id"] = model_id
    artifact_path = ROOT_DIR / model_info["artifact"]

    if not artifact_path.exists():
        raise FileNotFoundError(f"Không tìm thấy artifact tại: {artifact_path}")

    pipeline = joblib.load(artifact_path)
    return pipeline, model_info


def validate_csv_input(
    input_source: Union[bytes, str, Path, io.StringIO, io.BytesIO, Any],
    expected_features: List[str],
    auto_drop_labels: bool = True
) -> pd.DataFrame:
    """Xác thực và chuẩn hóa CSV theo đúng 55 features của model."""
    if isinstance(input_source, (str, Path)):
        p = Path(input_source)
        if p.exists() and p.is_file():
            text = p.read_text(encoding="utf-8", errors="replace")
        else:
            text = str(input_source)
    elif isinstance(input_source, bytes):
        text = input_source.decode("utf-8", errors="replace")
    elif hasattr(input_source, "read"):
        content = input_source.read()
        text = content.decode("utf-8", errors="replace") if isinstance(content, bytes) else str(content)
    elif isinstance(input_source, pd.DataFrame):
        return _validate_dataframe(input_source, expected_features, auto_drop_labels=auto_drop_labels)
    else:
        raise ValueError("Định dạng dữ liệu đầu vào không được hỗ trợ.")

    text_stripped = text.strip()
    if not text_stripped:
        raise ValueError("Tập tin CSV rỗng: không có dữ liệu hoặc tiêu đề.")

    # Kiểm tra header thô để bắt cột trùng tên
    reader = csv.reader(io.StringIO(text_stripped))
    try:
        raw_header = next(reader)
    except StopIteration:
        raise ValueError("Tập tin CSV không đọc được dòng tiêu đề.")

    if not raw_header or all(not h.strip() for h in raw_header):
        raise ValueError("Dòng tiêu đề của CSV rỗng.")

    clean_header = [h.strip() for h in raw_header]
    col_counts = collections.Counter(clean_header)
    duplicates = [col for col, count in col_counts.items() if count > 1]
    if duplicates:
        raise ValueError(f"CSV không hợp lệ: chứa {len(duplicates)} tên cột bị trùng lặp: {duplicates}.")

    try:
        df = pd.read_csv(io.StringIO(text_stripped))
    except Exception as e:
        raise ValueError(f"Không thể phân tích cú pháp CSV: {str(e)}")

    if len(df) == 0:
        raise ValueError("Bảng dữ liệu rỗng: CSV có header nhưng không chứa dòng dữ liệu nào.")

    return _validate_dataframe(df, expected_features, auto_drop_labels=auto_drop_labels)


def _validate_dataframe(df: pd.DataFrame, expected_features: List[str], auto_drop_labels: bool = True) -> pd.DataFrame:
    """Kiểm tra chi tiết DataFrame."""
    cols = list(df.columns)
    col_counts = collections.Counter(cols)
    duplicates = [col for col, count in col_counts.items() if count > 1]
    if duplicates:
        raise ValueError(f"Dữ liệu chứa cột trùng lặp: {duplicates}")

    # Tự động gạt bỏ nhãn ground-truth/metadata nếu người dùng tải raw dataset
    KNOWN_LABEL_COLS = {"Class", "Category", "multiclass", "Filename", "row_index", "group_id"}
    if auto_drop_labels:
        label_extras = [c for c in cols if c in KNOWN_LABEL_COLS and c not in expected_features]
        if label_extras:
            df = df.drop(columns=label_extras)
            cols = list(df.columns)

    missing = [c for c in expected_features if c not in cols]
    extra = [c for c in cols if c not in expected_features]
    if missing or extra:
        err_parts = []
        if missing:
            err_parts.append(f"Thiếu {len(missing)} cột: {missing}")
        if extra:
            err_parts.append(f"Dư {len(extra)} cột: {extra}")
        raise ValueError("Không khớp schema 55 features: " + "; ".join(err_parts))

    # Sắp xếp lại đúng thứ tự model
    X = df[expected_features].copy()

    # Kiểm tra chữ rác phi số (giữ lại NaN để imputer xử lý)
    for col in expected_features:
        series = X[col]
        coerced = pd.to_numeric(series, errors="coerce")
        orig_non_null = series.notna() & (series.astype(str).str.strip().str.lower() != "nan") & (series.astype(str).str.strip() != "")
        garbage_mask = orig_non_null & coerced.isna()
        if garbage_mask.any():
            sample_bad = series[garbage_mask].iloc[:3].tolist()
            raise ValueError(f"Cột '{col}' chứa giá trị chữ rác không phải số: {sample_bad}.")
        X[col] = coerced.astype(float)

    # Kiểm tra infinity
    arr = X.to_numpy(dtype=float)
    if np.isinf(arr).any():
        inf_cols = [c for c in expected_features if np.isinf(X[c].dropna().to_numpy()).any()]
        raise ValueError(f"Dữ liệu chứa giá trị vô cực (infinity / -inf) tại các cột: {inf_cols}.")

    return X


def predict_batch(
    pipeline: Any,
    X_validated: pd.DataFrame,
    tau: float,
    rejection_label: str = "Uncertain"
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Suy luận xác suất và áp dụng cơ chế từ chối p_max >= tau trước khi làm tròn."""
    probas = pipeline.predict_proba(X_validated)
    classes = list(pipeline.classes_)

    argmax_indices = np.argmax(probas, axis=1)
    p_max_values = probas[np.arange(len(probas)), argmax_indices]
    candidate_classes = [classes[idx] for idx in argmax_indices]

    # So sánh p_max >= tau TRƯỚC KHI làm tròn
    decisions = [
        candidate_classes[i] if p_max_values[i] >= tau else rejection_label
        for i in range(len(probas))
    ]

    records = []
    for i in range(len(probas)):
        rec = {
            "Dòng": i,
            "Kết quả": decisions[i],
            "Lớp ứng viên": candidate_classes[i],
            "p_max": float(p_max_values[i]),
            "Ngưỡng tau": float(tau),
            "Đạt ngưỡng": bool(p_max_values[i] >= tau)
        }
        for j, cls_name in enumerate(classes):
            rec[f"Score_{cls_name}"] = float(probas[i, j])
        records.append(rec)

    return pd.DataFrame(records), probas


# =============================================================================
# 3. MODULE GIẢI THÍCH CỤC BỘ LOCAL TOP-3 & KIỂM CHỨNG PARITY
# =============================================================================
def compute_local_top3(
    pipeline: Any,
    row_features: pd.DataFrame,
    task: str,
    target_class_override: Optional[str] = None
) -> Dict[str, Any]:
    """Tính giải thích cục bộ Top-3 đặc trưng cho 1 dòng dữ liệu."""
    if len(row_features) != 1:
        row_features = row_features.iloc[[0]]

    classifier = pipeline.named_steps.get("classifier", None)
    if classifier is None:
        return {"supported": False, "message": "Không tìm thấy classifier step trong pipeline."}

    # Nếu là Random Forest: chưa hỗ trợ pred_contrib
    if not hasattr(classifier, "booster_"):
        return {
            "supported": False,
            "message": (
                "Trạng thái giải thích cục bộ: CHƯA HỖ TRỢ đối với mô hình Random Forest. "
                "Tính năng phân rã đóng góp cục bộ (Local Top-3) hiện chỉ được hỗ trợ trên thuật toán LightGBM "
                "thông qua cơ chế Tree Booster pred_contrib."
            )
        }

    feature_names = list(pipeline.feature_names_in_)
    classes = list(pipeline.classes_)

    probas = pipeline.predict_proba(row_features)[0]
    argmax_idx = int(np.argmax(probas))
    candidate_class = classes[argmax_idx]

    target_class = target_class_override if target_class_override is not None else candidate_class
    target_class_idx = classes.index(target_class)

    # Tiền xử lý dữ liệu qua fitted preprocessing
    preprocessor = pipeline.named_steps["preprocessing"]
    X_transformed = preprocessor.transform(row_features)

    # Tính pred_contrib và raw_score từ booster
    booster = classifier.booster_
    raw_scores = booster.predict(X_transformed, raw_score=True)[0]
    contribs = booster.predict(X_transformed, pred_contrib=True)[0]

    if task == "binary":
        feat_contribs = contribs[:55].copy()
        baseline = float(contribs[55])
        raw_malware = float(raw_scores)
        if target_class == "Benign":
            # Đảo dấu cả 55 đóng góp và baseline cho Benign
            feat_contribs = -feat_contribs
            baseline = -baseline
            target_raw_score = -raw_malware
        else:
            target_raw_score = raw_malware

    elif task == "multiclass":
        contribs_matrix = contribs.reshape(len(classes), 56)
        cls_block = contribs_matrix[target_class_idx]
        feat_contribs = cls_block[:55].copy()
        baseline = float(cls_block[55])
        target_raw_score = float(raw_scores[target_class_idx])

    else:
        raise ValueError(f"Task không hỗ trợ: '{task}'.")

    # Kiểm chứng parity: sum(contributions) + baseline == raw_score
    sum_contributions = float(np.sum(feat_contribs))
    total_reconstructed = sum_contributions + baseline
    parity_diff = abs(total_reconstructed - target_raw_score)
    is_parity_ok = parity_diff < 1e-4

    # Xếp hạng Top-3 theo |contrib| giảm dần (sau khi bỏ baseline)
    orig_values = row_features.iloc[0].values
    df_contribs = pd.DataFrame({
        "feature": feature_names,
        "original_value": orig_values,
        "contribution": feat_contribs,
        "abs_contrib": np.abs(feat_contribs)
    })
    df_sorted = df_contribs.sort_values(by="abs_contrib", ascending=False).reset_index(drop=True)
    top3_df = df_sorted.head(3).copy()

    impact_labels = []
    for c in top3_df["contribution"]:
        if c > 0:
            impact_labels.append("Ủng hộ (Tăng xác suất)")
        elif c < 0:
            impact_labels.append("Phản đối (Giảm xác suất)")
        else:
            impact_labels.append("Trung tính")
    top3_df["impact"] = impact_labels

    return {
        "supported": True,
        "target_class": target_class,
        "candidate_class": candidate_class,
        "target_class_idx": target_class_idx,
        "classes": classes,
        "probas": probas,
        "p_max": float(np.max(probas)),
        "target_raw_score": target_raw_score,
        "baseline": baseline,
        "sum_contributions": sum_contributions,
        "total_reconstructed": total_reconstructed,
        "parity_diff": parity_diff,
        "is_parity_ok": is_parity_ok,
        "top3": top3_df,
        "all_contributions": df_sorted
    }


# =============================================================================
# 4. GIAO DIỆN STREAMLIT — "BLACK-OPS FORENSIC COMMAND CENTER"
# =============================================================================
import html as _html
import textwrap

st.set_page_config(
    page_title="MEMORY FORENSICS // COMMAND CENTER",
    page_icon="☠️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CYBER_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Chakra+Petch:wght@400;600;700&family=JetBrains+Mono:wght@400;500;700;800&family=Orbitron:wght@600;800;900&display=swap');

:root{
  --bg:#05080c; --p1:#0a1118; --p2:#0e1822; --ln:#12382b; --ln2:#1a2a38;
  --g:#00ff9c; --c:#22d3ee; --a:#ffb000; --r:#ff2e4d; --v:#b388ff;
  --t:#c9d6e2; --m:#6f8294;
}
html, body, [class*="css"]{ font-family:'Chakra Petch',sans-serif; color:var(--t); }
code,pre{ font-family:'JetBrains Mono',monospace !important; }
code{ color:var(--g); background:rgba(0,255,156,.08) !important; }

/* ---------- chrome ---------- */
#MainMenu, footer, [data-testid="stSidebar"], [data-testid="collapsedControl"],
[data-testid="stToolbar"], [data-testid="stDecoration"]{ display:none !important; }
[data-testid="stHeader"]{ background:transparent; height:0; }
.block-container{ padding-top:1.2rem !important; max-width:1400px; }
.stApp{
  background:var(--bg);
  background-image:
    radial-gradient(ellipse 80% 50% at 50% -10%, rgba(0,255,156,.14), transparent 60%),
    radial-gradient(ellipse 50% 40% at 100% 100%, rgba(255,46,77,.08), transparent 60%),
    linear-gradient(rgba(0,255,156,.03) 1px, transparent 1px),
    linear-gradient(90deg, rgba(0,255,156,.03) 1px, transparent 1px);
  background-size:100% 100%,100% 100%,36px 36px,36px 36px;
}
.stApp::after{ content:""; position:fixed; inset:0; pointer-events:none; z-index:9999;
  background:repeating-linear-gradient(0deg, rgba(0,0,0,.14) 0, rgba(0,0,0,.14) 1px, transparent 1px, transparent 3px); }
::-webkit-scrollbar{ width:8px; height:8px; } ::-webkit-scrollbar-thumb{ background:var(--ln); border-radius:4px; }
::-webkit-scrollbar-track{ background:var(--bg); }

/* ---------- ticker ---------- */
.ticker{ overflow:hidden; white-space:nowrap; border:1px solid var(--ln); border-left:3px solid var(--r);
  background:#080d12; padding:6px 0; margin-bottom:14px; font:600 .72rem 'JetBrains Mono',monospace; color:var(--m); }
.ticker span{ display:inline-block; padding-left:100%; animation:tick 38s linear infinite; }
.ticker b{ color:var(--r); } .ticker i{ color:var(--g); font-style:normal; }
@keyframes tick{ to{ transform:translateX(-100%);} }

/* ---------- hero ---------- */
.hero{ position:relative; display:grid; grid-template-columns:1fr auto; gap:24px; align-items:center;
  padding:28px 32px; border:1px solid var(--g); background:
  linear-gradient(120deg, rgba(0,255,156,.07), transparent 55%), var(--p1);
  clip-path:polygon(0 0, calc(100% - 28px) 0, 100% 28px, 100% 100%, 28px 100%, 0 calc(100% - 28px));
  box-shadow:0 0 40px rgba(0,255,156,.18); overflow:hidden; }
.hero::before{ content:""; position:absolute; left:0; right:0; height:90px; top:-90px;
  background:linear-gradient(180deg, transparent, rgba(0,255,156,.12), transparent); animation:scan 5s linear infinite; }
@keyframes scan{ to{ top:100%; } }
.hero .tag{ font:700 .72rem 'JetBrains Mono',monospace; letter-spacing:3px; color:var(--g); opacity:.85; }
.glitch{ position:relative; font:900 2.5rem/1.05 'Orbitron',sans-serif; letter-spacing:3px; color:#eafff6; margin:8px 0 10px;
  text-shadow:0 0 18px rgba(0,255,156,.55); text-transform:uppercase; }
.glitch::before,.glitch::after{ content:attr(data-text); position:absolute; left:0; top:0; width:100%; overflow:hidden; }
.glitch::before{ color:var(--r); transform:translate(2px,0); clip-path:inset(0 0 60% 0); animation:gl 3.2s infinite steps(1); mix-blend-mode:screen; }
.glitch::after{ color:var(--c); transform:translate(-2px,0); clip-path:inset(55% 0 0 0); animation:gl 2.6s infinite steps(1) reverse; mix-blend-mode:screen; }
@keyframes gl{ 0%,88%{ transform:translate(0,0);} 90%{ transform:translate(4px,-1px);} 94%{ transform:translate(-4px,1px);} 100%{ transform:translate(0,0);} }
.hero .sub{ color:var(--m); font-size:.92rem; max-width:760px; line-height:1.55; }
.hero .sub b{ color:var(--g); }
.hud{ display:grid; grid-template-columns:repeat(2,auto); gap:8px 18px; font:600 .72rem 'JetBrains Mono',monospace; }
.hud div{ border-left:2px solid var(--g); padding:2px 10px; color:var(--m); }
.hud div b{ display:block; color:var(--g); font-size:.95rem; text-shadow:0 0 8px rgba(0,255,156,.6); }
.dot{ display:inline-block; width:8px; height:8px; border-radius:50%; background:var(--g); margin-right:6px; box-shadow:0 0 10px var(--g); animation:pulse 1.4s infinite; }
@keyframes pulse{ 50%{ opacity:.25; } }

/* ---------- panels ---------- */
.panel{ background:var(--p1); border:1px solid var(--ln); position:relative; padding:16px 18px; margin-bottom:14px;
  clip-path:polygon(0 0, calc(100% - 14px) 0, 100% 14px, 100% 100%, 14px 100%, 0 calc(100% - 14px)); }
.panel::before{ content:""; position:absolute; left:0; top:0; width:3px; height:100%; background:linear-gradient(var(--g), transparent); }
.ph{ font:700 .74rem 'JetBrains Mono',monospace; letter-spacing:2px; color:var(--g); margin-bottom:10px; text-transform:uppercase; }
.ph::before{ content:"▍"; margin-right:6px; }
.kv{ display:flex; justify-content:space-between; gap:10px; padding:5px 0; border-bottom:1px dashed var(--ln2); font-size:.84rem; }
.kv:last-child{ border-bottom:0; } .kv span{ color:var(--m); } .kv b{ font-family:'JetBrains Mono',monospace; color:var(--t); text-align:right; }
.sec{ font:800 1.15rem 'Orbitron',sans-serif; letter-spacing:2px; color:var(--g); margin:18px 0 12px; text-shadow:0 0 12px rgba(0,255,156,.45);
  display:flex; align-items:center; gap:12px; }
.sec::after{ content:""; flex:1; height:1px; background:linear-gradient(90deg, var(--g), transparent); }
.sec small{ font:600 .7rem 'JetBrains Mono',monospace; color:var(--m); letter-spacing:1px; text-shadow:none; }

/* ---------- KPI ---------- */
.kpis{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin-bottom:14px; }
.kpi{ background:var(--p1); border:1px solid var(--ln2); padding:14px 16px; position:relative; overflow:hidden;
  clip-path:polygon(0 0, calc(100% - 12px) 0, 100% 12px, 100% 100%, 0 100%); }
.kpi::after{ content:""; position:absolute; right:-20px; bottom:-20px; width:90px; height:90px; border-radius:50%;
  background:radial-gradient(var(--k), transparent 70%); opacity:.25; }
.kpi .v{ font:800 2rem 'Orbitron',sans-serif; color:var(--k); text-shadow:0 0 14px var(--k); line-height:1.1; }
.kpi .l{ font:600 .68rem 'JetBrains Mono',monospace; color:var(--m); letter-spacing:1.2px; text-transform:uppercase; margin-top:6px; }
.kpi .bar{ height:3px; background:#13202b; margin-top:10px; } .kpi .bar i{ display:block; height:100%; background:var(--k); box-shadow:0 0 8px var(--k); }

/* ---------- donut + ring ---------- */
.donut{ width:150px; height:150px; border-radius:50%; margin:auto; position:relative; box-shadow:0 0 22px rgba(0,255,156,.2); }
.donut::after{ content:""; position:absolute; inset:24px; border-radius:50%; background:var(--p1); box-shadow:inset 0 0 12px #000; }
.donut b{ position:absolute; inset:0; display:flex; align-items:center; justify-content:center; z-index:2; font:800 1.2rem 'Orbitron',sans-serif; color:#fff; }
.legend{ font:600 .74rem 'JetBrains Mono',monospace; margin-top:12px; } .legend div{ display:flex; justify-content:space-between; padding:2px 0; }
.legend i{ display:inline-block; width:10px; height:10px; margin-right:8px; }
.ring{ width:170px; height:170px; border-radius:50%; margin:auto; position:relative;
  background:conic-gradient(var(--rc) calc(var(--p)*1%), #15212b 0); box-shadow:0 0 28px var(--rc); }
.ring::after{ content:""; position:absolute; inset:14px; border-radius:50%; background:var(--p1); }
.ring .in{ position:absolute; inset:0; z-index:2; display:flex; flex-direction:column; align-items:center; justify-content:center; }
.ring .in b{ font:800 1.7rem 'Orbitron',sans-serif; color:var(--rc); text-shadow:0 0 12px var(--rc); }
.ring .in span{ font:600 .66rem 'JetBrains Mono',monospace; color:var(--m); letter-spacing:2px; }

/* ---------- verdict ---------- */
.verdict{ border:1px solid var(--vc); background:linear-gradient(120deg, color-mix(in srgb, var(--vc) 14%, transparent), var(--p1) 70%);
  padding:18px 22px; box-shadow:0 0 28px color-mix(in srgb, var(--vc) 35%, transparent); position:relative; }
.verdict .s{ font:700 .72rem 'JetBrains Mono',monospace; letter-spacing:2px; color:var(--vc); }
.verdict .w{ font:900 2.2rem 'Orbitron',sans-serif; color:var(--vc); text-shadow:0 0 18px var(--vc); margin:6px 0; text-transform:uppercase; }
.verdict .d{ font:500 .82rem 'JetBrains Mono',monospace; color:var(--t); line-height:1.7; }

/* ---------- score bars ---------- */
.sb{ display:grid; grid-template-columns:150px 1fr 70px; gap:10px; align-items:center; margin:8px 0; font:600 .8rem 'JetBrains Mono',monospace; }
.sb .t{ position:relative; height:16px; background:#0c151d; border:1px solid var(--ln2); }
.sb .t i{ position:absolute; left:0; top:0; bottom:0; background:linear-gradient(90deg, color-mix(in srgb, var(--bc) 30%, transparent), var(--bc)); box-shadow:0 0 10px var(--bc); }
.sb .t u{ position:absolute; top:-4px; bottom:-4px; width:2px; background:var(--a); box-shadow:0 0 6px var(--a); }
.sb em{ font-style:normal; text-align:right; color:var(--bc); }

/* ---------- contribution bars ---------- */
.cb{ display:grid; grid-template-columns:48px 1.2fr 110px 1.6fr 150px; gap:12px; align-items:center; padding:10px 0; border-bottom:1px dashed var(--ln2);
  font:500 .8rem 'JetBrains Mono',monospace; }
.cb .rk{ font:900 1.1rem 'Orbitron',sans-serif; color:var(--g); } .cb .fn{ color:#fff; word-break:break-all; } .cb .rv{ color:var(--m); }
.cb .ax{ position:relative; height:14px; background:#0c151d; border:1px solid var(--ln2); }
.cb .ax::before{ content:""; position:absolute; left:50%; top:-3px; bottom:-3px; width:1px; background:var(--m); }
.cb .ax i{ position:absolute; top:0; bottom:0; }
.cb .tg{ font-weight:700; text-align:right; }
.cbh{ display:grid; grid-template-columns:48px 1.2fr 110px 1.6fr 150px; gap:12px; font:700 .66rem 'JetBrains Mono',monospace; letter-spacing:1.5px; color:var(--m); padding-bottom:6px; border-bottom:1px solid var(--ln); }

/* ---------- parity ---------- */
.eq{ font:500 .84rem 'JetBrains Mono',monospace; line-height:1.9; }
.eq b{ color:#fff; } .pass{ color:#04110b; background:var(--g); padding:2px 10px; font-weight:800; box-shadow:0 0 12px var(--g); } .fail{ color:#fff; background:var(--r); padding:2px 10px; font-weight:800; }
.term{ background:#03060a; border:1px solid var(--ln); font:500 .8rem/1.8 'JetBrains Mono',monospace; padding:14px 18px; color:var(--t); }
.term .pr{ color:var(--g); } .term .ok{ color:var(--g); } .term .wr{ color:var(--a); } .term .er{ color:var(--r); } .term .cm{ color:var(--m); }
.term .cur{ display:inline-block; width:8px; height:14px; background:var(--g); vertical-align:middle; animation:pulse 1s infinite; }
.foot{ text-align:center; color:var(--m); font:500 .72rem 'JetBrains Mono',monospace; padding:22px 0 8px; letter-spacing:1px; }

/* ---------- streamlit widgets ---------- */
.stTabs [data-baseweb="tab-list"]{ gap:6px; border-bottom:1px solid var(--ln); }
.stTabs [data-baseweb="tab"]{ background:var(--p1); border:1px solid var(--ln2); border-bottom:0; padding:10px 22px; color:var(--m);
  font:700 .8rem 'JetBrains Mono',monospace; letter-spacing:1.5px; clip-path:polygon(0 0, calc(100% - 12px) 0, 100% 100%, 0 100%); }
.stTabs [aria-selected="true"]{ background:linear-gradient(180deg, rgba(0,255,156,.2), var(--p1)); color:var(--g) !important; border-color:var(--g); text-shadow:0 0 8px var(--g); }
.stTabs [data-baseweb="tab-highlight"]{ background:var(--g) !important; box-shadow:0 0 10px var(--g); }
div[role="radiogroup"]{ gap:8px; }
div[role="radiogroup"] > label{ background:var(--p1); border:1px solid var(--ln2); padding:8px 14px; border-radius:2px; cursor:pointer; transition:.15s; }
div[role="radiogroup"] > label:hover{ border-color:var(--g); box-shadow:0 0 12px rgba(0,255,156,.3); }
div[role="radiogroup"] > label:has(input:checked){ border-color:var(--g); background:rgba(0,255,156,.12); box-shadow:0 0 14px rgba(0,255,156,.35); }
div[role="radiogroup"] > label > div:first-child{ display:none; }
div[role="radiogroup"] p{ font:700 .78rem 'JetBrains Mono',monospace !important; letter-spacing:.5px; color:var(--t); }
div[role="radiogroup"] > label:has(input:checked) p{ color:var(--g); }
[data-testid="stWidgetLabel"] p{ font:700 .7rem 'JetBrains Mono',monospace; letter-spacing:1.5px; color:var(--m); text-transform:uppercase; }
.stButton>button, .stDownloadButton>button{ background:transparent; color:var(--g); border:1px solid var(--g); border-radius:0; width:100%;
  font:700 .78rem 'JetBrains Mono',monospace; letter-spacing:1px; text-transform:uppercase; transition:.15s;
  clip-path:polygon(0 0, calc(100% - 10px) 0, 100% 10px, 100% 100%, 10px 100%, 0 calc(100% - 10px)); }
.stButton>button:hover, .stDownloadButton>button:hover{ background:var(--g); color:#031008; box-shadow:0 0 20px var(--g); border-color:var(--g); }
[data-testid="stFileUploader"] section{ background:repeating-linear-gradient(45deg, #08121a, #08121a 10px, #0a1620 10px, #0a1620 20px);
  border:1px dashed var(--g); border-radius:0; }
[data-testid="stExpander"]{ background:var(--p1); border:1px solid var(--ln); border-radius:0; }
[data-testid="stAlert"]{ background:var(--p1); border:1px solid var(--ln); border-left:3px solid var(--g); border-radius:0; }
[data-baseweb="select"] > div, [data-testid="stNumberInput"] input{ background:var(--p1) !important; border-color:var(--ln) !important; border-radius:0 !important; font-family:'JetBrains Mono',monospace; }
[data-testid="stCheckbox"] p{ font:600 .8rem 'JetBrains Mono',monospace; }
@media (max-width: 900px){ .hero{ grid-template-columns:1fr; } .kpis{ grid-template-columns:repeat(2,1fr); } .glitch{ font-size:1.6rem; }
  .cb,.cbh{ grid-template-columns:36px 1fr 1fr; } .sb{ grid-template-columns:90px 1fr 56px; } }
</style>
"""
st.html(CYBER_CSS)


def H(s: str) -> None:
    """Render HTML block (dedent để tránh bị hiểu nhầm là code block)."""
    st.html(textwrap.dedent(s).strip())


def esc(x: Any) -> str:
    return _html.escape(str(x))


@st.cache_resource
def get_cached_pipeline(model_id: str):
    """Nạp và cache model pipeline."""
    cfg = load_inference_config()
    return load_pipeline_for_model(model_id, cfg)


GREEN, AMBER, RED, CYAN, VIOLET = "#00ff9c", "#ffb000", "#ff2e4d", "#22d3ee", "#b388ff"
THREAT_PALETTE = [RED, "#ff7a29", VIOLET, "#ff4fd8", CYAN, "#ffd23f"]


def class_color(name: str, classes: List[str], rejection: str) -> str:
    if name == "Benign":
        return GREEN
    if name == rejection:
        return AMBER
    threats = [c for c in classes if c not in ("Benign", rejection)]
    idx = threats.index(name) if name in threats else 0
    return THREAT_PALETTE[idx % len(THREAT_PALETTE)]


# Nạp cấu hình toàn cục
config = load_inference_config()
model_report = load_model_report()
rejection_label = config.get("uncertain_label", "Uncertain")

if "demo_source" not in st.session_state:
    st.session_state.demo_source = None
    st.session_state.demo_name = None

# =============================================================================
# 5. HERO + COMMAND DECK (chọn nhiệm vụ / thuật toán)
# =============================================================================
H("""
<div class="ticker"><span>
<b>[ALERT]</b> MEMORY FORENSICS RADAR ARMED &nbsp;//&nbsp; <i>VOLATILITY 55-VECTOR CONTRACT ENFORCED</i> &nbsp;//&nbsp;
<b>[REJECT]</b> p_max &lt; τ ⇒ UNCERTAIN &nbsp;//&nbsp; <i>LIGHTGBM pred_contrib PARITY &lt; 1e-4</i> &nbsp;//&nbsp;
<b>[DATASET]</b> CIC-MALMEM-2022 &nbsp;//&nbsp; <i>TOPIC-05 OBFUSCATED MALWARE DETECTION</i> &nbsp;//&nbsp; <b>[MODE]</b> LOCAL // AIR-GAPPED READY
</span></div>
""")

deck_l, deck_m, deck_r = st.columns([1.1, 1.1, 1.3])
with deck_l:
    task_choice = st.radio(
        "01 // NHIỆM VỤ ĐIỀU TRA",
        options=["Task A (Binary Triage)", "Task B (Multiclass Threat Family)"],
        index=0,
    )
task_key = "binary" if "Binary" in task_choice else "multiclass"
with deck_m:
    algo_choice = st.radio(
        "02 // LÕI PHÂN LOẠI",
        options=["LightGBM (Mặc định // Primary)", "Random Forest (Tùy chọn // Secondary)"],
        index=0,
    )
algo_key = "lightgbm" if "LightGBM" in algo_choice else "random_forest"

if task_key == "binary":
    selected_model_id = "02_binary_lightgbm" if algo_key == "lightgbm" else "01_binary_random_forest"
else:
    selected_model_id = "04_multiclass_lightgbm" if algo_key == "lightgbm" else "03_multiclass_random_forest"

try:
    pipeline, model_info = get_cached_pipeline(selected_model_id)
    tau_value = float(model_info["tau"])
    expected_features = list(pipeline.feature_names_in_)
    pipeline_classes = list(pipeline.classes_)
except Exception as e:
    st.error(f"❌ Lỗi khi nạp model {selected_model_id}: {e}")
    st.stop()

algo_name = "LightGBM" if algo_key == "lightgbm" else "Random Forest"
H(f"""
<div class="hero">
  <div>
    <div class="tag"><span class="dot"></span>DEFENSE PROTOCOL // FORENSIC MEMORY ANALYSIS CONSOLE</div>
    <div class="glitch" data-text="MEMORY THREAT RADAR">MEMORY THREAT RADAR</div>
    <div class="sub">Điều tra &amp; giám sát mã độc từ dấu vết <b>RAM (55 features)</b> · cơ chế từ chối
      <b>Uncertain (τ = {tau_value:.2f})</b> · giải thích cục bộ <b>Local Top-3</b> kèm kiểm chứng parity.</div>
  </div>
  <div class="hud">
    <div>RADAR<b>ONLINE</b></div><div>ENGINE<b>{algo_name.upper()}</b></div>
    <div>TASK<b>{task_key.upper()}</b></div><div>CUTOFF τ<b>{tau_value:.2f}</b></div>
  </div>
</div>
""")

with deck_r:
    H(f"""
    <div class="panel" style="margin-top:0">
      <div class="ph">Model telemetry // đang chạy</div>
      <div class="kv"><span>Model ID</span><b style="color:{GREEN}">{esc(selected_model_id)}</b></div>
      <div class="kv"><span>Ngưỡng từ chối τ</span><b style="color:{AMBER}">{tau_value:.2f}</b></div>
      <div class="kv"><span>Nhãn từ chối</span><b style="color:{AMBER}">{esc(rejection_label)}</b></div>
      <div class="kv"><span>Features / Classes</span><b>{len(expected_features)} / {esc(', '.join(pipeline_classes))}</b></div>
    </div>
    """)

# =============================================================================
# 6. TABS
# =============================================================================
tab_ingest, tab_radar, tab_forensic = st.tabs(["⟦01⟧ INGEST // NẠP DỮ LIỆU", "⟦02⟧ RADAR // KẾT QUẢ", "⟦03⟧ FORENSICS // KHÁM NGHIỆM"])

# ------------------------------- TAB 1: INGEST --------------------------------
raw_data_input = None
source_label = ""
auto_drop = True

with tab_ingest:
    H('<div class="sec">NẠP DỮ LIỆU ĐẶC TRƯNG <small>55 MEMORY VECTORS</small></div>')
    c_main, c_side = st.columns([2.2, 1])

    with c_side:
        # Số liệu chuẩn test
        if selected_model_id in model_report:
            rep_item = model_report[selected_model_id]
            tm = rep_item.get("test", {})
            at_tau = tm.get("at_selected_tau", {})
            acc_all = tm.get("accuracy", 0.0)
            macro_f1 = tm.get("classification_report", {}).get("macro avg", {}).get("f1-score", 0.0)
            cov = at_tau.get("coverage", 0.0)
            acc_acc = at_tau.get("accepted_accuracy", 0.0)
            unc_count = tm.get("uncertain", 0)
            H(f"""
            <div class="panel">
              <div class="ph">Benchmark // chuẩn test (8.791 dòng)</div>
              <div class="kv"><span>Accuracy toàn test</span><b style="color:{GREEN}">{acc_all*100:.2f}%</b></div>
              <div class="kv"><span>Macro-F1</span><b>{macro_f1:.4f}</b></div>
              <div class="kv"><span>Coverage (τ={tau_value})</span><b>{cov*100:.2f}%</b></div>
              <div class="kv"><span>Accuracy trên mẫu nhận</span><b style="color:{GREEN}">{acc_acc*100:.2f}%</b></div>
              <div class="kv"><span>Số ca Uncertain</span><b style="color:{AMBER}">{unc_count:,}</b></div>
            </div>
            """)

        H('<div class="ph" style="margin-top:6px">Tải nhanh mẫu kiểm thử</div>')
        if st.button("🚀 Nạp 5 mẫu chuẩn"):
            demo_55_path = ROOT_DIR / "data" / "demo" / "demo_validation_55features.csv"
            if demo_55_path.exists():
                st.session_state.demo_source = demo_55_path.read_bytes()
                st.session_state.demo_name = "demo_validation_55features.csv"
                st.rerun()
            else:
                st.warning("Không tìm thấy file mẫu chuẩn.")
        if st.button("🏷️ Mẫu kèm nhãn thô"):
            raw_demo_path = ROOT_DIR / "data" / "demo" / "demo_with_groundtruth_labels.csv"
            if raw_demo_path.exists():
                st.session_state.demo_source = raw_demo_path.read_bytes()
                st.session_state.demo_name = "demo_with_groundtruth_labels.csv"
                st.rerun()
            else:
                st.warning("Không tìm thấy file mẫu kèm nhãn.")
        if st.session_state.demo_source is not None:
            if st.button("🧹 Xóa mẫu / Dùng tệp tải lên"):
                st.session_state.demo_source = None
                st.session_state.demo_name = None
                st.rerun()

    with c_main:
        uploaded_file = st.file_uploader(
            "Tải lên CSV chứa đúng 55 đặc trưng bộ nhớ từ Volatility (hoặc tệp thô CIC-MalMem-2022)",
            type=["csv"],
            key="main_csv_uploader",
        )
        auto_drop = st.checkbox("Tự động loại bỏ cột nhãn / metadata (Class, Category, multiclass...)", value=True)

        if uploaded_file is not None:
            raw_data_input = uploaded_file
            source_label = f"Tệp tải lên: {uploaded_file.name}"
        elif st.session_state.demo_source is not None:
            raw_data_input = st.session_state.demo_source
            source_label = f"Mẫu kiểm thử nạp sẵn: {st.session_state.get('demo_name', 'demo.csv')}"

        if raw_data_input is None:
            H("""
            <div class="term">
              <div><span class="pr">root@forensics:~#</span> cat data_contract.txt</div>
              <div class="cm"># VOLATILITY 55 FEATURES CONTRACT</div>
              <div><span class="ok">[+]</span> Header: bắt buộc có dòng tiêu đề, không trùng tên cột</div>
              <div><span class="ok">[+]</span> Đúng <b>55 features số</b> (pslist, dlllist, handles, ldrmodules, malfind, svcscan, callbacks...)</div>
              <div><span class="ok">[+]</span> Cột nhãn Class / Category / multiclass tự động gạt bỏ (chống data leakage)</div>
              <div><span class="ok">[+]</span> Ô trống ⇒ NaN ⇒ SimpleImputer(median) trong pipeline xử lý</div>
              <div><span class="wr">[!]</span> Từ chối: tệp rỗng · chữ rác phi số · giá trị vô cực (inf)</div>
              <div><span class="pr">root@forensics:~#</span> <span class="cm">awaiting payload...</span> <span class="cur"></span></div>
            </div>
            """)

X_validated = None
results_df = None
num_rows = 0

if raw_data_input is not None:
    try:
        X_validated = validate_csv_input(raw_data_input, expected_features=expected_features, auto_drop_labels=auto_drop)
    except ValueError as val_err:
        with tab_ingest:
            st.error(f"❌ [DATA CONTRACT VIOLATION] Xác thực dữ liệu thất bại:\n\n{val_err}")
    except Exception as err:
        with tab_ingest:
            st.error(f"❌ Lỗi không xác định khi đọc CSV: {err}")

if X_validated is not None:
    num_rows = len(X_validated)
    with tab_ingest:
        H(f"""
        <div class="term" style="margin-top:12px">
          <div><span class="ok">[ OK ]</span> DATA CONTRACT VERIFIED — <b>{num_rows}</b> dòng × 55 features hợp lệ</div>
          <div class="cm">source: {esc(source_label)}</div>
        </div>
        """)
        with st.expander("🔍 Xem bảng dữ liệu 55 đặc trưng đã chuẩn hóa (tối đa 5 dòng đầu)"):
            st.dataframe(X_validated.head(5), use_container_width=True)

    try:
        results_df, probas = predict_batch(pipeline=pipeline, X_validated=X_validated, tau=tau_value, rejection_label=rejection_label)
    except Exception as pred_err:
        results_df = None
        with tab_ingest:
            st.error(f"❌ Lỗi trong quá trình suy luận pipeline: {pred_err}")

AWAIT_HTML = """
<div class="term"><div><span class="pr">root@forensics:~#</span> ./memory_radar --scan</div>
<div class="wr">[!] Chưa có dữ liệu hợp lệ. Hãy sang tab ⟦01⟧ INGEST để nạp CSV hoặc dùng mẫu kiểm thử.</div>
<div><span class="pr">root@forensics:~#</span> <span class="cur"></span></div></div>
"""

# ------------------------------- TAB 2: RADAR ---------------------------------
with tab_radar:
    if results_df is None:
        H(AWAIT_HTML)
    else:
        H('<div class="sec">KẾT QUẢ SUY LUẬN <small>THỐNG KÊ ĐỘ PHỦ TELEMETRY</small></div>')
        num_accepted = int((results_df["Kết quả"] != rejection_label).sum())
        num_uncertain = int((results_df["Kết quả"] == rejection_label).sum())
        coverage_pct = (num_accepted / num_rows) * 100.0 if num_rows > 0 else 0.0

        def kpi(val, lbl, color, pct):
            return f'<div class="kpi" style="--k:{color}"><div class="v">{val}</div><div class="l">{lbl}</div><div class="bar"><i style="width:{pct:.1f}%"></i></div></div>'

        H('<div class="kpis">'
          + kpi(f"{num_rows:,}", "Tổng số mẫu (Total)", CYAN, 100)
          + kpi(f"{num_accepted:,}", "Đạt ngưỡng tin cậy (Accepted)", GREEN, coverage_pct)
          + kpi(f"{num_uncertain:,}", "Bị từ chối (Uncertain)", AMBER, 100 - coverage_pct)
          + kpi(f"{coverage_pct:.1f}%", "Độ phủ (Coverage at τ)", VIOLET, coverage_pct)
          + '</div>')

        # Donut phân bố kết luận
        counts = results_df["Kết quả"].value_counts()
        stops, acc, legend = [], 0.0, []
        for name, cnt in counts.items():
            col = class_color(name, pipeline_classes, rejection_label)
            frac = cnt / num_rows * 100
            stops.append(f"{col} {acc:.2f}% {acc + frac:.2f}%")
            acc += frac
            legend.append(f'<div><span><i style="background:{col}"></i>{esc(name)}</span><b>{cnt:,} · {frac:.1f}%</b></div>')

        cd, ct = st.columns([1, 3])
        with cd:
            H(f"""
            <div class="panel"><div class="ph">Phân bố kết luận</div>
              <div class="donut" style="background:conic-gradient({', '.join(stops)})"><b>{num_rows:,}</b></div>
              <div class="legend">{''.join(legend)}</div></div>
            """)
        with ct:
            H('<div class="ph">📋 Chi tiết kết quả suy luận từng dòng</div>')
            display_df = results_df.copy()
            display_df["p_max"] = display_df["p_max"].apply(lambda v: f"{v:.4f}")
            for cls in pipeline_classes:
                cn = f"Score_{cls}"
                if cn in display_df.columns:
                    display_df[cn] = display_df[cn].apply(lambda v: f"{v:.4f}")

            def highlight_results(val):
                if val == "Benign":
                    return "background-color: #06241a; color: #00ff9c; font-weight: bold;"
                elif val == "Uncertain":
                    return "background-color: #2a2005; color: #ffb000; font-weight: bold;"
                return "background-color: #2d0b10; color: #ff6b7a; font-weight: bold;"

            if num_rows <= 1000:
                try:
                    if hasattr(display_df.style, "map"):
                        styled_df = display_df.style.map(highlight_results, subset=["Kết quả"])
                    elif hasattr(display_df.style, "applymap"):
                        styled_df = display_df.style.applymap(highlight_results, subset=["Kết quả"])
                    else:
                        styled_df = display_df
                    st.dataframe(styled_df, use_container_width=True, height=min(340, 45 + num_rows * 38))
                except Exception:
                    st.dataframe(display_df, use_container_width=True, height=min(340, 45 + num_rows * 38))
            else:
                st.caption(f"⚡ Đang hiển thị bảng dữ liệu lớn ({num_rows:,} dòng) qua cơ chế PyArrow tối ưu bộ nhớ.")
                st.dataframe(display_df, use_container_width=True, height=360)

            csv_buffer = io.StringIO()
            results_df.to_csv(csv_buffer, index=False)
            st.download_button(
                label="📥 Tải xuống CSV kết quả suy luận (Inference Report)",
                data=csv_buffer.getvalue(),
                file_name=f"inference_results_{selected_model_id}.csv",
                mime="text/csv",
            )

# ------------------------------ TAB 3: FORENSICS ------------------------------
with tab_forensic:
    if results_df is None:
        H(AWAIT_HTML)
    else:
        H('<div class="sec">KHÁM NGHIỆM CHI TIẾT DÒNG <small>GIẢI THÍCH CỤC BỘ // LOCAL TOP-3</small></div>')

        if num_rows <= 1000:
            selected_row_idx = st.selectbox(
                "Chọn dòng dữ liệu cần khám nghiệm",
                options=list(range(num_rows)),
                format_func=lambda i: f"Dòng #{i} — Kết quả: {results_df.iloc[i]['Kết quả']} (p_max = {results_df.iloc[i]['p_max']:.3f})",
            )
        else:
            selected_row_idx = int(st.number_input(
                f"Nhập chỉ số dòng khám nghiệm (0 đến {num_rows - 1})", min_value=0, max_value=num_rows - 1, value=0, step=1))
            unc_rows = results_df.index[results_df["Kết quả"] == rejection_label].tolist()
            if unc_rows:
                st.caption(f"⚠️ Phát hiện {len(unc_rows)} ca Uncertain tại các dòng: {unc_rows[:5]}")

        row_res = results_df.iloc[selected_row_idx]
        row_features = X_validated.iloc[[selected_row_idx]]
        is_accepted = bool(row_res["Đạt ngưỡng"])
        dec_label = row_res["Kết quả"]
        cand_class = row_res["Lớp ứng viên"]
        row_pmax = float(row_res["p_max"])
        vcol = class_color(dec_label, pipeline_classes, rejection_label)
        status_title = "ĐẠT NGƯỠNG // TIN CẬY" if is_accepted else f"CẢNH BÁO // TỪ CHỐI — KHÔNG ĐẠT NGƯỠNG ({esc(rejection_label.upper())})"
        cand_txt = "" if is_accepted else f"<br>Lớp ứng viên: <b style='color:#fff'>{esc(cand_class)}</b>"

        cv, cr = st.columns([3, 1])
        with cv:
            H(f"""
            <div class="verdict" style="--vc:{vcol}">
              <div class="s">[TRẠNG THÁI PHÂN ĐỊNH · DÒNG #{selected_row_idx}] {status_title}</div>
              <div class="w">{esc(dec_label)}</div>
              <div class="d">Điểm tin cậy: <b style="color:#fff">{row_pmax:.4f}</b> &nbsp;|&nbsp; Ngưỡng cắt τ: <b style="color:#fff">{tau_value:.2f}</b>
              &nbsp;|&nbsp; Điều kiện: <b style="color:{vcol}">{row_pmax:.4f} {'>=' if is_accepted else '<'} {tau_value:.2f}</b>{cand_txt}</div>
            </div>
            """)
        with cr:
            H(f'<div class="ring" style="--p:{row_pmax*100:.1f};--rc:{vcol}"><div class="in"><b>{row_pmax*100:.1f}%</b><span>P_MAX</span></div></div>')

        # Phân bố xác suất
        bars = []
        for cls in pipeline_classes:
            sc = float(row_res[f"Score_{cls}"])
            cc = class_color(cls, pipeline_classes, rejection_label)
            bars.append(
                f'<div class="sb" style="--bc:{cc}"><span>{esc(cls)}</span>'
                f'<div class="t"><i style="width:{sc*100:.2f}%"></i><u style="left:{tau_value*100:.1f}%"></u></div><em>{sc:.4f}</em></div>')
        H(f"""
        <div class="panel" style="margin-top:14px"><div class="ph">📊 Phân bố điểm xác suất dự đoán (Predicted Class Scores)</div>
          {''.join(bars)}
          <div style="font:600 .7rem 'JetBrains Mono',monospace;color:{AMBER};margin-top:6px">▌ vạch vàng = ngưỡng quyết định τ = {tau_value:.2f}</div></div>
        """)

        # Giải thích cục bộ
        H('<div class="ph" style="margin-top:8px">🔬 Phân tích giải thích cục bộ (Local Top-3 Feature Attribution)</div>')
        explanation_result = compute_local_top3(pipeline=pipeline, row_features=row_features, task=task_key, target_class_override=cand_class)

        if not explanation_result["supported"]:
            H(f"""
            <div class="term" style="border-style:dashed">
              <div class="wr">⚠️ TRẠNG THÁI GIẢI THÍCH CỤC BỘ: CHƯA HỖ TRỢ ĐỐI VỚI RANDOM FOREST</div>
              <div>{esc(explanation_result['message'])}</div>
              <div class="ok">💡 Gợi ý: chọn lõi <b>LightGBM</b> ở Command Deck phía trên để xem đầy đủ Local Top-3 và kiểm chứng parity raw margin.</div>
            </div>
            """)
        else:
            top3_df = explanation_result["top3"]
            target_cls = explanation_result["target_class"]
            baseline_val = explanation_result["baseline"]
            raw_score_val = explanation_result["target_raw_score"]
            sum_contribs = explanation_result["sum_contributions"]
            total_recon = explanation_result["total_reconstructed"]
            parity_diff = explanation_result["parity_diff"]
            is_ok = explanation_result["is_parity_ok"]

            unc_note = " (lớp ứng viên được chọn do dòng này bị Uncertain)" if not is_accepted else ""
            max_abs = max(float(top3_df["abs_contrib"].max()), 1e-12)
            rows = []
            for i, (_, r) in enumerate(top3_df.iterrows()):
                c = float(r["contribution"])
                w = abs(c) / max_abs * 50
                col = GREEN if c > 0 else (RED if c < 0 else CYAN)
                pos = f"left:50%;width:{w:.1f}%" if c >= 0 else f"left:{50 - w:.1f}%;width:{w:.1f}%"
                ov = r["original_value"]
                ov_s = f"{ov:.4f}" if isinstance(ov, (int, float, np.floating, np.integer)) else str(ov)
                rows.append(
                    f'<div class="cb"><div class="rk">#{i+1}</div><div class="fn">{esc(r["feature"])}</div>'
                    f'<div class="rv">{esc(ov_s)}</div>'
                    f'<div class="ax"><i style="{pos};background:{col};box-shadow:0 0 10px {col}"></i></div>'
                    f'<div class="tg" style="color:{col}">{c:+.4f}<br><small style="font-weight:500">{esc(r["impact"])}</small></div></div>')
            H(f"""
            <div class="panel">
              <div class="ph">Đang giải thích cho lớp: <span style="color:#fff">{esc(target_cls)}</span>{esc(unc_note)}</div>
              <div style="font:500 .75rem 'JetBrains Mono',monospace;color:{'#6f8294'};margin-bottom:10px">Cơ chế: <code>pred_contrib=True</code> từ LightGBM Booster sau fitted preprocessing.</div>
              <div class="cbh"><div>RANK</div><div>ĐẶC TRƯNG BỘ NHỚ</div><div>GIÁ TRỊ GỐC</div><div>◀ PHẢN ĐỐI &nbsp;|&nbsp; ỦNG HỘ ▶</div><div style="text-align:right">ĐÓNG GÓP (RAW SCORE)</div></div>
              {''.join(rows)}
            </div>
            """)
            with st.expander("📑 Bảng chi tiết Top-3 (dạng bảng)"):
                st.table(pd.DataFrame({
                    "Thứ hạng": [f"Top #{i+1}" for i in range(len(top3_df))],
                    "Đặc trưng bộ nhớ (Feature)": top3_df["feature"].values,
                    "Giá trị gốc (Raw Value)": top3_df["original_value"].apply(lambda v: f"{v:.4f}" if isinstance(v, (int, float, np.floating, np.integer)) else str(v)).values,
                    "Đóng góp (Signed Raw Score)": top3_df["contribution"].apply(lambda v: f"{v:+.4f}").values,
                    "Mức độ ảnh hưởng (|Contrib|)": top3_df["abs_contrib"].apply(lambda v: f"{v:.4f}").values,
                    "Hướng tác động": top3_df["impact"].values,
                }))

            badge = '<span class="pass">PASS · ĐỘ LỆCH &lt; 1e-4</span>' if is_ok else '<span class="fail">FAIL</span>'
            H(f"""
            <div class="panel"><div class="ph">🔒 Kiểm chứng tính khớp toàn vẹn (Raw Score Parity Verification)</div>
              <div class="eq">
                <div>Σ 55 đặc trưng (Σ Contrib) ........ <b>{sum_contribs:+.6f}</b></div>
                <div>Điểm nền cơ sở (Baseline) ......... <b>{baseline_val:+.6f}</b></div>
                <div>Tổng tái tạo (Σ + Baseline) ....... <b>{total_recon:+.6f}</b></div>
                <div>Điểm biên thô gốc (Raw Score) ..... <b>{raw_score_val:+.6f}</b></div>
                <div>Chênh lệch sai số |Δ| ............. <b>{parity_diff:.2e}</b></div>
                <div>Trạng thái kiểm chứng ............. {badge}</div>
              </div>
            </div>
            """)

H("""
<div class="foot">TOPIC 05 — CIC-MALMEM-2022 // OBFUSCATED MALWARE DETECTION FROM MEMORY FORENSICS<br>
Streamlit Web Demo · Phiên bản 3.0 «Black-Ops Command Center» · 4 Models Architecture</div>
""")
