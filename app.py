import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

st.set_page_config(
    page_title="Wafer Data Doctor",
    page_icon="💿",
    layout="wide"
)

REQUIRED_COLUMNS = [
    "Lot_ID", "Wafer_ID", "Die_X", "Die_Y", "Device_ID",
    "Vth", "Ion", "Ioff", "SS", "Leakage", "Pass_Fail",
    "Defect_Type", "Measurement_Time"
]

NUMERIC_COLUMNS = ["Vth", "Ion", "Ioff", "SS", "Leakage"]

st.markdown("""
<style>
    .block-container {padding-top: 2rem;}
    .hero-box {
        display: flex;
        align-items: center;
        gap: 18px;
        padding: 8px 0 12px 0;
    }
    .wafer-icon {
        width: 72px;
        height: 72px;
        flex: 0 0 72px;
    }
    .hero-title {
        font-size: 58px;
        font-weight: 800;
        line-height: 1.05;
        color: #262730;
        margin: 0;
        letter-spacing: -1.5px;
    }
    .sk-badge {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        margin-left: 4px;
        padding: 7px 13px;
        border: 1px solid #e6e8ee;
        border-radius: 999px;
        background: #ffffff;
        font-size: 14px;
        font-weight: 700;
        color: #222;
        vertical-align: middle;
        box-shadow: 0 1px 3px rgba(0,0,0,0.06);
    }
    .sk-mark {
        display: inline-block;
        padding: 2px 7px;
        border-radius: 7px;
        background: linear-gradient(135deg, #ff7a00 0%, #ef3340 55%, #8cc63f 100%);
        color: white;
        font-weight: 900;
        letter-spacing: -0.5px;
    }
    .hero-caption {
        margin: 3px 0 22px 92px;
        color: #6b7280;
        font-size: 15px;
    }
    .notice-box {
        padding: 12px 14px;
        border-radius: 12px;
        background: #f6f8fb;
        border: 1px solid #e6e8ee;
        color: #4b5563;
        font-size: 14px;
        margin-bottom: 16px;
    }
</style>
<div class="hero-box">
    <svg class="wafer-icon" viewBox="0 0 100 100" xmlns="http://www.w3.org/2000/svg" aria-label="wafer icon">
        <defs>
            <radialGradient id="waferGrad" cx="35%" cy="30%" r="70%">
                <stop offset="0%" stop-color="#ffffff"/>
                <stop offset="45%" stop-color="#dbeafe"/>
                <stop offset="100%" stop-color="#93c5fd"/>
            </radialGradient>
        </defs>
        <circle cx="50" cy="50" r="42" fill="url(#waferGrad)" stroke="#2563eb" stroke-width="3"/>
        <path d="M50 8 A42 42 0 0 1 92 50" fill="none" stroke="#eff6ff" stroke-width="5" opacity="0.8"/>
        <g stroke="#60a5fa" stroke-width="1.4" opacity="0.75">
            <path d="M20 32 H80"/><path d="M15 45 H85"/><path d="M15 58 H85"/><path d="M22 71 H78"/>
            <path d="M32 18 V82"/><path d="M45 12 V88"/><path d="M58 13 V87"/><path d="M71 22 V78"/>
        </g>
        <path d="M42 90 L58 90 L50 82 Z" fill="#ffffff"/>
    </svg>
    <div>
        <h1 class="hero-title">Wafer Data Doctor <span class="sk-badge"><span class="sk-mark">SK</span> hynix AI Agent</span></h1>
    </div>
</div>
<div class="hero-caption">
    반도체 Wafer 측정 데이터를 업로드하면 Lot별 수율, 이상치, Wafer map, 엔지니어링 액션 리포트를 자동 생성하는 AI Agent 예시입니다.
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="notice-box">
※ 본 앱은 SK 신입구성원 AI Agent 사전과제용 데모입니다. 실제 사내 데이터, 내부 공정 조건, 장비 로그는 사용하지 않았으며 과제용 더미 데이터만 사용합니다.
</div>
""", unsafe_allow_html=True)

def load_data(uploaded_file):
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file)
    sample_path = Path("sample_wafer_data.csv")
    if sample_path.exists():
        return pd.read_csv(sample_path)
    st.error("sample_wafer_data.csv 파일을 찾을 수 없습니다.")
    st.stop()

def validate_columns(df):
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        st.error(f"필수 컬럼이 없습니다: {', '.join(missing)}")
        st.stop()

def detect_outliers(df, columns):
    result = df.copy()
    outlier_flags = []
    for col in columns:
        if col not in result.columns:
            continue
        series = pd.to_numeric(result[col], errors="coerce")
        std = series.std()
        if std == 0 or np.isnan(std):
            result[f"{col}_Z"] = 0
            continue
        z = (series - series.mean()) / std
        result[f"{col}_Z"] = z
        outlier_flags.append(z.abs() > 3)
    if outlier_flags:
        result["Is_Outlier"] = np.logical_or.reduce(outlier_flags)
    else:
        result["Is_Outlier"] = False
    return result

def add_zscore_outlier_diagnosis(df, columns, threshold):
    result = df.copy()
    z_cols = [f"{col}_Z" for col in columns if f"{col}_Z" in result.columns]
    if not z_cols:
        result["Max_Z_Parameter"] = "-"
        result["Max_Abs_Z"] = 0.0
        result["Zscore_Diagnosis"] = "No Z-score column"
        return result

    z_abs = result[z_cols].abs()
    max_z_col = z_abs.idxmax(axis=1)
    result["Max_Z_Parameter"] = max_z_col.str.replace("_Z", "", regex=False)
    result["Max_Abs_Z"] = z_abs.max(axis=1).round(2)

    def diagnose(row):
        if not row.get("Is_Outlier", False):
            return "Normal range"
        param = row["Max_Z_Parameter"]
        direction = "High" if row.get(f"{param}_Z", 0) > 0 else "Low"
        return f"Z-score based candidate: {direction} {param}"

    result["Zscore_Diagnosis"] = result.apply(diagnose, axis=1)
    return result

def status_rate_table(df):
    pivot = pd.crosstab(df["Lot_ID"], df["Pass_Fail"])
    for status in ["PASS", "WARN", "FAIL"]:
        if status not in pivot.columns:
            pivot[status] = 0
    pivot = pivot[["PASS", "WARN", "FAIL"]]
    pivot["Total"] = pivot.sum(axis=1)
    pivot["Yield_%"] = (pivot["PASS"] / pivot["Total"] * 100).round(1)
    pivot["Warn_%"] = (pivot["WARN"] / pivot["Total"] * 100).round(1)
    pivot["Fail_%"] = (pivot["FAIL"] / pivot["Total"] * 100).round(1)
    return pivot.reset_index()

def lot_summary_table(df):
    summary = df.groupby("Lot_ID").agg(
        Count=("Device_ID", "count"),
        Avg_Vth=("Vth", "mean"),
        Std_Vth=("Vth", "std"),
        Avg_Ion=("Ion", "mean"),
        Avg_Ioff=("Ioff", "mean"),
        Avg_SS=("SS", "mean"),
        Avg_Leakage=("Leakage", "mean"),
        Fail_Count=("Pass_Fail", lambda x: (x == "FAIL").sum()),
        Warn_Count=("Pass_Fail", lambda x: (x == "WARN").sum())
    ).reset_index()

    summary["Yield_%"] = (
        (summary["Count"] - summary["Fail_Count"] - summary["Warn_Count"])
        / summary["Count"] * 100
    ).round(1)
    summary["Warn_%"] = (summary["Warn_Count"] / summary["Count"] * 100).round(1)
    summary["Fail_%"] = (summary["Fail_Count"] / summary["Count"] * 100).round(1)

    return summary.round({
        "Avg_Vth": 4,
        "Std_Vth": 4,
        "Avg_Ion": 8,
        "Avg_Ioff": 12,
        "Avg_SS": 2,
        "Avg_Leakage": 10
    })

def make_agent_report(df, lot_summary, outlier_count):
    total = len(df)
    pass_count = int((df["Pass_Fail"] == "PASS").sum())
    warn_count = int((df["Pass_Fail"] == "WARN").sum())
    fail_count = int((df["Pass_Fail"] == "FAIL").sum())
    yield_rate = pass_count / total * 100 if total else 0
    warn_rate = warn_count / total * 100 if total else 0
    fail_rate = fail_count / total * 100 if total else 0

    worst_fail = lot_summary.sort_values("Fail_%", ascending=False).iloc[0]
    worst_yield = lot_summary.sort_values("Yield_%", ascending=True).iloc[0]
    high_leak_lot = lot_summary.sort_values("Avg_Leakage", ascending=False).iloc[0]
    low_ion_lot = lot_summary.sort_values("Avg_Ion", ascending=True).iloc[0]
    high_ss_lot = lot_summary.sort_values("Avg_SS", ascending=False).iloc[0]

    defect_counts = (
        df[df["Pass_Fail"] != "PASS"]["Defect_Type"]
        .value_counts()
        .head(5)
    )

    report = []
    report.append("### AI Agent 분석 리포트")
    report.append(f"- 전체 측정 샘플은 **{total:,}개**이며, 상태 분포는 PASS **{pass_count:,}개**, WARN **{warn_count:,}개**, FAIL **{fail_count:,}개**입니다.")
    report.append(f"- 전체 기준 분포는 PASS 수율 **{yield_rate:.1f}%**, WARN 비율 **{warn_rate:.1f}%**, FAIL 비율 **{fail_rate:.1f}%**입니다. 즉, PASS + WARN + FAIL = 100% 구조입니다.")
    report.append(f"- WARN은 즉시 불량은 아니지만 기준 경계에 위치해 추가 확인이 필요한 샘플로 분류했습니다.")
    report.append(f"- 이상치 탐지 기준 |Z-score| 적용 결과, 이상치 후보는 **{outlier_count:,}개**입니다.")
    report.append("- Z-score 기준은 3-sigma rule에 기반한 간단한 통계적 스크리닝입니다. 데이터가 정규분포에 가깝다면 평균 ±3σ 범위 안에 대부분의 값이 포함되므로, 이를 벗어나는 값을 우선 점검 후보로 표시합니다.")
    report.append("")
    report.append("#### 핵심 이상 경향")
    report.append(f"1. FAIL 비율이 가장 높은 Lot은 **{worst_fail['Lot_ID']}**이며 FAIL 비율은 **{worst_fail['Fail_%']:.1f}%**입니다.")
    report.append(f"2. PASS 수율이 가장 낮은 Lot은 **{worst_yield['Lot_ID']}**이며 PASS 기준 수율은 **{worst_yield['Yield_%']:.1f}%**입니다.")
    report.append(f"3. 평균 Leakage가 가장 높은 Lot은 **{high_leak_lot['Lot_ID']}**입니다. 누설전류 관련 공정 조건 또는 오염 가능성을 우선 확인하는 것이 좋습니다.")
    report.append(f"4. 평균 Ion이 가장 낮은 Lot은 **{low_ion_lot['Lot_ID']}**입니다. 채널 특성, 접촉저항, 공정 균일도 확인이 필요합니다.")
    report.append(f"5. 평균 SS가 가장 높은 Lot은 **{high_ss_lot['Lot_ID']}**입니다. 계면 품질 또는 트랩 증가 가능성을 점검해야 합니다.")
    report.append("")
    report.append("#### 주요 Defect Type 분포")
    if len(defect_counts) > 0:
        for defect, count in defect_counts.items():
            report.append(f"- {defect}: {count:,}건")
    else:
        report.append("- 비정상 Defect Type이 확인되지 않았습니다.")
    report.append("")
    report.append("#### 추천 액션")
    report.append(f"- **{worst_fail['Lot_ID']}**의 Wafer map을 먼저 확인해 위치 의존성, edge 집중도, random defect 여부를 구분합니다.")
    report.append(f"- 평균 Leakage가 높은 **{high_leak_lot['Lot_ID']}**는 누설전류 관련 공정 조건, 오염, 절연막/계면 이슈를 우선 점검합니다.")
    report.append(f"- 평균 Ion이 낮은 **{low_ion_lot['Lot_ID']}**는 접촉저항, 채널 특성, 열처리 조건 편차를 확인합니다.")
    report.append(f"- 평균 SS가 높은 **{high_ss_lot['Lot_ID']}**는 계면 품질 또는 trap 증가 가능성을 추가 확인합니다.")
    report.append("- Z-score는 각 측정값이 평균에서 표준편차 기준으로 얼마나 떨어져 있는지 나타내는 값입니다. 본 앱에서는 |Z| 기준을 1차 이상치 후보 스크리닝 용도로만 사용하며, 불량 확정 기준으로 사용하지 않습니다.")
    return "\n".join(report)

def plot_bar_status(df):
    table = pd.crosstab(df["Lot_ID"], df["Pass_Fail"])
    for status in ["PASS", "WARN", "FAIL"]:
        if status not in table.columns:
            table[status] = 0
    table = table[["PASS", "WARN", "FAIL"]]
    fig, ax = plt.subplots(figsize=(10, 4))
    table.plot(kind="bar", stacked=True, ax=ax)
    ax.set_title("Pass / Warn / Fail by Lot")
    ax.set_xlabel("Lot ID")
    ax.set_ylabel("Count")
    ax.legend(title="Status")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    return fig

def plot_wafer_map(df, lot_id, wafer_id):
    sub = df[(df["Lot_ID"] == lot_id) & (df["Wafer_ID"] == wafer_id)].copy()
    status_map = {"PASS": 0, "WARN": 1, "FAIL": 2}
    sub["Status_Code"] = sub["Pass_Fail"].map(status_map).fillna(0)

    fig, ax = plt.subplots(figsize=(5.8, 5.8))
    scatter = ax.scatter(
        sub["Die_X"],
        sub["Die_Y"],
        c=sub["Status_Code"],
        s=100,
        alpha=0.88
    )
    ax.set_title(f"Wafer Map: {wafer_id}")
    ax.set_xlabel("Die X")
    ax.set_ylabel("Die Y")
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal", adjustable="box")
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_ticks([0, 1, 2])
    cbar.set_ticklabels(["PASS", "WARN", "FAIL"])
    plt.tight_layout()
    return fig

def plot_numeric_distribution(df, col):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(pd.to_numeric(df[col], errors="coerce").dropna(), bins=35)
    ax.set_title(f"{col} Distribution")
    ax.set_xlabel(col)
    ax.set_ylabel("Count")
    plt.tight_layout()
    return fig

with st.sidebar:
    st.header("입력 데이터")
    uploaded_file = st.file_uploader("CSV 파일 업로드", type=["csv"])
    st.info("파일을 업로드하지 않으면 과제용 더미 데이터가 자동으로 실행됩니다.")
    z_threshold = st.slider("이상치 탐지 기준 |Z-score|", min_value=2.0, max_value=5.0, value=3.0, step=0.5)
    st.caption("Z-score는 측정값이 평균에서 표준편차 몇 개만큼 벗어났는지 나타냅니다. 기본값 |Z| ≥ 3은 3-sigma 기반 1차 이상치 후보 탐지 기준입니다.")
    st.markdown("---")
    st.markdown("**Made by Hwan Jin Kim**")
    st.caption("SK hynix New Member AI Agent Assignment")

df = load_data(uploaded_file)
validate_columns(df)

for col in NUMERIC_COLUMNS:
    df[col] = pd.to_numeric(df[col], errors="coerce")

outlier_df = detect_outliers(df, NUMERIC_COLUMNS)
# Use custom threshold from slider
outlier_flags = []
for col in NUMERIC_COLUMNS:
    z_col = f"{col}_Z"
    if z_col in outlier_df.columns:
        outlier_flags.append(outlier_df[z_col].abs() > z_threshold)
if outlier_flags:
    outlier_df["Is_Outlier"] = np.logical_or.reduce(outlier_flags)
else:
    outlier_df["Is_Outlier"] = False

outlier_df = add_zscore_outlier_diagnosis(outlier_df, NUMERIC_COLUMNS, z_threshold)

lot_summary = lot_summary_table(df)
status_table = status_rate_table(df)

total = len(df)
pass_count = int((df["Pass_Fail"] == "PASS").sum())
warn_count = int((df["Pass_Fail"] == "WARN").sum())
fail_count = int((df["Pass_Fail"] == "FAIL").sum())
yield_rate = pass_count / total * 100 if total else 0
warn_rate = warn_count / total * 100 if total else 0
fail_rate = fail_count / total * 100 if total else 0
outlier_count = int(outlier_df["Is_Outlier"].sum())

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Total Samples", f"{total:,}")
col2.metric("PASS Yield", f"{yield_rate:.1f}%")
col3.metric("WARN Rate", f"{warn_rate:.1f}%")
col4.metric("FAIL Rate", f"{fail_rate:.1f}%")
col5.metric("Z-score Outlier", f"{outlier_count:,}")

st.caption("PASS/WARN/FAIL은 상태 분류 기준이며, Z-score Outlier는 전기적 측정값이 평균에서 크게 벗어난 1차 점검 후보입니다.")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["AI 리포트", "Lot 분석", "Wafer Map", "도입 효과", "Raw Data"])

with tab1:
    report = make_agent_report(df, lot_summary, outlier_count)
    st.markdown(report)

with tab2:
    st.subheader("Lot별 수율 요약")
    st.dataframe(status_table, use_container_width=True)

    st.subheader("Lot별 전기적 특성 요약")
    st.dataframe(lot_summary, use_container_width=True)

    st.subheader("주요 Defect Type 분포")
    defect_dist = df[df["Pass_Fail"] != "PASS"]["Defect_Type"].value_counts().reset_index()
    defect_dist.columns = ["Defect_Type", "Count"]
    st.caption("Defect Type은 입력 데이터의 라벨을 집계한 값이며, Z-score 이상치 후보와는 별도로 표시됩니다.")
    st.dataframe(defect_dist, use_container_width=True)

    st.subheader("상태 분포 그래프")
    st.pyplot(plot_bar_status(df))

    selected_metric = st.selectbox("분포 확인 파라미터", NUMERIC_COLUMNS, index=0)
    st.pyplot(plot_numeric_distribution(df, selected_metric))

with tab3:
    st.subheader("Wafer Map")
    lot_options = sorted(df["Lot_ID"].unique())
    selected_lot = st.selectbox("Lot 선택", lot_options)
    wafer_options = sorted(df[df["Lot_ID"] == selected_lot]["Wafer_ID"].unique())
    selected_wafer = st.selectbox("Wafer 선택", wafer_options)

    st.pyplot(plot_wafer_map(df, selected_lot, selected_wafer))

    st.subheader("선택 Wafer 데이터")
    st.dataframe(
        df[(df["Lot_ID"] == selected_lot) & (df["Wafer_ID"] == selected_wafer)],
        use_container_width=True
    )

with tab4:
    st.subheader("AS-IS / TO-BE")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""
        #### AS-IS
        - 측정 CSV 확인, Lot별 수율 계산, 그래프 생성, 이상치 후보 확인을 수작업으로 수행
        - 분석자마다 확인 순서와 리포트 형식이 달라 반복 작업 시간이 증가
        - 신입 구성원이 데이터의 이상 경향을 빠르게 파악하기 어려움
        """)
    with c2:
        st.markdown("""
        #### TO-BE
        - CSV 업로드 후 수율, 이상치, Wafer Map, 엔지니어링 액션 리포트 자동 생성
        - 예시 기준 분석·요약 소요 시간 30분 → 5분 수준으로 단축 가능
        - PASS/WARN/FAIL 구조와 Z-score 기반 이상치 후보를 한 화면에서 확인
        """)
    st.markdown("""
    #### 정량 효과 예시
    - 반복 분석 리포트 작성 시간 약 **80% 이상 단축**
    - Lot별 수율/불량 경향 확인 단계 **4단계 → 1단계**로 단순화
    - 신입 구성원 기준 데이터 리뷰 진입 장벽 완화
    """)

with tab5:
    st.subheader("원본 데이터 미리보기")
    st.dataframe(df.head(300), use_container_width=True)

    st.subheader("Z-score 기반 이상치 후보")
    st.caption("아래 표는 선택한 |Z-score| 기준을 초과한 샘플입니다. Max_Z_Parameter는 가장 크게 벗어난 측정 항목이며, Zscore_Diagnosis는 Z-score 방향성을 기준으로 자동 생성된 후보 라벨입니다.")
    st.dataframe(
        outlier_df[outlier_df["Is_Outlier"] == True].head(300),
        use_container_width=True
    )
