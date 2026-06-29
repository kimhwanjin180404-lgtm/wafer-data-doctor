import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

st.set_page_config(
    page_title="Wafer Data Doctor",
    page_icon="🧪",
    layout="wide"
)

REQUIRED_COLUMNS = [
    "Lot_ID", "Wafer_ID", "Die_X", "Die_Y", "Device_ID",
    "Vth", "Ion", "Ioff", "SS", "Leakage", "Pass_Fail",
    "Defect_Type", "Measurement_Time"
]

NUMERIC_COLUMNS = ["Vth", "Ion", "Ioff", "SS", "Leakage"]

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

def status_rate_table(df):
    pivot = pd.crosstab(df["Lot_ID"], df["Pass_Fail"])
    for status in ["PASS", "WARN", "FAIL"]:
        if status not in pivot.columns:
            pivot[status] = 0
    pivot = pivot[["PASS", "WARN", "FAIL"]]
    pivot["Total"] = pivot.sum(axis=1)
    pivot["Yield_%"] = (pivot["PASS"] / pivot["Total"] * 100).round(1)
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
    report.append(f"- 전체 측정 샘플은 **{total:,}개**이며, PASS {pass_count:,}개, WARN {warn_count:,}개, FAIL {fail_count:,}개입니다.")
    report.append(f"- 전체 PASS 기준 수율은 **{yield_rate:.1f}%**, FAIL 비율은 **{fail_rate:.1f}%**입니다.")
    report.append(f"- 이상치 탐지 기준 Z-score ±3 적용 결과, 이상치 후보는 **{outlier_count:,}개**입니다.")
    report.append("")
    report.append("#### 핵심 이상 경향")
    report.append(f"1. FAIL 비율이 가장 높은 Lot은 **{worst_fail['Lot_ID']}**이며 FAIL 비율은 **{worst_fail['Fail_%']:.1f}%**입니다.")
    report.append(f"2. 수율이 가장 낮은 Lot은 **{worst_yield['Lot_ID']}**이며 PASS 기준 수율은 **{worst_yield['Yield_%']:.1f}%**입니다.")
    report.append(f"3. 평균 Leakage가 가장 높은 Lot은 **{high_leak_lot['Lot_ID']}**입니다. 누설전류 관련 공정 조건 또는 오염 가능성을 우선 확인하는 것이 좋습니다.")
    report.append(f"4. 평균 Ion이 가장 낮은 Lot은 **{low_ion_lot['Lot_ID']}**입니다. 채널 특성, 접촉저항, 공정 균일도 확인이 필요합니다.")
    report.append(f"5. 평균 SS가 가장 높은 Lot은 **{high_ss_lot['Lot_ID']}**입니다. 계면 품질 또는 트랩 증가 가능성을 점검해야 합니다.")
    report.append("")
    report.append("#### 주요 Defect Type")
    if len(defect_counts) > 0:
        for defect, count in defect_counts.items():
            report.append(f"- {defect}: {count:,}건")
    else:
        report.append("- 비정상 Defect Type이 확인되지 않았습니다.")
    report.append("")
    report.append("#### 추천 액션")
    report.append("- Fail 비율 상위 Lot의 Wafer map을 먼저 확인해 위치 의존성, edge 집중도, random defect 여부를 구분합니다.")
    report.append("- Leakage, Ioff, SS가 동시에 증가한 샘플은 절연막/계면/오염 이슈 후보로 분류해 추가 계측을 진행합니다.")
    report.append("- Ion 저하가 Lot 단위로 나타나는 경우 접촉저항, 채널 손상, 열처리 조건 편차를 우선 점검합니다.")
    report.append("- 본 리포트는 더미 데이터 기반 예시이며, 실제 사내 데이터나 내부 공정 정보는 사용하지 않았습니다.")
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

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    scatter = ax.scatter(
        sub["Die_X"],
        sub["Die_Y"],
        c=sub["Status_Code"],
        s=90,
        alpha=0.85
    )
    ax.set_title(f"Wafer Map: {wafer_id}")
    ax.set_xlabel("Die X")
    ax.set_ylabel("Die Y")
    ax.grid(True, alpha=0.3)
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

st.title("🧪 Wafer Data Doctor")
st.caption("반도체 Wafer 측정 데이터를 업로드하면 Lot별 수율, 이상치, Wafer map, 엔지니어링 액션 리포트를 자동 생성하는 AI Agent 예시입니다.")

with st.sidebar:
    st.header("입력 데이터")
    uploaded_file = st.file_uploader("CSV 파일 업로드", type=["csv"])
    st.info("파일을 업로드하지 않으면 과제용 더미 데이터가 자동으로 실행됩니다.")
    z_threshold = st.slider("이상치 탐지 기준 |Z-score|", min_value=2.0, max_value=5.0, value=3.0, step=0.5)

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

lot_summary = lot_summary_table(df)
status_table = status_rate_table(df)

total = len(df)
pass_count = int((df["Pass_Fail"] == "PASS").sum())
warn_count = int((df["Pass_Fail"] == "WARN").sum())
fail_count = int((df["Pass_Fail"] == "FAIL").sum())
yield_rate = pass_count / total * 100 if total else 0
outlier_count = int(outlier_df["Is_Outlier"].sum())

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Samples", f"{total:,}")
col2.metric("PASS Yield", f"{yield_rate:.1f}%")
col3.metric("FAIL Count", f"{fail_count:,}")
col4.metric("Outlier Candidates", f"{outlier_count:,}")

tab1, tab2, tab3, tab4 = st.tabs(["AI 리포트", "Lot 분석", "Wafer Map", "Raw Data"])

with tab1:
    report = make_agent_report(df, lot_summary, outlier_count)
    st.markdown(report)

with tab2:
    st.subheader("Lot별 수율 요약")
    st.dataframe(status_table, use_container_width=True)

    st.subheader("Lot별 전기적 특성 요약")
    st.dataframe(lot_summary, use_container_width=True)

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
    st.subheader("원본 데이터 미리보기")
    st.dataframe(df.head(300), use_container_width=True)

    st.subheader("이상치 후보")
    st.dataframe(
        outlier_df[outlier_df["Is_Outlier"] == True].head(300),
        use_container_width=True
    )
