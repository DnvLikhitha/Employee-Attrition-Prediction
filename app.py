"""Workforce Attrition Analytics dashboard."""

import plotly.express as px
import streamlit as st

from models import evaluate_models
from workforce import GROUPS, SEGMENTS, add_groups, clean_employees, read_source_csv, summarize

TITLE = "Workforce Attrition Analytics"
TEAL, NAVY = "#086F77", "#142E42"
STATUS_COLORS = {"Retained": TEAL, "Left": "#C25432"}


@st.cache_data
def load_csv():
    return clean_employees(read_source_csv())


@st.cache_data
def model_results():
    return evaluate_models(load_csv())


def render_chart(figure, height=310):
    figure.update_layout(
        height=height, margin=dict(l=8, r=18, t=42 if len(figure.data) > 1 else 12, b=8),
        paper_bgcolor="#FAFCFD", plot_bgcolor="#FAFCFD",
        font=dict(color=NAVY), legend_title_text="",
        legend=dict(orientation="h", y=1.12), title_text="",
    )
    figure.update_xaxes(gridcolor="#DCE7ED", automargin=True)
    figure.update_yaxes(gridcolor="#DCE7ED", automargin=True)
    st.plotly_chart(figure, config={"displaylogo": False})


def attrition_chart(data, group):
    summary = summarize(data, group)
    label = SEGMENTS[group]
    summary[group] = summary[group].astype(str)
    if group in ("department", "job_role"):
        summary = summary.sort_values("proportion", ascending=False)
    fig = px.bar(
        summary, y=group, x="proportion", orientation="h",
        text=summary["proportion"].map("{:.1%}".format),
        hover_data={"employees": True, "attritions": True, "proportion": ":.1%"},
        labels={group: label, "proportion": "Attrition proportion",
                "employees": "Employees", "attritions": "Recorded leavers"},
        color_discrete_sequence=[TEAL],
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_xaxes(tickformat=".0%", range=[0, min(1.12, max(0.05, summary["proportion"].max() * 1.20))])
    fig.update_yaxes(title_text="", type="category", autorange="reversed", categoryorder="array",
                     categoryarray=summary[group].tolist())
    render_chart(fig, height=max(230, len(summary) * 34 + 90))


def render_insights(data):
    insights = []
    overtime = summarize(data, "over_time").set_index("over_time")
    if {"Yes", "No"}.issubset(overtime.index):
        yes, no = overtime.loc["Yes"], overtime.loc["No"]
        insights.append(
            f"**Overtime** · {yes.proportion:.1%} ({yes.attritions:,.0f}/{yes.employees:,.0f}) with "
            f"overtime versus {no.proportion:.1%} ({no.attritions:,.0f}/{no.employees:,.0f}) without."
        )
    tenure = summarize(data, "tenure_group")
    if len(tenure) > 1:
        early, later = tenure.iloc[0], tenure.iloc[-1]
        insights.append(
            f"**Company tenure** · {early.proportion:.1%} ({early.attritions:,}/{early.employees:,}) "
            f"at {early.tenure_group} versus {later.proportion:.1%} "
            f"({later.attritions:,}/{later.employees:,}) at {later.tenure_group}."
        )
    departments = summarize(data, "department")
    if len(departments) > 1 and departments["attritions"].max() > 0:
        largest = departments.loc[departments["attritions"].idxmax()]
        insights.append(
            f"**Recorded leavers** · {largest.department} had the largest count "
            f"({largest.attritions:,} of {int(data['left_company'].sum()):,} across this selection)."
        )
    if insights:
        with st.container(border=True):
            st.subheader("What stands out")
            for insight in insights:
                st.markdown(insight)
            st.caption("These comparisons are descriptive. Small groups can have volatile proportions.")


def render_workforce(data):
    total = len(data)
    left = int(data["left_company"].sum())
    metrics = {
        "Total employees": f"{total:,}", "Recorded leavers": f"{left:,}",
        "Retained employees": f"{total - left:,}",
        "Attrition proportion": f"{left / total:.1%}" if total else "—",
        "Avg. monthly salary": f"{data['monthly_income'].mean():,.0f}" if total else "—",
        "Avg. company tenure": f"{data['years_at_company'].mean():.1f} yrs" if total else "—",
    }
    for card, (label, value) in zip(st.columns(6), metrics.items()):
        card.metric(label, value, border=True)
    st.caption("Attrition proportion = recorded leavers ÷ employees in the selection. Salary is shown in dataset units.")
    if not total:
        st.info("No employees match these filters. Clear or change a filter to see results.")
        return

    st.subheader("Attrition patterns")
    departments, overtime = st.columns(2)
    with departments:
        st.markdown("**By department**")
        attrition_chart(data, "department")
    with overtime:
        st.markdown("**By overtime**")
        attrition_chart(data, "over_time")
    render_insights(data)

    other_segments = [group for group in SEGMENTS if group not in ("department", "over_time")]
    segment = st.selectbox(
        "Compare attrition by", other_segments, index=other_segments.index("tenure_group"),
        format_func=SEGMENTS.get,
    )
    attrition_chart(data, segment)

    st.subheader("Workforce profile")
    profile = data.assign(status=data["attrition"].map({"Yes": "Left", "No": "Retained"}))
    profile_labels = {"status": "Attrition status", "count": "Employees"}
    salary, demographics = st.columns(2)
    with salary:
        st.markdown("**Monthly salary distribution**")
        fig = px.histogram(
            profile, x="monthly_income", color="status", nbins=20,
            labels={**profile_labels, "monthly_income": "Monthly salary (dataset units)"},
            color_discrete_map=STATUS_COLORS, category_orders={"status": ["Retained", "Left"]},
        )
        fig.update_yaxes(title_text="Employees")
        render_chart(fig)
    with demographics:
        st.markdown("**Age distribution**")
        counts = profile.groupby(["age_group", "status"], observed=True).size().reset_index(name="count")
        fig = px.bar(
            counts, x="age_group", y="count", color="status",
            labels={**profile_labels, "age_group": "Age group"},
            color_discrete_map=STATUS_COLORS,
            category_orders={"age_group": GROUPS["age_group"][2], "status": ["Retained", "Left"]},
        )
        render_chart(fig)
    st.markdown("**Job satisfaction distribution**")
    counts = profile.groupby(["job_satisfaction", "status"]).size().reset_index(name="count")
    counts["job_satisfaction"] = counts["job_satisfaction"].astype(str)
    fig = px.bar(
        counts, x="job_satisfaction", y="count", color="status",
        labels={**profile_labels, "job_satisfaction": "Job satisfaction score"},
        color_discrete_map=STATUS_COLORS,
        category_orders={"job_satisfaction": ["1", "2", "3", "4"], "status": ["Retained", "Left"]},
    )
    render_chart(fig)


def render_models():
    st.subheader("Held-out model comparison")
    st.caption(
        "These results use one stratified 80/20 split of the bundled CSV. "
        "Workforce filters do not change the evaluation. Attrition is the positive class."
    )
    scores, matrices, importance = model_results()
    st.table(scores.map("{:.1%}".format))
    for panel, (name, matrix) in zip(st.columns(2), matrices.items()):
        with panel:
            st.markdown(f"**{name}**")
            fig = px.imshow(
                matrix, x=["Retained", "Left"], y=["Retained", "Left"], text_auto=True,
                labels={"x": "Predicted status", "y": "Actual status", "color": "Employees"},
                color_continuous_scale="Teal", zmin=0,
                zmax=max(values.max() for values in matrices.values()), aspect="auto",
            )
            render_chart(fig, height=235)
    st.caption("Recall measures the share of recorded leavers identified in the test sample.")
    st.markdown("**Random Forest feature importance**")
    fig = px.bar(
        importance.head(10).sort_values().rename_axis("Feature").reset_index(name="Importance"),
        x="Importance", y="Feature", orientation="h", color_discrete_sequence=[TEAL],
    )
    render_chart(fig, height=375)
    st.caption("Impurity-based importance describes how the forest uses features. It can favor variables with more possible split points.")


def main():
    st.set_page_config(page_title=TITLE, layout="wide")
    data = add_groups(load_csv())
    st.title(TITLE)
    st.caption("Explore where departures are concentrated across a fictional workforce snapshot.")
    st.caption("Data source · Bundled IBM HR CSV")

    st.sidebar.header("Workforce filters")
    filtered = data
    for column in ("department", "job_role", "over_time", "salary_group", "age_group"):
        values = data[column].dropna().unique()
        options = [label for label in GROUPS[column][2] if label in values] if column in GROUPS else sorted(values)
        selected = st.sidebar.multiselect(SEGMENTS[column], options, placeholder="All")
        if selected:
            filtered = filtered.loc[filtered[column].isin(selected)]
    st.sidebar.caption(f"{len(filtered):,} of {len(data):,} employees in view")
    export = filtered.drop(columns=["employee_number", "left_company"])
    st.sidebar.download_button(
        "Download filtered CSV", export.to_csv(index=False).encode("utf-8"),
        "workforce_filtered.csv", "text/csv", disabled=filtered.empty, on_click="ignore",
    )
    overview, models = st.tabs(["Workforce overview", "Model evaluation"])
    with overview:
        render_workforce(filtered)
    with models:
        render_models()


if __name__ == "__main__":
    main()
