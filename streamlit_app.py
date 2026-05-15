import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from matplotlib.ticker import FuncFormatter

try:
    from langchain_openai import ChatOpenAI
except ImportError:
    ChatOpenAI = None


st.set_page_config(
    page_title="InsightForge BI Assistant",
    page_icon="",
    layout="wide",
)

sns.set_theme(style="whitegrid", palette="Set2")
currency_fmt = FuncFormatter(lambda x, pos: f"${x:,.0f}")


@st.cache_data
def load_data(path="sales_data.csv"):
    data = pd.read_csv(path)
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    data = data.dropna(subset=["Date", "Sales"])
    data["Month"] = data["Date"].dt.to_period("M").dt.to_timestamp()

    age_bins = [0, 25, 35, 45, 55, 100]
    age_labels = ["18-25", "26-35", "36-45", "46-55", "55+"]
    data["Age_Group"] = pd.cut(
        data["Customer_Age"],
        bins=age_bins,
        labels=age_labels,
        right=False,
    )
    return data


def build_summary(data):
    monthly_sales = data.groupby("Month", observed=False)["Sales"].sum()
    product_sales = data.groupby("Product", observed=False)["Sales"].sum()
    region_sales = data.groupby("Region", observed=False)["Sales"].sum()
    age_sales = data.groupby("Age_Group", observed=False)["Sales"].mean()

    lines = [
        "Advanced Sales Data Summary:",
        f"Total Sales: ${data['Sales'].sum():,.2f}",
        f"Average Sale: ${data['Sales'].mean():,.2f}",
        f"Median Sale: ${data['Sales'].median():,.2f}",
        f"Best Performing Month: {monthly_sales.idxmax().strftime('%Y-%m')}",
        f"Worst Performing Month: {monthly_sales.idxmin().strftime('%Y-%m')}",
        f"Top Product by Sales: {product_sales.idxmax()}",
        f"Best Performing Region: {region_sales.idxmax()}",
        f"Worst Performing Region: {region_sales.idxmin()}",
        f"Best Age Segment by Average Sale: {age_sales.idxmax()}",
    ]

    if "Customer_Satisfaction" in data.columns:
        lines.append(
            f"Average Customer Satisfaction: {data['Customer_Satisfaction'].mean():.2f}/5"
        )

    return "\n".join(lines)


def answer_question(question, data, api_key, model):
    summary = build_summary(data)

    if not api_key or ChatOpenAI is None:
        return (
            "AI mode needs an OpenAI API key and langchain-openai installed. "
            "Here is the data context I would use:\n\n"
            f"{summary}"
        )

    os.environ["OPENAI_API_KEY"] = api_key
    llm = ChatOpenAI(model=model, temperature=0.2)
    prompt = f"""
You are InsightForge, a concise Business Intelligence Assistant.
Answer the user's question using only the sales summary below.
If the answer is not supported by the summary, say what additional data is needed.

Sales summary:
{summary}

Question: {question}
Answer:
"""
    response = llm.invoke(prompt)
    return response.content if hasattr(response, "content") else str(response)


def filter_data(data):
    with st.sidebar:
        st.header("Filters")
        products = sorted(data["Product"].dropna().unique())
        regions = sorted(data["Region"].dropna().unique())

        selected_products = st.multiselect("Products", products, default=products)
        selected_regions = st.multiselect("Regions", regions, default=regions)

        min_date = data["Date"].min().date()
        max_date = data["Date"].max().date()
        date_range = st.date_input(
            "Date range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )

    if len(date_range) == 2:
        start_date, end_date = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
    else:
        start_date, end_date = data["Date"].min(), data["Date"].max()

    return data[
        data["Product"].isin(selected_products)
        & data["Region"].isin(selected_regions)
        & data["Date"].between(start_date, end_date)
    ]


def show_kpis(data):
    total_sales = data["Sales"].sum()
    avg_sale = data["Sales"].mean()
    transactions = len(data)
    satisfaction = data["Customer_Satisfaction"].mean() if "Customer_Satisfaction" in data.columns else None

    cols = st.columns(4)
    cols[0].metric("Total Sales", f"${total_sales:,.0f}")
    cols[1].metric("Average Sale", f"${avg_sale:,.2f}")
    cols[2].metric("Transactions", f"{transactions:,}")
    cols[3].metric("Avg Satisfaction", f"{satisfaction:.2f}/5" if satisfaction is not None else "N/A")


def plot_sales_trend(data):
    monthly_sales = data.groupby("Month", observed=False)["Sales"].sum().reset_index()
    monthly_sales["Rolling_3M_Sales"] = monthly_sales["Sales"].rolling(3, min_periods=1).mean()

    fig, ax = plt.subplots(figsize=(12, 5))
    sns.lineplot(data=monthly_sales, x="Month", y="Sales", marker="o", linewidth=2.5, ax=ax, label="Monthly sales")
    sns.lineplot(data=monthly_sales, x="Month", y="Rolling_3M_Sales", linewidth=2, linestyle="--", ax=ax, label="3-month average")
    ax.set_title("Sales Trends Over Time")
    ax.set_xlabel("Month")
    ax.set_ylabel("Sales")
    ax.yaxis.set_major_formatter(currency_fmt)
    ax.tick_params(axis="x", rotation=45)
    ax.legend()
    st.pyplot(fig, clear_figure=True)


def plot_product_performance(data):
    product_perf = (
        data.groupby("Product", observed=False)
        .agg(Total_Sales=("Sales", "sum"), Average_Sale=("Sales", "mean"), Transactions=("Sales", "count"))
        .sort_values("Total_Sales", ascending=False)
        .reset_index()
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.barplot(data=product_perf, x="Product", y="Total_Sales", ax=axes[0])
    axes[0].set_title("Total Sales by Product")
    axes[0].set_xlabel("Product")
    axes[0].set_ylabel("Total sales")
    axes[0].yaxis.set_major_formatter(currency_fmt)
    axes[0].tick_params(axis="x", rotation=30)

    sns.barplot(data=product_perf, x="Product", y="Average_Sale", ax=axes[1])
    axes[1].set_title("Average Sale by Product")
    axes[1].set_xlabel("Product")
    axes[1].set_ylabel("Average sale")
    axes[1].yaxis.set_major_formatter(currency_fmt)
    axes[1].tick_params(axis="x", rotation=30)
    plt.tight_layout()
    st.pyplot(fig, clear_figure=True)
    st.dataframe(product_perf, use_container_width=True)


def plot_regional_analysis(data):
    region_perf = (
        data.groupby("Region", observed=False)
        .agg(Total_Sales=("Sales", "sum"), Average_Sale=("Sales", "mean"), Transactions=("Sales", "count"))
        .sort_values("Total_Sales", ascending=False)
        .reset_index()
    )
    product_region = data.pivot_table(
        values="Sales",
        index="Region",
        columns="Product",
        aggfunc="sum",
        fill_value=0,
        observed=False,
    )

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    sns.barplot(data=region_perf, x="Region", y="Total_Sales", ax=axes[0])
    axes[0].set_title("Total Sales by Region")
    axes[0].set_xlabel("Region")
    axes[0].set_ylabel("Total sales")
    axes[0].yaxis.set_major_formatter(currency_fmt)

    sns.heatmap(product_region, annot=True, fmt=".0f", cmap="YlGnBu", linewidths=0.5, ax=axes[1])
    axes[1].set_title("Sales by Region and Product")
    axes[1].set_xlabel("Product")
    axes[1].set_ylabel("Region")
    plt.tight_layout()
    st.pyplot(fig, clear_figure=True)
    st.dataframe(region_perf, use_container_width=True)


def plot_customer_segments(data):
    age_perf = (
        data.groupby("Age_Group", observed=False)
        .agg(Total_Sales=("Sales", "sum"), Average_Sale=("Sales", "mean"), Customers=("Sales", "count"))
        .reset_index()
    )
    gender_perf = (
        data.groupby("Customer_Gender", observed=False)
        .agg(Total_Sales=("Sales", "sum"), Average_Sale=("Sales", "mean"), Customers=("Sales", "count"))
        .sort_values("Total_Sales", ascending=False)
        .reset_index()
    )

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    sns.histplot(data["Customer_Age"], bins=20, kde=True, ax=axes[0, 0])
    axes[0, 0].set_title("Customer Age Distribution")
    axes[0, 0].set_xlabel("Customer age")

    sns.barplot(data=age_perf, x="Age_Group", y="Total_Sales", ax=axes[0, 1])
    axes[0, 1].set_title("Total Sales by Age Segment")
    axes[0, 1].set_xlabel("Age segment")
    axes[0, 1].set_ylabel("Total sales")
    axes[0, 1].yaxis.set_major_formatter(currency_fmt)

    sns.barplot(data=gender_perf, x="Customer_Gender", y="Total_Sales", ax=axes[1, 0])
    axes[1, 0].set_title("Total Sales by Gender")
    axes[1, 0].set_xlabel("Customer gender")
    axes[1, 0].set_ylabel("Total sales")
    axes[1, 0].yaxis.set_major_formatter(currency_fmt)

    if "Customer_Satisfaction" in data.columns:
        sns.boxplot(data=data, x="Age_Group", y="Customer_Satisfaction", ax=axes[1, 1])
        axes[1, 1].set_title("Customer Satisfaction by Age Segment")
        axes[1, 1].set_xlabel("Age segment")
        axes[1, 1].set_ylabel("Satisfaction score")
    else:
        axes[1, 1].axis("off")
        axes[1, 1].set_title("Customer satisfaction column not available")

    plt.tight_layout()
    st.pyplot(fig, clear_figure=True)

    left, right = st.columns(2)
    left.dataframe(age_perf, use_container_width=True)
    right.dataframe(gender_perf, use_container_width=True)


def main():
    st.title("InsightForge BI Assistant")
    st.caption("Interactive sales insights, visualizations, and AI-assisted analysis")

    data = load_data()
    filtered = filter_data(data)

    if filtered.empty:
        st.warning("No rows match the current filters.")
        return

    show_kpis(filtered)

    overview_tab, viz_tab, assistant_tab, data_tab = st.tabs(
        ["Overview", "Visualizations", "AI Assistant", "Data"]
    )

    with overview_tab:
        st.subheader("Current Filter Summary")
        st.text(build_summary(filtered))
        st.subheader("Top Records")
        st.dataframe(filtered.head(25), use_container_width=True)

    with viz_tab:
        section = st.radio(
            "Visualization section",
            ["Sales trends", "Product performance", "Regional analysis", "Customer segments"],
            horizontal=True,
        )
        if section == "Sales trends":
            plot_sales_trend(filtered)
        elif section == "Product performance":
            plot_product_performance(filtered)
        elif section == "Regional analysis":
            plot_regional_analysis(filtered)
        else:
            plot_customer_segments(filtered)

    with assistant_tab:
        st.subheader("Ask the AI Assistant")
        api_key = st.text_input(
            "OpenAI API key",
            type="password",
            value=os.environ.get("OPENAI_API_KEY", ""),
        )
        model = st.selectbox("Model", ["gpt-4o-mini", "gpt-3.5-turbo"], index=0)
        question = st.chat_input("Ask about sales, products, regions, or customer segments")

        if "messages" not in st.session_state:
            st.session_state.messages = []

        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        if question:
            st.session_state.messages.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)

            answer = answer_question(question, filtered, api_key, model)
            st.session_state.messages.append({"role": "assistant", "content": answer})
            with st.chat_message("assistant"):
                st.markdown(answer)

    with data_tab:
        st.subheader("Filtered Dataset")
        st.dataframe(filtered, use_container_width=True)
        st.download_button(
            "Download filtered data",
            data=filtered.to_csv(index=False),
            file_name="filtered_sales_data.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
