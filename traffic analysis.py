import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx

# ==================================
# 1. LOAD DATA
# ==================================
df = pd.read_csv(
    "/kaggle/input/datasets/bhanupratapbiswas/website-traffic-analysis/traffic.csv"
)

print("Dataset Shape:", df.shape)

# ==================================
# 2. DATA CLEANING
# ==================================
df.columns = df.columns.str.strip()

# Remove duplicates
df.drop_duplicates(inplace=True)

# Detect date/time columns
time_cols = []

for col in df.columns:
    if "date" in col.lower() or "time" in col.lower():
        try:
            df[col] = pd.to_datetime(df[col])
            time_cols.append(col)
        except:
            pass

# Fill missing values
df.ffill(inplace=True)

# ==================================
# 3. IDENTIFY IMPORTANT COLUMNS
# ==================================
session_col = None
user_col = None
page_col = None
source_col = None
duration_col = None

for col in df.columns:

    name = col.lower()

    if "session" in name:
        session_col = col

    elif "user" in name:
        user_col = col

    elif "page" in name:
        page_col = col

    elif "source" in name or "referral" in name:
        source_col = col

    elif "duration" in name:
        duration_col = col

print("\nDetected Columns")
print("Session:", session_col)
print("User:", user_col)
print("Page:", page_col)
print("Source:", source_col)
print("Duration:", duration_col)

# ==================================
# 4. KPI CALCULATIONS
# ==================================
sessions = (
    df[session_col].nunique()
    if session_col else len(df)
)

users = (
    df[user_col].nunique()
    if user_col else "N/A"
)

avg_duration = 0

if duration_col:
    df[duration_col] = pd.to_numeric(
        df[duration_col],
        errors="coerce"
    )

    avg_duration = df[duration_col].mean()

# Bounce Rate
bounce_rate = 0

if session_col and page_col:

    page_counts = (
        df.groupby(session_col)[page_col]
        .count()
    )

    bounce_sessions = (
        page_counts == 1
    ).sum()

    bounce_rate = (
        bounce_sessions /
        len(page_counts)
    ) * 100

# Average Pages Per Session
avg_pages = 0

if session_col and page_col:

    avg_pages = (
        df.groupby(session_col)[page_col]
        .count()
        .mean()
    )

print("\n========== KPI ==========")
print("Total Sessions:", sessions)
print("Unique Users:", users)
print("Bounce Rate:", round(bounce_rate, 2), "%")
print("Average Session Duration:", round(avg_duration, 2))
print("Average Pages Per Session:", round(avg_pages, 2))

# ==================================
# 5. TOP LANDING PAGES
# ==================================
if session_col and page_col:

    landing_pages = (
        df.groupby(session_col)
        .first()[page_col]
        .value_counts()
        .head(10)
    )

    plt.figure(figsize=(10, 6))
    landing_pages.plot(kind="bar")
    plt.title("Top Landing Pages")
    plt.xlabel("Page")
    plt.ylabel("Sessions")
    plt.xticks(rotation=45)
    plt.show()

# ==================================
# 6. TOP EXIT PAGES
# ==================================
if session_col and page_col:

    exit_pages = (
        df.groupby(session_col)
        .last()[page_col]
        .value_counts()
        .head(10)
    )

    plt.figure(figsize=(10, 6))
    exit_pages.plot(kind="bar")
    plt.title("Top Exit Pages")
    plt.xlabel("Page")
    plt.ylabel("Sessions")
    plt.xticks(rotation=45)
    plt.show()

# ==================================
# 7. MOST VISITED PAGES
# ==================================
if page_col:

    top_pages = (
        df[page_col]
        .value_counts()
        .head(10)
    )

    plt.figure(figsize=(10, 6))

    sns.barplot(
        x=top_pages.values,
        y=top_pages.index
    )

    plt.title("Most Visited Pages")
    plt.xlabel("Visits")
    plt.ylabel("Page")
    plt.show()

# ==================================
# 8. TRAFFIC SOURCES
# ==================================
if source_col:

    plt.figure(figsize=(8, 8))

    df[source_col].value_counts().head(10).plot(
        kind="pie",
        autopct="%1.1f%%"
    )

    plt.title("Traffic Sources")
    plt.ylabel("")
    plt.show()

# ==================================
# 9. USER JOURNEY FLOW
# ==================================
if session_col and page_col:

    flows = []

    for sid, grp in df.groupby(session_col):

        if len(time_cols) > 0:
            grp = grp.sort_values(time_cols[0])

        pages = list(grp[page_col])

        for i in range(len(pages) - 1):
            flows.append(
                (pages[i], pages[i + 1])
            )

    if len(flows) > 0:

        flow_df = pd.DataFrame(
            flows,
            columns=["From", "To"]
        )

        top_flow = (
            flow_df.value_counts()
            .reset_index(name="Count")
            .head(20)
        )

        G = nx.DiGraph()

        for _, row in top_flow.iterrows():

            G.add_edge(
                row["From"],
                row["To"],
                weight=row["Count"]
            )

        plt.figure(figsize=(14, 10))

        pos = nx.spring_layout(
            G,
            seed=42
        )

        nx.draw(
            G,
            pos,
            with_labels=True,
            node_size=3000
        )

        plt.title("User Journey Flow")
        plt.show()

# ==================================
# 10. SESSION DURATION
# ==================================
if duration_col:

    plt.figure(figsize=(10, 6))

    sns.histplot(
        df[duration_col].dropna(),
        bins=20
    )

    plt.title("Session Duration Distribution")
    plt.xlabel("Duration")
    plt.ylabel("Frequency")
    plt.show()

# ==================================
# 11. REPORT
# ==================================
report = f"""
WEBSITE TRAFFIC ANALYSIS REPORT

Total Sessions: {sessions}
Unique Users: {users}
Bounce Rate: {round(bounce_rate,2)}%
Average Session Duration: {round(avg_duration,2)}
Average Pages Per Session: {round(avg_pages,2)}

RECOMMENDATIONS FOR ALFIDO TECH

1. Improve landing page performance.
2. Reduce bounce rate with stronger CTAs.
3. Focus on high-performing traffic sources.
4. Simplify website navigation.
5. Personalize content for better engagement.
"""

print(report)

with open(
    "Website_Traffic_Report.txt",
    "w"
) as f:
    f.write(report)

# ==================================
# 12. EXPORT CLEANED DATA
# ==================================
df.to_csv(
    "cleaned_website_traffic.csv",
    index=False
)

print("\nFiles Generated:")
print("1. Website_Traffic_Report.txt")
print("2. cleaned_website_traffic.csv")
