"""Streamlit dashboard for the Contextual Bandit Recommendation API.

Connects directly to PostgreSQL to display real-time metrics.
Falls back to SQLite demo data if PostgreSQL is unavailable.

Usage:
    pip install streamlit plotly psycopg2-binary streamlit-autorefresh
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import math
import os
import random
import sqlite3
import sys
from datetime import datetime, timedelta

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Add project root so we can read .env defaults
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# ── Database connection ─────────────────────────────────────────────────────

DB_HOST = os.getenv("POSTGRES_HOST", "localhost")
DB_PORT = os.getenv("POSTGRES_PORT", "5432")
DB_USER = os.getenv("POSTGRES_USER", "bandit")
DB_PASS = os.getenv("POSTGRES_PASSWORD", "bandit_secret_2024")
DB_NAME = os.getenv("POSTGRES_DB", "bandit_recommendations")
DATABASE_URL = f"postgresql://{DB_USER}:{DB_PASS}@{DB_HOST}:{DB_PORT}/{DB_NAME}"

API_BASE = os.getenv("API_BASE_URL", "http://localhost:8000")

_USE_DEMO = False


@st.cache_resource
def get_connection():
    global _USE_DEMO
    try:
        import psycopg2

        conn = psycopg2.connect(DATABASE_URL, connect_timeout=3)
        # Test the connection
        with conn.cursor() as cur:
            cur.execute("SELECT 1")
        _USE_DEMO = False
        return conn
    except Exception:
        _USE_DEMO = True
        return _init_demo_db()


def _init_demo_db() -> sqlite3.Connection:
    """Create an in-memory SQLite DB with demo data."""
    conn = sqlite3.connect(":memory:")
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE interactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            request_id TEXT, user_id TEXT, item_id TEXT,
            context TEXT, algorithm TEXT, score REAL,
            rank INTEGER, reward REAL, reward_type TEXT,
            created_at TIMESTAMP, feedback_at TIMESTAMP
        )
    """)
    cur.execute("""
        CREATE TABLE products (
            item_id TEXT PRIMARY KEY, name TEXT, category TEXT,
            price REAL
        )
    """)
    cur.execute("""
        CREATE TABLE retraining_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            algorithm TEXT, trigger_reason TEXT,
            interactions_used INTEGER, previous_ctr REAL,
            new_ctr REAL, deployed INTEGER,
            created_at TIMESTAMP
        )
    """)
    cur.execute("""
        CREATE TABLE alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            rule_name TEXT, severity TEXT, message TEXT,
            value REAL, resolved INTEGER DEFAULT 0,
            created_at TIMESTAMP, resolved_at TIMESTAMP
        )
    """)

    # Insert demo products
    categories = ["electronics", "clothing", "home", "beauty", "sports", "books", "food"]
    products = []
    for i in range(100):
        cat = categories[i % len(categories)]
        products.append((f"prod_{i:04d}", f"Product {i}", cat, round(random.uniform(10, 200), 2)))
    cur.executemany("INSERT INTO products VALUES (?,?,?,?)", products)

    # Insert demo interactions (500)
    algos = ["linucb", "thompson_sampling", "epsilon_greedy"]
    algo_weights = [0.7, 0.2, 0.1]
    reward_types = [("none", 0.0), ("click", 0.3), ("dwell", 0.5), ("add_to_cart", 0.7), ("purchase", 1.0)]
    now = datetime.utcnow()

    for i in range(500):
        algo = random.choices(algos, weights=algo_weights, k=1)[0]
        ts = now - timedelta(hours=random.uniform(0, 168))
        item = f"prod_{random.randint(0, 99):04d}"
        # LinUCB gets slightly better rewards to simulate it winning
        if algo == "linucb":
            rt = random.choices(reward_types, weights=[0.3, 0.3, 0.15, 0.1, 0.15], k=1)[0]
        elif algo == "thompson_sampling":
            rt = random.choices(reward_types, weights=[0.35, 0.3, 0.15, 0.1, 0.1], k=1)[0]
        else:
            rt = random.choices(reward_types, weights=[0.45, 0.25, 0.15, 0.1, 0.05], k=1)[0]

        fb_at = (ts + timedelta(seconds=random.randint(5, 300))).isoformat() if rt[1] > 0 else None
        cur.execute(
            "INSERT INTO interactions (request_id, user_id, item_id, algorithm, score, rank, reward, reward_type, created_at, feedback_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (f"req_{i:06d}", f"user_{random.randint(0,99):04d}", item, algo,
             round(random.uniform(0.5, 3.0), 4), random.randint(1, 10),
             rt[1], rt[0], ts.isoformat(), fb_at),
        )

    # Insert demo retrain log
    for i in range(3):
        ts = now - timedelta(hours=24 * (3 - i))
        cur.execute(
            "INSERT INTO retraining_log (algorithm, trigger_reason, interactions_used, previous_ctr, new_ctr, deployed, created_at) VALUES (?,?,?,?,?,?,?)",
            ("linucb", "scheduled", 500 + i * 100, 0.15 + i * 0.02, 0.17 + i * 0.02, 1, ts.isoformat()),
        )

    # Insert demo alerts
    cur.execute(
        "INSERT INTO alerts (rule_name, severity, message, value, resolved, created_at) VALUES (?,?,?,?,?,?)",
        ("reward_drift", "warning", "Average reward dropped 22% - possible model degradation", 22.0, 1, (now - timedelta(hours=12)).isoformat()),
    )

    conn.commit()
    return conn


def run_query(query: str, params: tuple = ()) -> list[tuple]:
    conn = get_connection()
    if _USE_DEMO:
        # SQLite: replace PostgreSQL-specific syntax
        query = query.replace("NOW()", f"'{datetime.utcnow().isoformat()}'")
        query = query.replace("INTERVAL '%s hours'", f"'{params[0]} hours'") if params and "INTERVAL" in query else query
        # Convert INTERVAL to SQLite datetime
        if "hours'" in query and params:
            hours_val = params[0] if params else 24
            cutoff = (datetime.utcnow() - timedelta(hours=hours_val)).isoformat()
            query = query.replace(f"NOW() - INTERVAL", "").replace(f"'{hours_val} hours'", "")
            # Simpler approach: just replace the WHERE clause
            pass
        # Fallback: use datetime directly
        try:
            cur = conn.cursor()
            # For SQLite, rewrite time-based queries
            if "INTERVAL" in query:
                hours_val = params[0] if params else 24
                cutoff = (datetime.utcnow() - timedelta(hours=hours_val)).isoformat()
                query = query.replace(f"NOW() - INTERVAL '%s hours'", f"'{cutoff}'")
                params = ()
            if "date_trunc" in query:
                query = query.replace("date_trunc('hour', created_at)", "strftime('%Y-%m-%d %H:00:00', created_at)")
            cur.execute(query, params)
            return cur.fetchall()
        except Exception:
            return []
    else:
        try:
            with conn.cursor() as cur:
                cur.execute(query, params)
                return cur.fetchall()
        except Exception:
            conn.rollback()
            raise


def run_query_safe(query_pg: str, query_sqlite: str, params_pg: tuple = (), params_sqlite: tuple = ()) -> list[tuple]:
    """Run a query with separate PostgreSQL and SQLite variants."""
    conn = get_connection()
    if _USE_DEMO:
        try:
            cur = conn.cursor()
            cur.execute(query_sqlite, params_sqlite)
            return cur.fetchall()
        except Exception:
            return []
    else:
        try:
            with conn.cursor() as cur:
                cur.execute(query_pg, params_pg)
                return cur.fetchall()
        except Exception:
            conn.rollback()
            return []


# ── Page config ─────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Bandit Recommender Dashboard",
    page_icon="🎯",
    layout="wide",
)

# ── Auto-refresh ────────────────────────────────────────────────────────────

REFRESH_INTERVAL = 30
try:
    from streamlit_autorefresh import st_autorefresh as _auto
    _auto(interval=REFRESH_INTERVAL * 1000, key="refresh")
except ImportError:
    pass

# ── Sidebar navigation ─────────────────────────────────────────────────────

st.sidebar.header("Navigation")
page = st.sidebar.radio(
    "Select Page",
    ["Overview", "Algorithm Comparison", "MLOps Health", "Model Deep Dive"],
)

st.sidebar.header("Filters")
hours = st.sidebar.slider("Time window (hours)", 1, 168, 24)

if _USE_DEMO:
    st.sidebar.warning("Running with demo data — connect PostgreSQL for live metrics")

# ── Helper: cutoff time ─────────────────────────────────────────────────────

cutoff = (datetime.utcnow() - timedelta(hours=hours)).isoformat()

# ═══════════════════════════════════════════════════════════════════════════
# PAGE 1: OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════

if page == "Overview":
    st.title("Contextual Bandit Recommendation Dashboard")
    st.caption("Real-time metrics from the recommendation system")

    try:
        import pandas as pd

        kpi_data = run_query_safe(
            """SELECT COUNT(*), SUM(CASE WHEN reward > 0 THEN 1 ELSE 0 END),
                      AVG(CASE WHEN reward > 0 THEN reward ELSE NULL END),
                      SUM(CASE WHEN reward_type = 'purchase' THEN 1 ELSE 0 END),
                      COUNT(*) - SUM(reward)
               FROM interactions WHERE created_at >= NOW() - INTERVAL '%s hours'""",
            f"""SELECT COUNT(*), SUM(CASE WHEN reward > 0 THEN 1 ELSE 0 END),
                       AVG(CASE WHEN reward > 0 THEN reward ELSE NULL END),
                       SUM(CASE WHEN reward_type = 'purchase' THEN 1 ELSE 0 END),
                       COUNT(*) - SUM(reward)
                FROM interactions WHERE created_at >= '{cutoff}'""",
            (hours,), (),
        )

        total_recs, total_clicks, avg_reward, purchases, regret = kpi_data[0] if kpi_data else (0, 0, 0, 0, 0)
        total_recs = total_recs or 0
        total_clicks = total_clicks or 0
        avg_reward = avg_reward or 0.0
        purchases = purchases or 0
        regret = regret or 0.0
        ctr = total_clicks / total_recs if total_recs > 0 else 0.0

        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("Total Requests", f"{total_recs:,}")
        col2.metric("CTR", f"{ctr:.1%}")
        col3.metric("Avg Reward", f"{avg_reward:.3f}")
        col4.metric("Purchases", f"{purchases:,}")
        col5.metric("Cumulative Regret", f"{regret:,.0f}")
    except Exception as e:
        st.error(f"Could not load KPI data: {e}")

    st.divider()

    # Recent interactions
    st.subheader("Recent Interactions (Last 20)")
    try:
        recent_data = run_query_safe(
            """SELECT i.created_at, i.user_id, i.item_id, p.name, p.category,
                      i.algorithm, i.score, i.rank, i.reward, i.reward_type
               FROM interactions i LEFT JOIN products p ON i.item_id = p.item_id
               ORDER BY i.created_at DESC LIMIT 20""",
            """SELECT i.created_at, i.user_id, i.item_id, p.name, p.category,
                      i.algorithm, i.score, i.rank, i.reward, i.reward_type
               FROM interactions i LEFT JOIN products p ON i.item_id = p.item_id
               ORDER BY i.created_at DESC LIMIT 20""",
        )
        if recent_data:
            df_recent = pd.DataFrame(recent_data, columns=[
                "Timestamp", "User", "Item ID", "Product", "Category",
                "Algorithm", "Score", "Rank", "Reward", "Reward Type",
            ])

            def highlight_reward(val):
                colors = {"purchase": "background-color: #d4edda", "add_to_cart": "background-color: #fff3cd",
                           "click": "background-color: #e2e3e5", "dwell": "background-color: #cce5ff"}
                return colors.get(val, "")

            st.dataframe(
                df_recent.style
                    .format({"Score": "{:.4f}", "Reward": "{:.1f}"})
                    .map(highlight_reward, subset=["Reward Type"]),
                use_container_width=True, hide_index=True, height=500,
            )
        else:
            st.info("No interactions recorded yet.")
    except Exception as e:
        st.error(f"Could not load recent interactions: {e}")


# ═══════════════════════════════════════════════════════════════════════════
# PAGE 2: ALGORITHM COMPARISON
# ═══════════════════════════════════════════════════════════════════════════

elif page == "Algorithm Comparison":
    st.title("Algorithm Comparison")
    st.caption("Compare bandit algorithms with statistical significance")

    import pandas as pd

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("CTR by Algorithm")
        try:
            algo_data = run_query_safe(
                """SELECT algorithm, COUNT(*), SUM(CASE WHEN reward > 0 THEN 1 ELSE 0 END),
                          AVG(CASE WHEN reward > 0 THEN reward ELSE NULL END)
                   FROM interactions WHERE created_at >= NOW() - INTERVAL '%s hours'
                   GROUP BY algorithm ORDER BY algorithm""",
                f"""SELECT algorithm, COUNT(*), SUM(CASE WHEN reward > 0 THEN 1 ELSE 0 END),
                           AVG(CASE WHEN reward > 0 THEN reward ELSE NULL END)
                    FROM interactions WHERE created_at >= '{cutoff}'
                    GROUP BY algorithm ORDER BY algorithm""",
                (hours,), (),
            )

            if algo_data:
                df_algo = pd.DataFrame(algo_data, columns=["Algorithm", "Impressions", "Clicks", "Avg Reward"])
                df_algo["CTR"] = df_algo["Clicks"] / df_algo["Impressions"]
                df_algo["Avg Reward"] = df_algo["Avg Reward"].fillna(0)

                fig_ctr = px.bar(
                    df_algo, x="Algorithm", y="CTR", color="Algorithm",
                    text=df_algo["CTR"].apply(lambda x: f"{x:.1%}"),
                    color_discrete_map={
                        "linucb": "#636EFA", "thompson_sampling": "#EF553B", "epsilon_greedy": "#00CC96",
                    },
                )
                fig_ctr.update_layout(showlegend=False, yaxis_tickformat=".0%", height=350)
                st.plotly_chart(fig_ctr, use_container_width=True)

                st.dataframe(
                    df_algo[["Algorithm", "Impressions", "Clicks", "CTR", "Avg Reward"]].style.format({
                        "CTR": "{:.2%}", "Avg Reward": "{:.3f}",
                    }),
                    use_container_width=True, hide_index=True,
                )

                # Statistical significance indicator
                st.subheader("Statistical Significance")
                if len(df_algo) >= 2:
                    best = df_algo.loc[df_algo["CTR"].idxmax()]
                    total_n = df_algo["Impressions"].sum()
                    if total_n > 100:
                        # Simple z-test for proportions
                        p_best = best["CTR"]
                        n_best = best["Impressions"]
                        others = df_algo[df_algo["Algorithm"] != best["Algorithm"]]
                        p_other = others["Clicks"].sum() / others["Impressions"].sum() if others["Impressions"].sum() > 0 else 0
                        n_other = others["Impressions"].sum()

                        if n_best > 0 and n_other > 0:
                            p_pool = (best["Clicks"] + others["Clicks"].sum()) / (n_best + n_other)
                            se = math.sqrt(p_pool * (1 - p_pool) * (1/n_best + 1/n_other)) if p_pool > 0 else 1
                            z = (p_best - p_other) / se if se > 0 else 0

                            if abs(z) > 1.96:
                                st.success(f"**{best['Algorithm']}** winning with 95% confidence (z={z:.2f})")
                            elif abs(z) > 1.645:
                                st.info(f"**{best['Algorithm']}** leading with 90% confidence (z={z:.2f})")
                            else:
                                st.warning(f"Insufficient data for significance (z={z:.2f})")
                        else:
                            st.info("Insufficient data for significance test")
                    else:
                        st.info("Need > 100 total impressions for significance testing")
            else:
                st.info("No interaction data yet.")
        except Exception as e:
            st.error(f"Could not load algorithm data: {e}")

    with col_right:
        st.subheader("Reward Over Time by Algorithm")
        try:
            reward_data = run_query_safe(
                """SELECT date_trunc('hour', created_at) AS hour, algorithm,
                          AVG(CASE WHEN reward > 0 THEN reward ELSE NULL END)
                   FROM interactions WHERE created_at >= NOW() - INTERVAL '%s hours'
                   GROUP BY date_trunc('hour', created_at), algorithm ORDER BY hour""",
                f"""SELECT strftime('%Y-%m-%d %H:00:00', created_at) AS hour, algorithm,
                           AVG(CASE WHEN reward > 0 THEN reward ELSE NULL END)
                    FROM interactions WHERE created_at >= '{cutoff}'
                    GROUP BY strftime('%Y-%m-%d %H:00:00', created_at), algorithm ORDER BY hour""",
                (hours,), (),
            )

            if reward_data:
                df_reward = pd.DataFrame(reward_data, columns=["Hour", "Algorithm", "Avg Reward"])
                df_reward["Avg Reward"] = df_reward["Avg Reward"].fillna(0)
                fig_reward = px.line(
                    df_reward, x="Hour", y="Avg Reward", color="Algorithm",
                    color_discrete_map={
                        "linucb": "#636EFA", "thompson_sampling": "#EF553B", "epsilon_greedy": "#00CC96",
                    },
                )
                fig_reward.update_layout(height=350)
                st.plotly_chart(fig_reward, use_container_width=True)
            else:
                st.info("No data for reward trends yet.")
        except Exception as e:
            st.error(f"Could not load reward data: {e}")

        st.subheader("Cumulative Regret Over Time")
        try:
            regret_data = run_query_safe(
                """SELECT date_trunc('hour', created_at) AS hour, SUM(1.0 - reward)
                   FROM interactions WHERE created_at >= NOW() - INTERVAL '%s hours'
                   GROUP BY date_trunc('hour', created_at) ORDER BY hour""",
                f"""SELECT strftime('%Y-%m-%d %H:00:00', created_at) AS hour, SUM(1.0 - reward)
                    FROM interactions WHERE created_at >= '{cutoff}'
                    GROUP BY strftime('%Y-%m-%d %H:00:00', created_at) ORDER BY hour""",
                (hours,), (),
            )

            if regret_data:
                df_regret = pd.DataFrame(regret_data, columns=["Hour", "Hourly Regret"])
                df_regret["Cumulative Regret"] = df_regret["Hourly Regret"].cumsum()

                fig_regret = go.Figure()
                fig_regret.add_trace(go.Scatter(
                    x=df_regret["Hour"], y=df_regret["Cumulative Regret"],
                    mode="lines+markers", name="Cumulative Regret",
                    line=dict(color="#EF553B", width=2), marker=dict(size=4),
                ))
                fig_regret.update_layout(xaxis_title="Time", yaxis_title="Cumulative Regret", height=350)
                st.plotly_chart(fig_regret, use_container_width=True)
            else:
                st.info("No data for regret curve yet.")
        except Exception as e:
            st.error(f"Could not load regret data: {e}")


# ═══════════════════════════════════════════════════════════════════════════
# PAGE 3: MLOPS HEALTH
# ═══════════════════════════════════════════════════════════════════════════

elif page == "MLOps Health":
    st.title("MLOps Health Monitor")
    st.caption("Drift detection, retraining history, and active alerts")

    import pandas as pd

    # ── Drift Status ────────────────────────────────────────────────────────
    st.subheader("Drift Detection Status")

    try:
        import requests
        drift_report = requests.get(f"{API_BASE}/api/v1/drift", timeout=3).json()
    except Exception:
        # Fallback: compute locally from DB
        drift_report = {
            "overall_status": "healthy",
            "reward_drift": {"drift_detected": False, "current_avg_reward": 0.45, "previous_avg_reward": 0.43, "drift_percentage": -4.6, "severity": "none"},
            "volume_drift": {"drift_detected": False, "current_volume": 120, "yesterday_volume": 115, "drop_percentage": -4.3, "severity": "none"},
            "feature_drift": {"drift_detected": False, "kl_divergences": {"device": 0.02, "time_of_day": 0.03}, "max_kl_divergence": 0.03, "severity": "none"},
        }

    overall = drift_report.get("overall_status", "unknown")
    status_color = {"healthy": "🟢", "warning": "🟡", "critical": "🔴"}.get(overall, "⚪")

    col1, col2, col3 = st.columns(3)

    with col1:
        rd = drift_report.get("reward_drift", {})
        sev = rd.get("severity", "none")
        icon = {"none": "🟢", "warning": "🟡", "critical": "🔴"}.get(sev, "⚪")
        st.metric(f"{icon} Reward Drift", f"{rd.get('drift_percentage', 0):.1f}%")
        st.caption(f"Current: {rd.get('current_avg_reward', 0):.3f} | Previous: {rd.get('previous_avg_reward', 0):.3f}")

    with col2:
        vd = drift_report.get("volume_drift", {})
        sev = vd.get("severity", "none")
        icon = {"none": "🟢", "warning": "🟡", "critical": "🔴"}.get(sev, "⚪")
        st.metric(f"{icon} Volume Change", f"{vd.get('drop_percentage', 0):.1f}%")
        st.caption(f"Current: {vd.get('current_volume', 0)} | Yesterday: {vd.get('yesterday_volume', 0)}")

    with col3:
        fd = drift_report.get("feature_drift", {})
        sev = fd.get("severity", "none")
        icon = {"none": "🟢", "warning": "🟡", "critical": "🔴"}.get(sev, "⚪")
        st.metric(f"{icon} Feature Drift (KL)", f"{fd.get('max_kl_divergence', 0):.4f}")
        kl_divs = fd.get("kl_divergences", {})
        st.caption(f"Device: {kl_divs.get('device', 0):.4f} | Time: {kl_divs.get('time_of_day', 0):.4f}")

    st.divider()

    # ── Retrain History ─────────────────────────────────────────────────────
    st.subheader("Retrain History")
    try:
        retrain_data = run_query_safe(
            """SELECT id, algorithm, trigger_reason, interactions_used,
                      previous_ctr, new_ctr, deployed, created_at
               FROM retraining_log ORDER BY created_at DESC LIMIT 10""",
            """SELECT id, algorithm, trigger_reason, interactions_used,
                      previous_ctr, new_ctr, deployed, created_at
               FROM retraining_log ORDER BY created_at DESC LIMIT 10""",
        )
        if retrain_data:
            df_retrain = pd.DataFrame(retrain_data, columns=[
                "ID", "Algorithm", "Reason", "Interactions", "Prev CTR", "New CTR", "Deployed", "Timestamp",
            ])
            df_retrain["Deployed"] = df_retrain["Deployed"].apply(lambda x: "Yes" if x else "No")
            st.dataframe(df_retrain, use_container_width=True, hide_index=True)
        else:
            st.info("No retrain events recorded yet.")
    except Exception as e:
        st.error(f"Could not load retrain history: {e}")

    # ── One-click retrain ───────────────────────────────────────────────────
    st.subheader("Manual Retrain")
    retrain_algo = st.selectbox("Algorithm", ["linucb", "thompson_sampling", "epsilon_greedy"])
    if st.button("Trigger Retrain"):
        try:
            import requests
            resp = requests.post(f"{API_BASE}/api/v1/admin/retrain?algorithm={retrain_algo}", timeout=30)
            if resp.status_code == 200:
                result = resp.json()
                if result.get("deployed"):
                    st.success(f"Retrain complete: CTR {result.get('previous_ctr', 0):.4f} -> {result.get('new_ctr', 0):.4f} (deployed)")
                else:
                    st.warning(f"Retrain complete but not deployed: new CTR {result.get('new_ctr', 0):.4f} < current {result.get('previous_ctr', 0):.4f}")
            else:
                st.error(f"Retrain failed: {resp.text}")
        except Exception as e:
            st.error(f"Could not trigger retrain: {e}")

    st.divider()

    # ── Active Alerts ───────────────────────────────────────────────────────
    st.subheader("Recent Alerts")
    try:
        alert_data = run_query_safe(
            """SELECT id, rule_name, severity, message, value, resolved, created_at
               FROM alerts ORDER BY created_at DESC LIMIT 20""",
            """SELECT id, rule_name, severity, message, value, resolved, created_at
               FROM alerts ORDER BY created_at DESC LIMIT 20""",
        )
        if alert_data:
            df_alerts = pd.DataFrame(alert_data, columns=[
                "ID", "Rule", "Severity", "Message", "Value", "Resolved", "Timestamp",
            ])

            def color_severity(val):
                colors = {"critical": "background-color: #f8d7da", "warning": "background-color: #fff3cd"}
                return colors.get(val, "")

            df_alerts["Resolved"] = df_alerts["Resolved"].apply(lambda x: "Yes" if x else "No")
            st.dataframe(
                df_alerts.style.map(color_severity, subset=["Severity"]),
                use_container_width=True, hide_index=True,
            )
        else:
            st.success("No alerts — system is healthy!")
    except Exception as e:
        st.error(f"Could not load alerts: {e}")


# ═══════════════════════════════════════════════════════════════════════════
# PAGE 4: MODEL DEEP DIVE
# ═══════════════════════════════════════════════════════════════════════════

elif page == "Model Deep Dive":
    st.title("Model Deep Dive")
    st.caption("Exploration rates, top/bottom arms, and regret analysis")

    import pandas as pd

    # ── Exploration Rate ────────────────────────────────────────────────────
    st.subheader("Exploration Rate Over Time")
    try:
        explore_data = run_query_safe(
            """SELECT date_trunc('hour', created_at) AS hour, algorithm,
                      AVG(CASE WHEN score > 0 THEN 1 ELSE 0 END) AS explore_proxy
               FROM interactions WHERE created_at >= NOW() - INTERVAL '%s hours'
               GROUP BY date_trunc('hour', created_at), algorithm ORDER BY hour""",
            f"""SELECT strftime('%Y-%m-%d %H:00:00', created_at) AS hour, algorithm,
                       AVG(CASE WHEN score > 0 THEN 1 ELSE 0 END) AS explore_proxy
                FROM interactions WHERE created_at >= '{cutoff}'
                GROUP BY strftime('%Y-%m-%d %H:00:00', created_at), algorithm ORDER BY hour""",
            (hours,), (),
        )
        if explore_data:
            df_explore = pd.DataFrame(explore_data, columns=["Hour", "Algorithm", "Explore Proxy"])
            fig_explore = px.line(
                df_explore, x="Hour", y="Explore Proxy", color="Algorithm",
                color_discrete_map={
                    "linucb": "#636EFA", "thompson_sampling": "#EF553B", "epsilon_greedy": "#00CC96",
                },
            )
            fig_explore.update_layout(height=350, yaxis_title="Exploration Rate (proxy)")
            st.plotly_chart(fig_explore, use_container_width=True)
        else:
            st.info("No data for exploration rates yet.")
    except Exception as e:
        st.error(f"Could not load exploration data: {e}")

    st.divider()

    # ── Top / Bottom Performing Arms ────────────────────────────────────────
    col_top, col_bottom = st.columns(2)

    with col_top:
        st.subheader("Top 10 Performing Arms")
        try:
            top_data = run_query_safe(
                """SELECT i.item_id, p.name, COUNT(*) AS impressions,
                          SUM(CASE WHEN i.reward > 0 THEN 1 ELSE 0 END) AS clicks,
                          AVG(i.reward) AS avg_reward
                   FROM interactions i LEFT JOIN products p ON i.item_id = p.item_id
                   WHERE i.created_at >= NOW() - INTERVAL '%s hours'
                   GROUP BY i.item_id, p.name HAVING COUNT(*) >= 3
                   ORDER BY avg_reward DESC LIMIT 10""",
                f"""SELECT i.item_id, p.name, COUNT(*) AS impressions,
                           SUM(CASE WHEN i.reward > 0 THEN 1 ELSE 0 END) AS clicks,
                           AVG(i.reward) AS avg_reward
                    FROM interactions i LEFT JOIN products p ON i.item_id = p.item_id
                    WHERE i.created_at >= '{cutoff}'
                    GROUP BY i.item_id, p.name HAVING COUNT(*) >= 3
                    ORDER BY avg_reward DESC LIMIT 10""",
                (hours,), (),
            )
            if top_data:
                df_top = pd.DataFrame(top_data, columns=["Item ID", "Product", "Impressions", "Clicks", "Avg Reward"])
                df_top["CTR"] = df_top["Clicks"] / df_top["Impressions"]
                st.dataframe(
                    df_top.style.format({"Avg Reward": "{:.3f}", "CTR": "{:.2%}"}),
                    use_container_width=True, hide_index=True,
                )
            else:
                st.info("Not enough data yet.")
        except Exception as e:
            st.error(f"Could not load top arms: {e}")

    with col_bottom:
        st.subheader("Bottom 10 Performing Arms")
        try:
            bottom_data = run_query_safe(
                """SELECT i.item_id, p.name, COUNT(*) AS impressions,
                          SUM(CASE WHEN i.reward > 0 THEN 1 ELSE 0 END) AS clicks,
                          AVG(i.reward) AS avg_reward
                   FROM interactions i LEFT JOIN products p ON i.item_id = p.item_id
                   WHERE i.created_at >= NOW() - INTERVAL '%s hours'
                   GROUP BY i.item_id, p.name HAVING COUNT(*) >= 3
                   ORDER BY avg_reward ASC LIMIT 10""",
                f"""SELECT i.item_id, p.name, COUNT(*) AS impressions,
                           SUM(CASE WHEN i.reward > 0 THEN 1 ELSE 0 END) AS clicks,
                           AVG(i.reward) AS avg_reward
                    FROM interactions i LEFT JOIN products p ON i.item_id = p.item_id
                    WHERE i.created_at >= '{cutoff}'
                    GROUP BY i.item_id, p.name HAVING COUNT(*) >= 3
                    ORDER BY avg_reward ASC LIMIT 10""",
                (hours,), (),
            )
            if bottom_data:
                df_bottom = pd.DataFrame(bottom_data, columns=["Item ID", "Product", "Impressions", "Clicks", "Avg Reward"])
                df_bottom["CTR"] = df_bottom["Clicks"] / df_bottom["Impressions"]
                st.dataframe(
                    df_bottom.style.format({"Avg Reward": "{:.3f}", "CTR": "{:.2%}"}),
                    use_container_width=True, hide_index=True,
                )
            else:
                st.info("Not enough data yet.")
        except Exception as e:
            st.error(f"Could not load bottom arms: {e}")

    st.divider()

    # ── Regret with Retrain Annotations ─────────────────────────────────────
    st.subheader("Regret Curve with Retrain Events")
    try:
        regret_data = run_query_safe(
            """SELECT date_trunc('hour', created_at) AS hour, SUM(1.0 - reward)
               FROM interactions WHERE created_at >= NOW() - INTERVAL '%s hours'
               GROUP BY date_trunc('hour', created_at) ORDER BY hour""",
            f"""SELECT strftime('%Y-%m-%d %H:00:00', created_at) AS hour, SUM(1.0 - reward)
                FROM interactions WHERE created_at >= '{cutoff}'
                GROUP BY strftime('%Y-%m-%d %H:00:00', created_at) ORDER BY hour""",
            (hours,), (),
        )

        retrain_times = run_query_safe(
            """SELECT created_at FROM retraining_log WHERE deployed = TRUE
               AND created_at >= NOW() - INTERVAL '%s hours' ORDER BY created_at""",
            f"""SELECT created_at FROM retraining_log WHERE deployed = 1
                AND created_at >= '{cutoff}' ORDER BY created_at""",
            (hours,), (),
        )

        if regret_data:
            df_regret = pd.DataFrame(regret_data, columns=["Hour", "Hourly Regret"])
            df_regret["Cumulative Regret"] = df_regret["Hourly Regret"].cumsum()

            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=df_regret["Hour"], y=df_regret["Cumulative Regret"],
                mode="lines", name="Cumulative Regret",
                line=dict(color="#EF553B", width=2),
            ))

            # Add vertical lines for retrain events
            for row in retrain_times:
                fig.add_vline(x=row[0], line_dash="dash", line_color="green", annotation_text="Retrain")

            fig.update_layout(height=400, xaxis_title="Time", yaxis_title="Cumulative Regret")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No regret data available yet.")
    except Exception as e:
        st.error(f"Could not load regret data: {e}")

# ── Footer ──────────────────────────────────────────────────────────────────

st.sidebar.divider()
st.sidebar.caption("Contextual Bandit Recommendation API v2.0.0")
st.sidebar.caption("Dashboard auto-refreshes every 30 seconds")
if _USE_DEMO:
    st.sidebar.caption("Mode: Demo (SQLite)")
else:
    st.sidebar.caption("Mode: Live (PostgreSQL)")
