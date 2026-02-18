#!/usr/bin/env bash
# install_dashboard_deps.sh — Install dependencies for the Streamlit dashboard
# Usage: bash scripts/install_dashboard_deps.sh

set -euo pipefail

echo "Installing Streamlit dashboard dependencies..."
pip3 install streamlit plotly psycopg2-binary streamlit-autorefresh pandas
echo ""
echo "Done! Run the dashboard with:"
echo "  streamlit run dashboard/app.py"
