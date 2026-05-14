#!/usr/bin/env bash
# run_dashboard.sh — launches the MHN Predictive Healthcare Intelligence Dashboard
set -e
cd "$(dirname "$0")"

echo ""
echo "╔══════════════════════════════════════════════════════════════╗"
echo "║   MHN Predictive Healthcare Intelligence Platform           ║"
echo "╚══════════════════════════════════════════════════════════════╝"
echo ""

# Check Python
python3 --version || { echo "ERROR: python3 not found"; exit 1; }

# Install / upgrade dependencies quietly
echo "Checking dependencies..."
pip install streamlit pandas numpy scikit-learn matplotlib joblib \
    --quiet --break-system-packages 2>/dev/null || true

# Run data generation if models not built
if [ ! -f "models/model_readmission.pkl" ]; then
    echo "Building models (first run)..."
    python3 generate_data.py
    python3 train_models.py
fi

echo ""
echo "  Starting dashboard at http://localhost:8501"
echo "  Press Ctrl+C to stop."
echo ""

streamlit run dashboard/app.py \
    --server.port 8501 \
    --server.headless true \
    --browser.gatherUsageStats false
