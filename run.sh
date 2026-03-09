set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [ ! -f "data/online_shopping.db" ]; then
    echo "ERROR: data/online_shopping.db not found."
    exit 1
fi

mkdir -p outputs

python src/pipeline.py "$@"

echo ""
echo "Pipeline complete. Results saved to outputs/"
