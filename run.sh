set -euo pipefail

DB_URL="https://techassessment.blob.core.windows.net/aiap23-assessment-data/online_shopping.db"
DB_PATH="data/online_shopping.db"

mkdir -p data outputs

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [ ! -f "$DB_PATH" ]; then
    echo "Database not found locally. Downloading from assessment server..."
    if command -v curl &> /dev/null; then
        curl -fL "$DB_URL" -o "$DB_PATH"
    elif command -v wget &> /dev/null; then
        wget -q "$DB_URL" -O "$DB_PATH"
    else
        echo "ERROR: Neither curl nor wget found. Cannot download database."
        exit 1
    fi
    echo "Database downloaded."
fi

mkdir -p outputs

python src/pipeline.py "$@"