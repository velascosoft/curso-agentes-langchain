#!/bin/bash
# Setup script for the Simple MCP project

set -e

# Evita que un VIRTUAL_ENV obsoleto o de otra ruta provoque warnings de uv
# y garantiza que el setup use el entorno del proyecto (.venv).
unset VIRTUAL_ENV

echo "🚀 Setting up ..."
echo ""

# Check if uv is installed
if ! command -v uv &> /dev/null; then
    echo "❌ uv is not installed."
    echo ""
    echo "Please install uv first:"
    echo "  curl -LsSf https://astral.sh/uv/install.sh | sh"
    echo ""
    echo "Or via pip:"
    echo "  pip install uv"
    echo ""
    exit 1
fi

echo "✅ Found uv version: $(uv --version)"
echo ""

# Sync dependencies
echo "📦 Installing dependencies..."
uv sync

# Download NLP resources
echo ""
echo "📚 Downloading NLP resources..."

echo "Downloading spaCy Spanish model..."
uv run python -m spacy download es_core_news_sm

echo "Downloading NLTK resources..."
uv run python -c "import nltk; nltk.download('stopwords')"
uv run python -c "import nltk; nltk.download('punkt_tab')"

echo ""
echo "✅ Setup complete!"
echo ""