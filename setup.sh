#!/bin/bash
#
# TinyLLM Setup Script
# This script creates a virtual environment and installs dependencies
#

echo "╔════════════════════════════════════════════════════════════╗"
echo "║                  TinyLLM Setup Script                      ║"
echo "╚════════════════════════════════════════════════════════════╝"
echo ""

# Check if Python is available
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 is not installed. Please install Python 3.10 or higher."
    exit 1
fi

PYTHON_VERSION=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
echo "✓ Found Python $PYTHON_VERSION"

# Create virtual environment
echo ""
echo "Creating virtual environment..."
python3 -m venv venv

if [ $? -ne 0 ]; then
    echo "❌ Failed to create virtual environment"
    exit 1
fi
echo "✓ Virtual environment created"

# Activate virtual environment
echo ""
echo "Activating virtual environment..."
source venv/bin/activate

if [ $? -ne 0 ]; then
    echo "❌ Failed to activate virtual environment"
    exit 1
fi
echo "✓ Virtual environment activated"

# Upgrade pip
echo ""
echo "Upgrading pip..."
pip install --upgrade pip --quiet

# Install requirements
echo ""
echo "Installing dependencies..."
pip install -r requirements.txt

if [ $? -ne 0 ]; then
    echo "❌ Failed to install dependencies"
    exit 1
fi
echo "✓ Dependencies installed"

# Print success message
echo ""
echo "╔════════════════════════════════════════════════════════════╗"
echo "║                   Setup Complete! ✓                        ║"
echo "╚════════════════════════════════════════════════════════════╝"
echo ""
echo "To get started:"
echo ""
echo "  1. Activate the virtual environment:"
echo "     source venv/bin/activate"
echo ""
echo "  2. Train a model on your data:"
echo "     python trainllm.py data/sample_data.txt"
echo ""
echo "  3. Start the chat interface:"
echo "     python tinyllm.py start"
echo ""
echo "For more information, see README.md"
echo ""
