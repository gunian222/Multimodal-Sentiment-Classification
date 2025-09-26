#!/usr/bin/env python3
"""
Demo script to showcase the multimodal sentiment classification project
"""

import os
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

def main():
    print("🚀 Multimodal Sentiment Classification Demo")
    print("=" * 50)

    # Check if we're in the right directory
    if not os.path.exists("requirements.txt"):
        print("❌ Please run this script from the project root directory")
        return 1

    # Check for required files
    required_files = [
        "dataset.py",
        "model.py",
        "train.py",
        "inference.py"
    ]

    missing_files = [f for f in required_files if not os.path.exists(f)]
    if missing_files:
        print(f"❌ Missing required files: {missing_files}")
        return 1

    print("✅ All required files found!")
    print("\n📋 Available Commands:")
    print("  1. Install dependencies: pip install -r requirements.txt")
    print("  2. Train the model: python train.py")
    print("  3. Run inference: python inference.py")

    print("\n📊 Project Structure:")
    for file in ["dataset.py", "model.py", "train.py", "inference.py"]:
        if os.path.exists(file):
            size = os.path.getsize(file)
            print(f"  ✅ {file} ({size} bytes)")

    print("\n🎯 Quick Start:")
    print("  python train.py    # Train the model with sample data")
    print("  python inference.py # Run predictions")

    print("\n📚 For detailed information, see README.md")

    return 0

if __name__ == "__main__":
    sys.exit(main())