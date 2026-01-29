"""TinyLLM - A minimal GPT-style language model built from scratch."""

from setuptools import setup, find_packages

setup(
    name="tinyllm",
    version="1.0.0",
    description="A minimal decoder-only transformer language model",
    author="TinyLLM Team",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.0.0",
        "numpy>=1.24.0",
        "tiktoken>=0.5.0",
        "pyyaml>=6.0",
        "tqdm>=4.65.0",
        "rich>=13.0.0",
        "click>=8.1.0",
    ],
    entry_points={
        "console_scripts": [
            "tinyllm=cli:main",
            "trainllm=cli:train",
        ],
    },
)
