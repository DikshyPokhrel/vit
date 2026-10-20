from setuptools import setup, find_packages

setup(
    name="failsafeai",
    version="0.1.0",
    description="A Safety-Gated, Uncertainty-Driven Pipeline for Robust Brain Tumor Segmentation with Missing Modalities",
    author="FailSafeAI Team",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.24.0",
        "scipy>=1.11.0",
        "scikit-learn>=1.3.0",
        "scikit-image>=0.21.0",
        "opencv-python>=4.8.0",
        "matplotlib>=3.7.0",
        "nibabel>=5.0.0",
        "tensorflow>=2.13.0",
    ],
)
