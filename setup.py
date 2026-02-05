from setuptools import setup, find_packages

setup(
    name="geoseg",
    version="0.1",
    description="https://github.com/WangLibo1995/GeoSeg",
    author="WangLibo1995",
    packages=find_packages(),
    include_package_data=True,
    install_requires=[
        "timm==0.9.16",
        "lightning==2.0.0",
        "pytorch-lightning==2.3.0",
        "albumentations",
        "ttach",
        "numpy",
        "tqdm",
        "opencv-python",
        "scipy",
        "matplotlib",
        "einops",
        "addict",
        "ftfy",
        "regex"
    ],
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.7",
)
