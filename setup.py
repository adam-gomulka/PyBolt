from setuptools import setup, find_packages

setup(
    name="PyBolt",
    version="0.0.1",
    author="Maxim Laletin, Michał Łukawski, Adam Gomułka",
    description="Python framework for the computation of dark matter relic density and energy distribution",
    url="https://github.com/Maxim-Laletin/PyBolt",
    packages=find_packages(include=["PyBolt", "PyBolt.*"]),
    install_requires=[
        "numpy>=2.0",
        "scipy>=1.13",
        "matplotlib",
        "tqdm",
    ],
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: Apache Software License",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.10",
)
