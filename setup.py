from setuptools import setup, find_packages

setup(
    name="wuji-hand-retargeting",
    version="0.1.0",
    description="MANO hand pose to Wuji dexterous hand retargeting",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "numpy",
        "dex_retargeting",
    ],
    extras_require={
        "viz": ["matplotlib", "opencv-python"],
    },
    package_data={
        "": ["*.yml", "*.urdf", "*.STL"],
    },
)
