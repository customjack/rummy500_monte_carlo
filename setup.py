from setuptools import setup
from pybind11.setup_helpers import Pybind11Extension

setup(
    packages=["rummy"],
    ext_modules=[
        Pybind11Extension(
            "rummy.native", ["engine.cpp"], cxx_std=20, extra_compile_args=["-O3"]
        )
    ],
)
