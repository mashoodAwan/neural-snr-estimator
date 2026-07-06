from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="mashood-neural-snr",
    version="0.1.5",
    license="MIT",
    author="Muhammad Mashood Awan",
    author_email="mashoodawan27@gmail.com",  
    description="Blind SNR estimation for speech and voice technology pipelines. Designed for TTS, ASR, voice biometrics, and STS workflows. No clean reference file required.",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/mashoodAwan/mashood-neural-snr",
    packages=find_packages(),
    include_package_data=True,  # <--- THIS IS CRITICAL
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires='>=3.8',
    install_requires=[
        "torch>=1.9,<=2.5.1",
        "torchaudio>=0.9,<=2.5.1",
        "numpy",
        "scipy",
        "pandas",
        "deepfilternet",
        "soundfile",
        "tqdm",
                 
    ],
)