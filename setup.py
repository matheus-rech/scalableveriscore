# Copyright (c) Meta Platforms, Inc. and affiliates.

from setuptools import setup, find_packages

setup(
   name="ScalableVeriScore",
   version="2.0.2",
   packages=find_packages(),
   install_requires=[
      'spacy',
      'openai',
      'anthropic',
      'tiktoken',
      'tqdm',
      'prettytable',
      'omegaconf',
      'submitit',
      'sqlitedict',
      'aiohttp',
      'quart',
      'fair-matrix[vllm_083]',
      'accelerate',
      'peft',
      'bitsandbytes>=0.45.3',
   ],
   description="Pip package for ScalableVeriScore",
   long_description=open('README.md').read(),
   long_description_content_type="text/markdown",
   classifiers=[
       "Programming Language :: Python :: 3",
       "License :: OSI Approved :: MIT License",
       "Operating System :: OS Independent",
   ],
   python_requires='>=3.9',
)
