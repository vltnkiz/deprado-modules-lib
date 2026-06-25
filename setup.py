from setuptools import setup, find_packages

setup(
    name='ml-pipeline-lib',
    version='0.1.0',
    author='vltnkiz',
    description='A library for machine learning pipelines inspired by the methods of De Prado\'s book',
    packages=find_packages(where='src'),
    package_dir={'': 'src'},
    install_requires=[
        # List your project dependencies here
    ],
    classifiers=[
        'Programming Language :: Python :: 3',
        'License :: OSI Approved :: MIT License',
        'Operating System :: OS Independent',
    ],
    python_requires='>=3.6',
)