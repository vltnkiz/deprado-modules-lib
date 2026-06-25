# Machine Learning Pipeline Library

This project is a library designed to facilitate the development of machine learning pipelines. It includes modules for event-driven sampling, labeling techniques, sample weight calculations, and fractional differentiation methods.

## Features

- **Event-Driven Sampling**: Implements various sampling methods such as tick bars, volume bars, and cusum filters.
- **Labeling Techniques**: Provides implementations for labeling strategies including the triple barrier method and meta labeling.
- **Sample Weights**: Contains functionalities for calculating sample weights based on criteria like label uniqueness and time decay factors.
- **Fractional Differentiation**: Implements techniques for applying fractional differentiation to time series data.

## Installation

To install the library, clone the repository and install the required dependencies:

```bash
git clone <repository-url>
cd ml-pipeline-lib
pip install -r requirements.txt
```

## Usage

### Event-Driven Sampling

```python
from ml_pipeline.sampling.event_driven import EventDrivenSampler

sampler = EventDrivenSampler()
# Use sampler methods here
```

### Labeling

```python
from ml_pipeline.labeling.labelers import TripleBarrierLabeler

labeler = TripleBarrierLabeler()
# Use labeler methods here
```

### Sample Weights

```python
from ml_pipeline.weights.sample_weights import SampleWeightCalculator

weight_calculator = SampleWeightCalculator()
# Use weight_calculator methods here
```

### Fractional Differentiation

```python
from ml_pipeline.fractional_diff.fracdiff import FractionalDifferentiator

differentiator = FractionalDifferentiator()
# Use differentiator methods here
```

## Running Tests

To run the tests for the library, use the following command:

```bash
pytest tests/
```

## Contributing

Contributions are welcome! Please open an issue or submit a pull request for any enhancements or bug fixes.

## License

This project is licensed under the MIT License. See the LICENSE file for details.