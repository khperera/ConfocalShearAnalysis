# Confocal microscopy: particles, stacks and microstructure

Scientific image-processing code for turning confocal image collections into particle and microstructure measurements. The implementation separates image storage/import/export, configurable 2D processing and 3D particle/neighbor analysis.

<img src="neighbors.png" width="720" alt="Archived average-neighbor plot against strain, with weight-percent series">

*Historical output: neighbor counts versus strain for several weight-percent series. This saved plot illustrates a downstream analysis; the demo below exercises only the 2D processing path.*

## Run a small CPU example

Use Python 3.11 in an isolated environment:

~~~sh
python -m venv .venv
# Activate .venv with your shell's activation command.
python -m pip install -r requirements-demo.txt
python examples/segment_demo.py
~~~

The example creates a synthetic image, runs the repository's existing ImageSegment processing with an explicit configuration, and writes input.png, processed.png and summary.json under demo-output/. No microscope data, GUI or GPU is needed.

This is an adaptive-threshold demonstration, not a particle-detection accuracy benchmark. Use a new output directory for each run:

~~~sh
python examples/segment_demo.py --output demo-output-second
~~~

## Processing architecture

~~~mermaid
flowchart TD
    A["Image files and experiment configuration"] --> B["ImageHolder / ImageCollection"]
    B --> C["2D filtering and segmentation"]
    C --> D["3D stack and particle analysis"]
    D --> E["Entity and neighbor measurements"]
    C --> F["Images and metadata exports"]
    E --> F
~~~

| Component | Purpose |
|---|---|
| [src/core/holder.py](src/core/holder.py) | Image arrays and associated metadata. |
| [src/core/collection.py](src/core/collection.py) | Collection loading, processing, stacking and export orchestration. |
| [src/core/segmentor.py](src/core/segmentor.py) | Channel selection, filters, thresholding and optional circle/blob finding. |
| [src/core/segmentor_3d.py](src/core/segmentor_3d.py) | 3D particle/entity and neighborhood analysis; optional napari visualization. |
| [src/core/exporter.py](src/core/exporter.py) | Image, metadata, plot and tabular exports. |
| [config/](config/) | Experiment-specific settings; start with demo.json for the new example. |

## Working with experimental data

Read [the reproduction guide](docs/REPRODUCIBILITY.md) before running the historical batch scripts. main.py refers to experiment configurations that are not all included. The demo provides a small supported entry point without changing those experimental settings.

For physical measurements, document voxel spacing, channel selection, slice ordering, calibration and boundary exclusions. Pixel-scale particle sizes and neighbor counts need that context before comparison across experiments.

## Checks

~~~sh
python -m unittest discover -s tests -p test_config_selection.py -v
python examples/segment_demo.py
~~~

CI runs these focused checks. Legacy tests and full 3D scientific validation have broader requirements described in the reproduction guide.

Existing data and scientific outputs are preserved. No project redistribution license is currently declared.
