# Reproduction guide

## Supported small example

requirements-demo.txt contains the CPU dependencies used by examples/segment_demo.py and the configuration-selection regression tests. The example creates synthetic bright disks, selects the green channel and applies the existing adaptive-threshold path with config/demo.json.

Outputs are a synthetic input, the processed result and a JSON shape/value summary. A successful run establishes that this code path is executable; it does not validate real microscopy segmentation.

## Historical collection workflow

main.py enumerates many experiment-specific JSON paths, most of which are not included. Select a configuration appropriate to your own images rather than running that historical batch unchanged.

ImageCollection accepts an image location, save location and configuration path. Its 2D and 3D segmentation calls accept an optional separate segmentation configuration. The custom-path branches now select that supplied path explicitly.

The original testingconfig.json also predates some required segmentation keys. The new demo configuration supplies the current keys. Older tests may need a matching historical environment/configuration before they pass.

## Optional viewers

napari is imported only when the 3D viewer is invoked. Mayavi is used by src/core/viewer.py. Install these separately for interactive work; they are not needed by the CPU demo or the focused tests.

requirements.txt is the original broad research dependency list, including GUI packages and loose version bounds. requirements-demo.txt is a separate, narrower environment for the supported example.

## Measurements and limitations

- Collection file discovery is not a substitute for verified Z ordering.
- Record voxel dimensions before interpreting 3D radii or distances in physical units.
- Establish ground-truth examples before reporting detection or segmentation accuracy.
- Describe overlap handling, boundary exclusions and neighbor definitions with each experiment.
- neighbors.png is an existing downstream result, not output from the synthetic demo.

The scientific processing algorithms are retained; the presentation pass adds a safe entry point and fixes selection of explicit configuration paths.
