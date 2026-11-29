# Research archive

- [Original guides and validation notes](docs/)
- [Historical experiment data and configuration snapshots](results/)
- [Historical figure exports and captions](figures/)
- [Earlier policy experiments](experimental/)

The historical figure scripts in this directory use paths relative to their own location. To inspect an archived script's options from the repository root, run `PYTHONPATH=. python archive/thesis_figures.py --help`. Some scripts regenerate files in place. Use a disposable copy when rerunning a historical workflow.

The archived results reflect earlier configurations and implementations. See the [transfer correction](docs/CHANGES.md) before comparing historical edge results with runs from the current simulator.
