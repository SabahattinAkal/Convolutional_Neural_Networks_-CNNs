# Contributing

Reproducible experiments, model-evaluation improvements, documentation fixes, and focused pull requests are welcome.

1. Fork the repository and branch from `main`.
2. Use Python 3.10–3.12 and install with `pip install -e ".[web]"`.
3. Run `python -m unittest discover -s tests -v`.
4. State dataset, split, seed, epochs, hardware context, and baseline when reporting model performance.
5. Include calibration and per-class metrics when changing prediction behavior.

Do not commit secrets, private images, restricted datasets, or pretrained weights whose license does not permit redistribution.
