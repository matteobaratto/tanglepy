# tanglepy

`tanglepy` is a Python project for generating string art from digital images.

The project implements two different approaches for reconstructing an image using straight lines connecting a set of points (or "nails") placed along a boundary:

- **a greedy algorithm**, which iteratively selects the line that provides the best improvement to the current reconstruction;
- **a Radon-transform-based approach**, which uses the Radon transform of the target image to identify suitable lines directly.

This project has been created for the PhD course [Python Fundamentals A.Y. 2025/2026](https://www.unimi.it/en/education/postgraduate-and-continuing-education-programmes/doctoral-programmes-phd/phd-courses-list/ay-2025/2026-python-fundamentals) held at University of Milan.

The implementation is inspired by the mathematical and computational approach to string art described in:

- [String Art — Possibly Wrong](https://possiblywrong.wordpress.com/2022/01/22/string-art/)
- [Vrellis — String Art](https://artof01.com/vrellis/works/knit.html)

## Installation

This project uses [`uv`](https://docs.astral.sh/uv/) for dependency management and package installation.

First, clone the repository and navigate to its root directory:

```bash
git clone <repository-url>
cd tanglepy
```

Create the project environment and install the package with:

```bash
uv sync
```

This will create the virtual environment and install the project together with its dependencies.

To activate the virtual environment:

```bash
source .venv/bin/activate
```

### Running the code 

Once the dependencies have been installed, the project can be run using uv.

```bash
uv run tanglepy path_to_config
```

If the repository contains example notebooks, they can be run from the project environment as well.

The package can also be imported directly and used as a python module:

```bash
import tanglepy
```

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

