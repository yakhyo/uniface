# Contributing to UniFace

Thank you for considering contributing to UniFace! We welcome contributions of all kinds.

## How to Contribute

### Reporting Issues

- Use GitHub Issues to report bugs or suggest features
- Include clear descriptions and reproducible examples
- Check existing issues before creating new ones

### Pull Requests

1. Fork the repository
2. Create a new branch for your feature
3. Write clear, documented code with type hints
4. Add tests for new functionality
5. Ensure all tests pass and pre-commit hooks are satisfied
6. Submit a pull request with a clear description

## Development Setup

We use [uv](https://docs.astral.sh/uv/) for reproducible dev installs. The committed `uv.lock` pins every transitive dependency so contributors and CI resolve to identical versions.

```bash
# Install uv (https://docs.astral.sh/uv/getting-started/installation/)
curl -LsSf https://astral.sh/uv/install.sh | sh

git clone https://github.com/yakhyo/uniface.git
cd uniface

# Sync runtime + cpu + dev extras from uv.lock (use --extra gpu instead of cpu for CUDA)
uv sync --extra cpu --extra dev
```

`uv sync` creates a project-local `.venv/` and installs everything pinned in `uv.lock`. Run commands with `uv run <cmd>` (e.g. `uv run pytest`), or activate the venv with `source .venv/bin/activate`.

### Setting Up Pre-commit Hooks

We use [pre-commit](https://pre-commit.com/) to ensure code quality and consistency. `pre-commit` is included in the `[dev]` extra, so it's already installed after `uv sync`.

```bash
# Install the git hooks
uv run pre-commit install

# (Optional) Run against all files
uv run pre-commit run --all-files
```

Once installed, pre-commit will automatically run on every commit to check:

- Code formatting and linting (Ruff)
- Security issues (Bandit)
- Notebook outputs (nbstripout) and an up-to-date `uv.lock`
- General file hygiene (trailing whitespace, YAML/TOML validity, etc.)

**Note:** All PRs are automatically checked by CI. The merge button will only be available after all checks pass.

## Code Style

This project uses [Ruff](https://docs.astral.sh/ruff/) for linting and formatting, following modern Python best practices. Pre-commit handles all formatting automatically.

### Style Guidelines

#### General Rules

- **Line length:** 120 characters maximum
- **Python version:** 3.11+ (use modern syntax)
- **Quote style:** Single quotes for strings, double quotes for docstrings

#### Type Hints

Use modern Python 3.11+ type hints (PEP 585 and PEP 604):

```python
# Preferred (modern)
def process(items: list[str], config: dict[str, int] | None = None) -> tuple[int, str]:
    ...

# Avoid (legacy)
from typing import List, Dict, Optional, Tuple
def process(items: List[str], config: Optional[Dict[str, int]] = None) -> Tuple[int, str]:
    ...
```

#### Docstrings

Use [Google-style docstrings](https://google.github.io/styleguide/pyguide.html#38-comments-and-docstrings) for all public APIs:

```python
from typing import Any

import numpy as np

from uniface import Face


def detect(self, image: np.ndarray, **kwargs: Any) -> list[Face]:
    """Detect faces in an image.

    Args:
        image: Input image as numpy array with shape (H, W, C) in BGR format.
        **kwargs: Additional detection parameters.

    Returns:
        List of detected Face objects.

    Raises:
        ValueError: If the image is empty, not 3-channel BGR, or not uint8.

    Example:
        >>> from uniface import RetinaFace
        >>> detector = RetinaFace(confidence_threshold=0.8)
        >>> faces = detector.detect(image)
        >>> print(f"Found {len(faces)} faces")
    """
```

#### Import Order

Imports are automatically sorted by Ruff with the following order:

1. **Future** imports (`from __future__ import annotations`)
2. **Standard library** (`os`, `sys`, `typing`, etc.)
3. **Third-party** (`numpy`, `cv2`, `onnxruntime`, etc.)
4. **First-party** (`uniface.*`)
5. **Local** (relative imports like `.base`, `.models`)

```python
from __future__ import annotations

import os
from typing import Any

import cv2
import numpy as np

from uniface.constants import RetinaFaceWeights
from uniface.log import Logger

from .base import BaseDetector
```

#### Code Comments

- Add comments for complex logic, magic numbers, and non-obvious behavior
- Avoid comments that merely restate the code
- Use `# TODO:` with issue links for planned improvements

```python
# RetinaFace FPN strides and corresponding anchor sizes per level
steps = [8, 16, 32]
min_sizes = [[16, 32], [64, 128], [256, 512]]

# Add small epsilon to prevent division by zero
similarity = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-5)
```

## Running Tests

```bash
# Run all tests
pytest tests/

# Run with verbose output
pytest tests/ -v

# Run specific test file
pytest tests/test_scrfd.py
```

## Verifying documentation

- Check each default, input shape, unit and comparison against the implementation and its tests.
- For a published result, link the original table beside the claim. Identify the weights, dataset,
  split, metric and evaluation settings. Mark missing information explicitly or omit the claim.
- For a local measurement, record the inputs, command, preprocessing, runtime, providers and rounding.
  Separate demo observations from benchmark results. Check code, weight and dataset terms separately.
- Run changed examples in a fresh session with representative inputs and empty results. Label snippets
  that reuse variables. Keep the quickstart and translated READMEs in sync.

Run these checks before publishing.

```bash
npm --prefix docs ci
npm --prefix docs run build
python3 tools/check_docs_links.py
```

### Translated READMEs

`README.md` is the source for `README.zh-CN.md`, `README.ko.md` and `README.uz.md`. When you change it,
update all three translations in the same pull request so their content matches the English version.
Keep the language selector at the top of each file. The first Python example in every README must match
the first Python example in `docs/quickstart.md`.

## Adding New Features

When adding a new model or feature:

1. **Create the model class** in the appropriate submodule (e.g., `uniface/detection/`)
2. **Add weight constants** to `uniface/constants.py` with URLs and SHA256 hashes
3. **Export in `__init__.py`** files at both module and package levels
4. **Write tests** in `tests/` directory
5. **Add example usage** in `tools/` or update existing notebooks
6. **Update documentation** if needed: pages live in `docs/` (a VitePress site); preview them with `cd docs && npm install && npm run dev` (Node 18 or newer)

## Examples

Example notebooks demonstrating library usage:

| Example            | Notebook                                                            |
| ------------------ | ------------------------------------------------------------------- |
| Face Detection     | [01_face_detection.ipynb](examples/01_face_detection.ipynb)         |
| Face Alignment     | [02_face_alignment.ipynb](examples/02_face_alignment.ipynb)         |
| Face Verification  | [03_face_verification.ipynb](examples/03_face_verification.ipynb)   |
| Face Search        | [04_face_search.ipynb](examples/04_face_search.ipynb)               |
| Face Analyzer      | [05_face_analyzer.ipynb](examples/05_face_analyzer.ipynb)           |
| Face Parsing       | [06_face_parsing.ipynb](examples/06_face_parsing.ipynb)             |
| Face Anonymization | [07_face_anonymization.ipynb](examples/07_face_anonymization.ipynb) |
| Gaze Estimation    | [08_gaze_estimation.ipynb](examples/08_gaze_estimation.ipynb)       |
| Face Segmentation  | [09_face_segmentation.ipynb](examples/09_face_segmentation.ipynb)   |
| Face Vector Store  | [10_face_vector_store.ipynb](examples/10_face_vector_store.ipynb)   |
| Head Pose Estimation | [11_head_pose_estimation.ipynb](examples/11_head_pose_estimation.ipynb) |
| Face Recognition   | [12_face_recognition.ipynb](examples/12_face_recognition.ipynb)     |
| Portrait Matting   | [13_portrait_matting.ipynb](examples/13_portrait_matting.ipynb)     |
| Face Attributes    | [14_face_attributes.ipynb](examples/14_face_attributes.ipynb)       |
| Face Mesh          | [15_face_mesh.ipynb](examples/15_face_mesh.ipynb)                   |

## Release Process

Releases are fully automated via GitHub Actions. Only maintainers with branch-protection bypass privileges on `main` can trigger a release.

### Cutting a release

1. List the changes under `## Unreleased` in `CHANGELOG.md`.
2. Go to **Actions → Release Pipeline → Run workflow** on GitHub and keep the branch on `main`.
3. Pick the release type. It counts from the last stable release, so from `4.5.0`:
   - `patch`: bug fixes only, releases `4.5.1`
   - `minor`: new features or models that keep existing code working, releases `4.6.0`
   - `major`: changes that break existing code, releases `5.0.0`
4. To publish a test version first, tick **Release candidate**. The number goes up on its own: the first run releases `4.6.0rc1`, the next `4.6.0rc2`. When it is ready, run again with the same release type and the box unticked to release `4.6.0`. Use a release candidate before every major release, and before a release that changes what existing models return.
5. Click **Run workflow**.

### What happens automatically

The `Release Pipeline` workflow runs all stages in sequence:

1. **Validate**: stops unless the run is on `main`, works out the version, and confirms the tag does not already exist. A stable release also needs entries under `## Unreleased` in `CHANGELOG.md`.
2. **Test**: runs the test suite on Python 3.11–3.14.
3. **Release**: updates `pyproject.toml`, `uniface/__init__.py` and `uv.lock`, renames `## Unreleased` in `CHANGELOG.md` to the version and date (stable releases only), commits `chore: Release vX.Y.Z` to `main`, creates and pushes tag `vX.Y.Z`.
4. **Publish**: builds the package, uploads to PyPI, and creates a GitHub Release with the changelog section as its notes (marked as a pre-release for release candidates).
5. **Deploy docs**: runs only for **stable** versions. Release candidates do not update the live documentation site.

### Verifying a release

- PyPI: <https://pypi.org/project/uniface/>
- GitHub Releases: <https://github.com/yakhyo/uniface/releases>
- Docs (stable only): <https://yakhyo.github.io/uniface/>

### Installing a release candidate

End users can opt in to release candidates with the `--pre` flag:

```bash
pip install uniface --pre                # latest release candidate
pip install uniface==4.6.0rc1            # specific release candidate
```

Without `--pre`, `pip install uniface` always resolves to the latest stable version.

## Questions?

Open an issue or start a discussion on GitHub.
