# About this build

This documentation was built on **2026-12-29 19:01 UTC** from commit 51593de on branch master, for **tested 0.1.25** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.1.25) is behind the latest release on PyPI (0.1.26): `pip install tested` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 51593de2e38e2219bdc162cdc46d983f4dda2165 |
| Branch              | master                                   |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/i2mint/tested         |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | i2mint/tested                                                                 |
| Run          | 52591464522                                                                   |
| Ref          | refs/heads/master                                                             |
| Event commit | 51593de2e38e2219bdc162cdc46d983f4dda2165 (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.36  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                                         |
|---------------|-----------------------------------------|
| theme         | auto (Sphinx theme sphinxawesome_theme) |
| accent        | #006e5b                                 |
| api_generator | autosummary                             |
| ignore        | tests/, scrap/, examples/               |
| agent_outputs | true                                    |
| aggregates    | md                                      |
| ai_artifacts  | true                                    |

## Package on PyPI

Latest release: 0.1.26, newer than the documented version (0.1.25).

## Reproduce

```bash
git clone https://github.com/i2mint/tested && cd tested
git checkout 51593de2e38e2219bdc162cdc46d983f4dda2165
pip install "epythet==0.2.36"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
