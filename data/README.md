# T13 - Financial data

T13 will collect and clean company data, define financial features, and prepare
them for the SOM. It is currently partial: the existing loader produces daily
return vectors with dates as observations, rather than one feature vector per
company.

- [raw/](raw/README.md) is reserved for downloaded source data.
- [processed/](processed/README.md) is reserved for cleaned feature datasets.

Actual financial data files are local and ignored by Git. Keep their acquisition
and preprocessing instructions in version control. The directory READMEs and
`.gitkeep` files are tracked so the planned structure remains visible.

The starting loader is [market_data.py](../src/ksom/market_data.py). Company-level
features and their interpretation remain to implement; see the
[project plan](../docs/project-plan.md).
