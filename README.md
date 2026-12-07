# DDH to Zarr extractor


##  Prerequisites

### System Utilities
The script relies on the following external binaries from ddhtoolbox (https://github.com/Hirlam/ddhtoolbox):
* **`ddhr`**: Used for extracting metadata (time, levels, domains) from DDH files.
* **`lfac`**: Used for extracting specific data "articles" from the files.

---

## Installation

```
uv sync
source .venv/bin/activate
python3 -m ipykernel install --user --name=urbanair-nwp
```
### On ECMWF
```
module load uv
module load python3/3.13.16-01
uv sync
```

Activate by
```
source .venv/bin/activate
```
---

## Usage

The notebook `ddh2zarr.ipynb` is used to launch the `Dask` task for parallel
execution of `ddhr` and `lfalaf`.

[Screencast From 2026-12-07 19-47-54.webm](https://github.com/user-attachments/assets/8e9acbbb-bf4f-4b33-993f-d88382526fe5)


| Variable | Description |
| :--- | :--- |
| `INPUT_DIR` | Path to the directory containing your DDH files. |
| `PATTERN` | Glob pattern to match specific files (e.g., `DHFDLDEOD*s`). |
| `OUTPUT_FILE` | Destination path for the `.zarr` output. |
| `ARTICLE_LIST` | Path to a text file containing the names of variables to extract (one per line). |
| `BATCH_SIZE` | Number of files to process per Dask chunk. |

---

## Configuration

**Prepare your Article List:** Create a file (e.g., `ddh_article_list2`) listing the DDH variables you wish to extract:
    ```text
    PPP
    VUU0
    VUU1
    VCT0
    VCT1
    ```
    etc. Check available DDH articles in each file using:
    ```bash
    lfalaf (yourddhfile)
    ```

---

##  Notes

* **Efficiency:** For very large datasets, ensure `BATCH_SIZE` is tuned to your available memory. Small batches increase overhead, while very large batches may lead to worker OOM (Out of Memory) errors.

* **Unit conversion:** This version of the script does *not* convert DDH articles to intensive qunatities.

---
## TODO:
  - Extract fluxes using half levels
  - Unit conversion (extensive -> intensive)
  - Update example plot


