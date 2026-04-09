# DTM Point Extraction for Engineering Design

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)

## Overview
This project automates the extraction of **45 million elevation points** from a 0.5 m resolution Digital Terrain Model (DTM) and converts them into formats used by professional engineering software:

- AutoCAD Civil 3D (PNEZD, DEM, LandXML)
- Bentley OpenRoads (XYZ, LandXML)
- Golden Software Surfer (grid .grd)
- Google Earth (KMZ)
- GIS platforms (GeoPackage, Shapefile)

The entire workflow runs in **under 15 minutes** on a standard laptop (HP EliteBook 850 G8 with 32 GB RAM, NVMe SSD).

## Problem Solved
Raw aerial survey DTMs are too large to open in Excel or standard GIS tools. This script:
- Reads a 582 MB GeoTIFF with 150 million pixels.
- Filters out NoData areas automatically.
- Uses **tiling + parallel processing** (4 cores) for speed.
- Exports to **8 industry‑standard formats** with a single command.

## Technologies
- Python 3.10+
- GDAL / Rasterio
- NumPy, Pandas
- Multiprocessing
- GeoPandas, Shapely
- SimpleKML
- SciPy

## Repository Contents
- `complete_workflow.py` – main script (run this)
- `requirements.txt` – Python dependencies
- `sample_output/` – small sample of extracted points (10,000 rows) + Google Earth screenshot
- `.gitignore` – excludes large data files

## How to Run (on your own DTM)
1. Clone this repository.
2. Install dependencies:  
   `pip install -r requirements.txt`
3. Install GDAL (see [GDAL documentation](https://gdal.org/)).
4. Place your DTM (GeoTIFF) in the project folder.
5. Edit `DTM_PATH` in the script to point to your file.
6. Run: `python complete_workflow.py`

> **Note:** The full dataset is not included due to file size. The script works with any 0.5 m DEM.

## Example Output (sampled)
- `sample_output/sample_10000_points.csv` – first 10,000 extracted points
- Google Earth visualisation (see screenshot below)

![Google Earth points](sample_output/points_visualization.png)

## Author
Dobe Oji – PGD Surveying and Geoinformatics  


## License
MIT