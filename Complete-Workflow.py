"""
Complete Workflow: DTM Point Extraction to Engineering Formats
- Examines DTM
- Creates tiles
- Extracts points in parallel
- Concatenates results
- Exports to: Civil 3D, OpenRoads, Surfer, Google Earth, GIS
- Generates reports
"""

import os
import sys
import glob
import time
import subprocess
import zipfile
import shutil
import warnings
from datetime import datetime
from multiprocessing import Pool, cpu_count

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
import geopandas as gpd
from shapely.geometry import Point
import simplekml
from scipy.interpolate import griddata
from scipy.interpolate import NearestNDInterpolator
import xml.etree.ElementTree as ET
from xml.dom import minidom

warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION - EDIT THESE PATHS
# ============================================================================

# Path to your DTM file
DTM_PATH = r"C:\Users\Lenovo\Documents\DOBE\joe\mulumba\DTM_05m.tif"

# Output directory (all results will be saved here)
OUTPUT_DIR = r"C:\Users\Lenovo\Documents\DOBE\joe\mulumba\output"

# Project name (used for file naming)
PROJECT_NAME = "DTM_05m_Extraction"

# Project description
PROJECT_DESCRIPTION = "Digital Terrain Model from Aerial Survey - 0.5m Resolution"

# Coordinate system EPSG code (from your DTM)
EPSG_CODE = 32632  # UTM Zone 32N

# Tile size in pixels (2000x2000 = 4M points per tile)
TILE_SIZE = 2000

# Grid size for Surfer (100x100 = 10,000 cells)
GRID_SIZE = 100

# Sample size for KML (points for Google Earth)
KML_SAMPLE_SIZE = 10000

# Sample size for Shapefile
SHP_SAMPLE_SIZE = 500000

# ============================================================================
# FOLDER STRUCTURE
# ============================================================================

FOLDERS = {
    'civil3d': '01_AutoCAD_Civil3D',
    'bentley': '02_Bentley_OpenRoads',
    'surfer': '03_Golden_Software_Surfer',
    'google_earth': '04_Google_Earth',
    'gis': '05_GIS_Formats',
    'csv': '06_CSV_Original',
    'reports': '07_Reports_Documentation',
}

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def create_folders():
    """Create all output folders"""
    for folder_path in FOLDERS.values():
        full_path = os.path.join(OUTPUT_DIR, folder_path)
        os.makedirs(full_path, exist_ok=True)
    print("✓ All folders created")

def log_message(msg, level="INFO"):
    """Print timestamped message"""
    timestamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{timestamp}] {msg}")

def get_dtm_info():
    """Examine DTM and return statistics"""
    log_message("Examining DTM...")
    
    if not os.path.exists(DTM_PATH):
        raise FileNotFoundError(f"DTM not found: {DTM_PATH}")
    
    with rasterio.open(DTM_PATH) as src:
        width = src.width
        height = src.height
        total_pixels = width * height
        xres = src.res[0]
        yres = src.res[1]
        bounds = src.bounds
        nodata = src.nodata
        crs = src.crs
        
        info = {
            'width': width,
            'height': height,
            'total_pixels': total_pixels,
            'resolution_x': xres,
            'resolution_y': yres,
            'xmin': bounds.left,
            'ymin': bounds.bottom,
            'xmax': bounds.right,
            'ymax': bounds.top,
            'nodata': nodata,
            'crs': crs,
            'file_size_mb': os.path.getsize(DTM_PATH) / (1024**2)
        }
        
        log_message(f"  Dimensions: {width:,} × {height:,}")
        log_message(f"  Total pixels: {total_pixels:,}")
        log_message(f"  File size: {info['file_size_mb']:.1f} MB")
        
        return info

def create_tiles():
    """Create tiles using GDAL"""
    log_message("Creating tiles...")
    
    tiles_dir = os.path.join(OUTPUT_DIR, "temp_tiles")
    os.makedirs(tiles_dir, exist_ok=True)
    
    cmd = [
        'gdal_retile.py', '-v',
        '-targetDir', tiles_dir,
        '-ps', str(TILE_SIZE), str(TILE_SIZE),
        DTM_PATH
    ]
    
    subprocess.run(cmd, check=True)
    
    tiles = sorted(glob.glob(os.path.join(tiles_dir, "*.tif")))
    log_message(f"  Created {len(tiles)} tiles")
    
    return tiles_dir, tiles

def extract_tile(tile_info):
    """Extract points from a single tile (called by parallel pool)"""
    tile_path, output_path = tile_info
    
    try:
        with rasterio.open(tile_path) as src:
            data = src.read(1)
            if src.nodata is not None:
                valid_mask = data != src.nodata
            else:
                valid_mask = np.ones_like(data, dtype=bool)
            
            rows, cols = np.where(valid_mask)
            
            if len(rows) == 0:
                return None
            
            xs, ys = src.xy(rows, cols)
            df = pd.DataFrame({
                'x': xs,
                'y': ys,
                'z': data[rows, cols]
            })
            df.to_csv(output_path, index=False)
            
        return output_path
        
    except Exception as e:
        print(f"  Error processing {tile_path}: {e}")
        return None

def extract_points_parallel(tiles_dir, tiles):
    """Extract points from all tiles in parallel"""
    log_message("Extracting points in parallel...")
    
    csv_dir = os.path.join(OUTPUT_DIR, "temp_csv")
    os.makedirs(csv_dir, exist_ok=True)
    
    tile_jobs = []
    for i, tile in enumerate(tiles):
        output_csv = os.path.join(csv_dir, f"tile_{i:04d}.csv")
        tile_jobs.append((tile, output_csv))
    
    num_workers = min(cpu_count(), 4)
    log_message(f"  Using {num_workers} workers")
    
    start_time = time.time()
    
    with Pool(num_workers) as pool:
        results = pool.map(extract_tile, tile_jobs)
    
    elapsed = time.time() - start_time
    log_message(f"  Extraction completed in {elapsed/60:.1f} minutes")
    
    successful = [r for r in results if r is not None]
    log_message(f"  Successfully processed {len(successful)} of {len(tiles)} tiles")
    
    return csv_dir, successful

def concatenate_csvs(csv_files):
    """Combine all CSV files into one"""
    log_message("Concatenating CSV files...")
    
    final_csv = os.path.join(OUTPUT_DIR, "all_points.csv")
    
    with open(final_csv, 'w') as outfile:
        outfile.write("x,y,z\n")
        for i, csv_file in enumerate(csv_files):
            if i % 10 == 0 and i > 0:
                log_message(f"  Processed {i}/{len(csv_files)} files")
            
            with open(csv_file, 'r') as infile:
                next(infile, None)
                outfile.write(infile.read())
    
    # Count points
    with open(final_csv, 'r') as f:
        point_count = sum(1 for _ in f) - 1
    
    file_size_gb = os.path.getsize(final_csv) / (1024**3)
    log_message(f"  Total points: {point_count:,}")
    log_message(f"  File size: {file_size_gb:.2f} GB")
    
    return final_csv, point_count

def load_points(csv_path):
    """Load points from CSV (with memory optimization)"""
    log_message("Loading points for processing...")
    
    # First, get total count and bounds
    df_sample = pd.read_csv(csv_path, nrows=100000)
    x_min = df_sample['x'].min()
    x_max = df_sample['x'].max()
    y_min = df_sample['y'].min()
    y_max = df_sample['y'].max()
    
    log_message(f"  Bounds: X [{x_min:.2f}, {x_max:.2f}], Y [{y_min:.2f}, {y_max:.2f}]")
    
    # Load full data
    df = pd.read_csv(csv_path)
    log_message(f"  Loaded {len(df):,} points")
    log_message(f"  Elevation range: {df['z'].min():.2f} to {df['z'].max():.2f} m")
    
    return df, x_min, x_max, y_min, y_max

# ============================================================================
# EXPORT FUNCTIONS
# ============================================================================

def export_civil3d(df, x_min, x_max, y_min, y_max):
    """Export to AutoCAD Civil 3D formats"""
    log_message("Exporting to AutoCAD Civil 3D...")
    
    civil_dir = os.path.join(OUTPUT_DIR, FOLDERS['civil3d'])
    
    # 1. PNEZD points file
    pnezd_path = os.path.join(civil_dir, f"{PROJECT_NAME}_points.pnt")
    with open(pnezd_path, 'w') as f:
        f.write("# PNEZD - Point Number, Northing (Y), Easting (X), Elevation, Description\n")
        f.write(f"# Project: {PROJECT_NAME}\n")
        f.write(f"# Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"# Coordinate System: UTM Zone 32N (EPSG:{EPSG_CODE})\n")
        f.write("# Units: Meters\n")
        f.write("# Columns: POINT_NUMBER,NORTHING,EASTING,ELEVATION,DESCRIPTION\n\n")
        
        for i, row in df.iterrows():
            if i % 5000000 == 0 and i > 0:
                log_message(f"    Written {i:,} points")
            f.write(f"{i+1},{row['y']:.3f},{row['x']:.3f},{row['z']:.3f},SPOT_HEIGHT\n")
    
    log_message(f"  PNEZD points: {pnezd_path}")
    
    # 2. DEM file (ASCII grid)
    dem_path = os.path.join(civil_dir, f"{PROJECT_NAME}_dem.dem")
    
    x_grid = np.linspace(x_min, x_max, GRID_SIZE)
    y_grid = np.linspace(y_min, y_max, GRID_SIZE)
    X, Y = np.meshgrid(x_grid, y_grid)
    
    points = df[['x', 'y']].values
    values = df['z'].values
    Z = griddata(points, values, (X, Y), method='linear')
    
    if np.any(np.isnan(Z)):
        valid_mask = ~np.isnan(Z)
        if np.any(valid_mask):
            nn = NearestNDInterpolator(np.column_stack((X[valid_mask].ravel(), Y[valid_mask].ravel())), Z[valid_mask].ravel())
            Z[np.isnan(Z)] = nn(X[np.isnan(Z)], Y[np.isnan(Z)])
    
    with open(dem_path, 'w') as f:
        f.write("ncols         " + str(GRID_SIZE) + "\n")
        f.write("nrows         " + str(GRID_SIZE) + "\n")
        f.write("xllcorner     " + f"{x_min:.3f}" + "\n")
        f.write("yllcorner     " + f"{y_min:.3f}" + "\n")
        f.write("cellsize      " + f"{(x_max - x_min) / GRID_SIZE:.3f}" + "\n")
        f.write("NODATA_value  -9999\n")
        
        for j in range(GRID_SIZE - 1, -1, -1):
            for i in range(GRID_SIZE):
                f.write(f"{Z[i, j]:.2f} ")
            f.write("\n")
    
    log_message(f"  DEM file: {dem_path}")
    
    # 3. LandXML
    landxml_path = os.path.join(civil_dir, f"{PROJECT_NAME}_dtm.landxml")
    
    root = ET.Element("LandXML", version="1.2")
    root.set("xmlns", "http://www.landxml.org/schema/LandXML-1.2")
    
    units = ET.SubElement(root, "Units")
    ET.SubElement(units, "Metric", areaUnit="squareMeter", linearUnit="meter", volumeUnit="cubicMeter")
    
    project = ET.SubElement(root, "Project", name=PROJECT_NAME, desc=PROJECT_DESCRIPTION)
    ET.SubElement(project, "FileInfo", timeStamp=datetime.now().isoformat())
    
    surfaces = ET.SubElement(root, "Surfaces")
    surface = ET.SubElement(surfaces, "Surface", name=f"{PROJECT_NAME}_DTM")
    definition = ET.SubElement(surface, "Definition", surfType="TIN")
    
    # Sample points for LandXML (to keep file size manageable)
    sample_size = min(10000, len(df))
    sample_indices = np.linspace(0, len(df)-1, sample_size, dtype=int)
    df_sample = df.iloc[sample_indices]
    
    pnts = ET.SubElement(definition, "Pnts")
    for i, row in df_sample.iterrows():
        pnt = ET.SubElement(pnts, "P", id=f"P{i+1}")
        ET.SubElement(pnt, "C").text = f"{row['x']:.3f} {row['y']:.3f} {row['z']:.3f}"
    
    xml_str = minidom.parseString(ET.tostring(root)).toprettyxml(indent="  ")
    with open(landxml_path, 'w') as f:
        f.write(xml_str)
    
    log_message(f"  LandXML: {landxml_path}")
    
    # README
    with open(os.path.join(civil_dir, "README_Civil3D.txt"), 'w') as f:
        f.write("AUTOCAD CIVIL 3D IMPORT INSTRUCTIONS\n\n")
        f.write("Files:\n")
        f.write(f"  • {PROJECT_NAME}_points.pnt - PNEZD points file\n")
        f.write(f"  • {PROJECT_NAME}_dem.dem - DEM file\n")
        f.write(f"  • {PROJECT_NAME}_dtm.landxml - LandXML surface\n\n")
        f.write("Import:\n")
        f.write("  1. Points: Insert → Points → Create from File\n")
        f.write("  2. DEM: Home → Create Surface → From DEM\n")
        f.write("  3. LandXML: Insert → Import → LandXML\n")

def export_bentley(df, landxml_path):
    """Export to Bentley OpenRoads formats"""
    log_message("Exporting to Bentley OpenRoads...")
    
    bentley_dir = os.path.join(OUTPUT_DIR, FOLDERS['bentley'])
    
    # Copy LandXML
    shutil.copy2(landxml_path, os.path.join(bentley_dir, f"{PROJECT_NAME}_dtm.landxml"))
    log_message(f"  LandXML copied")
    
    # XYZ points file
    xyz_path = os.path.join(bentley_dir, f"{PROJECT_NAME}_points.txt")
    with open(xyz_path, 'w') as f:
        f.write("# OpenRoads Designer Point File\n")
        f.write(f"# Project: {PROJECT_NAME}\n")
        f.write(f"# Date: {datetime.now().strftime('%Y-%m-%d')}\n")
        f.write("# Format: X Y Z\n\n")
        
        for i, row in df.iterrows():
            if i % 5000000 == 0 and i > 0:
                log_message(f"    Written {i:,} points")
            f.write(f"{row['x']:.3f} {row['y']:.3f} {row['z']:.3f}\n")
    
    log_message(f"  XYZ points: {xyz_path}")
    
    # README
    with open(os.path.join(bentley_dir, "README_OpenRoads.txt"), 'w') as f:
        f.write("BENTLEY OPENROADS IMPORT INSTRUCTIONS\n\n")
        f.write(f"Files:\n")
        f.write(f"  • {PROJECT_NAME}_dtm.landxml - LandXML surface\n")
        f.write(f"  • {PROJECT_NAME}_points.txt - XYZ points\n\n")
        f.write("Import:\n")
        f.write("  1. LandXML: Terrain → Import → LandXML\n")
        f.write("  2. Points: Terrain → Create from Points\n")

def export_surfer(df, x_min, x_max, y_min, y_max):
    """Export to Golden Software Surfer formats"""
    log_message("Exporting to Golden Software Surfer...")
    
    surfer_dir = os.path.join(OUTPUT_DIR, FOLDERS['surfer'])
    
    # Create grid
    x_grid = np.linspace(x_min, x_max, GRID_SIZE)
    y_grid = np.linspace(y_min, y_max, GRID_SIZE)
    X, Y = np.meshgrid(x_grid, y_grid)
    
    # Subsampling for grid interpolation
    subsample_size = min(1000000, len(df))
    step = max(1, len(df) // subsample_size)
    df_subsample = df.iloc[::step]
    
    points = df_subsample[['x', 'y']].values
    values = df_subsample['z'].values
    Z = griddata(points, values, (X, Y), method='linear')
    
    if np.any(np.isnan(Z)):
        valid_mask = ~np.isnan(Z)
        if np.any(valid_mask):
            nn = NearestNDInterpolator(np.column_stack((X[valid_mask].ravel(), Y[valid_mask].ravel())), Z[valid_mask].ravel())
            Z[np.isnan(Z)] = nn(X[np.isnan(Z)], Y[np.isnan(Z)])
    
    # Binary grid
    binary_path = os.path.join(surfer_dir, f"{PROJECT_NAME}_grid.grd")
    with open(binary_path, 'wb') as f:
        f.write(b'DSBB')
        f.write(np.array([GRID_SIZE], dtype=np.int32).tobytes())
        f.write(np.array([GRID_SIZE], dtype=np.int32).tobytes())
        f.write(np.array([x_min], dtype=np.float64).tobytes())
        f.write(np.array([x_max], dtype=np.float64).tobytes())
        f.write(np.array([y_min], dtype=np.float64).tobytes())
        f.write(np.array([y_max], dtype=np.float64).tobytes())
        f.write(Z.T.flatten().astype(np.float64).tobytes())
    
    log_message(f"  Binary grid: {binary_path}")
    
    # ASCII grid
    ascii_path = os.path.join(surfer_dir, f"{PROJECT_NAME}_grid_ascii.grd")
    with open(ascii_path, 'w') as f:
        f.write("DSAA\n")
        f.write(f"{GRID_SIZE} {GRID_SIZE}\n")
        f.write(f"{x_min:.6f} {x_max:.6f}\n")
        f.write(f"{y_min:.6f} {y_max:.6f}\n")
        f.write(f"{np.nanmin(Z):.6f} {np.nanmax(Z):.6f}\n")
        for j in range(GRID_SIZE):
            for i in range(GRID_SIZE):
                f.write(f"{Z[i, j]:.6f} ")
            f.write("\n")
    
    log_message(f"  ASCII grid: {ascii_path}")
    
    # Grid points CSV
    grid_points = []
    for i in range(GRID_SIZE):
        for j in range(GRID_SIZE):
            if not np.isnan(Z[i, j]):
                grid_points.append([x_grid[i], y_grid[j], Z[i, j]])
    
    grid_df = pd.DataFrame(grid_points, columns=['x', 'y', 'z'])
    grid_df.to_csv(os.path.join(surfer_dir, f"{PROJECT_NAME}_grid_points.csv"), index=False)
    log_message(f"  Grid points: {len(grid_df):,}")
    
    # README
    with open(os.path.join(surfer_dir, "README_Surfer.txt"), 'w') as f:
        f.write("GOLDEN SOFTWARE SURFER IMPORT INSTRUCTIONS\n\n")
        f.write(f"Files:\n")
        f.write(f"  • {PROJECT_NAME}_grid.grd - Binary grid (recommended)\n")
        f.write(f"  • {PROJECT_NAME}_grid_ascii.grd - ASCII grid\n")
        f.write(f"  • {PROJECT_NAME}_grid_points.csv - Grid points\n\n")
        f.write("Import:\n")
        f.write("  1. File → Open → Select .grd file\n")
        f.write("  2. Grid → Contour Map → New Contour Map\n")

def export_google_earth(df):
    """Export to Google Earth KML/KMZ"""
    log_message("Exporting to Google Earth...")
    
    google_dir = os.path.join(OUTPUT_DIR, FOLDERS['google_earth'])
    
    # Function to convert UTM to WGS84
    import pyproj
    utm = pyproj.Proj(proj='utm', zone=32, ellps='WGS84', north=True)
    wgs84 = pyproj.Proj(proj='latlong', datum='WGS84', ellps='WGS84')
    transformer = pyproj.Transformer.from_proj(utm, wgs84)
    
    # Sample points
    sample_indices = np.linspace(0, len(df)-1, KML_SAMPLE_SIZE, dtype=int)
    df_sample = df.iloc[sample_indices]
    
    kml = simplekml.Kml(name=f"{PROJECT_NAME} - Elevation Points")
    
    for i, row in df_sample.iterrows():
        lon, lat = transformer.transform(row['x'], row['y'])
        point = kml.newpoint(name=f"Point {i+1}")
        point.coords = [(lon, lat, row['z'])]
        point.altitudemode = simplekml.AltitudeMode.absolute
    
    kml_path = os.path.join(google_dir, f"{PROJECT_NAME}_points.kml")
    kmz_path = os.path.join(google_dir, f"{PROJECT_NAME}_points.kmz")
    
    kml.save(kml_path)
    
    with zipfile.ZipFile(kmz_path, 'w', zipfile.ZIP_DEFLATED) as kmz:
        kmz.write(kml_path, 'doc.kml')
    
    log_message(f"  KMZ: {kmz_path} ({KML_SAMPLE_SIZE:,} points)")
    
    # README
    with open(os.path.join(google_dir, "README_GoogleEarth.txt"), 'w') as f:
        f.write("GOOGLE EARTH IMPORT INSTRUCTIONS\n\n")
        f.write(f"Files:\n")
        f.write(f"  • {PROJECT_NAME}_points.kmz - KMZ file (recommended)\n")
        f.write(f"  • {PROJECT_NAME}_points.kml - KML file\n\n")
        f.write(f"Contains {KML_SAMPLE_SIZE:,} sampled points.\n\n")
        f.write("Import:\n")
        f.write("  1. Double-click the .kmz file to open in Google Earth\n")
        f.write("  2. Click on any point to see its elevation\n")

def export_gis(df):
    """Export to GIS formats (GeoPackage and Shapefile)"""
    log_message("Exporting to GIS formats...")
    
    gis_dir = os.path.join(OUTPUT_DIR, FOLDERS['gis'])
    
    # Create geometry
    geometry = [Point(x, y) for x, y in zip(df['x'], df['y'])]
    gdf = gpd.GeoDataFrame(df, geometry=geometry, crs=f"EPSG:{EPSG_CODE}")
    
    # GeoPackage (full dataset)
    gpkg_path = os.path.join(gis_dir, f"{PROJECT_NAME}.gpkg")
    gdf.to_file(gpkg_path, layer='elevation_points', driver='GPKG')
    log_message(f"  GeoPackage: {gpkg_path}")
    
    # Shapefile (sampled)
    sample_indices = np.linspace(0, len(df)-1, SHP_SAMPLE_SIZE, dtype=int)
    df_shp = df.iloc[sample_indices]
    geometry_shp = [Point(x, y) for x, y in zip(df_shp['x'], df_shp['y'])]
    gdf_shp = gpd.GeoDataFrame(df_shp, geometry=geometry_shp, crs=f"EPSG:{EPSG_CODE}")
    
    shp_path = os.path.join(gis_dir, f"{PROJECT_NAME}_sample.shp")
    gdf_shp.to_file(shp_path, driver='ESRI Shapefile')
    log_message(f"  Shapefile (sample): {shp_path} ({len(df_shp):,} points)")
    
    # README
    with open(os.path.join(gis_dir, "README_GIS.txt"), 'w') as f:
        f.write("GIS FORMAT IMPORT INSTRUCTIONS\n\n")
        f.write(f"Files:\n")
        f.write(f"  • {PROJECT_NAME}.gpkg - GeoPackage (full dataset, {len(df):,} points)\n")
        f.write(f"  • {PROJECT_NAME}_sample.shp - Shapefile ({len(df_shp):,} points)\n\n")
        f.write("QGIS:\n")
        f.write("  • Drag and drop .gpkg or .shp into the map\n\n")
        f.write("ArcGIS Pro:\n")
        f.write("  • Add Data → Select .gpkg or .shp\n")

def copy_csv(csv_path, point_count):
    """Copy CSV to output folder"""
    log_message("Copying CSV...")
    
    csv_dir = os.path.join(OUTPUT_DIR, FOLDERS['csv'])
    
    # Full CSV
    dest_csv = os.path.join(csv_dir, f"{PROJECT_NAME}_all_points.csv")
    shutil.copy2(csv_path, dest_csv)
    log_message(f"  Full CSV: {dest_csv}")
    
    # Sample CSV (first 10,000 rows)
    df_sample = pd.read_csv(csv_path, nrows=10000)
    sample_csv = os.path.join(csv_dir, f"{PROJECT_NAME}_sample_10000.csv")
    df_sample.to_csv(sample_csv, index=False)
    log_message(f"  Sample CSV: {sample_csv}")
    
    # README
    with open(os.path.join(csv_dir, "README_CSV.txt"), 'w') as f:
        f.write("CSV FORMAT INFORMATION\n\n")
        f.write(f"Files:\n")
        f.write(f"  • {PROJECT_NAME}_all_points.csv - Full dataset ({point_count:,} points)\n")
        f.write(f"  • {PROJECT_NAME}_sample_10000.csv - Sample (10,000 points)\n\n")
        f.write("Column Format:\n")
        f.write("  • x - Easting (meters)\n")
        f.write("  • y - Northing (meters)\n")
        f.write("  • z - Elevation (meters)\n\n")
        f.write(f"Coordinate System: UTM Zone 32N (EPSG:{EPSG_CODE})\n")

def generate_reports(dtm_info, point_count, csv_path):
    """Generate final reports"""
    log_message("Generating reports...")
    
    reports_dir = os.path.join(OUTPUT_DIR, FOLDERS['reports'])
    
    # Load points for statistics
    df = pd.read_csv(csv_path)
    
    # Text report
    report_path = os.path.join(reports_dir, "MASTER_EXTRACTION_REPORT.txt")
    with open(report_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("DIGITAL TERRAIN MODEL EXTRACTION - MASTER REPORT\n")
        f.write("=" * 80 + "\n\n")
        
        f.write("PROJECT INFORMATION\n")
        f.write("-" * 50 + "\n")
        f.write(f"Project: {PROJECT_NAME}\n")
        f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Description: {PROJECT_DESCRIPTION}\n\n")
        
        f.write("SOURCE DATA\n")
        f.write("-" * 50 + "\n")
        f.write(f"File: {os.path.basename(DTM_PATH)}\n")
        f.write(f"File size: {dtm_info['file_size_mb']:.1f} MB\n")
        f.write(f"Dimensions: {dtm_info['width']:,} × {dtm_info['height']:,}\n")
        f.write(f"Total pixels: {dtm_info['total_pixels']:,}\n")
        f.write(f"Resolution: {dtm_info['resolution_x']} m\n")
        f.write(f"Coordinate System: EPSG:{EPSG_CODE}\n\n")
        
        f.write("EXTRACTION STATISTICS\n")
        f.write("-" * 50 + "\n")
        f.write(f"Valid points extracted: {point_count:,}\n")
        f.write(f"Points excluded (NoData): {dtm_info['total_pixels'] - point_count:,}\n")
        f.write(f"Valid percentage: {100 * point_count / dtm_info['total_pixels']:.1f}%\n")
        f.write(f"Elevation range: {df['z'].min():.2f} to {df['z'].max():.2f} m\n")
        f.write(f"Mean elevation: {df['z'].mean():.2f} m\n")
        f.write(f"X range: {df['x'].min():.2f} to {df['x'].max():.2f} m\n")
        f.write(f"Y range: {df['y'].min():.2f} to {df['y'].max():.2f} m\n")
        f.write(f"Actual surveyed area: {point_count * 0.25 / 1_000_000:.2f} km²\n\n")
        
        f.write("OUTPUT FILES\n")
        f.write("-" * 50 + "\n")
        for folder in FOLDERS.values():
            folder_path = os.path.join(OUTPUT_DIR, folder)
            if os.path.exists(folder_path):
                files = [f for f in os.listdir(folder_path) if os.path.isfile(os.path.join(folder_path, f))]
                f.write(f"  • {folder}/ ({len(files)} files)\n")
        
        f.write("\n" + "=" * 80 + "\n")
        f.write("END OF REPORT\n")
        f.write("=" * 80 + "\n")
    
    log_message(f"  Text report: {report_path}")
    
    # HTML report
    html_path = os.path.join(OUTPUT_DIR, "INDEX.html")
    with open(html_path, 'w') as f:
        f.write(f"""<!DOCTYPE html>
<html>
<head>
    <title>DTM Extraction Results - {PROJECT_NAME}</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 40px; background: #f5f5f5; }}
        h1 {{ color: #2c3e50; border-bottom: 3px solid #3498db; padding-bottom: 10px; }}
        h2 {{ color: #34495e; margin-top: 30px; }}
        .summary {{ background: #2c3e50; color: white; padding: 20px; border-radius: 8px; margin: 20px 0; }}
        .folder {{ background: white; border-radius: 8px; padding: 15px; margin: 15px 0; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
        .folder h3 {{ margin: 0 0 10px 0; color: #2980b9; }}
        hr {{ border: none; border-top: 1px solid #ddd; margin: 20px 0; }}
    </style>
</head>
<body>
    <h1>📊 DTM Extraction Results</h1>
    <p><strong>Project:</strong> {PROJECT_NAME}</p>
    <p><strong>Date:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
    
    <div class="summary">
        <h3>📈 Extraction Statistics</h3>
        <p>Total Points Extracted: {point_count:,}</p>
        <p>Elevation Range: {df['z'].min():.2f} to {df['z'].max():.2f} m</p>
        <p>Mean Elevation: {df['z'].mean():.2f} m</p>
        <p>Actual Surveyed Area: {point_count * 0.25 / 1_000_000:.2f} km²</p>
        <p>Coordinate System: UTM Zone 32N (EPSG:{EPSG_CODE})</p>
    </div>
    
    <h2>📁 Output Folders</h2>
""")
        for folder_name, folder_path in FOLDERS.items():
            full_path = os.path.join(OUTPUT_DIR, folder_path)
            if os.path.exists(full_path):
                files = [f for f in os.listdir(full_path) if os.path.isfile(os.path.join(full_path, f))]
                f.write(f'    <div class="folder">\n')
                f.write(f'        <h3>📂 {folder_path}/</h3>\n')
                f.write(f'        <ul>\n')
                for file in files[:10]:
                    f.write(f'            <li>{file}</li>\n')
                if len(files) > 10:
                    f.write(f'            <li>... and {len(files)-10} more files</li>\n')
                f.write(f'        </ul>\n')
                f.write(f'    </div>\n')
        
        f.write(f"""
    <hr>
    <h2>🔧 Software Import Guides</h2>
    <p>Refer to the README files in each folder for specific import instructions.</p>
    <hr>
    <p style="text-align: center;">Generated by DTM Extraction Script | {datetime.now().strftime('%Y-%m-%d')}</p>
</body>
</html>
""")
    
    log_message(f"  HTML index: {html_path}")

def cleanup_temp():
    """Remove temporary files"""
    log_message("Cleaning up temporary files...")
    
    temp_dirs = ['temp_tiles', 'temp_csv']
    for temp_dir in temp_dirs:
        temp_path = os.path.join(OUTPUT_DIR, temp_dir)
        if os.path.exists(temp_path):
            shutil.rmtree(temp_path)
            log_message(f"  Removed: {temp_dir}")

# ============================================================================
# MAIN FUNCTION
# ============================================================================

def main():
    """Main execution function"""
    print("\n" + "=" * 70)
    print(f"DTM POINT EXTRACTION - COMPLETE WORKFLOW")
    print(f"Project: {PROJECT_NAME}")
    print("=" * 70 + "\n")
    
    start_time = time.time()
    
    # Step 1: Create folders
    create_folders()
    
    # Step 2: Examine DTM
    dtm_info = get_dtm_info()
    
    # Step 3: Create tiles
    tiles_dir, tiles = create_tiles()
    
    # Step 4: Extract points in parallel
    csv_dir, csv_files = extract_points_parallel(tiles_dir, tiles)
    
    # Step 5: Concatenate CSV
    csv_path, point_count = concatenate_csvs(csv_files)
    
    # Step 6: Load points for processing
    df, x_min, x_max, y_min, y_max = load_points(csv_path)
    
    # Step 7: Export to engineering formats
    export_civil3d(df, x_min, x_max, y_min, y_max)
    
    # LandXML path from Civil 3D export
    landxml_path = os.path.join(OUTPUT_DIR, FOLDERS['civil3d'], f"{PROJECT_NAME}_dtm.landxml")
    export_bentley(df, landxml_path)
    
    export_surfer(df, x_min, x_max, y_min, y_max)
    export_google_earth(df)
    export_gis(df)
    
    # Step 8: Copy CSV to output
    copy_csv(csv_path, point_count)
    
    # Step 9: Generate reports
    generate_reports(dtm_info, point_count, csv_path)
    
    # Step 10: Cleanup
    cleanup_temp()
    
    elapsed = time.time() - start_time
    print("\n" + "=" * 70)
    print(f"✅ COMPLETE! Total time: {elapsed/60:.1f} minutes")
    print(f"📁 Output directory: {OUTPUT_DIR}")
    print(f"📄 Open INDEX.html for navigation")
    print("=" * 70)

if __name__ == "__main__":
    main()