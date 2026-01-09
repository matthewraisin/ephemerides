#
# GEOTIFF files appear to be a multi layer tiff file
# Their is one layer for each observation (34 for hourly)
# Each pixel represents a a km^2 area
# The values need to be divided by 100
# Lattitud and longitude are stored in metres so they need to be converted to lat long
# Their are a lot of NA's as TIFFs need to be rectangular 
#


data_path = '../datasets/CSIRO/'
file_name = "tair_hourly_20150101_aus_1km_3577_v2_0.tif"


from pyproj import Transformer
import rioxarray
import pandas as pd
import numpy as np

geotiff_path = data_path + file_name
print(geotiff_path)

# 1. Open the GeoTIFF, ensuring masking is applied
# The 'masked=True' argument tells rioxarray to use the file's metadata
# to convert the defined nodata values into np.nan
data_array = rioxarray.open_rasterio(geotiff_path, masked=True)

print(data_array)

# OPTIONAL: Check the detected nodata value
print(f"Detected nodata value: {data_array.rio.nodata}")
print(f"Detected nodata value: {data_array.rio.count}")

# 2. Handle cases where the nodata value is not automatically detected
#if data_array.rio.nodata is None or np.isnan(data_array.rio.nodata):
    # If the nodata value wasn't found, you might need to manually set it.
    # Replace 'YOUR_NODATA_VALUE' with the actual value used in your file (e.g., -9999)
#    YOUR_NODATA_VALUE = -9999 # Common nodata value
#    data_array = data_array.rio.write_nodata(YOUR_NODATA_VALUE, inplace=True)
    # Now, mask those values explicitly to convert them to NaN for consistency
#    data_array = data_array.where(data_array != YOUR_NODATA_VALUE)

# 3. Ensure consistent coordinates (if needed)
# Reprojection can sometimes introduce NaNs if not handled correctly.
# If you don't need to reproject, you can skip this step.
# Make sure to set a nodata value for the output of reprojection as well.
#from rasterio.enums import Resampling
#data_array = data_array.rio.reproject(
#    "EPSG:4326",
#    resampling=Resampling.nearest, # Use nearest neighbor for non-continuous data
#    nodata=np.nan # Ensure output nodata is consistent
#)

# 4. Convert multi-band data to a long-format DataFrame
# The data_array now has a shape of (band, y, x)

# Get coordinates
lon = data_array.x.values
lat = data_array.y.values
lon_grid, lat_grid = np.meshgrid(lon, lat)

# Prepare lists to hold data from all bands
df_list = []
band_names = [f'band_{i+1}' for i in range(data_array.rio.count)] # Generic names for bands

for i in range(data_array.shape[0]):
    band_data = data_array[i].values
    values_flat = band_data.flatten()
    
    # Create a temporary DataFrame for the current band
    temp_df = pd.DataFrame({
        'latitude': lat_grid.flatten(),
        'longitude': lon_grid.flatten(),
        band_names[i]: values_flat
    })
    df_list.append(temp_df)

# Merge the dataframes. This part might need adjustment depending on how you want the final DF to look.
# If you want one row per pixel with 24 value columns:
# Start with the coordinates DF and merge value columns one by one.

coords_df = pd.DataFrame({'latitude': lat_grid.flatten(), 'longitude': lon_grid.flatten()})
for i, df_band in enumerate(df_list):
    # We only need the value column from the band dataframes
    coords_df[band_names[i]] = df_band[band_names[i]]

# Filter out rows that are entirely NaN across all value columns if needed
# Use .dropna(subset=band_names)
# coords_df = coords_df.dropna(subset=band_names)

df = coords_df
print(df)
for i in range(data_array.rio.count): # Generic names for bands
    #scale temperature and convert to integer
    df[f'band_{i+1}']  = df[f'band_{i+1}'].div(100).round().astype('Int64')

#
# Convert metre in the projection to lat/long
#


# Initialize transformer from Australian Albers (3577) to WGS84 (4326)
transformer = Transformer.from_crs("epsg:3577", "epsg:4326", always_xy=True)

# Compute the transformation
df['longitude'] , df['latitude'] = transformer.transform(df['longitude'] , df['latitude'])


print("Min Longitude:", df['longitude'].min())
print("Min Latitude:", df['latitude'] .min())

print(df)
#df.to_csv(data_path + file_name + ".csv", index=False)
df.to_parquet(data_path + file_name + '.parquet', engine='pyarrow', compression='zstd')
#df_read =  pd.read_parquet(data_path + file_name + '.parquet', engine='pyarrow')