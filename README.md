# Hurricane Forecast model(Hurricane-Related weather forecasting wit a neural network )
A python and PyTorch project exploring seven-day-ahead prediction of meteorological variables using a multilayer perceptron(MLP). 
The project is presented as a notebook containing data preparation, feature engineering, model training and evaluation. 

## Dataset

The project uses the supplied ML 2026A2 Hurricane dataset, assembled
from NASA meteorological products. Dataset preparation and the
underlying NASA products are separate from my modelling contribution.

### Documented Coverage

- Years: 2023–2025.
- Longitude: −179.5° to 179.5°.
- Latitude: −59.5° to 89.5°.
- Stated spatial resolution: 1 degree.
- Temporal sampling: every three hours.
- Six variable folders containing monthly CSV files.

These are documented ranges, not confirmation of complete observations
at every location and date. The supplied documentation does not specify
the observation time zone.

### Variables

| Variable | Description | Unit |
|---|---|---|
| `Rainf_tavg` | Rain precipitation rate, averaged over the preceding three hours | kg/m²/s |
| `Wind_f_inst` | Instantaneous wind speed | m/s |
| `Psurf_f_inst` | Instantaneous surface air pressure | Pa |
| `SWdown_f_tavg` | Downward shortwave radiation flux, averaged over the preceding three hours | W/m² |
| `LWdown_f_tavg` | Downward longwave radiation flux, averaged over the preceding three hours | W/m² |
| `Wind_dir_p1000` | Wind direction at the 1000 hPa pressure level | degrees |

### CSV Structure

Each row contains date and geographic fields alongside measurements
for the variable represented by its folder.

| Field | Meaning |
|---|---|
| `year` | Observation year |
| `month` | Observation month |
| `day` | Day of the month |
| `latitude` | Latitude in degrees north |
| `longitude` | Longitude in degrees east |
| `data_hour_#` | Measurement at the indicated hour |

The documented observation hours are 00:00, 03:00, 06:00, 09:00,
12:00, 15:00, 18:00, and 21:00.

### Source Products

According to the supplied dataset documentation:

- Rainfall, wind speed, surface pressure, and radiation:
  [NASA GLDAS CLSM](https://disc.gsfc.nasa.gov/datasets/GLDAS_CLSM10_3H_2.1/summary)
- Wind direction:
  [NASA MERRA-2](https://disc.gsfc.nasa.gov/datasets/M2I3NPASM_5.12.4/summary)

The supplied dataset is not bundled for public redistribution.
An authorised copy is required to reproduce the full analysis.

## methodology 

### Data preparation 

- Load monthly CSV files. 
- Aggeregate within-day observation into daily values. 
- Check duplicate date-location combinations. 
- examine coverage and overlap between variables. 
-Merge observations using date, latitude, and longitude. 

Averaged rainfall values remain precipitation rates; they are not daily rainfall totals. 

### Feature Engineering 
The model uses 15 input features:

- 2 geographic features: latitude and longitude.
- 2 seasonal features: sine and cosine encoding of month.
- 5 current-condition features: rainfall, wind speed, surface pressure, shortwave radiation, and longwave radiation.
- 3 intended one-day lag features: rainfall, wind speed, and pressure.
- 3 intended seven-day lag features: rainfall, wind speed, and pressure.

###  
Forecast targets 
The forecast horizon is seven days. 
The current implementation constructs rainfall, wind-speed, and pressure targets using row shifts, while wind direction uses an exact-date join.  Calendar alignment requires further validation.  

### Preprocessing 
- Inspect missing values. 
- Remove incomplete modelling rows. 
- Check selected variables againts physical constraints. 
- Partition observation chronologically: 
    - Training: approximately 70% 
    - Validation: approximately 15% 

    - Testing: approximately 15% 

- Fit feature and target scalers on training data only. 

### Model Architecture 

A pyTorch multilayer perceptron maps 15 inputs to four continuous outputs. 


| Layer | Configuration | |---| ---| 
| Input | 15 features | 
| Hidden 1 | 128 units , ReLu, dropout 0.2 | 
| Hidden 2 | 64 units, ReLu, dropout 0.2 | 
| Hidden 3 | 32 units, ReLu | 
| Output | 4 units, linear | 

### Training Configuration 

 Setting | Value |
|---|---|
| Optimiser | Adam |
| Learning rate | 0.001 |
| Loss | MSE on standardised targets |
| Batch size | 256 |
| Maximum epochs | 100 |
| Early-stopping patience | 20 epochs |
| Random seed | 1 | 

## Evaluation

Predictions are transformed back to their original units.

The notebook reports:

- Mean absolute error.
- Root mean squared error.
- Circular error metrics for wind direction.
- Training and validation loss curves. 

## Repository Contents

| File | Purpose |
|---|---|
| `1hurricene_MLP-submit.ipynb` | Main analysis and modelling notebook |
| `hurricanefinal_test_prediction.csv` | Preliminary exported predictions |
| `README.md` | Project documentation |

Expected local dataset directory:

`ML_2026A2_Hurricane_dataset/`

## Installation

Create a Python environment and install:

```bash
python -m pip install numpy pandas matplotlib scikit-learn torch ipykernel debugpy
```

The original notebook includes a debugpy import. Exact dependency
versions have not yet been pinned.

## Running the Notebook

1. Clone or download this repository.
2. Obtain an authorised copy of the dataset.
3. Place `ML_2026A2_Hurricane_dataset/` beside the notebook.
4. Open the repository in VS Code or Jupyter.
5. Select the Python environment containing the dependencies.
6. Restart the kernel and execute all cells from top to bottom.

For VS Code, install the Microsoft Python and Jupyter extensions.

Ensure the working directory is the repository folder. Training time
depends on dataset size and hardware.

## Generated Outputs

- Dataset inspection summaries.
- Training and validation loss curves.
- Test-set error metrics.
- `loss_curve.png`.
- `hurricanefinal_test_prediction.csv`.

Rerunning the notebook may overwrite existing output files.

## Known Issues and Limitations

- Wind-direction preprocessing applies the radians-to-degrees
  conversion twice.
- Row shifts do not guarantee calendar-day offsets when dates
  are missing.
- Creating lag features after merging can alter the spacing
  between retained observations.
- Forecast targets require checking for overlap across partition
  boundaries.
- Angular evaluation needs to handle predictions outside 0–360°.
- Performance has not yet been compared with a persistence baseline.
- The model has not been validated for operational weather forecasting.

