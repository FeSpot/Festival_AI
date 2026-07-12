# Optional mobility data

Put real historical mobility observations in this directory. Supported files:

- `bus.csv`: bus boarding/alighting counts
- `road.csv`: road traffic or parking-entry counts
- `footfall.csv`: mobile/Wi-Fi/pedestrian footfall counts

Required CSV columns:

```csv
festival_id,date,hour,count,target_type,place_name
busan_sea_festival,2024-08-01,18,1234,festival,
```

`target_type` and `place_name` are optional for festival-wide observations.
When `target_type=nearby`, `place_name` is required and must match the generated
nearby-place name exactly. Counts must be non-negative and hours use `0`-`23`.

Run `python src/build_mobility_baselines.py` to download and convert the Busan
bus boarding/alighting file and the 2024 field traffic survey. The resulting
bus and road values are real observed hourly profiles transferred to the known
festival dates; they are not represented as festival-day measurements. Exact
source and mapping details are recorded in `source_metadata.csv`.

The builder never fills a missing source with an invented or sample value. It
combines only observations present for the same festival, date, hour and target.
The default weights are metro 40%, bus 25%, road 15%, and footfall 20%; weights
are automatically re-normalized over the sources available for each row.

Full Haeundae footfall CSV access requires authentication at the Culture Big
Data Platform. Its small public sample is not used as training data.
