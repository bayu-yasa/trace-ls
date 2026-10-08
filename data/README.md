# Input folder

Large inputs are not version-controlled; archive the exact files used for a paper (e.g. on
Zenodo) together with `outputs/westjava/ledger.jsonl`, because every file is hashed into the
provenance ledger when the workflow runs.

| File | Source | How to obtain |
|---|---|---|
| `trace_ls_grid_partA_terrain_500m.csv` | Copernicus DEM, ESA WorldCover, OpenLandMap clay, MERIT Hydro, WorldPop, geoBoundaries v6.0 | export of `gee/trace_ls_extract_westjava.js` (Earth Engine) |
| `trace_ls_grid_partB_rain_500m.csv` | CHIRPS daily 2001–2023 | same script |
| `trace_ls_grid_partC_litho_500m.csv` | Badan Geologi 1:100,000 geological map, GeoMap shapefiles of the 27 regencies/cities | `scripts/prepare_lithology.py SHP_DIR data/trace_ls_grid_partA_terrain_500m.csv data/trace_ls_grid_partC_litho_500m.csv --scores config/lithology_scores.csv` |
| `trace_ls_admin_units.csv` | geoBoundaries v6.0 ADM2 (27 regencies/cities, codes 1–27 sorted by name) | same script |
| `NASA_GLC_WJ_Raw.csv`, `UGLC_Java_Raw.csv` | NASA GLC export; UGLC (Mancino et al., 2026) | `python scripts/prepare_inputs.py Dataset_Publik_Disertasi_Longsor_Jawa_Barat.xlsx data/` |
| `dpmd_landslide_counts.csv` (included) | DPMD Jawa Barat, village landslide records 2019–2024 | summed per regency/city from the dataset below |
| `dpmd_landslide_village_counts_by_year.csv` (included) | same | per regency/city and year |

Files used for the paper (SHA-256):

* `trace_ls_grid_partA_terrain_500m.csv` – 553f83480bd0a655ae7a6c42cb829b244baa5e47a150963cbecb1c647a282bfc (150,351 cells)
* `trace_ls_grid_partB_rain_500m.csv` – 0075021f5bf1054ffbe0387a02ae94e51c35c4f9301af8a5a06366a489ff66fa
* `trace_ls_grid_partC_litho_500m.csv` – 76e4289ef9d6abd6f429bd4e3fa19dfdb2e459414c7212888eccafe53a507295 (from the 27 GeoMap archives listed in `results/westjava_reference/shp_sha256.txt`; `config/lithology_scores.csv` – d6a6052d0b1d82f53e5d44611626e751860286a4c7756dc744527723ca69a8e2)
* `Dataset_Publik_Disertasi_Longsor_Jawa_Barat.xlsx` – 01a84cda71b3c433d59079e002c447288136b99c1c42efd4767e9f2be46b4e18

## Geological map (lithology)

GeoMap (https://geologi.esdm.go.id/geomap, Badan Geologi) distributes the 1:100,000 geological
map as one zip archive per regency/city (`Peta_SHP_<name>_<id>.zip`, containing
`geologi_ar_100k_<name>.shp/.dbf/...`, WGS 84). Downloading requires a free account and is
limited to 20 files per day. The archives are not redistributed here; their SHA-256 digests are
listed in `results/westjava_reference/shp_sha256.txt`, so a re-downloaded copy can be checked
before `prepare_lithology.py` is run.

## DPMD village landslide records

Dataset "Jumlah Kejadian Bencana Tanah Longsor Berdasarkan Desa/Kelurahan di Jawa Barat"
(Dinas Pemberdayaan Masyarakat dan Desa Provinsi Jawa Barat), Open Data Jawa Barat:
https://galura.jabarprov.go.id/dataset/jumlah-kejadian-bencana-tanah-longsor-berdasarkan-desakelurahan-di-jawa-barat
(retrieved 1 October 2026; 31,870 village-year records, 2019–2024). The records cover the
villages (desa) of the 18 regencies and of Kota Banjar; the other eight cities consist of urban
wards (kelurahan) and are absent. `n_events` is the sum of the annual event counts over all
villages and years; `village_years_with_event` counts village-years with at least one event.
