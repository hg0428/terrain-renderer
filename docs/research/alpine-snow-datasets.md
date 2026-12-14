# Alpine snow panorama — dataset and ingest plan

Status: **draft 1, 2026-12-11.** Workstream W4 of [`docs/plans/snow-panorama.md`](../plans/snow-panorama.md).
**Verified** means the claim was checked against a cited primary source during this research pass.
**Believed** marks inference or unverified background knowledge.

This document is the dataset acquisition and ingest plan for the snow-covered alpine ridge
panorama vertical slice. It is a plan, not a download: nothing here fetches bulk data. Every
recipe names exact sources, licenses, and commands so acquisition can start once the user
approves the location and the download budget.

**Validation status, 2026-12-12: the validation-scale build-out of this plan has been executed
and measured — see [`docs/research/alpine-validation-report.md`](alpine-validation-report.md).**
The three access paths are verified live, the tiered raster stack around Säntis is built, the
coverage proof, datum analysis, boundary continuity and the end-to-end cook all have measured
numbers, and the reference-photo camera-fit machinery exists (identification inconclusive for
documented photogrammetric reasons). Where this plan's predictions and the measurements differ,
the validation report's numbers are the ones to trust; notable refinements: the swissALTI3D
reprojection transfer tax is ~18x output bytes, the stride-1 ETOPO OpenDAP transfer would be
~940 MB so the fileServer netcdf (~395 MB) is the better production path, and the zone B/C
blend requirement is measured at ±10 m per 1 km of blend width in steep terrain.

## 1. What the scene needs from data

The reference (`reference-images/snow-covered-alpine-ridge-panorama.png`) has no usable metadata,
so nothing below claims an exact location match. The composition does impose hard data
requirements:

- **Layered ridge horizons to 150–250+ km.** Geometric horizon from a 2,500 m summit is ~195 km;
  a 4,000 m massif can silhouette from as far as ~440 km (3.86·√h rule of thumb, both heights in
  metres). Distant peaks need correct silhouettes: at 150 km one output pixel at 1920×1080/60°
  spans ~80 m, so horizon terrain needs genuinely sampled detail at the 40–150 m scale, not a
  coarse global grid.
- **Rock/snow texture midground at 1–30 km.** Limestone-style steep faces with snow in ledges and
  couloirs. Terrain mesh at ~10 m or better, plus land-cover and slope inputs for the material
  system. This is the dominant texture of the photograph.
- **Near-field piste foreground.** Groomed snow, tracks, a fence line. Mesh detail below ~5 m helps
  but the read is mostly material/meso-structure (W2), not terrain mesh.
- **Winter forest aggregate.** Dark conifer forest fills mid-valleys below the snowline in patches;
  the far-field aggregate must have correct spatial density, not a uniform tint.
- **Valley haze/inversion.** Atmospheric (W1), but the terrain data must extend into the fog-filled
  valleys since ridgelines emerge from them.
- **A frozen high lake** sits in the midground of the reference. Lakes are water/ice props
  (deferred per the plan), but shorelines and flat valley floors come free with accurate DTM data.

### Cube-sphere sampling budget

The cooker samples tangent-warped cube-sphere patches (`crates/lod`, `crates/terrain`). With
`--quads 16`, vertex spacing per tile level at face centre on Earth (radius 6,371 km) is
approximately:

| Level | Tile width | Vertex spacing (÷16) | Use |
|---|---|---|---|
| 5 | 313 km | 19.6 km | global base envelope |
| 6 | 157 km | 9.8 km | global base |
| 8 | 39.1 km | 2.45 km | low far field |
| 10 | 9.8 km | 611 m | far field minimum for silhouettes |
| 12 | 2.45 km | 153 m | distant ridges (100–250 km) |
| 13 | 1.22 km | 76 m | distant ridges, good |
| 14 | 611 m | 38 m | closest level to GLO-30 input; mid-field floor |
| 15 | 306 m | 19 m | mid field |
| 16 | 153 m | 9.6 m | matches 10 m input; mid field |
| 17 | 76 m | 4.8 m | near field |
| 18 | 38 m | 2.4 m | matches 2–2.5 m input; near field |

(Warp distortion stretches face-corner tiles up to ~1.4×; treat the table as ±40 %.)
Rule of thumb for ingest: **refine until vertex spacing ≈ input resolution**; finer cooking of the
same input adds storage, not information. Payload per tile is 17² heights × 4 B = 1,156 B; a page
of four siblings is 4,624 B. Tile count grows ×4 per level; total cooked size is dominated by the
finest leaf level (~1.33× its leaf count including ancestors).

## 2. Elevation data survey

### 2.1 Wide-area and global DEMs

| Dataset | Resolution | Format / tiling | Coverage | License / attribution | Redistribution of derivatives | Access |
|---|---|---|---|---|---|---|
| **Copernicus DEM GLO-30** (DSM, TanDEM-X 2011–2015) | 1 arcsec lat (~30 m); longitude spacing uniform 1 arcsec for latitudes 0–50°, so the entire Alps are in the uniform zone | GeoTIFF float32, 1°×1° tiles, 3600×3600 px in the AWS COG mirror (~40–90 MB/tile compressed), `RasterPixelIsPoint`, EPSG:4326 horizontal, **EGM2008 vertical** | Global land only; no tiles exist over open ocean (the mosaic falls through to the base there — exactly right, since the ETOPO base carries sea level). Tiles for a few non-European countries are withheld from the public release; the entire Alpine arc is public (re-verify the recipe's 45 tiles against the mirror's `tileList.txt` before acquisition — the list is the ground truth) | Free licence: reproduction, distribution, adaptation explicitly granted. Notice required: `© DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved`; modified data uses the same notice prefixed by "produced using Copernicus WorldDEM-30" | **Yes, explicitly permitted** (licence art. 4(b),(d)); downstream liability disclaimer must accompany redistribution | **Verified:** AWS open data bucket `s3://copernicus-dem-30m` (eu-central-1, `--no-sign-request`, 2021_1 release); newer releases via Copernicus Data Space (free registration). Sources: [licence PDF](https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Data/DEM/resources/license/License-COPDEM-30.pdf), [AWS registry](https://registry.opendata.aws/copernicus-dem/), [bucket readme](https://copernicus-dem-30m.s3.amazonaws.com/readme.html), [product handbook v6.1](https://dataspace.copernicus.eu/sites/default/files/media/files/2026-10/geo1988-copernicusdem-spe-002_producthandbook_i6.1.pdf) |
| **Copernicus DEM GLO-90** | 3 arcsec (~90 m) | Same family; 1200×1200 px COG tiles | Global land | Same licence family | Yes | `s3://copernicus-dem-90m`, same terms |
| **Copernicus DEM EEA-10** | 10 m over EEA39 | GeoTIFF, 100×100 km tiles | Europe | **Restricted**: requires application and eligible user category (public authorities, Copernicus services, EU projects). Not available to the general public | No — access itself is gated | **Rejected for this project**: the access restriction is incompatible with a redistributable production asset. National lidar DTMs are better anyway. [Access conditions](https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/collections-description/COP-DEM) |
| **ETOPO 2022** (NOAA NCEI, **unrestricted version**) | 15 arcsec (~450 m); single-file 60 arcsec global grid also published (~395 MB netCDF) | GeoTIFF or netCDF, 288 tiles of 15°×15°, EPSG:4326, **EGM2008 vertical** — same datum as Copernicus DEM | Global land **and ocean bathymetry**, ice-surface or bedrock variants | **Verified:** "ETOPO tiles are freely available to use for all private, academic, or commercial purposes" (User Guide §4); acknowledgement of NCEI requested, not legally mandated. **Caution:** use the *unrestricted* release — the restricted release embeds copyrighted source data | Yes | [Product page](https://www.ncei.noaa.gov/products/etopo-global-relief-model) · [User guide](https://www.ngdc.noaa.gov/mgg/global/relief/ETOPO2022/docs/1.2%20ETOPO%202022%20User%20Guide.pdf) · [THREDDS file server](https://www.ngdc.noaa.gov/thredds/fileServer/global/ETOPO2022/) |
| ETOPO1 (legacy) | 1 arcmin (~1.8 km) | netCDF/GeoTIFF single file | Global incl. bathymetry | Public domain, citation requested ("we ask only that you cite NCEI as source"); vertical datum loosely "sea level" | Yes | [NCEI FAQ](https://www.ngdc.noaa.gov/mgg/global/dem_faq.html) — superseded by ETOPO 2022 for our purposes |

**Recommendation.** Global/wide base: **ETOPO 2022 (unrestricted)**, downsampled into the
equirectangular 16-bit base the cooker's `Heightmap` loader already reads — one file, one
provenance, ocean floors included, datum consistent with GLO-30. Alpine-arc overlay:
**GLO-30** from the AWS mirror — true 30 m detail for every distant ridge silhouette, explicit
redistribution rights, no registration. GLO-90 is not needed as a separate layer once ETOPO 2022
(~450 m) covers the globe and GLO-30 covers the arc; it remains the documented fallback if a
GLO-30 tile hole ever appears (the AWS mirror carries the 2021 release; the 2023_1/2024_1 updates
infilled Norway/Pyrenees, irrelevant here).

**DSM caveat (Verified):** GLO-30 is a *surface* model — radar heights include vegetation canopy
and buildings. At 30–150 m display resolution the canopy bias (Alpine forest 15–30 m) is within
one pixel of vertical relief and reads as slightly fuller forested ridges — acceptable for distant
horizons. Near and mid field must come from bare-earth national DTMs. Forest-height correction of
GLO-30 is a rejected rabbit hole for this slice.

### 2.2 National / regional high-resolution alpine DEMs

All candidates are **bare-earth terrain models** (no vegetation/buildings) unless noted.

| Dataset | Resolution | Format / tiling | License / attribution | Notes | Source |
|---|---|---|---|---|---|
| **swissALTI3D** (swisstopo) | 0.5 m and 2 m raster; full coverage of Switzerland + Liechtenstein. Above 2,000 m elevation partly stereo-correlation instead of lidar: vertical accuracy 1–3 m there vs 0.3–0.5 m lidar below | Cloud-optimized GeoTIFF, 1 km² tiles, ~1 MB/tile (2 m) or ~26 MB/tile (0.5 m); EPSG:2056 horizontal, LN02 vertical (EPSG:5728); year-versioned immutable paths | **Verified:** free even for commercial use, redistribution allowed; attribution mandatory: `Source: Federal Office of Topography swisstopo` / `© swisstopo` | No registration; STAC API `https://data.geo.admin.ch/api/stac/v0.9/collections/ch.swisstopo.swissalti3d` plus predictable direct URLs `https://data.geo.admin.ch/ch.swisstopo.swissalti3d/swissalti3d_{year}_{EEEE-NNNN}/swissalti3d_{year}_{EEEE-NNNN}_{0.5|2}_2056_5728.tif` | [Product page](https://www.swisstopo.admin.ch/en/height-model-swissalti3d) · [terms](https://www.swisstopo.admin.ch/en/terms-of-use-free-geodata-and-geoservices) · [OGD FAQ](https://www.swisstopo.admin.ch/en/faq-free-geodata) |
| **Austria ALS DTM** (BEV + Länder cooperation) | 1 m raster, full national coverage, lidar ≥ 8 pts/m² in recent captures | GeoTIFF, 50×50 km tiles | **Verified:** free of charge; CC BY 4.0 per data.gv.at distributions | Single national mosaic — the simplest high-res ingest of all candidates | [BEV product page](https://www.bev.gv.at/Services/Produkte/Digitales-Gelaendehoehenmodell/ALS-Hoehenraster.html) · [data.gv.at dataset](https://www.data.gv.at/datasets/fddc421d-d07f-433c-afa8-f143c8d662f0?locale=de) |
| **Land Tirol DGM/DOM** | 0.5 m GeoTIFF per-sheet (1:2000 sheets, 1.25 km²), 1 m WCS, 5 m/10 m statewide mosaics | GeoTIFF | CC BY 4.0 (**verified** on data.gv.at) | Second Tirol capture 2017–2023 complete; separate DTM (DGM) and surface (DOM) models — the DOM is useful for canopy structure studies, not terrain | [tirol.gv.at](https://www.tirol.gv.at/sicherheit/geoinformation/geodaten-tiris/laserscandaten/) · [open data page](https://www.tirol.gv.at/sicherheit/geoinformationen-karten/freie-laserscandaten-und-orthofotos/) |
| **South Tyrol (Südtirol) DTM** | 2.5 m full coverage; 0.5 m in flood-prone areas | GeoTIFF via Geokatalog export, ETRS89/ETRS-TM32 | **CC0** — public domain dedication, no attribution legally required (**verified** in metadata) | No registration; email-delivered download links | [Geonetwork record](https://geonetwork1.civis.bz.it/geonetwork/srv/api/records/p_bz:Elevation:DigitalTerrainModel-2.5m) |
| **Trentino (PAT) lidar DTM** | 0.5 m (2013–2018 flights), 5 m province-wide mosaic GeoTIFF | ESRI ASCII grid tiles (500 m) or mosaic GeoTIFF, EPSG:25832 | **CC BY 4.0** (**verified** in metadata) | Direct HTTP downloads, no registration | [Geonetwork record](https://siatservices.provincia.tn.it/geonetwork/geonetwork/api/records/p_TN:79c6cdf0-c73a-46ba-870c-704bf4e27ac3) · [download portal](https://www.provincia.tn.it/News/Approfondimenti/Rilievo-Lidar-del-territorio-della-Provincia-di-Trento) |
| **TINITALY 1.1** (INGV) | 10 m, whole of Italy | GeoTIFF ZIPs, UTM 32N; 193 tiles of ~50 km side | **CC BY 4.0**, citation required (Tarquini et al. 2023, doi:10.13127/tinitaly/1.1) — already in use in this repository | Bare earth; seamless national mosaic; coarsest of the high-res options but uniform and proven in our pipeline | [Dataset](https://doi.org/10.13127/tinitaly/1.1) · [download](https://tinitaly.pi.ingv.it/Download_Area1_1.html) |
| **Bavaria DGM1** (LDBV) | 1 m full state coverage, lidar | GeoTIFF 1×1 km tiles, DHHN2016 heights | **CC BY 4.0**, attribution exactly: `Datenquelle: Bayerische Vermessungsverwaltung – www.geodaten.bayern.de` | Covers the German Alpine foreland and the Zugspitze area | [Open data detail](https://geodaten.bayern.de/opengeodata/OpenDataDetail.html?pn=dgm1) · [notes](https://www.geodaten.bayern.de/odd/m/3/html/datenhinweise/datenhinweise_dgm.html) |
| **IGN RGE ALTI** (France) | 1 m / 5 m | ASC grid (LAMB93/IGN69) | Licence Ouverte 2.0 (compatible with CC BY 4.0) | Maintenance paused 2024 pending LiDAR HD refresh; relevant only for Mont-Blanc-side or southern-Alps candidates | [data.gouv.fr](https://www.data.gouv.fr/datasets/rge-alti-r) |

Vertical datums differ per national system (LN02, DHHN2016, Austrian orthometric, Italian
ITALGEO-derived, EGM2008 for Copernicus/ETOPO). Differences in the Alps are decimetre-scale to at
most ~1–2 m — uniform within each dataset and far below visual significance at our display scales.
The cooker feathers overlay edges over kilometres (`--blend-width-m`, default 2,500 m), which
absorbs the boundary steps. **Decision: no datum conversion anywhere in the pipeline; record the
datum of each input in the provenance manifest.** (Believed: a geoid-correct pipeline matters for
survey-grade use, not for a visually validated renderer.)

## 3. Land cover and forest masks

| Dataset | Resolution | Format | License / attribution | Role for us | Source |
|---|---|---|---|---|---|
| **Copernicus HRL Tree Cover Density (TCD)** | 10 m continuous 0–100 % crown density, yearly since 2018 | Raster in 100×100 km tiles, EPSG:3035; BYOC/COG on CDSE S3, OData API, WEkEO | **Verified:** full, open and free for all purposes incl. commercial; derivative works must say "Generated using European Union's Copernicus Land Monitoring Service information"; redistribution "European Union's Copernicus Land Monitoring Service information" | **Primary forest density input.** Continuous density is exactly what a far-field aggregate filter needs (vs a hard class) | [Product](https://land.copernicus.eu/en/products/high-resolution-layer-forests-and-tree-cover/tree-cover-density-2018-present-raster-10-m-europe-yearly) · [data policy](https://land.copernicus.eu/en/data-policy) |
| **Copernicus HRL Dominant Leaf Type (DLT)** | 10 m, 3 classes (non-tree / broadleaf / conifer) | Same delivery as TCD | Same as TCD | Conifer vs broadleaf split — winter appearance differs strongly (snow-shedding dark conifers dominate the reference valleys) | [Product](https://land.copernicus.eu/en/products/high-resolution-layer-forests-and-tree-cover/dominant-leaf-type-2018-present-raster-10-m-europe-yearly) |
| **ESA WorldCover 2021 v200** | 10 m, 11 discrete classes | Cloud-optimized GeoTIFF, 3°×3° tiles in EPSG:4326, ~117–124 GB global (individual tiles tens to hundreds of MB) | **CC BY 4.0**; map attribution `© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium`; cite Zanaga et al. 2022, doi:10.5281/zenodo.7254221 | Cross-check and the single-product fallback covering non-European territory in one consistent classification (not needed for the slice itself); also the simplest way to get a bare-ground/built-up class | [Download portal](https://worldcover2021.esa.int/download) · [Zenodo](https://zenodo.org/records/7254221) · [PUM](https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/docs/WorldCover_PUM_V2.0.pdf) |
| CORINE Land Cover | 100 m | Vector/raster | CLMS terms | **Rejected**: too coarse next to 10 m alternatives | — |

Note the datum mismatch to be aware of (not a blocker): TCD/DLT are EPSG:3035 (metric LAEA),
WorldCover is EPSG:4326. The ingest pipeline reprojects everything to the bounded EPSG:4326
rasters the cooker consumes regardless, so this is uniform work, not a design fork.

**Classification data must be resampled nearest-neighbour, never bilinear** — a bilinear blend of
class ids produces nonsense categories. Continuous density layers (TCD, snow fraction) may be
resampled bilinearly or by block-averaging; block-averaging is the physically correct choice for a
coverage fraction and is what the far-field aggregate expects.

## 4. Snow cover and snow depth

**Superseded in part, 2026-12-13.** The [snow plan](../plans/snow-panorama.md#snow-across-scales-2026-12-13) now derives snow from climate forcing and terrain with the same code on any body. Satellite snow cover below is validation for the coarse cook (snow sequence C), never an input, and no snow depth is taken from data. The "Key finding" paragraph at the end of this section describes the earlier approach.

### 4.1 Climate forcing for the Säntis, acquired 2026-12-13

The forcing file for snow sequence C. It stands in for climate fields planet-core will later produce procedurally, so it must contain nothing the procedural path cannot supply. Stored in `target/climate/saentis/` (not tracked); 14 files, 67,438,627 bytes, SHA-256 per file in `target/climate/saentis/SHA256SUMS`. Licence CC BY, notice `Source: MeteoSwiss`.

| Files | Content | Source |
|---|---|---|
| `grid/*_ch01r*.nc` (5 files, 5.0 MB each) | Monthly normals 1991–2020 on the 1 km LV95 grid (370 × 240 cells, all of Switzerland): mean, minimum and maximum air temperature, precipitation, relative sunshine | [ch.meteoschweiz.ogd-climate-normals-grid](https://data.geo.admin.ch/api/stac/v1/collections/ch.meteoschweiz.ogd-climate-normals-grid) |
| `grid/*sisaveragem0420*.nc` (1.2 MB) | Monthly surface solar irradiance, 2004–2020 average, 0.0208° grid | same collection |
| `station/ogd-smn_sae_d_historical.csv`, `_m.csv` | Säntis summit (SAE, 2,502 m), daily from 1882 and monthly: temperature, humidity, wind speed and direction, precipitation, global radiation | [ch.meteoschweiz.ogd-smn, item sae](https://data.geo.admin.ch/api/stac/v1/collections/ch.meteoschweiz.ogd-smn/items/sae) |
| `station/ogd-smn_sae_h_historical_{1990..2020}-*.csv` (4 files) | Säntis hourly, 1990 to 2025 | same item |
| `station/ogd-smn_meta_*.csv` | Parameter and station descriptions | ch.meteoschweiz.ogd-smn |

What the files show, measured 2026-12-13 over 1991–2020:

- **The grid needs downscaling.** The 1 km cell containing the summit gives January −5.1 °C and 176 mm. The summit station gives −6.7 °C and 268 mm. The cell averages lower ground, so a forcing grid must be carried to fine elevation by a lapse rate and an orographic precipitation function, which is exactly what planet-core's downscaling has to do.
- **Wind during snowfall is strongly westerly.** Of 261,466 valid hours, 31,151 had precipitation above 0.2 mm with air below 0.5 °C. In those hours wind came from the west 64% of the time, northwest 13% and southwest 12%, against 39%, 6% and 22% over all hours. Median speed 6.4 m/s, 90th percentile 15.3 m/s.
- **Summit climate.** Monthly mean temperature runs from −7.4 °C in February to 6.9 °C in August. Station precipitation is 176–294 mm every month. Gauges catch too little snow in strong wind, so treat mountain precipitation as a lower bound.
- **No snow depth.** The Säntis automatic snow-depth column (`htoautd0`, `htoauths`) is empty in every file, and the homogeneous series (`ogd-nbcn`) has none. A point check of accumulation needs another source, such as the SLF stations below.
- **Coverage stops at the border.** Austria, Germany, Liechtenstein and Lake Constance in the 100 km view are outside the grid. Extend the forcing there by its change with elevation and label that part extrapolated.

| Dataset | Resolution / extent | License | Role for us | Source |
|---|---|---|---|---|
| **Copernicus HR-WSI Fractional Snow Cover (FSC)** and **Gap-filled FSC (GFSC)** | 20 m, daily, pan-European, Sept 2016–present. Layers: FSC top-of-canopy, **FSC on-ground** (%), NDSI, quality masks; tiled per Sentinel-2 granule (110×110 km UTM) | **Verified:** free for any purpose under CLMS terms (§3 attribution) | **Primary snow-extent input.** On-ground fraction drives where terrain reads as snow-covered; composited over a fixed mid-winter window for the slice. GFSC is the cloud-gap-free variant suited to compositing | [Product](https://land.copernicus.eu/en/products/snow/fractional-snow-cover) · [CDSE S3 path note](https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Data/clms/bio-geophysical-parameters/snow/snow-cover-extent/clms_wsi_fractional-snow-cover_europe_utm_20m_daily_v2.html) |
| **Sentinel-2 L1C/L2A imagery** | 10 m visible bands, 5-day revisit | Free, full and open by EU law: reproduction, distribution, adaptation all granted; notice `Copernicus Sentinel data [year]`, or `Contains modified Copernicus Sentinel data [year]` when modified | Winter scenes double as (a) high-res snow-cover validation and (b) true-colour validation imagery for the comparison harness | [Legal notice](https://sentinels.copernicus.eu/documents/247904/690755/Sentinel_Data_Legal_Notice) · [AWS COG mirror + Earth Search STAC](https://registry.opendata.aws/sentinel-2-l2a-cogs/) |
| **ERA5-Land snow fields** | 0.1° (~9 km), hourly 1950–present, global; snow depth, snow cover, albedo, density | **CC BY** (Copernicus C3S licence); attribution "contains modified Copernicus Climate Change Service information [year]" + dataset citation | Statistical calibration of the parameterized snow-depth model (depth-vs-elevation seasonal envelope); far too coarse to bake as a raster | [CDS entry](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land?tab=overview) |
| **SLF/WSL snow measurements** (Switzerland) | ~200 IMIS automatic stations, point time series of snow depth (HS) | **CC BY 4.0**, source reference to WSL/SLF required | Depth-vs-elevation/aspect statistics for Swiss candidate sites; validation of the depth model, not a raster source | [SLF data service](https://www.slf.ch/en/services-and-products/slf-data-service/) · [EnviDat IMIS](https://www.envidat.ch/dataset/imis-measuring-network) |
| **C-SNOW Sentinel-1 snow depth** (Lievens et al.) | 500 m over the European Alps 2017–2019; 1 km NH mountains 2016–2020; netCDF | **"May not be used for commercial purposes"** — incompatible with baking into a production asset | Research-grade cross-check of depth statistics only. **Must not be cooked into shipped data.** Flagged here so nobody reaches for it later by accident | [C-SNOW data portal](https://ees.kuleuven.be/eng/apps/project-c-snow-data/) · [paper](https://tc.copernicus.org/articles/16/159/2022/) |

**Key finding — there is no openly licensed high-resolution snow-depth raster for the Alps.**
Snow depth therefore enters the scene as a **parameterized deterministic layer** (consistent with
the terrain contract: "deterministic procedural layers with versioned seeds"): spatial *presence*
from the observed 20 m snow-cover composite, depth *magnitude* from elevation/aspect/slope/
curvature with climatological scaling calibrated against ERA5-Land and SLF station statistics.
This is honest physics-shaped input rather than fabricated precision: in mid-winter Alpine
conditions above ~2,000 m, snow cover is effectively continuous on terrain flatter than the rock
threshold anyway, and the visually important variation is wind-driven redistribution, which no
satellite product measures at our scales.

**Geometry decision (bare earth vs snow surface).** The cooked elevation field stays **bare
earth**. Snow depth is not added to terrain height in this slice: the camera-facing surfaces are
either groomed pistes or steep rock where depth barely displaces the surface at mesh scales, and
the terrain contract reserves snow depth as provider data. The production end-state — depth-aware
surface displacement smoothing drifts and filled gullies — is documented as follow-up work for the
provider system, not a W4 ingestion problem. (Believed: at the slice's distances the visual error
from bare-earth geometry is small compared to mesh resolution; this becomes falsifiable once W0's
harness exists.)

## 5. Validation imagery

Never ingested into the renderer — these are ground-truth references for the W0 comparison
harness, pinned by exact product ID in the capture metadata.

| Source | Resolution | License | Use | Access |
|---|---|---|---|---|
| **Sentinel-2 L2A** true colour (bands 4/3/2 at 10 m) | 10–20 m, winter scenes | Copernicus Sentinel legal notice (§4) | Winter snow-state and colour validation over the whole panorama footprint | Earth Search STAC (`https://earth-search.aws.element84.com/v1`, collections `sentinel-2-c1-l2a`/`sentinel-2-l2a`) over the AWS COG mirror, no credentials; or Copernicus Data Space (free registration). Caveat (**verified**): historical backfill on the AWS mirror is currently paused at the provider's request — the archive exists but very recent scenes may lag; CDSE is the primary path for newest data |
| **swisstopo SWISSIMAGE** | 10 cm lowlands / 20–25 cm Alps, RGB+NIR, 3-year cycle | swisstopo free-geodata terms (commercial use allowed, attribution `© swisstopo` / `Source: Federal Office of Topography swisstopo`) | Rock texture, forest structure, piste layout reference for Swiss candidates. Summer leaf-on — no snow state | STAC collection `ch.swisstopo.swissimage` / `dop10` on data.geo.admin.ch ([product info](https://www.swisstopo.admin.ch/en/orthoimage-swissimage-10)) |
| **Land Tirol orthophotos** | 20 cm RGB/CIR | CC BY 4.0 (**verified**) | Same for Austrian candidates | [tirol.gv.at orthophoto download](https://www.tirol.gv.at/sicherheit/geoinformationen-karten/freie-laserscandaten-und-orthofotos/) |
| **South Tyrol / Trentino orthophotos** | 20 cm class | CC0 / CC BY 4.0 respectively | Same for Dolomites candidates | Province geoportals |

## 6. Candidate locations

No exact match to the reference is claimed — the photograph has no usable metadata. Candidates are
scored on the things the scene actually needs: compositional similarity (high ski-area viewpoint,
layered ridges, rock/snow midground, valley haze), horizon complexity, data availability, and
ingestion friction.

### Candidate A — Säntis, Alpstein, Switzerland (47.2494°N, 9.3433°E, 2,502 m)

- **Visual fit: strong.** Europe's most prominent observation summit (2,021 m prominence);
  limestone Alpstein foreground peaks match the reference's rock/snow texture exactly; the arc of
  the Glarus and Bernese Alps layers to the horizon (Tödi 3,614 m at ~50 km, Bernese 4,000ers at
  ~100 km, Mont Blanc massif theoretically visible at ~200+ km on exceptional days); Lake
  Constance lowlands and Swiss plateau to the north produce exactly the valley-fog inversion
  filling the reference's valleys. Cable-car summit with groomed ski terrain on the Schwägalp side.
- **Data: excellent single-country ingest.** swissALTI3D 2 m covers everything out to the far
  field inside Switzerland; Austria (BEV 1 m CC BY) and Bavaria (DGM1 CC BY) adjoin for the
  eastern/northern fringe; GLO-30 covers everything regardless. SWISSIMAGE validation imagery.
  SLF IMIS snow statistics available in-region.
- **Risks:** above 2,000 m swissALTI3D is partly stereo-correlation (1–3 m vertical accuracy) —
  irrelevant at panorama scale but honest to note; the summit itself carries a large transmission
  tower complex (a deferred-props problem, and the camera can simply face away / stand slightly
  off-summit); no large frozen lake in the midground.

### Candidate B — Titlis / Engelberg, Uri Alps, Switzerland (46.7725°N, 8.4372°E, 3,238 m; cable-car viewpoint Klein Titlis ~3,020 m)

- **Visual fit: strongest compositional match.** The frozen **Trübsee** in its high valley sits in
  the near-mid field below the summit, matching the reference's most distinctive midground feature;
  glacier ski area with fenced pistes in the foreground; limestone summit rock (Verified: Titlis
  geology is limestone); deep central-Alpine position with the Bernese Oberland 4,000ers layering
  to the south and inversion-prone valleys north.
- **Data: same excellent Swiss pipeline as Säntis.** Above-2000 m stereo-correlation caveat applies
  to a larger fraction of the scene (most of the view is high). Glacier surfaces in the DTM are
  bare ice-era geometry — glacierization is small in footprint and read as snow anyway.
- **Risks:** high-alpine everything means the foreground/midground is more glaciated-smooth in
  places where the reference is rock-rough; the summit infrastructure is heavy (the rotating
  cable car, cliff walk) — again deferred props.

### Candidate C — Hintertux / Gefrorene-Wand-Spitzen, Zillertal Alps, Austria (47.0653°N, 11.6792°E, 3,288 m)

- **Visual fit: good but different.** The most dramatic high-alpine far field of the three —
  surrounded by glaciated 3,000–3,500 m peaks of the main Alpine ridge, with the Zillertal valley
  haze below and the Dolomites/High Tauern layered beyond. Midground is granite-gneiss and glacier
  rather than limestone ledges — rougher-grain, less stratified than the reference texture.
- **Data: best raw elevation quality.** National 1 m lidar CC BY 4.0 (true lidar everywhere — no
  stereo-correlation caveat), Tirol 0.5 m sheets, orthophotos 20 cm CC BY. Single-country for the
  near and mid field; South Tyrol CC0 covers the Italian far field to the south — a rare
  multi-country ingest with zero licensing friction.
- **Risks:** glacier-dominated near field (the reference is rockier); no frozen-lake midground
  feature; ski area is on the glacier itself.

### Considered and not recommended

- **Rosengarten/Catinaccio or Marmolada, Dolomites (IT).** The Dolomite towers are the best
  rock-texture match anywhere, and this repository already cooks Rosengarten TINITALY data.
  South Tyrol (CC0) and Trentino (CC BY 4.0) lidar coverage is excellent, but the Belluno/Veneto
  side — including half of Marmolada itself — has no comparably open high-resolution DTM, so the
  ingest fractures exactly where the panorama peaks. TINITALY 10 m covers the gap uniformly but
  gives up the 0.5–2.5 m near field. **Verdict: keep as the documented fallback.** If the art
  direction later prioritizes Dolomite rock towers over compositional match, Rosengarten (entirely
  inside the South-Tyrol/Trentino open-data footprint) becomes attractive.
- **Zugspitze (DE/AT).** Fine panorama, but the summit straddles the border, so even the near
  field requires stitching two national datasets and datums from day one — ingestion friction
  with no visual payoff over the Swiss candidates.

### Recommendation

**Primary: Säntis** — best balance of compositional match (limestone texture, valley inversion,
huge layered arc), the simplest licensing story (one country for everything that matters), and the
lowest ingestion friction. **Alternate: Titlis** if the frozen-lake midground and the high glacial
foreground are judged essential to the composition — same data pipeline, same effort. **Third:
Hintertux** if maximum elevation-data quality is preferred over limestone texture. The ingest
architecture below is location-agnostic; committing to one location is a user decision (§9 step 0)
because it triggers the bulk downloads.

## 7. Multi-resolution ingest architecture

### 7.1 What belongs where

**Elevation pages (the cooked cube-sphere catalog) hold exactly one thing: the composited
bare-earth height field.** No land cover, no snow, no validation data — the hierarchy is the single
geometric truth that LOD selection, stitching, bounds, and screen-error all depend on. The height
field is assembled from nested zones, composited by the existing priority/fading machinery
(`prepare_region.py` rasters into `cook-elevation --region`):

| Zone | Source | Extent (for the Säntis recipe; scale equivalents for others) | Cooked depth | Approx. payload |
|---|---|---|---|---|
| **G — global base** | ETOPO 2022 unrestricted, downsampled to equirectangular 16-bit PNG + JSON sidecar (the existing `Heightmap` input path) | Whole Earth, 2:1 equirectangular (16,384×8,192 ≈ 2.4 km/px at equator — finer than the coarsest cooked level needs) | uniform base level 5–6 | 7–28 MB |
| **B — alpine wide arc** | GLO-30 tiles mosaicked into one priority-0 regional `.f32` (full 1 arcsec) | Alpine visibility envelope: lon 5.5–13.5°E, lat 44.5–48.6°N (~620×455 km around Säntis) plus feather margin | level 13 default (76 m/vertex); level 14 quality dial (38 m, closest level to the 30 m input) | ~300 MB at L13; ~1.2 GB at L14 |
| **C — regional high-res** | swissALTI3D 2 m resampled to 10 m (block-averaged), one priority-1 `.f32` | ~80×60 km around the camera: lon 8.82–9.87°E, lat 46.98–47.52°N default; outer envelope dial lon 8.3–10.0°E, lat 46.8–47.7°N (~130×100 km) — tune in validation | level 16 (9.6 m/vertex, matches 10 m input) | ~315 MB at 80×60 km (60×45 km: ~180 MB; 130×100 km: ~855 MB — cost is quadratic in extent) |
| **D — near field** | swissALTI3D at native 2 m, one priority-2 `.f32` | ~19×15 km around the viewpoint: lon 9.22–9.47°E, lat 47.18–47.32°N | level 18 (2.4 m/vertex) | ~310 MB (L17 dial: ~80 MB, undersamples input 2×) |

Total cooked asset order **1 GB at the recommended defaults, up to ~2.4 GB with every quality
dial maxed** (estimates ±50 % from face-warp distortion and refinement boundary effects — measure
on first cook). Payload is dominated by the finest leaf level in each zone: cost per zone scales
with (extent ÷ vertex spacing)², which is why the small near field costs as much as the wide arc.
`--quads 32` quarters page counts per area at equal storage — an I/O granularity dial, not a
quality one. Runtime cost is unaffected by asset size — pages stream on demand within the
existing budgets. Estimated cook cost is hundreds of millions of height samples; unmeasured, but
the sampler is cheap trig plus raster lookups — expect tens of minutes single-threaded, and
parallelizing `cook::bake` is the documented mitigation if it hurts. The existing Rosengarten
example proves the mechanism end-to-end at zone-C scale already.

**Zone boundary sizes are dials, not constants.** The sizing rule is the visibility analysis in
§1: zone B must cover everything that can silhouette above the horizon (~250 km for full terrain,
further only for 3,500 m+ massifs, which the wide arc contains anyway); zone C must cover the
rock-texture midground (1–40 km); zone D covers what a viewer can resolve as individual ground
forms (≤5 km, plus margin for camera movement).

**Required cooker evolution (not W4 tooling; terrain-crate work, coordinated with W3):** the
`cook-elevation` binary currently refines *every* `--region` to the same `--levels` depth. The
zoned design needs per-region target levels — e.g. `--region FILE.f32@LEVEL` or a repeated
`--region-level` pair — passed into the existing `refine` closure as
`regions.iter().any(|(region, depth)| key.level() < depth && region.intersects(key))`. This is a
small, production-shaped change to `crates/terrain/src/bin/cook_elevation.rs` owned by the terrain
workstream; until it lands, the pipeline can still be validated end-to-end at uniform depth on a
small crop. W4's completion does not depend on it.

### 7.2 Surface-state provider tiles (not elevation)

Snow, forest, and land-cover data travel in **parallel raster layers**, never in the elevation
pages. The contract proposed for the implementation workstreams (W2 consumes, F8/F12 formalize):

- Prepared with the same georeferencing discipline as elevation rasters: bounded EPSG:4326,
  JSON sidecar, NaN or explicit nodata for gaps, provenance manifest — but with a `kind` field
  distinguishing `snow-cover-fraction` (float 0–1), `forest-density` (float 0–1),
  `forest-leaf-type` (uint8 class), `land-cover-class` (uint8 class), so no layer can be
  mistaken for metres of elevation. Categorical rasters are nearest-neighbour resampled;
  continuous cover fractions are block-averaged (physically meaningful at every scale).
- Resolution tiers follow need, not availability: snow cover at native 20 m and forest at native
  10 m everywhere the layers exist — already finer than zone B's display scale needs, and no
  near-field super-resolution is added because material detail (W2) owns the close-range read.
  For scale awareness: a zone-B-spanning layer at native resolution is a few hundred million
  samples (~1–3 GB as raw f32, far less once quantized and tiled) — storage is not the
  constraint; the consumer tiling contract is.
- **Snow state for the slice is one static composite**: mid-winter (January–February) gap-filled
  fractional snow cover, fixed window and fixed input product IDs recorded in the manifest —
  determinism per the project's time/seed rules. On-ground fraction (FSC-OG) is the primary
  channel; top-of-canopy is retained as a separate channel for future canopy-snow work.
- **Snow depth is parameterized**, per §4: a versioned config (elevation/aspect/slope coefficients
  + seed) calibrated against ERA5-Land and SLF statistics — an input document, not a raster.
- **Rock exposure** is not a downloaded layer: it is derived from the same cooked DEM
  (slope/curvature) plus land-cover bare-ground classes, inside the material system. W4 delivers
  the inputs; the derivation is W2's shading logic.
- Runtime ingestion of these layers as provider tiles is F8/W2 contract work. W4's deliverable is
  the aligned, licensed, manifest-documented raster set plus this contract.

### 7.3 Ingest economics — do not mirror what you can window

All primary high-res sources are Cloud-Optimized GeoTIFFs on plain HTTP. rasterio/GDAL reads them
through `/vsicurl/` with HTTP range requests, so **mosaicking and downsampling read only the
windows/overviews actually needed** — no bulk tile mirroring. This is the default documented mode
for exploration. For production cooking, inputs are pinned as local files so the provenance
manifest can carry SHA-256 content hashes (§8); `/vsicurl/` inputs are recorded by URL and version
instead, since a content hash would defeat the point of windowed access. Neither mode is a bulk
download; the bulk step is a separate explicit user decision.

## 8. Provenance and attribution plumbing

The cook asset must carry auditable provenance: `regional-sources.json` already flows source
strings into the cooked catalog. This workstream extends `prepare_region.py` so every sidecar
also records a structured `inputs` array — per-input file name, byte size, SHA-256 content hash,
and priority order. That makes every cooked raster traceable to exact input bytes, which is what
the attribution matrix below needs in practice when notices are assembled for a shipped asset.
Hashes are computed only for regular local files; URLs and GDAL virtual paths are recorded
verbatim with `sha256: null` rather than triggering a full download.

**Attribution matrix for the recommended (Säntis) asset set** — every row verified at source:

| Dataset | Required notice |
|---|---|
| ETOPO 2022 | Citation requested (norm, not legal condition): NOAA NCEI, doi:10.25921/fd45-gt74 |
| Copernicus GLO-30 | `produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved` + downstream no-liability sentence when redistributing |
| swissALTI3D / SWISSIMAGE | `Source: Federal Office of Topography swisstopo` / `© swisstopo` |
| HRL TCD/DLT, HR-WSI snow | `Generated using European Union's Copernicus Land Monitoring Service information` |
| Sentinel-2 | `Contains modified Copernicus Sentinel data [year]` |
| ESA WorldCover (if used) | `© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium` |
| ERA5-Land (calibration only) | `contains modified Copernicus Climate Change Service information [year]` + CDS citation |
| SLF IMIS (calibration only) | Source reference to WSL Institute for Snow and Avalanche Research SLF, www.slf.ch |
| MeteoSwiss climate normals and SwissMetNet (forcing input, §4.1) | `Source: MeteoSwiss` (CC BY) |

Cooked derivatives are permissible for every row above — none of the licenses forbids
redistribution of modified data, and all attribution obligations are notice-style. The single
hard exclusion is C-SNOW (non-commercial), which is why it is calibration-cross-check-only.
**Residual legal care:** the Copernicus DEM licence requires that redistributed copies carry the
no-liability sentence toward downstream users; bundling that sentence into the same notice file
satisfies it. None of this is legal advice; it is a careful reading of the cited licence texts.

## 9. Concrete acquisition recipes

Everything below is deterministic and safe: downloads are plain HTTP GETs of immutable artefacts,
and processing reads local files. **Nothing here has been executed for bulk data.** Commands assume
`uv` (already the repo's tool-runner pattern) and the AWS CLI only where `--no-sign-request` is
shown. Tile loops are written out explicitly so the download volume is visible before anybody
runs them. Honest budget for the recommended Säntis defaults: **zone B ≈ 2–4 GB** (45 GLO-30
tiles at ~40–90 MB compressed each — mountain tiles compress worst), **zones C+D ≈ 5 GB**
(~5,000 swissALTI3D 2 m tiles at ~1 MB covering the 80×60 km crop; the zone-D box is contained
in it), **zone G ≈ 0.4 GB** (single netCDF) — call it **8–10 GB total**, dominated by the zone-C
tile count, which scales quadratically if the crop grows. Windowed `/vsicurl/` exploration reads
a small fraction of that.

### Step 0 — user decision gates

1. Pick the location (recommendation: Säntis; alternates scale the same recipes).
2. Approve the download budget for zones B–D.
3. Only then run acquisition. Those two gates are exactly the "explicit user decision" the
   plan requires — everything after them is mechanical.

### Step 1 — global base (zone G)

```sh
# ETOPO 2022, unrestricted ice-surface grid, 60 arcsec global single file (~395 MB netCDF).
# Exact file name verified on the THREDDS catalog before running; the directory is:
#   https://www.ngdc.noaa.gov/thredds/fileServer/global/ETOPO2022/60s/
curl -fL -o target/elevation-src/etopo2022-60s.nc \
  'https://www.ngdc.noaa.gov/thredds/fileServer/global/ETOPO2022/60s/60s_surface_elev_netcdf.nc'

# Resample to the cooker's equirectangular 16-bit PNG + sidecar (m, sea-level reference).
# The warp target is exactly 2:1 north-up equirectangular — the layout the Heightmap
# loader hard-requires — so orientation and registration of the source do not matter.
uv run --with rasterio --with numpy python3 - <<'EOF'
import json
import numpy as np
import rasterio
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject

SOURCE = "target/elevation-src/etopo2022-60s.nc"
# If rasterio refuses the bare path, inspect the subdataset list first and open the
# elevation variable explicitly, e.g. rasterio.open(f"netcdf:{SOURCE}:z").
with rasterio.open(SOURCE) as src:
    elevation = np.full((8192, 16384), np.nan, dtype=np.float32)
    reproject(
        rasterio.band(src, 1), elevation,
        src_nodata=src.nodata, dst_nodata=np.nan,
        dst_transform=from_bounds(-180.0, -90.0, 180.0, 90.0, 16384, 8192),
        dst_crs="EPSG:4326", resampling=Resampling.average,
    )
# Sanity probes (loose, deterministic): the Himalaya must be high, the mid-Atlantic deep.
def probe(lon, lat):
    col = int((lon + 180.0) / 360.0 * 16384)
    row = int((90.0 - lat) / 180.0 * 8192)
    window = elevation[max(0, row - 4):row + 4, max(0, col - 4):col + 4]
    return float(np.nanmax(window)) if np.isfinite(window).any() else float("nan")
assert probe(86.9, 28.0) > 5000.0, "Himalaya probe failed — orientation or units wrong"
assert probe(-40.0, 30.0) < 0.0, "Atlantic probe failed — orientation or units wrong"
assert not np.isnan(elevation).all()
elevation = np.nan_to_num(elevation, nan=0.0)  # any stray gaps read as sea level
lo, hi = -11000.0, 9000.0  # spans Challenger Deep to Everest; 0.31 m quantization
gray16 = np.round(np.clip((elevation - lo) / (hi - lo), 0.0, 1.0) * 65535.0).astype(np.uint16)
with rasterio.open(
    "target/elevation-src/earth_elevation.png", "w", driver="PNG",
    width=16384, height=8192, count=1, dtype="uint16",
) as dst:
    dst.write(gray16, 1)
with open("target/elevation-src/earth_elevation.json", "w") as f:
    json.dump({"min": lo, "max": hi, "projection": "equirectangular", "unit": "m"}, f)
print("earth_elevation.png written: 16384x8192, 0.31 m/LSB")
EOF
```

Note: confirm the exact 60 s file name in the THREDDS catalog first (the folder listing is the
source of truth; the name above follows NOAA's published pattern but is **believed**, not
verified). If the 15 arcsec tiles are preferred later, the same script mosaics them — the output
contract does not change. Grid-vs-cell registration shifts half a pixel at 1.8–0.9 km scale —
irrelevant at base level 5–6, documented here so nobody "fixes" it later.

### Step 2 — alpine wide arc (zone B)

```sh
# GLO-30 tiles for lon 5..13°E, lat 44..48°N — 9 × 5 = 45 tiles of 1°.
# Naming pattern verified against the bucket readme: resolution code 10 = GLO-30.
for lon in 5 6 7 8 9 10 11 12 13; do
  for lat in 44 45 46 47 48; do
    tile=$(printf 'Copernicus_DSM_COG_10_N%02d_00_E%03d_00_DEM' "$lat" "$lon")
    aws s3 cp --no-sign-request \
      "s3://copernicus-dem-30m/${tile}/${tile}.tif" \
      "target/elevation-src/glo30/${tile}.tif"
  done
done

# Mosaic into the priority-0 regional raster at native 1 arcsec:
uv run crates/terrain/tools/prepare_region.py \
  --output target/regional-elevation/alpine-arc.f32 \
  --bounds 5.5 44.5 13.5 48.6 \
  --arc-seconds 1.0 \
  --source 'produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved' \
  target/elevation-src/glo30/*.tif
```

Caveats recorded for the implementer: the box corners reach the Ligurian Sea and the northern
Adriatic, where GLO-30 has no tiles — absent tiles read as NaN and fall through to the ETOPO
base, which is exactly right (the base carries sea level and bathymetry); longitude spacing is
uniform 1 arcsec because the Alps sit below 50°N; the mirror's tiles have shared edges trimmed,
so no double-counting at seams. GLO-30 tiles are `RasterPixelIsPoint` (grid registration) while
the output raster is cell-registered, so even at matching 1 arcsec spacing the reprojection
resamples with a half-pixel phase shift — a one-time bilinear smoothing well below the 30 m
posting, inherent to the uniform pipeline and not worth a special case.
Before running, confirm the 45 tile names exist in `tileList.txt`
(`aws s3 cp --no-sign-request s3://copernicus-dem-30m/tileList.txt -`).
**Memory note:** the zone-B intermediate at 1 arcsec is 28,800×14,760 samples — the f32 raster is
~1.7 GB and reprojection holds a second working array of the same size. That fits a development
machine comfortably but is worth knowing before shrinking `--arc-seconds` further; zone C/D
intermediates are ~330 MB and ~500 MB respectively at the documented spacings.

### Step 3 — regional high-res (zone C) and near field (zone D)

```sh
# swissALTI3D tiles are immutable per survey year; the STAC API resolves which years
# cover the crop. Exploratory mode — windowed remote reads, no mirroring:
#   GDAL reads /vsicurl/ paths directly; prepare_region.py accepts them as inputs.
# Production mode — pin local copies first (documented in the manifest by sha256).
python3 - <<'EOF'
# Resolve tile lists from the swisstopo STAC API (bbox in EPSG:4326), choosing the 2 m assets:
#   zone C: items?bbox=8.82,46.98,9.87,47.52  -> target/elevation-src/swissalti3d-tiles.txt
#   zone D: items?bbox=9.22,47.18,9.47,47.32  -> target/elevation-src/swissalti3d-near-tiles.txt
# (STAC API endpoint: https://data.geo.admin.ch/api/stac/v0.9/collections/ch.swisstopo.swissalti3d/items)
EOF

# Zone C: mosaic/resample to ~10 m (0.3 arcsec is 9.3 m in latitude — close enough
# to 10 m that the regridding is benign, and it keeps the raster math simple).
# --resampling average is the correct aggregation here: 2 m -> 9.3 m is a ~4x
# downsample, and the box mean is the true footprint average — GDAL bilinear's
# ratio-scaled tent kernel only approximates it (verified against rasterio 1.5.x;
# the difference is small but systematic, and average costs nothing extra).
uv run crates/terrain/tools/prepare_region.py \
  --output target/regional-elevation/saentis-regional.f32 \
  --bounds 8.82 46.98 9.87 47.52 \
  --arc-seconds 0.3 \
  --resampling average \
  --source 'Source: Federal Office of Topography swisstopo (swissALTI3D), modified: resampled to 0.3 arcsec' \
  $(cat target/elevation-src/swissalti3d-tiles.txt)

# Zone D: native 2 m ≈ 0.0648 arcsec latitude; use 0.06 arcsec. Default bilinear is
# correct here — this is a near-1:1 regrid (slight upsample), not a downsample:
uv run crates/terrain/tools/prepare_region.py \
  --output target/regional-elevation/saentis-near.f32 \
  --bounds 9.22 47.18 9.47 47.32 \
  --arc-seconds 0.06 \
  --source 'Source: Federal Office of Topography swisstopo (swissALTI3D), modified: resampled to 0.06 arcsec' \
  $(cat target/elevation-src/swissalti3d-near-tiles.txt)
```

The 0.5 m product is available for the closest few kilometres if zone D proves too soft in
validation — a documented dial, not the default, because stereo-correlation above 2,000 m means
the effective information content does not always match the nominal 0.5 m posting.

### Step 4 — cook

```sh
# Requires the per-region-level cooker extension (§7.1). Target invocation:
cargo run --release -p terrain --features heightmap --bin cook-elevation -- \
  target/elevation-src/earth_elevation.png target/terrain-assets/saentis \
  --quads 16 --base-level 5 \
  --region target/regional-elevation/alpine-arc.f32@13 \
  --region target/regional-elevation/saentis-regional.f32@16 \
  --region target/regional-elevation/saentis-near.f32@18 \
  --levels 18
# Until per-region levels exist: validate end-to-end on a small crop at uniform depth,
# exactly like the existing Rosengarten example in crates/terrain/README.md.
```

### Step 5 — surface-state layers

```sh
# Snow: HR-WSI GFSC on-ground fraction, fixed window Jan–Feb 2024, median composite.
# Products are per-Sentinel-2-granule (the Alpstein sits in UTM zone 32, band T;
# exact 100 km tile ids are resolved on the CDSE catalogue at acquisition) on CDSE S3
# (/eodata/CLMS/bio-geophysical/snow_cover_extent/...) — requires free CDSE registration.
# Composite = median of valid observations per pixel; exact product ID list goes into
# the layer manifest. NOT scripted here: selection requires interactive quality review.
#
# Forest: HRL TCD + DLT, year 2021 (aligned with WorldCover epoch), 100×100 km tile
# E028N046-ish covering the crop — verify tile naming on the CDSE catalogue.
#
# Both layers are reprojected to bounded EPSG:4326 rasters with the surface-state
# sidecar contract of §7.2 (implementation-phase tooling; categorical nearest-neighbour,
# fractions block-averaged).
```

### Step 6 — validation imagery pins

```sh
# Sentinel-2 L2A winter scenes over the crop, cloud-minimal, e.g. via Earth Search STAC:
curl -s 'https://earth-search.aws.element84.com/v1/search' \
  -H 'content-type: application/json' \
  -d '{"collections":["sentinel-2-c1-l2a"],
       "bbox":[8.3,46.8,10.0,47.7],
       "datetime":"2024-01-01T00:00:00Z/2024-02-29T23:59:59Z",
       "query":{"eo:cloud_cover":{"lt":10}},"limit":20}' | python3 -m json.tool
# Pin 1–3 granule IDs in the capture metadata; download per-granule COGs only when
# the comparison harness needs them (each granule ~hundreds of MB for the RGB bands).
```

## 10. Open questions and risks

1. **Exact 60 s ETOPO 2022 file name** — believed, not verified; read the THREDDS catalog when
   acquisition starts. Low risk: worst case is mosaicking the 15 arcsec tiles instead.
2. **GLO-30 restricted-tile list drift** — the public-release exclusions have only ever shrunk
   and never touched the Alps; re-verify `tileList.txt` covers all 45 recipe tiles at acquisition
   time. Fallback: fill single missing tiles from CDSE (free registration) or accept NaN fallthrough.
3. **swissALTI3D above-2000 m quality** — stereo-correlation vertical accuracy 1–3 m in the exact
   areas we render up close. Mitigations if validation exposes it: cross-check against SWISSIMAGE
   stereo, or fall back to Hintertux (true lidar everywhere). Only measurable once W0's harness
   exists.
4. **Cook time and asset size at the recommended depths** — estimated, unmeasured. First full cook
   doubles as the measurement; the dials are zone extents, per-zone levels, and `--quads`.
5. **Whether bare-earth geometry suffices for deep-snow shaping** (§4 geometry decision) —
   falsifiable once the W0/W2 loop renders snow. If drifts read wrong at close range, snow-depth
   displacement becomes provider work, not a re-ingest.
6. **CLMS catalogue migration** (**verified**): HR-S&I production concluded and products are
   migrating to the HR-WSI/CDSE catalogue through 2026 — access paths for snow products may move;
   the licence does not change. Pin exact S3 paths at acquisition time.
7. **Sentinel-2 AWS mirror backfill pause** (**verified**) — use CDSE for scenes newer than the
   mirror's coverage; the pinned-validation-granule workflow is unaffected because the granules
   are historical.
8. **Vertical datums** — mixed by design (§2.2 decision). If a seam ever shows in validation,
   the feather width is the first dial, not a geoid model.
9. **Lake ice / water** — lakes in the reference are props and shading (deferred), but a water-mask
   layer may be wanted later. No open alpine water-mask decision was needed for this plan;
   national topographic vector products (swissTLM3D, also free) are the documented starting point.

## 11. Next implementation steps

In dependency order; ownership notes refer to the workstream boundaries in the plan:

0. **User decision:** location (recommended: Säntis) and download budget.
1. *(W4 tooling, this repo)* Land the `prepare_region.py` extensions — provenance manifest
   (per-input SHA-256) and the `--resampling` mode selection — implemented alongside this
   document with tests (`crates/terrain/tools/`).
2. *(terrain crate, coordinated with W3)* Per-region cook levels in `cook-elevation` (§7.1) —
   small, specified, and prerequisite for zoned cooking at full scale.
3. Acquire zone G base (single file) and cook a uniform-depth smoke test of the whole chain on a
   small crop — proves ETOPO→PNG→cook before any bulk download.
4. Acquire zones B–D per the recipes; cook the full asset; record cook time, asset size, page
   counts into the W3 residency report.
5. *(implementation phase tooling)* Surface-state raster preparation per the §7.2 contract —
   nearest-neighbour categorical, block-averaged fractions, `kind`-tagged sidecars. Reuses the
   `prepare_region.py` reprojection core; do not start before the provider-tile consumer contract
   in W2/F8 is sketched, so the format is designed once against a real reader.
6. Snow composite selection: interactive quality review of GFSC frames in the pinned window;
   write the product-ID list into the layer manifest.
7. Pin validation granules (step 6 recipe) into the W0 capture metadata.
8. Calibration pass for the snow-depth parameters against ERA5-Land/SLF — produces the versioned
   config document, not code.

## Appendix — key URLs

- Copernicus DEM licence (GLO-30): <https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Data/DEM/resources/license/License-COPDEM-30.pdf>
- Copernicus DEM product handbook v6.1: <https://dataspace.copernicus.eu/sites/default/files/media/files/2026-10/geo1988-copernicusdem-spe-002_producthandbook_i6.1.pdf>
- AWS mirror readme (tile naming, spacing tables): <https://copernicus-dem-30m.s3.amazonaws.com/readme.html>
- Copernicus DEM collection page: <https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/collections-description/COP-DEM>
- ETOPO 2022 user guide: <https://www.ngdc.noaa.gov/mgg/global/relief/ETOPO2022/docs/1.2%20ETOPO%202022%20User%20Guide.pdf>
- ETOPO product page: <https://www.ncei.noaa.gov/products/etopo-global-relief-model>
- swissALTI3D: <https://www.swisstopo.admin.ch/en/height-model-swissalti3d> · terms <https://www.swisstopo.admin.ch/en/terms-of-use-free-geodata-and-geoservices>
- BEV ALS DTM: <https://www.bev.gv.at/Services/Produkte/Digitales-Gelaendehoehenmodell/ALS-Hoehenraster.html>
- Tirol geodata: <https://www.tirol.gv.at/sicherheit/geoinformationen-karten/freie-laserscandaten-und-orthofotos/>
- South Tyrol DTM record: <https://geonetwork1.civis.bz.it/geonetwork/srv/api/records/p_bz:Elevation:DigitalTerrainModel-2.5m>
- Trentino lidar: <https://www.provincia.tn.it/News/Approfondimenti/Rilievo-Lidar-del-territorio-della-Provincia-di-Trento>
- TINITALY: <https://tinitaly.pi.ingv.it/Download_Area1_1.html> · <https://doi.org/10.13127/tinitaly/1.1>
- Bavaria DGM1: <https://geodaten.bayern.de/opengeodata/OpenDataDetail.html?pn=dgm1>
- ESA WorldCover: <https://worldcover2021.esa.int/download> · <https://zenodo.org/records/7254221>
- CLMS data policy: <https://land.copernicus.eu/en/data-policy>
- HR-WSI FSC: <https://land.copernicus.eu/en/products/snow/fractional-snow-cover>
- TCD 10 m: <https://land.copernicus.eu/en/products/high-resolution-layer-forests-and-tree-cover/tree-cover-density-2018-present-raster-10-m-europe-yearly>
- Sentinel legal notice: <https://sentinels.copernicus.eu/documents/247904/690755/Sentinel_Data_Legal_Notice>
- Sentinel-2 COG mirror: <https://registry.opendata.aws/sentinel-2-l2a-cogs/>
- ERA5-Land: <https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land?tab=overview>
- SLF data service: <https://www.slf.ch/en/services-and-products/slf-data-service/>
- C-SNOW (non-commercial — do not bake): <https://ees.kuleuven.be/eng/apps/project-c-snow-data/>
- Reference for per-country European open-DEM download mechanics: <https://github.com/mapterhorn/mapterhorn/tree/main/source-catalog> (third-party project, useful cross-check of URL patterns)
