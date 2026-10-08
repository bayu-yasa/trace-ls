/**
 * TRACE-LS - criterion extraction for West Java (Google Earth Engine Code Editor)
 * ---------------------------------------------------------------------------
 * Produces the analysis grid used by the TRACE-LS Python workflow:
 *   1. trace_ls_grid_partA_terrain_500m.csv  terrain, land cover, material,
 *                                            streams, population, admin code
 *   2. trace_ls_grid_partB_rain_500m.csv     CHIRPS rainfall criteria
 *   3. trace_ls_admin_units.csv              adm2_code, adm2_name, area_km2
 * Every row is one 500 m cell of a UTM 48S (EPSG:32748) grid; x_m / y_m are
 * the cell-centre coordinates used to merge the two parts in Python.
 *
 * Usage: paste into https://code.earthengine.google.com, check CFG, press Run,
 * then start the three tasks in the "Tasks" tab.  Download the CSVs from
 * Google Drive into the repository folder data/.
 *
 * Datasets (Earth Engine catalogue IDs)
 *   COPERNICUS/DEM/GLO30_2024_1         Copernicus DEM GLO-30
 *   UCSB-CHG/CHIRPS/DAILY               CHIRPS daily precipitation
 *   ESA/WorldCover/v200                 ESA WorldCover 10 m 2021
 *   OpenLandMap/SOL/SOL_CLAY-WFRACTION_USDA-3A1A1A_M/v02   clay content
 *   MERIT/Hydro/v1_0_1                  MERIT Hydro (upstream area)
 *   WorldPop/GP/100m/pop                WorldPop population
 *   WM/geoLab/geoBoundaries/600/ADM1, ADM2   administrative boundaries (default)
 */

var CFG = {
  cellSize: 500,                 // metres
  crs: 'EPSG:32748',             // WGS 84 / UTM zone 48S
  rainFirstYear: 2001,
  rainLastYear: 2023,            // inclusive (23 full years)
  riverUpaKm2: 5,                // stream = MERIT upstream area >= this value
  popYear: 2020,
  // Optional geological map uploaded as a FeatureCollection asset with an
  // integer property holding the proposal lithology class score (1-3).
  lithoAsset: null,              // e.g. 'projects/your-project/assets/geologi_jabar'
  lithoField: 'litho_score',
  // Optional regency/city boundaries (e.g. BIG/BPS). Default: geoBoundaries v6.0 ADM2.
  adminAsset: null,
  adminNameField: 'shapeName',
  excludeUnits: ['Waduk Cirata'],   // reservoir polygon, not an administrative unit
  province: 'West Java',
  exportFolder: 'TRACE_LS',
  tileScale: 8
};

// ------------------------------------------------------------------ region
// Province and regency/city boundaries from geoBoundaries v6.0 (ADM1 2017, ADM2 2020),
// which contain all 27 West Java units (FAO GAUL 2015 has only 25 for this province).
var adm1 = ee.FeatureCollection('WM/geoLab/geoBoundaries/600/ADM1')
  .filter(ee.Filter.eq('shapeGroup', 'IDN'))
  .filter(ee.Filter.eq('shapeName', CFG.province));
print('Province features found (must be 1):', adm1.size());
var region = adm1.geometry();

var adminRaw = CFG.adminAsset ? ee.FeatureCollection(CFG.adminAsset)
  : ee.FeatureCollection('WM/geoLab/geoBoundaries/600/ADM2')
      .filter(ee.Filter.eq('shapeGroup', 'IDN'))
      .filterBounds(region)
      .map(function (f) {   // keep units whose centroid lies inside the province
        return f.set('inside', region.contains(f.geometry().centroid(100), 100));
      })
      .filter(ee.Filter.eq('inside', true))
      .filter(ee.Filter.inList('shapeName', CFG.excludeUnits).not());
// numeric codes 1..n (sorted by name) for rasterisation
var adminList = adminRaw.sort(CFG.adminNameField).toList(200);
var admin = ee.FeatureCollection(ee.List.sequence(0, adminList.size().subtract(1)).map(function (i) {
  var f = ee.Feature(adminList.get(i));
  return f.set('adm2_code', ee.Number(i).add(1)).set('adm2_name', f.get(CFG.adminNameField));
}));
print('Regency/city units (expected 27):', admin.size(),
      ee.List(admin.aggregate_array('adm2_name')).join(', '));

var proj = ee.Projection(CFG.crs).atScale(CFG.cellSize);

function agg(img, reducer, maxPx) {
  // aggregate a native-resolution image to the 500 m analysis grid
  return img.reduceResolution({reducer: reducer, maxPixels: maxPx || 1024})
            .reproject({crs: proj});
}

// ------------------------------------------------------------------ terrain
var demCol = ee.ImageCollection('COPERNICUS/DEM/GLO30_2024_1').filterBounds(region);
var demProj = demCol.first().select('DEM').projection();
var dem = demCol.select('DEM').mosaic().setDefaultProjection(demProj);
var slope = ee.Terrain.slope(dem);                                   // degrees, 30 m
var slopeMean = agg(slope, ee.Reducer.mean(), 1024).rename('slope_mean');
var elevMean = agg(dem, ee.Reducer.mean(), 1024).rename('elev_mean');
var relief = agg(dem, ee.Reducer.max(), 1024)
  .subtract(agg(dem, ee.Reducer.min(), 1024)).rename('relief');

// ------------------------------------------------------------------ land cover fractions
var wc = ee.ImageCollection('ESA/WorldCover/v200').first().select('Map');
var classes = [10, 20, 30, 40, 50, 60, 80, 90, 95];
var lcBands = classes.map(function (c) {
  return wc.eq(c).rename('lc_' + c);
});
var lcFrac = agg(ee.Image.cat(lcBands).setDefaultProjection(wc.projection()),
                 ee.Reducer.mean(), 4096);

// ------------------------------------------------------------------ material
var clay = ee.Image('OpenLandMap/SOL/SOL_CLAY-WFRACTION_USDA-3A1A1A_M/v02').select('b30');
var soilClay = agg(clay, ee.Reducer.mean(), 64).rename('soil_clay');
var litho;
if (CFG.lithoAsset) {
  litho = ee.FeatureCollection(CFG.lithoAsset)
    .reduceToImage([CFG.lithoField], ee.Reducer.first())
    .reproject({crs: proj}).rename('litho_score');
} else {
  litho = ee.Image.constant(-9999).rename('litho_score');
}

// ------------------------------------------------------------------ distance to streams
var merit = ee.Image('MERIT/Hydro/v1_0_1');
var meritProj = merit.select('upa').projection();
var streams = merit.select('upa').gte(CFG.riverUpaKm2).unmask(0);
var distStream = streams.fastDistanceTransform(300).sqrt()
  .multiply(ee.Image.pixelArea().sqrt())
  .reproject({crs: meritProj});                                      // metres, ~90 m
var distRiver = agg(distStream.setDefaultProjection(meritProj), ee.Reducer.mean(), 64)
  .rename('dist_river');

// ------------------------------------------------------------------ population
var pop = ee.ImageCollection('WorldPop/GP/100m/pop')
  .filterBounds(region).filter(ee.Filter.eq('year', CFG.popYear)).mosaic()
  .setDefaultProjection(ee.ImageCollection('WorldPop/GP/100m/pop')
    .filterBounds(region).first().projection());
// area-weighted: density (persons/m2) averaged over the cell, times cell area
// (a plain weighted sum in reduceResolution returns a mean-like value)
var popSum = agg(pop.select('population').divide(ee.Image.pixelArea()), ee.Reducer.mean(), 64)
  .multiply(CFG.cellSize * CFG.cellSize).rename('pop');

// ------------------------------------------------------------------ admin code
var admImg = admin.reduceToImage(['adm2_code'], ee.Reducer.first())
  .reproject({crs: proj}).rename('adm2_code');

// ------------------------------------------------------------------ rainfall (CHIRPS)
var chirps = ee.ImageCollection('UCSB-CHG/CHIRPS/DAILY').select('precipitation')
  .filterBounds(region);
var chirpsProj = chirps.first().projection();
var years = ee.List.sequence(CFG.rainFirstYear, CFG.rainLastYear);
var annual = ee.ImageCollection(years.map(function (y) {
  var s = ee.Date.fromYMD(y, 1, 1);
  var e = s.advance(1, 'year');
  var daily = chirps.filterDate(s, e);
  var total = daily.sum().rename('rain_map');
  var nWin = e.difference(s, 'day').subtract(2);      // number of 3-day windows
  var r3 = ee.ImageCollection(ee.List.sequence(0, nWin.subtract(1)).map(function (d) {
    var d0 = s.advance(d, 'day');
    return daily.filterDate(d0, d0.advance(3, 'day')).sum();
  })).max().rename('rain_r3max');
  return total.addBands(r3).set('year', y);
}));
var rain = annual.mean().setDefaultProjection(chirpsProj).resample('bilinear')
  .reproject({crs: proj});

// ------------------------------------------------------------------ sampling helpers
function addCoords(fc) {
  return fc.map(function (f) {
    var ll = f.geometry().transform('EPSG:4326', 1).coordinates();
    var xy = f.geometry().transform(CFG.crs, 1).coordinates();
    return f.set({lon: ll.get(0), lat: ll.get(1), x_m: xy.get(0), y_m: xy.get(1)});
  });
}

function sampleGrid(img) {
  return addCoords(img.unmask(-9999).clip(region).sample({
    region: region, projection: proj, scale: CFG.cellSize, geometries: true,
    dropNulls: false, tileScale: CFG.tileScale
  }));
}

var partA = ee.Image.cat([slopeMean, elevMean, relief, lcFrac, soilClay, litho,
                          distRiver, popSum, admImg]).toFloat();
var partB = rain.toFloat();

var selA = ['lon', 'lat', 'x_m', 'y_m', 'slope_mean', 'elev_mean', 'relief']
  .concat(classes.map(function (c) { return 'lc_' + c; }))
  .concat(['soil_clay', 'litho_score', 'dist_river', 'pop', 'adm2_code']);
var selB = ['lon', 'lat', 'x_m', 'y_m', 'rain_map', 'rain_r3max'];

Export.table.toDrive({
  collection: sampleGrid(partA), description: 'trace_ls_grid_partA_terrain_500m',
  folder: CFG.exportFolder, fileFormat: 'CSV', selectors: selA
});
Export.table.toDrive({
  collection: sampleGrid(partB), description: 'trace_ls_grid_partB_rain_500m',
  folder: CFG.exportFolder, fileFormat: 'CSV', selectors: selB
});
Export.table.toDrive({
  collection: admin.map(function (f) {
    return ee.Feature(null, {
      adm2_code: f.get('adm2_code'), adm2_name: f.get('adm2_name'),
      area_km2: f.geometry().area(100).divide(1e6)
    });
  }),
  description: 'trace_ls_admin_units', folder: CFG.exportFolder, fileFormat: 'CSV',
  selectors: ['adm2_code', 'adm2_name', 'area_km2']
});

// ------------------------------------------------------------------ quick look
Map.centerObject(region, 8);
Map.addLayer(slopeMean, {min: 0, max: 35, palette: ['f4f3f0', '256abf']}, 'slope (500 m)', false);
Map.addLayer(rain.select('rain_map'), {min: 1500, max: 4500, palette: ['cde2fb', '0d366b']},
             'mean annual rainfall', false);
Map.addLayer(admin.style({color: '333333', fillColor: '00000000', width: 1}), {}, 'regency/city');
print('Approx. number of 500 m cells:', region.area(100).divide(CFG.cellSize * CFG.cellSize));

// ------------------------------------------------------------------ cheap sanity check
// Samples a 3 km x 3 km box near Lembang (Bandung Barat) and prints the values, so that
// band names and units can be checked before the long exports are started.
var testBox = ee.Geometry.Rectangle([107.60, -6.83, 107.63, -6.80]);
function sampleBox(img) {
  return addCoords(img.unmask(-9999).sample({region: testBox, projection: proj,
    scale: CFG.cellSize, geometries: true, dropNulls: false}).limit(3));
}
print('Check partA:', ee.String.encodeJSON(sampleBox(partA).first().toDictionary()));
print('Check partB:', ee.String.encodeJSON(sampleBox(partB).first().toDictionary()));
print('Total population check (2020 census: 48.27 million):',
      popSum.reduceRegion({reducer: ee.Reducer.sum(), geometry: region, crs: CFG.crs,
                           scale: CFG.cellSize, maxPixels: 1e9, tileScale: 4}).get('pop'));
