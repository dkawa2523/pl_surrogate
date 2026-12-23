# ICP component SDF distributions: case_g005_op06

## Physical parts

![Physical-part SDF distributions](case_g005_op06_part_sdf_distributions.png)

- Components: geometry-defined substrate, dielectric block, dielectric window,
  and active `coil_01` through `coil_04`
- Formats: [PNG](case_g005_op06_part_sdf_distributions.png),
  [PDF](case_g005_op06_part_sdf_distributions.pdf),
  [SVG](case_g005_op06_part_sdf_distributions.svg)
- Provenance: [metadata](case_g005_op06_part_sdf_distributions_metadata.json)

## Computational regions

![Computational-region SDF distributions](case_g005_op06_computational_region_sdf_distributions.png)

- Regions: plasma domain and upper electromagnetic background domain
- Formats: [PNG](case_g005_op06_computational_region_sdf_distributions.png),
  [PDF](case_g005_op06_computational_region_sdf_distributions.pdf),
  [SVG](case_g005_op06_computational_region_sdf_distributions.svg)
- Provenance:
  [metadata](case_g005_op06_computational_region_sdf_distributions_metadata.json)

All maps use the same four-neighbor Manhattan SDF convention as the stored
coil channels: negative inside, a zero-valued raster boundary band, and
positive outside. Distances are converted from grid cells using the 0.05 cm
grid spacing.

`coil_05` and `coil_06` are inactive sentinel slots in this case. Walls, the
axis, and the top-dielectric selection are one-dimensional boundaries without
a signed solid interior, so they are not mixed into these signed-SDF panels.
