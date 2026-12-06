# Loam — diggable ground

Voxel ground for Unity that you can dig, scoop and blast, and that behaves like ground afterwards: soil left
hanging slumps, a heap slides to its angle of repose, a piece cut off from the rest breaks free, loose clods fly and
settle back into the ground. A density grid with materials, meshed smooth, edited by a handful of operations and kept
in motion by Burst jobs.

- **A smooth surface from voxels.** Surface nets, relaxed over their neighbours — a ramp of half-metre steps is drawn
  as a slope — with optional small relief on top; chunks share their border vertices: no seams.
- **Dig, scoop, blast, pour.** `VoxelEditor`: a ball dug out by a tool that breaks ground up to its own hardness, a
  shovel's scoop with a flat floor, a blast (a ball or a cone), loose ground poured back in.
- **Soil that moves.** `SoilSimulation`: granular materials slump when undercut beyond the height they hold and slide
  until they lie at their angle of repose; rock holds any shape, and broken rock is rubble that settles too. Cells sleep
  until something next to them changes.
- **Pieces that break off.** `IslandFinder` finds ground no longer joined to the rest after an edit.
- **Clods and grains.** `GranularSolver`: loose ground thrown as particles that collide with the grid, roll, come to
  rest and are taken back into it.
- **Materials.** A palette of your own: hardness, colour, granular or rock, angle of repose, cohesion.
- **A view to start with.** `GroundView` cuts the grid into chunk meshes with colliders and redraws the chunks an edit
  touched; a plain lit shader colours the ground by its materials. A game brings its own shader and chunks.

MIT licence. Unity 6 (6000.0+), Burst, Collections, Mathematics. The logic is render-pipeline-agnostic; the package's
own shader is for URP.

| | |
|---|---|
| ![A hill of soil](Documentation~/images/hill.png) | The demo hill: soil over clay over rock, as the mesher draws the untouched grid. |
| ![The hill after two blasts and a trench](Documentation~/images/quarry.png) | After two blasts and a trench dug at its foot: the craters go through the soil and the clay (the red) into the rock; the soil left on their rims has slumped until it lay still. |

(The package itself on bare ground — the sample scene, a sun, the package's plain shader. Nothing is drawn in afterwards.)

## Install

Package Manager → *Add package from git URL*:

```
https://github.com/DmitriyBagrov92/loam.git
```

## The demo

Package Manager → Loam → Samples → **Quarry** → Import. Put `QuarryDemo` on an empty object in a URP scene with a
directional light and a camera looking at it (the hill is 36 × 36 m, from the object's position towards +x and +z,
about 16 m high) and press Play. Left mouse button digs where you point (a tool that breaks soil and clay, not rock);
right mouse button sets off a blast. Dig under a slope and watch the soil above it come down.

## Use

```csharp
using Loam;

// The materials (the byte in every cell is an index into these).
var palette = new GroundPalette(new[]
{
    new GroundMaterial { Name = "Soil", Hardness = 1, Color = brown, Granular = true, ReposeAngle = 34f, CohesionHeight = 1 },
    new GroundMaterial { Name = "Rock", Hardness = 3, Color = grey },
    GroundMaterial.Bedrock(dark),
});

// The grid: density 0..255 per cell (128 is the surface), a material per cell.
var grid = new VoxelGrid(sizeX, sizeY, sizeZ, voxelSize: 0.5f);
for (…) { grid.Density[grid.Index(x, y, z)] = VoxelGrid.SurfaceDensity(surfaceHeightInCells, y); grid.Material[…] = …; }

// Draw it (chunk meshes + colliders) and keep its soil moving.
var view = gameObject.AddComponent<GroundView>();
view.Show(grid, palette);
var soil = new SoilSimulation(grid, palette);

// Dig, blast.
var dug = VoxelEditor.DigSphere(grid, centreInCells, radiusInCells, strength: 1f, digPower: 2, palette.Hardness);
var blown = VoxelEditor.Blast(grid, centreInCells, radiusInCells, maxHardness: 3, Vector3.zero, 0f, palette.Hardness);
if (dug.Changed)
{
    view.MarkDirty(dug.Min, dug.Max);                                   // redraw what changed
    soil.ActivateRegion(dug.Min - Vector3Int.one * 2, dug.Max + Vector3Int.one * 2);   // and let the soil round it move
}

// Every so often (20 times a second, say):
soil.Step(Time.time);
foreach (var cell in soil.Changed) view.MarkDirty(cell);
```

Positions for the editing operations are in cells (`world / voxelSize`); cell (x, y, z) is centred at the view's
position + (x, y, z) · voxel size.

### Water on it

Loam knows nothing of water, and the water package [Rill](https://github.com/DmitriyBagrov92/rill) nothing of voxels. The
sample **Water On Ground** is the file that joins them (it needs both packages): `VoxelLiquidGround` tells Rill where
every column's open gaps are — on the mesh that is drawn, caves and pockets included — and mirrors the water into
the grid's `LiquidType` / `LiquidAmount` bytes. `VoxelLiquid.Create(grid, flowRates, palette.Granular)` makes the field.

## What is in it

| | |
|---|---|
| `VoxelGrid` | The cells: density, material, flags (loose, bound), liquid bytes for a host that keeps water in them; managed arrays and their native views for jobs. |
| `SurfaceNetsJob`, `SurfaceNetsMesher` | The mesh of a chunk (Burst, straight into `Mesh.MeshData`; and a managed twin for tools and tests): positions, normals, the weights of up to eight materials, how loose the ground is. |
| `SurfaceRelax`, `TerrainSurface`, `TerrainDetail` | The smoothing of the surface, the height of the drawn mesh over a point, the small relief. |
| `TerrainEase` | Easing: a rebuilt chunk's vertices move to their new places over a moment instead of jumping (a second vertex stream for a shader that wants it). |
| `VoxelEditor` | `DigSphere`, `Scoop`, `Blast`, `Deposit`, `SetStable`, soft-edged cuts. |
| `SoilSimulation` | Slumping and sliding of loose and granular ground, cell by cell, on an active set. |
| `GranularSolver` | Particles of ground: thrown, colliding with the grid, settling, given back to it. |
| `IslandFinder` | Ground cut off from the rest. |
| `FreshCuts`, `CrackPattern`, `SoftMask`, `TurfCover`, `TerrainProjection`, `GroundFlags` | Helpers a game's look is built from: where the ground was cut lately, cracks, soft masks, what is left of a lawn, projecting points onto the surface. |
| `GroundView`, shader `Loam/Ground` | Chunks, colliders and a plain lit look, to start with. |

## Limits

- A fixed grid, made once; a cell is half a metre in the game it was written for.
- The mesh carries the weights of the first eight materials.
- `GroundView` draws and collides; easing, textures, grass, wetness and the drawing of grains are a host's own.
- The package's shader is URP (Forward).

## Tests

`Tests/Editor`: 113 tests — blasts and their hardness limits, the scoop's shape, smooth cuts, the meshing of soil, the
projection onto the surface, borders between chunks, easing, fresh cuts, turf cover, and the soil: heaps settle at
their angle of repose, undercut ground slumps, rock does not, pieces cut off are found.

## Working on it

Clone the repository into a Unity project's `Packages` folder (`Packages/dev.loam.ground`): it is then an embedded
package, editable, and its tests show in the Test Runner.
