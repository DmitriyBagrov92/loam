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
- **Clods of every size.** Thrown ground is not all single grains: with `ClumpSettings`, some of it flies as lumps —
  each one piece, several grains' worth of ground — that break into smaller ones where they land hard, and those into
  grains: in two at the speed that just breaks them, into single grains at twice that. Clay holds better than dry soil,
  broken rock does not lump at all. A lump is one grain of the solver until it breaks, so it costs less than the
  grains it is made of. Off unless asked for.
- **Clods that go in smoothly.** A clod lies, goes flat and sinks into the ground in one motion, however the ground under
  it moves meanwhile; it is drawn on a point and a normal that follow the ground (the host's drawn ground, or the
  density) smoothly.
- **Rest that stays rest.** Ground that has come to rest is where the rules leave it: waking it again moves nothing.
  And the whole ground — grid, soil, every grain in flight — is saved and put back as bytes (`LiveGround.Capture` /
  `Restore`): what lay still lies still, what was moving goes on from the very moment.
- **Materials.** A palette of your own: hardness, colour, granular or rock, angle of repose, cohesion.
- **A view to start with.** `GroundView` cuts the grid into chunk meshes with colliders and redraws the chunks an edit
  touched; `GrainView` draws the grains; plain lit shaders colour both by their materials. A game brings its own
  shaders and chunks.

MIT licence. Unity 6 (6000.0+), Burst, Collections, Mathematics. The logic is render-pipeline-agnostic; the package's
own shader is for URP.

| | |
|---|---|
| ![A hill of soil](Documentation~/images/hill.png) | The demo hill: soil over clay over rock, as the mesher draws the untouched grid. |
| ![The hill after two blasts and a trench](Documentation~/images/quarry.png) | After two blasts and a trench dug at its foot: the craters go through the soil and the clay (the red) into the rock; the soil left on their rims has slumped until it lay still. |

| ![A blast with lumps](Documentation~/images/clods.png) | A blast with lumps on: about half the thrown ground flies as bigger pieces, 3–10 grains' worth each. |
| ![Each lump in its own colour](Documentation~/images/clods-colours.png) | The same, with every lump painted its own colour (`GrainView.TintClumps`) and single grains dimmed. |
| ![A pit's banks coming down](Documentation~/images/bank.png) | A pit cut into the hillside: its banks come down and fill it, lumps among the grains. |
| ![Saved at rest, loaded two ways](Documentation~/images/rest.png) | Ground saved at rest and loaded two ways. Left, the old way — the grid alone is kept and every cell is woken: ground that nothing had ever touched (the roof of a buried hollow) is judged for the first time and comes down. Right, the state is restored: not a cell moves. |
| ![Saved in the middle of a blast](Documentation~/images/flight.png) | Saved in the middle of a blast. Left, the old way: the grains are dropped into the grid where they were and the ground has to settle again. Right, restored: grains and lumps fly on from where they were. |

(The package itself on bare ground — the sample scenes, a sun, the package's plain shaders. Nothing is drawn in
afterwards; the captions and counters are the lab's own.)

## Install

Package Manager → *Add package from git URL*:

```
https://github.com/DmitriyBagrov92/loam.git
```

## The demos

Package Manager → Loam → Samples → Import.

**Quarry.** Put `QuarryDemo` on an empty object in a URP scene with a directional light and a camera looking at it
(the hill is 36 × 36 m, from the object's position towards +x and +z, about 16 m high) and press Play. Left mouse
button digs where you point (a tool that breaks soil and clay, not rock); right mouse button sets off a blast. Dig
under a slope and watch the soil above it come down.

**Lab.** Live ground — grid, soil and grains run together — with switches. Put `ClodLab` on an empty object the same
way (the hill is 32 × 32 m). Left mouse button digs, right blasts. *Lumps* switches the bigger pieces of thrown ground
on and off; *Show lumps* paints every lump its own colour. *Save* takes the whole ground as bytes and *Load* puts it
back — try it in the middle of a blast. *Save / Load the old way* does what a host did before the ground could be saved
whole (grains dropped into the grid, every cell woken after loading), to compare: there is a hollow buried under the
hill's side whose roof holds only until something judges it.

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

// Dig (strength: how much density a call takes, at most — 255 empties the ball at once), blast.
var dug = VoxelEditor.DigSphere(grid, centreInCells, radiusInCells, strength: 255f, digPower: 2, palette.Hardness);
var blown = VoxelEditor.Blast(grid, centreInCells, radiusInCells, maxHardness: 3, Vector3.zero, 0f, palette.Hardness);
if (dug.Changed)
{
    view.MarkDirty(dug.Min, dug.Max);                                   // redraw what changed
    soil.ActivateAround(dug.Min, dug.Max);                               // and let the soil round it move
}

// Every so often (20 times a second, say):
soil.Step(Time.time);
foreach (var cell in soil.Changed) view.MarkDirty(cell);
```

Positions for the editing operations are in cells (`world / voxelSize`); cell (x, y, z) is centred at the view's
position + (x, y, z) · voxel size.

### Ground, soil and grains together

`LiveGround` runs the three the way a host does: ground that slumps or is thrown leaves the grid as grains, tumbles,
piles up and goes back into the grid where it comes to rest.

```csharp
var ground = new LiveGround(grid, palette, grains: 16384) { Origin = transform.position };
ground.Changed += view.MarkDirty;                       // redraw what moved
gameObject.AddComponent<GrainView>().Show(ground.Grains, palette);
ground.Grains.Clumps = ClumpSettings.Natural;           // some thrown ground flies as lumps (off by default)

ground.Dig(worldPoint, radius: 1.3f, power: 2);
ground.Blast(worldPoint, radius: 3f, hardness: 3);
ground.Step(Time.deltaTime);                            // every frame

byte[] saved = ground.Capture();                        // grid + soil + every grain, as it is this moment
bool ok = ground.Restore(saved);                        // false, and nothing changed, if the bytes are not a state
```

A game with rules of its own runs `SoilSimulation` and `GranularSolver` itself, as `LiveGround` does in a page of code.

**Lumps.** `ClumpSettings`: the share of thrown ground that flies as lumps, how many grains' worth a lump is, and the
speed of a blow that breaks one (cohesive materials hold better). `EmitVolume` makes lumps of neighbouring grains as it
throws them; `AddLump` adds one of your own. A lump breaks when it lands hard — on the ground or on grains lying still
— into pieces that share its ground to the unit and start inside the room it took; a lump too big to lie among the
grains breaks however softly it lands; in water, or pushed by a body, a lump falls apart into its grains. With no room
in the pool for the pieces it stays whole.

**Saving.** Keep the state, not only the grid: `SoilSimulation.Capture` / `Restore` (which cells are awake, which
cracks are waiting and for how long) and `GranularSolver.Capture` / `Restore` (every grain, lumps included) — or all
of it with `LiveGround`. Restored bytes are checked whole before anything is taken. A host that has only a saved grid
wakes what was disturbed, not everything: `SoilSimulation.ActivateDisturbed`. Waking every cell (`ActivateRegion` over
the whole grid) judges ground that held only because nothing had ever touched it — the roof of a buried hollow, a
steep natural bank — and brings it down: ground over a gap falls once it is judged, cohesion only makes it wait.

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
| `SoilSimulation` | Slumping and sliding of loose and granular ground, cell by cell, on an active set; its state saved and restored. |
| `GranularSolver`, `ClumpSettings` | Particles of ground: thrown, colliding with the grid, settling, given back to it; some of them lumps that break into smaller pieces where they land; saved and restored. |
| `LiveGround` | Grid, soil and grains run together: `Step`, `Dig`, `Blast`, `Capture`, `Restore`. |
| `IslandFinder` | Ground cut off from the rest. |
| `FreshCuts`, `CrackPattern`, `SoftMask`, `TurfCover`, `TerrainProjection`, `GroundFlags` | Helpers a game's look is built from: where the ground was cut lately, cracks, soft masks, what is left of a lawn, projecting points onto the surface. |
| `GroundView`, shader `Loam/Ground` | Chunks, colliders and a plain lit look, to start with. |
| `GrainView`, shader `Loam/Grain` | The grains drawn as instances of one lumpy mesh, coloured by material, flattened as they go into the ground. |

## Limits

- A fixed grid, made once; a cell is half a metre in the game it was written for.
- The mesh carries the weights of the first eight materials.
- `GroundView` and `GrainView` draw plainly; easing, textures, grass and wetness are a host's own.
- The package's shaders are URP (Forward).
- A lump is no wider than 0.44 of a cell (the ground's collision takes a grain for smaller than half a cell); one too
  big for the grains' neighbour search takes no part in the contacts between grains until it lands and breaks.
- A saved state fits a grid of the same size and a pool with room for the saved grains.

## Speed

Measured in the Editor (Burst, safety checks on; a Player is faster), one step of the grains, against 0.1.0:

| ground thrown | 0.1.0 | 0.2.0 | 0.2.0 with lumps |
|---|---|---|---|
| 8 000 grains' worth, in flight | 2.0 ms | 1.0 ms | 0.6 ms |
| 16 000, in flight | 3.7 ms | 1.8 ms | 1.1 ms |
| 32 000, in flight | 7.2 ms | 3.0 ms | 1.6 ms |
| 16 000, a settling heap | 3.3 ms | 1.9 ms | 1.8 ms |

With lumps the same ground is about half as many grains in the air (8 554 for 16 000 grains' worth).

The soil's tick takes 23–40 % less time for the same work, although a change now wakes more cells.

## Tests

`Tests/Editor`: 189 tests — blasts and their hardness limits, the scoop's shape, smooth cuts, the meshing of soil, the
projection onto the surface, borders between chunks, easing, fresh cuts, turf cover, and the soil: heaps settle at
their angle of repose, undercut ground slumps, rock does not, pieces cut off are found.

Rest (`RestTests`): ground that has settled does not move when all of it is woken again. Lumps (`ClumpTests`): a
lump is one piece all the way through the air; a hard landing breaks it into pieces that share its ground and start
inside it, the harder the blow the smaller; a small lump landing softly stays whole, a big one breaks into pieces that
lie among the grains; the share and size follow the settings; no ground is lost or made; nothing goes through the
ground or a wall; the pool full or nearly full; water, a body walking in, ground dug from under; a step of no time;
saved in flight and restored bit for bit. Settling (`SettlingSmoothTests`): every clod is followed by name while the
ground settles after blasts and poured loads — no clod that lies hops, is jerked aside, swells back from flat or turns at
once, also when the host's drawn ground swings under it every frame. Saving (`SaveRestoreTests`):
saved at rest and restored — not a cell moves in a minute, on four terrains; saved while it moves — it goes on and all
the ground is there to the unit; a waiting crack keeps its wait; more cells awake than a tick judges; bytes that are
not a state are refused and change nothing; the same state is the same bytes.

## Working on it

Clone the repository into a Unity project's `Packages` folder (`Packages/dev.loam.ground`): it is then an embedded
package, editable, and its tests show in the Test Runner.
