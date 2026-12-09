# Loam — diggable ground for Unity

[![Version](https://img.shields.io/badge/version-0.2.1-2f6f4f)](CHANGELOG.md)
[![Unity](https://img.shields.io/badge/Unity-6000.0%2B-222222?logo=unity)](https://unity.com)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE.md)
[![Tests](https://img.shields.io/badge/tests-214%20passing-brightgreen)](#testing)

Voxel ground you can dig, scoop and blast — and that keeps behaving like ground afterwards. Undercut soil slumps,
heaps slide to their angle of repose, cut-off pieces break free, and thrown earth flies as grains and lumps, lands,
and goes back into the ground. A density grid with materials, meshed smooth, edited by a few operations and kept in
motion by Burst jobs.

![Two blasts and a trench in the demo hill](Documentation~/images/quarry.png)

## Contents

- [Features](#features)
- [Gallery](#gallery)
- [Requirements](#requirements)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Core concepts](#core-concepts)
- [Samples](#samples)
- [API overview](#api-overview)
- [Performance](#performance)
- [Limitations](#limitations)
- [Testing](#testing)
- [Development](#development)
- [License](#license)

## Features

- **Smooth surface from voxels.** Surface nets, relaxed over their neighbours, with optional fine relief. Chunks share
  border vertices — no seams.
- **Dig, scoop, blast, pour.** Tools that break ground up to their own hardness, a shovel scoop with a flat floor,
  spherical and cone-shaped blasts, loose ground poured back in.
- **Soil that moves.** Granular materials slump when undercut beyond the height they can hold and slide until they
  rest at their angle of repose. Rock keeps any shape; broken rock settles as rubble. Cells sleep until something next
  to them changes.
- **Grains and lumps.** Moving ground becomes particles that collide with the grid, roll, pile up and return to it.
  Optionally, part of the thrown ground flies as lumps — single bodies carrying several grains' worth — that break
  apart on hard landings. A lump costs one particle until it breaks.
- **Smooth settling.** A landed clod sinks and flattens into the ground in one continuous motion, however the ground
  under it changes; it follows the host's drawn surface at a bounded rate, so mesh rebuilds never make it jitter.
- **Rest stays rest.** Ground that has settled does not move when woken again.
- **Save and restore.** The whole state — grid, soil activity, every grain in flight — round-trips as bytes. What lay
  still stays still; what was moving carries on from the same moment.
- **Your materials.** Hardness, colour, granular or rigid, angle of repose, cohesion.
- **A view to start with.** Chunk meshes with colliders, instanced grains, and plain URP shaders. Games typically bring
  their own look.

## Gallery

| | |
|---|---|
| ![The demo hill, untouched](Documentation~/images/hill.png) | ![The same hill after two blasts and a trench](Documentation~/images/quarry.png) |
| The demo hill: soil over clay over rock, as the mesher draws the untouched grid. | After two blasts and a trench: the craters cut through soil and clay (red) into rock; the rims have slumped to rest. |
| ![A blast with lumps](Documentation~/images/clods.png) | ![Each lump in its own colour](Documentation~/images/clods-colours.png) |
| A blast with lumps enabled: about half of the ejecta flies as lumps of 3–10 grains' worth. | The same moment with every lump tinted (`GrainView.TintClumps`); single grains dimmed. |
| ![The banks of a pit coming down](Documentation~/images/bank.png) | ![Clods going into the ground](Documentation~/images/settle.png) |
| A pit cut into the hillside: its banks collapse and fill it. | Four moments 0.8 s apart: the clods land, flatten and go into the ground without a jump. |
| ![Saved at rest, loaded two ways](Documentation~/images/rest.png) | ![Saved mid-blast, loaded two ways](Documentation~/images/flight.png) |
| Saved at rest. Left: only the grid kept, every cell woken on load — untouched ground (a buried hollow's roof) collapses. Right: state restored — nothing moves. | Saved mid-blast. Left: grains dropped into the grid to save. Right: state restored — the clods fly on. |
| ![Coated lumps in flight](Documentation~/images/coated.png) | |
| The blast of the lumps above, the near half of them coated in flight (`GranularSolver.Coat`): every piece they break into stays coated, and the ground they give back is marked coated. | |

All images are the package alone: the Lab sample, a sun and the package's plain shaders. The labels in the
comparisons are drawn by the sample.

## Requirements

- Unity 6 (6000.0 or newer)
- Burst, Collections and Mathematics (installed automatically as dependencies)
- URP for the included shaders; the simulation itself is render-pipeline agnostic

## Installation

**Package Manager** → **+** → **Add package from git URL…**:

```
https://github.com/DmitriyBagrov92/loam.git#v0.2.1
```

Or add it to `Packages/manifest.json`:

```json
{
  "dependencies": {
    "dev.loam.ground": "https://github.com/DmitriyBagrov92/loam.git#v0.2.1"
  }
}
```

Pin a tag (`#v0.2.1`) so that your project does not change underneath you; see [CHANGELOG.md](CHANGELOG.md) for what
each version brings.

## Quick start

`LiveGround` runs the grid, the soil and the grains together, the way a game would.

```csharp
using Loam;
using UnityEngine;

public sealed class MyGround : MonoBehaviour
{
    LiveGround _ground;

    void Start()
    {
        // Materials: the byte in every cell is an index into this palette.
        var palette = new GroundPalette(new[]
        {
            new GroundMaterial { Name = "Soil", Hardness = 1, Color = new Color32(112, 90, 60, 255), Granular = true, ReposeAngle = 34f, CohesionHeight = 1 },
            new GroundMaterial { Name = "Clay", Hardness = 2, Color = new Color32(150, 98, 66, 255), Granular = true, ReposeAngle = 48f, CohesionHeight = 3 },
            new GroundMaterial { Name = "Rock", Hardness = 3, Color = new Color32(122, 122, 126, 255) },
            GroundMaterial.Bedrock(new Color32(52, 52, 58, 255)),
        });

        // The grid: a density of 0..255 per cell (128 is the surface) and a material per cell.
        var grid = new VoxelGrid(64, 40, 64, voxelSize: 0.5f);
        for (var z = 0; z < 64; z++)
        for (var x = 0; x < 64; x++)
        for (var y = 0; y < 40; y++)
        {
            var i = grid.Index(x, y, z);
            grid.Density[i] = VoxelGrid.SurfaceDensity(surface: 16f, y);
            grid.Material[i] = (byte)(y < 2 ? 3 : y < 10 ? 2 : y < 14 ? 1 : 0);
        }

        _ground = new LiveGround(grid, palette, grains: 16384) { Origin = transform.position };
        _ground.Grains.Clumps = ClumpSettings.Natural;            // lumps of thrown ground (off by default)

        var view = gameObject.AddComponent<GroundView>();         // chunk meshes + colliders
        view.Show(grid, palette);
        _ground.Changed += view.MarkDirty;                         // redraw what moved
        gameObject.AddComponent<GrainView>().Show(_ground.Grains, palette);
    }

    void Update() => _ground.Step(Time.deltaTime);

    public void Dig(Vector3 point) => _ground.Dig(point, radius: 1.3f, power: 2);
    public void Blast(Vector3 point) => _ground.Blast(point, radius: 3f, hardness: 3);

    public byte[] Save() => _ground.Capture();                    // grid + soil + every grain, as of now
    public bool Load(byte[] state) => _ground.Restore(state);     // false (and nothing changed) if not a valid state

    void OnDestroy()
    {
        _ground.Grid.Dispose();
        _ground.Dispose();
    }
}
```

## Core concepts

### The grid

`VoxelGrid` holds density, material and flags per cell, plus two liquid bytes for hosts that keep water in the grid.
A cell is solid above density 128. Editing positions are in cells (`world / voxelSize`); cell (x, y, z) is centred at
the origin + (x, y, z) · voxel size.

### Editing

`VoxelEditor` provides `DigSphere`, `Scoop`, `Blast`, `Deposit` and `SetStable`. Each returns a `DigResult` with the
amount removed and the changed box. After an edit, wake the soil around it with `SoilSimulation.ActivateAround(min, max)`
and redraw the box.

### Soil

`SoilSimulation` steps an active set of cells (20 ticks a second is typical). A change wakes every cell whose rule reads
it, so when nothing is awake, everything holds. Moves that are large enough leave the grid as grains (set
`ParticleBudget` to allow it); small slope corrections creep cell by cell.

### Grains and lumps

`GranularSolver` is a position-based particle solver in Burst jobs. Grains collide with the density field and with
each other, sleep when at rest, and hand their ground back to the grid gradually as they flatten into it.

`ClumpSettings` controls lumps: the share of thrown ground that flies as lumps, how many grains' worth a lump carries,
and the impact speed that breaks one (cohesive materials hold better). `EmitVolume` forms lumps from neighbouring
grains; `AddLump` adds one directly. A lump splits in two at the breaking speed and into single grains at twice that;
the pieces share its ground exactly. Lumps fall apart in water or when pushed by a body; rubble never lumps.

### Bound ground and crust

`VoxelEditor.SetStable` binds ground (`GroundFlags.Stable`): glue, a sprayed binder. Bound ground is rigid — the soil
step never moves it and treats it as a wall and a floor — and holds while soil carries it from below or a side; cut off,
`IslandFinder` finds it. It is a crust, not a beam: a crust with ground behind it holds (a glued wall, a pit's rim, a
tunnel's roof, a sprayed roof over a cavity), but a crust left standing free — one cell thick sideways, or leaning on
nothing — cracks off as `IslandFinder.Find` looks: it is unbound and loose in the grid, listed in `Cracked` for the host
to redraw and wake the soil there, and comes down with the soil. A strip of crust lying on plain ground stays.

### Coated grains

`GranularSolver.Coat(center, radius)` marks the grains and lumps a spray touches (`FlagCoated`): glue, paint. The coat
stays on every piece a lump breaks into and while a grain goes into the ground, and the ground it gives back is marked
(`ParticleDeposit.Coated`) — a game can bind it where it lands. `GrainView` draws coated grains in `CoatColour`.

### Going into the ground

A grain that comes to rest lands, flattens and is absorbed. If your game draws its own surface (smoothed or eased
meshes), tell each settling grain where that surface is by setting `SoilParticle.To`, `Normal` and `FlagHasTo`. Loam
follows those values at bounded rates — slowly up and sideways, quickly down — so a clod never jitters when the mesh
under it is rebuilt, and never hangs over ground that has sunk.

### Saving and restoring

`SoilSimulation.Capture/Restore` keeps which cells are awake and which cracks are waiting; `GranularSolver.Capture/
Restore` keeps every grain and lump; `LiveGround.Capture/Restore` does all of it with the grid. States are validated
before anything is applied. A host that only has a saved grid should call `SoilSimulation.ActivateDisturbed` rather
than waking every cell: waking untouched ground judges it for the first time, and unsupported ground — such as the roof
of a buried hollow — will fall.

### Water

Loam knows nothing of water, and the water package [Rill](https://github.com/DmitriyBagrov92/rill) knows nothing of
voxels. The **Water On Ground** sample joins them: `VoxelLiquidGround` tells Rill where each column's open gaps are and
mirrors the water into the grid's liquid bytes.

## Samples

Import from **Package Manager → Loam → Samples**. Each sample goes on an empty GameObject in a URP scene with a
directional light and a camera.

| Sample | What it shows |
|---|---|
| **Quarry** | A 36 × 36 m hill of soil over clay over rock. Left mouse button digs (soil and clay, not rock); right mouse button blasts. |
| **Lab** | Live ground with switches: lumps on/off, tint lumps, save/load at any moment, and the old save path (grid only) for comparison. A buried hollow shows what waking untouched ground does. |
| **Water On Ground** | The bridge to [Rill](https://github.com/DmitriyBagrov92/rill) (requires `dev.rill.water`). |

## API overview

| Type | Purpose |
|---|---|
| `VoxelGrid` | Cells: density, material, flags, liquid bytes; managed arrays with native views for jobs. |
| `GroundPalette`, `GroundMaterial` | Material definitions: hardness, colour, granular, angle of repose, cohesion. |
| `SurfaceNetsJob`, `SurfaceNetsMesher` | Chunk meshing (Burst into `Mesh.MeshData`, and a managed twin), with material weights and looseness per vertex. |
| `SurfaceRelax`, `TerrainSurface`, `TerrainDetail`, `TerrainEase` | Surface smoothing, height queries, fine relief, eased rebuilds. |
| `VoxelEditor` | `DigSphere`, `Scoop`, `Blast`, `Deposit`, `SetStable`. |
| `SoilSimulation` | Slumping and sliding; `ActivateAround`, `ActivateDisturbed`, `Capture`/`Restore`, `SpilledUnits`. |
| `GranularSolver`, `ClumpSettings` | Grains and lumps; `EmitVolume`, `AddLump`, `Coat`, `Capture`/`Restore`. |
| `LiveGround` | Grid, soil and grains together: `Step`, `Dig`, `Blast`, `Capture`, `Restore`. |
| `IslandFinder` | Ground cut off from the rest after an edit; crust standing free cracked off (`Cracked`). |
| `FreshCuts`, `CrackPattern`, `SoftMask`, `TurfCover`, `TerrainProjection`, `GroundFlags` | Building blocks for a game's look. |
| `GroundView` + `Loam/Ground` | Chunk meshes, colliders and a plain lit shader. |
| `GrainView` + `Loam/Grain` | Instanced grains coloured by material, flattened as they go in. |

## Performance

One step of the grain solver, measured in the Editor (Burst, safety checks on; a built Player is faster), on the same
amount of thrown ground:

| Ground thrown | 0.1.0 | 0.2.1 | 0.2.1 with lumps |
|---|---:|---:|---:|
| 8,000 grains' worth, in flight | 1.9 ms | 1.0 ms | 0.6 ms |
| 16,000, in flight | 3.4 ms | 1.8 ms | 1.1 ms |
| 32,000, in flight | 6.7 ms | 3.2 ms | 1.8 ms |
| 16,000, settling heap | 3.0 ms | 1.6 ms | 1.7 ms |

With lumps, the same ground is about half as many particles in the air. The soil tick takes 23–40 % less time than in
0.1.0 for the same work.

## Limitations

- The grid has a fixed size, set at creation.
- Meshes carry weights for the first eight materials.
- `GroundView` and `GrainView` are deliberately plain; texturing, grass, wetness and mesh easing are left to the host.
- The included shaders target URP (Forward).
- A lump is at most 0.44 of a cell across. Lumps too large for the neighbour search skip grain–grain contacts until
  they land and break.
- A saved state fits a grid of the same size and a pool with room for the saved grains.
- The edge strip of the grid is not simulated: ground that slides into it leaves the field (counted in
  `SoilSimulation.SpilledUnits`).

## Testing

222 EditMode tests in `Tests/Editor`, covering:

- **Editing and meshing** — blasts and hardness limits, scoop shape, smooth cuts, chunk borders, easing, projection.
- **Soil** — heaps settle at their angle of repose, undercut ground slumps, rock does not, cut-off pieces are found;
  settled ground stays put when woken again (`RestTests`).
- **Lumps** (`ClumpTests`) — one body in flight; breaking by impact speed; soft landings; share and size from the
  settings; exact mass conservation; no tunnelling through ground or walls; full pools, water, bodies, ground dug away.
- **Smooth settling** (`SettlingSmoothTests`) — every clod tracked by identity after blasts and poured loads: no hops,
  jerks, swelling back or sudden turns, including when the host's surface normal swings every frame.
- **Buried grains** (`BuriedGrainTests`) — a grain the ground slid over lifts a thin cover over it, and from under a tall
  one is squeezed out beside it where the ground is low; a blast bigger than the grain pool leaves no tower and no
  ground without room.
- **Crust** (`BoundCrustTests`) — a glued wall, a flat coat, a block's corner, a wall two cells thick, a tunnel's roof and
  a sprayed roof over a cavity hold; a sheet left standing when the ground behind it is dug out, a ribbon hanging from a
  rim (straight and slanting), posts crack off and come down.
- **Saving** (`SaveRestoreTests`) — restore at rest moves nothing; restore mid-motion carries on with all the ground;
  pending cracks keep their timing; corrupt or mismatched states are refused without side effects.

Run them from the Test Runner with the package embedded (see below).

## Development

Clone the repository into a Unity project's `Packages` folder as `Packages/dev.loam.ground`. It becomes an embedded,
editable package and its tests appear in the Test Runner. Please keep the tests green and add one for each fix.

## License

[MIT](LICENSE.md)
