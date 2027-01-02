# Loam — diggable ground for Unity

https://github.com/user-attachments/assets/efbb9c09-851f-41c7-a229-65befd8d770f

*A blast in live ground, then the same blast four times slower. Loam 0.3.5 in its own lab scene: no game code.*

[![Version](https://img.shields.io/badge/version-0.5.3-2f6f4f)](CHANGELOG.md)
[![Unity](https://img.shields.io/badge/Unity-6000.0%2B-222222?logo=unity)](https://unity.com)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE.md)
[![Tests](https://img.shields.io/badge/tests-849%20passing-brightgreen)](#testing)

Voxel ground you can dig, scoop and blast — and that keeps behaving like ground afterwards. Undercut soil slumps,
heaps slide to their angle of repose, cut-off pieces break free, and thrown earth flies as grains and lumps, lands on
the ground as it is drawn, and goes back into it. A density grid with materials, meshed smooth, edited by a few
operations and kept in motion by Burst jobs.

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
- **Dug ground without squares.** Optionally each dug face is drawn split 2× or 4× along the curve of the surface, with a
  relief of its own kind — crumbs of soil, shears of clay, edges of rock — and lit by that shape. Never more than 3 cm
  from what is touched; colliders and grains keep the plain mesh.
- **Nothing leaps.** A bite, a blast, a heap going in: the ground on the screen moves to its new shape from where it stands,
  its light with it. What breaks comes up out of the ground, what is gone sinks under it. (With `TerrainRefineJob` and
  `LoamEase.hlsl` in a shader of your own.)
- **Dig, scoop, blast, pour.** Tools that break ground up to their own hardness, a shovel scoop with a flat floor,
  spherical and cone-shaped blasts, loose ground poured back in.
- **Soil that moves.** Granular materials slump when undercut beyond the height they can hold and slide until they
  rest at their angle of repose. Rock keeps any shape; broken rock settles as rubble. Cells sleep until something next
  to them changes.
- **Grains and lumps.** Moving ground becomes particles that roll, pile up and return to the grid.
  Optionally, part of the thrown ground flies as lumps — single bodies carrying several grains' worth — that break
  apart on hard landings. A lump costs one particle until it breaks.
- **On the ground you see.** Grains collide with the very triangles the mesher draws — the ones the collider is cooked
  from — not with the density under them: no clod hovers over the drawn ground or sinks into it. (Drawn finer, the ground
  keeps within 3 cm of them.)
- **Heaps go in bottom-up.** A poured heap turns into ground from its foot up, each clod flattening into the ground
  rising under it: no shaking, no clods left hanging, no ground jumping under the heap.
- **Smooth settling.** A landed clod sinks and flattens into the ground in one continuous motion, however the ground
  under it changes; mesh rebuilds never make it jitter.
- **Things that are not ground.** Solid boxes — a conveyor belt, a crate — that grains land on, roll off, are carried
  by and squeezed out from under; the ground never grows into one. A character's capsule they rest on and roll off.
- **Where the ground is.** The signed distance to the drawn surface, its nearest point and its normal, for anything a
  host moves (a find, a prop), right on either side of a ridge or a pit.
- **A clean surface.** No face turned into the ground, no specks blinking round a crater, no slit to see through —
  checked by rays from every side.
- **Rest stays rest.** Ground that has settled does not move when woken again.
- **Save and restore.** The whole state — grid, soil activity, every grain in flight — round-trips as bytes. What lay
  still stays still; what was moving carries on from the same moment.
- **Your materials.** Hardness, colour, granular or rigid, angle of repose, cohesion.
- **A view to start with.** Chunk meshes with colliders, instanced grains, and plain URP shaders. Games typically bring
  their own look.

## Gallery

![The same crater as it is touched and as it is drawn](Documentation~/images/refined.png)

*One crater, one mesh to touch. Left: drawn as it is touched. Right: `GroundView.Fineness` 4 with the relief of soil and
clay. The package's plain shader, no textures.*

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
https://github.com/DmitriyBagrov92/loam.git#v0.5.3
```

Or add it to `Packages/manifest.json`:

```json
{
  "dependencies": {
    "dev.loam.ground": "https://github.com/DmitriyBagrov92/loam.git#v0.5.3"
  }
}
```

Pin a tag (`#v0.5.3`) so that your project does not change underneath you; see [CHANGELOG.md](CHANGELOG.md) for what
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

`Step` moves the grains and waits for the workers that move them. A host with something else to do meanwhile — drawing the
frame — takes the step in two halves, and thousands of grains hardly hold it up:

```csharp
private readonly StepReach _reach = new StepReach();
private float _ahead; // so far the grains' time is ahead of the game's (s)

private void LateUpdate() // last of all: starts the next frame's step, returns at once
{
    var step = Mathf.Min(_reach.Next(Time.deltaTime, _ahead), 1f / 30f);
    if (step <= 0f) return;
    _ahead += step;
    _grains.BeginStep(step, default, false);
}

private void Update() // first of all
{
    _ahead = Mathf.Max(_ahead - Time.deltaTime, -1f / 30f); // (under 30 frames a second the grains are slower, not wrong)
    if (_grains.Stepping) _grains.EndStep(-_ahead);
    else _grains.Place(0, -_ahead);
    // … _grains.Deposits into the grid, _grains.Impacts into dust and sounds, as after a Step
}
```

It is the same step to the last bit. Until `EndStep` the workers read the ground: call `Wait` before the grid is written. What
is asked of the solver itself waits by itself, and grains added meanwhile move from the next step on.

Nobody knows yet how long the frame will be that such a step is for. `StepReach` has it reach as far as that may be, and
`EndStep` draws what flies where it was at the frame's time, on the way it went. Where a step falls short all the same, what
flies is drawn on by its speed, no farther than the ground is from it. So it moves evenly in uneven frames, and what lies does
not move. Grains added or taken since the last step: `Placed` says of how many the renderer knows, `Place(Placed)` tells it of
the rest.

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

A grain that comes to rest lands, flattens and is absorbed. It lands on the ground as the mesher draws it: `SurfaceNetsJob`
writes each cell's vertex and the edges it draws faces across into `VoxelGrid.NativeVertex`, and the solver collides with
those very triangles (the density stands for the ground only where nothing is drawn yet). A sleeping grain checks every
step that something holds it up; what lies on a grain going into the ground comes down with it, so a heap goes in from
the bottom up. If your game draws its own surface (smoothed or eased meshes), tell each settling grain where that surface
is by setting `SoilParticle.To`, `Normal` and `FlagHasTo`. Loam follows those values at bounded rates — slowly up and
sideways, quickly down — so a clod never jitters when the mesh under it is rebuilt, and never hangs over ground that has
sunk.

Tell it the ground drawn **straight under it**: cast a ray down, and take the height of the face it hits, as that is drawn now,
over the grain's own place. While a mesh eases its vertices go aside as well as up and down: the very point that was hit is drawn
somewhere beside the grain, and at every rebuild it is another one. A face on its way from a wall to a floor, stretched between
them, says nothing of the height: leave the grain on what it was told before.

### Drawing dug ground finer

A cell is half a metre in most games, and a pit drawn with faces that size shows squares, most of all in low light. Set
`GroundView.Fineness` to 2 or 4 and give the materials a `Relief`:

```csharp
new GroundMaterial { Name = "Clay", Hardness = 2, Granular = true, ReposeAngle = 48f, CohesionHeight = 3, Relief = GroundRelief.Clay }
```

Only what was dug is split; an untouched meadow keeps its mesh. A host with its own chunks schedules `TerrainRefineJob`
after `SurfaceNetsJob`, with a level per chunk (4 near the player, 2 farther, 1 beyond), draws its output and goes on
cooking colliders from the coarse meshes. `ReliefTable` is worked out once: keep it for the whole run.

### Ground that changes without a leap

Give `TerrainRefineJob` the meshes it made last, and a rebuilt chunk carries on what is on the screen:

```csharp
_drawn = Mesh.AcquireReadOnlyMeshData(onScreen);           // what these chunks and those round them are drawn with now
_job = new TerrainRefineJob
{
    // … as before, and:
    Drawn = _drawn,
    DrawnAround = around,                                  // per chunk × 27: which of `onScreen` is that neighbour's, -1: nothing known
    Now = TerrainEase.Clock,
    Density = grid.NativeDensity, Material = grid.NativeMaterial, Loose = grid.NativeLoose,
    Whole = whole,                                         // per chunk: how many of its indices draw the ground that is
}.Schedule(count, 1);
```

Two skins are drawn for a moment: the ground as it is, and the ground as it was, on its way under it. What is seen is whichever is
in front, so nothing has to match. Once `TerrainRefineJob.GoneSeconds` have passed, cut the sub mesh down to `Whole` indices.

Three things to keep to:

- **Apply the meshes with `MeshUpdateFlags.DontValidateIndices`.** Behind the triangles the index buffer holds what the job knows this
  ground again by, and those numbers are no indices: Unity throws at them unless told not to look.
- **Mesh all the chunks that a change reaches first, then draw them.** A chunk's mesh holds the cells before it too, and those are its
  neighbours'. One drawn before they are meshed is drawn just as the mesher made it: draw it once more when they are.
- **The clock starts anew with a scene.** If your ground outlives the scene it was made in, draw all of it once after the load with
  nothing known (`TerrainEaseHistory.NoneAround`), or give `Now` and `_LoamNow` a clock of your own that goes on.

A chunk that is no longer split (the robot walks away) is drawn in fours for a while, until its faces have come to rest. `Turning`
(may be left out) says of how many that is so: draw such a chunk once more after `TerrainRefineJob.TurnedSeconds`, and they are two
triangles each again. Only faces bent over a sharp edge stay in fours; those are not counted.

Your shader draws each vertex on its way. Include `Packages/dev.loam.ground/Runtime/Shaders/LoamEase.hlsl` after URP's `Core.hlsl`,
in every pass — a shadow that is there already lies on the ground as a dark blot — and set `_LoamNow` to `TerrainEase.Clock` once
a frame:

```hlsl
float3 posWS = LoamEasedPositionWS(input.positionOS.xyz, input.easeFrom);   // TEXCOORD2
float back = LoamEaseStandsBack(input.normalOS);
output.positionCS = TransformWorldToHClip(LoamEaseStoodBack(posWS, back));
output.normalWS = TransformObjectToWorldNormal(LoamEasedNormalOS(input.normalOS, input.easeLook, LoamEaseLookLeft(input.easeFrom)));
```

The length of a vertex's normal says whether its face has just come or is going: normalise it wherever you light with it.

For grains: `ComeUp(first, count)` after adding what broke out of the ground, `PourOut` for what pours out of a mouth nobody sees,
`SettleWithin` instead of `AbsorbWithin` where a scoop bites.

### Boxes and bodies

`VoxelGrid.SetSolids` takes up to 64 `SolidBox`es: things lying in the field that are not ground. Grains land on a box,
lie there, roll off its edges and never fall through it; a box let down onto clods squeezes them out to its sides; a box
whose top moves (`SolidBox.Surface`) carries what lies on it, like a running belt. The ground never rises into a box: each
column under one has a ceiling the deposits and the creep respect, and a clod with no room for its ground stays a clod
until the box goes; the ground it held back then slides. `GranularSolver.CapsuleA`, `CapsuleB` and `CapsuleRadius` make
a character's body one more thing to rest on and roll off; only what it walks into is shoved aside.

`GranularSolver.NearestSurface` (and `NearestSurfaces`, many points in one Burst job) tells anything a host moves where
the drawn ground is: the signed distance, the nearest point and the way out — a find the ground grew over is put back
on top of it that way.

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
| `VoxelGrid` | Cells: density, material, flags, liquid bytes; managed arrays with native views for jobs; the drawn vertices (`NativeVertex`), a column's level (`ColumnLevel`), solid boxes (`SetSolids`). |
| `GroundPalette`, `GroundMaterial` | Material definitions: hardness, colour, granular, angle of repose, cohesion. |
| `SurfaceNetsJob`, `SurfaceNetsMesher` | Chunk meshing (Burst into `Mesh.MeshData`, and a managed twin), with material weights and looseness per vertex. |
| `SurfaceRelax`, `TerrainSurface`, `TerrainDetail`, `TerrainEase` | Surface smoothing, height queries, fine relief, eased rebuilds. |
| `TerrainRefineJob`, `GroundRelief`, `ReliefTable` | Dug ground drawn finer than it is touched, with a relief by its kind, carrying on what is on the screen. |
| `LoamEase.hlsl` | The same way in a host's shaders: where a vertex is, how far back it stands, its light. |
| `VoxelEditor` | `DigSphere`, `Scoop`, `Blast`, `Deposit`, `DepositAtRepose`, `SetStable`. |
| `SoilSimulation` | Slumping and sliding; ground under lying grains held; `ActivateAround`, `ActivateDisturbed`, `Capture`/`Restore`, `SpilledUnits`. |
| `GranularSolver`, `ClumpSettings`, `StepReach` | Grains and lumps; `Step`, or `BeginStep` and `EndStep` with a frame drawn in between (`StepReach`: how long that step is); `EmitVolume`, `AddLump`, `Coat`, `SetFracture`, `Capture`/`Restore`; seen coming and going (`ComeUp`, `PourOut`, `SettleWithin`); the capsule (`CapsuleA/B/Radius`); where the drawn ground is (`NearestSurface(s)`, `InGround`, `GroundBelow`). |
| `SolidBox` | A box in the field that is not ground: grains land on it, ride its moving top, are squeezed out from under it. |
| `LiveGround` | Grid, soil and grains together: `Step`, `Dig`, `Blast`, `Capture`, `Restore`, `DepositsAtRepose`, `GrainsHoldGround`. |
| `IslandFinder` | Ground cut off from the rest after an edit; crust standing free cracked off (`Cracked`). |
| `FreshCuts`, `CrackPattern`, `SoftMask`, `TurfCover`, `TerrainProjection`, `GroundFlags` | Building blocks for a game's look. |
| `GroundView` + `Loam/Ground` | Chunk meshes, colliders and a plain lit shader. |
| `GrainView` + `Loam/Grain` | Instanced grains coloured by material, flattened as they go in. |

## Performance

0.5.0 against 0.4.2, both in one process, taken in turns (in the Editor: Burst, safety checks off; medians). What a change costs: the
chunks it reaches meshed and drawn anew on all threads, split 4× —

| Work | 0.4.2 | 0.5.0 | |
|---|---:|---:|---:|
| Bites out of the floor | 0.43 ms | 0.27 ms | ×0.62 |
| A wall is dug into | 0.92 ms | 0.48 ms | ×0.52 |
| Drilling | 0.37 ms | 0.23 ms | ×0.61 |
| Blasts | 0.82 ms | 0.74 ms | ×0.90 |
| A heap grows | 0.48 ms | 0.39 ms | ×0.82 |
| A pit is filled | 0.61 ms | 0.47 ms | ×0.77 |
| A roof falls in | 0.86 ms | 0.38 ms | ×0.44 |
| Blocks fall out | 0.45 ms | 0.38 ms | ×0.85 |

Split 2× it is ×0.51–0.92 of 0.4.2, not split ×0.57–0.90. Meshing alone (`SurfaceNetsJob`) takes half the time, for the same mesh to
the last bit. With `TerrainRefineJob` the 0.5.0 numbers hold what 0.4.2 did not do at all: knowing each face again and carrying it on.

The grains' step costs the workers what it did (×1.01–1.04). Ending it, which the main thread does, holds more than before — the ground a
grain lies on, its turning and what it is carried by are drawn at the frame's own time as well:

| `EndStep`, grains | 0.4.2 | 0.5.0 | |
|---|---:|---:|---:|
| Digging, 483 | 0.013 ms | 0.011 ms | ×0.85 |
| A poured heap, 3,707 | 0.044 ms | 0.047 ms | ×1.07 |
| A blast, 5,540 | 0.062 ms | 0.065 ms | ×1.05 |

0.5.2 draws the grains on past their step in ×0.87 of that time (`Place`, 4,900 clods going into the ground, drawn 8 ms on: 0.037 ms in
0.5.1, 0.032 ms now); all else takes what it took (×0.99–1.01).

### 0.4.2 against 0.4.1

0.4.2 against 0.4.1, both in one process, taken in turns (in the Editor: Burst, safety checks off; medians of 240 steps at once
and of 96 in two halves with 5 ms of other work in between):

| Grains | `Step`, 0.4.1 | 0.4.2 | In two halves, 0.4.1 | 0.4.2 |
|---|---:|---:|---:|---:|
| 8,000 in flight | 0.59 ms | 0.60 ms | 0.052 ms | 0.053 ms |
| 16,000 in flight | 0.96 ms | 0.96 ms | 0.079 ms | 0.080 ms |
| 32,000 in flight | 1.71 ms | 1.74 ms | 0.137 ms | 0.138 ms |
| 16,000 settling | 0.92 ms | 0.91 ms | 0.116 ms | 0.118 ms |
| 2,000 crumbs going in | 0.23 ms | 0.23 ms | 0.029 ms | 0.030 ms |

### 0.4.1: a step in two halves

How long a step holds up the thread that asks for it, at once and in two halves with 6 ms of other work in between
(in the Editor: Burst, safety checks off; medians of 160 steps, by turns):

| Grains | `Step` | `BeginStep` … `EndStep` | |
|---|---:|---:|---:|
| 8,000 in flight | 0.71 ms | 0.07 ms | ×0.10 |
| 16,000 in flight | 1.23 ms | 0.09 ms | ×0.07 |
| 32,000 in flight | 2.16 ms | 0.15 ms | ×0.07 |
| 16,000 settling | 1.11 ms | 0.11 ms | ×0.10 |

`Step` itself is no slower than in 0.4.0, measured the same way (0.75, 1.29, 2.22 and 1.20 ms there). In a game — a blast every two
seconds, 12,000 grains, the workers busy with much else — the grains held each frame up for 4.5 ms, and now for 1.3.

### 0.4.0 against 0.3.5

0.4.0 against 0.3.5, both in one process, taken in turns (in the Editor: Burst, safety checks off; medians of 60):

| Work | 0.3.5 | 0.4.0 | |
|---|---:|---:|---:|
| Meshing a 96×48×96 field (108 chunks) with detail: a rough meadow | 2.67 ms | 1.96 ms | ×0.73 |
| Meshing it with detail: two blasts' craters | 3.15 ms | 2.30 ms | ×0.73 |

Drawing finer is an extra, off by default. `GroundView` redrawing the chunks round a crater, colliders cooked:
1.9 ms with `Fineness` 1, 2.9 ms with 2, 3.8 ms with 4.

### 0.3.5 against 0.3.4

0.3.5 against 0.3.4, both in one run on the same machine (in the Editor: Burst, safety checks off; medians of 5 rounds,
7 for a game's frames, 15 for smoothing and meshing; a built Player is faster):

| Work | 0.3.4 | 0.3.5 | |
|---|---:|---:|---:|
| A solver step, 8,000 grains' worth in flight | 0.55 ms | 0.45 ms | ×0.82 |
| A solver step, 16,000 in flight | 0.94 ms | 0.79 ms | ×0.84 |
| A solver step, 32,000 in flight | 1.64 ms | 1.37 ms | ×0.83 |
| A solver step, 16,000 settling | 1.64 ms | 1.44 ms | ×0.88 |
| A big blast's ejecta made into lumps (24 bursts of 1,500) | 272 ms | 2.7 ms | ×0.01 |
| A blast in live ground, 4 s of steps | 127 ms | 103 ms | ×0.81 |
| — its worst step | 1.05 ms | 0.84 ms | ×0.80 |
| Smoothing a 96×48×96 field (108 chunks): a rough meadow | 5.6 ms | 3.7 ms | ×0.66 |
| Smoothing it: two blasts' craters | 5.9 ms | 4.1 ms | ×0.70 |
| Meshing it with detail: a rough meadow | 7.6 ms | 5.8 ms | ×0.77 |
| Meshing it with detail: two blasts' craters | 7.9 ms | 6.2 ms | ×0.78 |
| A game's frames after a blast on drawn ground (the step, then the changed chunks meshed again), 4 s | 218 ms | 223 ms | ×1.02 |
| — its worst frame | 1.43 ms | 1.41 ms | ×0.99 |

On drawn ground 0.3.5's grains touch the surface as it is drawn, not the density: the step alone costs more there (×1.18
over the blast), the faster smoothing and meshing pay for it, and a game's frame costs what it did — the two versions'
ranges overlap (212–230 ms and 212–225 ms; ×1.00 in an earlier run).

## Limitations

- The grid has a fixed size, set at creation.
- Meshes carry weights for the first eight materials.
- `GroundView` and `GrainView` are deliberately plain; texturing, grass, wetness and ground that eases to its new shape are left to
  the host (`TerrainRefineJob` and `LoamEase.hlsl` do the last).
- The included shaders target URP (Forward).
- A lump is at most 0.44 of a cell across. Lumps too large for the neighbour search skip grain–grain contacts until
  they land and break.
- A saved state fits a grid of the same size and a pool with room for the saved grains.
- Ground broken at the scale of its cells — a blast in a heap's flank, crumbs on a crater's floor — can still draw a stray
  face the wrong way: about one ray in 800 000 meets a face from behind, all at a grazing angle (30° or less to the
  ground; 0.3.4: one in 6 000, a third of them steeper than 45°).
- Grains touch the drawn ground once a chunk is drawn with `SurfaceNetsJob`; until then (or drawn by a host's own mesher)
  they fall back on the density, which lies a few centimetres off the drawn surface on lumpy ground.
- The edge strip of the grid is not simulated: ground that slides into it leaves the field (counted in
  `SoilSimulation.SpilledUnits`).

## Testing

849 EditMode tests in `Tests/Editor`, covering:

- **Editing and meshing** — blasts and hardness limits, scoop shape, smooth cuts, chunk borders, easing, projection.
- **Soil** — heaps settle at their angle of repose, undercut ground slumps, rock does not, cut-off pieces are found;
  settled ground stays put when woken again (`RestTests`).
- **Lumps** (`ClumpTests`) — one body in flight; breaking by impact speed; soft landings; share and size from the
  settings; exact mass conservation; no tunnelling through ground or walls; full pools, water, bodies, ground dug away.
- **Two halves of a step** (`StepAheadTests`) — the same step to the last bit; whatever is asked, added, dug, saved or put back
  between them loses no ground; what flies is drawn at the frame's own time.
- **What lies is drawn still** (`LyingStillTests`, `StepReachTests`) — in even and uneven frames: levered-out pieces, crumbs
  and settling clods do not move while they lie; what flies, bounces and lands is drawn on the way it went and never in the
  ground; no grain is drawn as another after a scoop; how far ahead a step has to reach.
- **What moves is drawn at the frame's own time** (`EvenlyDrawnTests`) — in frames of 8 to 33 ms: a clod goes with the ground it goes
  into as evenly as that does, and never comes back; what lies on it is carried down; what flies turns evenly and keeps its size.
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
- **Heaps** (`HeapGroundTests`) — a heap poured on flat ground, a slope and into a pit, watched frame by frame as it is
  drawn: the drawn ground never steps back more than a little, the clods lying on it do not shake, none hangs in the air.
- **The drawn ground** (`DrawnGroundTests`) — clods lie on the ground as it is drawn; the nearest drawn surface and its
  side for any point, over folds, specks and past the field's sides.
- **Faces** (`FoldedFaceTests`) — rays falling on craters, heaps and crusts meet every face from the front; flat ground on
  a layer of grid corners seen slanting from every side shows no slit; small bumps seen from low show no gap under
  their lips; the relief keeps each vertex in its cell.
- **Nothing leaps** (`StillGroundTests`, `CarriedOnTests`, `ComingAndGoingTests`) — eight kinds of digging, blasting and pouring
  watched along lines of sight: no picture of the ground differs from the one before by more than it has moved on its way; ground
  drawn before is, in the end, drawn as if for the first time, to the last bit; what is no more ends under the rest; grains
  come, go and settle without one being there, or gone, from one frame to the next, in uneven frames too.
- **Shut seams** (`CarriedOnTests`) — while the ground is still on its way from the stroke before, the two chunks at a border draw every edge
  they share from the very same points, in eight kinds of work and with the chunks at levels of their own.
- **Part by part** (`PartByPartTests`) — chunks drawn one by one, before those round them, or after the ground between them was dug:
  each is all there, and once all are, they are as if drawn at once.
- **The same mesh, sooner** (`PlainSurfaceTests`, `SoilMeshingTests`) — the surface and its relief held against the plain sums, to the
  last bit, on hills, crusts, specks, bubbles and noise; what a bite does not reach is copied.
- **Drawn finer** (`TerrainRefineTests`) — softer kinks and light that matches the shape on a pit, a wall and a crater; no
  gap between chunks, between levels or while easing; never farther than 3 cm; no turned faces; untouched ground as it was.
- **Boxes and bodies** (`SolidBoxTests`, `CapsuleGrainTests`) — grains land on a box, ride its moving top, are squeezed
  out from under it, never fall through; the ground never rises into a box, and the ground a box held back slides when
  the box is taken away, moved off or lifted; a heap poured against a capsule rests on it.

Run them from the Test Runner with the package embedded (see below).

## Development

Clone the repository into a Unity project's `Packages` folder as `Packages/dev.loam.ground`. It becomes an embedded,
editable package and its tests appear in the Test Runner. Please keep the tests green and add one for each fix.

## License

[MIT](LICENSE.md)
