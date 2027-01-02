# Changelog

## 0.5.3

### Fixed

- **A point of the void was seen now and then on the seam between two chunks while the ground was being dug.** Each of the two draws a copy
  of what lies on the seam. Where that was still on its way from the stroke before, each worked out in its own space where it was by
  then, and some of the copies came out a rounding apart (0.004 mm, forty metres from the origin) and set out from there. At 2 mm a pixel
  the gap was met in every fifteenth picture of a pit that is being dug. Now it is worked out in the grid's space, where the shader does
  it too: both copies are the same to the last bit (`CarriedOnTests.OnItsWay_TheSeamStaysShut`: 8 to 216 edges stood open after the second
  stroke, now none). Since 0.5.0; it costs nothing (×1.00).

## 0.5.2

### Fixed

- **A clod that goes into the ground went a little to and fro in uneven frames.** A long frame can come when the grains are ahead of it
  by so much that no step has been begun for it: they are drawn on from where the last one brought them. A clod was drawn on as fast as
  it can follow its ground (1.1 m/s down). One that had a centimetre to go was there at once. The next step had no more than that
  centimetre before it, and a step is drawn along a straight line, evenly: in the next frame the clod was half the way back. Now it is
  drawn on along that line from the first, and never farther than it will be a moment later. Back by up to 4 mm before, or by 0.3° where
  its ground tilted; now not at all.

### Changed

- Drawing the grains on (`Place`, and `EndStep` in a long frame) takes ×0.87 of the time it took in 0.5.1 with 4,900 clods going into the
  ground; the rest is as fast as it was.
- README: a host that draws its own surface tells a clod the ground drawn **straight under it**. The very point that a ray down has hit is
  drawn beside it while the mesh eases, and at every rebuild that is another one: clods told so are sent there and back.

## 0.5.1

### Fixed

- **A hole broken through the roof of a cave drew sheets and threads down to its floor.** Ground that is no more falls until it meets
  the new skin. Where a roof was broken through, what had lost its ground fell on through the whole cave, up to 8 m, while its other
  corners held on to the rim of the hole. It falls through what was ground until now and no farther: what would come out into the air
  shrinks away where it is. (New in 0.5.0; the same happened under a lump in the air that was taken away.)

## 0.5.0

Ground changes without a leap, and drawing it anew costs less. When a chunk was drawn anew, the finer mesh it is drawn with took
the curve, the relief and the light of its new shape in that very frame: at every bite the edges and faces of a pit jumped, and
a pit trembled for as long as somebody dug in it. Now what stands on the screen stays there and moves on from there.

How much of the picture leaps in the frame in which the ground is drawn anew — by more than 4 mm, or its light by more than 3° —,
in the worst picture of each kind of work (split 4×):

| | place, 0.4.2 | 0.5.0 | light, 0.4.2 | 0.5.0 |
|---|---:|---:|---:|---:|
| Bites out of the floor | 1.7 % | 0.00 % | 25 % | 0.00 % |
| A wall is dug into | 1.8 % | 0.00 % | 17 % | 0.00 % |
| Drilling | 1.2 % | 0.00 % | 17 % | 0.00 % |
| Blasts | 69 % | 0.00 % | 29 % | 0.03 % |
| A heap grows | 3.4 % | 0.01 % | 30 % | 0.00 % |
| A pit is filled | 16 % | 0.02 % | 48 % | 0.00 % |
| A roof falls in | 2.1 % | 0.02 % | 20 % | 0.00 % |
| Blocks fall out | 10 % | 0.00 % | 26 % | 0.00 % |

What a change costs, the chunks it reaches meshed and drawn anew (all threads, as in a built game; medians, by turns in one run):

| | 0.4.2 | 0.5.0 | split 4× | 2× | not split |
|---|---:|---:|---:|---:|---:|
| Bites out of the floor | 0.43 ms | 0.27 ms | ×0.62 | ×0.59 | ×0.58 |
| A wall is dug into | 0.92 ms | 0.48 ms | ×0.52 | ×0.55 | ×0.58 |
| Drilling | 0.37 ms | 0.23 ms | ×0.61 | ×0.54 | ×0.56 |
| Blasts | 0.82 ms | 0.74 ms | ×0.90 | ×0.92 | ×0.90 |
| A heap grows | 0.48 ms | 0.39 ms | ×0.82 | ×0.65 | ×0.63 |
| A pit is filled | 0.61 ms | 0.47 ms | ×0.77 | ×0.67 | ×0.63 |
| A roof falls in | 0.86 ms | 0.38 ms | ×0.44 | ×0.51 | ×0.57 |
| Blocks fall out | 0.45 ms | 0.38 ms | ×0.85 | ×0.73 | ×0.67 |

### Changed: hosts that draw the ground themselves

- **`TerrainRefineJob` carries on what is drawn.** It wants to know what is on the screen — `Drawn`, `DrawnAround` (the meshes it made
  last, of the chunk and of those round it) and `Now` — and what the grid holds (`Density`, `Material`, `Loose`). Nothing known
  (`TerrainEaseHistory.NoneAround`): the ground is there at once.
- **Apply its meshes with `MeshUpdateFlags.DontValidateIndices`.** Behind the triangles the index buffer holds what the ground is known
  again by, and Unity throws at numbers that are no indices.
- Ground that is no more is drawn for another `TerrainRefineJob.GoneSeconds` (0.6 s), sinking under the new, behind the indices of the
  ground that is: `Whole` says how many those are. After that the sub mesh may be cut down to them.
- **The length of a vertex's normal is a mark** (what has just come, or is going): normalise it before you light with it.
- Shaders: **`LoamEase.hlsl`** does all of it, in every pass: where a vertex is on its way, how far back it stands, its light.
  Until now every host wrote its own.
- `FreshCuts.Expire` is to be called once a frame: a fresh cut gets wet over 0.3 s, and one that makes room for a new one fades
  (`Times.y`: how much of it is there). 28 are kept, four places are for those that go.
- A host that turns a grain of ground into a homing piece clears `GranularSolver.FlagPours` (the same bit as `FlagHeave`).

`GroundView` needs none of this.

### Fixed

- **Broken ground stood in the air from one frame to the next.** It takes more room than whole ground, so its clods stand out of a
  surface that is still whole. `GranularSolver.ComeUp`: they are seen coming out of the ground over 0.3 s. Where they are, and what
  they touch, is as before.
- **Clods where a scoop bites blinked out.** `SettleWithin` takes their ground at once, as `AbsorbWithin` does, but they are seen
  going into the ground. What flies through is left alone.
- **The thin pat a clod had become was gone from one frame to the next**, a brown spot on clay as wide as a hand. Its edges draw in
  over the last quarter of a second (`DrawInSeconds`, `Remains`).
- **What is sucked in vanished in front of the intake.** It gets smaller over the last quarter of its way.
- **A clod with the ground dug from under it lay for up to 25 ms more**, then it was 5 cm lower. Ages and falls go by the frame's own
  time, not by the step's.
- **What goes into the ground trembled in uneven frames**, and so did what lies on something that moves. Since a step runs ahead of its
  frame (0.4.1) the place of a grain was drawn at the frame's own time, but not the ground it lies on, the way it faces, its turning, nor
  what carries it. Now all of it is. In frames of 8 and 17 ms by turns, how far off an even way it is drawn at most:

  | | 0.4.2 | 0.5.0 |
  |---|---:|---:|
  | Going in while the ground under it rises | 13.3 mm | 0.4 mm |
  | … sinks | 36.8 mm | 0.3 mm |
  | … moves aside | 13.4 mm | 2.6 mm |
  | … tilts | 5.2 mm | 2.3 mm |
  | Lying on a clod that goes down (mean) | 0.56–1.32 mm | 0.05–0.26 mm |
  | Turning in the air, 3 and 8 rad/s | 5.8°, 15.5° | 0.1°, 0.2° |
  | Turning as it is sucked in | 12.5°, 34° | 0.4°, 1.8° |
- **A chunk drawn before those round it were meshed** was lit by the wrong faces. It is drawn just as the mesher made it until they are.
- **A `ReliefTable` of fewer than nine reliefs** was read past its end. Kinds of ground past the last one given are smooth.
- **Turf gave way to soil within 0.08 s**, some time after the scoop. `SoftMask` takes its time where a shader shows the change
  (`SeenFrom`, `SeenTo`) and hurries on the rest of the way.

### Added

- `GranularSolver.PourOut`: grains that pour out of a mouth nobody sees are drawn growing to their size.
- `ComeUp`, `SettleWithin`, `Runtime/Shaders/LoamEase.hlsl`, and the marks in `TerrainEase` (`Went`, `Came`, `Phase`, `StandsBack`).
- `TerrainRefineJob.Turning` and `TurnedSeconds`: a chunk that is no longer split is drawn in fours until its faces have come to rest;
  these say when it is worth drawing it once more, as two triangles a face.

### Speed

- **Meshing takes half the time** (`SurfaceNetsJob`, ×0.46–0.48 on one thread), to the last bit the same mesh: it works on the cells
  the surface goes through and on no others.
- **A face that is as it was is copied.** A bite changes a few faces of a chunk; only those are worked out again.
- Ending a grains' step, on the main thread, holds more than it did and costs as good as the same: 0.011 ms for 0.013 while digging
  (483 grains), 0.047 for 0.044 with 3,707 grains, 0.065 for 0.062 with 5,540.

## 0.4.2

What lies is drawn where it lies, however uneven the frames are. Since 0.4.1 the pieces a blade had levered out trembled by
centimetres in a game that had not a frame for every picture of the screen.

In frames of 8, 17 and 25 ms by turns:

| | 0.4.1 | 0.4.2 |
|---|---:|---:|
| A levered-out piece that lies there: it jumps by, in one frame | up to 289 mm | it lies still |
| The ground is dug from under it: it falls, in a tenth of a second | 0.65–1.24 m | under 0.08 m, from rest |
| Clods that come down, drawn in the ground for a frame | up to 216 mm deep | none |
| A scoop out of a heap: grains drawn as another for a frame | 29–85 of 154–340 | none |
| Crumbs going in while the ground under them changes: a jump | up to 92 mm | they follow it at 1.1 m/s |

### Fixed

- **Pieces levered out of the ground** (`FlagHeave`) kept the speed that gravity gives them in every part of a step though they
  lay: after half a second it was 5 m/s. Nothing showed it as long as they were drawn where the step had brought them; since
  0.4.1 what flies is drawn on by its speed (`EndStep(ahead)`), and they were thrown on and back in every uneven frame. And
  dug out from under, one fell as if it had been falling all the while.
- **What flies is drawn on the way it went.** Told to draw it at a time before the step's end, `EndStep` and `Place` go back
  along the way the step really took, through a bounce too, not by the speed at its end. Told to draw it after the end, they go
  on by the speed, but no farther than the ground is.
- **Grains drawn as another for a frame.** `AbsorbWithin` closed up the list of the grains and the renderer was not told. Now it
  is; after `AbsorbAll` and `Restore` `Placed` is 0.
- **Crumbs going into the ground** were drawn straight on what the host said of it and jumped whenever it was drawn anew. They
  follow it smoothly, as settling grains do, and one whose ground is dug away falls as flat as it had gone, not whole again.
  States captured by older versions are put back as before.

### Added

- `StepReach`: how long a step has to be that is begun before its frame's length is known. As long as the shorter of the last
  two frames (a guess that lies near) it falls short of every longer one, and where the grains are has to be guessed.
- `GranularSolver.Placed`: of how many grains the renderer knows.

### Speed

- As fast as 0.4.1: 0.96 ms a step of 16,000 grains in flight in both, 0.08 ms in two halves.

## 0.4.1

Thousands of grains in flight hardly hold a frame up: their step can run on the workers while the frame is drawn.

### Added

- **A step in two halves** (`GranularSolver.BeginStep`, `EndStep`): the first starts the jobs and returns at once, the second
  waits for what is left of them. The same step to the last bit; `Step` is the two of them, one after the other.
  What is asked of the solver in between waits by itself, or, if it changes grains, ends the step first: no ground is
  lost by it. Only a host that writes the grid itself has to call `Wait` before.
- `EndStep(ahead)`: what flies is drawn that many seconds farther on, for a step that was begun before its frame's length
  was known. `Place` tells the renderer of grains added since the last step, before their first.

### Faster

- 16,000 grains in flight hold the calling thread up for 0.09 ms a step in two halves, 1.23 ms at once (`Step`, no slower than in
  0.4.0: 1.29 ms). In a game with a blast every two seconds: 1.3 ms a frame instead of 4.5.

### Fixed

- `GranularSolver.Dispose` may be called twice.

## 0.4.0

Dug ground without the squares: drawn finer than it is touched, with a relief of its own kind of ground, lit by the shape
one sees — and never more than 3 cm from what the colliders and the grains touch.

### Added

- **Dug ground drawn finer** (`TerrainRefineJob`): each face of a chunk's mesh is split 2× or 4× along a curve through its
  corners and their normals, only where the ground was dug, and lit by the shape it draws. A point on an edge depends on
  that edge alone, so chunks — and neighbours split differently — meet without a gap, also while a rebuilt mesh eases.
  The mesh the collider is cooked from stays as it was.
- **Relief by the kind of ground** (`GroundMaterial.Relief`, `GroundRelief`: `Soil`, `Clay`, `Rock`, `Spoil`): crumbs,
  slabs and shears, edges and cracks. Baked once per kind into a seamless block (`ReliefTable`).
- **Within 3 cm.** Curve and relief together never take the drawn surface farther than `TerrainRefineJob.MostOff` from the
  coarse one.
- `GroundView.Fineness` (1, 2 or 4; 1 = as before) and `GroundView.Relief`. The Lab sample draws with 4.
- `TerrainProjection.ShapeNormal`: the normal to choose a texture's projection by — the smooth shape's, so that a photo is
  not cut along the triangles, without smearing where the face turns away from it.

### Faster

- Meshing a 96×48×96 field with detail takes about a quarter less time than 0.3.5 (×0.73), with every vertex record the
  same to the bit: rows all ground or all air, cells with no vertex and cells with nothing to relax are passed over.

## 0.3.5

A heap of clods goes into the ground as it is drawn — bottom up, without shaking, hovering or blinking — and the ground
is drawn with no face turned into it and no hole to see through.

### Grains and the drawn ground

- **Grains lie on the ground as it is drawn.** The mesher writes, for each cell, where it draws its vertex and across
  which edges it draws faces (`VoxelGrid.NativeVertex`, filled by `SurfaceNetsJob`); the grains collide with those very
  triangles — the ones the collider is cooked from — and fall back on the density only where nothing is drawn yet. A fresh
  mound is drawn up to ~0.4 m off its lumpy density: clods lying on the density lay in the air over the ground one saw.
  `GranularSolver.GroundBelow` gives the drawn ground's height under points.
- **A heap goes into the ground bottom-up.** A sleeping grain checks every step that something holds it up and comes down
  at once when it goes; what lies on a grain going into the ground comes down with it (its ball shrinks as it is drawn
  going flat) onto the ground rising under it. The top of a grain going into the ground never rises.
- **Ground growing into a clod lying still swallows it** (the heap's own ground going in round it, loose ground sliding
  onto it, the drawn ground easing up): it goes into the ground where it lies once the ground is a fifth of its radius into
  it, instead of being lifted out by as much as the ground grew and let down again as it went in (the clods at the foot of
  a settling heap rose and sank all the while). A 2 m³ heap: 70–170 such steps where there were 400–470, in the ground in
  6–8 s instead of 10–11. A clod younger than 0.6 s was born in the ground and is lifted out.
- **One measure for a column's height** (`VoxelGrid.ColumnLevel`: its top ground cell and the soft layer on it, so the
  level never jumps as a cell fills), used by the soil's creep and by `VoxelEditor.DepositAtRepose` alike. The deposit
  counted the soft layer and the creep did not: ground laid at its angle was too steep for the creep, which took it back,
  and the deposit laid it again — every frame, and the drawn ground under a heap jumped 4–6 cm back and forth. The creep
  now needs a slope steeper than its angle by `Slack` (4/255 of a cell) and takes from the top down; a soft surface cell
  wakes the cell under it. `DepositAtRepose` starts at the column's top ground cell and never lays ground across a
  gallery's air onto its roof.
- **Ground under lying grains is held** (`SoilSimulation.Step(time, grains)`, `GranularSolver.MarkLying`): it does not
  slide from under a heap standing at its angle of repose; only a real slump moves it.
- **Lumps break into their own pieces** (`GranularSolver.SetFracture`): a lump of a host's fractured shape comes apart into
  the pieces of that shape, each where it lay in the lump — not swapped for grains of new shapes and sizes.
- **Contacts.** The neighbour search reads the rows of cells nearest first and holds up to 160 grains; the upper of two
  grains takes more of a contact's correction (`StackShare`, 0.3: a heap of clods stands at ~35°); two iterations.
- **A capsule is a body** (`CapsuleA`, `CapsuleB`, `CapsuleRadius`: a character standing in the field): what lies on it or
  leans on it rests there and rolls off; only what it walks into is shoved aside and kicked up.
- **Solid boxes** (`SolidBox`, `VoxelGrid.SetSolids`, up to `VoxelGrid.MaxSolids` = 64): things in the field that are not
  ground — a conveyor belt, a crate — as turned boxes. Grains land on one, lie there, roll off its edges and never fall
  through it; a box let down onto clods squeezes them out to its sides. Its top may move (`SolidBox.Surface`): a running
  belt carries what lies on it off its end, and a grain asleep on a top that starts moving wakes.
- **The ground never rises into a box.** `SetSolids` stamps a ceiling on each column under a box and within a cell of it
  (`VoxelGrid.CeilingAt`, `NativeCeiling`, `CeilingLevel`): `DepositAtRepose` never lays ground into it, the creep never
  runs in under it, and a clod whose ground has no room there stays a clod, leaning on the box, until the box goes
  (`GranularSolver.HeldCount`: with `Count` equal to it the grains are at rest). The ground round the columns a box
  let go of — taken away, moved off or lifted — is woken and slides: `SoilSimulation.ActiveCount` counts it, so a host
  that steps the soil only while something is awake steps it then.
- **Where the drawn ground is**, for anything a host moves (`GranularSolver.NearestSurface`, `NearestSurfaces` for many
  points in one Burst job, `InGround`): the signed distance to the drawn surface, its nearest point and its outward
  normal — the angle-weighted pseudonormal where the nearest point is an edge or a corner, so the side is right on either
  side of a ridge or a pit. Of two faces as near at points a hair apart, the one the point lies more squarely off decides
  the side: a point over a sliver folded under the top — straight over the top just inside its edge, and as near the
  sliver's edge — was otherwise 10–15 cm deep in the ground whenever the sliver was looked at first (points over flat ground on a layer of grid corners, beside its folds, taken for inside it: 349–935 a ground → 0).
- `LiveGround`: `DepositsAtRepose`, `GrainsHoldGround`.

### The drawn ground

- **No face of the ground faces into it, and none lets the ground be seen through.** Rounded (`SurfaceRelax`) and
  roughened (`TerrainDetail`), a vertex of lumpy ground could sink past a small step's edge: the step's side lay squashed
  in the floor beside it and, as wound, faced down into it a third of the time — a body lying there was pushed into the
  ground, and from above one saw through it. And the top and the underside of ground a cell thin — a crust, a lip — were
  smoothed toward each other and crossed: the crust was drawn inside out over most of it.
  - `VoxelGrid.QuadCut` cuts a quad on its other diagonal where a triangle of the first cut turns more than 60° from its
    edge and the other cut's worse triangle turns less. Each triangle faces its edge's air corner, as Surface Nets winds
    it — a small step's side squashed nearly flat faces the way its step does, so seen past the step's lip it is the
    step's own face. Only a triangle folded back over its edge, or one turned more than 60° in a pinched quad — one of
    whose cuts folds a triangle more than 15° back (`Pinched`), its corners seen along the edge making no convex quad —
    whose vertices left their quarters round the edge by more than `PastQuarter` (0.15 of a cell: a step squashed flat),
    faces the way the ground round it faces (`Windings`, `SquashedNormal`; the mesher keeps which in `TurnX/Y/Z`). A quad
    whose corners still make a convex quad is a wall, however tilted: the underside of a small bump's top, pulled out past
    its foot by the rounding, faces down — it is under the lip, and a camera looking in low under it sees its front. The
    meshers, the solver's
    drawn faces and what reads the faces back (`TerrainSurface.Cut`, `TerrainSurface.Over(…, cut, …)`) cut a quad alike,
    from its vertices as they are kept (`VoxelGrid.KeptVertex`).
  - The relief keeps each vertex in its cell (`TerrainDetail.ApplyInCell`): it moves a vertex no nearer a face of its cell
    than `Margin` (0.02 of a cell), and its reach shrinks to nothing at the faces, so the surface does not jump as it rises
    through a layer of cells. Pushed past its cell, a small step's vertices crossed each other and its side folded over
    its top. (Held to the cell's box instead, a vertex jumped by up to the relief's height as its surface went from one
    cell into the next, and the clods lying on a heap shook.)
  - `SurfaceRelax` holds a vertex on its side of thin ground: it never crosses the face it shares with a neighbour whose
    normal is a right angle or more from its own, nor the middle of the cell between it and one facing away two cells
    off, and it is not smoothed toward one facing away. The sides held ride in the relaxed vertex's w (1 + the sides);
    `SurfaceRelax.Hold` keeps the roughened vertex inside them. `TerrainSurface.Vertex` takes the relaxed `float4` (the
    `float3` overload is obsolete: without w it cannot hold the vertex).
  - Rays meeting a face from behind first (the ground seen through), 0.3.4 → 0.3.5: over 27 grounds — craters, heaps, crusts, slumps, flat ground on a layer of grid corners — about 6.65 million rays falling at 5°–90°: 1 115 (330 of them steeper than 45°) → 8, all at 30° or less (seven at 10° or less)
- **Specks of ground are not drawn.** A blast leaves specks round its crater — samples a hair over the iso with none of
  their neighbours solid — and ground thrown back leaves more on its floor. Smoothed, a piece of the surface joined to
  nothing else shrinks to a point or a needle, and the relief and the 6 mm a drawn vertex is kept to crumple it: faces
  facing every way, some inside out, blinking as the ground round them changes. A find falling past one, 10–40 cm off it
  in the crater's air, was taken for 10–50 cm deep in the ground and held in the air there. A piece of up to
  `SurfaceRelax.Speck` (20) vertices joined to each other and to nothing else — up to about four samples, or a bubble of
  air that small — has no vertex now (w = 0): the meshers, the drawn faces and the water's ground (sample
  `WaterOnGround`) leave it out. Its density is untouched; where no face is near, the density stands for the ground.
  Points under the open sky round a crater taken for inside the ground, three seeds of ~129 000: 1 703, 4 421, 3 625 → 0.
- **Past the field's sides nothing is in its ground.** The drawn faces end at the field's sides: where the ground's
  surface lay on a row of samples, the rim drew slivers in a side's plane, and a thing lying a few centimetres over the
  rim on the host's ground beyond was taken for 0.1–0.4 m in the ground behind them.
- The drawn surface is not 0.3.4's to the bit (the quads' cuts, the relief kept in its cell, specks left out): meshes, and
  anything a host fingerprints from them, differ.

### Faster

Against 0.3.4 in one run on the same machine (Editor, Burst, safety checks off; medians):

| Work | 0.3.4 | 0.3.5 | |
|---|---:|---:|---:|
| A solver step, 8,000 / 16,000 / 32,000 grains' worth in flight | 0.55 / 0.94 / 1.64 ms | 0.45 / 0.79 / 1.37 ms | ×0.82–0.84 |
| A solver step, 16,000 settling | 1.64 ms | 1.44 ms | ×0.88 |
| A big blast's ejecta made into lumps (24 bursts of 1,500) | 272 ms | 2.7 ms | ×0.01 |
| A blast in live ground, 4 s of steps (its worst step) | 127 ms (1.05) | 103 ms (0.84) | ×0.81 (×0.80) |
| Smoothing a 96×48×96 field, three grounds | 5.6–5.9 ms | 3.7–4.1 ms | ×0.66–0.70 |
| Meshing it with detail, three grounds | 7.6–8.2 ms | 5.8–6.3 ms | ×0.77–0.78 |
| A game's frames after a blast on drawn ground: the step, then the changed chunks meshed (its worst frame) | 218 ms (1.43) | 223 ms (1.41) | ×1.02 (×0.99) |

On drawn ground the grains touch the surface as it is drawn: the step alone costs ×1.18 there, the faster smoothing and
meshing pay for it, and a game's frame costs what it did (the ranges overlap; ×1.00 in an earlier run).

- **Lumps form from their neighbours on the emission lattice** (`EmitVolume`): a grain touches only the six grains next to
  it on the lattice it was laid on, so a lump grows through those — the same lumps as before, bit for bit, in a fraction
  of the time (a burst of 4 000 grains: 265 ms → 6 ms). A seismic blast's 24 bursts took a third of a second to form their
  lumps.
- **`MarkLying`, `SoftMask.Flush` and `SoftMask.Ease` are Burst jobs** (`MarkLying` ran every soil tick over every grain in
  plain C#: ~20 ms a tick after a big blast; a crater's worth of turf changing took ~14 ms a frame).
- **Smoothing** (`SurfaceRelax.Vertices`) reads each row of cells with a window of four samples, takes a cell's joins from
  its corners, and each pass moves only the vertices the chunk's own still take from; its output is the same to the bit.
- Tests compare byte arrays without boxing every byte (`SaveRestoreTests`, `ClumpTests`: the slowest went 5.6 s → 0.3 s).

### Tests

360 EditMode tests (0.3.4: 214). New: `HeapGroundTests` (a heap poured on flat ground, a slope and into a pit, watched
frame by frame as it is drawn), `DrawnGroundTests`, `SolidBoxTests`, `CapsuleGrainTests`, `FoldedFaceTests` (falling rays
on five grounds; flat ground on a layer of grid corners seen slanting from every side, six ways; small bumps on flat
ground seen from as low as 4°, four ways; the relief keeping each vertex in its cell; chunks relaxed as the whole field),
and more in `GrainSettlingTests` and `SoilSimulationTests`.

## 0.3.4

- **Its own test pyramid, run on every push.** `.github/workflows/test.yml` runs the package's EditMode tests on a
  self-hosted Mac (`.github/run-tests.sh`: a minimal host project that references the checked-out package and lists it as
  testable, batch Unity). Never on pull requests: a self-hosted runner must not run code from a fork.
- **Tests that lived only in the game** are here now: `GranularSolverTests` (grains against the grid, handed back at
  rest), `GrainSettlingTests` (a leaving grain is never in the air), `BoundGroundTests` (`SetStable`: sprayed ground holds,
  piles, digs with its spray, is an island only when nothing carries it), `DigAndMeshTests` (digging a sphere, meshing).
  278 tests.
- **Fix: the package declares the Physics module** (`com.unity.modules.physics`): `GroundView` adds a `MeshCollider`, so
  in a project without that module Loam did not compile. Found by the first run in a bare project.

## 0.3.3

A crust stands only with ground behind it.

- **Crust standing free cracks off.** Bound ground held while anything carried it, so a glued crust whose ground was dug
  out or slid away stayed in the air — a thin sheet, a ribbon hanging from a pit's rim, a post. Now `IslandFinder.Find`
  looks over the bound ground it meets: a cell one cell thick sideways (air on both sides), or with no solid ground on
  the side it leans on (the binary gradient over its faces), cracks off — and what leaned only on it cracks too, to the
  end of the piece. It is left unbound and loose in the grid and listed in `IslandFinder.Cracked`; the host redraws those
  cells and wakes the soil there. A glued wall, a pit's rim, a block's corner, a wall two cells thick, a tunnel's roof, a
  sprayed roof over a cavity (a plate, thin only up and down) and a strip of crust lying on plain ground hold.
- **Faster search.** The bound-ground flood marks cells in a bit array kept by the finder (cleared bit by bit after use)
  instead of a hash set made on every call. Measured in one session against 0.3.2, 96×48×96 field, 400 searches of a
  small edit box: no bound ground 0.47–0.59 → 0.27–0.38 ms a search; a sprayed pit (bound shell, two cells thick)
  1.61–1.88 → 0.89–1.03 ms.
- `LoamGround` shader: `_FORWARD_PLUS` → `_CLUSTER_LIGHT_LOOP` (the old keyword is deprecated since Unity 6.1).
- Tests: `BoundCrustTests` (8).

## 0.3.2

A buried grain's ground follows real ground more closely, and a settling heap comes to rest as before.

- **Up under a thin cover, sideways only from under a tall one.** A cell across now costs `GranularSolver.SidewaysCost`
  (4) cells of climb: under up to ~2 m of ground the grain lifts the cover over it (its own column); only from under
  more — the case that built towers — is it squeezed out beside it. (0.3.1 counted a cell across as one of climb: ground
  from the bottom of a settling heap went down beside it, lifting the grains lying there again and again, and the heap
  kept stirring.)
- **In its own column, the deposit gets the grain's own cell**, and fills the first cell there with room — a cell not
  packed full is packed before the ground goes up. (0.3.1 handed it the first open cell above: the surface rose under a
  settling heap with every grain.)
- Speed, the same blast settling to rest (64×40×64 field, 3 m blast, measured in one session against 0.3.0): pool of
  4 096 grains 714–734 → 465–481 ms; 16 384 grains 3 893–4 034 → 3 972–4 067 ms (the same).
- Tests: `BuriedGrainTests` — under a thin cover it lifts it (three cover heights); the column cases now stand well over
  the low ground (5–15 cells over the grain).

## 0.3.1

No towers of ground. After a blast bigger than the grain pool, ground could stack up one or two columns to the top of the
world, and what came after had no room in the grid.

- **A buried grain's ground comes out where it would be squeezed out.** The pool full, the soil slides into a crater as
  cells (there is no room left to carry the slide as grains) and covers the clods lying there. A buried clod gave its
  ground to the top of its own column: thousands of them in one crater stacked it up one or two columns, each new cell
  burying the clods lying beside it — a tower up to the top of the world. Now its ground goes to the lowest open place
  within `GranularSolver.BuriedReach` (3) cells, a cell of climb and a cell across counting alike
  (`GranularSolver.DropCellIn`, used for every grain's ground). A grain in the air falls straight down as before.
- **`LiveGround.Blast`** lays what the pool had no room for thinly over a ring of columns round the crater (it was
  poured into 16 cells of the rim: towers again); **`LiveGround.NoRoom`** counts ground that found no room (should stay 0).
- Speed, the same blast settling to rest (64×40×64 field, 3 m blast, mean of 3 runs): pool of 4 096 grains 277 → 186 ms;
  16 384 grains 1 122 → 1 101–1 142 ms (the same; it comes to rest in 879 steps instead of 1 196, so a step does more).
- Tests: `BuriedGrainTests` (in the air: straight down; buried in a column over low ground: out beside it, three column
  heights; under a flat field: straight up; no way out: its own column; a blast bigger than the pool, three pool sizes:
  no unit without room, no tower).

## 0.3.0

Coated grains: glue or paint sprayed on loose ground in motion stays on it.

- `GranularSolver.Coat(center, radius)` coats the grains and lumps touching a sphere (`FlagCoated`). A coated lump
  breaks into coated pieces; a coated grain keeps its coat while it goes into the ground and in a saved state.
- The ground a coated grain gives back says so (`ParticleDeposit.Coated`): a host can make it bound
  (`GroundFlags.Stable`) where it lands.
- Drawn: the top bit of the instance's variant byte (`GrainInstance.Packed`); the shape class keeps the low seven.
  `GrainView.CoatColour` and `Loam/Grain` draw coated grains in it.
- Tests: `CoatTests` (what a spray touches and nothing else, pieces of a coated lump, the ground given back — coated and
  not, to the unit — the coat in a saved state, the drawn bit).

## 0.2.1

Clods go into the ground smoothly. In the last stage of going into the ground after a blast, clods twitched, hopped and
blinked; now they lie, go flat and sink in without a jerk.

- **One going-into-the-ground per clod.** When the ground a clod lay on moved from under it (the heap's own fresh ground
  settling), it was drawn whole again where it had been and began going flat anew: it swelled back and hopped. It now
  falls from where it was drawn, as flat as it had gone, and goes on from there.
- **Drawn on smoothly followed ground.** A host that tells clods where its drawn ground is (`To`, `Normal` — a game,
  against a mesh that is rebuilt and eased) handed them a new triangle, tilted by tens of degrees, frame after frame,
  and the clods drawn straight on it shook. Each settling grain now has its own point and normal it is drawn on
  (`DrawnTo`, `DrawnNormal`), which follow the host's at a bounded speed.
- **No sudden lifts.** Overlap that was there already — ground that grew under a clod, grains that lay into each other
  while they slept — is undone gently, not in one substep (a clod woke and hopped up by its own radius).
- `SoilSimulation.SpilledUnits`: ground that slid out over the field's edge (a rule of the field), to count it.
- Saved grains from 0.2.0 are not taken by 0.2.1 (the grain has new fields): `Restore` refuses them, and a host falls
  back as for any state it cannot take.

Tests: `SettlingSmoothTests` (11): every clod followed by name while the ground settles — after blasts of three sizes,
on flat ground and a slope, with lumps and without, poured loads, and a host whose drawn ground swings by up to 40°
every frame. Red before (up to tens of thousands of hops of up to 30 cm, clods swelling back from flat), green now.
189 tests.

## 0.2.0

Ground that holds together — in flight and at rest.

- **Lumps.** `GranularSolver.Clumps` (`ClumpSettings`), `AddLump`: some thrown ground flies as lumps — each one
  piece, several grains' worth, one grain of the solver — that break into smaller ones where they land hard (on the
  ground or on grains lying still): in two at the speed that just breaks them, into single grains at twice that. Off by
  default: nothing changes for a host that does not ask for them.
- **Rest is rest.** A change now wakes every cell whose rule reads it (the rule of sliding looks eight levels down the
  column beside it; a change woke one level): a cohesive bank beside ground that had sunk no longer sleeps on in a
  place it cannot hold. Waking settled ground again moves nothing.
- **Saving.** `SoilSimulation.Capture` / `Restore`, `GranularSolver.Capture` / `Restore`, and `LiveGround` for all of
  it with the grid. `SoilSimulation.ActivateAround` (after an edit) and `ActivateDisturbed` (for a grid loaded without
  its state).
- **`LiveGround`**: grid, soil and grains run together. **`GrainView`** and shader `Loam/Grain` draw the grains.
  Sample **Lab**.
- **Faster.** A step of the grains takes 42–58 % less time than in 0.1.0, and with lumps 70–78 % less in flight (the
  same ground is half as many grains): rows of the hash table side by side, neighbours read from a compact array,
  drawing data made in parallel, the pool compacted in Burst. The soil's tick takes 23–40 % less (the awake cells are
  a bit set, read out in order, instead of a hash set sorted every tick).
- **Fixed.** A step of no time (`GranularSolver.Step(0)`, as on pause) made every grain's speed not a number; it now
  changes nothing.
- The grains' neighbour search hashes cells differently: a run of 0.2.0 is not bit for bit a run of 0.1.0 (it is the
  same from run to run).

## 0.1.0

The first release: the voxel grid, the surface-nets meshers with relaxing, detail and easing, the editing operations,
the soil simulation, the grain solver, the island finder, helpers for a ground's look, a view component with a plain
URP shader, two samples (a hill to dig and blast; the bridge to the water package Rill), tests.
