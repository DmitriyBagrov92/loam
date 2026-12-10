# Changelog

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
