# Changelog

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
