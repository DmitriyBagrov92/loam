using System;
using System.Collections.Generic;
using NUnit.Framework;
using UnityEngine;

namespace Loam.Tests
{
    /// <summary>
    /// The whole ground — grid, soil, grains — saved and put back (<see cref="LiveGround.Capture"/>): what lay still
    /// lies still, what was moving goes on from the very moment, and bytes that are not a state change nothing.
    /// </summary>
    public class SaveRestoreTests
    {
        /// <summary>Two byte arrays alike (NUnit's CollectionAssert boxes every byte: a whole state took seconds to compare).</summary>
        private static void Same(byte[] expected, byte[] actual, string message = "")
        {
            Assert.IsNotNull(actual, message);
            if (expected.AsSpan().SequenceEqual(actual)) return;
            var at = 0;
            var n = Math.Min(expected.Length, actual.Length);
            while (at < n && expected[at] == actual[at]) at++;
            Assert.Fail($"{message} — {actual.Length} bytes where {expected.Length} were expected; the first that differs is at {at}");
        }

        private const byte Soil = 0, Clay = 1, Rock = 2;
        private const int N = 32, H = 28;
        private const float Cell = 0.5f;
        private readonly List<IDisposable> _made = new List<IDisposable>();

        [TearDown]
        public void TearDown()
        {
            foreach (var d in _made) d.Dispose();
            _made.Clear();
        }

        private static GroundPalette Palette() => new GroundPalette(new[]
        {
            new GroundMaterial { Name = "Soil", Hardness = 1, Color = Color.yellow, Granular = true, ReposeAngle = 34f, CohesionHeight = 0 },
            new GroundMaterial { Name = "Clay", Hardness = 2, Color = Color.red, Granular = true, ReposeAngle = 50f, CohesionHeight = 3 },
            new GroundMaterial { Name = "Rock", Hardness = 3, Color = Color.gray, ReposeAngle = 45f },
            GroundMaterial.Bedrock(Color.black),
        });

        private LiveGround Empty(int sx = N, int sy = H, int sz = N, int grains = 8192)
        {
            var grid = new VoxelGrid(sx, sy, sz, Cell);
            var ground = new LiveGround(grid, Palette(), grains);
            _made.Add(ground);
            _made.Add(grid);
            return ground;
        }

        private static void Fill(VoxelGrid g, int x0, int x1, int y0, int y1, int z0, int z1, byte material)
        {
            for (var y = y0; y <= y1; y++)
            for (var z = z0; z <= z1; z++)
            for (var x = x0; x <= x1; x++)
            {
                var i = g.Index(x, y, z);
                g.Density[i] = 255;
                g.Material[i] = material;
            }
        }

        private static readonly Vector3Int Lo = Vector3Int.zero;
        private static Vector3Int Hi(VoxelGrid g) => new Vector3Int(g.SizeX - 1, g.SizeY - 1, g.SizeZ - 1);

        /// <summary>Three grounds that have moved a lot before they came to rest — or are about to.</summary>
        private LiveGround Terrain(string which)
        {
            var ground = Empty();
            var g = ground.Grid;
            Fill(g, 0, N - 1, 0, 2, 0, N - 1, Rock);
            switch (which)
            {
                case "heap": // a tall block of loose soil on a rock floor: it runs out into a heap
                    Fill(g, 12, 18, 3, 16, 12, 18, Soil);
                    ground.Soil.ActivateRegion(Lo, Hi(g));
                    break;
                case "bank": // soil over clay, with a deep trench cut into it: the banks come down
                    Fill(g, 0, N - 1, 3, 10, 0, N - 1, Clay);
                    Fill(g, 0, N - 1, 11, 14, 0, N - 1, Soil);
                    for (var y = 4; y <= 14; y++)
                    for (var z = 4; z < N - 4; z++)
                    for (var x = 13; x <= 17; x++)
                        g.Density[g.Index(x, y, z)] = 0;
                    ground.Soil.ActivateRegion(Lo, Hi(g));
                    break;
                case "crater": // layered ground, blasted twice with clumps
                    Fill(g, 0, N - 1, 3, 9, 0, N - 1, Clay);
                    Fill(g, 0, N - 1, 10, 13, 0, N - 1, Soil);
                    ground.Grains.Clumps = ClumpSettings.Natural;
                    ground.Blast(new Vector3(7f, 6.2f, 8f), 2f, 3);
                    ground.Blast(new Vector3(10f, 5.6f, 9f), 1.6f, 3);
                    break;
                case "edge": // a heap in the very corner of the field
                    Fill(g, 2, 7, 3, 15, 2, 7, Soil);
                    ground.Soil.ActivateRegion(Lo, Hi(g));
                    break;
                default: throw new ArgumentException(which);
            }

            return ground;
        }

        private static float Settle(LiveGround ground, float limit = 180f)
        {
            var t = 0f;
            for (; t < limit && ground.Moving; t += 1f / 30f) ground.Step(1f / 30f);
            Assert.IsFalse(ground.Moving, $"the ground came to rest (soil awake {ground.Soil.ActiveCount}, grains {ground.Grains.Count})");
            return t;
        }

        /// <summary>
        /// All the ground there was: in the grid, in the grains, and what slid out over the field's edge (the edge strip
        /// is never simulated: ground sliding into it leaves the field — a rule of the field, not a loss).
        /// </summary>
        private static long Accounted(LiveGround ground, long spilledBefore = 0) => Mass(ground) + ground.Soil.SpilledUnits + spilledBefore;

        /// <summary>All the ground there is: in the grid and in the grains.</summary>
        private static long Mass(LiveGround ground)
        {
            long sum = 0;
            var d = ground.Grid.Density;
            for (var i = 0; i < d.Length; i++) sum += d[i];
            var grains = ground.Grains;
            for (var i = 0; i < grains.Count; i++)
                if (grains.Particles[i].Dead == 0 && (grains.Particles[i].Kind == GranularSolver.Mass || grains.Particles[i].Kind == GranularSolver.Settle))
                    sum += grains.Particles[i].Units;
            return sum;
        }

        private LiveGround Twin(LiveGround ground, byte[] state)
        {
            var twin = Empty(ground.Grid.SizeX, ground.Grid.SizeY, ground.Grid.SizeZ, ground.Grains.Capacity);
            twin.Grains.Clumps = ground.Grains.Clumps;
            Assert.IsTrue(twin.Restore(state), "the state is taken");
            return twin;
        }

        // ------------------------------------------------------------------ rest stays rest

        [TestCase("heap")]
        [TestCase("bank")]
        [TestCase("crater")]
        [TestCase("edge")]
        public void GroundSavedAtRest_IsAtRest_WhenItIsRestored(string terrain)
        {
            var ground = Terrain(terrain);
            Settle(ground);
            Assert.Greater(ground.MovedCells, 500, "(a ground that has moved a lot)");
            var state = ground.Capture();
            var twin = Twin(ground, state);
            Same(ground.Grid.Density, twin.Grid.Density);
            Assert.IsFalse(twin.Moving, "nothing is awake after restoring");
            twin.MovedCells = twin.EmittedUnits = 0;
            for (var t = 0f; t < 60f; t += 1f / 30f) twin.Step(1f / 30f);
            Assert.AreEqual(0, twin.MovedCells, "not a cell moved in a minute");
            Assert.AreEqual(0, twin.EmittedUnits, "and no ground left the grid as grains");
            Same(ground.Grid.Density, twin.Grid.Density, "the ground is what was saved");
            // …and it is truly at rest, not merely asleep: every cell woken again, nothing moves.
            twin.Soil.ActivateRegion(Lo, Hi(twin.Grid));
            for (var t = 0f; t < 20f; t += 1f / 30f) twin.Step(1f / 30f);
            Assert.AreEqual(0, twin.MovedCells, "with every cell woken again, still not a cell moved");
            Assert.AreEqual(0, twin.EmittedUnits);
        }

        [Test]
        public void TheSameState_IsTheSameBytes_HoweverOftenItIsRestored()
        {
            var ground = Terrain("bank");
            for (var t = 0f; t < 1.2f; t += 1f / 30f) ground.Step(1f / 30f);
            Assert.IsTrue(ground.Moving);
            var state = ground.Capture();
            Same(state, ground.Capture(), "taking the state does not change it");
            var twin = Twin(ground, state);
            Same(state, twin.Capture(), "what was restored saves as the very same bytes");
            Assert.IsTrue(twin.Restore(state));
            Assert.IsTrue(twin.Restore(state));
            Same(state, twin.Capture(), "and again after being restored twice more");
        }

        // ------------------------------------------------------------------ what was moving goes on

        [TestCase("heap", 0.4f)]
        [TestCase("bank", 1.0f)]
        [TestCase("crater", 0.5f)]
        public void GroundSavedWhileItMoves_GoesOn_AndNoGroundIsLostOrMade(string terrain, float savedAt)
        {
            var ground = Terrain(terrain);
            var all = Mass(ground);
            for (var t = 0f; t < savedAt; t += 1f / 30f) ground.Step(1f / 30f);
            Assert.Greater(ground.Grains.Count, 50, "grains are in the air at the moment of saving");
            Assert.Greater(ground.Soil.ActiveCount, 0, "and soil is awake");
            Assert.AreEqual(all, Accounted(ground), "(grid and grains together hold all the ground)");
            var spilledAtSave = ground.Soil.SpilledUnits;
            var state = ground.Capture();
            var twin = Twin(ground, state);
            Assert.AreEqual(ground.Grains.Count, twin.Grains.Count, "every grain is back in the air");
            Assert.AreEqual(ground.Grains.ClumpCount, twin.Grains.ClumpCount, "in the clumps it was in");
            Assert.AreEqual(ground.Soil.ActiveCount, twin.Soil.ActiveCount, "and the same soil is awake");
            Assert.AreEqual(all, Accounted(twin, spilledAtSave));
            // A second later both have gone on: the restored one did not stop, and did not start anew.
            var movedBefore = twin.MovedCells;
            for (var t = 0f; t < 1f; t += 1f / 30f)
            {
                ground.Step(1f / 30f);
                twin.Step(1f / 30f);
            }

            Assert.IsTrue(twin.Moving || twin.MovedCells > movedBefore, "the restored ground went on moving");
            Settle(ground);
            Settle(twin);
            Assert.AreEqual(all, Accounted(ground), "the ground that went on without a save");
            Assert.AreEqual(all, Accounted(twin, spilledAtSave), "the ground that was saved and restored: all of it is there, to the unit");
        }

        [Test]
        public void ACrackThatWasWaiting_GivesWayWhenItWould_NotLater()
        {
            // A clay ledge over a gap: it cracks, waits (longer for clay), then gives way. Soil only: bit for bit the same.
            byte[] Ledge(VoxelGrid g)
            {
                Fill(g, 0, N - 1, 0, 2, 0, N - 1, Rock);
                Fill(g, 0, N - 1, 3, 8, 0, N - 1, Clay);
                for (var y = 3; y <= 6; y++)
                for (var z = 10; z <= 20; z++)
                for (var x = 14; x <= 20; x++)
                    g.Density[g.Index(x, y, z)] = 0; // a hollow under a clay roof two cells thick: the roof hangs over air
                return (byte[])g.Density.Clone();
            }

            var a = Empty();
            var b = Empty();
            Ledge(a.Grid);
            var untouched = Ledge(b.Grid);
            using var simA = new SoilSimulation(a.Grid, Palette());
            simA.ActivateRegion(Lo, Hi(a.Grid));
            var t = 0f;
            for (var k = 0; k < 5; k++, t += 0.05f) simA.Step(t); // 0.25 s: cracked, still waiting
            Same(untouched, a.Grid.Density, "nothing has given way yet at the moment of saving");
            Assert.Greater(simA.ActiveCount, 0);
            var state = simA.Capture(t);
            using var simB = new SoilSimulation(b.Grid, Palette());
            // Another clock after the load: a crack that had 0.3 s to wait still has 0.3 s to wait.
            const float shift = 64f;
            Assert.IsTrue(simB.Restore(state, t + shift));
            int firstA = -1, firstB = -1;
            for (var k = 0; k < 200; k++, t += 0.05f)
            {
                simA.Step(t);
                simB.Step(t + shift);
                if (firstA < 0 && simA.Changed.Length > 0) firstA = k;
                if (firstB < 0 && simB.Changed.Length > 0) firstB = k;
                if (simA.ActiveCount == 0 && simB.ActiveCount == 0) break;
            }

            Assert.GreaterOrEqual(firstA, 0, "the ledge gave way");
            Assert.AreEqual(firstA, firstB, "the restored ledge gave way on the same tick: its wait was not started anew");
            Assert.Less(firstA, 12, "(within the wait it had left, well before a new wait would have ended)");
            Same(a.Grid.Density, b.Grid.Density, "and both came to rest as the same ground");
        }

        [Test]
        public void MoreGroundAwakeThanOneTickCanJudge_IsAllKept()
        {
            // A big rough field woken all at once: more cells than a tick takes. Saved after the first tick, with the
            // rest still queued. Soil only (no grains), so the two runs must agree bit for bit.
            byte[] Rough(VoxelGrid g)
            {
                for (var z = 0; z < g.SizeZ; z++)
                for (var x = 0; x < g.SizeX; x++)
                {
                    var top = 6 + (int)(Mathf.PerlinNoise(x * 0.31f, z * 0.27f) * 9f) + ((x * 7 + z * 13) % 5 == 0 ? 6 : 0);
                    Fill(g, x, x, 0, 1, z, z, Rock);
                    Fill(g, x, x, 2, top, z, z, (x + z) % 9 < 5 ? Soil : Clay);
                }

                return g.Density;
            }

            var a = Empty(72, 24, 72);
            var b = Empty(72, 24, 72);
            Rough(a.Grid);
            using var simA = new SoilSimulation(a.Grid, Palette());
            simA.ActivateRegion(Lo, Hi(a.Grid));
            Assert.Greater(simA.ActiveCount, SoilSimulation.MaxCellsPerTick, "(more awake than one tick judges)");
            simA.Step(0f);
            Assert.Greater(simA.ActiveCount, 1000, "cells are still queued after the first tick");
            var state = simA.Capture(0.05f);
            Buffer.BlockCopy(a.Grid.Density, 0, b.Grid.Density, 0, a.Grid.Length);
            Buffer.BlockCopy(a.Grid.Material, 0, b.Grid.Material, 0, a.Grid.Length);
            Buffer.BlockCopy(a.Grid.Loose, 0, b.Grid.Loose, 0, a.Grid.Length);
            using var simB = new SoilSimulation(b.Grid, Palette());
            Assert.IsTrue(simB.Restore(state, 0.05f));
            Assert.AreEqual(simA.ActiveCount, simB.ActiveCount);
            var ticks = 0;
            for (var t = 0.05f; ticks < 4000 && (simA.ActiveCount > 0 || simB.ActiveCount > 0); t += 0.05f, ticks++)
            {
                simA.Step(t);
                simB.Step(t);
                Assert.AreEqual(simA.Changed.Length, simB.Changed.Length, $"tick {ticks}: the same number of cells moved");
            }

            Assert.AreEqual(0, simA.ActiveCount, "it came to rest");
            Same(a.Grid.Density, b.Grid.Density, "the restored run ended as the very same ground");
            Same(a.Grid.Loose, b.Grid.Loose);
        }

        // ------------------------------------------------------------------ what is not a state

        [Test]
        public void BytesThatAreNotAState_AreRefused_AndTheGroundIsLeftAsItWas()
        {
            var source = Terrain("crater");
            for (var t = 0f; t < 0.5f; t += 1f / 30f) source.Step(1f / 30f);
            var good = source.Capture();
            var ground = Terrain("heap");
            for (var t = 0f; t < 0.4f; t += 1f / 30f) ground.Step(1f / 30f);
            var own = ground.Capture();
            var cells = ground.Grid.Length;
            var soilAt = 28 + 5 * cells; // where the soil's part starts (after the header and the five arrays)
            var soilLength = BitConverter.ToInt32(good, soilAt);
            var grainsAt = soilAt + 4 + soilLength;

            byte[] Broken(Action<byte[]> how, int length = -1)
            {
                var bytes = (byte[])good.Clone();
                if (length >= 0) Array.Resize(ref bytes, length);
                how?.Invoke(bytes);
                return bytes;
            }

            var random = new System.Random(7);
            var noise = new byte[good.Length];
            random.NextBytes(noise);
            var cases = new (string what, byte[] bytes)[]
            {
                ("nothing", null),
                ("no bytes", new byte[0]),
                ("noise", noise),
                ("cut short in the header", Broken(null, 9)),
                ("cut short in the grid", Broken(null, 28 + cells * 2 + 100)),
                ("cut short in the soil", Broken(null, soilAt + 20)),
                ("cut short in the grains", Broken(null, good.Length - 33)),
                ("another kind of data", Broken(b => b[1] ^= 0x55)),
                ("a grid of another size", Broken(b => BitConverter.GetBytes(N + 1).CopyTo(b, 4))),
                ("a soil part that is not one", Broken(b => b[soilAt + 4] ^= 0xFF)),
                ("a soil part of a negative length", Broken(b => BitConverter.GetBytes(-1).CopyTo(b, soilAt))),
                ("a cell awake that is not in the grid", Broken(b => BitConverter.GetBytes(int.MaxValue).CopyTo(b, soilAt + 4 + 28))),
                ("a grains part that is not one", Broken(b => b[grainsAt + 4] ^= 0xFF)),
                ("more grains than there is room for", Broken(b => BitConverter.GetBytes(1 << 28).CopyTo(b, grainsAt + 4 + 8))),
            };
            foreach (var (what, bytes) in cases)
            {
                Assert.IsFalse(ground.Restore(bytes), what + " is refused");
                Same(own, ground.Capture(), what + ": grid, soil and grains are as they were");
            }

            // A ground of another size refuses a good state too.
            var other = Empty(N, H + 4, N);
            var before = other.Capture();
            Assert.IsFalse(other.Restore(good));
            Same(before, other.Capture());
            // After all the refusals the ground still runs, and still takes a good state.
            Assert.DoesNotThrow(() => ground.Step(1f / 30f));
            Assert.IsTrue(ground.Restore(good));
            Same(good, ground.Capture());
        }

        [Test]
        public void AGroundWithFewerGrainsThanWereSaved_RefusesTheState_Whole()
        {
            var source = Terrain("crater");
            for (var t = 0f; t < 0.3f; t += 1f / 30f) source.Step(1f / 30f);
            Assert.Greater(source.Grains.Count, 600);
            var good = source.Capture();
            var small = Empty(N, H, N, 512);
            Fill(small.Grid, 0, N - 1, 0, 5, 0, N - 1, Soil);
            var own = small.Capture();
            Assert.IsFalse(small.Restore(good), "there is no room for the saved grains");
            Same(own, small.Capture(), "so nothing of the state is taken — not the grid either");
        }

        // ------------------------------------------------------------------ the way it was done before

        /// <summary>What a host did before the ground could be saved whole: every grain landed in the grid at once.</summary>
        private static void Flush(LiveGround ground)
        {
            ground.Grains.AbsorbAll();
            var touched = new List<int>();
            var deposits = ground.Grains.Deposits;
            for (var k = 0; k < deposits.Length; k++)
            {
                touched.Clear();
                VoxelEditor.Deposit(ground.Grid, ground.Palette.Granular, deposits[k].Cell, deposits[k].Material, deposits[k].Units, touched);
                foreach (var i in touched) ground.Soil.Activate(i);
            }
        }

        [TestCase("heap", 0.4f)]
        [TestCase("bank", 1.0f)]
        [TestCase("crater", 0.5f)]
        public void TheOldWayOfSaving_StillWorks_ButTheGroundHasToSettleAgain(string terrain, float savedAt)
        {
            var ground = Terrain(terrain);
            var all = Mass(ground);
            for (var t = 0f; t < savedAt; t += 1f / 30f) ground.Step(1f / 30f);
            Flush(ground);
            Assert.AreEqual(0, ground.Grains.Count, "every grain was landed in the grid");
            Assert.AreEqual(all, Accounted(ground), "with all its ground");
            var spilledAtSave = ground.Soil.SpilledUnits;
            // The grid alone is kept; a new soil over it, with every cell woken.
            var twin = Empty();
            Buffer.BlockCopy(ground.Grid.Density, 0, twin.Grid.Density, 0, ground.Grid.Length);
            Buffer.BlockCopy(ground.Grid.Material, 0, twin.Grid.Material, 0, ground.Grid.Length);
            Buffer.BlockCopy(ground.Grid.Loose, 0, twin.Grid.Loose, 0, ground.Grid.Length);
            twin.Soil.ActivateRegion(Lo, Hi(twin.Grid));
            Settle(twin);
            Assert.Greater(twin.MovedCells, 0, "the ground had to settle again after the load");
            Assert.AreEqual(all, Accounted(twin, spilledAtSave), "and it is all there");
        }

        // ------------------------------------------------------------------ ground nothing has ever touched

        /// <summary>Layered ground with a buried hollow full of liquid under a clay roof: nothing has ever moved here.</summary>
        private LiveGround Hollow(out int top)
        {
            var ground = Empty();
            var g = ground.Grid;
            Fill(g, 0, N - 1, 0, 2, 0, N - 1, Rock);
            Fill(g, 0, N - 1, 3, 13, 0, N - 1, Clay);
            Fill(g, 0, N - 1, 14, 16, 0, N - 1, Soil);
            for (var y = 5; y <= 9; y++)
            for (var z = 12; z <= 19; z++)
            for (var x = 12; x <= 19; x++)
            {
                var i = g.Index(x, y, z);
                g.Density[i] = 0;
                g.LiquidType[i] = 1;
                g.LiquidAmount[i] = 255;
            }

            top = g.Index(15, 16, 15); // the surface over the middle of the hollow
            return ground;
        }

        [Test]
        public void GroundNothingHasTouched_Holds_WhenTheStateIsRestored_OrOnlyTheDisturbedIsWoken()
        {
            var ground = Hollow(out var roof);
            // Something happens elsewhere, far from the hollow, and settles.
            ground.Dig(new Vector3(3f, 8f, 3f), 1.2f, 3);
            Settle(ground);
            Assert.AreEqual(255, ground.Grid.Density[roof], "the ground over the hollow is untouched");
            var state = ground.Capture();

            var restored = Twin(ground, state);
            for (var t = 0f; t < 60f; t += 1f / 30f) restored.Step(1f / 30f);
            Assert.AreEqual(0, restored.MovedCells, "restored whole: not a cell moves");
            Assert.AreEqual(255, restored.Grid.Density[roof]);

            // A host with a saved grid and no saved state wakes what was disturbed, and only that.
            var disturbed = Twin(ground, state);
            var woken = disturbed.Soil.ActivateDisturbed(Lo, Hi(disturbed.Grid));
            for (var t = 0f; t < 60f; t += 1f / 30f) disturbed.Step(1f / 30f);
            Assert.AreEqual(0, disturbed.MovedCells, $"only the disturbed ground woken ({woken} loose cells): not a cell moves");
            Assert.AreEqual(255, disturbed.Grid.Density[roof], "and the roof holds");
        }

        [Test]
        public void GroundNothingHasTouched_ComesDown_WhenEveryCellIsWoken()
        {
            // This is the rule of the ground, written down: ground over a gap falls once it is judged — cohesion only
            // makes it wait. A buried roof holds because nothing has judged it. Waking every cell after a load judges it.
            var ground = Hollow(out var roof);
            ground.Soil.ActivateRegion(Lo, Hi(ground.Grid));
            Settle(ground);
            Assert.Greater(ground.MovedCells, 100, "the roof of the hollow came down");
            // …into the hollow: the ground over it has filled much of it.
            long fill = 0;
            var g = ground.Grid;
            for (var y = 5; y <= 9; y++)
            for (var z = 12; z <= 19; z++)
            for (var x = 12; x <= 19; x++)
                fill += g.Density[g.Index(x, y, z)];
            Assert.Greater(fill, 5L * 8 * 8 * 255 / 3, "the hollow is filled with what came down into it");
        }

        // ------------------------------------------------------------------ the protected disc

        [Test]
        public void TheProtectedDisc_IsStillProtected_AfterRestore()
        {
            var ground = Empty();
            var g = ground.Grid;
            Fill(g, 0, N - 1, 0, 2, 0, N - 1, Rock);
            Fill(g, 14, 17, 3, 14, 14, 17, Soil); // a pillar of loose soil that would run out at once…
            ground.Soil.ProtectCenter = new Vector2(15.5f, 15.5f);
            ground.Soil.ProtectRadius = 5f; // …but stands in the protected disc
            ground.Soil.ActivateRegion(Lo, Hi(g));
            for (var t = 0f; t < 5f; t += 1f / 30f) ground.Step(1f / 30f);
            Assert.AreEqual(0, ground.MovedCells, "(the pillar stands while it is protected)");
            var twin = Empty();
            twin.Soil.ProtectCenter = ground.Soil.ProtectCenter;
            twin.Soil.ProtectRadius = ground.Soil.ProtectRadius;
            Assert.IsTrue(twin.Restore(ground.Capture()));
            twin.Soil.ActivateRegion(Lo, Hi(g));
            for (var t = 0f; t < 5f; t += 1f / 30f) twin.Step(1f / 30f);
            Assert.AreEqual(0, twin.MovedCells, "the pillar still stands after restore: the disc is still protected");
            Assert.AreEqual(255, twin.Grid.Density[g.Index(15, 14, 15)]);
        }
    }
}
