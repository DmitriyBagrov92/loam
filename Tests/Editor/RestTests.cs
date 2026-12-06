using System.Collections.Generic;
using NUnit.Framework;
using UnityEngine;

namespace Loam.Tests
{
    /// <summary>
    /// Ground that has come to rest stays at rest. "No cell is awake" must mean "every cell is where the rules leave it":
    /// waking all of it again — as a host does after loading a save — must move nothing. (It used to: a change woke its
    /// neighbours one level up and down, while the rule of sliding looks eight levels down the column beside it, so a
    /// cohesive bank beside ground that had sunk slept on in a place it could not hold.)
    /// </summary>
    public class RestTests
    {
        private const byte Soil = 0, Clay = 1, Rock = 2;
        private const int N = 24;
        private VoxelGrid _g;
        private GroundPalette _palette;
        private SoilSimulation _sim;
        private GranularSolver _grains;
        private readonly List<int> _touched = new List<int>();

        [SetUp]
        public void SetUp()
        {
            _palette = new GroundPalette(new[]
            {
                new GroundMaterial { Name = "Soil", Hardness = 1, Color = Color.yellow, Granular = true, ReposeAngle = 34f, CohesionHeight = 0 },
                new GroundMaterial { Name = "Clay", Hardness = 2, Color = Color.red, Granular = true, ReposeAngle = 50f, CohesionHeight = 3 },
                new GroundMaterial { Name = "Rock", Hardness = 3, Color = Color.gray, ReposeAngle = 45f },
                GroundMaterial.Bedrock(Color.black),
            });
            _g = new VoxelGrid(N, N, N, 0.5f);
            _sim = new SoilSimulation(_g, _palette);
            Fill(0, N - 1, 0, 2, 0, N - 1, Rock); // a rock floor
        }

        [TearDown]
        public void TearDown()
        {
            _grains?.Dispose();
            _grains = null;
            _sim.Dispose();
            _g.Dispose();
        }

        private void Fill(int x0, int x1, int y0, int y1, int z0, int z1, byte material)
        {
            for (var y = y0; y <= y1; y++)
            for (var z = z0; z <= z1; z++)
            for (var x = x0; x <= x1; x++)
            {
                var i = _g.Index(x, y, z);
                _g.Density[i] = 255;
                _g.Material[i] = material;
            }
        }

        private static readonly Vector3Int Lo = Vector3Int.zero, Hi = new Vector3Int(N - 1, N - 1, N - 1);

        /// <summary>One soil tick as a host runs it: grains carry what leaves the grid (when there is a solver), and give it back.</summary>
        private int Tick(float time)
        {
            _sim.ParticleBudget = _grains != null ? Mathf.Max(0, _grains.Free - 512) * 8 : 0;
            _sim.Step(time);
            var moved = _sim.Changed.Length;
            if (_grains == null) return moved;
            var vs = _g.VoxelSize;
            var emits = _sim.Emits;
            for (var k = 0; k < emits.Length; k++)
            {
                var e = emits[k];
                _g.Decompose(e.Cell, out var x, out var y, out var z);
                var centre = new Vector3(x, y, z) * vs;
                var rubble = (byte)(_palette.Granular[e.Material] ? 0 : 2);
                int left;
                if (e.Fall != 0) left = _grains.EmitVolume(centre, Vector3.one * (vs * 0.45f), Vector3.down * 0.4f, 0.35f, e.Material, e.Units, 0, rubble);
                else
                {
                    var share = e.Units / 255f;
                    var dir = (Vector3)e.Direction;
                    left = _grains.EmitVolume(centre + Vector3.up * (vs * (0.5f - share * 0.5f)) + dir * (vs * 0.2f),
                        new Vector3(vs * 0.4f, vs * 0.5f * share + 0.03f, vs * 0.4f), dir * 0.9f + Vector3.down * 0.2f, 0.3f, e.Material, e.Units, 0, rubble);
                }

                if (left > 0) Give(e.Cell, e.Material, left);
            }

            _grains.WakeCells(_sim.Changed);
            for (var f = 0; f < 3; f++)
            {
                _grains.Step(1f / 60f, default, false);
                var deposits = _grains.Deposits;
                for (var k = 0; k < deposits.Length; k++) Give(deposits[k].Cell, deposits[k].Material, deposits[k].Units);
                while (_grains.Impacts.TryDequeue(out _)) { }
            }

            return moved;
        }

        private void Give(int cell, byte material, int units)
        {
            _touched.Clear();
            VoxelEditor.Deposit(_g, _palette.Granular, cell, material, units, _touched);
            foreach (var i in _touched) _sim.Activate(i);
        }

        /// <summary>Runs until nothing is awake and no grain is left. Returns the seconds it took.</summary>
        private float Settle(float limit = 120f)
        {
            var t = 0f;
            for (; t < limit; t += 0.05f)
            {
                Tick(t);
                if (_sim.ActiveCount == 0 && (_grains == null || _grains.Count == 0)) break;
            }

            Assert.AreEqual(0, _sim.ActiveCount, "the soil has come to rest");
            if (_grains != null) Assert.AreEqual(0, _grains.Count, "and every grain has gone back into the ground");
            return t;
        }

        /// <summary>
        /// Wakes every cell again, with a new simulation over the same grid (what a load leaves: the grid, and nothing of
        /// what the simulation knew), and runs ten seconds. Returns how many cells moved.
        /// </summary>
        private int WakeEverythingAgain(out long difference)
        {
            var before = (byte[])_g.Density.Clone();
            _sim.Dispose();
            _sim = new SoilSimulation(_g, _palette);
            _sim.ActivateRegion(Lo, Hi);
            var moved = 0;
            for (var t = 1000f; t < 1010f; t += 0.05f) moved += Tick(t);
            difference = 0;
            for (var i = 0; i < before.Length; i++) difference += Mathf.Abs(before[i] - _g.Density[i]);
            return moved;
        }

        [Test]
        public void ALooseHeapAtRest_StaysAtRest_WhenAllOfItIsWokenAgain()
        {
            Fill(11, 12, 3, 14, 11, 12, Soil); // a tower of soil: it comes down into a heap
            _sim.ActivateRegion(Lo, Hi);
            Settle();
            var moved = WakeEverythingAgain(out var difference);
            Assert.AreEqual(0, moved, $"cells moved after waking a settled heap again (density changed by {difference} units in all)");
        }

        // A bank of clay (it holds a face three cells high) with a column of soil against it that is two cells lower:
        // the bank stands. The soil then slumps away — and the bank's top is left over a drop it cannot hold.
        [TestCase(9, 7)]
        [TestCase(10, 8)]
        [TestCase(8, 6)]
        public void ACohesiveBankBesideGroundThatSank_HasComeDownToo_BeforeTheSoilCallsItRest(int bankTop, int soilTop)
        {
            Fill(0, 8, 3, bankTop, 0, N - 1, Clay);
            Fill(9, 9, 3, soilTop, 0, N - 1, Soil);
            _sim.ActivateRegion(Lo, Hi);
            Settle();
            var moved = WakeEverythingAgain(out var difference);
            Assert.AreEqual(0, moved, $"cells moved after waking it all again: what was called rest was not (density changed by {difference} units in all)");
        }

        [Test]
        public void GroundThatCameDownAsGrainsAndSettled_StaysAtRest_WhenAllOfItIsWokenAgain()
        {
            _grains = new GranularSolver(_g, _palette, 8192);
            // A bank of clay with a soil column against it, and a slab of soil hanging over a gap: it all comes down as grains.
            Fill(2, 8, 3, 9, 2, N - 3, Clay);
            Fill(9, 9, 3, 7, 2, N - 3, Soil);
            Fill(12, 16, 9, 10, 8, 14, Soil);
            _sim.ActivateRegion(Lo, Hi);
            Settle();
            var moved = WakeEverythingAgain(out var difference);
            Assert.AreEqual(0, moved, $"cells moved after waking it all again (density changed by {difference} units in all)");
        }
    }
}
