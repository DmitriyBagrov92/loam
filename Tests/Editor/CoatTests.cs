using System.Collections.Generic;
using NUnit.Framework;
using UnityEngine;

namespace Loam.Tests
{
    /// <summary>
    /// Coated grains (<see cref="GranularSolver.Coat"/>, <see cref="GranularSolver.FlagCoated"/>): glue or paint sprayed on
    /// loose ground in motion stays on it — on a lump and on every piece it breaks into, while it goes into the ground, in a
    /// saved state — and the ground it gives back says it is coated, so the host can make it bound. It is drawn: the top
    /// bit of the instance's variant byte, the shape class left as it was.
    /// </summary>
    public class CoatTests
    {
        private const byte Soil = 0;
        private const int N = 32;
        private const float Cell = 0.5f;
        private const float Floor = 7.5f * Cell;
        private const int Units = GranularSolver.UnitsPerGrain;
        private VoxelGrid _g;
        private GroundPalette _palette;
        private GranularSolver _grains;
        private readonly List<int> _touched = new List<int>();
        private readonly List<ParticleDeposit> _given = new List<ParticleDeposit>();

        [SetUp]
        public void SetUp()
        {
            _palette = new GroundPalette(new[]
            {
                new GroundMaterial { Name = "Soil", Hardness = 1, Color = Color.yellow, Granular = true, ReposeAngle = 34f, CohesionHeight = 0 },
                GroundMaterial.Bedrock(Color.black),
            });
            _g = new VoxelGrid(N, N, N, Cell);
            for (var y = 0; y <= 7; y++)
            for (var z = 0; z < N; z++)
            for (var x = 0; x < N; x++)
            {
                var i = _g.Index(x, y, z);
                _g.Density[i] = 255;
                _g.Material[i] = Soil;
            }

            _grains = new GranularSolver(_g, _palette, 4096);
            _given.Clear();
        }

        [TearDown]
        public void TearDown()
        {
            _grains.Dispose();
            _g.Dispose();
        }

        private void Run(float seconds)
        {
            for (var f = 0; f < Mathf.RoundToInt(seconds * 60f); f++)
            {
                _grains.Step(1f / 60f, default, false);
                var deposits = _grains.Deposits;
                for (var k = 0; k < deposits.Length; k++)
                {
                    _given.Add(deposits[k]);
                    _touched.Clear();
                    VoxelEditor.Deposit(_g, _palette.Granular, deposits[k].Cell, deposits[k].Material, deposits[k].Units, _touched);
                }

                while (_grains.Impacts.TryDequeue(out _)) { }
            }
        }

        private static bool Coated(SoilParticle p) => (p.Flags & GranularSolver.FlagCoated) != 0;

        /// <summary>A row of lumps in the air, 0.6 m apart along x, from x = 4.</summary>
        private void Row(int n, int pieces = 4)
        {
            for (var i = 0; i < n; i++) Assert.GreaterOrEqual(_grains.AddLump(new Vector3(4f + i * 0.6f, 9f, 8f), Vector3.zero, Soil, pieces, pieces * Units), 0);
        }

        [TestCase(0.1f, 1)]
        [TestCase(0.5f, 3)]
        [TestCase(1.0f, 3)]
        public void Coat_MarksTheGrainsItTouches_AndNoOthers(float radius, int expected)
        {
            Row(8);
            var spray = _grains.Particles[1].Position;
            var n = _grains.Coat(spray, radius);
            var coated = 0;
            for (var i = 0; i < _grains.Count; i++)
            {
                var p = _grains.Particles[i];
                var touches = Vector3.Distance(p.Position, spray) <= radius + p.Radius;
                Assert.AreEqual(touches, Coated(p), $"grain {i} {(touches ? "touches" : "does not touch")} a {radius} m spray");
                if (Coated(p)) coated++;
            }

            Assert.AreEqual(expected, coated, $"a {radius} m spray on lumps 0.6 m apart");
            Assert.AreEqual(coated, n, "(it says how many it coated)");
            Assert.AreEqual(0, _grains.Coat(spray, radius), "(and coats none twice)");
        }

        [TestCase(1.5f)]
        [TestCase(2.5f)]
        [TestCase(4f)]
        public void ACoatedLump_BreaksIntoCoatedPieces(float height)
        {
            Assert.GreaterOrEqual(_grains.AddLump(new Vector3(8f, Floor + height, 8f), Vector3.down * 3f, Soil, 8, 8 * Units), 0);
            Assert.AreEqual(1, _grains.Coat(_grains.Particles[0].Position, 0.05f));
            for (var f = 0; f < 180 && _grains.Count == 1; f++) Run(1f / 60f);
            Assert.Greater(_grains.Count, 1, $"(the lump broke, dropped from {height} m)");
            for (var i = 0; i < _grains.Count; i++) Assert.IsTrue(Coated(_grains.Particles[i]), $"piece {i} of {_grains.Count} is coated");
        }

        [TestCase(2)]
        [TestCase(5)]
        [TestCase(9)]
        public void CoatedGrains_GiveBackCoatedGround_AndOthersDoNot(int lumps)
        {
            Row(lumps, 2);
            for (var i = 0; i < lumps; i += 2) _grains.Coat(_grains.Particles[i].Position, 0.01f);
            var coatedUnits = 0;
            for (var i = 0; i < _grains.Count; i++)
                if (Coated(_grains.Particles[i])) coatedUnits += _grains.Particles[i].Units;
            Run(40f);
            Assert.AreEqual(0, _grains.Count, "(all of it went into the ground)");
            long coated = 0, plain = 0;
            foreach (var d in _given)
            {
                if (d.Coated) coated += d.Units;
                else plain += d.Units;
                // Every lump started at its own x: what it gives back lands under it.
                var x = d.Cell % N;
                var lump = Mathf.RoundToInt((x * Cell - 4f) / 0.6f);
                if (lump >= 0 && lump < lumps && Mathf.Abs(x * Cell - (4f + lump * 0.6f)) < 0.2f)
                    Assert.AreEqual(lump % 2 == 0, d.Coated, $"ground given back under lump {lump}");
            }

            Assert.AreEqual(coatedUnits, coated, "the coated grains' ground comes back coated, to the unit");
            Assert.AreEqual(lumps * 2 * Units - coatedUnits, plain, "the rest does not");
        }

        [TestCase(1)]
        [TestCase(4)]
        [TestCase(7)]
        public void TheCoat_IsKeptInASavedState(int coatedLumps)
        {
            Row(8);
            for (var i = 0; i < coatedLumps; i++) _grains.Coat(_grains.Particles[i].Position, 0.01f);
            var state = _grains.Capture();
            using var other = new GranularSolver(_g, _palette, 4096);
            Assert.IsTrue(other.Restore(state));
            var coated = 0;
            for (var i = 0; i < other.Count; i++)
                if (Coated(other.Particles[i])) coated++;
            Assert.AreEqual(coatedLumps, coated);
        }

        [Test]
        public void ACoatedGrain_IsDrawnWithTheTopBitOfItsVariant_AndItsShapeUnchanged()
        {
            Row(4);
            _grains.Coat(_grains.Particles[2].Position, 0.01f);
            Run(1f / 60f);
            for (var i = 0; i < _grains.Count; i++)
            {
                var packed = _grains.Instances[i].Packed;
                Assert.AreEqual(Coated(_grains.Particles[i]) ? 1u : 0u, packed >> 31, $"grain {i}: the coated bit");
                Assert.AreEqual(_grains.Particles[i].Variant, (packed >> 24) & 127u, $"grain {i}: its shape class");
            }
        }
    }
}
