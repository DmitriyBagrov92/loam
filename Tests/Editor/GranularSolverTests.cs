using System.Collections.Generic;
using NUnit.Framework;
using Unity.Mathematics;
using UnityEngine;
using Loam;

namespace Loam.Tests
{
    /// <summary>Hybrid soil: grains in motion (GranularSolver) against the voxel grid, handed back as voxels at rest.</summary>
    public class GranularSolverTests
    {
        private const byte Soil = 0, Rock = 2;
        private const float Dt = 1f / 60f;
        private const float FloorTop = 1.25f; // rock cells y = 0..2 full → surface at 2.5 voxels
        private VoxelGrid _g;
        private GroundPalette _palette;
        private GranularSolver _solver;
        private readonly List<int> _touched = new List<int>();

        [SetUp]
        public void SetUp()
        {
            _palette = new GroundPalette(new[]
            {
                new GroundMaterial { Name = "Soil", Hardness = 1, Color = Color.yellow, Granular = true, ReposeAngle = 34f, CohesionHeight = 0 },
                new GroundMaterial { Name = "Clay", Hardness = 2, Color = Color.red, Granular = true, ReposeAngle = 50f, CohesionHeight = 3 },
                new GroundMaterial { Name = "Rock", Hardness = 3, Color = Color.gray, Granular = false, ReposeAngle = 38f, CohesionHeight = 0 },
                GroundMaterial.Bedrock(Color.black),
            });
            _g = new VoxelGrid(32, 24, 32, 0.5f);
            for (var y = 0; y <= 2; y++)
            for (var z = 0; z < 32; z++)
            for (var x = 0; x < 32; x++)
            {
                var i = _g.Index(x, y, z);
                _g.Density[i] = 255;
                _g.Material[i] = Rock;
            }

            _solver = new GranularSolver(_g, _palette, 8192);
        }

        [TearDown]
        public void TearDown()
        {
            _solver.Dispose();
            _g.Dispose();
        }

        private long GridMass()
        {
            long m = 0;
            foreach (var d in _g.Density) m += d;
            return m;
        }

        private void Step()
        {
            _solver.Step(Dt, float3.zero, false);
            ApplyDeposits();
        }

        private void ApplyDeposits()
        {
            var deposits = _solver.Deposits;
            for (var k = 0; k < deposits.Length; k++)
            {
                var d = deposits[k];
                Assert.AreEqual(0, VoxelEditor.Deposit(_g, _palette.Granular, d.Cell, d.Material, d.Units, _touched));
            }

            deposits.Clear();
        }

        private long FlyingUnits()
        {
            long u = 0;
            var p = _solver.Particles;
            for (var i = 0; i < _solver.Count; i++)
            {
                u += p[i].Units; // (a settling grain hands its ground over little by little)
            }

            return u;
        }

        private string Describe()
        {
            var p = _solver.Particles;
            int asleep = 0, contact = 0;
            float minY = 99, maxY = -99, maxV = 0, rest = 0;
            for (var i = 0; i < _solver.Count; i++)
            {
                var q = p[i];
                if ((q.Flags & GranularSolver.FlagAsleep) != 0) asleep++;
                if ((q.Flags & GranularSolver.FlagContact) != 0) contact++;
                minY = Mathf.Min(minY, q.Position.y);
                maxY = Mathf.Max(maxY, q.Position.y);
                maxV = Mathf.Max(maxV, math.length(q.Velocity));
                rest += q.Rest;
            }

            return $"count {_solver.Count} asleep {asleep} contact {contact} y {minY:F2}..{maxY:F2} maxV {maxV:F2} avgRest {rest / Mathf.Max(1, _solver.Count):F2}";
        }

        [Test]
        public void Grains_ConserveMass_AndAreAbsorbedWithinEightSeconds()
        {
            // 30 cells of soil (3.75 m³) in one heap. It goes into the ground from the bottom up — each clod after the one
            // under it (0.3.5; before, all at once, the heap's top layers sank into a heap that was already ground) — so the
            // last of it goes ~6.6 s after it was poured.
            var start = GridMass();
            const int units = 30 * 255;
            var left = _solver.EmitVolume(new Vector3(8f, 4f, 8f), new Vector3(0.75f, 0.75f, 0.75f), Vector3.zero, 0.3f, Soil, units, 0, 0);
            Assert.AreEqual(0, left);
            Assert.Greater(_solver.Count, 500, "a standard grain carries ~8 units");
            var t = 0f;
            for (; t < 8f && _solver.Count > 0; t += Dt)
            {
                Step();
                Assert.AreEqual(start + units, GridMass() + FlyingUnits(), $"mass at t={t:F2}");
            }

            Assert.AreEqual(0, _solver.Count, "all grains absorbed within 8 s: " + Describe());
            Assert.AreEqual(start + units, GridMass());
        }

        [Test]
        public void Grains_NeverRestInsideTheGround()
        {
            _solver.EmitVolume(new Vector3(8f, 6f, 8f), new Vector3(1f, 1f, 1f), Vector3.down * 3f, 1f, Soil, 20 * 255, 0, 0);
            var deepest = float.MaxValue;
            for (var t = 0f; t < 1.5f; t += Dt)
            {
                _solver.Step(Dt, float3.zero, false);
                _solver.Deposits.Clear(); // keep the floor flat: only the grains' contact with the rock is tested
                var p = _solver.Particles;
                for (var i = 0; i < _solver.Count; i++) deepest = Mathf.Min(deepest, p[i].Position.y - p[i].Radius);
            }

            Assert.Greater(deepest, FloorTop - 0.06f, "a grain sank into the rock floor");
        }

        [Test]
        public void FastGrain_DoesNotTunnelThroughAOneVoxelWall()
        {
            // Wall one voxel thick at x = 12 (world 6 m), y 3..12.
            for (var y = 3; y <= 12; y++)
            for (var z = 0; z < 32; z++)
            {
                var i = _g.Index(12, y, z);
                _g.Density[i] = 255;
                _g.Material[i] = Rock;
            }

            _solver.Add(new Vector3(3f, 3.5f, 8f), new Vector3(30f, 2f, 0f), Soil, GranularSolver.Mass, 0.08f, 10f, 8);
            var maxX = 0f;
            for (var t = 0f; t < 0.6f; t += Dt)
            {
                _solver.Step(Dt, float3.zero, false);
                _solver.Deposits.Clear();
                if (_solver.Count > 0) maxX = Mathf.Max(maxX, _solver.Particles[0].Position.x);
            }

            Assert.Less(maxX, 6f - 0.25f + 0.02f, "the wall's surface is at 5.75 m (half a voxel before the cell centre)");
        }

        [Test]
        public void PouredSoil_PilesUpNearItsAngleOfRepose()
        {
            const int total = 40 * 255;
            var poured = 0;
            var center = new Vector3(8f, 0f, 8f);
            // As in the game: the soil simulation runs beside the grains (cell by cell here, 20 times a second) and lets the
            // ground the grains go into slide to its angle of repose. (Grains that lie are lifted out of ground growing
            // under them gently, not at once — they would hop — so ground goes into the grid where it lies, and the soil
            // simulation, not the grains, gives the heap its slope.)
            using var soil = new SoilSimulation(_g, _palette);
            var soilClock = 0f;
            var t = 0f;
            for (; t < 30f && (poured < total || _solver.Count > 0 || soil.ActiveCount > 0); t += Dt)
            {
                if (poured < total)
                {
                    // A narrow stream from 1.8 m above the floor (like dumping from the hopper).
                    var u = Mathf.Min(48, total - poured);
                    poured += u - _solver.EmitVolume(center + Vector3.up * (FloorTop + 1.8f), Vector3.one * 0.08f, Vector3.down * 0.5f, 0.15f, Soil, u, 0, 0);
                }

                _solver.Step(Dt, float3.zero, false);
                var deposits = _solver.Deposits;
                for (var k = 0; k < deposits.Length; k++)
                {
                    _touched.Clear();
                    Assert.AreEqual(0, VoxelEditor.Deposit(_g, _palette.Granular, deposits[k].Cell, deposits[k].Material, deposits[k].Units, _touched));
                    foreach (var i in _touched) soil.Activate(i);
                }

                deposits.Clear();
                soilClock += Dt;
                if (soilClock < 0.05f) continue;
                soilClock -= 0.05f;
                soil.Step(t);
                _solver.WakeCells(soil.Changed);
            }

            Assert.AreEqual(0, _solver.Count, "pile absorbed");
            Assert.AreEqual(0, soil.ActiveCount, "and settled");
            // Column heights of the absorbed pile (voxels of soil above the floor).
            var cx = Mathf.RoundToInt(center.x / 0.5f);
            var cz = Mathf.RoundToInt(center.z / 0.5f);
            float Height(int x, int z)
            {
                var h = 0f;
                for (var y = 3; y < _g.SizeY; y++) h += _g.Density[_g.Index(x, y, z)] / 255f;
                return h * 0.5f;
            }

            var peak = Height(cx, cz);
            var radius = 0f;
            for (var r = 1; r < 14; r++)
            {
                var ring = (Height(cx + r, cz) + Height(cx - r, cz) + Height(cx, cz + r) + Height(cx, cz - r)) / 4f;
                if (ring < 0.06f)
                {
                    radius = r * 0.5f;
                    break;
                }
            }

            var angle = Mathf.Atan2(peak, radius) * Mathf.Rad2Deg;
            Debug.Log($"[GranularSolverTests] pile peak {peak:F2} m, radius {radius:F2} m, slope {angle:F1}°");
            Assert.Greater(peak, 0.6f, "a cone, not a puddle");
            // Topsoil's angle of repose is 34°; in 0.5 m cells, measured from the peak to where the cone ends, it reads
            // somewhat steeper or flatter.
            Assert.That(angle, Is.InRange(22f, 50f), "a heap near topsoil's angle of repose, not a puddle or a tower");
        }

        [Test]
        public void WakeBox_DropsSleepingGrainsIntoANewHole()
        {
            _solver.AbsorbDelay = new Vector2(30f, 30f); // keep them as grains for this test
            _solver.EmitVolume(new Vector3(8f, 2f, 8f), new Vector3(0.4f, 0.2f, 0.4f), Vector3.zero, 0f, Soil, 4 * 255, 0, 0);
            for (var t = 0f; t < 2f; t += Dt) Step();
            var asleep = 0;
            for (var i = 0; i < _solver.Count; i++) asleep += (_solver.Particles[i].Flags & GranularSolver.FlagAsleep) != 0 ? 1 : 0;
            Assert.Greater(asleep, _solver.Count / 2, "grains at rest fall asleep");

            // Dig the floor out under them (2 voxels deep) and wake the box.
            for (var y = 1; y <= 2; y++)
            for (var z = 12; z <= 20; z++)
            for (var x = 12; x <= 20; x++) _g.Density[_g.Index(x, y, z)] = 0;
            _solver.WakeBox(new Vector3(6f, 0f, 6f), new Vector3(10f, 3f, 10f));
            for (var t = 0f; t < 1.5f; t += Dt) Step();
            var lowest = float.MaxValue;
            for (var i = 0; i < _solver.Count; i++) lowest = Mathf.Min(lowest, _solver.Particles[i].Position.y);
            Assert.Less(lowest, 0.9f, "grains fell into the hole");
        }

        /// <summary>
        /// The frame a grain's ground goes back into the grid the grain is still drawn — where it lay, as big as it was —
        /// and then it goes into the ground (see GrainSettlingTests). (It used to vanish on that frame: a heap of clods snapped into ground.)
        /// </summary>
        [TestCase("one handful dropped", 2, 0f)]
        [TestCase("a heap poured", 30, 0f)]
        [TestCase("soil thrown sideways", 12, 3f)]
        public void AbsorbedGrains_StayVisible_ThenGoIntoTheGround(string scene, int voxels, float sideways)
        {
            var start = GridMass();
            var units = voxels * 255;
            Assert.AreEqual(0, _solver.EmitVolume(new Vector3(8f, 3f, 8f), new Vector3(0.5f, 0.4f, 0.5f), Vector3.right * sideways, 0.3f, Soil, units, 60, 0));
            var before = new List<(Vector3 position, float scale)>();
            var stayed = 0;
            for (var t = 0f; t < 9f && _solver.Count > 0; t += Dt)
            {
                before.Clear();
                for (var i = 0; i < _solver.Count; i++)
                {
                    if (_solver.Particles[i].Kind == GranularSolver.Mass) before.Add((_solver.Instances[i].Position, _solver.Instances[i].Scale));
                }

                _solver.Step(Dt, float3.zero, false);
                ApplyDeposits();
                Assert.AreEqual(start + units, GridMass() + FlyingUnits(), $"{scene}: mass at t={t:F2}");

                for (var i = 0; i < _solver.Count; i++)
                {
                    var p = _solver.Particles[i];
                    if (p.Kind != GranularSolver.Settle) continue;
                    var inst = _solver.Instances[i];
                    if (p.Age < Dt * 0.5f && (p.Flags & GranularSolver.FlagLanded) == 0)
                    {
                        // Just handed over: it is drawn where and as big as the grain was a frame ago.
                        var found = false;
                        foreach (var (position, scale) in before)
                        {
                            if (Vector3.Distance(position, inst.Position) > 0.01f || Mathf.Abs(scale - inst.Scale) > scale * 0.06f) continue;
                            found = true;
                            break;
                        }

                        Assert.IsTrue(found, $"{scene}: a settling grain appeared that matches no grain of the frame before");
                        stayed++;
                    }

                    if ((p.Flags & GranularSolver.FlagLanded) != 0 && p.Age > GranularSolver.SettleSeconds * 0.95f)
                        Assert.Greater(inst.Melted, 0.9f, $"{scene}: flat in the ground by the end");
                }
            }

            Assert.Greater(stayed, 3, $"{scene}: grains went back into the ground, and stayed to be seen going");
            Assert.AreEqual(0, _solver.Count, $"{scene}: all gone in the end: " + Describe());
            Assert.AreEqual(start + units, GridMass());
        }

        [Test]
        public void GrainsTakenByAScoop_OrFlushedForASave_LeaveNothingBehind()
        {
            _solver.EmitVolume(new Vector3(8f, 3f, 8f), new Vector3(0.5f, 0.4f, 0.5f), Vector3.zero, 0.3f, Soil, 10 * 255, 0, 0);
            for (var t = 0f; t < 0.8f; t += Dt) Step();
            var scoop = new float3(8f, FloorTop, 8f);
            _solver.AbsorbWithin(scoop, 0.6f);
            ApplyDeposits();
            _solver.Step(Dt, float3.zero, false);
            ApplyDeposits();
            // (Those it left beside it may go into the ground the scooped ones gave back: it grew into them where they lay.)
            for (var i = 0; i < _solver.Count; i++)
                Assert.Greater(math.distance(_solver.Particles[i].Position, scoop), 0.58f, "a scooped grain is gone, not settling");
            _solver.AbsorbAll();
            ApplyDeposits();
            Assert.AreEqual(0, _solver.Count, "a flush leaves no grains at all");
        }
    }
}
