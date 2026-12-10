using System.Collections.Generic;
using NUnit.Framework;
using Unity.Mathematics;
using UnityEngine;
using Loam;

namespace Loam.Tests
{
    /// <summary>
    /// How grains leave: never in the air. A grain that has given its ground back falls to the ground and goes there;
    /// a sleeping grain comes down when what it lay on is gone; ground is never handed back into thin air; a crumb keeps
    /// its size until it lands.
    /// </summary>
    public class GrainSettlingTests
    {
        private const byte Soil = 0, Rock = 2;
        private const float Dt = 1f / 60f;
        private const float FloorTop = 1.25f; // rock cells y = 0..2 full → surface at 2.5 voxels
        /// <summary>The most air a leaving grain may have under it (m): it lies on the ground, give or take a rough clod.</summary>
        private const float Lying = GranularSolver.AirGap;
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

        /// <summary>Hands the step's ground back to the grid; fails if any of it would appear with nothing under it.</summary>
        private void ApplyDeposits(string scene = null)
        {
            var deposits = _solver.Deposits;
            for (var k = 0; k < deposits.Length; k++)
            {
                var d = deposits[k];
                if (scene != null)
                {
                    _g.Decompose(d.Cell, out var x, out var y, out var z);
                    var onGround = _g.Density[d.Cell] > 0 || y == 0 || _g.Density[_g.Index(x, y - 1, z)] >= VoxelGrid.Iso;
                    Assert.IsTrue(onGround, $"{scene}: ground handed back into the air at cell ({x}, {y}, {z}), {(y - 2.5f) * 0.5f:F2} m above the floor");
                }

                Assert.AreEqual(0, VoxelEditor.Deposit(_g, _palette.Granular, d.Cell, d.Material, d.Units, _touched));
            }

            deposits.Clear();
        }

        private void Step(string scene = null)
        {
            _solver.Step(Dt, float3.zero, false);
            ApplyDeposits(scene);
        }

        /// <summary>Puts a grain where it is told, already asleep (as if it had come to rest there).</summary>
        private int Asleep(Vector3 at, float radius, float absorbAt, int units = GranularSolver.UnitsPerGrain)
        {
            var i = _solver.Add(at, Vector3.zero, Soil, GranularSolver.Mass, radius, 30f, units);
            var p = _solver.Particles[i];
            p.Flags = GranularSolver.FlagAsleep;
            p.AbsorbAt = absorbAt;
            var all = _solver.Particles;
            all[i] = p;
            return i;
        }

        // ---------------------------------------------------------------- a grain on its way out lies on the ground

        [TestCase("a handful dropped", 2, 0.5f, 0.4f, 0f)]
        [TestCase("a heap poured", 40, 0.5f, 0.4f, 0f)]
        [TestCase("a narrow column", 14, 0.12f, 1.4f, 0f)]
        [TestCase("soil thrown sideways", 12, 0.5f, 0.4f, 3f)]
        public void AGrainOnItsWayOut_LiesOnTheGround(string scene, int voxels, float halfWidth, float halfHeight, float sideways)
        {
            var start = GridMass();
            var units = voxels * 255;
            Assert.AreEqual(0, _solver.EmitVolume(new Vector3(8f, 3.4f, 8f), new Vector3(halfWidth, halfHeight, halfWidth), Vector3.right * sideways,
                0.3f, Soil, units, 0, 0));
            float worst = 0f, worstAt = 0f;
            var which = string.Empty;
            int leaving = 0, inAir = 0;
            for (var t = 0f; t < 30f && _solver.Count > 0; t += Dt)
            {
                Step();
                var s = _solver.Leaving();
                leaving += s.Count;
                inAir += s.InAir;
                if (s.MaxGap > worst)
                {
                    worst = s.MaxGap;
                    worstAt = t;
                    for (var i = 0; i < _solver.Count; i++)
                    {
                        if (!_solver.IsLeaving(i) || _solver.GapUnder(i) < worst - 1e-4f) continue;
                        var q = _solver.Particles[i];
                        which = $"kind {q.Kind} flags {q.Flags} age {q.Age:F2} life {q.Life:F2} at {q.Position.x:F2},{q.Position.y:F2},{q.Position.z:F2} "
                                + $"r {q.Radius:F3} drawn at y {_solver.Instances[i].Position.y:F2} scale {_solver.Instances[i].Scale:F3}";
                        break;
                    }
                }
            }

            Assert.Greater(leaving, 10, $"{scene}: grains went back into the ground");
            Assert.LessOrEqual(worst, Lying,
                $"{scene}: a grain was drawn away {worst * 100f:F0} cm above the ground (t = {worstAt:F1} s; {inAir} of {leaving} grain-frames in the air): {which}");
            Assert.AreEqual(0, _solver.Count, $"{scene}: all gone in the end");
            Assert.AreEqual(start + units, GridMass(), $"{scene}: no ground lost");
        }

        // ---------------------------------------------------------------- a sleeping grain comes down when its support is gone

        [TestCase("one on one", 1)]
        [TestCase("one on a stack of two", 2)]
        [TestCase("one on a stack of three", 3)]
        public void ASleepingGrain_ComesDown_WhenTheOnesUnderItTurnToGround(string scene, int under)
        {
            const float r = 0.08f;
            var at = new Vector3(8.1f, FloorTop + r, 8.1f);
            for (var k = 0; k < under; k++) Asleep(at + Vector3.up * (2f * r * k), r, 0.05f + 0.05f * k); // these go first, bottom up
            var top = at + Vector3.up * (2f * r * under);
            Asleep(top, r, 60f); // this one has no reason to go for a minute
            var startHeight = _solver.HeightAboveGround(top - Vector3.up * r);
            Assert.Greater(startHeight, 2f * r * under - 0.03f, $"{scene}: it starts on top of the stack");

            var lowest = float.MaxValue;
            for (var t = 0f; t < 6f; t += Dt)
            {
                Step(scene);
                for (var i = 0; i < _solver.Count; i++)
                {
                    var p = _solver.Particles[i];
                    if (p.Kind != GranularSolver.Mass || p.AbsorbAt < 59f) continue; // the top one only
                    lowest = Mathf.Min(lowest, _solver.HeightAboveGround((Vector3)p.Position - Vector3.up * p.Radius));
                }
            }

            var mass = 0;
            for (var i = 0; i < _solver.Count; i++)
            {
                if (_solver.Particles[i].Kind == GranularSolver.Mass) mass++;
            }

            Assert.AreEqual(1, mass, $"{scene}: the ones under it went into the ground, it is still a grain");
            Assert.Less(lowest, Lying, $"{scene}: it was left {lowest * 100f:F0} cm up in the air, where the stack had been");
        }

        // ---------------------------------------------------------------- ground is never handed back into the air

        [Test]
        public void AGrainWhoseTimeRunsOutInFlight_GivesItsGroundBackAtTheSurface()
        {
            var start = GridMass();
            _solver.Add(new Vector3(8.1f, FloorTop + 7f, 8.1f), Vector3.zero, Soil, GranularSolver.Mass, 0.08f, 0.35f, 8);
            for (var t = 0f; t < 8f && _solver.Count > 0; t += Dt) Step("its time ran out in flight");
            Assert.AreEqual(0, _solver.Count);
            Assert.AreEqual(start + 8, GridMass());
        }

        [Test]
        public void AGrainAsleepInTheAir_FallsBeforeItGivesItsGroundBack()
        {
            var start = GridMass();
            Asleep(new Vector3(8.1f, FloorTop + 3f, 8.1f), 0.08f, 0.1f);
            for (var t = 0f; t < 10f && _solver.Count > 0; t += Dt) Step("asleep in the air");
            Assert.AreEqual(0, _solver.Count);
            Assert.AreEqual(start + GranularSolver.UnitsPerGrain, GridMass());
        }

        [Test]
        public void AShortLivedShower_GivesItsGroundBackAtTheSurface()
        {
            var start = GridMass();
            for (var k = 0; k < 40; k++)
            {
                _solver.Add(new Vector3(7f + 0.05f * k, FloorTop + 4f + 0.1f * k, 8f + 0.03f * (k % 7)), new Vector3(0.4f, 1f, 0f), Soil,
                    GranularSolver.Mass, 0.07f, 0.3f + 0.01f * k, 6);
            }

            for (var t = 0f; t < 12f && _solver.Count > 0; t += Dt) Step("a short-lived shower");
            Assert.AreEqual(0, _solver.Count);
            Assert.AreEqual(start + 40 * 6, GridMass());
        }

        // ---------------------------------------------------------------- it goes flat into the ground, at its own size

        /// <summary>A ramp of ground along X (it rises towards +X), for grains to come down on a slope.</summary>
        private void BuildSlope(float risePerMetre)
        {
            for (var z = 0; z < 32; z++)
            for (var x = 0; x < 32; x++)
            {
                var top = 2.5f + Mathf.Max(0f, x - 10) * risePerMetre; // surface height in voxels
                for (var y = 3; y < 20; y++)
                {
                    var fill = Mathf.Clamp01(top - (y - 0.5f));
                    if (fill <= 0f) break;
                    var i = _g.Index(x, y, z);
                    _g.Density[i] = (byte)Mathf.RoundToInt(fill * 255f);
                    _g.Material[i] = Rock;
                }
            }
        }

        [TestCase("on a level floor", 0f, 8f)]
        [TestCase("on a gentle slope", 0.3f, 7.2f)]
        [TestCase("on a steep slope", 0.7f, 7.2f)]
        public void AGrainGoesIntoTheGround_Flat_AtItsOwnSize_AlongTheGroundsNormal(string scene, float rise, float x)
        {
            if (rise > 0f) BuildSlope(rise);
            var expected = Vector3.Normalize(new Vector3(-rise, 1f, 0f));
            for (var k = 0; k < 6; k++) Asleep(new Vector3(x + 0.05f * k, FloorTop + 2.5f, 8f + 0.3f * k), 0.08f, 0.05f);
            var seen = 0;
            var fullScale = new Dictionary<int, float>();
            for (var t = 0f; t < 12f && _solver.Count > 0; t += Dt)
            {
                Step(scene);
                for (var i = 0; i < _solver.Count; i++)
                {
                    var p = _solver.Particles[i];
                    var inst = _solver.Instances[i];
                    var key = Mathf.RoundToInt(p.Position.z * 100f);
                    if (p.Kind == GranularSolver.Mass)
                    {
                        fullScale[key] = inst.Scale;
                        Assert.AreEqual(0f, inst.Melted, "ground in flight or at rest is not going anywhere");
                        continue;
                    }

                    if ((p.Flags & GranularSolver.FlagLanded) == 0)
                    {
                        Assert.AreEqual(0f, inst.Melted, $"{scene}: still falling — a whole clod");
                        continue;
                    }

                    Assert.AreEqual(fullScale[key], inst.Scale, fullScale[key] * 0.01f, $"{scene}: it keeps its size (it does not shrink away)");
                    if (p.Age < GranularSolver.SettleSeconds * 0.96f) continue;
                    seen++;
                    Assert.Greater(inst.Melted, 0.95f, $"{scene}: flat at the end");
                    Assert.Less(Vector3.Angle(expected, inst.Ground), 12f, $"{scene}: flattened along the ground's normal ({(Vector3)inst.Ground})");
                    // Flat and in the ground: its centre is at the surface, and what is left of its thickness reaches no higher than a centimetre.
                    var up = _solver.DistanceToGround((Vector3)inst.Position);
                    Assert.Less(up + GranularSolver.DrawnReach(inst), 0.015f, $"{scene}: level with the ground at the end ({up * 100f:F1} cm up)");
                }
            }

            Assert.GreaterOrEqual(seen, 6, $"{scene}: every grain was seen going flat");
            Assert.AreEqual(0, _solver.Count);
        }

        [TestCase(0f, 1f, 0f)]
        [TestCase(0.6f, 0.8f, 0f)]
        [TestCase(-0.3f, 0.4f, 0.87f)]
        [TestCase(0.98f, 0.05f, -0.2f)]
        [TestCase(0.1f, -0.9f, 0.4f)]
        public void TheGroundsNormal_SurvivesPacking(float x, float y, float z)
        {
            var n = math.normalize(new float3(x, y, z));
            foreach (var melted in new[] { 0f, 0.5f, 1f })
            {
                var inst = new GrainInstance { Melt = GrainInstance.PackMelt(melted, n) };
                Assert.AreEqual(melted, inst.Melted, 0.003f);
                Assert.Less(Vector3.Angle(n, inst.Ground), 0.2f, "the normal comes back");
            }
        }

        // ---------------------------------------------------------------- its ground goes into the grid little by little

        [TestCase(8)]
        [TestCase(16)]
        [TestCase(64)]
        public void AGrainsGround_GoesIntoTheGrid_LittleByLittle_AsItGoesFlat(int units)
        {
            var start = GridMass();
            Asleep(new Vector3(8.1f, FloorTop + 0.08f, 8.1f), 0.08f, 0.05f, units);
            int steps = 0, biggest = 0, given = 0;
            float first = -1f, last = -1f;
            for (var t = 0f; t < 6f && _solver.Count > 0; t += Dt)
            {
                _solver.Step(Dt, float3.zero, false);
                var now = 0;
                for (var k = 0; k < _solver.Deposits.Length; k++) now += _solver.Deposits[k].Units;
                ApplyDeposits("handing over");
                if (now == 0) continue;
                steps++;
                given += now;
                biggest = Mathf.Max(biggest, now);
                if (first < 0f) first = t;
                last = t;
                Assert.AreEqual(start + units, GridMass() + _solver.UnitsInFlight, $"no ground lost or made at t = {t:F2}");
            }

            Assert.AreEqual(units, given, "all of it went into the grid");
            Assert.AreEqual(start + units, GridMass());
            Assert.GreaterOrEqual(steps, 6, "in many small shares");
            Assert.LessOrEqual(biggest, Mathf.Max(2, units / 4), $"none of them big ({biggest} of {units} units at once)");
            Assert.Greater(last - first, GranularSolver.SettleSeconds * 0.5f, "over most of its going flat");
        }

        [Test]
        public void WithNoGiveOverTime_AGrainsGroundGoesInAtOnce()
        {
            _solver.GiveOver = 0f;
            Asleep(new Vector3(8.1f, FloorTop + 0.08f, 8.1f), 0.08f, 0.05f, 16);
            var biggest = 0;
            for (var t = 0f; t < 6f && _solver.Count > 0; t += Dt)
            {
                _solver.Step(Dt, float3.zero, false);
                for (var k = 0; k < _solver.Deposits.Length; k++) biggest = Mathf.Max(biggest, _solver.Deposits[k].Units);
                ApplyDeposits("at once");
            }

            Assert.AreEqual(16, biggest, "the whole grain in one step (what a heap's layer handing over together used to do to the ground)");
        }

        // ---------------------------------------------------------------- a crumb keeps its size until it lands

        [TestCase(4f, 0.6f)]
        [TestCase(6f, 0.8f)]
        [TestCase(10f, 1.0f)]
        public void ACrumb_KeepsItsSize_UntilItLands(float height, float life)
        {
            var i = _solver.Add(new Vector3(8.1f, FloorTop + height, 8.1f), Vector3.zero, Soil, GranularSolver.Spray, 0.05f, life, 0);
            Assert.AreEqual(0, i);
            _solver.Step(Dt, float3.zero, false);
            var full = _solver.Instances[0].Scale;
            Assert.Greater(full, 0.01f);
            var landed = false;
            for (var t = 0f; t < 12f && _solver.Count > 0; t += Dt)
            {
                _solver.Step(Dt, float3.zero, false);
                if (_solver.Count == 0) break;
                var inst = _solver.Instances[0];
                var up = _solver.HeightAboveGround((Vector3)inst.Position - Vector3.up * 0.05f);
                if (up > 0.1f)
                {
                    Assert.IsFalse(landed, "it bounced back up after landing");
                    Assert.GreaterOrEqual(inst.Scale, full * 0.97f, $"the crumb is being drawn away {up:F2} m up in the air (t = {t:F2} s)");
                }
                else landed = true;
            }

            Assert.IsTrue(landed, "it came down");
            Assert.AreEqual(0, _solver.Count, "and went, on the ground");
        }
    }
}
