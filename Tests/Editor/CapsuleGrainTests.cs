using System.Collections.Generic;
using NUnit.Framework;
using Unity.Mathematics;
using UnityEngine;

namespace Loam.Tests
{
    /// <summary>
    /// The robot's capsule (<see cref="GranularSolver.CapsuleA"/>) is a body for the grains: what comes down on it or leans
    /// on it rests there as on the ground and rolls off its round top onto the ground, where it lies still; only what the
    /// robot walks into is shoved and kicked up. (Every grain touching it was shoved and kicked up every substep and never
    /// counted as touching anything: a clod that came down on it after a blast hopped in front of the camera, spinning as it
    /// flew, until its time was up — 16.12.)
    /// </summary>
    public class CapsuleGrainTests
    {
        private const byte Soil = 0, Clay = 1;
        private const int N = 32;
        private const float Cell = 0.5f;
        /// <summary>World height of the floor's surface: full cells up to level 7, air from level 8.</summary>
        private const float Floor = 7.5f * Cell;
        private const float Radius = 0.4f;
        private static readonly float3 Feet = new float3(8f, Floor, 8f);
        private VoxelGrid _g;
        private GroundPalette _palette;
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
            _g = new VoxelGrid(N, N, N, Cell);
            for (var y = 0; y <= 7; y++)
            for (var z = 0; z < N; z++)
            for (var x = 0; x < N; x++)
            {
                var i = _g.Index(x, y, z);
                _g.Density[i] = 255;
                _g.Material[i] = Soil;
            }

            _grains = new GranularSolver(_g, _palette, 4096) { AbsorbDelay = new Vector2(60f, 60f) }; // (they stay clods)
            Stand(Feet);
        }

        [TearDown]
        public void TearDown()
        {
            _grains.Dispose();
            _g.Dispose();
        }

        /// <summary>The robot standing with its feet at <paramref name="feet"/> (1.9 m tall, 0.4 m round).</summary>
        private void Stand(float3 feet)
        {
            _grains.CapsuleA = feet + new float3(0f, Radius, 0f);
            _grains.CapsuleB = feet + new float3(0f, 1.9f - Radius, 0f);
            _grains.CapsuleRadius = Radius;
        }

        private void Frame()
        {
            _grains.Step(1f / 60f, default, false);
            var deposits = _grains.Deposits;
            for (var k = 0; k < deposits.Length; k++)
            {
                _touched.Clear();
                VoxelEditor.Deposit(_g, _palette.Granular, deposits[k].Cell, deposits[k].Material, deposits[k].Units, _touched);
            }

            deposits.Clear();
            while (_grains.Impacts.TryDequeue(out _)) { }
        }

        private string _spinner = "", _riser = "", _onIt = "";
        /// <summary>Over a run: the most a grain lying on the robot rose in a frame (m), and turned faster than it rolls (rad/s).</summary>
        private float _hopOnIt, _spinOnIt;

        /// <summary>
        /// Runs <paramref name="seconds"/>; over the last <paramref name="watch"/> of them, the most any grain rose in a frame
        /// (m) and the fastest any grain turned (rad/s, as it is drawn).
        /// </summary>
        private void Run(float seconds, float watch, out float rose, out float spun)
        {
            rose = spun = 0f;
            _hopOnIt = _spinOnIt = 0f;
            _spinner = _riser = _onIt = "";
            var frames = Mathf.RoundToInt(seconds * 60f);
            var from = frames - Mathf.RoundToInt(watch * 60f);
            var was = new float3[_grains.Capacity];
            var turned = new quaternion[_grains.Capacity];
            var touching = new int[_grains.Capacity];
            for (var f = 0; f < frames; f++)
            {
                // (Indices hold across a frame: the pool is packed only as grains go.)
                var count = _grains.Count;
                for (var i = 0; i < count; i++)
                {
                    was[i] = _grains.Particles[i].Position;
                    turned[i] = _grains.Particles[i].Rotation;
                }

                Frame();
                if (_grains.Count != count)
                {
                    System.Array.Clear(touching, 0, touching.Length);
                    continue;
                }

                for (var i = 0; i < count; i++)
                {
                    var p = _grains.Particles[i];
                    if (p.Dead != 0) continue;
                    var turn = 2f * math.acos(math.min(1f, math.abs(math.dot(p.Rotation.value, turned[i].value)))) * 60f;
                    touching[i] = OnTheRobot(p) ? touching[i] + 1 : 0;
                    if (touching[i] > 12) // (lying on it a fifth of a second: it landed)
                    {
                        var roll = math.length(p.Position - was[i]) * 60f / p.Radius;
                        if (p.Position.y - was[i].y > _hopOnIt)
                        {
                            _hopOnIt = p.Position.y - was[i].y;
                            _onIt = " [on it: " + Describe(p, f) + "]";
                        }

                        if (turn - roll > _spinOnIt)
                        {
                            _spinOnIt = turn - roll;
                            _onIt = " [on it: " + Describe(p, f) + $", turning {turn:F1} rad/s, rolling {roll:F1}]";
                        }
                    }

                    if (f <= from) continue;
                    if (p.Position.y - was[i].y > rose)
                    {
                        rose = p.Position.y - was[i].y;
                        _riser = " [riser: " + Describe(p, f) + "]";
                    }

                    if (turn > spun)
                    {
                        spun = turn;
                        _spinner = " [spinner: " + Describe(p, f) + "]";
                    }
                }
            }
        }

        private string Describe(in SoilParticle p, int frame)
        {
            var a = _grains.CapsuleA;
            var b = _grains.CapsuleB;
            var t = math.saturate(math.dot(p.Position - a, b - a) / math.lengthsq(b - a));
            return $"frame {frame}, r {p.Radius * 100f:F1} cm, speed {math.length(p.Velocity) * 100f:F1} cm/s, " +
                   $"{(math.distance(p.Position, a + (b - a) * t) - Radius - p.Radius) * 100f:F1} cm off the robot, {p.Position.y - p.Radius - Floor:F2} m up, " +
                   $"flags {p.Flags}, kind {p.Kind}, age {p.Age:F1}";
        }

        private bool OnTheRobot(in SoilParticle p)
        {
            var a = _grains.CapsuleA;
            var b = _grains.CapsuleB;
            var t = math.saturate(math.dot(p.Position - a, b - a) / math.lengthsq(b - a));
            return math.distance(p.Position, a + (b - a) * t) < Radius + p.Radius + 0.01f;
        }

        /// <summary>Grains touching the capsule (within 1 cm of it), and the highest any grain lies over the floor (m, its bottom).</summary>
        private void Where(out int onIt, out float highest)
        {
            onIt = 0;
            highest = 0f;
            var a = _grains.CapsuleA;
            var b = _grains.CapsuleB;
            for (var i = 0; i < _grains.Count; i++)
            {
                var p = _grains.Particles[i];
                if (p.Dead != 0 || p.Kind == GranularSolver.Homing) continue;
                var t = math.saturate(math.dot(p.Position - a, b - a) / math.lengthsq(b - a));
                if (math.distance(p.Position, a + (b - a) * t) < Radius + p.Radius + 0.01f) onIt++;
                highest = math.max(highest, p.Position.y - p.Radius - Floor);
            }
        }

        public enum Drop
        {
            AClodOnItsHead,
            ALumpOnItsShoulder,
            AHandfulOverIt,
        }

        /// <summary>
        /// What comes down on the robot rolls off it onto the ground and lies still there: none stays on it, none hops,
        /// none spins.
        /// </summary>
        [Test]
        public void GroundComingDownOnTheRobot_RollsOffIt_AndLiesStill([Values] Drop drop)
        {
            var top = _grains.CapsuleB.y + Radius;
            switch (drop)
            {
                case Drop.AClodOnItsHead:
                    Assert.GreaterOrEqual(_grains.AddLump(new Vector3(8.03f, top + 1.5f, 8f), Vector3.down * 2f, Soil, 1, GranularSolver.UnitsPerGrain), 0);
                    break;
                case Drop.ALumpOnItsShoulder:
                    Assert.GreaterOrEqual(_grains.AddLump(new Vector3(8.3f, top + 0.6f, 8.1f), new Vector3(-0.5f, -3f, 0f), Clay, 4, 4 * GranularSolver.UnitsPerGrain), 0);
                    break;
                case Drop.AHandfulOverIt:
                    Assert.Less(_grains.EmitVolume(new Vector3(8f, top + 1f, 8f), new Vector3(0.3f, 0.15f, 0.3f), Vector3.down, 0.3f, Soil, 255 * 2, 0, 0), 255);
                    break;
            }

            // Tumbling as ejecta do.
            var all = _grains.Particles;
            for (var i = 0; i < _grains.Count; i++)
            {
                var p = all[i];
                p.Spin = new float3(9f, -4f, 6f) * (0.7f + 0.1f * (i % 7));
                all[i] = p;
            }

            var count = _grains.Count;
            Run(3f, 1f, out var rose, out var spun);
            Where(out var onIt, out var highest);
            var report = $"{count} grains; while on the robot one hopped {_hopOnIt * 100f:F1} cm in a frame, turned {_spinOnIt:F1} rad/s faster than it " +
                         $"rolled{_onIt}; after 3 s {onIt} on the robot, the highest lies {highest:F2} m over the floor; over the last second the most " +
                         $"one rose {rose * 100f:F1} cm{_riser}, the fastest turned {spun:F2} rad/s{_spinner}";
            Assert.Less(_hopOnIt, 0.005f, "lying on the robot, none hops: " + report);
            Assert.Less(_spinOnIt, 1f, "lying on the robot, none turns faster than it rolls: " + report);
            Assert.AreEqual(0, onIt, "none stays on it: " + report);
            Assert.Less(highest, 0.35f, "they lie on the ground: " + report);
            Assert.Less(rose, 0.01f, "none hops: " + report);
            Assert.Less(spun, 0.5f, "none spins: " + report);
        }

        public enum Lean
        {
            AHeapAgainstItsSide,
            AHeapAgainstItsFront,
            ABigHeapAgainstIt,
        }

        /// <summary>
        /// A heap poured against the robot standing still leans on its legs: no clod touching it hops. (Every grain touching
        /// it was woken, shoved out and kicked up every substep: the clods leaning on its legs jumped at its feet.)
        /// </summary>
        [Test]
        public void AHeapPouredAgainstTheRobot_NoClodTouchingItHops([Values] Lean lean)
        {
            var side = lean == Lean.AHeapAgainstItsFront ? new float3(0f, 0f, 1f) : new float3(1f, 0f, 0f);
            var at = Feet + side * (Radius + 0.35f);
            var handfuls = lean == Lean.ABigHeapAgainstIt ? 7 : 4;
            for (var k = 0; k < handfuls; k++) // (a stream: a handful every quarter of a second)
            {
                Assert.Less(_grains.EmitVolume(new Vector3(at.x, Floor + 0.9f, at.z), new Vector3(0.2f, 0.1f, 0.25f), Vector3.down, 0.2f, Soil, 255, 0, 0), 128);
                Run(0.25f, 0f, out _, out _);
            }

            var count = _grains.Count;
            var was = new float3[_grains.Capacity];
            float rose = 0f, lift = 0f;
            string riser = "", lifter = "";
            var touching = 0;
            for (var f = 0; f < 180; f++)
            {
                var n = _grains.Count;
                for (var i = 0; i < n; i++) was[i] = _grains.Particles[i].Position;
                Frame();
                if (_grains.Count != n) continue; // (only frames that kept every grain)
                for (var i = 0; i < n; i++)
                {
                    var p = _grains.Particles[i];
                    if (p.Dead != 0 || !OnTheRobot(p)) continue;
                    touching++;
                    if (p.Position.y - was[i].y > rose)
                    {
                        rose = p.Position.y - was[i].y;
                        riser = " [" + Describe(p, f) + "]";
                    }

                    if (p.Velocity.y > lift)
                    {
                        lift = p.Velocity.y;
                        lifter = " [" + Describe(p, f) + "]";
                    }
                }
            }

            var report = $"{count} grains; {touching} grain-frames touching the robot over 3 s; the fastest one of them went up at " +
                         $"{lift * 100f:F1} cm/s{lifter}; the most one rose in a frame: {rose * 100f:F2} cm{riser}";
            Assert.Greater(touching, 60, "the heap leans on the robot (the case is set up): " + report);
            Assert.Less(lift, 0.1f, "no clod touching it is thrown up: " + report);
            Assert.Less(rose, 0.005f, "none jumps: " + report);
        }

        public enum Walk
        {
            IntoAClod,
            IntoALump,
            IntoAHandful,
        }

        /// <summary>The robot walking into ground lying on the floor shoves it aside — and breaks a lump up.</summary>
        [Test]
        public void TheRobotWalkingIntoGround_ShovesItAside([Values] Walk walk)
        {
            Stand(new float3(6f, Floor, 8f)); // (out of the way while it comes down)
            switch (walk)
            {
                case Walk.IntoAClod:
                    _grains.AddLump(new Vector3(8f, Floor + 0.1f, 8.1f), Vector3.zero, Soil, 1, GranularSolver.UnitsPerGrain);
                    break;
                case Walk.IntoALump:
                    _grains.AddLump(new Vector3(8f, Floor + 0.2f, 8.1f), Vector3.zero, Clay, 4, 4 * GranularSolver.UnitsPerGrain);
                    break;
                case Walk.IntoAHandful:
                    _grains.EmitVolume(new Vector3(8f, Floor + 0.2f, 8f), new Vector3(0.25f, 0.15f, 0.25f), Vector3.zero, 0f, Soil, 255, 0, 0);
                    break;
            }

            Run(1.5f, 0f, out _, out _);
            var before = Centre();
            var lumps = Lumps();
            for (var f = 0; f < 90; f++) // 1.5 m/s for 1.5 s: through them and on
            {
                Stand(new float3(6f + 1.5f * (f + 1) / 60f, Floor, 8f));
                Frame();
            }

            var after = Centre();
            Run(1.5f, 1f, out var rose, out _);
            var report = $"{_grains.Count} grains; their middle went {math.distance(before, after):F2} m; {lumps} lumps before, {Lumps()} after; " +
                         $"then one rose {rose * 100f:F1} cm in a frame{_riser}";
            Assert.Greater(math.distance(before, after), 0.2f, "it shoved them aside: " + report);
            if (walk == Walk.IntoALump) Assert.AreEqual(0, Lumps(), "and broke the lump up: " + report);
            Assert.Less(rose, 0.01f, "and they lie still again: " + report);
        }

        private float3 Centre()
        {
            var sum = float3.zero;
            var n = 0;
            for (var i = 0; i < _grains.Count; i++)
            {
                if (_grains.Particles[i].Dead != 0) continue;
                sum += _grains.Particles[i].Position;
                n++;
            }

            return n > 0 ? sum / n : sum;
        }

        private int Lumps()
        {
            var n = 0;
            for (var i = 0; i < _grains.Count; i++)
                if (_grains.Particles[i].Pieces >= 2 && _grains.Particles[i].Dead == 0) n++;
            return n;
        }
    }
}
