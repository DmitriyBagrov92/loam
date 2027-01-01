using System;
using System.Collections.Generic;
using NUnit.Framework;
using Unity.Mathematics;
using UnityEngine;

namespace Loam.Tests
{
    /// <summary>
    /// Clods that have come down go into the ground smoothly: a clod that lies does not hop, is not jerked aside, does
    /// not swell back from flat to whole, does not turn at once — whatever the ground under it does meanwhile. (They
    /// did: the heap's own ground, as it went into the grid, slid and settled under the clods still going in, and each
    /// time a clod lost the ground it lay on it was drawn whole again where it had been, fell, and began to go flat anew.)
    /// </summary>
    public class SettlingSmoothTests
    {
        private const byte Soil = 0, Clay = 1, Rock = 2;
        private const int N = 40, H = 30;
        private const float Cell = 0.5f;
        private readonly List<IDisposable> _made = new List<IDisposable>();

        [TearDown]
        public void TearDown()
        {
            foreach (var d in _made) d.Dispose();
            _made.Clear();
        }

        private LiveGround Ground(string terrain)
        {
            var palette = new GroundPalette(new[]
            {
                new GroundMaterial { Name = "Soil", Hardness = 1, Color = Color.yellow, Granular = true, ReposeAngle = 34f, CohesionHeight = 1 },
                new GroundMaterial { Name = "Clay", Hardness = 2, Color = Color.red, Granular = true, ReposeAngle = 48f, CohesionHeight = 3 },
                new GroundMaterial { Name = "Rock", Hardness = 3, Color = Color.gray, ReposeAngle = 45f },
                GroundMaterial.Bedrock(Color.black),
            });
            var grid = new VoxelGrid(N, H, N, Cell);
            for (var z = 0; z < N; z++)
            for (var x = 0; x < N; x++)
            {
                // Flat, or a slope of one in three.
                var top = terrain == "slope" ? 9f + (x - N / 2) / 3f : 12f;
                grid.Surface[z * N + x] = top;
                for (var y = 0; y < H; y++)
                {
                    var i = grid.Index(x, y, z);
                    grid.Density[i] = VoxelGrid.SurfaceDensity(top, y);
                    grid.Material[i] = y < 2 ? Rock : top - y < 3f ? Soil : Clay;
                }
            }

            var ground = new LiveGround(grid, palette, 16384);
            _made.Add(ground);
            _made.Add(grid);
            return ground;
        }

        private struct Seen
        {
            public Vector3 Position;
            public float Size, Melted, Fall; // (how much of its size it is drawn at)
            public quaternion Rotation;
            public byte Kind, Flags;
            public int Units;
            public bool Lay;
        }

        private static quaternion Unpack(uint2 packed) =>
            new quaternion(math.f16tof32(new uint4(packed.x & 0xFFFF, packed.x >> 16, packed.y & 0xFFFF, packed.y >> 16)));

        /// <summary>What the eye would have seen go wrong among the clods that lay.</summary>
        private struct Watch
        {
            public int Looks, Hops, Jerks, Swells, Twitches, Unlanded;
            public float WorstHop, WorstJerk, WorstSwell, WorstTwitch;
            public string Worst, WorstJerkWas;

            public override string ToString() =>
                $"{Looks} looks at clods that lay: hops {Hops} (worst {WorstHop * 100f:F1} cm), jerks {Jerks} (worst {WorstJerk * 100f:F1} cm), "
                + $"swelling back from flat {Swells} (worst {WorstSwell:P0}), turned at once {Twitches} (worst {WorstTwitch:F0}°); "
                + $"clods that lost the ground they lay on {Unlanded}. {Worst} Worst jerk: {WorstJerkWas}";
        }

        /// <summary>
        /// Runs the ground frame by frame until it is at rest and watches every clod that lies, by name: each grain is
        /// given a number of its own (kept in a field the solver does not use for ground in flight), so it is the same
        /// clod from frame to frame whatever happens to the pool.
        /// </summary>
        private static Watch WatchItSettle(LiveGround ground, float limit = 90f, Action<GranularSolver, int> host = null)
        {
            var solver = ground.Grains;
            var seen = new Dictionary<int, Seen>();
            var now = new Dictionary<int, Seen>();
            var names = new HashSet<int>();
            var next = 1;
            var frame = 0;
            var watch = new Watch { Worst = string.Empty };
            for (var t = 0f; t < limit; t += 1f / 60f)
            {
                ground.Step(1f / 60f);
                host?.Invoke(solver, frame++);
                if (!ground.Moving) break;
                now.Clear();
                names.Clear();
                var all = solver.Particles;
                for (var i = 0; i < solver.Count; i++)
                {
                    var p = all[i];
                    if (p.Kind != GranularSolver.Mass && p.Kind != GranularSolver.Settle) continue;
                    var name = GrainNames.Of(p);
                    // A lump that broke is its pieces now: new clods, each with a name of its own.
                    var broke = name > 0 && p.Kind == GranularSolver.Mass && seen.TryGetValue(name, out var before) && before.Units != p.Units;
                    if (name == 0 || broke || !names.Add(name))
                    {
                        // A new grain (or a piece of a lump that broke: the lump keeps its name, its pieces get their own).
                        name = next++;
                        names.Add(name);
                    }

                    GrainNames.Give(ref p, name);
                    all[i] = p;
                    var inst = solver.Instances[i];
                    var landed = (p.Flags & GranularSolver.FlagLanded) != 0;
                    var at = new Seen
                    {
                        Position = inst.Position, Size = inst.Scale / (p.Radius * GranularSolver.DrawScale * GranularSolver.SizeFactor(p.Seed)), Melted = inst.Melted, Rotation = Unpack(inst.Rotation), Kind = p.Kind, Flags = p.Flags,
                        Fall = Mathf.Abs(p.Velocity.y), Units = p.Units,
                        // Lying: asleep, or going into the ground (a settling grain that has landed, or has been landed before).
                        Lay = (p.Flags & GranularSolver.FlagAsleep) != 0 || (p.Kind == GranularSolver.Settle && (landed || inst.Melted > 0f)),
                    };
                    now[name] = at;
                    if (!seen.TryGetValue(name, out var was) || !was.Lay) continue;
                    watch.Looks++;
                    if (was.Kind == GranularSolver.Settle && (was.Flags & GranularSolver.FlagLanded) != 0 && !landed && p.Kind == GranularSolver.Settle) watch.Unlanded++;
                    var moved = at.Position - was.Position;
                    string what = null;
                    if (moved.y > 0.012f)
                    {
                        watch.Hops++;
                        if (moved.y > watch.WorstHop)
                        {
                            watch.WorstHop = moved.y;
                            what = $"rose {moved.y * 100f:F1} cm in a frame";
                        }
                    }

                    // Aside at once, or down faster than it is falling (a fall the ground opened under it is a fall, not a jerk).
                    var fall = Mathf.Max(Mathf.Abs(p.Velocity.y), was.Fall) / 60f * 1.3f; // (as fast as it fell up to the frame it landed)
                    var aside = Mathf.Max(new Vector2(moved.x, moved.z).magnitude, -moved.y - fall - 0.03f);
                    if (aside > 0.02f)
                    {
                        watch.Jerks++;
                        if (aside > watch.WorstJerk)
                        {
                            watch.WorstJerk = aside;
                            watch.WorstJerkWas = $"at {t:F2} s a clod (kind {was.Kind}→{p.Kind}, flags {was.Flags}→{p.Flags}, {was.Melted:P0}→{at.Melted:P0} flat, speed {math.length(p.Velocity):F2} m/s) "
                                                 + $"moved {new Vector2(moved.x, moved.z).magnitude * 100f:F1} cm aside, {moved.y * 100f:F1} cm up";
                        }
                    }

                    // Going flat is one way only; and a clod keeps its size: only the pat it has become draws in, to nothing, and not at once.
                    var swell = Mathf.Max(was.Melted - at.Melted, at.Size - was.Size, was.Size - at.Size - 1.55f / (60f * GranularSolver.DrawInSeconds));
                    if (at.Melted < 0.9f) swell = Mathf.Max(swell, Mathf.Abs(1f - at.Size));
                    if (swell > 0.05f)
                    {
                        watch.Swells++;
                        if (swell > watch.WorstSwell)
                        {
                            watch.WorstSwell = swell;
                            what = $"was {was.Melted:P0} flat and {was.Size:P0} of its size, then {at.Melted:P0} and {at.Size:P0}";
                        }
                    }

                    var turn = 2f * Mathf.Acos(Mathf.Clamp01(Mathf.Abs(math.dot(at.Rotation.value, was.Rotation.value)))) * Mathf.Rad2Deg;
                    if (turn > 12f)
                    {
                        watch.Twitches++;
                        watch.WorstTwitch = Mathf.Max(watch.WorstTwitch, turn);
                    }

                    if (what != null) watch.Worst = $"At {t:F2} s a clod (kind {was.Kind}→{p.Kind}, flags {was.Flags}→{p.Flags}, radius {p.Radius:F3}) {what}.";
                }

                (seen, now) = (now, seen);
            }

            Assert.IsFalse(ground.Moving, "the ground came to rest");
            return watch;
        }

        private static void AssertSmooth(Watch watch, string what)
        {
            var report = what + ": " + watch;
            Debug.Log("[SettlingSmooth] " + report);
            Assert.Greater(watch.Looks, 3000, "clods were watched as they lay: " + report);
            Assert.AreEqual(0, watch.Swells, "no clod that was going flat swelled back: " + report);
            Assert.AreEqual(0, watch.Hops, "no clod that lay hopped: " + report);
            Assert.AreEqual(0, watch.Jerks, "no clod that lay was jerked aside or dropped at once: " + report);
            Assert.AreEqual(0, watch.Twitches, "no clod that lay turned at once: " + report);
        }

        [TestCase("flat", 1.5f, false)]
        [TestCase("flat", 2.5f, false)]
        [TestCase("slope", 2f, false)]
        [TestCase("flat", 2f, true)]
        [TestCase("slope", 2.5f, true)]
        public void AfterABlast_ClodsGoIntoTheGroundSmoothly(string terrain, float radius, bool lumps)
        {
            var ground = Ground(terrain);
            ground.Grains.Clumps = lumps ? ClumpSettings.Natural : ClumpSettings.None;
            var at = new Vector3(N * Cell * 0.5f, ground.Grid.Surface[N / 2 * N + N / 2] * Cell - 0.6f, N * Cell * 0.5f);
            Assert.IsTrue(ground.Blast(at, radius, 2).Changed);
            AssertSmooth(WatchItSettle(ground), $"a blast of {radius} m on the {terrain}, lumps {(lumps ? "on" : "off")}");
        }

        /// <summary>
        /// A host that tells each clod lying on the ground where that ground is drawn (<see cref="SoilParticle.To"/>,
        /// <see cref="SoilParticle.Normal"/>) — as a game does, against the mesh it draws: the triangle under a clod
        /// changes as the mesh is rebuilt and eased, its normal swings by tens of degrees from frame to frame, the point
        /// moves by a centimetre or two. The clod is drawn smoothly all the same.
        /// </summary>
        [TestCase("flat", 2f, 25f)]
        [TestCase("slope", 2f, 25f)]
        [TestCase("slope", 2.5f, 40f)]
        public void AHostsRestlessGround_DoesNotShakeTheClods(string terrain, float radius, float swing)
        {
            var ground = Ground(terrain);
            ground.Grains.Clumps = ClumpSettings.Natural;
            var at = new Vector3(N * Cell * 0.5f, ground.Grid.Surface[N / 2 * N + N / 2] * Cell - 0.6f, N * Cell * 0.5f);
            Assert.IsTrue(ground.Blast(at, radius, 2).Changed);
            var told = 0;
            var watch = WatchItSettle(ground, host: (solver, frame) =>
            {
                var all = solver.Particles;
                for (var i = 0; i < solver.Count; i++)
                {
                    var p = all[i];
                    if (p.Kind != GranularSolver.Settle || (p.Flags & GranularSolver.FlagLanded) == 0) continue;
                    // The triangle under it this frame: the ground's slope, tilted one way or the other by `swing` degrees.
                    var h = math.hash(new uint3((uint)i, (uint)frame, 7u));
                    var tilt = quaternion.AxisAngle(math.normalize(new float3((h & 255) / 255f - 0.5f, 0, ((h >> 8) & 255) / 255f - 0.5f) + new float3(1e-3f, 0, 0)),
                        math.radians(swing) * (((h >> 16) & 1) == 0 ? 1f : -1f));
                    var up = math.normalizesafe(p.Normal, new float3(0, 1, 0));
                    p.Normal = math.rotate(tilt, up);
                    p.To = p.Position - up * p.Radius + new float3((h >> 20 & 15) / 15f - 0.5f, (h >> 24 & 15) / 15f - 0.5f, (h >> 28 & 15) / 15f - 0.5f) * 0.03f;
                    p.Flags |= GranularSolver.FlagHasTo;
                    all[i] = p;
                    told++;
                }
            });
            Assert.Greater(told, 10000, "(the host told the clods where the ground is, many times)");
            AssertSmooth(watch, $"a blast of {radius} m on the {terrain}, the host's ground swinging by {swing}°");
        }

        [TestCase("flat", 6)]
        [TestCase("slope", 6)]
        [TestCase("slope", 16)]
        public void APouredLoad_GoesIntoTheGroundSmoothly(string terrain, int cells)
        {
            var ground = Ground(terrain);
            var top = ground.Grid.Surface[N / 2 * N + N / 2] * Cell;
            var left = ground.Grains.EmitVolume(new Vector3(N * Cell * 0.5f, top + 1.6f, N * Cell * 0.5f), new Vector3(0.4f, 0.5f, 0.4f), Vector3.zero, 0.3f, Soil,
                cells * 255, 0, 0);
            Assert.AreEqual(0, left);
            AssertSmooth(WatchItSettle(ground), $"{cells} cells of soil poured on the {terrain}");
        }
    }
}
