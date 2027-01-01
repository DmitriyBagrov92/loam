using System;
using System.Collections.Generic;
using NUnit.Framework;
using Unity.Collections;
using Unity.Jobs;
using Unity.Mathematics;
using UnityEngine;

namespace Loam.Tests
{
    /// <summary>
    /// What lies is seen to lie, however uneven the frames are. A game that holds 90 frames a second on a screen of 120 pictures a second has frames of one
    /// picture and frames of two by turns; a step begun before its frame's length was known is short of it or over it, and what flies is drawn on by the
    /// difference (<see cref="GranularSolver.EndStep"/>). Pieces heaved up by a blade lay on the ground with the speed of a fall that never ended — 5 m/s
    /// after half a second — and were thrown to and fro by it, four centimetres at a time.
    /// </summary>
    public class LyingStillTests
    {
        private const byte Soil = 0, Clay = 1, Rock = 2;
        private const int N = 32, H = 24, Chunk = 16;
        private const float Cell = 0.5f, Longest = 1f / 30f;
        /// <summary>The frames of such a game (ms).</summary>
        private static readonly float[] Uneven = { 8.33f, 8.33f, 16.67f, 8.33f, 8.33f, 8.33f, 16.67f, 16.67f, 8.33f, 25f, 8.33f, 8.33f, 16.67f };

        private readonly List<IDisposable> _made = new List<IDisposable>();
        private readonly List<UnityEngine.Object> _meshes = new List<UnityEngine.Object>();

        [TearDown]
        public void TearDown()
        {
            for (var i = _made.Count - 1; i >= 0; i--) _made[i].Dispose();
            _made.Clear();
            foreach (var m in _meshes) UnityEngine.Object.DestroyImmediate(m);
            _meshes.Clear();
        }

        // ------------------------------------------------------------------ the ground, and a host whose frames are not all as long

        private VoxelGrid Ground(string shape)
        {
            var g = new VoxelGrid(N, H, N, Cell);
            _made.Add(g);
            for (var z = 0; z < N; z++)
            for (var x = 0; x < N; x++)
            {
                var top = shape switch { "slope" => 6f + x / 4f, "beside a wall" => x < N / 2 + 1 ? 8.3f : 13.3f, _ => 8.3f };
                g.Surface[z * N + x] = top;
                for (var y = 0; y < H; y++)
                {
                    var i = g.Index(x, y, z);
                    g.Density[i] = VoxelGrid.SurfaceDensity(top, y);
                    g.Material[i] = y < 2 ? Rock : Clay;
                }
            }

            if (shape == "dug") VoxelEditor.Scoop(g, new Vector3(N / 2, 8.1f, N / 2), Vector3.down, 1.6f, 1.3f, 900, 3, Palette.Hardness, new int[32]);
            Draw(g);
            return g;
        }

        private static readonly GroundPalette Palette = new GroundPalette(new[]
        {
            new GroundMaterial { Name = "Soil", Hardness = 1, Color = Color.yellow, Granular = true, ReposeAngle = 34f, CohesionHeight = 1 },
            new GroundMaterial { Name = "Clay", Hardness = 2, Color = Color.red, Granular = true, ReposeAngle = 48f, CohesionHeight = 3 },
            new GroundMaterial { Name = "Rock", Hardness = 3, Color = Color.gray, ReposeAngle = 45f },
        });

        /// <summary>Meshes the ground as a game does: the grains lie on the ground as it is drawn.</summary>
        private void Draw(VoxelGrid g)
        {
            var origins = new List<int3>();
            for (var y = 0; y < H; y += Chunk)
            for (var z = 0; z < N; z += Chunk)
            for (var x = 0; x < N; x += Chunk)
                origins.Add(new int3(x, y, z));
            var colors = new NativeArray<Color32>(new Color32[] { Color.yellow, Color.red, Color.gray }, Allocator.TempJob);
            var at = new NativeArray<int3>(origins.ToArray(), Allocator.TempJob);
            var counts = new NativeArray<int>(origins.Count, Allocator.TempJob);
            var bounds = new NativeArray<float3x2>(origins.Count, Allocator.TempJob);
            var data = Mesh.AllocateWritableMeshData(origins.Count);
            using var noEase = new TerrainEaseHistory(Chunk, 0);
            var noSlots = TerrainEaseHistory.NoneAround(origins.Count, Allocator.TempJob);
            new SurfaceNetsJob
            {
                HistoryAround = noSlots, HistorySlots = noSlots, HistoryWhich = noEase.Which, HistoryFrom = noEase.From, HistoryTo = noEase.To,
                HistoryFromLook = noEase.FromLook, HistoryToLook = noEase.ToLook,
                Vertex = g.NativeVertex, Density = g.NativeDensity, Material = g.NativeMaterial, Loose = g.NativeLoose, Detail = 1f, MaterialColors = colors,
                ChunkOrigins = at, SizeX = N, SizeY = H, SizeZ = N, ChunkSize = Chunk, VoxelSize = Cell, Output = data, IndexCounts = counts, Bounds = bounds,
            }.Schedule(origins.Count, 1).Complete();
            noSlots.Dispose();
            colors.Dispose();
            at.Dispose();
            counts.Dispose();
            bounds.Dispose();
            var meshes = new Mesh[origins.Count];
            for (var k = 0; k < meshes.Length; k++) _meshes.Add(meshes[k] = new Mesh());
            Mesh.ApplyAndDisposeWritableMeshData(data, meshes);
        }

        /// <summary>
        /// Runs the grains a step ahead: the next frame's begins when this one is drawn, and what it was short of or over is told when it is ended. It is as long
        /// as <see cref="StepReach"/> says; or, <c>shy</c>, as the shorter of the last two frames.
        /// </summary>
        private sealed class Host
        {
            public readonly GranularSolver Grains;
            /// <summary>The frame's time, and how far the frame before it lay past the end of its step (s; 0: it did not).</summary>
            public float Time, WasOver;
            private readonly float[] _frames;
            private readonly StepReach _reach = new StepReach();
            private readonly bool _shy;
            private float _clock, _over, _last;
            private int _n;

            public Host(GranularSolver grains, float[] frames, bool shy = false)
            {
                Grains = grains;
                _frames = frames;
                _shy = shy;
                _last = frames[0] / 1000f;
            }

            /// <summary>A frame; <paramref name="look"/> sees the grains as this frame draws them.</summary>
            public float Frame(Action<float> look = null)
            {
                var dt = _frames[_n++ % _frames.Length] / 1000f;
                Time += dt;
                var behind = Time - _clock;
                if (Grains.Stepping) Grains.EndStep(behind);
                else Grains.Place(0, behind);
                Grains.Deposits.Clear();
                WasOver = _over;
                _over = Mathf.Max(behind, 0f);
                look?.Invoke(dt);
                var step = Mathf.Min(_shy ? Mathf.Min(dt, _last) + behind : _reach.Next(dt, -behind), Longest);
                _last = dt;
                if (step < 1e-3f) return dt;
                _clock += step;
                Grains.BeginStep(step, new float3(8f, 12f, 8f), true);
                return dt;
            }
        }

        private GranularSolver Solver(VoxelGrid g)
        {
            var grains = new GranularSolver(g, Palette, 4096) { AbsorbDelay = new Vector2(1000f, 1000f) };
            _made.Add(grains);
            return grains;
        }

        private static float Top(VoxelGrid g, float x, float z)
        {
            int cx = Mathf.RoundToInt(x / Cell), cz = Mathf.RoundToInt(z / Cell);
            for (var y = H - 2; y > 0; y--)
            {
                var d = g.Density[g.Index(cx, y, cz)];
                if (d >= VoxelGrid.Iso) return (y + 0.5f) * Cell;
            }

            return 0f;
        }

        /// <summary>A bite's pieces, as a blade levers them out: they lie in the ground they were, go up a little, come down and wait to be drawn in.</summary>
        private static List<int> Heave(GranularSolver grains, VoxelGrid g, int pieces, float wait, bool wall = false)
        {
            var made = new List<int>();
            var random = new Unity.Mathematics.Random(7);
            for (var i = 0; i < pieces; i++)
            {
                var a = i * 2.4f;
                var r = 0.45f * math.sqrt((i + 0.5f) / pieces);
                float x = N * Cell / 2f + r * math.cos(a), z = N * Cell / 2f + r * math.sin(a);
                if (wall) x = math.min(x, N * Cell / 2f + 0.1f); // (at its foot)
                var k = grains.Add(new Vector3(x, Top(g, x, z) + 0.02f, z), Vector3.zero, Clay, GranularSolver.Homing, random.NextFloat(0.05f, 0.1f), 0.6f, 0, 0,
                    (byte)(i % 2), GranularSolver.LookFragment);
                var all = grains.Particles;
                var p = all[k];
                p.Velocity = new float3(random.NextFloat(-0.4f, 0.4f), random.NextFloat(0.7f, 1.7f), random.NextFloat(-0.4f, 0.4f));
                p.Spin = random.NextFloat3Direction() * random.NextFloat(2f, 8f);
                p.Flags |= GranularSolver.FlagHeave;
                p.Age = -wait;
                all[k] = p;
                made.Add(k);
            }

            return made;
        }

        // ------------------------------------------------------------------ pieces heaved up by a blade

        /// <summary>Pieces that have come down and wait: drawn where they lie, frame after frame.</summary>
        [Test]
        public void PiecesThatLie_AreDrawnWhereTheyLie([Values("level", "slope", "dug", "beside a wall")] string shape, [Values(true, false)] bool uneven)
        {
            var g = Ground(shape);
            var grains = Solver(g);
            var pieces = Heave(grains, g, 24, 1.6f, shape == "beside a wall");
            var host = new Host(grains, uneven ? Uneven : new[] { 8.33f });
            while (host.Time < 0.8f) host.Frame();
            var was = new Vector3[pieces.Count];
            var way = new float[pieces.Count];
            var most = new float[pieces.Count];
            var from = new Vector3[pieces.Count];
            var first = true;
            var worst = 0f;
            while (host.Time < 1.4f)
            {
                host.Frame(_ =>
                {
                    for (var k = 0; k < pieces.Count; k++)
                    {
                        var at = (Vector3)grains.Instances[pieces[k]].Position;
                        if (first) from[k] = at;
                        else
                        {
                            var moved = Vector3.Distance(at, was[k]);
                            way[k] += moved;
                            most[k] = Mathf.Max(most[k], moved);
                        }

                        was[k] = at;
                        worst = Mathf.Max(worst, math.length(grains.Particles[pieces[k]].Velocity));
                    }

                    first = false;
                });
            }

            var said = "";
            int jumped = 0, shook = 0;
            for (var k = 0; k < pieces.Count; k++)
            {
                // (A piece the ground lies into is lifted out of it, at 15 cm a second.)
                var there = Vector3.Distance(from[k], was[k]);
                if (most[k] > 0.006f) jumped++;
                if (way[k] - there > 0.004f) shook++;
                if (most[k] > 0.006f || way[k] - there > 0.004f) said += $"\npiece {k}: went {way[k] * 1000f:F0} mm to get {there * 1000f:F0} mm, {most[k] * 1000f:F0} mm at most in a frame";
            }

            Assert.AreEqual(0, jumped + shook, $"of {pieces.Count} pieces lying {jumped} jumped and {shook} shook; the fastest \"moves\" at {worst:F1} m/s:{said}");
        }

        /// <summary>The ground goes from under a piece that lay: it falls as what has lain falls, from rest.</summary>
        [TestCase(0.3f)]
        [TestCase(0.6f)]
        [TestCase(1f)]
        public void APieceThatLay_FallsFromRest_WhenItsGroundIsDugAway(float lay)
        {
            var g = Ground("level");
            var grains = Solver(g);
            var pieces = Heave(grains, g, 12, 5f);
            const float dt = 1f / 120f;
            for (var t = 0f; t < 0.5f + lay; t += dt) grains.Step(dt, default, false);
            var from = new float[pieces.Count];
            for (var k = 0; k < pieces.Count; k++) from[k] = grains.Particles[pieces[k]].Position.y;
            for (var y = 2; y < H; y++)
            for (var z = N / 2 - 4; z <= N / 2 + 4; z++)
            for (var x = N / 2 - 4; x <= N / 2 + 4; x++)
                g.Density[g.Index(x, y, z)] = 0;
            Draw(g);
            const float fall = 0.1f;
            for (var k = 0; k < 12; k++) grains.Step(dt, default, false);
            for (var k = 0; k < pieces.Count; k++)
            {
                var fell = from[k] - grains.Particles[pieces[k]].Position.y;
                Assert.Greater(fell, 0.02f, $"piece {k} falls");
                Assert.Less(fell, 0.5f * 9.81f * (fall + dt) * (fall + dt) + 0.02f, $"piece {k}, a tenth of a second after its ground went");
            }
        }

        /// <summary>When its turn comes a piece is drawn in from where it lay.</summary>
        [TestCase("level")]
        [TestCase("dug")]
        [TestCase("beside a wall")]
        public void PiecesAreDrawnIn_FromWhereTheyLay(string shape)
        {
            var g = Ground(shape);
            var grains = Solver(g);
            var pieces = Heave(grains, g, 24, 1f, shape == "beside a wall");
            var host = new Host(grains, Uneven);
            var was = new Vector3[pieces.Count];
            var off = new float[pieces.Count];
            var taken = 0;
            while (host.Time < 1.15f)
            {
                host.Frame(_ =>
                {
                    for (var k = 0; k < pieces.Count; k++)
                    {
                        var p = grains.Particles[pieces[k]];
                        if (p.Age >= 0f && off[k] == 0f)
                        {
                            taken++;
                            off[k] = Vector3.Distance(was[k], p.From) + 1e-6f;
                        }

                        was[k] = grains.Instances[pieces[k]].Position;
                    }
                });
            }

            Assert.AreEqual(pieces.Count, taken);
            for (var k = 0; k < pieces.Count; k++) Assert.Less(off[k], 0.006f, $"piece {k}: the frame before it was taken up it was drawn so far from where it lay (m)");
        }

        // ------------------------------------------------------------------ what comes down

        /// <summary>Drawn on past the end of its step, what is about to land is drawn on the ground at most, not in it (and out of it again the next frame).</summary>
        [Test]
        public void WhatComesDown_IsNotDrawnInTheGround([Values(1.5f, 5f, 11f)] float speed,
            [Values(GranularSolver.Mass, GranularSolver.Spray, GranularSolver.Homing)] byte kind, [Values("level", "slope")] string shape,
            [Values(false, true)] bool shy)
        {
            var g = Ground(shape);
            var grains = Solver(g);
            grains.Restitution = 0f;
            const int many = 60;
            for (var i = 0; i < many; i++)
            {
                float x = 4f + i % 10 * 0.8f, z = 4f + i / 10 * 1.3f;
                var k = grains.Add(new Vector3(x, Top(g, x, z) + 0.5f + i * 0.013f + speed * 0.05f, z), Vector3.down * speed, Clay, kind, 0.05f + i % 7 * 0.01f, 20f,
                    kind == GranularSolver.Mass ? 8 : 0);
                if (kind != GranularSolver.Homing) continue;
                var all = grains.Particles;
                var p = all[k];
                p.Flags |= GranularSolver.FlagHeave;
                p.Age = -5f;
                all[k] = p;
            }

            var host = new Host(grains, Uneven, shy);
            float[] drawn = new float[many], low = new float[many]; // (the frame before: how high it was drawn, how high the step had brought it)
            var landed = new bool[many];
            int dips = 0, frames = 0;
            var worst = 0f;
            while (host.Time < 0.9f)
            {
                host.Frame(_ =>
                {
                    for (var k = 0; k < many; k++)
                    {
                        var p = grains.Particles[k];
                        if ((p.Flags & (GranularSolver.FlagLanded | GranularSolver.FlagAsleep)) != 0)
                        {
                            low[k] = 0f; // (going into the ground now)
                            continue;
                        }

                        // Drawn between where the two steps brought it, or at most as deep as the deeper of them: that is where the ground stopped it.
                        var deep = math.min(low[k], p.Position.y) - drawn[k];
                        if (frames > 0 && low[k] > 0f)
                        {
                            if (deep > 0.004f) dips++;
                            worst = math.max(worst, deep);
                        }

                        drawn[k] = grains.Instances[k].Position.y + (kind == GranularSolver.Mass ? p.Position.y - Unmoved(grains, k) : 0f);
                        low[k] = p.Position.y;
                        // (As far as the solver knew the way to be free it was not in the ground, whatever then became of it.)
                        if (low[k] - drawn[k] < p.Flat - 1f + 1e-4f) drawn[k] = math.max(drawn[k], low[k]);
                        landed[k] |= (p.Flags & GranularSolver.FlagContact) != 0;
                    }

                    frames++;
                });
            }

            var down = 0;
            foreach (var l in landed) if (l) down++;
            Assert.Greater(down, many * 0.9f, "they came down");
            Assert.AreEqual(0, dips, $"times one of {many} was drawn deeper than the ground lets it come (the deepest by {worst * 1000f:F0} mm)");
        }

        /// <summary>
        /// What bounces is drawn on the way it went: down to the ground and up from it. (Back from where a step has brought it by the speed it has there, one on
        /// its way up again was drawn as deep in the ground as it was high over it.)
        /// </summary>
        [Test]
        public void WhatBounces_IsDrawnOverTheGround([Values(3f, 6f, 10f)] float speed, [Values(GranularSolver.Mass, GranularSolver.Spray, GranularSolver.Homing)] byte kind)
        {
            var g = Ground("level");
            var grains = Solver(g);
            grains.Restitution = 0.6f;
            const int many = 60;
            for (var i = 0; i < many; i++)
            {
                float x = 4f + i % 10 * 0.8f, z = 4f + i / 10 * 1.3f;
                var k = grains.Add(new Vector3(x, Top(g, x, z) + 0.4f + i * 0.013f, z), Vector3.down * speed, Clay, kind, 0.05f + i % 7 * 0.01f, 20f, kind == GranularSolver.Mass ? 8 : 0);
                if (kind != GranularSolver.Homing) continue;
                var all = grains.Particles;
                var p = all[k];
                p.Flags |= GranularSolver.FlagHeave;
                p.Age = -5f;
                all[k] = p;
            }

            // Where each lies in the end is where its ground is.
            var rest = Solver(g);
            for (var i = 0; i < many; i++)
            {
                var p = grains.Particles[i];
                rest.Add(p.Position, Vector3.zero, Clay, GranularSolver.Mass, p.Radius, 100f, 8);
            }

            for (var t = 0f; t < 1.5f; t += 1f / 60f) rest.Step(1f / 60f, default, false);
            var host = new Host(grains, Uneven);
            int up = 0, deep = 0;
            var deepest = 0f;
            while (host.Time < 0.6f)
            {
                host.Frame(_ =>
                {
                    for (var i = 0; i < many; i++)
                    {
                        var p = grains.Particles[i];
                        if ((p.Flags & GranularSolver.FlagLanded) != 0) continue; // (a crumb that has come to lie goes into the ground)
                        if (p.Velocity.y > 0.8f) up++;
                        var y = grains.Instances[i].Position.y + (kind == GranularSolver.Mass ? p.Position.y - Unmoved(grains, i) : 0f);
                        var under = rest.Particles[i].Position.y - y;
                        // (The substep in which it struck brought it so deep before it was turned round: it is swept, but not to a hair.)
                        if (under > 0.012f) deep++;
                        deepest = math.max(deepest, under);
                    }
                });
            }

            Assert.Greater(up, many, "(they bounced)");
            Assert.AreEqual(0, deep, $"times one of {many} was drawn in the ground (the deepest {deepest * 1000f:F0} mm)");
        }

        /// <summary>How high a grain is drawn when it is drawn where its step has brought it: a small clod sits down a little onto what carries it.</summary>
        private static float Unmoved(GranularSolver grains, int k)
        {
            var p = grains.Particles[k];
            return p.Position.y - GranularSolver.SitDown(GranularSolver.SizeFactor(p.Seed), p.Radius);
        }

        // ------------------------------------------------------------------ taken out of the middle of the list

        /// <summary>Grains taken away after the step (a scoop takes what lies where it bites): each of the others is still told to the renderer as itself.</summary>
        [Test]
        public void GrainsAbsorbedAfterTheStep_LeaveTheOthersDrawnAsThemselves([Values(0.3f, 0.45f, 0.6f)] float radius, [Values(0.8f, 1.6f)] float at)
        {
            var g = Ground("level");
            var grains = Solver(g);
            var middle = new Vector3(8f, 5.2f, 8f);
            grains.EmitVolume(middle, Vector3.one * 0.7f, Vector3.down, 0.4f, Clay, 3000, 0, 0);
            var host = new Host(grains, Uneven);
            var checkedOnce = false;
            while (!checkedOnce)
            {
                host.Frame(_ =>
                {
                    if (host.Time < at) return;
                    checkedOnce = true;
                    var before = grains.Count;
                    grains.AbsorbWithin(new Vector3(8.2f, 4.5f, 8f), radius);
                    Assert.Less(grains.Count, before, "(some were taken)");
                    Assert.Greater(grains.Count, 20, "(some are left)");
                    var wrong = 0;
                    for (var i = 0; i < grains.Count; i++)
                    {
                        var p = grains.Particles[i];
                        var d = grains.Instances[i];
                        if (math.distance(d.Position, p.Position) > p.Radius + 0.12f || (d.Packed >> 16 & 255u) != p.Seed) wrong++;
                    }

                    Assert.AreEqual(0, wrong, $"of {grains.Count} grains left so many are drawn as another");
                });
            }
        }

        // ------------------------------------------------------------------ crumbs on ground that is being redrawn

        /// <summary>A crumb lying on ground whose drawn faces change under it (dug beside, eased, its triangle another one each frame) does not shake.</summary>
        [Test]
        public void ACrumbThatLies_DoesNotShakeOnRestlessGround([Values("level", "slope")] string shape, [Values(20f, 35f, 50f)] float swing)
        {
            var g = Ground(shape);
            var grains = Solver(g);
            const int many = 60;
            for (var i = 0; i < many; i++)
            {
                float x = 4f + i % 10 * 0.8f, z = 4f + i / 10 * 1.3f;
                grains.Add(new Vector3(x, Top(g, x, z) + 0.25f, z), Vector3.zero, Clay, GranularSolver.Spray, 0.012f + i * 0.0004f, 0.2f, 0);
            }

            var random = new Unity.Mathematics.Random(3);
            var host = new Host(grains, Uneven);
            var was = new Dictionary<int, float3>();
            int jumps = 0, looks = 0, frame = 0;
            var worst = 0f;
            while (grains.Count > 0 && host.Time < 3f)
            {
                host.Frame(dt =>
                {
                    frame++;
                    var now = new Dictionary<int, float3>();
                    var all = grains.Particles;
                    for (var i = 0; i < grains.Count; i++)
                    {
                        var p = all[i];
                        var name = math.asint(p.Radius); // (each has a size of its own, and keeps it)
                        var at = grains.Instances[i].Position;
                        if ((p.Flags & GranularSolver.FlagLanded) == 0) continue;
                        now[name] = at;
                        if (was.TryGetValue(name, out var before))
                        {
                            // (Aside and up it goes no faster than a grain that settles, 40 cm a second; down after ground that has sunk, 110. A frame past its
                            // step's end has it go on to what the host said last: if that says something else by then, it goes back that way.)
                            var moved = at - before;
                            var time = dt + 2f * host.WasOver;
                            var far = math.max(math.length(moved.xz), moved.y) - 0.4f * time;
                            far = math.max(far, -moved.y - 1.1f * time);
                            looks++;
                            if (far > 0.006f) jumps++;
                            worst = math.max(worst, far);
                        }

                        // What the host says of the ground: another face every few frames.
                        if (frame % 3 != 0) continue;
                        var tilt = quaternion.AxisAngle(random.NextFloat3Direction(), math.radians(swing));
                        p.Normal = math.rotate(tilt, new float3(0f, 1f, 0f));
                        p.To = p.Position - new float3(0f, p.Radius, 0f) + (random.NextFloat3() - 0.5f) * 0.05f;
                        p.Flags |= GranularSolver.FlagHasTo;
                        all[i] = p;
                    }

                    was = now;
                });
            }

            Assert.Greater(looks, 1000, "(crumbs lay and were watched)");
            Assert.AreEqual(0, jumps, $"jumps in {looks} looks at crumbs that lay (the farthest {worst * 1000f:F0} mm more in a frame than a grain that settles goes)");
        }

        /// <summary>A state captured by a version before 0.4.2 says nothing of where a crumb that lies is drawn. Put back, it is drawn where it lies.</summary>
        [Test]
        public void ACrumbOfAnOlderState_IsDrawnWhereItLies([Values("level", "slope")] string shape, [Values(0.15f, 0.4f)] float lay)
        {
            var g = Ground(shape);
            var grains = Solver(g);
            for (var i = 0; i < 40; i++)
            {
                float x = 5f + i % 10 * 0.6f, z = 5f + i / 10 * 1.3f;
                grains.Add(new Vector3(x, Top(g, x, z) + 0.25f, z), Vector3.zero, Clay, GranularSolver.Spray, 0.012f + i * 0.0004f, 0.2f, 0);
            }

            var host = new Host(grains, Uneven);
            while (host.Time < 0.4f + lay) host.Frame(_ => { });
            var all = grains.Particles;
            for (var i = 0; i < grains.Count; i++)
            {
                var p = all[i];
                p.DrawnTo = p.DrawnNormal = float3.zero; // (as it left them)
                all[i] = p;
            }

            var after = Solver(g);
            Assert.IsTrue(after.Restore(grains.Capture()), "(the state is put back)");
            host = new Host(after, Uneven);
            int looks = 0, away = 0;
            var worst = 0f;
            for (var frame = 0; frame < 6; frame++)
            {
                host.Frame(_ =>
                {
                    for (var i = 0; i < after.Count; i++)
                    {
                        var p = after.Particles[i];
                        if ((p.Flags & GranularSolver.FlagLanded) == 0) continue;
                        var far = math.distance(after.Instances[i].Position, p.Position);
                        looks++;
                        if (far > p.Radius * 2f + 0.02f) away++;
                        worst = math.max(worst, far);
                    }
                });
            }

            Assert.Greater(looks, 60, "(crumbs lay and were looked at)");
            Assert.AreEqual(0, away, $"in {looks} looks: crumbs drawn away from where they lie (at most {worst:F2} m)");
        }

        /// <summary>The ground is dug from under crumbs that have begun to go into it: they fall as flat as they had gone. None is whole again, none jumps.</summary>
        [TestCase(0.45f)]
        [TestCase(0.65f)]
        [TestCase(0.85f)]
        public void ACrumbWhoseGroundGoes_FallsAsFlatAsItHadGone(float lay)
        {
            var g = Ground("level");
            var grains = Solver(g);
            grains.Restitution = 0f; // (none is thrown up again where it lands)
            const int many = 40;
            for (var i = 0; i < many; i++)
            {
                float x = 7f + i % 8 * 0.25f, z = 7f + i / 8 * 0.4f, radius = 0.012f + i * 0.0004f;
                grains.Add(new Vector3(x, Top(g, x, z) + radius + 0.01f, z), Vector3.zero, Clay, GranularSolver.Spray, radius, 0.1f, 0);
            }

            var host = new Host(grains, Uneven);
            var was = new Dictionary<int, (float melted, float3 at)>();
            bool dug = false;
            int fell = 0, back = 0, hops = 0;
            float mostBack = 0f, highest = 0f;
            while (grains.Count > 0 && host.Time < 5f)
            {
                if (!dug && host.Time > 0.15f + lay)
                {
                    dug = true;
                    fell = grains.Count;
                    grains.Wait();
                    for (var y = 6; y < H; y++)
                    for (var z = 8; z < 24; z++)
                    for (var x = 8; x < 24; x++)
                        g.Density[g.Index(x, y, z)] = 0;
                    Draw(g);
                }

                host.Frame(dt =>
                {
                    var now = new Dictionary<int, (float, float3)>();
                    for (var i = 0; i < grains.Count; i++)
                    {
                        var p = grains.Particles[i];
                        var d = grains.Instances[i];
                        var name = math.asint(p.Radius);
                        now[name] = (d.Melted, d.Position);
                        if (!was.TryGetValue(name, out var before)) continue;
                        var less = before.melted - d.Melted;
                        // (One that comes down fast into the ground is lifted out of it, some 25 cm a second.)
                        var up = math.max(d.Position.y - before.at.y, math.distance(d.Position.xz, before.at.xz)) - 0.3f * (dt + 2f * host.WasOver);
                        if (less > 0.02f) back++;
                        if (up > 0.006f) hops++;
                        mostBack = math.max(mostBack, less);
                        highest = math.max(highest, up);
                    }

                    was = now;
                });
            }

            Assert.AreEqual(many, fell, "(all of them still lay when it was dug)");
            Assert.AreEqual(0, back, $"crumbs that were less flat than the frame before (at most by {mostBack:P0})");
            Assert.AreEqual(0, hops, $"crumbs that jumped up or aside (at most {highest * 1000f:F0} mm more in a frame than they may)");
            Assert.AreEqual(0, grains.Count, "and all of them go in the end");
        }
    }
}
