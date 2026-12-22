using System.Collections.Generic;
using NUnit.Framework;
using Unity.Collections;
using Unity.Jobs;
using Unity.Mathematics;
using UnityEngine;
using Loam;

namespace Loam.Tests
{
    /// <summary>
    /// The finer ground that is drawn (<see cref="TerrainRefineJob"/>): softer edges between faces, light that matches the
    /// shape, no gap between chunks however finely each is split, never far from the ground that is touched, and untouched
    /// ground left alone.
    /// </summary>
    public class TerrainRefineTests
    {
        private const int Size = 48, Chunk = 16, Chunks = 3, All = Chunks * Chunks * Chunks;
        private const float Vs = 0.5f;
        private static readonly int[] Hardness = { 1, 1, 1, 1, 1, 1, 1, 1 };
        private static readonly bool[] Granular = { true, true, true, true, true, true, true, true };

        private struct Face
        {
            public Vector3 A, B, C, Na, Nb, Nc;
            public Vector3 FromA, FromB, FromC;
            public Vector3 Cross => Vector3.Cross(B - A, C - A);
            public Vector3 Middle => (A + B + C) / 3f;
        }

        private sealed class World : System.IDisposable
        {
            public readonly VoxelGrid Grid = new VoxelGrid(Size, Size, Size, Vs);
            private readonly byte[] _was;
            private readonly NativeArray<Color32> _colors = new NativeArray<Color32>(new[] { new Color32(255, 255, 255, 255) }, Allocator.Persistent);
            private readonly NativeArray<byte> _intact = new NativeArray<byte>(Size * Size, Allocator.Persistent);
            private readonly NativeArray<float> _surface = new NativeArray<float>(Size * Size, Allocator.Persistent);
            private readonly TerrainEaseHistory _history = new TerrainEaseHistory(Chunk, All);

            private readonly ReliefTable _reliefs = new ReliefTable(new[]
            {
                GroundRelief.Soil, GroundRelief.Clay, GroundRelief.Rock, GroundRelief.Rock, GroundRelief.Rock, GroundRelief.Rock, GroundRelief.Rock, GroundRelief.Rock, GroundRelief.Spoil,
            });

            public World()
            {
                for (var z = 0; z < Size; z++)
                for (var x = 0; x < Size; x++)
                {
                    var h = 28f + Mathf.Sin(x * 0.21f) * 1.2f + Mathf.Cos(z * 0.17f);
                    var s = _surface;
                    s[z * Size + x] = h;
                    for (var y = 0; y < Size; y++)
                    {
                        var i = Grid.Index(x, y, z);
                        Grid.Density[i] = (byte)Mathf.Clamp(Mathf.RoundToInt((h - y) * 90f + 128f), 0, 255);
                        Grid.Material[i] = (byte)(y > 24 ? 0 : y > 18 ? 1 : 2);
                    }
                }

                _was = new byte[Grid.Length];
                for (var i = 0; i < Grid.Length; i++) _was[i] = Grid.Density[i];
            }

            /// <summary>Every chunk as it is touched, and as it is drawn at these levels.</summary>
            public void Draw(System.Func<int3, int> level, float relief, float now, List<Face> coarse, List<Face> fine)
            {
                var intact = _intact;
                for (var z = 0; z < Size; z++)
                for (var x = 0; x < Size; x++)
                {
                    var whole = true;
                    for (var y = (int)_surface[z * Size + x] - 1; y < Size && whole; y++) whole = Grid.Density[Grid.Index(x, y, z)] == _was[Grid.Index(x, y, z)];
                    intact[z * Size + x] = (byte)(whole ? 1 : 0);
                }

                var origins = new NativeArray<int3>(All, Allocator.TempJob);
                var levels = new NativeArray<byte>(All, Allocator.TempJob);
                var slots = new NativeArray<int>(All, Allocator.TempJob);
                var around = TerrainEaseHistory.NoneAround(All, Allocator.TempJob);
                _history.Begin();
                for (var i = 0; i < All; i++)
                {
                    var c = new int3(i % Chunks, i / (Chunks * Chunks), i / Chunks % Chunks);
                    origins[i] = c * Chunk;
                    levels[i] = (byte)level(c);
                    slots[i] = _history.Slot(i, now);
                }

                for (var i = 0; i < All; i++)
                for (var dy = -1; dy <= 1; dy++)
                for (var dz = -1; dz <= 1; dz++)
                for (var dx = -1; dx <= 1; dx++)
                {
                    var o = origins[i] / Chunk + new int3(dx, dy, dz);
                    if (math.any(o < 0) || math.any(o >= Chunks)) continue;
                    around[i * TerrainEaseHistory.Around + TerrainEaseHistory.AroundIndex(dx, dy, dz)] = _history.Peek((o.y * Chunks + o.z) * Chunks + o.x);
                }

                var counts = new NativeArray<int>(All, Allocator.TempJob);
                var bounds = new NativeArray<float3x2>(All, Allocator.TempJob);
                var dug = new NativeArray<byte>(All, Allocator.TempJob);
                var touched = Meshes();
                var drawn = Meshes();
                var data = Mesh.AllocateWritableMeshData(All);
                new SurfaceNetsJob
                {
                    HistoryAround = around, HistorySlots = slots, HistoryWhich = _history.Which, HistoryFrom = _history.From, HistoryTo = _history.To,
                    HistoryFromLook = _history.FromLook, HistoryToLook = _history.ToLook, Now = now,
                    Vertex = Grid.NativeVertex, Density = Grid.NativeDensity, Material = Grid.NativeMaterial, Loose = Grid.NativeLoose, Detail = 1f, MaterialColors = _colors,
                    ChunkOrigins = origins, SizeX = Size, SizeY = Size, SizeZ = Size, ChunkSize = Chunk, VoxelSize = Vs, Output = data, IndexCounts = counts, Bounds = bounds,
                }.Schedule(All, 1).Complete();
                for (var i = 0; i < All; i++) _history.Wrote(slots[i]);
                Mesh.ApplyAndDisposeWritableMeshData(data, touched);
                using (var input = Mesh.AcquireReadOnlyMeshData(touched))
                {
                    data = Mesh.AllocateWritableMeshData(All);
                    new TerrainRefineJob
                    {
                        Input = input, Output = data, ChunkOrigins = origins, Vertex = Grid.NativeVertex, Intact = _intact, Surface = _surface, Levels = levels,
                        Reliefs = _reliefs, SizeX = Size, SizeY = Size, SizeZ = Size, ChunkSize = Chunk, ChunksX = Chunks, ChunksY = Chunks, ChunksZ = Chunks,
                        VoxelSize = Vs, Relief = relief, Bounds = bounds, Dug = dug,
                    }.Schedule(All, 1).Complete();
                    Mesh.ApplyAndDisposeWritableMeshData(data, drawn);
                }

                for (var i = 0; i < All; i++)
                {
                    var o = (Vector3)(float3)origins[i] * Vs;
                    Read(touched[i], o, coarse);
                    Read(drawn[i], o, fine);
                    Object.DestroyImmediate(touched[i]);
                    Object.DestroyImmediate(drawn[i]);
                }

                origins.Dispose(); levels.Dispose(); slots.Dispose(); around.Dispose(); counts.Dispose(); bounds.Dispose(); dug.Dispose();
            }

            private static Mesh[] Meshes()
            {
                var m = new Mesh[All];
                for (var i = 0; i < All; i++) m[i] = new Mesh();
                return m;
            }

            private static void Read(Mesh m, Vector3 origin, List<Face> into)
            {
                if (into == null) return;
                var v = m.vertices;
                var n = m.normals;
                var t = m.triangles;
                var from = new List<Vector4>();
                m.GetUVs(2, from);
                for (var i = 0; i < t.Length; i += 3)
                    into.Add(new Face
                    {
                        A = v[t[i]] + origin, B = v[t[i + 1]] + origin, C = v[t[i + 2]] + origin, Na = n[t[i]], Nb = n[t[i + 1]], Nc = n[t[i + 2]],
                        FromA = (Vector3)from[t[i]] + origin, FromB = (Vector3)from[t[i + 1]] + origin, FromC = (Vector3)from[t[i + 2]] + origin,
                    });
            }

            public void Dispose()
            {
                Grid.Dispose();
                _colors.Dispose();
                _intact.Dispose();
                _surface.Dispose();
                _history.Dispose();
                _reliefs.Dispose();
            }
        }

        // The hole lies across the corner where eight chunks meet (16, 16 → 32, 32 in cells).
        private static readonly Vector3 Middle = new Vector3(31f, 27f, 31f);

        private static void Dig(VoxelGrid g, string what)
        {
            var removed = new int[8];
            var rng = new System.Random(7);
            switch (what)
            {
                case "pit":
                    for (var i = 0; i < 260; i++)
                    {
                        var at = Middle + new Vector3(((float)rng.NextDouble() - 0.5f) * 7f, 1f - i / 45f, ((float)rng.NextDouble() - 0.5f) * 7f);
                        VoxelEditor.Scoop(g, at, Vector3.down, 1.3f, 1f, 900, 9, Hardness, removed);
                    }

                    break;
                case "wall":
                    for (var y = 14; y < 34; y++)
                    for (var z = 24; z < 40; z++)
                    for (var x = 25; x < 40; x++) g.Density[g.Index(x, y, z)] = 0;
                    break;
                case "crater":
                    VoxelEditor.Blast(g, Middle, 7f, 99, Vector3.zero, 0f, Hardness);
                    break;
                case "heap":
                    var touched = new List<int>();
                    for (var i = 0; i < 900; i++)
                    {
                        var r = Mathf.Sqrt((float)rng.NextDouble()) * 6f;
                        var a = (float)rng.NextDouble() * 6.283f;
                        int x = Mathf.RoundToInt(31 + Mathf.Cos(a) * r), z = Mathf.RoundToInt(31 + Mathf.Sin(a) * r), y = 45;
                        while (y > 1 && g.Density[g.Index(x, y - 1, z)] >= 200) y++;
                        while (y > 1 && g.Density[g.Index(x, y - 1, z)] < 200) y--;
                        if (y < 28f + 6f - r) VoxelEditor.Deposit(g, Granular, g.Index(x, y, z), 0, 200, touched);
                    }

                    break;
                case "crust": // a roof a cell or two thick over a hollow
                    for (var y = 20; y < 27; y++)
                    for (var z = 25; z < 38; z++)
                    for (var x = 25; x < 38; x++) g.Density[g.Index(x, y, z)] = 0;
                    break;
            }
        }

        private static bool Inner(Vector3 p) => p.x > 5f && p.z > 5f && p.x < 19f && p.z < 19f;

        private static (long, long, long) Key(Vector3 p) => (Bits(p.x), Bits(p.y), Bits(p.z));
        private static long Bits(float f) => System.BitConverter.SingleToInt32Bits(f == 0f ? 0f : f);

        /// <summary>The mean angle (°) by which neighbouring faces of the dug ground turn, by the length of their edges.</summary>
        private static float Kink(List<Face> faces)
        {
            var edges = new Dictionary<((long, long, long), (long, long, long)), Vector3>();
            float sum = 0f, weight = 0f;
            foreach (var f in faces)
            {
                if (!Inner(f.Middle) || f.Cross.sqrMagnitude < 1e-12f) continue;
                var n = f.Cross.normalized;
                foreach (var (a, b) in new[] { (f.A, f.B), (f.B, f.C), (f.C, f.A) })
                {
                    if (edges.TryGetValue((Key(b), Key(a)), out var other))
                    {
                        var w = (a - b).magnitude;
                        sum += Vector3.Angle(n, other) * w;
                        weight += w;
                    }

                    edges[(Key(a), Key(b))] = n;
                }
            }

            return sum / weight;
        }

        [TestCase("pit")]
        [TestCase("wall")]
        [TestCase("crater")]
        public void FacesOfDugGround_TurnSofterFromOneToTheNext(string what)
        {
            using var w = new World();
            Dig(w.Grid, what);
            List<Face> coarse = new List<Face>(), fine = new List<Face>();
            w.Draw(_ => 4, 0f, 0f, coarse, fine);
            float was = Kink(coarse), now = Kink(fine);
            Assert.Greater(was, 3f, $"{what}: the coarse ground has corners to soften");
            Assert.Less(now, was * 0.65f, $"{what}: neighbouring faces turn {now:0.0}° on average, the coarse ones {was:0.0}°");
        }

        /// <summary>The mean angle (°) between a face and the light its corners give it.</summary>
        private static float LightOff(List<Face> faces)
        {
            float sum = 0f, weight = 0f;
            foreach (var f in faces)
            {
                var area = f.Cross.magnitude;
                if (area < 1e-6f || !Inner(f.Middle)) continue;
                sum += Vector3.Angle(f.Cross, f.Na + f.Nb + f.Nc) * area;
                weight += area;
            }

            return sum / weight;
        }

        [TestCase("pit", 1f)]
        [TestCase("wall", 0f)]
        [TestCase("heap", 1f)]
        [TestCase("crater", 0f)]
        public void DugGround_IsLitByTheShapeItIsDrawnWith(string what, float relief)
        {
            using var w = new World();
            Dig(w.Grid, what);
            List<Face> coarse = new List<Face>(), fine = new List<Face>();
            w.Draw(_ => 4, relief, 0f, coarse, fine);
            float was = LightOff(coarse), now = LightOff(fine);
            Assert.Less(now, was * 0.8f, $"{what}: light is {now:0.0}° off the faces, on the coarse ground {was:0.0}°");
        }

        [TestCase("pit", "all fine")]
        [TestCase("pit", "every chunk its own")]
        [TestCase("wall", "every chunk its own")]
        [TestCase("crater", "every chunk its own")]
        [TestCase("heap", "every chunk its own")]
        [TestCase("crater", "easing")]
        [TestCase("pit", "easing")]
        public void BetweenChunks_ThereIsNoGap(string what, string how)
        {
            using var w = new World();
            var easing = how == "easing";
            int Level(int3 c) => how == "all fine" ? 4 : 1 << ((c.x + c.y * 2 + c.z) % 3);
            if (easing) w.Draw(Level, 1f, 100f, null, null);
            Dig(w.Grid, what);
            var fine = new List<Face>();
            w.Draw(Level, 1f, 101f, null, fine);
            // Each edge between two drawn points has a face on either side: an odd number of them is a gap. (Not by their
            // winding: the mesher turns a folded quad round, see QuadCut. A point is where it comes from and where it goes.)
            var walked = new Dictionary<(((long, long, long), (long, long, long)), ((long, long, long), (long, long, long))), int>();
            var moving = 0;
            foreach (var f in fine)
            {
                (Vector3 p, Vector3 from)[] v = { (f.A, f.FromA), (f.B, f.FromB), (f.C, f.FromC) };
                for (var i = 0; i < 3; i++)
                {
                    var (p, pf) = v[i];
                    var (q, qf) = v[(i + 1) % 3];
                    if ((p - pf).sqrMagnitude > 1e-6f) moving++;
                    var a = (Key(p), Key(pf));
                    var b = (Key(q), Key(qf));
                    var edge = walked.ContainsKey((b, a)) ? (b, a) : (a, b);
                    walked[edge] = walked.TryGetValue(edge, out var n) ? n + 1 : 1;
                }
            }

            if (easing) Assert.Greater(moving, 500, "the ground is on the move");
            var open = 0;
            var where = "";
            foreach (var e in walked)
            {
                if (e.Value % 2 == 0) continue;
                var (x, y, z) = e.Key.Item1.Item1;
                var p = new Vector3(System.BitConverter.Int32BitsToSingle((int)x), System.BitConverter.Int32BitsToSingle((int)y), System.BitConverter.Int32BitsToSingle((int)z));
                if (!Inner(p)) continue; // (the world's rim is open)
                open++;
                if (open < 5) where += p.ToString("F3") + " ";
            }

            Assert.Greater(fine.Count, 5000, "the ground is drawn");
            Assert.AreEqual(0, open, $"{what}, {how}: {open} edges have a face on one side only, at {where}");
        }

        private static float Distance(Vector3 p, in Face f)
        {
            Vector3 ab = f.B - f.A, ac = f.C - f.A, ap = p - f.A;
            float d1 = Vector3.Dot(ab, ap), d2 = Vector3.Dot(ac, ap);
            if (d1 <= 0f && d2 <= 0f) return ap.magnitude;
            var bp = p - f.B;
            float d3 = Vector3.Dot(ab, bp), d4 = Vector3.Dot(ac, bp);
            if (d3 >= 0f && d4 <= d3) return bp.magnitude;
            var vc = d1 * d4 - d3 * d2;
            if (vc <= 0f && d1 >= 0f && d3 <= 0f) return (p - (f.A + ab * (d1 / (d1 - d3)))).magnitude;
            var cp = p - f.C;
            float d5 = Vector3.Dot(ab, cp), d6 = Vector3.Dot(ac, cp);
            if (d6 >= 0f && d5 <= d6) return cp.magnitude;
            var vb = d5 * d2 - d1 * d6;
            if (vb <= 0f && d2 >= 0f && d6 <= 0f) return (p - (f.A + ac * (d2 / (d2 - d6)))).magnitude;
            var va = d3 * d6 - d5 * d4;
            if (va <= 0f && d4 - d3 >= 0f && d5 - d6 >= 0f) return (p - (f.B + (f.C - f.B) * ((d4 - d3) / (d4 - d3 + d5 - d6)))).magnitude;
            var s = 1f / (va + vb + vc);
            return (p - (f.A + ab * (vb * s) + ac * (vc * s))).magnitude;
        }

        /// <summary>How far drawn ground is from the ground that is touched: the mean and the farthest (m).</summary>
        [TestCase("pit")]
        [TestCase("wall")]
        [TestCase("heap")]
        [TestCase("crust")]
        [TestCase("crater")]
        public void WhatIsDrawn_StaysCloseToWhatIsTouched(string what)
        {
            using var w = new World();
            Dig(w.Grid, what);
            List<Face> coarse = new List<Face>(), fine = new List<Face>();
            w.Draw(_ => 4, 1f, 0f, coarse, fine);
            var near = new Dictionary<Vector3Int, List<int>>();
            for (var i = 0; i < coarse.Count; i++)
            {
                var f = coarse[i];
                var lo = Vector3Int.FloorToInt((Vector3.Min(f.A, Vector3.Min(f.B, f.C)) - Vector3.one * 0.12f) * 2f);
                var hi = Vector3Int.FloorToInt((Vector3.Max(f.A, Vector3.Max(f.B, f.C)) + Vector3.one * 0.12f) * 2f);
                for (var y = lo.y; y <= hi.y; y++)
                for (var z = lo.z; z <= hi.z; z++)
                for (var x = lo.x; x <= hi.x; x++)
                {
                    var c = new Vector3Int(x, y, z);
                    if (!near.TryGetValue(c, out var list)) near[c] = list = new List<int>();
                    list.Add(i);
                }
            }

            float sum = 0f, most = 0f;
            var n = 0;
            foreach (var f in fine)
            {
                if (!Inner(f.Middle)) continue;
                var best = 1f;
                if (near.TryGetValue(Vector3Int.FloorToInt(f.A * 2f), out var list))
                    foreach (var i in list) best = Mathf.Min(best, Distance(f.A, coarse[i]));
                sum += best;
                most = Mathf.Max(most, best);
                n++;
            }

            TestContext.WriteLine($"{what}: mean {sum / n * 100f:0.0} cm, most {most * 100f:0.0} cm");
            Assert.Less(most, 0.0305f, $"{what}: the farthest");
            Assert.Less(sum / n, 0.015f, $"{what}: on average");
        }

        [TestCase("pit")]
        [TestCase("crater")]
        [TestCase("heap")]
        [TestCase("crust")]
        public void NoFaceIsTurnedIntoTheGround(string what)
        {
            using var w = new World();
            Dig(w.Grid, what);
            List<Face> coarse = new List<Face>(), fine = new List<Face>();
            w.Draw(_ => 4, 1f, 0f, coarse, fine);
            float Turned(List<Face> faces)
            {
                float turned = 0f, all = 0f;
                foreach (var f in faces)
                {
                    if (!Inner(f.Middle)) continue;
                    var a = f.Cross.magnitude;
                    all += a;
                    if (Vector3.Dot(f.Cross, f.Na + f.Nb + f.Nc) < 0f) turned += a;
                }

                return turned / all;
            }

            float was = Turned(coarse), now = Turned(fine);
            Assert.LessOrEqual(now, was + 0.0005f, $"{what}: {now:P3} of the drawn ground faces away from its own light, of the coarse {was:P3}");
        }

        [Test]
        public void UntouchedGround_IsDrawnAsItWas()
        {
            using var w = new World();
            List<Face> coarse = new List<Face>(), fine = new List<Face>();
            w.Draw(_ => 4, 1f, 0f, coarse, fine);
            Assert.AreEqual(coarse.Count, fine.Count, "not split");
            for (var i = 0; i < coarse.Count; i++) Assert.AreEqual(0f, (coarse[i].A - fine[i].A).magnitude, 1e-5f, "nor moved");
        }

        /// <summary>The package's own view: finer to look at where it was dug, the same to touch, and gone with it.</summary>
        [TestCase(1)]
        [TestCase(2)]
        [TestCase(4)]
        public void GroundView_DrawsDugGroundFiner_AndCollidesPlainly(int fineness)
        {
            using var w = new World();
            for (var z = 0; z < Size; z++)
            for (var x = 0; x < Size; x++)
            {
                w.Grid.Surface[z * Size + x] = 28f;
                for (var y = 0; y < Size; y++) w.Grid.Density[w.Grid.Index(x, y, z)] = VoxelGrid.SurfaceDensity(28f, y);
            }

            Dig(w.Grid, "crater");
            var go = new GameObject("view");
            var view = go.AddComponent<GroundView>();
            view.Fineness = fineness;
            view.Show(w.Grid, new GroundPalette(new[] { new GroundMaterial { Name = "Soil", Hardness = 1, Relief = GroundRelief.Soil }, new GroundMaterial { Name = "Clay", Hardness = 1 }, new GroundMaterial { Name = "Rock", Hardness = 1, Relief = GroundRelief.Rock } }));
            int drawn = 0, touched = 0;
            foreach (var c in go.GetComponentsInChildren<MeshCollider>())
            {
                if (c.sharedMesh != null) touched += c.sharedMesh.vertexCount;
                var m = c.GetComponent<MeshFilter>().sharedMesh;
                if (c.sharedMesh != null) drawn += m.vertexCount;
            }

            view.Hide();
            Object.DestroyImmediate(go);
            Assert.Greater(touched, 1000);
            if (fineness == 1) Assert.AreEqual(touched, drawn, "one mesh for both");
            else Assert.Greater(drawn, touched * (fineness == 4 ? 1.8f : 1.2f), $"{fineness}: the crater is split");
        }
    }
}
