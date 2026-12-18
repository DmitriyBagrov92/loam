using System.Collections.Generic;
using NUnit.Framework;
using Unity.Mathematics;
using UnityEngine;
using Loam;

namespace Loam.Tests
{
    /// <summary>
    /// No face of the mesh is turned into the ground: whatever falls on the ground meets its faces from the front. Rounded
    /// (<see cref="SurfaceRelax"/>) and roughened (<see cref="TerrainDetail"/>: up to 8 cm on loose ground), the vertices
    /// of lumpy ground — a crater's floor, a poured heap — may sink past a small step's edge: its side lay squashed in the
    /// floor beside it, and as wound it faced down into it a third of the time (<see cref="VoxelGrid.QuadCut"/> now cuts and
    /// turns such quads). And the top and the underside of a crust a cell thick were smoothed into each other and crossed:
    /// the crust was drawn inside out over most of it (<see cref="SurfaceRelax"/> now holds them apart). A body lying on
    /// fresh ground was pushed into it by such faces (a find on a crater's settling floor, pushed 3–5 cm under its surface
    /// every physics step, put back by the game and pushed in again), and a grain looking for the nearest face was told it
    /// was in the ground over it. 4 of 96 000 faces of a meadow were turned, 269 after a seismic blast.
    /// <para>
    /// Rays fall on the ground from above — straight down and slanting four ways — over the middle of a chunk; the first
    /// face each meets must face it. (Loam 0.3.4: 12 of 53 863 rays met a face from behind on two blasts' craters, 12 of
    /// 50 505 on a poured heap, 1 452 of 54 705 on a crust.) Ground broken at the scale of its cells — a blast in a heap's
    /// flank, a cluster of crumbs — can still draw a stray face the wrong way: a few rays in 50 000.
    /// </para>
    /// </summary>
    public class FoldedFaceTests
    {
        private const int Size = 40, From = 4, Chunk = 32;
        private const float Cell = 0.5f;
        private static readonly int[] Hardness = { 1, 1, 1, 1, 1, 1, 1, 1 };
        private static readonly bool[] Granular = { true, true, true, true, true, true, true, true };

        [TestCase("two blasts' craters, ejecta between", 8)]
        [TestCase("a heap poured cell by cell", 26)]
        [TestCase("a crust one cell thick over a hollow", 36)]
        [TestCase("a blast's crater in loose ground", 32)]
        [TestCase("a crater whose walls slumped a cell at a time", 8)]
        public void WhatFalls_MeetsEveryFaceFromTheFront(string ground, int seed)
        {
            var g = Ground(ground, seed);
            var colors = new[] { new Color32(200, 150, 100, 255) };
            var b = new MeshBuffers();
            SurfaceNetsMesher.Build(g, From, From, From, Chunk, colors, b, new int[SurfaceNetsMesher.CacheSize(Chunk)], 1f);
            g.Dispose();

            var faces = Faces(b, out var top, out var bottom);
            var rays = 0;
            var turned = 0;
            var where = new List<string>();
            // Only rays that meet the ground over the chunk's middle (three cells in from its sides): the mesh ends at
            // its sides, and a ray from above that stays inside meets the ground before anything else.
            const float inner = 3f * Cell, outer = (Chunk - 3) * Cell;
            Vector3[] falls = { Vector3.down, new Vector3(0.4f, -1f, 0f), new Vector3(-0.4f, -1f, 0f), new Vector3(0f, -1f, 0.4f), new Vector3(0f, -1f, -0.4f) };
            foreach (var fall in falls)
            {
                var dir = fall.normalized;
                for (var px = inner; px <= outer; px += Cell / 4f)
                for (var pz = inner; pz <= outer; pz += Cell / 4f)
                {
                    var origin = new Vector3(px, top + 0.1f, pz);
                    if (!faces.First(origin, dir, out var hit, out var front)) continue;
                    if (hit.x < inner || hit.x > outer || hit.z < inner || hit.z > outer) continue;
                    rays++;
                    if (front) continue;
                    turned++;
                    if (where.Count < 5) where.Add($"{hit / Cell + new Vector3(From, From, From)} falling {fall}");
                }
            }

            Assert.Greater(b.Indices.Count / 3, 1000, $"{ground}: the mesh has its faces");
            Assert.Less(top, (Chunk - 2) * Cell, $"{ground}: the ground stays under the chunk's top (its faces close it)");
            Assert.Greater(rays, 10000, $"{ground}: the rays meet the ground");
            Assert.AreEqual(0, turned, $"{ground}: {turned} of {rays} falling rays met a face from behind first (turned into the ground), at {string.Join(", ", where)}");
        }

        /// <summary>
        /// Flat ground whose top lies on a layer of grid corners — ground settled to a cell's height, a blast's dust laid over
        /// a field: those corners hover round the iso, some solid and some not, and the surface steps a few centimetres up
        /// and down between two layers of cells. Seen slanting from every side — as a camera sees it, not only from above —
        /// each ray meets a face's front first. (Loam 0.3.5 before this: 132–300 of 340 000 rays met a face from behind,
        /// and the ground was seen through in slits — a step's side, turned to face up because it lay tilted, faced away from
        /// a ray coming in under the step's lip; and the relief pushed a step's vertices past each other.)
        /// </summary>
        [TestCase(0.15f, 0f, 1)]
        [TestCase(0.35f, 0f, 2)]
        [TestCase(0.6f, 0f, 3)]
        [TestCase(0.15f, 1f, 4)]
        [TestCase(0.35f, 1f, 5)]
        [TestCase(0.6f, 1f, 6)]
        public void FlatGroundOnACornerLayer_SeenSlanting_ShowsOnlyFronts(float share, float detail, int seed)
        {
            const int side = 32, layer = 12;
            var g = new VoxelGrid(side, 24, side, Cell);
            var random = new System.Random(seed);
            for (var y = 0; y < g.SizeY; y++)
            for (var z = 0; z < side; z++)
            for (var x = 0; x < side; x++)
            {
                var i = g.Index(x, y, z);
                g.Density[i] = (byte)(y < layer ? 255 - random.Next(60)
                    : y == layer ? (random.NextDouble() < share ? 130 + random.Next(80) : 108 + random.Next(20))
                    : y == layer + 1 ? 48 + random.Next(12) : 0);
                g.Loose[i] = GroundFlags.Loose;
            }

            var b = new MeshBuffers();
            SurfaceNetsMesher.Build(g, 0, 0, 0, side, new[] { new Color32(200, 150, 100, 255) }, b, new int[SurfaceNetsMesher.CacheSize(side)], detail);
            var mesh = new Walk(b, side);
            const float inner0 = 4f, inner1 = side - 4f;
            float[] elevations = { 10f, 20f, 35f, 60f, 90f };
            int rays = 0, behind = 0;
            var where = new List<string>();
            for (var x = inner0 + 0.25f; x < inner1; x += 0.5f)
            for (var z = inner0 + 0.25f; z < inner1; z += 0.5f)
            {
                // Aimed at the top from as far back as the air reaches (eight cells at most).
                var target = new Vector3(x, layer + 1.5f, z);
                foreach (var elevation in elevations)
                for (var a = 0; a < (elevation >= 89f ? 1 : 8); a++)
                {
                    float el = elevation * Mathf.Deg2Rad, az = (a * 45f + 7f) * Mathf.Deg2Rad;
                    var dir = new Vector3(Mathf.Cos(el) * Mathf.Cos(az), -Mathf.Sin(el), Mathf.Cos(el) * Mathf.Sin(az));
                    var origin = target;
                    for (var s = 0.25f; s <= 8f; s += 0.25f)
                    {
                        var q = target - dir * s;
                        if (q.x < 1f || q.x > side - 2f || q.z < 1f || q.z > side - 2f || Density(g, q) >= 40f) break;
                        origin = q;
                    }

                    if (!mesh.First(origin, dir, out var hit, out var front)) continue;
                    if (hit.x < inner0 || hit.x > inner1 || hit.z < inner0 || hit.z > inner1) continue;
                    if (!front && mesh.First(origin, Vector3.up, out _, out var up) && !up) continue; // (it started under a bump of the relief)
                    rays++;
                    if (front) continue;
                    behind++;
                    if (where.Count < 5) where.Add($"{hit} looking {dir} ({elevation}°)");
                }
            }

            g.Dispose();
            Assert.Greater(rays, 50000, "the rays meet the ground");
            Assert.AreEqual(0, behind, $"{behind} of {rays} rays met a face from behind first (the ground seen through), at {string.Join(", ", where)}");
        }

        /// <summary>
        /// Flat ground with small bumps on it — a sample just solid (129–132 of 255) here and there over its top, as a blast's
        /// dust leaves them — seen low from every side. Rounded (<see cref="SurfaceRelax"/>), two bumps a cell or two apart
        /// pull each other's tops over: each reaches out past its foot, a lip a few millimetres thick over the ground beside
        /// it, its underside lying nearly flat and facing down — rightly, it is under the lip. Seen from under the lip, it is
        /// what the ray meets first. (Loam 0.3.5 before this turned such a side up, as it turns a step's side squashed flat
        /// in the floor, and a camera looking in low under the lip saw through the ground: 2 pixels in 4 frames of a blast
        /// filmed four times slower; 9–58 of 120 000 rays here.)
        /// </summary>
        [TestCase(0.1f, 0f, 1)]
        [TestCase(0.2f, 0f, 2)]
        [TestCase(0.3f, 0f, 3)]
        [TestCase(0.2f, 1f, 4)]
        public void BumpsOnFlatGround_SeenLow_ShowOnlyFronts(float share, float detail, int seed)
        {
            const int side = 32, layer = 12;
            var g = new VoxelGrid(side, 24, side, Cell);
            var random = new System.Random(seed);
            for (var y = 0; y < g.SizeY; y++)
            for (var z = 0; z < side; z++)
            for (var x = 0; x < side; x++)
            {
                var i = g.Index(x, y, z);
                g.Density[i] = (byte)(y < layer ? 255 - random.Next(60)
                    : y == layer ? 170 + random.Next(86)
                    : y == layer + 1 ? (random.NextDouble() < share ? 129 + random.Next(4) : 60 + random.Next(55))
                    : 0);
                g.Loose[i] = GroundFlags.Loose;
            }

            var b = new MeshBuffers();
            SurfaceNetsMesher.Build(g, 0, 0, 0, side, new[] { new Color32(200, 150, 100, 255) }, b, new int[SurfaceNetsMesher.CacheSize(side)], detail);
            var mesh = new Walk(b, side);
            const float inner0 = 4f, inner1 = side - 4f;
            float[] elevations = { 4f, 7f, 10f, 13f, 16f, 20f, 30f, 45f, 90f };
            int rays = 0, behind = 0;
            var where = new List<string>();
            for (var x = inner0 + 0.25f; x < inner1; x += 0.5f)
            for (var z = inner0 + 0.25f; z < inner1; z += 0.5f)
            {
                var target = new Vector3(x, layer + 1.5f, z);
                foreach (var elevation in elevations)
                for (var a = 0; a < (elevation >= 89f ? 1 : 8); a++)
                {
                    float el = elevation * Mathf.Deg2Rad, az = (a * 45f + 7f) * Mathf.Deg2Rad;
                    var dir = new Vector3(Mathf.Cos(el) * Mathf.Cos(az), -Mathf.Sin(el), Mathf.Cos(el) * Mathf.Sin(az));
                    var origin = target;
                    for (var s = 0.25f; s <= 8f; s += 0.25f)
                    {
                        var q = target - dir * s;
                        if (q.x < 1f || q.x > side - 2f || q.z < 1f || q.z > side - 2f || Density(g, q) >= 40f) break;
                        origin = q;
                    }

                    if (!mesh.First(origin, dir, out var hit, out var front)) continue;
                    if (hit.x < inner0 || hit.x > inner1 || hit.z < inner0 || hit.z > inner1) continue;
                    if (!front && mesh.First(origin, Vector3.up, out _, out var up) && !up) continue; // (it started under a bump of the relief)
                    rays++;
                    if (front) continue;
                    behind++;
                    if (where.Count < 5) where.Add($"{hit} looking {dir} ({elevation}°)");
                }
            }

            g.Dispose();
            Assert.Greater(rays, 80000, "the rays meet the ground");
            Assert.AreEqual(0, behind, $"{behind} of {rays} rays met a face from behind first (the ground seen through), at {string.Join(", ", where)}");
        }

        /// <summary>
        /// The relief (<see cref="TerrainDetail"/>) moves a vertex about inside its own cell, never farther out of it than
        /// the smoothing put it (<see cref="TerrainDetail.ApplyInCell"/>): pushed past a cell's face, a small step's vertices
        /// crossed each other and folded it — its side faced down over the top or away from a slanting look, and the ground
        /// was seen through (13–68 of 150 000 rays on a poured heap met a face from behind first).
        /// </summary>
        [TestCase("a heap poured cell by cell", 26)]
        [TestCase("two blasts' craters, ejecta between", 8)]
        [TestCase("a blast's crater in loose ground", 32)]
        public void TheRelief_KeepsEachVertexInItsCell(string ground, int seed)
        {
            var g = Ground(ground, seed);
            var relaxed = Relaxed(g, new int3(1, 1, 1), Size - 1);
            int vertices = 0, out_ = 0;
            var where = string.Empty;
            for (var cy = 1; cy < Size - 1; cy++)
            for (var cz = 1; cz < Size - 1; cz++)
            for (var cx = 1; cx < Size - 1; cx++)
            {
                var r = relaxed[Local(new int3(cx, cy, cz), Size - 1)];
                if (r.w <= 0f) continue;
                var c = new int3(cx, cy, cz);
                var smooth = new float3(c) + r.xyz;
                var drawn = TerrainSurface.Vertex(g.NativeDensity, g.NativeLoose, g.SizeX, g.SizeY, g.SizeZ, c, r, 1f);
                vertices++;
                var lo = math.min(smooth, new float3(c) + TerrainDetail.Margin);
                var hi = math.max(smooth, new float3(c) + 1f - TerrainDetail.Margin);
                if (math.all(drawn >= lo - 1e-5f) && math.all(drawn <= hi + 1e-5f)) continue;
                out_++;
                if (where.Length == 0) where = $"cell {c}: smoothed to {smooth}, drawn at {drawn}";
            }

            relaxed.Dispose();
            g.Dispose();
            Assert.Greater(vertices, 1000, $"{ground}: the ground has its vertices");
            Assert.AreEqual(0, out_, $"{ground}: {out_} of {vertices} vertices left their cells for the relief — {where}");
        }

        private static float Density(VoxelGrid g, Vector3 p)
        {
            var q = Vector3.Max(Vector3.zero, Vector3.Min(p, new Vector3(g.SizeX - 1.001f, g.SizeY - 1.001f, g.SizeZ - 1.001f)));
            int x = (int)q.x, y = (int)q.y, z = (int)q.z;
            float fx = q.x - x, fy = q.y - y, fz = q.z - z;
            float D(int dx, int dy, int dz) => g.SampleDensity(x + dx, y + dy, z + dz);
            var lo = Mathf.Lerp(Mathf.Lerp(D(0, 0, 0), D(1, 0, 0), fx), Mathf.Lerp(D(0, 1, 0), D(1, 1, 0), fx), fy);
            var hi = Mathf.Lerp(Mathf.Lerp(D(0, 0, 1), D(1, 0, 1), fx), Mathf.Lerp(D(0, 1, 1), D(1, 1, 1), fx), fy);
            return Mathf.Lerp(lo, hi, fz);
        }

        /// <summary>
        /// The mesh's faces (in cells), binned by where they lie seen from above, for rays from any side: a ray walks the
        /// bins its track crosses, in order (a face lies in every bin its box covers).
        /// </summary>
        private sealed class Walk
        {
            private readonly List<Vector3> _v = new List<Vector3>();
            private readonly List<int> _t;
            private readonly List<int>[] _bins;
            private readonly int _side;
            private readonly int[] _seen;
            private int _stamp;

            public Walk(MeshBuffers b, int side)
            {
                foreach (var v in b.Vertices) _v.Add(v / Cell);
                _t = b.Indices;
                _side = side;
                _bins = new List<int>[side * side];
                for (var i = 0; i < _bins.Length; i++) _bins[i] = new List<int>();
                _seen = new int[_t.Count / 3];
                for (var f = 0; f < _t.Count / 3; f++)
                {
                    Vector3 a = _v[_t[f * 3]], c = _v[_t[f * 3 + 1]], d = _v[_t[f * 3 + 2]];
                    int x0 = Bin(Mathf.Min(a.x, Mathf.Min(c.x, d.x))), x1 = Bin(Mathf.Max(a.x, Mathf.Max(c.x, d.x)));
                    int z0 = Bin(Mathf.Min(a.z, Mathf.Min(c.z, d.z))), z1 = Bin(Mathf.Max(a.z, Mathf.Max(c.z, d.z)));
                    for (var z = z0; z <= z1; z++)
                    for (var x = x0; x <= x1; x++)
                        _bins[z * side + x].Add(f);
                }
            }

            private int Bin(float p) => Mathf.Clamp(Mathf.FloorToInt(p), 0, _side - 1);

            /// <summary>The first face a ray meets (Möller–Trumbore, either side), and whether it meets its front.</summary>
            public bool First(Vector3 origin, Vector3 dir, out Vector3 hit, out bool front)
            {
                _stamp++;
                var best = float.MaxValue;
                front = false;
                int x = Mathf.FloorToInt(origin.x), z = Mathf.FloorToInt(origin.z);
                int stepX = dir.x > 0f ? 1 : -1, stepZ = dir.z > 0f ? 1 : -1;
                const float big = 1e30f;
                var dX = Mathf.Abs(dir.x) > 1e-6f ? 1f / Mathf.Abs(dir.x) : big;
                var dZ = Mathf.Abs(dir.z) > 1e-6f ? 1f / Mathf.Abs(dir.z) : big;
                var tX = Mathf.Abs(dir.x) > 1e-6f ? (dir.x > 0f ? x + 1 - origin.x : origin.x - x) * dX : big;
                var tZ = Mathf.Abs(dir.z) > 1e-6f ? (dir.z > 0f ? z + 1 - origin.z : origin.z - z) * dZ : big;
                var tIn = 0f;
                for (var guard = 0; guard < 400 && best > tIn && x >= 0 && z >= 0 && x < _side && z < _side; guard++)
                {
                    foreach (var f in _bins[z * _side + x])
                    {
                        if (_seen[f] == _stamp) continue;
                        _seen[f] = _stamp;
                        Vector3 a = _v[_t[f * 3]], b = _v[_t[f * 3 + 1]], c = _v[_t[f * 3 + 2]];
                        Vector3 e1 = b - a, e2 = c - a;
                        var p = Vector3.Cross(dir, e2);
                        var det = Vector3.Dot(e1, p);
                        if (Mathf.Abs(det) < 1e-12f) continue;
                        var inv = 1f / det;
                        var s = origin - a;
                        var u = Vector3.Dot(s, p) * inv;
                        if (u < 0f || u > 1f) continue;
                        var q = Vector3.Cross(s, e1);
                        var w = Vector3.Dot(dir, q) * inv;
                        if (w < 0f || u + w > 1f) continue;
                        var t = Vector3.Dot(e2, q) * inv;
                        if (t <= 1e-5f || t >= best) continue;
                        best = t;
                        front = Vector3.Dot(Vector3.Cross(e1, e2), dir) < 0f;
                    }

                    if (tX >= big && tZ >= big) break; // (straight up or down: one bin)
                    if (tX < tZ)
                    {
                        tIn = tX;
                        tX += dX;
                        x += stepX;
                    }
                    else
                    {
                        tIn = tZ;
                        tZ += dZ;
                        z += stepZ;
                    }
                }

                hit = origin + dir * best;
                return best < float.MaxValue;
            }
        }

        /// <summary>
        /// Every chunk relaxes its vertices exactly as the whole field relaxed at once has them, wherever it lies — so the
        /// vertices two chunks share sit at the same place in both, the seam between them stays closed, and what reads the
        /// faces back (<see cref="VoxelGrid.NativeVertex"/>: each cell as its own chunk drew it) cuts a seam's quads as the
        /// collider has them. A chunk relaxes in a box a few cells wider than itself; a vertex a cell inside the box's rim is
        /// held by what lies two cells off it — past the box. (Read as nothing there, the miss took the padding's six passes
        /// to the chunk's seam: its quads cut and turned otherwise than its neighbour's copy of them, and finds thrown onto a
        /// crater's rim at the seam were pushed into the ground and fell through it.) Chunks at every offset, three a cell
        /// apart, through the ground's thin bits.
        /// </summary>
        [TestCase("thin walls and cracks, two samples each", 5)]
        [TestCase("a crust one cell thick over a hollow", 36)]
        [TestCase("two blasts' craters, ejecta between", 8)]
        [TestCase("a heap poured cell by cell", 26)]
        public void EveryChunk_RelaxesItsVertices_AsTheWholeFieldDoes(string ground, int seed)
        {
            var g = Ground(ground, seed);
            var whole = Relaxed(g, new int3(1, 1, 1), Size - 1); // (every cell: no box's rim near any)
            const int size = 16;
            int compared = 0, apart = 0;
            var where = new List<string>();
            for (var y = 4; y <= 12; y += 4)
            for (var z = 1; z + size <= Size; z += 3)
            for (var x = 1; x + size <= Size; x += 3)
            {
                var c0 = new int3(x, y, z);
                var r = Relaxed(g, c0, size);
                for (var ly = 0; ly <= size; ly++)
                for (var lz = 0; lz <= size; lz++)
                for (var lx = 0; lx <= size; lx++)
                {
                    var l = new int3(lx, ly, lz);
                    var cell = c0 - 1 + l;
                    float4 p = r[Local(l, size)], q = whole[Local(cell, Size - 1)];
                    if (p.w <= 0f && q.w <= 0f) continue;
                    compared++;
                    if (math.all(p == q)) continue;
                    apart++;
                    if (where.Count < 4) where.Add($"cell {cell} of the chunk at {c0}: {p}, the whole field's {q}");
                }

                r.Dispose();
            }

            whole.Dispose();
            g.Dispose();
            Assert.Greater(compared, 50000, $"{ground}: the chunks cross the ground");
            Assert.AreEqual(0, apart,
                $"{ground}: of {compared} vertices the chunks drew, {apart} came out otherwise than the whole field's: {string.Join("; ", where)}");
        }

        /// <summary>
        /// A change of the density moves no vertex farther off it than a cell past the passes (<see cref="SurfaceRelax.Iterations"/>
        /// + 1): a host that draws anew the chunks that near a change draws all it changed — or a chunk past it keeps its
        /// old seam vertices while its redrawn neighbour draws the new ones. Holding thin ground looks two cells off
        /// (<see cref="SurfaceRelax"/>); over thin walls and cracks too, no change reached farther. Samples on the ground's
        /// surface taken out or put in, one at a time.
        /// </summary>
        [TestCase("thin walls and cracks, two samples each", 5)]
        [TestCase("a crust one cell thick over a hollow", 36)]
        [TestCase("two blasts' craters, ejecta between", 8)]
        [TestCase("a heap poured cell by cell", 26)]
        public void AChange_MovesNoVertexPastTheReachOfThePasses(string ground, int seed)
        {
            var g = Ground(ground, seed);
            var before = Relaxed(g, new int3(1, 1, 1), Size - 1);
            var random = new System.Random(seed);
            int moved = 0, worst = 0;
            var where = string.Empty;
            for (var k = 0; k < 16; k++)
            {
                int x = 10 + random.Next(Size - 20), z = 10 + random.Next(Size - 20);
                var s = new int3(x, Mathf.Clamp(Mathf.RoundToInt(Height(g, x, z)) + random.Next(3) - 1, 10, Size - 11), z);
                var i = g.Index(s.x, s.y, s.z);
                var was = g.Density[i];
                g.Density[i] = (byte)(was >= VoxelGrid.Iso ? 0 : 255);
                var after = Relaxed(g, new int3(1, 1, 1), Size - 1);
                for (var cy = 0; cy < Size; cy++)
                for (var cz = 0; cz < Size; cz++)
                for (var cx = 0; cx < Size; cx++)
                {
                    var cell = new int3(cx, cy, cz);
                    float4 p = before[Local(cell, Size - 1)], q = after[Local(cell, Size - 1)];
                    if (math.all(p == q)) continue;
                    moved++;
                    // Off the sample along each axis: cells s − 1 and s hold it, the passes spread from them.
                    var off = cell - s;
                    var far = math.cmax(math.max(-off, off + 1));
                    if (far <= worst) continue;
                    worst = far;
                    where = $"the sample at {s} changed and the vertex of cell {cell} moved: {p} → {q}";
                }

                g.Density[i] = was;
                after.Dispose();
            }

            before.Dispose();
            g.Dispose();
            Assert.Greater(moved, 200, $"{ground}: the changes moved vertices");
            Assert.LessOrEqual(worst, SurfaceRelax.Iterations + 1, $"{ground}: a vertex {worst} cells off a change moved with it — {where}");
        }

        private static int Local(int3 l, int size) => (l.y * (size + 1) + l.z) * (size + 1) + l.x;

        private static Unity.Collections.NativeArray<float4> Relaxed(VoxelGrid g, int3 c0, int size)
        {
            var r = new Unity.Collections.NativeArray<float4>((size + 1) * (size + 1) * (size + 1), Unity.Collections.Allocator.Temp);
            SurfaceRelax.Vertices(g.NativeDensity, g.SizeX, g.SizeY, g.SizeZ, c0, size, r);
            return r;
        }

        /// <summary>The mesh's faces, binned by where they lie seen from above (a cell a bin), for rays falling on them.</summary>
        private sealed class FaceBins
        {
            private readonly List<Vector3> _v;
            private readonly List<int> _t;
            private readonly List<int>[] _bins;
            private readonly int _side;
            private readonly int[] _seen;
            private int _stamp;

            public FaceBins(List<Vector3> vertices, List<int> indices, int side)
            {
                _v = vertices;
                _t = indices;
                _side = side;
                _bins = new List<int>[side * side];
                for (var i = 0; i < _bins.Length; i++) _bins[i] = new List<int>();
                _seen = new int[indices.Count / 3];
                for (var f = 0; f < indices.Count / 3; f++)
                {
                    Vector3 a = vertices[indices[f * 3]], b = vertices[indices[f * 3 + 1]], c = vertices[indices[f * 3 + 2]];
                    int x0 = Bin(Mathf.Min(a.x, Mathf.Min(b.x, c.x))), x1 = Bin(Mathf.Max(a.x, Mathf.Max(b.x, c.x)));
                    int z0 = Bin(Mathf.Min(a.z, Mathf.Min(b.z, c.z))), z1 = Bin(Mathf.Max(a.z, Mathf.Max(b.z, c.z)));
                    for (var z = z0; z <= z1; z++)
                    for (var x = x0; x <= x1; x++)
                        _bins[z * side + x].Add(f);
                }
            }

            public float Bottom;

            private int Bin(float p) => Mathf.Clamp(Mathf.FloorToInt(p / Cell), 0, _side - 1);

            /// <summary>The first face a ray meets (Möller–Trumbore, either side), and whether it meets its front.</summary>
            public bool First(Vector3 origin, Vector3 dir, out Vector3 hit, out bool front)
            {
                _stamp++;
                var far = (origin.y - Bottom) / -dir.y + 1f;
                var end = origin + dir * far;
                int x0 = Bin(Mathf.Min(origin.x, end.x)), x1 = Bin(Mathf.Max(origin.x, end.x));
                int z0 = Bin(Mathf.Min(origin.z, end.z)), z1 = Bin(Mathf.Max(origin.z, end.z));
                var best = float.MaxValue;
                front = false;
                for (var z = z0; z <= z1; z++)
                for (var x = x0; x <= x1; x++)
                    foreach (var f in _bins[z * _side + x])
                    {
                        if (_seen[f] == _stamp) continue;
                        _seen[f] = _stamp;
                        Vector3 a = _v[_t[f * 3]], b = _v[_t[f * 3 + 1]], c = _v[_t[f * 3 + 2]];
                        Vector3 e1 = b - a, e2 = c - a;
                        var p = Vector3.Cross(dir, e2);
                        var det = Vector3.Dot(e1, p);
                        if (Mathf.Abs(det) < 1e-12f) continue;
                        var inv = 1f / det;
                        var s = origin - a;
                        var u = Vector3.Dot(s, p) * inv;
                        if (u < 0f || u > 1f) continue;
                        var q = Vector3.Cross(s, e1);
                        var w = Vector3.Dot(dir, q) * inv;
                        if (w < 0f || u + w > 1f) continue;
                        var t = Vector3.Dot(e2, q) * inv;
                        if (t <= 0f || t >= best) continue;
                        best = t;
                        front = Vector3.Dot(Vector3.Cross(e1, e2), dir) < 0f;
                    }

                hit = origin + dir * best;
                return best < float.MaxValue;
            }
        }

        private static FaceBins Faces(MeshBuffers b, out float top, out float bottom)
        {
            top = float.MinValue;
            bottom = float.MaxValue;
            foreach (var v in b.Vertices)
            {
                top = Mathf.Max(top, v.y);
                bottom = Mathf.Min(bottom, v.y);
            }

            return new FaceBins(b.Vertices, b.Indices, Chunk + 2) { Bottom = bottom };
        }

        /// <summary>Where a column's ground ends (cells: its first cell not full, and how full).</summary>
        private static float Height(VoxelGrid g, int x, int z)
        {
            for (var y = 0; y < g.SizeY; y++)
            {
                var d = g.Density[g.Index(x, y, z)];
                if (d < 255) return y + d / 255f;
            }

            return g.SizeY;
        }

        /// <summary>Loose ground (all of it poured: the rough relief) blasted, heaped or hollowed — a fixed seed each.</summary>
        private static VoxelGrid Ground(string ground, int seed)
        {
            var g = new VoxelGrid(Size, Size, Size, 0.5f);
            const float level = 18.3f;
            for (var y = 0; y < Size; y++)
            for (var z = 0; z < Size; z++)
            for (var x = 0; x < Size; x++)
            {
                var i = g.Index(x, y, z);
                g.Density[i] = (byte)Mathf.Clamp(Mathf.RoundToInt((level - y) * 255f + 128f), 0, 255);
                g.Loose[i] = 1;
            }

            var random = new System.Random(seed);
            var touched = new List<int>();
            var centre = new Vector3(Size * 0.5f, level, Size * 0.5f);
            switch (ground)
            {
                case "two blasts' craters, ejecta between":
                case "a crater whose walls slumped a cell at a time":
                {
                    var slumped = ground == "a crater whose walls slumped a cell at a time";
                    VoxelEditor.Blast(g, centre, 7f, 99, Vector3.zero, 0f, Hardness);
                    if (!slumped) VoxelEditor.Blast(g, centre + new Vector3(5f, 0f, 3f), 5f, 99, Vector3.zero, 0f, Hardness);
                    // Its ejecta landed round the rim a cell at a time — or its walls slid down into it.
                    for (var k = 0; k < 500; k++)
                    {
                        var a = (float)random.NextDouble() * Mathf.PI * 2f;
                        var r = slumped ? 5f + (float)random.NextDouble() * 2f : 6f + (float)random.NextDouble() * 5f;
                        int x = Mathf.RoundToInt(centre.x + Mathf.Cos(a) * r), z = Mathf.RoundToInt(centre.z + Mathf.Sin(a) * r);
                        VoxelEditor.Deposit(g, Granular, g.Index(x, 2, z), 0, 30 + random.Next(150), touched);
                    }

                    break;
                }
                case "a blast's crater in loose ground":
                    VoxelEditor.Blast(g, centre, 7f, 99, Vector3.zero, 0f, Hardness);
                    // Its ejecta, landed round the rim a cell at a time.
                    for (var k = 0; k < 400; k++)
                    {
                        var a = (float)random.NextDouble() * Mathf.PI * 2f;
                        var r = 6f + (float)random.NextDouble() * 5f;
                        int x = Mathf.RoundToInt(Size * 0.5f + Mathf.Cos(a) * r), z = Mathf.RoundToInt(Size * 0.5f + Mathf.Sin(a) * r);
                        VoxelEditor.Deposit(g, Granular, g.Index(x, 2, z), 0, 60 + random.Next(200), touched);
                    }

                    break;
                case "a crust one cell thick over a hollow":
                    // A crust a cell thick left over a dug-out hollow (glue set over a hole, a blast's lip): its top and its
                    // underside are a cell apart, each with its rough relief.
                    for (var z = 0; z < Size; z++)
                    for (var x = 0; x < Size; x++)
                    {
                        float dx = x - Size * 0.5f, dz = z - Size * 0.5f;
                        if (dx * dx + dz * dz > 11f * 11f) continue;
                        for (var y = 14; y <= 17; y++) g.Density[g.Index(x, y, z)] = 0;
                    }

                    break;
                case "a heap poured cell by cell":
                    for (var k = 0; k < 900; k++)
                    {
                        var a = (float)random.NextDouble() * Mathf.PI * 2f;
                        var r = (float)random.NextDouble() * 9f;
                        int x = Mathf.RoundToInt(Size * 0.5f + Mathf.Cos(a) * r), z = Mathf.RoundToInt(Size * 0.5f + Mathf.Sin(a) * r);
                        // It rolls down the heap while a column beside it is a cell lower (a 45° slope at most).
                        for (var step = 0; step < 32; step++)
                        {
                            int bx = x, bz = z;
                            var low = Height(g, x, z) - 1f;
                            for (var n = 0; n < 4; n++)
                            {
                                int nx = x + (n == 0 ? 1 : n == 1 ? -1 : 0), nz = z + (n == 2 ? 1 : n == 3 ? -1 : 0);
                                var h = Height(g, nx, nz);
                                if (h >= low) continue;
                                low = h;
                                bx = nx;
                                bz = nz;
                            }

                            if (bx == x && bz == z) break;
                            x = bx;
                            z = bz;
                        }

                        VoxelEditor.Deposit(g, Granular, g.Index(x, 2, z), 0, 40 + random.Next(215), touched);
                    }

                    break;
                case "thin walls and cracks, two samples each":
                    // Walls two samples thick and two apart, standing a few cells over the ground both ways: the two sides of
                    // a wall face away from each other two cells apart, the two sides of a crack face each other — each held
                    // by the other, two cells off (SurfaceRelax).
                    for (var y = 19; y <= 23; y++)
                    for (var z = 0; z < Size; z++)
                    for (var x = 0; x < Size; x++)
                        if ((x % 4 < 2 && x >= 4 && x < Size - 4) || (z % 4 < 2 && z >= 4 && z < Size - 4))
                            g.Density[g.Index(x, y, z)] = 255;
                    break;
                default:
                    throw new System.ArgumentException(ground);
            }

            return g;
        }
    }
}
