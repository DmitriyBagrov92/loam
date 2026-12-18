using System.Collections.Generic;
using NUnit.Framework;
using Unity.Burst;
using Unity.Collections;
using Unity.Jobs;
using Unity.Mathematics;
using UnityEngine;

namespace Loam.Tests
{
    /// <summary>
    /// Grains lie on the ground as it is drawn. The mesh is smoothed out of the density (<see cref="SurfaceRelax"/>), and on
    /// lumpy ground — a fresh heap's — the density stands centimetres to decimetres off the mound one sees: lying on the
    /// density, clods lay in the air over it (0.3.4). They lie on the heights the mesher draws the ground at
    /// (<see cref="VoxelGrid.NativeVertex"/>: the faces round a grain rebuilt from them), measured here against the mesh's own triangles.
    /// </summary>
    public class DrawnGroundTests
    {
        private const int N = 32, H = 24, Chunk = 16;
        private const float Cell = 0.5f, Dt = 1f / 60f;
        private const byte Soil = 0, Rock = 2;

        private readonly List<Object> _meshes = new List<Object>();

        [TearDown]
        public void TearDown()
        {
            foreach (var m in _meshes) Object.DestroyImmediate(m);
            _meshes.Clear();
        }

        /// <summary>Ground whose neighbouring columns stand up to a cell and a half apart, as a heap's fresh mound does (or "flat").</summary>
        private static VoxelGrid LumpyGround(string shape)
        {
            var g = new VoxelGrid(N, H, N, Cell);
            for (var z = 0; z < N; z++)
            for (var x = 0; x < N; x++)
            {
                var lump = shape == "flat" ? 0.3f : (math.hash(new int2(x, z)) & 1023) / 1023f * 1.5f; // (flat: every face in one layer)
                var dx = x - N * 0.5f;
                var dz = z - N * 0.5f;
                var top = shape switch
                {
                    "slope" => 6f + x / 3f,
                    "mound" => 6f + math.max(0f, 5f - math.sqrt(dx * dx + dz * dz) * 0.5f),
                    _ => 8f,
                } + lump;
                g.Surface[z * N + x] = top;
                for (var y = 0; y < H; y++)
                {
                    var i = g.Index(x, y, z);
                    g.Density[i] = VoxelGrid.SurfaceDensity(top, y);
                    g.Material[i] = y < 2 ? Rock : Soil;
                }
            }

            return g;
        }

        /// <summary>Meshes every chunk as a game does (the mesher writes the drawn heights); returns the triangles (world).</summary>
        private List<Vector3> Draw(VoxelGrid g)
        {
            var origins = new List<int3>();
            for (var y = 0; y < H; y += Chunk)
            for (var z = 0; z < N; z += Chunk)
            for (var x = 0; x < N; x += Chunk)
                origins.Add(new int3(x, y, z));
            var colors = new NativeArray<Color32>(new[] { new Color32(255, 200, 0, 255), new Color32(200, 0, 0, 255), new Color32(128, 128, 128, 255) }, Allocator.TempJob);
            var nOrigins = new NativeArray<int3>(origins.ToArray(), Allocator.TempJob);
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
                ChunkOrigins = nOrigins, SizeX = N, SizeY = H, SizeZ = N, ChunkSize = Chunk, VoxelSize = Cell, Output = data, IndexCounts = counts, Bounds = bounds,
            }.Schedule(origins.Count, 1).Complete();
            noSlots.Dispose();
            var meshes = new Mesh[origins.Count];
            for (var k = 0; k < meshes.Length; k++)
            {
                meshes[k] = new Mesh();
                _meshes.Add(meshes[k]);
            }

            Mesh.ApplyAndDisposeWritableMeshData(data, meshes);
            var tris = new List<Vector3>();
            for (var k = 0; k < meshes.Length; k++)
            {
                var offset = (Vector3)(float3)origins[k] * Cell;
                var verts = meshes[k].vertices;
                foreach (var i in meshes[k].triangles) tris.Add(verts[i] + offset);
            }

            colors.Dispose();
            nOrigins.Dispose();
            counts.Dispose();
            bounds.Dispose();
            return tris;
        }

        /// <summary>The drawn ground straight under a point: the highest triangle facing up below it, and its normal.</summary>
        private static bool Under(List<Vector3> tris, Vector3 p, out float height, out Vector3 normal)
        {
            height = float.MinValue;
            normal = Vector3.up;
            for (var t = 0; t < tris.Count; t += 3)
            {
                Vector3 a = tris[t], b = tris[t + 1], c = tris[t + 2];
                var n = Vector3.Cross(b - a, c - a);
                if (n.y <= 1e-6f) continue;
                // Barycentric on the ground plane.
                var d = (b.z - c.z) * (a.x - c.x) + (c.x - b.x) * (a.z - c.z);
                var u = ((b.z - c.z) * (p.x - c.x) + (c.x - b.x) * (p.z - c.z)) / d;
                var v = ((c.z - a.z) * (p.x - c.x) + (a.x - c.x) * (p.z - c.z)) / d;
                if (u < -1e-5f || v < -1e-5f || u + v > 1f + 1e-5f) continue;
                var h = u * a.y + v * b.y + (1f - u - v) * c.y;
                if (h > p.y || h <= height) continue;
                height = h;
                normal = n.normalized;
            }

            return height > float.MinValue;
        }

        /// <summary>The nearest point of a triangle to a point (Ericson, Real-Time Collision Detection 5.1.5).</summary>
        private static Vector3 Nearest(Vector3 p, Vector3 a, Vector3 b, Vector3 c)
        {
            Vector3 ab = b - a, ac = c - a, ap = p - a;
            float d1 = Vector3.Dot(ab, ap), d2 = Vector3.Dot(ac, ap);
            if (d1 <= 0f && d2 <= 0f) return a;
            var bp = p - b;
            float d3 = Vector3.Dot(ab, bp), d4 = Vector3.Dot(ac, bp);
            if (d3 >= 0f && d4 <= d3) return b;
            var vc = d1 * d4 - d3 * d2;
            if (vc <= 0f && d1 >= 0f && d3 <= 0f) return a + ab * (d1 / (d1 - d3));
            var cp = p - c;
            float d5 = Vector3.Dot(ab, cp), d6 = Vector3.Dot(ac, cp);
            if (d6 >= 0f && d5 <= d6) return c;
            var vb = d5 * d2 - d1 * d6;
            if (vb <= 0f && d2 >= 0f && d6 <= 0f) return a + ac * (d2 / (d2 - d6));
            var va = d3 * d6 - d5 * d4;
            if (va <= 0f && d4 - d3 >= 0f && d5 - d6 >= 0f) return b + (c - b) * ((d4 - d3) / (d4 - d3 + (d5 - d6)));
            var denom = 1f / (va + vb + vc);
            return a + ab * (vb * denom) + ac * (vc * denom);
        }

        /// <summary>
        /// How far a ball is from the drawn ground: + a gap under it, − sunk into it (by its deepest point; the mesh is a
        /// surface, so a ball's centre under it counts as sunk by its whole depth).
        /// </summary>
        private static float Gap(List<Vector3> tris, Vector3 centre, float radius)
        {
            var nearest = float.MaxValue;
            for (var t = 0; t < tris.Count; t += 3)
            {
                Vector3 a = tris[t], b = tris[t + 1], c = tris[t + 2];
                var q = Nearest(centre, a, b, c);
                var d = (centre - q).magnitude;
                if (d < nearest) nearest = d;
            }

            var under = Under(tris, centre + Vector3.up * 0.01f, out var h, out _) && h <= centre.y;
            return under ? nearest - radius : -(nearest + radius);
        }

        [TestCase("lumps")]
        [TestCase("slope")]
        [TestCase("mound")]
        public void Grains_LieOnTheGroundAsItIsDrawn(string shape)
        {
            var palette = new GroundPalette(new[]
            {
                new GroundMaterial { Name = "Soil", Hardness = 1, Color = Color.yellow, Granular = true, ReposeAngle = 34f },
                new GroundMaterial { Name = "Clay", Hardness = 2, Color = Color.red, Granular = true, ReposeAngle = 48f, CohesionHeight = 3 },
                new GroundMaterial { Name = "Rock", Hardness = 3, Color = Color.gray, ReposeAngle = 45f },
                GroundMaterial.Bedrock(Color.black),
            });
            using var g = LumpyGround(shape);
            var tris = Draw(g);
            using var solver = new GranularSolver(g, palette, 1024) { AbsorbDelay = new Vector2(1000f, 1000f) };
            // Clods a metre and more apart (each lies on the ground, not on another), let go just over the ground.
            for (var z = 4; z < N - 4; z += 3)
            for (var x = 4; x < N - 4; x += 3)
            {
                var at = new Vector3((x + 0.37f) * Cell, 0f, (z + 0.61f) * Cell);
                Assert.IsTrue(Under(tris, at + Vector3.up * 100f, out var ground, out _), "the ground is drawn there");
                at.y = ground + 0.35f;
                solver.Add(at, Vector3.zero, Soil, GranularSolver.Mass, 0.08f + (x + z) % 3 * 0.02f, 100f, 8);
            }

            for (var t = 0f; t < 3f; t += Dt)
            {
                solver.Step(Dt, float3.zero, false);
                solver.Deposits.Clear();
            }

            var lying = 0;
            var worst = 0f;
            var sum = 0f;
            var worstAt = string.Empty;
            var all = solver.Particles;
            for (var i = 0; i < solver.Count; i++)
            {
                var p = all[i];
                if (p.Dead != 0 || p.Kind != GranularSolver.Mass || math.length(p.Velocity) > 0.05f) continue;
                var clear = Gap(tris, p.Position, p.Radius);
                lying++;
                sum += math.abs(clear);
                if (math.abs(clear) <= math.abs(worst)) continue;
                worst = clear;
                worstAt = $"r {p.Radius:F2} at ({p.Position.x:F2}, {p.Position.y:F2}, {p.Position.z:F2})";
            }

            var report = $"{shape}: {lying} clods lie, mean gap {sum / math.max(1, lying) * 100f:F1} cm, worst {worst * 100f:F1} cm ({worstAt})";
            Debug.Log("[DrawnGround] " + report);
            Assert.Greater(lying, 50, "the clods came to lie: " + report);
            Assert.Less(math.abs(worst), 0.015f, "every clod touches the ground as it is drawn (no gap, not sunk in): " + report);
        }

        /// <summary>
        /// The drawn surface nearest a point (<see cref="GranularSolver.NearestSurface"/>, 0.3.5) is the mesh's own: the
        /// distance to its nearest triangle, on the right side of it, kept to the 6 mm the drawn heights are stored to — and
        /// for a point a little in the ground its normal is the way out. (A thing in the ground is put back on it that way:
        /// a find a crater left in its wall, or one the ground grew over.)
        /// </summary>
        [TestCase("lumps")]
        [TestCase("slope")]
        [TestCase("mound")]
        public void NearestSurface_IsTheDrawnGroundsNearestFace(string shape)
        {
            var palette = new GroundPalette(new[]
            {
                new GroundMaterial { Name = "Soil", Hardness = 1, Color = Color.yellow, Granular = true, ReposeAngle = 34f },
                new GroundMaterial { Name = "Clay", Hardness = 2, Color = Color.red, Granular = true, ReposeAngle = 48f, CohesionHeight = 3 },
                new GroundMaterial { Name = "Rock", Hardness = 3, Color = Color.gray, ReposeAngle = 45f },
                GroundMaterial.Bedrock(Color.black),
            });
            using var g = LumpyGround(shape);
            var tris = Draw(g);
            using var solver = new GranularSolver(g, palette, 16);
            int points = 0, missing = 0, wrongSide = 0, notOut = 0;
            var worst = 0f;
            var deepestLeft = 0f;
            var worstAt = string.Empty;
            foreach (var offset in new[] { -0.3f, -0.1f, -0.03f, 0.03f, 0.1f, 0.3f })
            for (var z = 3; z < N - 3; z += 3)
            for (var x = 3; x < N - 3; x += 3)
            {
                var at = new Vector3((x + 0.29f) * Cell, 100f, (z + 0.53f) * Cell);
                Assert.IsTrue(Under(tris, at, out var ground, out var up), "the ground is drawn there");
                var p = new Vector3(at.x, ground, at.z) + up * offset; // off the surface, along its normal
                var best = float.MaxValue;
                for (var t = 0; t < tris.Count; t += 3)
                {
                    var d2 = (p - Nearest(p, tris[t], tris[t + 1], tris[t + 2])).sqrMagnitude;
                    if (d2 < best) best = d2; // (a sliver's NaN never wins)
                }

                var exact = Under(tris, p, out _, out _) ? Mathf.Sqrt(best) : -Mathf.Sqrt(best); // (+ over the ground, − in it)
                points++;
                if (!solver.NearestSurface(p, out var distance, out var nearest, out var normal))
                {
                    missing++;
                    continue;
                }

                // The side: as the mesh's, but within a few centimetres of a lump's sharp step, where a face a centimetre
                // thin can lean the other way in the drawn copy (kept to 6 mm).
                if (Mathf.Abs(exact) > 0.025f && distance * exact < 0f) wrongSide++;
                var error = Mathf.Abs(Mathf.Abs(distance) - Mathf.Abs(exact));
                if (error > worst)
                {
                    worst = error;
                    worstAt = $"({p.x:F2}, {p.y:F2}, {p.z:F2}): {distance * 1000f:F1} mm, the mesh {exact * 1000f:F1} mm";
                }

                if (exact >= -0.008f) continue;
                // The way out, as a find in the ground takes it (once a physics step): a centimetre past the nearest point,
                // again while still in the ground — out within four steps (or, under a fold the relaxed mesh makes at a
                // lump's sharp step, within the same few centimetres of its top).
                var o = p;
                for (var k = 0; k < 4 && solver.NearestSurface(o, out var od, out var oq, out var on) && od < -0.006f; k++) o = oq + on * 0.01f;
                if (Under(tris, o, out _, out _)) continue;
                var left = float.MaxValue;
                for (var t = 0; t < tris.Count; t += 3)
                {
                    var d2 = (o - Nearest(o, tris[t], tris[t + 1], tris[t + 2])).sqrMagnitude;
                    if (d2 < left) left = d2;
                }

                deepestLeft = Mathf.Max(deepestLeft, Mathf.Sqrt(left));
                if (Mathf.Sqrt(left) > 0.025f) notOut++;
            }

            var report = $"{shape}: {points} points, none found {missing}, on the wrong side {wrongSide}, the way out not out {notOut} (left in by {deepestLeft * 1000f:F1} mm at most), " +
                         $"worst distance off by {worst * 1000f:F1} mm at {worstAt}";
            Debug.Log("[DrawnGround] " + report);
            Assert.AreEqual(0, missing, "a surface is found near every point a cell or less from it: " + report);
            Assert.AreEqual(0, wrongSide, "in the ground or out of it as the mesh is: " + report);
            Assert.Less(worst, 0.006f, "the distance is the mesh's, to the 6 mm the drawn heights are kept to: " + report);
            Assert.AreEqual(0, notOut, "the way out of the ground leads out of it (within four steps): " + report);
        }

        /// <summary>
        /// Over flat ground whose top lies on a layer of grid corners nothing is in the ground, however near the edge of a
        /// sliver folded under the top. There the surface steps a few centimetres between two layers of cells, and a quad
        /// round a corner's edge lies squashed flat in it: one of its triangles faces down, folded under the face beside it.
        /// A point over the top just inside their shared edge is straight over the top and as near to the sliver's edge — a
        /// hair farther, less than the floats tell: 0.3.5's nearest face took whichever was looked at first, and the point
        /// was 10 cm deep in the ground (a find lying on fresh ground pushed down into it). Points 3–15 cm along the top
        /// face's normal across a band 6 mm either side of each fold's edge (the drawn heights are kept to 6 mm), those with
        /// nothing drawn over them and 2 cm or more over the top.
        /// </summary>
        [TestCase(0.15f, 1)]
        [TestCase(0.35f, 2)]
        [TestCase(0.6f, 3)]
        public void OverFlatGroundOnACornerLayer_NothingIsInIt_BesideItsFolds(float share, int seed)
        {
            var palette = new GroundPalette(new[]
            {
                new GroundMaterial { Name = "Soil", Hardness = 1, Color = Color.yellow, Granular = true, ReposeAngle = 34f },
                GroundMaterial.Bedrock(Color.black),
            });
            using var g = new VoxelGrid(N, H, N, Cell);
            var random = new System.Random(seed);
            const int layer = 12;
            for (var y = 0; y < H; y++)
            for (var z = 0; z < N; z++)
            for (var x = 0; x < N; x++)
            {
                var i = g.Index(x, y, z);
                g.Density[i] = (byte)(y < layer ? 255 - random.Next(60)
                    : y == layer ? (random.NextDouble() < share ? 130 + random.Next(80) : 108 + random.Next(20))
                    : y == layer + 1 ? 48 + random.Next(12) : 0);
                g.Loose[i] = GroundFlags.Loose;
            }

            var tris = Draw(g);
            using var solver = new GranularSolver(g, palette, 16);

            // The faces over each cell's column, and the top of the drawn ground at a point.
            var bins = new List<int>[N * N];
            for (var t = 0; t < tris.Count; t += 3)
            {
                Vector3 a = tris[t], b = tris[t + 1], c = tris[t + 2];
                int x0 = Mathf.Max(0, Mathf.FloorToInt(Mathf.Min(a.x, Mathf.Min(b.x, c.x)) / Cell)), x1 = Mathf.Min(N - 1, Mathf.FloorToInt(Mathf.Max(a.x, Mathf.Max(b.x, c.x)) / Cell));
                int z0 = Mathf.Max(0, Mathf.FloorToInt(Mathf.Min(a.z, Mathf.Min(b.z, c.z)) / Cell)), z1 = Mathf.Min(N - 1, Mathf.FloorToInt(Mathf.Max(a.z, Mathf.Max(b.z, c.z)) / Cell));
                for (var bz = z0; bz <= z1; bz++)
                for (var bx = x0; bx <= x1; bx++)
                    (bins[bz * N + bx] ??= new List<int>()).Add(t);
            }

            float Top(Vector3 p)
            {
                var top = float.MinValue;
                int bx = Mathf.FloorToInt(p.x / Cell), bz = Mathf.FloorToInt(p.z / Cell);
                if (bx < 0 || bz < 0 || bx >= N || bz >= N || bins[bz * N + bx] == null) return top;
                foreach (var t in bins[bz * N + bx])
                {
                    Vector3 a = tris[t], b = tris[t + 1], c = tris[t + 2];
                    var d = (b.z - c.z) * (a.x - c.x) + (c.x - b.x) * (a.z - c.z);
                    if (Mathf.Abs(d) < 1e-12f) continue;
                    var u = ((b.z - c.z) * (p.x - c.x) + (c.x - b.x) * (p.z - c.z)) / d;
                    var v = ((c.z - a.z) * (p.x - c.x) + (a.x - c.x) * (p.z - c.z)) / d;
                    if (u < -1e-4f || v < -1e-4f || u + v > 1f + 1e-4f) continue;
                    top = Mathf.Max(top, u * a.y + v * b.y + (1f - u - v) * c.y);
                }

                return top;
            }

            // The folds: an edge two faces share, one facing up and the other down; the way into the top one from it.
            var seen = new Dictionary<(Vector3, Vector3), int>();
            var folds = new List<(Vector3 mid, Vector3 into, Vector3 up)>();
            for (var t = 0; t < tris.Count; t += 3)
            for (var e = 0; e < 3; e++)
            {
                Vector3 p0 = tris[t + e], p1 = tris[t + (e + 1) % 3];
                var key = p0.x < p1.x || p0.x == p1.x && (p0.y < p1.y || p0.y == p1.y && p0.z < p1.z) ? (p0, p1) : (p1, p0);
                if (!seen.TryGetValue(key, out var o))
                {
                    seen[key] = t;
                    continue;
                }

                var n = Vector3.Cross(tris[t + 1] - tris[t], tris[t + 2] - tris[t]).normalized;
                var m = Vector3.Cross(tris[o + 1] - tris[o], tris[o + 2] - tris[o]).normalized;
                if (Vector3.Dot(n, m) > -0.5f || Mathf.Max(Mathf.Abs(n.y), Mathf.Abs(m.y)) < 0.5f) continue;
                var top = n.y > 0f ? t : o;
                var up = n.y > 0f ? n : m;
                var third = tris[top] + tris[top + 1] + tris[top + 2] - p0 - p1;
                var mid = (p0 + p1) * 0.5f;
                var along = (p1 - p0).normalized;
                var into = Vector3.ProjectOnPlane(Vector3.ProjectOnPlane(third - mid, along), up).normalized;
                var x = mid.x / Cell;
                var z = mid.z / Cell;
                if (x < 3f || z < 3f || x > N - 3f || z > N - 3f) continue;
                folds.Add((mid, into, up));
            }

            var points = new List<float3>();
            foreach (var (mid, into, up) in folds)
            foreach (var h in new[] { 0.03f, 0.08f, 0.15f })
            for (var k = -120; k <= 120; k++)
            {
                var p = mid + into * (k * 5e-5f) + up * h;
                if (p.y < Top(p) + 0.02f) continue;
                points.Add(p);
            }

            var all = new NativeArray<float3>(points.ToArray(), Allocator.TempJob);
            var surfaces = new NativeArray<float4>(all.Length, Allocator.TempJob);
            var nearest = new NativeArray<float3>(all.Length, Allocator.TempJob);
            int inGround = 0;
            var deepest = 0f;
            var where = new List<string>();
            try
            {
                solver.NearestSurfaces(all, surfaces, nearest, all.Length);
                for (var k = 0; k < all.Length; k++)
                {
                    var s4 = surfaces[k];
                    var inside = float.IsNaN(s4.x) ? solver.InGround(all[k]) : s4.x < -1e-3f;
                    if (!inside) continue;
                    inGround++;
                    if (!float.IsNaN(s4.x)) deepest = Mathf.Max(deepest, -s4.x);
                    if (where.Count < 4) where.Add($"{(Vector3)all[k] / Cell:F3} (cells): {(float.IsNaN(s4.x) ? "by the density" : $"{-s4.x:F3} m in, nearest {(Vector3)nearest[k] / Cell:F3}")}");
                }
            }
            finally
            {
                all.Dispose();
                surfaces.Dispose();
                nearest.Dispose();
            }

            var report = $"{folds.Count} folds, {points.Count} points over them: in the ground {inGround} (deepest {deepest:F3} m): {string.Join("; ", where)}";
            Debug.Log("[DrawnGround] " + report);
            Assert.Greater(folds.Count, 20, "(the folds of flat ground on a corner layer)");
            Assert.Greater(points.Count, 5000, "(the points over them)");
            Assert.AreEqual(0, inGround, report);
        }

        /// <summary>
        /// Past the field's sides nothing is in its ground over its rim: what lies on the ground beyond them (a host's, built
        /// to the rim) a little over the rim's height is out of it. The rim stands on the sides; where the ground's surface
        /// lies on a row of samples, a hair over the iso here and a hair under it there (as dug and filled ground leaves
        /// it), the rim drew slivers in a side's plane — and a find thrown past the side onto the ground beyond, lying a
        /// few centimetres over the rim, was taken for 0.1–0.4 m in the ground behind them, put back on it every physics step
        /// and taken again. A surface row of samples 127, 128 or 129 at random, points past all four sides and just
        /// inside them.
        /// </summary>
        [TestCase(1)]
        [TestCase(2)]
        [TestCase(3)]
        public void PastTheFieldsSides_NothingIsInItsGround_OverTheRim(int seed)
        {
            var palette = new GroundPalette(new[]
            {
                new GroundMaterial { Name = "Soil", Hardness = 1, Color = Color.yellow, Granular = true, ReposeAngle = 34f },
                GroundMaterial.Bedrock(Color.black),
            });
            using var g = new VoxelGrid(N, H, N, Cell);
            var random = new System.Random(seed);
            const int level = 12;
            for (var y = 0; y < H; y++)
            for (var z = 0; z < N; z++)
            for (var x = 0; x < N; x++)
                g.Density[g.Index(x, y, z)] = y < level ? (byte)255 : y == level ? (byte)(127 + random.Next(3)) : (byte)0;
            Draw(g);
            using var solver = new GranularSolver(g, palette, 16);
            int points = 0, inGround = 0, behind = 0;
            var where = new List<string>();
            var edge = (N - 1) * Cell;
            foreach (var over in new[] { 0.02f, 0.1f, 0.3f })
            foreach (var off in new[] { -0.1f, 0.05f, 0.2f, 0.45f }) // (− just inside the side)
            for (var k = 1; k < N - 1; k++)
            for (var side = 0; side < 4; side++)
            {
                var along = (k + 0.37f) * Cell;
                var across = side % 2 == 0 ? -off : edge + off;
                var p = side < 2 ? new Vector3(across, level * Cell + over, along) : new Vector3(along, level * Cell + over, across);
                points++;
                var inside = solver.InGround(p);
                var found = solver.NearestSurface(p, out var distance, out var nearest, out _);
                if (inside) inGround++;
                if (found && distance < 0f) behind++;
                if ((inside || found && distance < 0f) && where.Count < 4)
                    where.Add($"({p.x:F2}, {p.y:F2}, {p.z:F2}): in the ground {inside}, nearest {(found ? $"{distance:F3} m at {nearest:F2}" : "none")}");
            }

            var report = $"{points} points over the rim: in the ground {inGround}, behind a face {behind}: {string.Join("; ", where)}";
            Debug.Log("[DrawnGround] " + report);
            Assert.AreEqual(0, inGround + behind, report);
        }

        /// <summary>
        /// A point under the open sky — no face drawn over it — is out of the ground, however near a speck of it. A blast
        /// leaves specks round its crater: samples a hair over the iso with none of their six neighbours solid (the rim's
        /// surface row with the ground under it blown away), and ground thrown back and settling leaves more on its floor
        /// — a few after every seismic charge, twenty within its first second. Each was drawn as a blob a few centimetres
        /// across, its vertices pulled together onto the sample, its faces crumpled and facing any way: by them a find
        /// falling past one, 10–40 cm off it in the crater's air, was taken for 10–50 cm deep in the ground — put back
        /// over it every physics step, it hung in the air beside the rim for a second (1 700–4 400 of the ~129 000 points
        /// here, up to 0.5 m deep). A speck is not drawn now (<see cref="SurfaceRelax.Speck"/>). Lone specks, pairs and
        /// rows of three in a crater's air, on its floor and under its rim; every point of the crater's air with nothing
        /// drawn over it, but those in a speck's own ground by the density (which stands for the ground where nothing is
        /// drawn).
        /// </summary>
        [TestCase(1)]
        [TestCase(2)]
        [TestCase(3)]
        public void UnderTheOpenSky_NothingIsInTheGround_BesideItsSpecks(int seed)
        {
            var palette = new GroundPalette(new[]
            {
                new GroundMaterial { Name = "Soil", Hardness = 1, Color = Color.yellow, Granular = true, ReposeAngle = 34f },
                GroundMaterial.Bedrock(Color.black),
            });
            using var g = new VoxelGrid(N, H, N, Cell);
            var random = new System.Random(seed);
            const int level = 14;
            for (var y = 0; y < H; y++)
            for (var z = 0; z < N; z++)
            for (var x = 0; x < N; x++)
                g.Density[g.Index(x, y, z)] = y < level ? (byte)255 : y == level ? (byte)(127 + random.Next(14)) : (byte)0;
            var centre = new Vector3(16f, level - 1.5f, 16f);
            const float radius = 9f;
            VoxelEditor.Blast(g, centre, radius, 255, Vector3.down, 0f, palette.Hardness);
            // The specks: lone samples, pairs and rows of three, a hair to a fifth over the iso, all round them air.
            var specks = new List<(Vector3Int at, byte density)>();
            bool Air(int x, int y, int z) => x <= 0 || y <= 0 || z <= 0 || x >= N - 1 || y >= H - 1 || z >= N - 1 || g.Density[g.Index(x, y, z)] < VoxelGrid.Iso;
            float Trilinear(Vector3 c)
            {
                int x = Mathf.FloorToInt(c.x), y = Mathf.FloorToInt(c.y), z = Mathf.FloorToInt(c.z);
                float tx = c.x - x, ty = c.y - y, tz = c.z - z, sum = 0f;
                for (var k = 0; k < 8; k++)
                {
                    int dx = k & 1, dy = (k >> 1) & 1, dz = k >> 2;
                    sum += g.Density[g.Index(x + dx, y + dy, z + dz)] * (dx == 1 ? tx : 1f - tx) * (dy == 1 ? ty : 1f - ty) * (dz == 1 ? tz : 1f - tz);
                }

                return sum;
            }

            for (var tries = 0; tries < 4000 && specks.Count < 60; tries++)
            {
                var at = new Vector3Int(4 + random.Next(N - 8), level - 9 + random.Next(10), 4 + random.Next(N - 8));
                var along = random.Next(3) == 0 ? Vector3Int.zero : random.Next(2) == 0 ? Vector3Int.right : new Vector3Int(0, 0, 1);
                var length = along == Vector3Int.zero ? 1 : 2 + random.Next(2);
                var free = true;
                for (var k = 0; k < length && free; k++)
                {
                    var c = at + along * k;
                    if (c.x <= 1 || c.z <= 1 || c.x >= N - 2 || c.z >= N - 2 || c.y <= 1 || c.y >= H - 2) free = false;
                    else
                        for (var dz = -1; dz <= 1 && free; dz++)
                        for (var dy = -1; dy <= 1 && free; dy++)
                        for (var dx = -1; dx <= 1 && free; dx++)
                            if (!Air(c.x + dx, c.y + dy, c.z + dz)) free = false;
                }

                if (!free) continue;
                for (var k = 0; k < length; k++)
                {
                    var density = (byte)(128 + random.Next(36));
                    g.Density[g.Index(at.x + along.x * k, at.y + along.y * k, at.z + along.z * k)] = density;
                    specks.Add((at + along * k, density));
                }
            }

            var tris = Draw(g);
            using var solver = new GranularSolver(g, palette, 16);

            // The highest face over each column of points (a step a quarter of a cell).
            const float step = 0.25f;
            var lo = new Vector2(centre.x - radius - 1f, centre.z - radius - 1f) * Cell;
            var columns = Mathf.CeilToInt((2f * radius + 2f) / step) + 1;
            var top = new float[columns * columns];
            for (var k = 0; k < top.Length; k++) top[k] = float.MinValue;
            for (var t = 0; t < tris.Count; t += 3)
            {
                Vector3 a = tris[t], b = tris[t + 1], c = tris[t + 2];
                var d = (b.z - c.z) * (a.x - c.x) + (c.x - b.x) * (a.z - c.z);
                if (Mathf.Abs(d) < 1e-12f) continue;
                int x0 = Mathf.Max(0, Mathf.FloorToInt((Mathf.Min(a.x, Mathf.Min(b.x, c.x)) - lo.x) / (step * Cell))),
                    x1 = Mathf.Min(columns - 1, Mathf.CeilToInt((Mathf.Max(a.x, Mathf.Max(b.x, c.x)) - lo.x) / (step * Cell))),
                    z0 = Mathf.Max(0, Mathf.FloorToInt((Mathf.Min(a.z, Mathf.Min(b.z, c.z)) - lo.y) / (step * Cell))),
                    z1 = Mathf.Min(columns - 1, Mathf.CeilToInt((Mathf.Max(a.z, Mathf.Max(b.z, c.z)) - lo.y) / (step * Cell)));
                for (var iz = z0; iz <= z1; iz++)
                for (var ix = x0; ix <= x1; ix++)
                {
                    float px = lo.x + ix * step * Cell, pz = lo.y + iz * step * Cell;
                    var u = ((b.z - c.z) * (px - c.x) + (c.x - b.x) * (pz - c.z)) / d;
                    var v = ((c.z - a.z) * (px - c.x) + (a.x - c.x) * (pz - c.z)) / d;
                    if (u < -1e-4f || v < -1e-4f || u + v > 1f + 1e-4f) continue;
                    var h = u * a.y + v * b.y + (1f - u - v) * c.y;
                    if (h > top[iz * columns + ix]) top[iz * columns + ix] = h;
                }
            }

            // The points of the crater's air with nothing drawn over them (2 cm clear), off the specks' own blobs.
            var points = new List<float3>();
            for (var iz = 0; iz < columns; iz++)
            for (var ix = 0; ix < columns; ix++)
            for (var y = level - 10f; y <= level + 1f; y += step)
            {
                var p = new Vector3(lo.x + ix * step * Cell, y * Cell, lo.y + iz * step * Cell);
                if (p.y < top[iz * columns + ix] + 0.02f) continue;
                var pc = p / Cell;
                var off = true;
                foreach (var (at, _) in specks)
                    if ((pc - (Vector3)at).sqrMagnitude < 4f && Trilinear(pc) >= VoxelGrid.Iso - 0.5f) off = false;
                if (off) points.Add(p);
            }

            var all = new NativeArray<float3>(points.ToArray(), Allocator.TempJob);
            var surfaces = new NativeArray<float4>(all.Length, Allocator.TempJob);
            var nearest = new NativeArray<float3>(all.Length, Allocator.TempJob);
            int inGround = 0, drawnIn = 0;
            var deepest = 0f;
            var where = new List<string>();
            try
            {
                solver.NearestSurfaces(all, surfaces, nearest, all.Length);
                for (var k = 0; k < all.Length; k++)
                {
                    var s = surfaces[k];
                    var inside = float.IsNaN(s.x) ? solver.InGround(all[k]) : s.x < -1e-3f;
                    if (!inside) continue;
                    inGround++;
                    if (!float.IsNaN(s.x))
                    {
                        drawnIn++;
                        deepest = Mathf.Max(deepest, -s.x);
                    }

                    if (where.Count < 4) where.Add($"{(Vector3)all[k] / Cell:F2} (cells): {(float.IsNaN(s.x) ? "by the density" : $"{-s.x:F3} m in, nearest {(Vector3)nearest[k] / Cell:F2}")}");
                }
            }
            finally
            {
                all.Dispose();
                surfaces.Dispose();
                nearest.Dispose();
            }

            var report = $"{specks.Count} specks, {points.Count} points under the open sky: in the ground {inGround} (by the faces {drawnIn}, " +
                         $"deepest {deepest:F2} m): {string.Join("; ", where)}";
            Debug.Log("[DrawnGround] " + report);
            Assert.Greater(points.Count, 20000, "(the crater's air)");
            Assert.AreEqual(0, inGround, report);
        }

        /// <summary>
        /// The mesher bounds each block of cells it draws (<see cref="VoxelGrid.NativeVertex"/>, after the cells): the
        /// farthest its vertices lie off their cells' middles along each axis, and the layers of cells it drew a face from —
        /// exactly: a grain's look at the ground passes over what cannot be near it by them.
        /// </summary>
        [TestCase("flat")]
        [TestCase("lumps")]
        [TestCase("slope")]
        [TestCase("mound")]
        public void TheMesher_BoundsEachBlocksVertices_AndTheLayersItDrewFacesFrom(string shape)
        {
            using var g = LumpyGround(shape);
            Draw(g);
            var vertex = g.NativeVertex;
            const int block = VoxelGrid.VertexBlock;
            int bx = VoxelGrid.VertexBlocks(N), by = VoxelGrid.VertexBlocks(H), bz = VoxelGrid.VertexBlocks(N);
            int faced = 0, empty = 0;
            for (var y = 0; y < by; y++)
            for (var z = 0; z < bz; z++)
            for (var x = 0; x < bx; x++)
            {
                var bound = vertex[g.Length + (y * bz + z) * bx + x];
                var far = int3.zero;
                var layers = 0;
                for (var cy = y * block; cy < math.min((y + 1) * block, H); cy++)
                for (var cz = z * block; cz < math.min((z + 1) * block, N); cz++)
                for (var cx = x * block; cx < math.min((x + 1) * block, N); cx++)
                {
                    var w = vertex[g.Index(cx, cy, cz)];
                    if ((w & VoxelGrid.HasVertex) != 0)
                        far = math.max(far, math.abs(new int3((sbyte)(w & 0xFF), (sbyte)((w >> 8) & 0xFF), (sbyte)((w >> 16) & 0xFF))));
                    if ((w & VoxelGrid.Edges) != 0) layers |= 1 << (cy - y * block);
                }

                var at = $"{shape}, block ({x}, {y}, {z})";
                Assert.AreEqual(far, new int3(bound & 0xFF, (bound >> 8) & 0xFF, (bound >> 16) & 0xFF), at + ": the farthest its vertices lie off their cells' middles");
                Assert.AreEqual(layers, (bound >> 24) & 0xFF, at + ": the layers of cells a face was drawn from");
                if (layers != 0) faced++;
                else empty++;
            }

            Assert.Greater(faced, 0, "(the ground crosses some blocks)");
            Assert.Greater(empty, 0, "(and some are all air or all ground)");
        }

        /// <summary>
        /// A grain's look at the drawn ground passes over the faces that cannot be near it by the blocks' bounds, and one in
        /// the air looks no further — and neither changes what any grain finds. Grains thrown onto the ground fly, land,
        /// roll, come to lie and go into the ground exactly as they do with every block's bound "anywhere, any layer" (what
        /// a host meshing chunks that are not aligned to the blocks writes: <see cref="VoxelGrid.AnyVertexBound"/>), to the bit.
        /// </summary>
        [TestCase("flat")]
        [TestCase("lumps")]
        [TestCase("slope")]
        [TestCase("mound")]
        public void WhatGrainsFind_DoesNotDependOnTheBlocksBounds(string shape)
        {
            var palette = new GroundPalette(new[]
            {
                new GroundMaterial { Name = "Soil", Hardness = 1, Color = Color.yellow, Granular = true, ReposeAngle = 34f },
                new GroundMaterial { Name = "Clay", Hardness = 2, Color = Color.red, Granular = true, ReposeAngle = 48f, CohesionHeight = 3 },
                new GroundMaterial { Name = "Rock", Hardness = 3, Color = Color.gray, ReposeAngle = 45f },
                GroundMaterial.Bedrock(Color.black),
            });
            var sync = BurstCompiler.Options.EnableBurstCompileSynchronously;
            BurstCompiler.Options.EnableBurstCompileSynchronously = true; // (both runs compiled alike from the first step)
            try
            {
                using var tight = LumpyGround(shape);
                using var loose = LumpyGround(shape);
                var tris = Draw(tight);
                Draw(loose);
                var bounds = loose.NativeVertex;
                for (var c = 0; c < loose.Length; c++)
                    if (bounds[c] != tight.NativeVertex[c]) Assert.Fail($"(both grounds drawn alike: cell {c})");
                for (var b = loose.Length; b < bounds.Length; b++) bounds[b] = VoxelGrid.AnyVertexBound;

                using var a = new GranularSolver(tight, palette, 2048) { AbsorbDelay = new Vector2(0.4f, 0.8f) };
                using var b2 = new GranularSolver(loose, palette, 2048) { AbsorbDelay = new Vector2(0.4f, 0.8f) };
                // Clods let go from up to three metres over the ground, thrown every way: in the air, landing, rolling down
                // the lumps and the slope, coming to lie, going into the ground.
                var random = new Unity.Mathematics.Random(0x5EEDu + (uint)shape.Length);
                for (var k = 0; k < 400; k++)
                {
                    var at = new Vector3(random.NextFloat(3f, N * Cell - 3f), 100f, random.NextFloat(3f, N * Cell - 3f));
                    Assert.IsTrue(Under(tris, at, out var ground, out _), "the ground is drawn there");
                    at.y = ground + random.NextFloat(0.2f, 3f);
                    var throwAt = new Vector3(random.NextFloat(-3f, 3f), random.NextFloat(-1f, 3f), random.NextFloat(-3f, 3f));
                    var radius = random.NextFloat(0.05f, 0.14f);
                    var units = 4 + (int)(random.NextFloat() * 12f);
                    a.Add(at, throwAt, Soil, GranularSolver.Mass, radius, 100f, units);
                    b2.Add(at, throwAt, Soil, GranularSolver.Mass, radius, 100f, units);
                }

                int flew = 0, lay = 0, went = 0;
                for (var step = 0; step < 180; step++)
                {
                    a.Step(Dt, float3.zero, false);
                    b2.Step(Dt, float3.zero, false);
                    a.Deposits.Clear();
                    b2.Deposits.Clear();
                    Assert.AreEqual(a.Count, b2.Count, $"{shape}, step {step}: as many grains");
                    var pa = a.Particles;
                    var pb = b2.Particles;
                    for (var i = 0; i < a.Count; i++)
                    {
                        SoilParticle p = pa[i], q = pb[i];
                        if (!math.all(p.Position == q.Position) || !math.all(p.Velocity == q.Velocity) || !math.all(p.Rotation.value == q.Rotation.value)
                            || !math.all(p.Spin == q.Spin) || p.Radius != q.Radius || p.Kind != q.Kind || p.Flags != q.Flags || p.Dead != q.Dead
                            || p.Units != q.Units || p.Rest != q.Rest || p.Slept != q.Slept || p.Flat != q.Flat || !math.all(p.DrawnTo == q.DrawnTo)
                            || !math.all(p.DrawnNormal == q.DrawnNormal) || !math.all(p.Normal == q.Normal))
                            Assert.Fail($"{shape}, step {step}: grain {i} differs — at ({p.Position.x:F4}, {p.Position.y:F4}, {p.Position.z:F4}) " +
                                        $"kind {p.Kind} flags {p.Flags}, with every block's bound \"anywhere\" at ({q.Position.x:F4}, {q.Position.y:F4}, {q.Position.z:F4}) kind {q.Kind} flags {q.Flags}");
                        if (p.Kind == GranularSolver.Mass && (p.Flags & GranularSolver.FlagAsleep) != 0) lay++;
                        else if (p.Kind == GranularSolver.Settle) went++;
                        else if (p.Kind == GranularSolver.Mass && math.length(p.Velocity) > 1f) flew++;
                    }
                }

                var report = $"{shape}: grain-steps in flight {flew}, lying asleep {lay}, going into the ground {went}";
                Debug.Log("[DrawnGround] " + report);
                Assert.Greater(flew, 5000, "(the grains flew: " + report + ")");
                Assert.Greater(lay, 2000, "(came to lie: " + report + ")");
                Assert.Greater(went, 2000, "(and went into the ground: " + report + ")");
            }
            finally
            {
                BurstCompiler.Options.EnableBurstCompileSynchronously = sync;
            }
        }
    }
}
