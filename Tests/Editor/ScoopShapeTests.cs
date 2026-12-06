using System.Linq;
using NUnit.Framework;
using UnityEngine;
using Loam;

namespace Loam.Tests
{
    /// <summary>Shape of a tool scoop: it keeps its volume budget and leaves rounded rims, not sharp folds.</summary>
    public class ScoopShapeTests
    {
        private const int Size = 32;
        private static readonly int[] Hardness = { 1 };

        /// <summary>Natural ground (64 density/voxel like the generator) with a 4-voxel vertical step at x = 15.5.</summary>
        private static VoxelGrid Ground(bool step)
        {
            var g = new VoxelGrid(Size, Size, Size, 0.5f);
            for (var y = 0; y < Size; y++)
            for (var z = 0; z < Size; z++)
            for (var x = 0; x < Size; x++)
            {
                var depth = 16f - y;
                if (step) depth = Mathf.Max(Mathf.Min(16f - y, 15.5f - x), 12f - y);
                g.Density[g.Index(x, y, z)] = (byte)Mathf.Clamp(Mathf.RoundToInt(127.5f + depth * 64f), 0, 255);
            }

            return g;
        }

        /// <summary>Iso-surface height of a column (linear interpolation of the crossing, topmost).</summary>
        private static float Height(VoxelGrid g, int x, int z)
        {
            for (var y = Size - 2; y >= 0; y--)
            {
                float lo = g.Density[g.Index(x, y, z)], hi = g.Density[g.Index(x, y + 1, z)];
                if (lo >= 127.5f && hi < 127.5f) return y + (lo - 127.5f) / (lo - hi);
            }

            return 0f;
        }

        private static int Total(VoxelGrid g)
        {
            var sum = 0;
            for (var i = 0; i < g.Length; i++) sum += g.Density[i];
            return sum;
        }

        [Test]
        public void Scoop_RemovesAboutTheBudget()
        {
            using var g = Ground(false);
            var before = Total(g);
            var removed = new int[1];
            const int budget = 184; // 0.09 m³ at 0.5 m voxels
            var r = VoxelEditor.Scoop(g, new Vector3(16, 16.2f, 16), new Vector3(0.3f, -1f, 0.2f), 1.1f, 0.95f, budget, 1, Hardness, removed);
            Assert.That(r.Removed, Is.InRange(budget * 0.85f, budget * 1.02f));
            Assert.AreEqual(r.Removed, removed[0]);
            Assert.AreEqual(before - r.Removed, Total(g), "removed density matches the grid");
        }

        [Test]
        public void ScoopDent_StaysVisibleInMesh()
        {
            // Smoothing must not melt a fresh dent away. Plain Surface Nets already shows a narrow dent ~2/3 as deep as the
            // voxels (1.30 of 1.91); symmetric smoothing flattened it to 0.81, the one-sided one keeps ~1.0.
            using var g = Ground(false);
            var removed = new int[1];
            for (var i = 0; i < 3; i++)
                VoxelEditor.Scoop(g, new Vector3(16, Height(g, 16, 16) - 0.2f, 16), Vector3.down, 1.1f, 0.95f, 245, 1, Hardness, removed);
            var voxelDent = 16f - Height(g, 16, 16);

            var buffers = new MeshBuffers();
            SurfaceNetsMesher.Build(g, 0, 0, 0, Size - 1, new[] { new Color32(255, 255, 255, 255) }, buffers,
                new int[SurfaceNetsMesher.CacheSize(Size - 1)]);
            var lowest = float.MaxValue;
            foreach (var v in buffers.Vertices)
            {
                var p = v / 0.5f;
                if (Mathf.Abs(p.x - 16.5f) < 2f && Mathf.Abs(p.z - 16.5f) < 2f) lowest = Mathf.Min(lowest, p.y);
            }

            var meshDent = 16f - lowest;
            Assert.Greater(voxelDent, 0.8f, "three scoops dug a dent");
            Assert.Greater(meshDent, voxelDent * 0.5f, $"the mesh keeps the dent (voxels {voxelDent:F2}, mesh {meshDent:F2})");
        }

        [Test]
        public void ChunkSeam_StaysClosedAfterLocalEdit()
        {
            // Chunks A | B | C along x (16 cells each). A scoop in B three cells from the A|B seam: every chunk the rebuild
            // box touches is remeshed; the seam must match and a chunk outside the box must not have changed at all.
            const int chunk = 16;
            using var g = new VoxelGrid(chunk * 3 + 1, Size, Size, 0.5f);
            for (var y = 0; y < Size; y++)
            for (var z = 0; z < Size; z++)
            for (var x = 0; x < g.SizeX; x++)
            {
                var h = 16f + Mathf.Sin(x * 0.3f) + Mathf.Cos(z * 0.25f);
                g.Density[g.Index(x, y, z)] = (byte)Mathf.Clamp(Mathf.RoundToInt(127.5f + (h - y) * 64f), 0, 255);
            }

            var colors = new[] { new Color32(255, 255, 255, 255) };
            MeshBuffers Mesh(int cx)
            {
                var b = new MeshBuffers();
                SurfaceNetsMesher.Build(g, cx, 0, 0, chunk, colors, b, new int[SurfaceNetsMesher.CacheSize(chunk)]);
                return b;
            }

            var cBefore = Mesh(chunk * 2).Vertices.ToArray();
            var removed = new int[1];
            var r = VoxelEditor.Scoop(g, new Vector3(chunk + 3, Height(g, chunk + 3, 16) - 0.2f, 16), Vector3.down, 1.1f, 0.95f, 300,
                1, Hardness, removed);
            Assert.IsTrue(r.Changed);
            var min = r.Min;
            var max = r.Max;
            // What a host re-meshes after an edit: the changed cells and as far round them as the smoothing reaches.
            min -= Vector3Int.one * (SurfaceRelax.Iterations + 1);
            max += Vector3Int.one * (SurfaceRelax.Iterations + 1);
            Assert.Less(min.x, chunk, "chunk A is remeshed too");
            Assert.Less(max.x, chunk * 2, "chunk C is outside the rebuild box");

            CollectionAssert.AreEqual(cBefore, Mesh(chunk * 2).Vertices.ToArray(), "a chunk outside the box is unaffected");
            var a = Mesh(0);
            var b = Mesh(chunk);
            var inA = new System.Collections.Generic.HashSet<Vector3Int>(a.Vertices.Select(v => Vector3Int.RoundToInt(v * 1000f)));
            var shared = b.Vertices.Count(v => inA.Contains(Vector3Int.RoundToInt((v + new Vector3(chunk * 0.5f, 0f, 0f)) * 1000f)));
            Assert.Greater(shared, 10, "A and B share their seam vertices exactly");
        }

        [Test]
        public void HoleLip_MeshIsRounded()
        {
            // The mesh of a 2 m vertical step (a dug hole's wall) must not fold sharply at the lip: Surface Nets alone turns the
            // 90° corner into creases of ~60°; relaxed vertices spread the lip over a few cells (the foot only a little).
            using var g = Ground(true);
            var buffers = new MeshBuffers();
            SurfaceNetsMesher.Build(g, 0, 0, 0, Size - 1, new[] { new Color32(255, 255, 255, 255) }, buffers,
                new int[SurfaceNetsMesher.CacheSize(Size - 1)]);
            var lip = MaxFold(buffers, 6f, Size - 6f, 14.5f);
            Assert.Less(lip, 28f, $"the lip of the wall is rounded (sharpest at {Where})");
            var foot = MaxFold(buffers, 6f, Size - 6f, 0f);
            Assert.Less(foot, 45f, $"the foot of the wall is softened too (sharpest at {Where})");
        }

        private static Vector3 Where;

        /// <summary>Largest angle (degrees) between the normals of two triangles sharing an edge, inside x/z ∈ (lo, hi).</summary>
        private static float MaxFold(MeshBuffers b, float lo, float hi, float minY)
        {
            var normals = new System.Collections.Generic.List<Vector3>();
            var byEdge = new System.Collections.Generic.Dictionary<long, int>();
            var max = 0f;
            for (var t = 0; t + 2 < b.Indices.Count; t += 3)
            {
                int i0 = b.Indices[t], i1 = b.Indices[t + 1], i2 = b.Indices[t + 2];
                Vector3 p0 = b.Vertices[i0], p1 = b.Vertices[i1], p2 = b.Vertices[i2];
                var c = (p0 + p1 + p2) / 3f / 0.5f; // voxel units
                var n = Vector3.Cross(p1 - p0, p2 - p0).normalized;
                var tri = normals.Count;
                normals.Add(n);
                if (c.x < lo || c.x > hi || c.z < lo || c.z > hi || c.y < minY) continue;
                foreach (var (a, e) in new[] { (i0, i1), (i1, i2), (i2, i0) })
                {
                    var key = (long)Mathf.Min(a, e) << 32 | (uint)Mathf.Max(a, e);
                    if (byEdge.TryGetValue(key, out var other))
                    {
                        var ang = Vector3.Angle(n, normals[other]);
                        if (ang > max) { max = ang; Where = c; }
                    }
                    else byEdge[key] = tri;
                }
            }

            return max;
        }
    }
}
