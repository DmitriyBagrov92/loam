using System.Collections.Generic;
using NUnit.Framework;
using UnityEngine;
using Loam;

namespace Loam.Tests
{
    /// <summary>Digging a sphere (hardness, the edge strip) and meshing (an empty grid, a sphere's faces, seams between chunks).</summary>
    public class DigAndMeshTests
    {
        private static readonly int[] Hardness = { 1, 3, 255 };

        private static VoxelGrid SolidBlock(int size = 16, byte material = 0)
        {
            var g = new VoxelGrid(size, size, size, 0.5f);
            for (var i = 0; i < g.Length; i++)
            {
                g.Density[i] = 255;
                g.Material[i] = material;
            }

            return g;
        }

        [Test]
        public void DigSphere_SoftGround_RemovesDensity()
        {
            var g = SolidBlock();
            var r = VoxelEditor.DigSphere(g, new Vector3(8, 8, 8), 2f, 255f, 1, Hardness);
            Assert.IsTrue(r.Changed);
            Assert.Less(g.Density[g.Index(8, 8, 8)], VoxelGrid.Iso);
            Assert.AreEqual(255, g.Density[g.Index(8, 8, 12)], "outside radius untouched");
        }

        [Test]
        public void DigSphere_TooHard_IsBlockedAndUnchanged()
        {
            var g = SolidBlock(material: 1);
            var r = VoxelEditor.DigSphere(g, new Vector3(8, 8, 8), 2f, 255f, 2, Hardness);
            Assert.IsFalse(r.Changed);
            Assert.IsTrue(r.Blocked);
            Assert.AreEqual(3, r.BlockingHardness);
        }

        [Test]
        public void DigSphere_NeverTouchesEdgeMargin()
        {
            var g = SolidBlock();
            VoxelEditor.DigSphere(g, new Vector3(0, 8, 8), 3f, 255f, 1, Hardness);
            Assert.AreEqual(255, g.Density[g.Index(0, 8, 8)]);
            Assert.AreEqual(255, g.Density[g.Index(1, 8, 8)]);
        }

        [Test]
        public void SurfaceNets_EmptyGrid_ProducesNoTriangles()
        {
            var g = new VoxelGrid(16, 16, 16, 1f);
            var buf = new MeshBuffers();
            SurfaceNetsMesher.Build(g, 0, 0, 0, 16, new Color32[] { Color.white }, buf, new int[SurfaceNetsMesher.CacheSize(16)]);
            Assert.IsTrue(buf.IsEmpty);
        }

        [Test]
        public void SurfaceNets_Sphere_TrianglesFaceOutward()
        {
            var g = new VoxelGrid(20, 20, 20, 1f);
            var c = new Vector3(10, 10, 10);
            for (var y = 0; y < 20; y++)
            for (var z = 0; z < 20; z++)
            for (var x = 0; x < 20; x++)
            {
                var d = Vector3.Distance(new Vector3(x, y, z), c);
                g.Density[g.Index(x, y, z)] = (byte)Mathf.Clamp(Mathf.RoundToInt(128 + (5f - d) * 64f), 0, 255);
            }

            var buf = new MeshBuffers();
            SurfaceNetsMesher.Build(g, 0, 0, 0, 20, new Color32[] { Color.white }, buf, new int[SurfaceNetsMesher.CacheSize(20)]);
            Assert.Greater(buf.Indices.Count, 100);

            for (var t = 0; t < buf.Indices.Count; t += 3)
            {
                var a = buf.Vertices[buf.Indices[t]];
                var b = buf.Vertices[buf.Indices[t + 1]];
                var cc = buf.Vertices[buf.Indices[t + 2]];
                var faceNormal = Vector3.Cross(b - a, cc - a);
                var outward = (a + b + cc) / 3f - c;
                Assert.Greater(Vector3.Dot(faceNormal, outward), 0f, $"triangle {t / 3} faces inward");
            }

            for (var v = 0; v < buf.Vertices.Count; v++)
            {
                Assert.Greater(Vector3.Dot(buf.Normals[v], buf.Vertices[v] - c), 0f, "vertex normal points outward");
            }
        }

        [Test]
        public void SurfaceNets_TwoChunks_ShareSeamVertices()
        {
            // A flat floor across two chunks: both chunks must place identical vertices along the seam.
            var g = new VoxelGrid(32, 16, 16, 1f);
            for (var y = 0; y < 16; y++)
            for (var z = 0; z < 16; z++)
            for (var x = 0; x < 32; x++)
            {
                var h = 6f + 2f * Mathf.Sin(x * 0.4f) + Mathf.Cos(z * 0.3f);
                g.Density[g.Index(x, y, z)] = (byte)Mathf.Clamp(Mathf.RoundToInt(128 + (h - y) * 64f), 0, 255);
            }

            var colors = new Color32[] { Color.white };
            var a = new MeshBuffers();
            var b = new MeshBuffers();
            SurfaceNetsMesher.Build(g, 0, 0, 0, 16, colors, a, new int[SurfaceNetsMesher.CacheSize(16)]);
            SurfaceNetsMesher.Build(g, 16, 0, 0, 16, colors, b, new int[SurfaceNetsMesher.CacheSize(16)]);

            // Vertices of cell x = 15 appear in both (A owns them, B references them for its x = 16 edges) at exactly the same
            // place; no other cell is in both. Relaxed vertices may leave their cell, so match by set, not by an x window.
            var seamA = new HashSet<Vector3Int>();
            foreach (var v in a.Vertices) seamA.Add(Vector3Int.RoundToInt(v * 1000f));
            var matched = 0;
            foreach (var v in b.Vertices)
                if (seamA.Contains(Vector3Int.RoundToInt((v + new Vector3(16, 0, 0)) * 1000f))) matched++;

            var relaxed = new Unity.Collections.NativeArray<Unity.Mathematics.float4>(17 * 17 * 17, Unity.Collections.Allocator.Temp);
            SurfaceRelax.Vertices(g.NativeDensity, 32, 16, 16, new Unity.Mathematics.int3(16, 0, 0), 16, relaxed);
            var cell15 = 0;
            for (var y = 0; y < 17; y++)
            for (var z = 0; z < 17; z++)
            {
                if (relaxed[(y * 17 + z) * 17].w <= 0f) continue;
                cell15++;
                // Cells on the field's border ring carry a second vertex (the rim's flange), shared across the seam as well.
                if (SurfaceRelax.OnBorder(15, z - 1, 32, 16)) cell15++;
            }
            relaxed.Dispose();
            g.Dispose();

            Assert.Greater(cell15, 0);
            Assert.AreEqual(cell15, matched);
        }

    }
}
