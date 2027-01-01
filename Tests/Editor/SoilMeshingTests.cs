using NUnit.Framework;
using Unity.Collections;
using Unity.Jobs;
using Unity.Mathematics;
using UnityEngine;
using Loam;

namespace Loam.Tests
{
    public class SoilMeshingTests
    {
        private static VoxelGrid NoisyGrid(int size)
        {
            var g = new VoxelGrid(size, size, size, 0.5f);
            for (var y = 0; y < size; y++)
            for (var z = 0; z < size; z++)
            for (var x = 0; x < size; x++)
            {
                var h = size * 0.5f + Mathf.Sin(x * 0.4f) * 3f + Mathf.Cos(z * 0.3f) * 2f;
                var i = g.Index(x, y, z);
                g.Density[i] = (byte)Mathf.Clamp(Mathf.RoundToInt((h - y) * 90f + 128f), 0, 255);
                g.Material[i] = (byte)(y % 3);
                if (x > size / 2) g.Loose[i] = 1; // half the ground is poured spoil
            }

            return g;
        }

        [Test]
        public void BurstSurfaceNets_MatchesManagedMesher()
        {
            const int size = 34, chunk = 16;
            var g = NoisyGrid(size);
            var colors = new[] { new Color32(255, 0, 0, 255), new Color32(0, 255, 0, 255), new Color32(0, 0, 255, 255) };
            var nColors = new NativeArray<Color32>(colors, Allocator.TempJob);
            var origins = new NativeArray<int3>(new[] { new int3(0, 0, 0), new int3(16, 16, 0) }, Allocator.TempJob);
            var counts = new NativeArray<int>(2, Allocator.TempJob);
            var bounds = new NativeArray<float3x2>(2, Allocator.TempJob);
            var data = Mesh.AllocateWritableMeshData(2);
            using var noEase = new TerrainEaseHistory(16, 0);
            var noSlots = TerrainEaseHistory.NoneAround(2, Allocator.TempJob);
            new SurfaceNetsJob
            {
                HistoryAround = noSlots, HistorySlots = noSlots, HistoryWhich = noEase.Which, HistoryFrom = noEase.From, HistoryTo = noEase.To, HistoryFromLook = noEase.FromLook, HistoryToLook = noEase.ToLook,
                Vertex = g.NativeVertex, Density = g.NativeDensity, Material = g.NativeMaterial, Loose = g.NativeLoose, Detail = 1f, MaterialColors = nColors, ChunkOrigins = origins,
                SizeX = size, SizeY = size, SizeZ = size, ChunkSize = chunk, VoxelSize = g.VoxelSize, Output = data, IndexCounts = counts, Bounds = bounds,
            }.Schedule(2, 1).Complete();
            noSlots.Dispose();
            var meshes = new[] { new Mesh(), new Mesh() };
            Mesh.ApplyAndDisposeWritableMeshData(data, meshes);

            for (var k = 0; k < 2; k++)
            {
                var o = origins[k];
                var buf = new MeshBuffers();
                SurfaceNetsMesher.Build(g, o.x, o.y, o.z, chunk, colors, buf, new int[SurfaceNetsMesher.CacheSize(chunk)], 1f);
                Assert.Greater(buf.Indices.Count, 0, "chunk has surface");
                Assert.AreEqual(buf.Indices.Count, counts[k]);
                Assert.AreEqual(buf.Vertices.Count, meshes[k].vertexCount);
                var verts = meshes[k].vertices;
                var normals = meshes[k].normals;
                var cols = meshes[k].colors32;
                var looseSeen = 0;
                for (var i = 0; i < verts.Length; i += 37)
                {
                    Assert.Less((verts[i] - buf.Vertices[i]).sqrMagnitude, 1e-8f);
                    Assert.Less((normals[i] - buf.Normals[i]).sqrMagnitude, 1e-6f, "normals match");
                    Assert.AreEqual(buf.Colors[i].a, cols[i].a, "loose fraction (colour alpha) matches");
                    if (cols[i].a > 0) looseSeen++;
                }

                if (k == 1) Assert.Greater(looseSeen, 0, "loose ground is flagged for the shader");
                CollectionAssert.AreEqual(buf.Indices.ToArray(), meshes[k].triangles);
                var expected = new Bounds(buf.Vertices[0], Vector3.zero);
                foreach (var v in buf.Vertices) expected.Encapsulate(v);
                Assert.Less((meshes[k].GetSubMesh(0).bounds.size - expected.size).sqrMagnitude, 1e-6f, "chunk bounds must be real (culling)");
                Object.DestroyImmediate(meshes[k]);
            }

            nColors.Dispose();
            origins.Dispose();
            counts.Dispose();
            bounds.Dispose();
            g.Dispose();
        }

        /// <summary>The two meshers in ground of every kind, in chunks of every size: the same faces, and every vertex of them.</summary>
        [Test]
        public void TheJobsMesh_IsTheManagedOnes([ValueSource(typeof(PlainSurface), nameof(PlainSurface.Grounds))] string what, [Values(8, 10, 16, 24)] int chunk)
        {
            const int size = 48;
            using var g = new VoxelGrid(size, size, size, 0.5f);
            using (var d = PlainSurface.Ground(what, size)) for (var i = 0; i < d.Length; i++) g.Density[i] = d[i];
            var rng = new System.Random(9);
            for (var i = 0; i < g.Length; i++) (g.Material[i], g.Loose[i]) = ((byte)rng.Next(8), (byte)rng.Next(2));
            var colors = new[] { new Color32(255, 0, 0, 255), new Color32(0, 255, 0, 255), new Color32(0, 0, 255, 255) };
            int across = (size + chunk - 1) / chunk, n = across * across * across;
            using var kinds = new NativeArray<Color32>(colors, Allocator.TempJob);
            using var origins = new NativeArray<int3>(n, Allocator.TempJob);
            using var counts = new NativeArray<int>(n, Allocator.TempJob);
            using var bounds = new NativeArray<float3x2>(n, Allocator.TempJob);
            using var noEase = new TerrainEaseHistory(chunk, 0);
            using var noSlots = TerrainEaseHistory.NoneAround(n, Allocator.TempJob);
            for (var i = 0; i < n; i++)
            {
                var o = origins;
                o[i] = new int3(i % across, i / (across * across), i / across % across) * chunk;
            }

            var data = Mesh.AllocateWritableMeshData(n);
            new SurfaceNetsJob
            {
                HistoryAround = noSlots, HistorySlots = noSlots, HistoryWhich = noEase.Which, HistoryFrom = noEase.From, HistoryTo = noEase.To, HistoryFromLook = noEase.FromLook, HistoryToLook = noEase.ToLook,
                Vertex = g.NativeVertex, Density = g.NativeDensity, Material = g.NativeMaterial, Loose = g.NativeLoose, Detail = 1f, MaterialColors = kinds, ChunkOrigins = origins,
                SizeX = size, SizeY = size, SizeZ = size, ChunkSize = chunk, VoxelSize = g.VoxelSize, Output = data, IndexCounts = counts, Bounds = bounds,
            }.Schedule(n, 1).Complete();
            var buf = new MeshBuffers();
            var cache = new int[SurfaceNetsMesher.CacheSize(chunk)];
            var all = 0;
            for (var k = 0; k < n; k++)
            {
                SurfaceNetsMesher.Build(g, origins[k].x, origins[k].y, origins[k].z, chunk, colors, buf, cache, 1f);
                Assert.AreEqual(buf.Indices.Count, counts[k], $"chunk {k}: indices");
                if (counts[k] == 0) continue; // (a corner of the surface may lie in it all the same: the faces are the next chunk's)
                Assert.AreEqual(buf.Vertices.Count, data[k].vertexCount, $"chunk {k}: vertices");
                var indices = data[k].GetIndexData<int>();
                for (var i = 0; i < indices.Length; i++)
                    if (indices[i] != buf.Indices[i]) Assert.Fail($"chunk {k}: index {i} is {indices[i]}, the managed mesher's {buf.Indices[i]}");
                var verts = data[k].GetVertexData<TerrainVertex>();
                for (var i = 0; i < verts.Length; i++)
                {
                    var v = verts[i];
                    Color32 c = v.Color, d = buf.Colors[i];
                    var off = math.cmax(new float4(math.distance(v.Position, buf.Vertices[i]), math.distance(v.Normal, buf.Normals[i]), math.distance(v.WeightsA, buf.WeightsA[i]), math.distance(v.WeightsB, buf.WeightsB[i])));
                    if (off > 1e-4f || math.abs(c.r - d.r) + math.abs(c.g - d.g) + math.abs(c.b - d.b) + math.abs(c.a - d.a) > 4)
                        Assert.Fail($"chunk {k}: vertex {i} at {v.Position}, lit by {v.Normal}, {c}, {v.WeightsA} {v.WeightsB} — the managed mesher's at {buf.Vertices[i]}, {buf.Normals[i]}, {d}, {buf.WeightsA[i]} {buf.WeightsB[i]}");
                }

                all += verts.Length;
            }

            data.Dispose();
            Assert.Greater(all, 2000, "there was ground to mesh");
        }
    }
}
