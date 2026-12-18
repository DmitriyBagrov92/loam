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
    /// The terrain mesh must end exactly on the field's boundary, at the border columns' own height: the static ground
    /// outside the field is built to that line. A rim that floats inside the field (or sags with the surface detail)
    /// leaves the outer ground standing proud of it — a step whose side shows the underground along the whole border.
    /// </summary>
    public class TerrainBorderTests
    {
        private const int Size = 40, Chunk = 16;
        private const float Vs = 0.5f, BorderHeight = 24f;
        private static readonly int[] Hardness = { 1, 1, 1, 1, 1, 1, 1, 1 };
        private static readonly Color32[] Colors = { new Color32(255, 255, 255, 255) };

        /// <summary>Rolling ground that is level along the border (as the world generator leaves it).</summary>
        private static VoxelGrid Field()
        {
            var g = new VoxelGrid(Size, Size, Size, Vs);
            for (var y = 0; y < Size; y++)
            for (var z = 0; z < Size; z++)
            for (var x = 0; x < Size; x++)
            {
                var edge = Mathf.Min(Mathf.Min(x, Size - 1 - x), Mathf.Min(z, Size - 1 - z));
                var inside = Mathf.Clamp01((edge - 2) / 5f);
                var h = BorderHeight + inside * (Mathf.Sin(x * 0.33f) * 2.2f + Mathf.Cos(z * 0.27f) * 1.7f);
                g.Density[g.Index(x, y, z)] = (byte)Mathf.Clamp(Mathf.RoundToInt((h - y) * 90f + 128f), 0, 255);
            }

            return g;
        }

        /// <summary>World-space triangles of the whole field's mesh.</summary>
        private static List<(Vector3 a, Vector3 b, Vector3 c)> Triangles(VoxelGrid g)
        {
            var result = new List<(Vector3, Vector3, Vector3)>();
            var buf = new MeshBuffers();
            var cache = new int[SurfaceNetsMesher.CacheSize(Chunk)];
            for (var oy = 0; oy < Size; oy += Chunk)
            for (var oz = 0; oz < Size; oz += Chunk)
            for (var ox = 0; ox < Size; ox += Chunk)
            {
                SurfaceNetsMesher.Build(g, ox, oy, oz, Chunk, Colors, buf, cache, 1f);
                var origin = new Vector3(ox, oy, oz) * Vs;
                for (var i = 0; i + 2 < buf.Indices.Count; i += 3)
                    result.Add((buf.Vertices[buf.Indices[i]] + origin, buf.Vertices[buf.Indices[i + 1]] + origin, buf.Vertices[buf.Indices[i + 2]] + origin));
            }

            return result;
        }

        private static List<Vector3> Vertices(VoxelGrid g)
        {
            var result = new List<Vector3>();
            var buf = new MeshBuffers();
            var cache = new int[SurfaceNetsMesher.CacheSize(Chunk)];
            for (var oy = 0; oy < Size; oy += Chunk)
            for (var oz = 0; oz < Size; oz += Chunk)
            for (var ox = 0; ox < Size; ox += Chunk)
            {
                SurfaceNetsMesher.Build(g, ox, oy, oz, Chunk, Colors, buf, cache, 1f);
                var used = new HashSet<int>(buf.Indices);
                var origin = new Vector3(ox, oy, oz) * Vs;
                foreach (var i in used) result.Add(buf.Vertices[i] + origin);
            }

            return result;
        }

        /// <summary>Distance of a vertex from the field boundary on <paramref name="side"/> (m, inward).</summary>
        private static float Inward(Vector3 v, string side)
        {
            var max = (Size - 1) * Vs;
            return side == "west" ? v.x : side == "east" ? max - v.x : side == "south" ? v.z : max - v.z;
        }

        /// <summary>The mesh's vertices within <paramref name="within"/> m of the boundary on <paramref name="side"/>.</summary>
        private static List<Vector3> Rim(List<Vector3> vertices, string side, float within = 0.5f * Vs + 0.2f)
        {
            var rim = new List<Vector3>();
            foreach (var v in vertices)
            {
                var d = Inward(v, side);
                if (d < within && d > -1e-3f) rim.Add(v); // by default: the outermost ring of cells (the flange is outside)
            }

            rim.Sort((a, b) => a.x != b.x ? a.x.CompareTo(b.x) : a.z != b.z ? a.z.CompareTo(b.z) : a.y.CompareTo(b.y));
            return rim;
        }

        [TestCase("west")]
        [TestCase("east")]
        [TestCase("south")]
        [TestCase("north")]
        public void Mesh_EndsOnTheFieldBoundary_AtTheBorderHeight(string side)
        {
            var g = Field();
            var rim = Rim(Vertices(g), side);
            g.Dispose();
            Assert.Greater(rim.Count, Size - 4, "the border has a rim");
            // The border columns cross the surface at this height (density 127.5 between two cells).
            var height = (BorderHeight + 0.5f / 90f) * Vs;
            foreach (var v in rim)
            {
                Assert.AreEqual(0f, Inward(v, side), 1e-4f, $"{side}: the mesh ends on the boundary, not {Inward(v, side):0.000} m inside it ({v})");
                Assert.AreEqual(height, v.y, 0.003f, $"{side}: the rim sits at the border's own height ({v})");
            }
        }

        /// <summary>
        /// The generated world's border: a soft density ramp whose surface lies exactly on a cell boundary in the outermost
        /// columns and a hair lower one column in — the surface cell there has no crossing on its boundary face at all.
        /// </summary>
        [TestCase("west")]
        [TestCase("east")]
        [TestCase("south")]
        [TestCase("north")]
        public void Rim_IsAtTheBorderColumnsHeight_EvenWhenTheSurfaceCellMissesTheBoundaryFace(string side)
        {
            var g = new VoxelGrid(Size, Size, Size, Vs);
            for (var y = 0; y < Size; y++)
            for (var z = 0; z < Size; z++)
            for (var x = 0; x < Size; x++)
            {
                var edge = Mathf.Min(Mathf.Min(x, Size - 1 - x), Mathf.Min(z, Size - 1 - z));
                var h = BorderHeight - (edge == 0 ? 0f : 0.0625f) - Mathf.Clamp01((edge - 1) / 4f) * 0.4f;
                g.Density[g.Index(x, y, z)] = (byte)Mathf.Clamp(Mathf.RoundToInt((h - y) * 64f + 128f), 0, 255);
            }

            var vertices = Vertices(g);
            g.Dispose();
            var rim = Rim(vertices, side, 1e-3f);
            Assert.Greater(rim.Count, Size - 4, "the mesh has a rim on the boundary");
            var height = (BorderHeight + 0.5f / 64f) * Vs;
            foreach (var v in rim) Assert.AreEqual(height, v.y, 0.003f, $"{side}: every rim vertex sits at the border columns' height ({v})");
        }

        [TestCase("west")]
        [TestCase("east")]
        [TestCase("south")]
        [TestCase("north")]
        public void Rim_TurnsDownAndOut_UnderTheGroundOutside(string side)
        {
            var g = Field();
            var triangles = Triangles(g);
            g.Dispose();
            var height = (BorderHeight + 0.5f / 90f) * Vs;
            var max = (Size - 1) * Vs;
            var strip = 0;
            float reach = 0f, lowest = height;
            foreach (var (a, b, c) in triangles)
            {
                var outside = 0;
                foreach (var v in new[] { a, b, c })
                {
                    var d = Inward(v, side);
                    if (d >= -1e-3f) continue;
                    outside++;
                    reach = Mathf.Max(reach, -d);
                    lowest = Mathf.Min(lowest, v.y);
                    Assert.Less(v.y, height - 0.1f, $"{side}: outside the field the mesh is under the outer ground ({v})");
                }

                if (outside == 0) continue;
                strip++;
                Assert.Greater(Vector3.Cross(b - a, c - a).y, 0f, $"{side}: the flange faces up ({a} {b} {c})");
            }

            Assert.Greater(strip, (Size - 4) * 2 - 2, $"{side}: the flange runs the whole border");
            Assert.Greater(reach, 0.3f, "it reaches well under the outer ground");
            Assert.Less(lowest, height - 0.2f);
            // The corners are closed too: the flange of a corner cell goes out diagonally.
            var corners = 0;
            foreach (var (a, b, c) in triangles)
            {
                foreach (var v in new[] { a, b, c })
                {
                    if ((v.x < -0.3f || v.x > max + 0.3f) && (v.z < -0.3f || v.z > max + 0.3f)) corners++;
                }
            }

            Assert.GreaterOrEqual(corners, 8, "all four corners have their diagonal flange vertex in two triangles");
        }

        [TestCase("a blast beside the border")]
        [TestCase("a shovel pit beside the border")]
        [TestCase("spoil piled beside the border")]
        public void Rim_DoesNotMove_WhateverHappensBesideIt(string what)
        {
            var g = Field();
            var before = Rim(Vertices(g), "west", 1e-3f);
            Assert.Greater(before.Count, Size - 4, "the mesh has a rim on the boundary");
            var at = new Vector3(2f + VoxelEditor.EdgeMargin, BorderHeight, Size * 0.5f);
            switch (what)
            {
                case "a blast beside the border":
                    VoxelEditor.Blast(g, at, 4.5f, 99, Vector3.zero, 0f, Hardness);
                    break;
                case "a shovel pit beside the border":
                    var removed = new int[8];
                    for (var i = 0; i < 80; i++)
                        VoxelEditor.Scoop(g, at + new Vector3((i % 3) - 2f, -(i / 20), (i % 7) - 3f), Vector3.down, 0.8f, 0.8f, 600, 9, Hardness, removed);
                    break;
                default:
                    var granular = new[] { true, true, true, true, true, true, true, true };
                    var touched = new List<int>();
                    for (var z = Size / 2 - 3; z <= Size / 2 + 3; z++)
                    for (var x = VoxelEditor.EdgeMargin; x < VoxelEditor.EdgeMargin + 4; x++)
                        VoxelEditor.Deposit(g, granular, g.Index(x, (int)BorderHeight + 1, z), 0, 700, touched);
                    break;
            }

            var after = Rim(Vertices(g), "west", 1e-3f);
            g.Dispose();
            Assert.AreEqual(before.Count, after.Count, $"{what}: the rim keeps its vertices");
            for (var i = 0; i < before.Count; i++)
            {
                Assert.AreEqual(0f, after[i].x, 1e-4f, $"{what}: the rim stays on the boundary");
                Assert.Less((before[i] - after[i]).magnitude, 1e-4f, $"{what}: rim vertex {before[i]} moved to {after[i]}");
            }
        }

        [Test]
        public void BurstMesher_AgreesWithTheManagedOne_OnTheBorder()
        {
            var g = Field();
            var nColors = new NativeArray<Color32>(Colors, Allocator.TempJob);
            var origins = new NativeArray<int3>(new[] { new int3(0, 16, 0), new int3(32, 16, 32) }, Allocator.TempJob);
            var counts = new NativeArray<int>(2, Allocator.TempJob);
            var bounds = new NativeArray<float3x2>(2, Allocator.TempJob);
            var data = Mesh.AllocateWritableMeshData(2);
            using var noEase = new TerrainEaseHistory(16, 0);
            var noSlots = TerrainEaseHistory.NoneAround(2, Allocator.TempJob);
            new SurfaceNetsJob
            {
                HistoryAround = noSlots, HistorySlots = noSlots, HistoryWhich = noEase.Which, HistoryFrom = noEase.From, HistoryTo = noEase.To, HistoryFromLook = noEase.FromLook, HistoryToLook = noEase.ToLook,
                Vertex = g.NativeVertex, Density = g.NativeDensity, Material = g.NativeMaterial, Loose = g.NativeLoose, Detail = 1f, MaterialColors = nColors, ChunkOrigins = origins,
                SizeX = Size, SizeY = Size, SizeZ = Size, ChunkSize = Chunk, VoxelSize = g.VoxelSize, Output = data, IndexCounts = counts, Bounds = bounds,
            }.Schedule(2, 1).Complete();
            noSlots.Dispose();
            var meshes = new[] { new Mesh(), new Mesh() };
            Mesh.ApplyAndDisposeWritableMeshData(data, meshes);
            for (var k = 0; k < 2; k++)
            {
                var o = origins[k];
                var buf = new MeshBuffers();
                SurfaceNetsMesher.Build(g, o.x, o.y, o.z, Chunk, Colors, buf, new int[SurfaceNetsMesher.CacheSize(Chunk)], 1f);
                var verts = meshes[k].vertices;
                Assert.Greater(verts.Length, 0, "the corner chunk has surface");
                Assert.AreEqual(buf.Vertices.Count, verts.Length);
                var onBoundary = 0;
                for (var i = 0; i < verts.Length; i++)
                {
                    Assert.Less((verts[i] - buf.Vertices[i]).sqrMagnitude, 1e-8f, "the two meshers agree");
                    var world = verts[i] + new Vector3(o.x, o.y, o.z) * Vs;
                    if (world.x < 1e-4f || world.z < 1e-4f || world.x > (Size - 1) * Vs - 1e-4f || world.z > (Size - 1) * Vs - 1e-4f) onBoundary++;
                }

                Assert.Greater(onBoundary, 10, "and both end on the field boundary");
                CollectionAssert.AreEqual(buf.Indices.ToArray(), meshes[k].triangles);
                Object.DestroyImmediate(meshes[k]);
            }

            nColors.Dispose();
            origins.Dispose();
            counts.Dispose();
            bounds.Dispose();
            g.Dispose();
        }
    }
}
