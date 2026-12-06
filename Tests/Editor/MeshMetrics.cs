using System.Collections.Generic;
using UnityEngine;
using Loam;

namespace Loam.Tests
{
    /// <summary>Measures of how smooth a terrain mesh is — shared by the tests of digging, collapse and deposit shapes.</summary>
    public static class MeshMetrics
    {
        /// <summary>The mesh of the grid's cells (0 .. size − 1)³, by the managed mesher (no detail relief).</summary>
        public static MeshBuffers Build(VoxelGrid g, int size, int layers = 1)
        {
            var colors = new Color32[layers];
            for (var i = 0; i < layers; i++) colors[i] = new Color32(255, 255, 255, 255);
            var buffers = new MeshBuffers();
            SurfaceNetsMesher.Build(g, 0, 0, 0, size, colors, buffers, new int[SurfaceNetsMesher.CacheSize(size)]);
            return buffers;
        }

        /// <summary>
        /// The sharpest fold of the mesh inside a box (voxel units): the largest angle (degrees) between two triangles that
        /// share an edge. <paramref name="where"/> = where it is. A knife cut is 60–90°; ground that looks moulded stays
        /// under ~35°.
        /// </summary>
        public static float MaxFold(MeshBuffers b, float voxelSize, Vector3 min, Vector3 max, out Vector3 where)
        {
            var normals = new List<Vector3>();
            var byEdge = new Dictionary<long, int>();
            var worst = 0f;
            where = default;
            for (var t = 0; t + 2 < b.Indices.Count; t += 3)
            {
                int i0 = b.Indices[t], i1 = b.Indices[t + 1], i2 = b.Indices[t + 2];
                Vector3 p0 = b.Vertices[i0], p1 = b.Vertices[i1], p2 = b.Vertices[i2];
                var c = (p0 + p1 + p2) / 3f / voxelSize;
                var n = Vector3.Cross(p1 - p0, p2 - p0).normalized;
                var tri = normals.Count;
                normals.Add(n);
                if (c.x < min.x || c.y < min.y || c.z < min.z || c.x > max.x || c.y > max.y || c.z > max.z) continue;
                foreach (var (a, e) in new[] { (i0, i1), (i1, i2), (i2, i0) })
                {
                    var key = (long)Mathf.Min(a, e) << 32 | (uint)Mathf.Max(a, e);
                    if (byEdge.TryGetValue(key, out var other))
                    {
                        var angle = Vector3.Angle(n, normals[other]);
                        if (angle > worst)
                        {
                            worst = angle;
                            where = c;
                        }
                    }
                    else byEdge[key] = tri;
                }
            }

            return worst;
        }

        /// <summary>
        /// How far the shading normals lean from the surface they shade: the largest angle (degrees), inside the box,
        /// between a vertex normal and the area-weighted normal of the triangles around that vertex.
        /// </summary>
        public static float MaxNormalError(MeshBuffers b, float voxelSize, Vector3 min, Vector3 max, out Vector3 where)
        {
            var face = new Vector3[b.Vertices.Count];
            for (var t = 0; t + 2 < b.Indices.Count; t += 3)
            {
                int i0 = b.Indices[t], i1 = b.Indices[t + 1], i2 = b.Indices[t + 2];
                var n = Vector3.Cross(b.Vertices[i1] - b.Vertices[i0], b.Vertices[i2] - b.Vertices[i0]); // length = 2 × area
                face[i0] += n;
                face[i1] += n;
                face[i2] += n;
            }

            var worst = 0f;
            where = default;
            for (var i = 0; i < face.Length; i++)
            {
                if (face[i].sqrMagnitude < 1e-12f) continue;
                var p = b.Vertices[i] / voxelSize;
                if (p.x < min.x || p.y < min.y || p.z < min.z || p.x > max.x || p.y > max.y || p.z > max.z) continue;
                var angle = Vector3.Angle(face[i], b.Normals[i]);
                if (angle > worst)
                {
                    worst = angle;
                    where = p;
                }
            }

            return worst;
        }
    }
}
