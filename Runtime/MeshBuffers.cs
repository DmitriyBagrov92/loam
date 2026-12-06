using System.Collections.Generic;
using UnityEngine;

namespace Loam
{
    /// <summary>Reusable mesh building lists (avoid per-rebuild allocations).</summary>
    public sealed class MeshBuffers
    {
        public readonly List<Vector3> Vertices = new List<Vector3>(4096);
        public readonly List<Vector3> Normals = new List<Vector3>(4096);
        public readonly List<Color32> Colors = new List<Color32>(4096);
        public readonly List<int> Indices = new List<int>(8192);
        /// <summary>Terrain only: per-vertex ground-layer weights (layers 0-3 / 4-7) → UV0 / UV1.</summary>
        public readonly List<Vector4> WeightsA = new List<Vector4>(4096);
        public readonly List<Vector4> WeightsB = new List<Vector4>(4096);

        public bool IsEmpty => Indices.Count == 0;

        public void Clear()
        {
            Vertices.Clear();
            Normals.Clear();
            Colors.Clear();
            Indices.Clear();
            WeightsA.Clear();
            WeightsB.Clear();
        }

        /// <summary>Adds a quad, fixing winding so its front face points along <paramref name="normal"/>.</summary>
        public void AddQuad(Vector3 a, Vector3 b, Vector3 c, Vector3 d, Vector3 normal, Color32 color)
        {
            var start = Vertices.Count;
            Vertices.Add(a);
            Vertices.Add(b);
            Vertices.Add(c);
            Vertices.Add(d);
            for (var i = 0; i < 4; i++)
            {
                Normals.Add(normal);
                Colors.Add(color);
            }

            if (Vector3.Dot(Vector3.Cross(b - a, c - a), normal) >= 0f)
            {
                Indices.Add(start); Indices.Add(start + 1); Indices.Add(start + 2);
                Indices.Add(start); Indices.Add(start + 2); Indices.Add(start + 3);
            }
            else
            {
                Indices.Add(start); Indices.Add(start + 2); Indices.Add(start + 1);
                Indices.Add(start); Indices.Add(start + 3); Indices.Add(start + 2);
            }
        }

        public void ApplyTo(Mesh mesh)
        {
            mesh.Clear();
            mesh.SetVertices(Vertices);
            mesh.SetNormals(Normals);
            mesh.SetColors(Colors);
            if (WeightsA.Count == Vertices.Count && Vertices.Count > 0)
            {
                mesh.SetUVs(0, WeightsA);
                mesh.SetUVs(1, WeightsB);
            }

            mesh.SetTriangles(Indices, 0, true);
        }
    }
}
