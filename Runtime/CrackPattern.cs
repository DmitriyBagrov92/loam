using System.Collections.Generic;
using UnityEngine;

namespace Loam
{
    /// <summary>
    /// How a bite breaks apart: an irregular Voronoi split of the dug face (jittered seeds, world-stable on the surface
    /// plane), one piece per cell (by whoever draws the grains) — so the pieces fill the bite without overlapping and
    /// without a grid.
    /// </summary>
    public static class CrackPattern
    {
        public struct Cell
        {
            /// <summary>Seed on the surface plane (world).</summary>
            public Vector3 Position;
            /// <summary>Distance from the bite's centre over its radius (0 centre … 1 rim).</summary>
            public float Radial;
        }

        /// <summary>Cell size (m) for a bite of <paramref name="radius"/>: ~30 pieces across its face, never crumbs nor slabs.</summary>
        public static float CellSize(float radius) => Mathf.Clamp(radius / 3.1f, 0.07f, 0.2f);

        public static void Basis(Vector3 normal, out Vector3 side, out Vector3 fwd)
        {
            side = Vector3.Cross(normal, Mathf.Abs(normal.y) < 0.9f ? Vector3.up : Vector3.right).normalized;
            fwd = Vector3.Cross(side, normal);
        }

        /// <summary>The cells whose seeds lie inside the bite's face (radius × <paramref name="reach"/>), centre first.</summary>
        public static void Cells(Vector3 center, Vector3 normal, float radius, float cell, List<Cell> result, float reach = 1f)
        {
            result.Clear();
            normal = normal.normalized;
            Basis(normal, out var side, out var fwd);
            var cu = Vector3.Dot(center, side) / cell;
            var cv = Vector3.Dot(center, fwd) / cell;
            var r = radius * reach / cell;
            var n = Mathf.CeilToInt(r) + 1;
            for (var j = -n; j <= n; j++)
            for (var i = -n; i <= n; i++)
            {
                var gx = Mathf.Floor(cu) + i;
                var gy = Mathf.Floor(cv) + j;
                var h = Hash22(gx, gy);
                var su = gx + 0.15f + 0.7f * h.x;
                var sv = gy + 0.15f + 0.7f * h.y;
                var du = su - cu;
                var dv = sv - cv;
                var d = Mathf.Sqrt(du * du + dv * dv);
                if (d > r) continue;
                result.Add(new Cell { Position = center + (side * du + fwd * dv) * cell, Radial = d * cell / radius });
            }

            result.Sort((a, b) => a.Radial.CompareTo(b.Radial));
        }

        /// <summary>The 2 → 2 hash a shader would use (Hoskins' hash22), in floats.</summary>
        public static Vector2 Hash22(float x, float y)
        {
            float px = Frac(x * 0.1031f), py = Frac(y * 0.1030f), pz = Frac(x * 0.0973f);
            var d = px * (py + 33.33f) + py * (pz + 33.33f) + pz * (px + 33.33f);
            px += d;
            py += d;
            pz += d;
            return new Vector2(Frac((px + py) * pz), Frac((px + pz) * py));
        }

        private static float Frac(float v) => v - Mathf.Floor(v);
    }
}
