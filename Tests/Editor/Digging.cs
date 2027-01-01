using System.Collections.Generic;
using UnityEngine;

namespace Loam.Tests
{
    /// <summary>Somebody at work on the ground of a <see cref="DrawnWorld"/>, stroke by stroke: each kind of work in the same way every time.</summary>
    internal sealed class Digging
    {
        public static readonly Vector3 Middle = new Vector3(31f, 27f, 31f); // (cells)
        private static readonly int[] Hardness = { 1, 1, 1, 1, 1, 1, 1, 1 };
        private static readonly bool[] Granular = { true, true, true, true, true, true, true, true };

        public readonly string What;
        /// <summary>How many strokes a test looks at, and the seconds between two.</summary>
        public readonly int Strokes;
        public readonly float Pace;
        private readonly VoxelGrid _g;
        private readonly System.Random _rng = new System.Random(3);
        private readonly int[] _removed = new int[8];
        private Vector3 _aim = Middle + Vector3.up;
        private float _heading;

        public Digging(string what, VoxelGrid g)
        {
            What = what;
            _g = g;
            (Strokes, Pace) = what switch
            {
                "drilling" => (24, 1f / 15f),
                "a heap grows" => (24, 1f / 30f),
                "blasts" => (5, 0.3f),
                "blocks fall out" => (6, 0.3f),
                "a lump comes and goes" => (14, 0.1f),
                "a roof is drilled through" => (26, 1f / 15f),
                "a roof is blasted" => (4, 0.25f),
                _ => (14, 0.25f),
            };
            if (what == "a pit is filled") for (var i = 0; i < 60; i++) Scoop(Middle + new Vector3(Around(6f), 1.5f - i / 14f, Around(6f)), Vector3.down);
            if (what.StartsWith("a roof")) Box(25, 20, 25, 38, 25, 38, 0);
            if (what == "a wall is dug into") Box(25, 18, 25, 36, 40, 38, 0);
        }

        private float Around(float r) => ((float)_rng.NextDouble() - 0.5f) * r;

        private DigResult Scoop(Vector3 at, Vector3 way, float wide = 1.3f, float deep = 1f, int units = 1600) =>
            VoxelEditor.Scoop(_g, at, way, wide, deep, units, 9, Hardness, _removed);

        private void Box(int x0, int y0, int z0, int x1, int y1, int z1, byte density)
        {
            for (var y = y0; y <= y1; y++)
            for (var z = z0; z <= z1; z++)
            for (var x = x0; x <= x1; x++) _g.Density[_g.Index(x, y, z)] = density;
        }

        /// <summary>Stroke <paramref name="i"/>: false if nothing came of it. The cells it changed.</summary>
        public bool Stroke(int i, out Vector3Int min, out Vector3Int max)
        {
            DigResult r;
            (min, max) = (Vector3Int.one * 99, Vector3Int.one * -99);
            switch (What)
            {
                case "biting":
                    r = Scoop(Middle + new Vector3(Around(5f), 1.5f - i / 4f, Around(5f)), Vector3.down);
                    break;
                case "a roof falls in":
                    r = Scoop(Middle + new Vector3(Around(8f), 2f - i / 11f, Around(8f)), Vector3.down);
                    break;
                case "a roof is drilled through": // (one narrow shaft, a little wider where it comes out)
                    r = Scoop(Middle + new Vector3(Around(1.5f), 2.5f - i * 0.25f, Around(1.5f)), Vector3.down, 1.1f, 0.7f, 260);
                    break;
                case "a wall is dug into":
                    r = Scoop(new Vector3(37f + i * 0.12f, 23f + Around(5f), 31f + Around(6f)), new Vector3(1f, -0.2f, 0f).normalized);
                    break;
                case "drilling":
                    _heading += Around(1.4f);
                    _aim += new Vector3(Mathf.Cos(_heading), -0.35f, Mathf.Sin(_heading)) * 0.16f;
                    r = Scoop(_aim, new Vector3(Mathf.Cos(_heading), -1f, Mathf.Sin(_heading)).normalized, 1.1f, 0.7f, 260);
                    break;
                case "blasts":
                case "a roof is blasted":
                {
                    var b = VoxelEditor.Blast(_g, Middle + new Vector3(Around(7f), What == "blasts" ? -i * 0.8f : 1f, Around(7f)), 4f + (float)_rng.NextDouble() * 3f, 99, Vector3.zero, 0f, Hardness);
                    (min, max) = (b.Min, b.Max);
                    return max.x >= min.x;
                }
                case "a lump comes and goes": // (in a chunk of its own, which is empty again then)
                {
                    int x = 20 + i / 4, size = i % 4 == 3 ? 0 : 2 + i % 4;
                    Box(18, 36, 18, 30, 46, 30, 0);
                    if (size > 0) Box(x, 39, 22, x + size, 39 + size, 22 + size, 220);
                    (min, max) = (new Vector3Int(18, 36, 18), new Vector3Int(30, 46, 30));
                    return true;
                }
                case "blocks fall out":
                {
                    int x = 26 + i % 3 * 3, z = 26 + i / 3 * 3, y = 26 - i % 2 * 2;
                    Box(x, y, z, x + 3, y + 4, z + 3, 0);
                    (min, max) = (new Vector3Int(x, y, z), new Vector3Int(x + 3, y + 4, z + 3));
                    return true;
                }
                default: // (it grows, clod by clod)
                {
                    var touched = new List<int>();
                    for (var q = 0; q < (What == "a heap grows" ? 14 : 40); q++)
                    {
                        float off = Mathf.Sqrt((float)_rng.NextDouble()) * 4.5f, a = (float)_rng.NextDouble() * 6.283f;
                        int x = Mathf.RoundToInt(31 + Mathf.Cos(a) * off), z = Mathf.RoundToInt(31 + Mathf.Sin(a) * off), y = 44;
                        while (y > 1 && _g.Density[_g.Index(x, y - 1, z)] < 200) y--;
                        if (y < 28f + 5f - off) VoxelEditor.Deposit(_g, Granular, _g.Index(x, y, z), 0, 200, touched);
                    }

                    foreach (var c in touched)
                    {
                        _g.Decompose(c, out var x, out var y, out var z);
                        (min, max) = (Vector3Int.Min(min, new Vector3Int(x, y, z)), Vector3Int.Max(max, new Vector3Int(x, y, z)));
                    }

                    return touched.Count > 0;
                }
            }

            (min, max) = (r.Min, r.Max);
            return max.x >= min.x;
        }
    }
}
