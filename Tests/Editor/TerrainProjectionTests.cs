using System.Collections.Generic;
using NUnit.Framework;
using UnityEngine;
using Loam;

namespace Loam.Tests
{
    /// <summary>
    /// The terrain photo textures must not smear over freshly cut ground. Each scene is meshed the way the game does it and
    /// every triangle's texture stretch is measured with the shader's own projection rule (<see cref="TerrainProjection"/>).
    /// </summary>
    public class TerrainProjectionTests
    {
        private const int Size = 40;
        private const float Smear = 1.75f; // biplanar mapping tops out at √3 ≈ 1.73 on a face square to no axis; above that it is a smear
        private static readonly int[] Hardness = { 1, 1, 1, 1, 1, 1, 1, 1 };

        private static VoxelGrid RollingGround()
        {
            var g = new VoxelGrid(Size, Size, Size, 0.5f);
            for (var y = 0; y < Size; y++)
            for (var z = 0; z < Size; z++)
            for (var x = 0; x < Size; x++)
            {
                var h = Size * 0.62f + Mathf.Sin(x * 0.21f) * 1.6f + Mathf.Cos(z * 0.17f) * 1.3f;
                var i = g.Index(x, y, z);
                g.Density[i] = (byte)Mathf.Clamp(Mathf.RoundToInt((h - y) * 90f + 128f), 0, 255);
                g.Material[i] = (byte)(y > Size * 0.5f ? 0 : 1);
            }

            return g;
        }

        /// <summary>A pit dug bite by bite with a shovel: irregular walls, thin ridges between bites.</summary>
        private static void ShovelPit(VoxelGrid g)
        {
            var rng = new System.Random(7);
            var removed = new int[8];
            for (var round = 0; round < 7; round++)
            for (var i = 0; i < 60; i++)
            {
                var x = Size * 0.5f + ((float)rng.NextDouble() - 0.5f) * 5f;
                var z = Size * 0.5f + ((float)rng.NextDouble() - 0.5f) * 5f;
                var y = Size - 2;
                while (y > 1 && g.Density[g.Index(Mathf.RoundToInt(x), y, Mathf.RoundToInt(z))] < VoxelGrid.Iso) y--;
                var axis = (Vector3.down + new Vector3((float)rng.NextDouble() - 0.5f, 0f, (float)rng.NextDouble() - 0.5f)).normalized;
                VoxelEditor.Scoop(g, new Vector3(x, y + 0.5f, z), axis, 0.56f, 0.6f, 255, 9, Hardness, removed);
            }
        }

        /// <summary>A blast crater: a clean, near-binary cut with a softened rim.</summary>
        private static void Crater(VoxelGrid g) =>
            VoxelEditor.Blast(g, new Vector3(Size * 0.5f, Size * 0.6f, Size * 0.5f), 5.5f, 99, Vector3.zero, 0f, Hardness);

        /// <summary>A block that broke out whole (a structural collapse clears cells outright): square, binary edges.</summary>
        private static void BrokenBlock(VoxelGrid g)
        {
            for (var y = Size / 2; y < Size; y++)
            for (var z = 14; z < 25; z++)
            for (var x = 13; x < 27; x++)
            {
                if (x + z > 44 && y < Size / 2 + 4) continue; // a step left in one corner
                g.Density[g.Index(x, y, z)] = 0;
            }
        }

        private static IEnumerable<(Vector3 face, Vector3 a, Vector3 b, Vector3 c)> Triangles(VoxelGrid g)
        {
            const int chunk = 16;
            var buf = new MeshBuffers();
            var cache = new int[SurfaceNetsMesher.CacheSize(chunk)];
            var colors = new[] { new Color32(255, 255, 255, 255), new Color32(255, 255, 255, 255) };
            for (var oy = 0; oy < Size; oy += chunk)
            for (var oz = 0; oz < Size; oz += chunk)
            for (var ox = 0; ox < Size; ox += chunk)
            {
                SurfaceNetsMesher.Build(g, ox, oy, oz, chunk, colors, buf, cache, 1f);
                for (var i = 0; i + 2 < buf.Indices.Count; i += 3)
                {
                    int i0 = buf.Indices[i], i1 = buf.Indices[i + 1], i2 = buf.Indices[i + 2];
                    var face = Vector3.Cross(buf.Vertices[i1] - buf.Vertices[i0], buf.Vertices[i2] - buf.Vertices[i0]);
                    if (face.sqrMagnitude < 1e-8f) continue; // a sliver has no area to smear on
                    yield return (face.normalized, buf.Normals[i0], buf.Normals[i1], buf.Normals[i2]);
                }
            }
        }

        /// <summary>Worst stretch over the scene's triangles, sampled where the shader interpolates to: corners and centre.</summary>
        private static void Measure(VoxelGrid g, out float worstShown, out float worstBySmoothNormal, out int smearedBySmoothNormal, out int triangles)
        {
            worstShown = 0f;
            worstBySmoothNormal = 0f;
            smearedBySmoothNormal = 0;
            triangles = 0;
            foreach (var (face, a, b, c) in Triangles(g))
            {
                triangles++;
                var smeared = false;
                foreach (var n in new[] { a, b, c, (a + b + c).normalized })
                {
                    worstShown = Mathf.Max(worstShown, TerrainProjection.Stretch(face, TerrainProjection.Normal(face, n)));
                    var raw = TerrainProjection.Stretch(face, n);
                    worstBySmoothNormal = Mathf.Max(worstBySmoothNormal, raw);
                    smeared |= raw > Smear;
                }

                if (smeared) smearedBySmoothNormal++;
            }
        }

        [TestCase("shovel pit")]
        [TestCase("blast crater")]
        [TestCase("broken block")]
        public void DugGround_TexturesAreNeverSmeared(string scene)
        {
            var g = RollingGround();
            switch (scene)
            {
                case "shovel pit": ShovelPit(g); break;
                case "blast crater": Crater(g); break;
                default: BrokenBlock(g); break;
            }

            Measure(g, out var shown, out var bySmooth, out var smearedBySmooth, out var triangles);
            g.Dispose();
            Assert.Greater(triangles, 500, "the scene has a surface");
            // The scene must contain the trap: faces whose smooth normal would pick a smearing projection.
            Assert.Greater(smearedBySmooth, 0, $"{scene}: no face disagrees with its smooth normals (worst {bySmooth:0.00}) — the scene tests nothing");
            Assert.LessOrEqual(shown, Smear, $"{scene}: a texture is stretched ×{shown:0.00} ({smearedBySmooth} of {triangles} faces smear by the smooth normal, worst ×{bySmooth:0.00})");
        }

        [Test]
        public void ProjectionNormal_FollowsTheFace_WhateverTheSmoothNormalSays()
        {
            // A wall whose gradient normal says "floor": the top-down photo would run down it.
            var wall = new Vector3(0f, 0.1f, -0.995f).normalized;
            Assert.Greater(TerrainProjection.Stretch(wall, Vector3.up), 5f, "the smooth normal alone smears it");
            Assert.Less(TerrainProjection.Stretch(wall, TerrainProjection.Normal(wall, Vector3.up)), 1.1f);

            // The slope measured in the game: face 38° from up, vertex normal 24° off toward the wall.
            var slope = new Vector3(-0.29f, 0.79f, -0.53f).normalized;
            var leaning = new Vector3(-0.31f, 0.5f, -0.81f).normalized;
            Assert.Greater(TerrainProjection.Stretch(slope, leaning), 1.8f);
            Assert.Less(TerrainProjection.Stretch(slope, TerrainProjection.Normal(slope, leaning)), 1.35f);

            // The side comes from the smooth normal (a face seen from behind is the same face).
            Assert.Less((TerrainProjection.Normal(-slope, leaning) - slope).magnitude, 1e-5f);
            // Whatever the face, the texture never goes past the biplanar limit.
            var rng = new System.Random(3);
            for (var i = 0; i < 2000; i++)
            {
                var f = new Vector3((float)rng.NextDouble() - 0.5f, (float)rng.NextDouble() - 0.5f, (float)rng.NextDouble() - 0.5f).normalized;
                Assert.LessOrEqual(TerrainProjection.Stretch(f, TerrainProjection.Normal(f, Vector3.up)), 1.7325f, f.ToString("F3"));
            }
        }

        /// <summary>By the shape's normal a photo runs on over the corners between faces; where a face stands off the shape, by the face.</summary>
        [TestCase(5f)]
        [TestCase(12f)]
        [TestCase(20f)]
        [TestCase(27f)]
        [TestCase(75f)]
        public void ShapeNormal_JoinsTheFaces_ButNeverSmears(float off)
        {
            var rng = new System.Random(11);
            Vector3 Any() => new Vector3((float)rng.NextDouble() - 0.5f, (float)rng.NextDouble() - 0.5f, (float)rng.NextDouble() - 0.5f).normalized;
            for (var i = 0; i < 1000; i++)
            {
                var shape = Any();
                var face = Quaternion.AngleAxis(off, Vector3.Cross(shape, Any()).normalized) * shape;
                var n = TerrainProjection.ShapeNormal(face, shape);
                if (off < 14f) Assert.Less(Vector3.Angle(n, shape), 1f, "close by: the shape picks, whatever the face");
                if (off > 26f) Assert.Less(Vector3.Angle(n, face), 1f, "well off: the face picks");
                Assert.LessOrEqual(TerrainProjection.Stretch(face, n), 2.9f, $"face {face:F3}, shape {shape:F3}");
            }
        }
    }
}
