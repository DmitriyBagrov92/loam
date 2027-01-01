using System.Collections.Generic;
using NUnit.Framework;
using Unity.Mathematics;
using UnityEngine;
using Loam;

namespace Loam.Tests
{
    /// <summary>
    /// The finer ground that is drawn (<see cref="TerrainRefineJob"/>): softer edges between faces, light that matches the
    /// shape, no gap between chunks however finely each is split, never far from the ground that is touched, and untouched
    /// ground left alone.
    /// </summary>
    public class TerrainRefineTests
    {
        private const int Size = DrawnWorld.Size;
        private static readonly int[] Hardness = { 1, 1, 1, 1, 1, 1, 1, 1 };
        private static readonly bool[] Granular = { true, true, true, true, true, true, true, true };

        // The hole lies across the corner where eight chunks meet (16, 16 → 32, 32 in cells).
        private static readonly Vector3 Middle = new Vector3(31f, 27f, 31f);

        private static void Dig(VoxelGrid g, string what)
        {
            var removed = new int[8];
            var rng = new System.Random(7);
            switch (what)
            {
                case "pit":
                    for (var i = 0; i < 260; i++)
                    {
                        var at = Middle + new Vector3(((float)rng.NextDouble() - 0.5f) * 7f, 1f - i / 45f, ((float)rng.NextDouble() - 0.5f) * 7f);
                        VoxelEditor.Scoop(g, at, Vector3.down, 1.3f, 1f, 900, 9, Hardness, removed);
                    }

                    break;
                case "wall":
                    for (var y = 14; y < 34; y++)
                    for (var z = 24; z < 40; z++)
                    for (var x = 25; x < 40; x++) g.Density[g.Index(x, y, z)] = 0;
                    break;
                case "crater":
                    VoxelEditor.Blast(g, Middle, 7f, 99, Vector3.zero, 0f, Hardness);
                    break;
                case "heap":
                    var touched = new List<int>();
                    for (var i = 0; i < 900; i++)
                    {
                        var r = Mathf.Sqrt((float)rng.NextDouble()) * 6f;
                        var a = (float)rng.NextDouble() * 6.283f;
                        int x = Mathf.RoundToInt(31 + Mathf.Cos(a) * r), z = Mathf.RoundToInt(31 + Mathf.Sin(a) * r), y = 45;
                        while (y > 1 && g.Density[g.Index(x, y - 1, z)] >= 200) y++;
                        while (y > 1 && g.Density[g.Index(x, y - 1, z)] < 200) y--;
                        if (y < 28f + 6f - r) VoxelEditor.Deposit(g, Granular, g.Index(x, y, z), 0, 200, touched);
                    }

                    break;
                case "crust": // a roof a cell or two thick over a hollow
                    for (var y = 20; y < 27; y++)
                    for (var z = 25; z < 38; z++)
                    for (var x = 25; x < 38; x++) g.Density[g.Index(x, y, z)] = 0;
                    break;
            }
        }

        private static bool Inner(Vector3 p) => p.x > 5f && p.z > 5f && p.x < 19f && p.z < 19f;

        private static (long, long, long) Key(Vector3 p) => (Bits(p.x), Bits(p.y), Bits(p.z));
        private static long Bits(float f) => System.BitConverter.SingleToInt32Bits(f == 0f ? 0f : f);

        /// <summary>The mean angle (°) by which neighbouring faces of the dug ground turn, by the length of their edges.</summary>
        private static float Kink(List<Face> faces)
        {
            var edges = new Dictionary<((long, long, long), (long, long, long)), Vector3>();
            float sum = 0f, weight = 0f;
            foreach (var f in faces)
            {
                if (!Inner(f.Middle) || f.Cross.sqrMagnitude < 1e-12f) continue;
                var n = f.Cross.normalized;
                foreach (var (a, b) in new[] { (f.A, f.B), (f.B, f.C), (f.C, f.A) })
                {
                    if (edges.TryGetValue((Key(b), Key(a)), out var other))
                    {
                        var w = (a - b).magnitude;
                        sum += Vector3.Angle(n, other) * w;
                        weight += w;
                    }

                    edges[(Key(a), Key(b))] = n;
                }
            }

            return sum / weight;
        }

        [TestCase("pit")]
        [TestCase("wall")]
        [TestCase("crater")]
        public void FacesOfDugGround_TurnSofterFromOneToTheNext(string what)
        {
            using var w = new DrawnWorld();
            Dig(w.Grid, what);
            List<Face> coarse = new List<Face>(), fine = new List<Face>();
            w.Draw(_ => 4, 0f, 0f, coarse, fine);
            float was = Kink(coarse), now = Kink(fine);
            Assert.Greater(was, 3f, $"{what}: the coarse ground has corners to soften");
            Assert.Less(now, was * 0.65f, $"{what}: neighbouring faces turn {now:0.0}° on average, the coarse ones {was:0.0}°");
        }

        /// <summary>The mean angle (°) between a face and the light its corners give it.</summary>
        private static float LightOff(List<Face> faces)
        {
            float sum = 0f, weight = 0f;
            foreach (var f in faces)
            {
                var area = f.Cross.magnitude;
                if (area < 1e-6f || !Inner(f.Middle)) continue;
                sum += Vector3.Angle(f.Cross, f.Na + f.Nb + f.Nc) * area;
                weight += area;
            }

            return sum / weight;
        }

        [TestCase("pit", 1f)]
        [TestCase("wall", 0f)]
        [TestCase("heap", 1f)]
        [TestCase("crater", 0f)]
        public void DugGround_IsLitByTheShapeItIsDrawnWith(string what, float relief)
        {
            using var w = new DrawnWorld();
            Dig(w.Grid, what);
            List<Face> coarse = new List<Face>(), fine = new List<Face>();
            w.Draw(_ => 4, relief, 0f, coarse, fine);
            float was = LightOff(coarse), now = LightOff(fine);
            Assert.Less(now, was * 0.8f, $"{what}: light is {now:0.0}° off the faces, on the coarse ground {was:0.0}°");
        }

        [TestCase("pit", "all fine")]
        [TestCase("pit", "every chunk its own")]
        [TestCase("wall", "every chunk its own")]
        [TestCase("crater", "every chunk its own")]
        [TestCase("heap", "every chunk its own")]
        [TestCase("crater", "easing")]
        [TestCase("pit", "easing")]
        public void BetweenChunks_ThereIsNoGap(string what, string how)
        {
            using var w = new DrawnWorld();
            var easing = how == "easing";
            int Level(int3 c) => how == "all fine" ? 4 : 1 << ((c.x + c.y * 2 + c.z) % 3);
            if (easing) w.Draw(Level, 1f, 100f, null, null);
            Dig(w.Grid, what);
            var fine = new List<Face>();
            w.Draw(Level, 1f, 101f, null, fine);
            // Each edge between two drawn points has a face on either side: an odd number of them is a gap. (Not by their
            // winding: the mesher turns a folded quad round, see QuadCut. A point is where it comes from and where it goes.)
            var walked = new Dictionary<(((long, long, long), (long, long, long)), ((long, long, long), (long, long, long))), int>();
            var moving = 0;
            foreach (var f in fine)
            {
                (Vector3 p, Vector3 from)[] v = { (f.A, f.FromA), (f.B, f.FromB), (f.C, f.FromC) };
                for (var i = 0; i < 3; i++)
                {
                    var (p, pf) = v[i];
                    var (q, qf) = v[(i + 1) % 3];
                    if ((p - pf).sqrMagnitude > 1e-6f) moving++;
                    var a = (Key(p), Key(pf));
                    var b = (Key(q), Key(qf));
                    if (a == b) continue; // (a side drawn coarser: its spare points fall together)
                    var edge = walked.ContainsKey((b, a)) ? (b, a) : (a, b);
                    walked[edge] = walked.TryGetValue(edge, out var n) ? n + 1 : 1;
                }
            }

            if (easing) Assert.Greater(moving, 500, "the ground is on the move");
            var open = 0;
            var where = "";
            foreach (var e in walked)
            {
                if (e.Value % 2 == 0) continue;
                var (x, y, z) = e.Key.Item1.Item1;
                var p = new Vector3(System.BitConverter.Int32BitsToSingle((int)x), System.BitConverter.Int32BitsToSingle((int)y), System.BitConverter.Int32BitsToSingle((int)z));
                if (!Inner(p)) continue; // (the world's rim is open)
                open++;
                if (open < 5) where += p.ToString("F3") + " ";
            }

            Assert.Greater(fine.Count, 5000, "the ground is drawn");
            Assert.AreEqual(0, open, $"{what}, {how}: {open} edges have a face on one side only, at {where}");
        }

        private static float Distance(Vector3 p, in Face f)
        {
            Vector3 ab = f.B - f.A, ac = f.C - f.A, ap = p - f.A;
            float d1 = Vector3.Dot(ab, ap), d2 = Vector3.Dot(ac, ap);
            if (d1 <= 0f && d2 <= 0f) return ap.magnitude;
            var bp = p - f.B;
            float d3 = Vector3.Dot(ab, bp), d4 = Vector3.Dot(ac, bp);
            if (d3 >= 0f && d4 <= d3) return bp.magnitude;
            var vc = d1 * d4 - d3 * d2;
            if (vc <= 0f && d1 >= 0f && d3 <= 0f) return (p - (f.A + ab * (d1 / (d1 - d3)))).magnitude;
            var cp = p - f.C;
            float d5 = Vector3.Dot(ab, cp), d6 = Vector3.Dot(ac, cp);
            if (d6 >= 0f && d5 <= d6) return cp.magnitude;
            var vb = d5 * d2 - d1 * d6;
            if (vb <= 0f && d2 >= 0f && d6 <= 0f) return (p - (f.A + ac * (d2 / (d2 - d6)))).magnitude;
            var va = d3 * d6 - d5 * d4;
            if (va <= 0f && d4 - d3 >= 0f && d5 - d6 >= 0f) return (p - (f.B + (f.C - f.B) * ((d4 - d3) / (d4 - d3 + d5 - d6)))).magnitude;
            var s = 1f / (va + vb + vc);
            return (p - (f.A + ab * (vb * s) + ac * (vc * s))).magnitude;
        }

        /// <summary>How far drawn ground is from the ground that is touched: the mean and the farthest (m).</summary>
        [TestCase("pit")]
        [TestCase("wall")]
        [TestCase("heap")]
        [TestCase("crust")]
        [TestCase("crater")]
        public void WhatIsDrawn_StaysCloseToWhatIsTouched(string what)
        {
            using var w = new DrawnWorld();
            Dig(w.Grid, what);
            List<Face> coarse = new List<Face>(), fine = new List<Face>();
            w.Draw(_ => 4, 1f, 0f, coarse, fine);
            var near = new Dictionary<Vector3Int, List<int>>();
            for (var i = 0; i < coarse.Count; i++)
            {
                var f = coarse[i];
                var lo = Vector3Int.FloorToInt((Vector3.Min(f.A, Vector3.Min(f.B, f.C)) - Vector3.one * 0.12f) * 2f);
                var hi = Vector3Int.FloorToInt((Vector3.Max(f.A, Vector3.Max(f.B, f.C)) + Vector3.one * 0.12f) * 2f);
                for (var y = lo.y; y <= hi.y; y++)
                for (var z = lo.z; z <= hi.z; z++)
                for (var x = lo.x; x <= hi.x; x++)
                {
                    var c = new Vector3Int(x, y, z);
                    if (!near.TryGetValue(c, out var list)) near[c] = list = new List<int>();
                    list.Add(i);
                }
            }

            float sum = 0f, most = 0f;
            var n = 0;
            foreach (var f in fine)
            {
                if (!Inner(f.Middle)) continue;
                var best = 1f;
                if (near.TryGetValue(Vector3Int.FloorToInt(f.A * 2f), out var list))
                    foreach (var i in list) best = Mathf.Min(best, Distance(f.A, coarse[i]));
                sum += best;
                most = Mathf.Max(most, best);
                n++;
            }

            TestContext.WriteLine($"{what}: mean {sum / n * 100f:0.0} cm, most {most * 100f:0.0} cm");
            Assert.Less(most, 0.0305f, $"{what}: the farthest");
            Assert.Less(sum / n, 0.015f, $"{what}: on average");
        }

        [TestCase("pit")]
        [TestCase("crater")]
        [TestCase("heap")]
        [TestCase("crust")]
        public void NoFaceIsTurnedIntoTheGround(string what)
        {
            using var w = new DrawnWorld();
            Dig(w.Grid, what);
            List<Face> coarse = new List<Face>(), fine = new List<Face>();
            w.Draw(_ => 4, 1f, 0f, coarse, fine);
            float Turned(List<Face> faces)
            {
                float turned = 0f, all = 0f;
                foreach (var f in faces)
                {
                    if (!Inner(f.Middle)) continue;
                    var a = f.Cross.magnitude;
                    all += a;
                    if (Vector3.Dot(f.Cross, f.Na + f.Nb + f.Nc) < 0f) turned += a;
                }

                return turned / all;
            }

            float was = Turned(coarse), now = Turned(fine);
            Assert.LessOrEqual(now, was + 0.0005f, $"{what}: {now:P3} of the drawn ground faces away from its own light, of the coarse {was:P3}");
        }

        [Test]
        public void UntouchedGround_IsDrawnAsItWas()
        {
            using var w = new DrawnWorld();
            List<Face> coarse = new List<Face>(), fine = new List<Face>();
            w.Draw(_ => 4, 1f, 0f, coarse, fine);
            Assert.AreEqual(coarse.Count, fine.Count, "not split");
            for (var i = 0; i < coarse.Count; i++)
            {
                Assert.AreEqual(0f, (coarse[i].Middle - fine[i].Middle).magnitude, 1e-5f, "nor moved");
                Assert.AreEqual(0f, (coarse[i].Cross - fine[i].Cross).magnitude, 1e-5f, "nor turned");
            }
        }

        /// <summary>The package's own view: finer to look at where it was dug, the same to touch, and gone with it.</summary>
        [TestCase(1)]
        [TestCase(2)]
        [TestCase(4)]
        public void GroundView_DrawsDugGroundFiner_AndCollidesPlainly(int fineness)
        {
            using var w = new DrawnWorld();
            for (var z = 0; z < Size; z++)
            for (var x = 0; x < Size; x++)
            {
                w.Grid.Surface[z * Size + x] = 28f;
                for (var y = 0; y < Size; y++) w.Grid.Density[w.Grid.Index(x, y, z)] = VoxelGrid.SurfaceDensity(28f, y);
            }

            Dig(w.Grid, "crater");
            var go = new GameObject("view");
            var view = go.AddComponent<GroundView>();
            view.Fineness = fineness;
            view.Show(w.Grid, new GroundPalette(new[] { new GroundMaterial { Name = "Soil", Hardness = 1, Relief = GroundRelief.Soil }, new GroundMaterial { Name = "Clay", Hardness = 1 }, new GroundMaterial { Name = "Rock", Hardness = 1, Relief = GroundRelief.Rock } }));
            int drawn = 0, touched = 0;
            foreach (var c in go.GetComponentsInChildren<MeshCollider>())
            {
                if (c.sharedMesh != null) touched += c.sharedMesh.vertexCount;
                var m = c.GetComponent<MeshFilter>().sharedMesh;
                if (c.sharedMesh != null) drawn += m.vertexCount;
            }

            view.Hide();
            Object.DestroyImmediate(go);
            Assert.Greater(touched, 1000);
            if (fineness == 1) Assert.AreEqual(touched, drawn, "one mesh for both");
            else Assert.Greater(drawn, touched * (fineness == 4 ? 1.8f : 1.2f), $"{fineness}: the crater is split");
        }
    }
}
