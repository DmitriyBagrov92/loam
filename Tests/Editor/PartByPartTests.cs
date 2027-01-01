using System;
using System.Collections.Generic;
using NUnit.Framework;
using Unity.Mathematics;
using UnityEngine;

namespace Loam.Tests
{
    /// <summary>
    /// A world that is made, or drawn anew, a few chunks at a time. A chunk's mesh holds the cells before it as well, and those belong to chunks that may still be to come, or stand as they
    /// were before somebody dug there: <see cref="TerrainRefineJob"/> finds its vertices by them. Out of step with them it named vertices it did not write, and read and wrote past its own
    /// lists. Now such a chunk is drawn just as the mesher made it, and as fine as any once those round it are there.
    /// </summary>
    public class PartByPartTests
    {
        /// <summary>A round hole, with loose ground all over its walls.</summary>
        private static void Dig(DrawnWorld w, Vector3 at, float radius)
        {
            var g = w.Grid;
            for (var y = 0; y < DrawnWorld.Size; y++)
            for (var z = 0; z < DrawnWorld.Size; z++)
            for (var x = 0; x < DrawnWorld.Size; x++)
            {
                var off = (Vector3.Distance(new Vector3(x, y, z) * DrawnWorld.Vs, at) - radius) / DrawnWorld.Vs; // (cells)
                if (off > 2f) continue;
                var i = g.Index(x, y, z);
                g.Density[i] = (byte)Mathf.Min(g.Density[i], Mathf.RoundToInt(Mathf.Clamp01(off + 0.5f) * 255f));
                g.Loose[i] |= GroundFlags.Loose;
            }
        }

        /// <summary>Everything a chunk is drawn with is there, and nothing of it is off the ground that is touched by more than it may be.</summary>
        private static int Check(DrawnWorld w, int chunk, string when)
        {
            var (verts, eases, tris, whole, bounds, touched) = w.Of(chunk);
            Assert.AreEqual(0, whole % 3, when);
            Assert.LessOrEqual(whole, tris.Length, when);
            for (var i = 0; i < tris.Length; i++)
                if (tris[i] < 0 || tris[i] >= verts.Length)
                    Assert.Fail($"{when}: chunk {chunk} draws vertex {tris[i]}, and has {verts.Length}");
            var coarse = touched.triangles;
            Assert.GreaterOrEqual(whole, coarse.Length, $"{when}: chunk {chunk} is drawn with fewer triangles than it has");
            var at = touched.vertices;
            var box = new Bounds(at.Length > 0 ? at[0] : Vector3.zero, Vector3.zero);
            foreach (var p in at) box.Encapsulate(p);
            box.Expand(2f * TerrainRefineJob.MostOff + 0.001f);
            for (var i = 0; i < verts.Length; i++)
            {
                var v = verts[i];
                var from = eases[i].From;
                Assert.IsTrue(math.all(math.isfinite(v.Position)) && math.all(math.isfinite(v.Normal)) && math.lengthsq(v.Normal) > 1e-8f, $"{when}: chunk {chunk}, a vertex at {v.Position} lit by {v.Normal}");
                Assert.IsTrue(math.all(math.isfinite(from)) && (from.w <= TerrainEase.LongAgo || from.w >= 100f), $"{when}: chunk {chunk}, a vertex at {v.Position} comes from {from}");
                Assert.IsTrue(math.all(v.Position >= bounds.c0 - 1e-4f) && math.all(v.Position <= bounds.c1 + 1e-4f), $"{when}: chunk {chunk}, a vertex at {v.Position}, its box is {bounds.c0} to {bounds.c1}");
                if (whole < tris.Length) continue;
                Assert.IsTrue(box.Contains(v.Position), $"{when}: chunk {chunk}, a vertex at {v.Position}, out of {box}");
                // (Green and blue hold which way its shape looks: the photos are laid on by it.)
                var shape = TerrainEase.UnpackNormal(new float2(v.Color.g, v.Color.b) / 255f);
                Assert.Greater(math.dot(shape, math.normalize(v.Normal)), 0.5f, $"{when}: chunk {chunk}, a vertex at {v.Position} lit by {v.Normal}, its shape looks to {shape}");
            }

            Assert.Less(math.cmax(bounds.c1 - bounds.c0), DrawnWorld.Chunk * DrawnWorld.Vs + 3f, $"{when}: chunk {chunk} is in a box from {bounds.c0} to {bounds.c1}");

            // (Each corner of the ground that is touched is one of those drawn, or nearly.)
            var drawn = new Dictionary<Vector3Int, List<Vector3>>();
            foreach (var v in verts)
            {
                var k = Vector3Int.FloorToInt((Vector3)v.Position * 4f);
                if (!drawn.TryGetValue(k, out var list)) drawn[k] = list = new List<Vector3>();
                list.Add(v.Position);
            }

            foreach (var i in coarse)
            {
                var near = float.MaxValue;
                var k = Vector3Int.FloorToInt(at[i] * 4f);
                for (var dz = -1; dz <= 1; dz++)
                for (var dy = -1; dy <= 1; dy++)
                for (var dx = -1; dx <= 1; dx++)
                    if (drawn.TryGetValue(k + new Vector3Int(dx, dy, dz), out var list))
                        foreach (var p in list) near = Mathf.Min(near, Vector3.Distance(p, at[i]));
                Assert.Less(near, TerrainRefineJob.MostOff + 0.001f, $"{when}: chunk {chunk}, nothing is drawn at its corner {at[i]}");
            }

            return coarse.Length / 3;
        }

        [Test]
        public void AChunkDrawnBeforeThoseRoundIt_IsAllThere([Values("untouched", "dug", "dug at its border since")] string ground, [Values(1, 2, 4)] int level)
        {
            using DrawnWorld w = new DrawnWorld { PartByPart = true }, whole = new DrawnWorld();
            var levels = DrawnWorld.Level(level);
            var middle = Digging.Middle * DrawnWorld.Vs;
            var later = new List<int>();
            for (var i = 0; i < DrawnWorld.All; i++) later.Add(i);
            later.Reverse(); // (each before those before it)
            if (ground == "dug")
                foreach (var one in new[] { w, whole }) Dig(one, middle, 3f);
            if (ground == "dug at its border since")
            {
                // All of it was drawn; then it is dug along the border between two chunks, and only the one behind it is drawn anew.
                w.Draw(levels, 1f, 100f, null, null);
                foreach (var one in new[] { w, whole }) Dig(one, new Vector3(DrawnWorld.Chunk * DrawnWorld.Vs - 0.9f, middle.y + 0.5f, middle.z), 2f);
            }

            var triangles = 0;
            foreach (var chunk in later)
            {
                w.Draw(new List<int> { chunk }, levels, 1f, 101f);
                triangles += Check(w, chunk, $"{ground}, one by one");
            }

            Assert.Greater(triangles, 4000, "(there was ground to draw)");
            Assert.GreaterOrEqual(w.AsItCame, 3, "(and some of it before what it borders on)");

            // And now that all are there, they are drawn as if they had always been.
            var plain = w.AsItCame;
            w.Draw(levels, 1f, 110f, null, null);
            w.Draw(levels, 1f, 120f, null, null);
            whole.Draw(levels, 1f, 120f, null, null);
            var turning = 0;
            Assert.Greater(w.SameAs(whole, ground, ref turning), 2000);
            for (var k = 0; k < DrawnWorld.All; k++) Check(w, k, $"{ground}, all at once");
            Assert.AreEqual(plain, w.AsItCame, "(none of them as it came any more)");
        }

        /// <summary>
        /// Something changed that moves the ground a hair (loose ground is rougher), and only some chunks are drawn anew: those round them stand a hair off what they are now. That is no reason to draw
        /// anything plainly: dug ground stays as fine as it was.
        /// </summary>
        [Test]
        public void AHairOffItsNeighbour_ItIsDrawnAsFineAsEver([Values(1, 2, 4)] int level)
        {
            using var w = new DrawnWorld();
            Dig(w, Digging.Middle * DrawnWorld.Vs, 3f);
            var loose = w.Grid.Loose;
            Array.Clear(loose, 0, loose.Length);
            var levels = DrawnWorld.Level(level);
            w.Draw(levels, 1f, 100f, null, null);
            var before = new int[DrawnWorld.All];
            for (var k = 0; k < DrawnWorld.All; k++) before[k] = w.Of(k).Whole;
            for (var i = 0; i < loose.Length; i++) loose[i] |= GroundFlags.Loose;
            var moved = 0f;
            for (var k = DrawnWorld.All - 1; k >= 0; k--)
            {
                var was = w.Of(k).Touched.vertices;
                w.Draw(new List<int> { k }, levels, 1f, 101f);
                Check(w, k, "a hair off");
                Assert.GreaterOrEqual(w.Of(k).Whole, before[k], $"chunk {k} is drawn with no fewer triangles"); // (more: where a face is cut the other way, in fours for a while)
                var now = w.Of(k).Touched.vertices;
                for (var i = 0; i < now.Length && i < was.Length; i++) moved = Mathf.Max(moved, Vector3.Distance(was[i], now[i]));
            }

            Assert.Greater(moved, 0.003f, "(it did move)");
            Assert.AreEqual(0, w.AsItCame);
        }

        /// <summary>A table of fewer reliefs than there are kinds of ground (8 materials and the loose): the others have none.</summary>
        [Test]
        public void GroundWithoutARelief_IsSmooth([Values(1, 3, 8)] int given)
        {
            var some = new GroundRelief[given];
            Array.Copy(DrawnWorld.Reliefs, some, given);
            var all = new GroundRelief[9];
            Array.Copy(some, all, given);
            using (var table = new ReliefTable(some))
            {
                Assert.AreEqual(9, table.BlockOf.Length, "every kind of ground can be asked for");
                for (var i = given; i < 9; i++) Assert.AreEqual(-1, table.BlockOf[i], $"kind {i} has none");
            }

            using DrawnWorld w = new DrawnWorld(some), same = new DrawnWorld(all);
            foreach (var one in new[] { w, same })
            {
                Dig(one, Digging.Middle * DrawnWorld.Vs, 3f);
                one.Draw(DrawnWorld.Level(4), 1f, 100f, null, null);
            }

            var turning = 0;
            Assert.Greater(w.SameAs(same, $"{given} reliefs", ref turning), 2000);
        }
    }
}
