using NUnit.Framework;
using Unity.Collections;
using Unity.Mathematics;
using UnityEngine;

namespace Loam.Tests
{
    /// <summary>
    /// The ground that is drawn (<see cref="TerrainRefineJob"/>) never leaps, whatever is done to it. In the very frame in which it is drawn anew nothing of it is anywhere else, nor lit
    /// another way, than a frame before: it sets out for its new shape from where it is. On its way there it has neither holes nor sheets of it flying about; and what is no more is left out
    /// when nothing of it is seen. (A pit whose edges and faces leap at every bite trembles as long as somebody digs in it.) What is looked at along a slanting line holds for its shadows as
    /// well: a shadow map is the ground as the light sees it.
    /// </summary>
    public class StillGroundTests
    {
        private static readonly Vector3[] Ways =
        {
            Vector3.down, new Vector3(1f, -1f, 0.2f).normalized, new Vector3(-0.8f, -0.9f, 0.6f).normalized, new Vector3(0.1f, -0.7f, 1f).normalized, new Vector3(-0.2f, -1f, -0.9f).normalized,
        };

        [TestCase("biting", 4)]
        [TestCase("biting", 2)]
        [TestCase("biting", 1)]
        [TestCase("biting", 0)]
        [TestCase("a wall is dug into", 4)]
        [TestCase("a wall is dug into", 2)]
        [TestCase("drilling", 4)]
        [TestCase("blasts", 4)]
        [TestCase("blasts", 1)]
        [TestCase("a heap grows", 4)]
        [TestCase("a heap grows", 2)]
        [TestCase("a heap grows", 1)]
        [TestCase("a pit is filled", 4)]
        [TestCase("a pit is filled", 1)]
        [TestCase("a roof falls in", 4)]
        [TestCase("blocks fall out", 4)]
        public void TheGround_NeverLeaps(string what, int level)
        {
            var seen = Watch(what, level, true);
            // (Of the worst picture of all: one line of sight in a thousand is a spot of 19 cm in 6 m of ground. In a blast more may go on, under its own fire: a
            // ledge blown off falls past what is under it. Without knowing what is drawn it is a sixth of the picture to all of it: the test below.)
            var blast = what == "blasts";
            Assert.LessOrEqual(seen.Redrawn.Share, blast ? 0.003f : 0.0012f, $"as it is drawn anew: {seen.Redrawn}");
            Assert.LessOrEqual(seen.Redrawn.ShareTurned, 0.0018f, $"its light, as it is drawn anew: {seen.Redrawn}");
            Assert.LessOrEqual(seen.OnItsWay.Share, blast ? 0.01f : 0.002f, $"holes, and sheets flying about, on its way: {seen.OnItsWay}");
            Assert.LessOrEqual(seen.LeftOut.Share, 0.0002f, $"when what is no more is left out: {seen.LeftOut}");
            Assert.LessOrEqual(seen.LeftOut.ShareTurned, 0.0002f, $"its light, when what is no more is left out: {seen.LeftOut}");
        }

        /// <summary>What these tests look with does see it: the same ground, drawn anew by somebody who does not know what is on the screen.</summary>
        [TestCase("biting", 4)]
        [TestCase("biting", 1)]
        [TestCase("a wall is dug into", 4)]
        [TestCase("blasts", 4)]
        [TestCase("a heap grows", 4)]
        public void DrawnWithoutKnowingWhatWasDrawn_ItLeaps(string what, int level)
        {
            var seen = Watch(what, level, false);
            Assert.Greater(seen.Redrawn.Share, 0.1f, $"{seen.Redrawn}");
        }

        /// <summary>The worst picture of each kind.</summary>
        private struct Seen
        {
            public DrawnWorld.Leap Redrawn, OnItsWay, LeftOut;
            public int Pictures;
        }

        private static Seen Watch(string what, int level, bool carries)
        {
            using var w = new DrawnWorld { Carries = carries };
            var work = new Digging(what, w.Grid);
            var now = 100f;
            w.Draw(DrawnWorld.Level(level), 1f, now, null, null);
            var seen = new Seen();
            var at = Digging.Middle * DrawnWorld.Vs;
            for (var i = 0; i < work.Strokes; i++)
            {
                now += work.Pace;
                // (Three ways to look at each stroke, all of them in turn.)
                var before = new NativeArray<float4>[3];
                for (var k = 0; k < before.Length; k++) before[k] = w.See(now, at, Ways[(i + k * 2) % Ways.Length]);
                if (work.Stroke(i, out var min, out var max))
                {
                    w.Redraw(min, max, DrawnWorld.Level(level), 1f, now);
                    for (var k = 0; k < before.Length; k++)
                    {
                        var way = Ways[(i + k * 2) % Ways.Length];
                        using var after = w.See(now, at, way);
                        seen.Redrawn = DrawnWorld.Leap.Worse(seen.Redrawn, DrawnWorld.Between(before[k], after, at, way));
                        seen.Pictures++;
                    }

                    if (carries && i % 3 == 1)
                    {
                        var way = Ways[i % Ways.Length];
                        using var arrived = w.See(now + 8f, at, way, true);
                        foreach (var later in new[] { 0.012f, 0.03f, 0.06f, 0.1f, 0.16f, 0.25f, 0.4f, 0.7f })
                        {
                            using var during = w.See(now + later, at, way);
                            seen.OnItsWay = DrawnWorld.Leap.Worse(seen.OnItsWay, DrawnWorld.Stray(before[0], arrived, during, at, way));
                        }

                        for (var k = 0; k < 2; k++)
                        {
                            way = Ways[(i + k) % Ways.Length];
                            using var with = w.See(now + TerrainRefineJob.GoneSeconds, at, way);
                            using var without = w.See(now + TerrainRefineJob.GoneSeconds, at, way, true);
                            seen.LeftOut = DrawnWorld.Leap.Worse(seen.LeftOut, DrawnWorld.Between(with, without, at, way));
                        }
                    }
                }

                foreach (var b in before) b.Dispose();
            }

            Assert.Greater(seen.Pictures, work.Strokes * 2, "there was something to look at");
            return seen;
        }
    }
}
