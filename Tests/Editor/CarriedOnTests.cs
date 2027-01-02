using NUnit.Framework;
using Unity.Mathematics;
using UnityEngine;

namespace Loam.Tests
{
    /// <summary>
    /// What is drawn goes on from what was drawn until now (<see cref="TerrainRefineJob"/>): a face that is as it was is copied, with the way it is on; one that has gone stays a while, on its way
    /// under the ground. Whatever is done to the ground, three things hold. The ground that is, is to the last bit what somebody draws who sees it for the first time. Nothing of the rest
    /// goes anywhere but under the ground beside it. And what a bite does not reach is copied, not worked out again.
    /// </summary>
    public class CarriedOnTests
    {
        private const string Biting = "biting", Wall = "a wall is dug into", Drilling = "drilling", Blasts = "blasts", Heap = "a heap grows", Roof = "a roof falls in", Filled = "a pit is filled",
            Blocks = "blocks fall out", Lump = "a lump comes and goes", Drilled = "a roof is drilled through", Blasted = "a roof is blasted";

        /// <summary>Goes through a work, drawing the ground anew after each stroke. (Unless <paramref name="steady"/>, it is once drawn finer or coarser, as when somebody walks up to it, and once with half its relief.)</summary>
        private static void GoThrough(string what, int level, System.Action<DrawnWorld, DrawnWorld, int> look, bool other = false, bool steady = false)
        {
            using DrawnWorld w = new DrawnWorld(), first = other ? new DrawnWorld { Carries = false } : null;
            Digging work = new Digging(what, w.Grid), same = other ? new Digging(what, first.Grid) : null;
            var now = 100f;
            w.Draw(DrawnWorld.Level(level), 1f, now, null, null);
            first?.Draw(DrawnWorld.Level(level), 1f, now, null, null);
            for (var i = 0; i < work.Strokes; i++)
            {
                now += work.Pace;
                same?.Stroke(i, out _, out _);
                w.Remember(now);
                if (!work.Stroke(i, out var min, out var max)) continue;
                var levels = DrawnWorld.Level(i == work.Strokes / 2 && !steady ? (level + 1) % 3 : level);
                var relief = i == work.Strokes - 2 && !steady ? 0.5f : 1f;
                w.Redraw(min, max, levels, relief, now);
                first?.Redraw(min, max, levels, relief, now);
                look(w, first, i);
            }
        }

        [Test]
        public void TheGroundThatIs_IsDrawnAsIfSeenForTheFirstTime([Values(Biting, Wall, Drilling, Blasts, Heap, Roof, Filled, Blocks, Lump, Drilled, Blasted)] string what, [Values(4, 1, 0)] int level)
        {
            int faces = 0, turning = 0;
            GoThrough(what, level, (w, first, i) => faces += w.SameAs(first, $"stroke {i}", ref turning), true);
            Assert.Greater(faces, 5000, "there was something to hold against each other");
            Assert.Less(turning, faces * 0.15f, "a face that is cut the other way from now on, or was split until now, is drawn in fours for a while: most are not");
        }

        /// <summary>
        /// Ground that is split no longer (whoever dug there has gone) is in fours for a while, as it moves. Drawn once more when it has come to rest it is as plain as the ground that is touched, and
        /// nobody sees that either. (It kept its fours for good: up to four times the triangles, all over what has ever been dug.)
        /// </summary>
        [Test]
        public void LeftBehind_ItIsDrawnPlainlyAgain([Values(Biting, Wall, Blasts, Heap)] string what, [Values(4, 2)] int level)
        {
            using var w = new DrawnWorld();
            var work = new Digging(what, w.Grid);
            var now = 100f;
            w.Draw(DrawnWorld.Level(level), 1f, now, null, null);
            for (var i = 0; i < work.Strokes; i++)
            {
                now += work.Pace;
                if (work.Stroke(i, out var min, out var max)) w.Redraw(min, max, DrawnWorld.Level(level), 1f, now);
            }

            now += 2f;
            w.Draw(DrawnWorld.Level(1), 1f, now, null, null);
            Assert.Greater(w.Turning, 30, "it was split, and is not any more");
            Assert.Greater(w.Triangles.Drawn, w.Triangles.Touched, "in fours for a while");
            Vector3 at = Digging.Middle * DrawnWorld.Vs, way = new Vector3(0.3f, -1f, 0.2f).normalized;
            for (var k = 0; k < 3 && w.Turning > 0; k++)
            {
                now += TerrainRefineJob.TurnedSeconds;
                using var before = w.See(now, at, way);
                w.Draw(DrawnWorld.Level(1), 1f, now, null, null);
                using var after = w.See(now, at, way);
                var leap = DrawnWorld.Between(before, after, at, way);
                Assert.LessOrEqual(math.max(leap.Share, leap.ShareTurned), 0.0002f, $"{leap}");
            }

            Assert.AreEqual(0, w.Turning, "all of it has come to rest");
            Assert.LessOrEqual(w.Triangles.Drawn, w.Triangles.Touched * 1.03f, "hardly a triangle more than it is touched with (over the sharpest edges some faces keep their fours)");
        }

        [Test]
        public void WhatIsNoMore_EndsUnderTheGroundBesideIt([Values(Biting, Wall, Blasts, Heap, Roof, Filled, Blocks, Drilled, Blasted)] string what, [Values(4, 1)] int level)
        {
            var leaving = 0;
            GoThrough(what, level, (w, _, i) =>
            {
                leaving += w.Leaving;
                var (fall, shrink) = w.Astray();
                Assert.LessOrEqual(fall, 8.5f, $"stroke {i}: it falls to the ground below it (m), sixteen cells at most");
                Assert.LessOrEqual(shrink, 2.5f, $"stroke {i}: what has no ground below it shrinks into a point of that beside it (m)");
            });
            Assert.Greater(leaving, 100, "some of it went");
        }

        /// <summary>
        /// It goes through what was ground until now, and through no air that was there before. (Where the roof of a cave is broken through, a corner that had lost its ground fell on through the whole
        /// cave to its floor, while the next one held on to the rim of the hole: sheets and threads hung there for half a second.)
        /// </summary>
        [Test]
        public void WhatIsNoMore_HangsIntoNoCave([Values(Roof, Drilled, Blasted, Lump, Wall, Blasts)] string what, [Values(4, 2, 1)] int level)
        {
            var leaving = 0;
            GoThrough(what, level, (w, _, i) =>
            {
                leaving += w.Leaving;
                var air = w.ThroughTheAir();
                Assert.LessOrEqual(air, 0.3f, $"stroke {i}: through so much air (m) that was there before");
            });
            Assert.Greater(leaving, 100, "some of it went");
        }

        /// <summary>
        /// Two chunks each draw a copy of whatever lies on the seam between them. Both set out from the same place, to the last bit, also where the ground was still on its way from the stroke before: so they
        /// stay together until the next one. (Each worked out in its own space where such a point was by then. Now and then the two came out a rounding apart, four thousandths of a millimetre, and a point of the
        /// void showed between them: at 2 mm a pixel in every fifteenth picture of a pit that is being dug.)
        /// </summary>
        [Test]
        public void OnItsWay_TheSeamStaysShut([Values(Biting, Wall, Drilling, Blasts, Heap, Roof, Filled, Blocks)] string what, [Values(4, 1, 0)] int level)
        {
            int edges = 0, moving = 0;
            GoThrough(what, level, (w, _, i) =>
            {
                var (open, all, onTheMove, where) = w.Seams();
                edges += all;
                moving += onTheMove;
                Assert.AreEqual(0, open, $"stroke {i}: {open} of {all} edges have a face on one side only, at {where}");
            });
            Assert.Greater(edges, 2000, "there are seams");
            Assert.Greater(moving, 300, "and some of them on the move");
        }

        [Test]
        public void WhatABiteDoesNotReach_IsCopied([Values(Biting, Drilling, Heap)] string what, [Values(4, 2, 1)] int level)
        {
            int faces = 0, copied = 0;
            GoThrough(what, level, (w, _, i) =>
            {
                faces += w.Faces;
                copied += w.Copied;
            }, steady: true);
            Assert.Greater(copied, faces * 0.6f, $"{copied} of {faces} faces");
        }
    }
}
