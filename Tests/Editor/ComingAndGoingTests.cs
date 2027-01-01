using System;
using System.Collections.Generic;
using NUnit.Framework;
using Unity.Mathematics;
using UnityEngine;

namespace Loam.Tests
{
    /// <summary>
    /// No clod stands before the eye from one frame to the next, and none is gone in one: what breaks out of the ground is seen coming out of it, what pours out of a mouth
    /// grows as it comes, what lay where a digger bites goes into the ground where it lies, what is drawn in is nothing when it gets there. (All of this blinked at
    /// every stroke.) Only how they are drawn: each test runs the same grains beside it as they are without.
    /// </summary>
    public class ComingAndGoingTests
    {
        private const float Cell = MeshedGround.Cell;
        private const float Middle = MeshedGround.N * Cell / 2f;
        private MeshedGround _ground;

        [TearDown]
        public void Drop()
        {
            _ground?.Dispose();
            _ground = null;
        }

        private MeshedGround Ground(string shape) => _ground = new MeshedGround((x, z) => shape switch
        {
            "a pit" => x < 17 ? 8.3f : 13.3f,
            "a slope" => 6f + x / 4f,
            _ => 8.3f,
        });

        /// <summary>How far a grain sticks out of the ground as it is drawn (m; less than nothing: it is all in it).</summary>
        private static float Shows(GranularSolver s, int i)
        {
            var inst = s.Instances[i];
            if (s.NearestSurface(inst.Position, out var off, out _, out _)) return off + GranularSolver.DrawnReach(inst);
            return s.InGround(inst.Position) ? -1f : 1f;
        }

        /// <summary>As much of a smooth way there in so many seconds as can be gone within a frame: half as steep again in its middle.</summary>
        private static float InAFrame(float dt, float seconds) => Mathf.Min(1f, 1.55f * dt / seconds);

        // ------------------------------------------------------------------ out of the ground

        private static void Crumble(GranularSolver s, string what)
        {
            var whole = Vector3.one * (Cell * 0.45f);
            switch (what)
            {
                case "a cell of a lawn": s.EmitVolume(new Vector3(Middle, 8f * Cell, Middle), whole, Vector3.down * 0.4f, 0.35f, MeshedGround.Clay, 255, 0, 0); break;
                case "a cell of a pit's wall": s.EmitVolume(new Vector3(17f * Cell, 11f * Cell, Middle), whole, Vector3.down * 0.4f, 0.35f, MeshedGround.Clay, 255, 0, 0); break;
                case "a cell of its rim": s.EmitVolume(new Vector3(17f * Cell, 13f * Cell, Middle), whole, Vector3.left * 0.4f, 0.35f, MeshedGround.Clay, 255, 0, 0); break;
                case "a cell over the ground": s.EmitVolume(new Vector3(Middle, 9.4f * Cell, Middle), whole, Vector3.down * 0.4f, 0.35f, MeshedGround.Clay, 255, 0, 0); break;
                case "a slope's skin": s.EmitVolume(new Vector3(Middle, 10f * Cell, Middle), new Vector3(Cell * 0.5f, 0.07f, Cell * 0.5f), Vector3.left * 0.9f, 0.3f, MeshedGround.Soil, 120, 0, 0, maxLump: 0.09f); break;
                default: throw new ArgumentException(what);
            }
        }

        /// <summary>
        /// Broken ground takes more room than whole ground: its clods stand out of the surface they broke out of. In the frame in which it breaks that surface is still whole, and
        /// nothing of them is seen; then they come up through it, and where they are, and what they touch, is the same as ever.
        /// </summary>
        [TestCase("a cell of a lawn", "", 0f)]
        [TestCase("a cell of a lawn", "", 60f)]
        [TestCase("a cell of a lawn", "lumps", 30f)]
        [TestCase("a cell of a pit's wall", "", 0f)]
        [TestCase("a cell of its rim", "lumps", 60f)]
        [TestCase("a cell over the ground", "", 0f)]
        [TestCase("a slope's skin", "", 60f)]
        public void WhatBreaksUp_IsSeenComingOutOfTheGround(string what, string lumps, float rate)
        {
            var g = Ground(what.Contains("pit") || what.Contains("rim") ? "a pit" : what.Contains("slope") ? "a slope" : "level");
            var clumps = lumps != "" ? ClumpSettings.Natural : ClumpSettings.None;
            GranularSolver plain = g.Grains(clumps), seen = g.Grains(clumps);
            Crumble(plain, what);
            Crumble(seen, what);
            var n = seen.Count;
            Assert.AreEqual(plain.Count, n);
            Assert.Greater(n, 5);
            seen.ComeUp(0, n);
            var was = new Vector3[n];
            int standing = 0, frame = 0;
            float leapt = 0f, deepest = 0f;
            var said = "";
            var frames = new Frames(rate, plain, seen);
            while (frames.Time < GranularSolver.ComeUpSeconds + 0.1f)
            {
                frames.Next(dt =>
                {
                    for (var i = 0; i < n; i++)
                    {
                        Assert.IsTrue(plain.Particles[i].Position.Equals(seen.Particles[i].Position), "the grains themselves know nothing of it");
                        var off = (Vector3)(seen.Instances[i].Position - plain.Instances[i].Position);
                        if (frame == 0)
                        {
                            if (Shows(plain, i) > 0.03f) standing++;
                            Assert.LessOrEqual(Shows(seen, i), 0.002f, $"clod {i} of {n} sticks out of the ground (m) in the frame in which it breaks");
                            deepest = Mathf.Max(deepest, off.magnitude);
                        }
                        else
                        {
                            var leap = Vector3.Distance(off, was[i]) / (deepest * InAFrame(dt, GranularSolver.ComeUpSeconds) + 0.001f);
                            if (leap > leapt)
                            {
                                leapt = leap;
                                said = $"clod {i} went {Vector3.Distance(off, was[i]) * 100f:0.0} cm on its way out within {dt * 1000f:0} ms";
                            }
                        }

                        was[i] = off;
                    }

                    frame++;
                });
            }

            Assert.Greater(standing, n / 5, "without it, some of them stand in the open in the first frame");
            Assert.LessOrEqual(leapt, 1f, said);
            for (var i = 0; i < n; i++) Assert.Less(was[i].magnitude, 1e-4f, $"clod {i} is where it is, in the end");
        }

        [Test]
        public void DeepInTheGround_NothingIsMoved()
        {
            var g = Ground("level");
            GranularSolver plain = g.Grains(), seen = g.Grains();
            foreach (var s in new[] { plain, seen }) s.EmitVolume(new Vector3(Middle, 4f * Cell, Middle), Vector3.one * 0.2f, Vector3.zero, 0.1f, MeshedGround.Clay, 255, 0, 0);
            seen.ComeUp(0, seen.Count);
            plain.Place();
            seen.Place();
            for (var i = 0; i < seen.Count; i++) Assert.AreEqual(plain.Instances[i].Position, seen.Instances[i].Position);
        }

        /// <summary>A bite's pieces, levered out by a blade: they lay in the ground, go up a little, come down, and are drawn in when their turn comes.</summary>
        private static void Heave(GranularSolver s, float top)
        {
            var random = new Unity.Mathematics.Random(7);
            for (var i = 0; i < 24; i++)
            {
                float a = i * 2.4f, r = 0.45f * math.sqrt((i + 0.5f) / 24f);
                var k = s.Add(new Vector3(Middle + r * math.cos(a), top - 0.04f, Middle + r * math.sin(a)), Vector3.zero, MeshedGround.Clay, GranularSolver.Homing,
                    random.NextFloat(0.05f, 0.1f), random.NextFloat(0.45f, 0.7f), 0, 0, (byte)(i % 2), GranularSolver.LookFragment);
                var all = s.Particles;
                var p = all[k];
                p.Velocity = new float3(random.NextFloat(-0.4f, 0.4f), random.NextFloat(0.7f, 1.7f), random.NextFloat(-0.4f, 0.4f));
                p.Flags |= GranularSolver.FlagHeave;
                p.Age = -(0.4f + random.NextFloat(0f, 0.3f));
                all[k] = p;
            }
        }

        [TestCase(0f)]
        [TestCase(60f)]
        [TestCase(30f)]
        public void PiecesHeavedUp_ComeOutOfTheGroundTheyLayIn(float rate)
        {
            var g = Ground("level");
            GranularSolver plain = g.Grains(), seen = g.Grains();
            Heave(plain, 8.3f * Cell);
            Heave(seen, 8.3f * Cell);
            seen.ComeUp(0, seen.Count);
            int n = seen.Count, frame = 0, standing = 0;
            var was = new Vector3[n];
            var frames = new Frames(rate, plain, seen);
            while (frames.Time < 0.38f)
            {
                frames.Next(dt =>
                {
                    for (var i = 0; i < n; i++)
                    {
                        Assert.IsTrue(plain.Particles[i].Position.Equals(seen.Particles[i].Position), "the pieces themselves know nothing of it");
                        var off = (Vector3)(seen.Instances[i].Position - plain.Instances[i].Position);
                        if (frame == 0)
                        {
                            if (Shows(plain, i) > 0.02f) standing++;
                            Assert.LessOrEqual(Shows(seen, i), 0.002f, $"piece {i} sticks out of the ground (m) in the frame in which it is broken off");
                        }
                        else Assert.LessOrEqual(Vector3.Distance(off, was[i]), 0.4f * InAFrame(dt, GranularSolver.ComeUpSeconds) + 0.001f, $"piece {i}");
                        was[i] = off;
                    }

                    frame++;
                });
            }

            Assert.Greater(standing, n / 2, "without it they stand in the open at once");
            for (var i = 0; i < n; i++) Assert.Less(was[i].magnitude, 1e-4f, $"piece {i}");
        }

        // ------------------------------------------------------------------ drawn in

        /// <summary>
        /// What a beam or a drill cuts is drawn in from where it was. It waits for its turn in the ground — of a cut made aslant half hung over the lawn, a block of stone still in
        /// the air — and sets out from there; and it is nothing by the time it is at the intake, where it used to go out in its full size, before the eye.
        /// </summary>
        [TestCase("aslant over a lawn", 0f)]
        [TestCase("aslant over a lawn", 60f)]
        [TestCase("in a wall", 0f)]
        [TestCase("in a wall", 30f)]
        [TestCase("straight down", 60f)]
        public void WhatIsDrawnIn_WaitsInTheGround_AndIsNothingWhenItGetsThere(string cut, float rate)
        {
            var g = Ground(cut == "in a wall" ? "a pit" : "level");
            var normal = cut switch { "in a wall" => Vector3.left, "straight down" => Vector3.up, _ => new Vector3(-0.8f, 0.6f, 0f) };
            var at = cut == "in a wall" ? new Vector3(16.5f * Cell, 11f * Cell, Middle) : new Vector3(Middle, 8.3f * Cell, Middle);
            GranularSolver plain = g.Grains(), seen = g.Grains();
            var random = new Unity.Mathematics.Random(3);
            var side = Vector3.Cross(normal, Vector3.forward).normalized;
            for (var i = 0; i < 40; i++)
            {
                var disk = random.NextFloat2Direction() * math.sqrt(random.NextFloat());
                var place = at + (side * disk.x + Vector3.forward * disk.y) * 0.5f - normal * (0.25f * (1f - math.lengthsq(disk)) * random.NextFloat(0.2f, 0.9f));
                float radius = random.NextFloat(0.03f, 0.07f), life = random.NextFloat(0.42f, 0.7f), wait = math.length(disk) * 0.22f + random.NextFloat(0f, 0.12f);
                foreach (var s in new[] { plain, seen })
                {
                    var k = s.Add(place, Vector3.zero, MeshedGround.Rock, GranularSolver.Homing, radius, life, 0, 60, 2, GranularSolver.LookFragment);
                    var all = s.Particles;
                    var p = all[k];
                    p.From = p.Position;
                    p.Age = -wait;
                    all[k] = p;
                }
            }

            seen.ComeUp(0, seen.Count);
            int frame = 0, standing = 0, gone = 0;
            var last = new Dictionary<float, (float size, float3 at, float left)>(); // (by the life each was given: no two alike)
            var frames = new Frames(rate, plain, seen);
            while (frames.Time < 1.3f)
            {
                frames.Next(dt =>
                {
                    var now = new Dictionary<float, (float size, float3 at, float left)>();
                    for (var i = 0; i < seen.Count; i++)
                    {
                        var p = seen.Particles[i];
                        var inst = seen.Instances[i];
                        var whole = p.Radius * GranularSolver.DrawScale;
                        now[p.Life] = (inst.Scale / whole, inst.Position, p.Life - p.Age);
                        if (frame == 0)
                        {
                            if (Shows(plain, i) > 0.02f) standing++;
                            Assert.LessOrEqual(Shows(seen, i), 0.002f, $"piece {i} hangs in the air (m)");
                        }

                        if (!last.TryGetValue(p.Life, out var was)) continue;
                        if (p.Age <= 0f) Assert.Less(math.distance(was.at, inst.Position), 1e-4f, "it waits where it is");
                        Assert.LessOrEqual(was.size - inst.Scale / whole, InAFrame(dt, 0.25f * p.Life) + 0.02f, "it is swallowed, not switched off");
                    }

                    foreach (var one in last)
                    {
                        if (now.ContainsKey(one.Key)) continue;
                        gone++;
                        // (All that it could still lose within the frame.)
                        Assert.LessOrEqual(one.Value.size, InAFrame(dt + 0.004f, 0.25f * one.Key) + 0.02f, $"gone within {dt * 1000f:0} ms");
                    }

                    last = now;
                    frame++;
                });
            }

            Assert.AreEqual(40, gone, "all are in the intake");
            Assert.Greater(standing, cut == "straight down" ? -1 : 8, "without it a good part of them hangs in the air");
        }

        // ------------------------------------------------------------------ out of a mouth

        [TestCase(0f)]
        [TestCase(60f)]
        [TestCase(30f)]
        public void WhatPoursOut_GrowsAsItComes(float rate)
        {
            var g = Ground("level");
            GranularSolver plain = g.Grains(), seen = g.Grains();
            foreach (var s in new[] { plain, seen }) s.EmitVolume(new Vector3(Middle, 7f, Middle), Vector3.one * 0.18f, Vector3.forward * 1.5f, 0.3f, MeshedGround.Soil, 200, 0, 0);
            seen.PourOut(0, seen.Count);
            var was = new float[seen.Count];
            for (var i = 0; i < was.Length; i++) Assert.AreEqual(0f, seen.Instances[i].Scale, 1e-5f, "nothing of it in the frame in which it is poured");
            var frames = new Frames(rate, plain, seen);
            while (frames.Time < GranularSolver.PourSeconds + 0.1f)
            {
                frames.Next(dt =>
                {
                    for (var i = 0; i < was.Length; i++)
                    {
                        Assert.IsTrue(plain.Particles[i].Position.Equals(seen.Particles[i].Position), "the clods themselves know nothing of it");
                        var size = seen.Instances[i].Scale / plain.Instances[i].Scale;
                        Assert.That(size - was[i], Is.InRange(-1e-3f, InAFrame(dt, GranularSolver.PourSeconds) + 1e-3f), $"it grows, clod {i}");
                        was[i] = size;
                    }
                });
            }

            foreach (var size in was) Assert.AreEqual(1f, size, 1e-3f, "and is as big as any");
        }

        // ------------------------------------------------------------------ in a digger's way

        /// <summary>Clods that have come to rest on the ground, and a few that fly by over them.</summary>
        private static int Lying(GranularSolver s, bool lumps)
        {
            s.EmitVolume(new Vector3(Middle, 8.3f * Cell + 0.35f, Middle), new Vector3(0.5f, 0.15f, 0.5f), Vector3.zero, 0.1f, MeshedGround.Soil, 500, 0, 0);
            for (var t = 0f; t < 2.5f; t += 1f / 60f) s.Step(1f / 60f, float3.zero, false);
            var lie = s.Count;
            for (var i = 0; i < 4; i++) s.Add(new Vector3(Middle - 0.3f + i * 0.2f, 8.3f * Cell + 0.5f, Middle), new Vector3(6f, 3f, 0f), MeshedGround.Soil, GranularSolver.Mass, 0.06f, 30f, 8);
            return lie;
        }

        private static void Name(GranularSolver s)
        {
            var all = s.Particles;
            for (var i = 0; i < s.Count; i++)
            {
                var p = all[i];
                p.To = new float3(i + 1, 0f, 0f);
                all[i] = p;
            }
        }

        [TestCase(false, 0f)]
        [TestCase(false, 60f)]
        [TestCase(true, 30f)]
        public void WhatLiesWhereADiggerBites_GivesItsGroundAtOnce_AndIsSeenGoing(bool lumps, float rate)
        {
            var g = Ground("level");
            var s = g.Grains(lumps ? ClumpSettings.Natural : ClumpSettings.None);
            var lie = Lying(s, lumps);
            var all = s.Count;
            Name(s);
            long carried = 0, given = 0, later = 0;
            for (var i = 0; i < lie; i++) carried += s.Particles[i].Units;
            Assert.Greater(lie, 8);
            var last = new Dictionary<int, (float size, float3 at, float fall)>();
            for (var i = 0; i < all; i++) last[i + 1] = (1f, s.Instances[i].Position, 0f);
            s.Place();
            for (var i = 0; i < all; i++) last[i + 1] = (Thick(s, i), s.Instances[i].Position, 0f);
            s.Deposits.Clear();
            s.SettleWithin(new Vector3(Middle, 8.3f * Cell, Middle), 1.4f);
            foreach (var d in s.Deposits) given += d.Units;
            Assert.AreEqual(carried, given, "all the ground of those that lie there, at once");
            Assert.AreEqual(all, s.Count, "and all of them are there still");
            s.Deposits.Clear();
            var frames = new Frames(rate, s);
            var gone = 0;
            var worst = "";
            while (frames.Time < 2.5f)
            {
                frames.Next(dt =>
                {
                    var now = new Dictionary<int, (float size, float3 at, float fall)>();
                    for (var i = 0; i < s.Count; i++)
                    {
                        var p = s.Particles[i];
                        var name = (int)p.To.x;
                        if (name > lie) continue; // (those that flew by)
                        now[name] = (Thick(s, i), s.Instances[i].Position, math.length(p.Velocity));
                        var was = last[name];
                        if (was.size - now[name].size > InAFrame(dt + 0.004f, 0.2f) + 0.02f) worst = $"clod {name} went from {was.size:0.00} of itself to {now[name].size:0.00} within {dt * 1000f:0} ms";
                        if (math.distance(was.at, now[name].at) > (math.max(was.fall, now[name].fall) * 1.3f + 0.6f) * dt + 0.004f)
                            worst = $"clod {name} leapt {math.distance(was.at, now[name].at) * 100f:0.0} cm within {dt * 1000f:0} ms";
                    }

                    foreach (var one in last)
                    {
                        if (now.ContainsKey(one.Key) || one.Key > lie) continue;
                        gone++;
                        if (one.Value.size > InAFrame(dt + 0.004f, 0.2f) * 0.6f + 0.02f) worst = $"clod {one.Key} was {one.Value.size:0.00} of itself, and gone within {dt * 1000f:0} ms";
                    }

                    last = now;
                }, one => { foreach (var d in one.Deposits) later += d.Units; });
            }

            Assert.IsEmpty(worst, worst);
            Assert.AreEqual(lie, gone, "in the end the ground has them");
            Assert.AreEqual(0, later, "they had nothing more to give");
            var flew = 0;
            for (var i = 0; i < s.Count; i++) flew += s.Particles[i].Kind == GranularSolver.Mass && s.Particles[i].Units == 8 ? 1 : 0;
            Assert.AreEqual(all - lie, flew, "what flew through is no part of the ground there: it keeps its own");
        }

        /// <summary>How much of a clod is seen: how much of its size is left, and how high it still stands.</summary>
        private static float Thick(GranularSolver s, int i)
        {
            var p = s.Particles[i];
            var inst = s.Instances[i];
            return inst.Scale / (p.Radius * GranularSolver.DrawScale * GranularSolver.SizeFactor(p.Seed)) * GrainInstance.Thickness(inst.Melted);
        }
    }
}
