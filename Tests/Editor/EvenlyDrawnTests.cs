using System;
using System.Collections.Generic;
using NUnit.Framework;
using Unity.Mathematics;
using UnityEngine;

namespace Loam.Tests
{
    /// <summary>
    /// What moves is drawn where it is at the frame's own time, in frames of 8 to 33 ms by turns as in even ones. A step of the grains is begun before its frame's length is known, and reaches past
    /// it (<see cref="StepReach"/>): what it has moved is drawn on its way, not at the step's end. That held for what flies. A clod going into ground that moves under it, a clod lying on one that goes, and
    /// how a clod in the air is turned were drawn where the step had brought them: on by a centimetre in one frame and not at all in the next, or back by what the clod had gone flat meanwhile.
    /// </summary>
    public class EvenlyDrawnTests
    {
        private readonly List<IDisposable> _made = new List<IDisposable>();

        [TearDown]
        public void TearDown()
        {
            for (var i = _made.Count - 1; i >= 0; i--) _made[i].Dispose();
            _made.Clear();
        }

        private const float Top = 8.3f * MeshedGround.Cell;

        private GranularSolver Grains()
        {
            var ground = new MeshedGround((x, z) => 8.3f);
            _made.Add(ground);
            return ground.Grains();
        }

        /// <summary>A way followed from frame to frame, and how far off it each frame's place is from where it would be had it gone on as in the frame before (for the shorter of the two).</summary>
        private sealed class Ways
        {
            private struct Way
            {
                public float3 At, Speed;
                public float Dt;
                public int Frame, Frames;
            }

            private readonly Dictionary<int, Way> _ways = new Dictionary<int, Way>();
            public int Looks;
            public float Worst, Fastest, Sum;
            public float Mean => Looks > 0 ? Sum / Looks : 0f;
            public string Where = "";

            public void See(int name, int frame, float3 at, float dt)
            {
                var known = _ways.TryGetValue(name, out var was) && was.Frame == frame - 1;
                var now = new Way { At = at, Dt = dt, Frame = frame, Speed = known ? (at - was.At) / dt : float3.zero, Frames = known ? was.Frames + 1 : 0 };
                _ways[name] = now;
                if (now.Frames < 2) return;
                Looks++;
                Fastest = math.max(Fastest, math.length(now.Speed));
                var off = math.length(now.Speed - was.Speed) * math.min(dt, was.Dt);
                Sum += off;
                if (off <= Worst) return;
                Worst = off;
                Where = $"{name} in frame {frame}: {was.Speed * was.Dt * 1000f} in {was.Dt * 1000f:F1} ms, then {now.Speed * dt * 1000f} in {dt * 1000f:F1} ms";
            }
        }

        // ------------------------------------------------------------------ what goes into the ground goes with it

        /// <summary>A clod, or a crumb, that lies and goes flat, while the ground it is drawn on rises, sinks, goes aside or tilts: it goes with it as evenly as it does.</summary>
        [Test]
        public void WhatGoesIntoTheGround_GoesWithItEvenly([Values("rises", "sinks", "goes aside", "tilts")] string ground, [Values(GranularSolver.Settle, GranularSolver.Spray)] byte kind)
        {
            var grains = Grains();
            grains.AbsorbDelay = new Vector2(0.05f, 0.06f);
            const int many = 40;
            for (var i = 0; i < many; i++)
            {
                var radius = kind == GranularSolver.Spray ? 0.02f + i * 0.0004f : 0.06f + i * 0.001f;
                var at = new Vector3(4f + i % 8, Top + radius + 0.03f + i * 0.004f, 4f + i / 8 * 1.5f);
                grains.Add(at, Vector3.zero, MeshedGround.Clay, kind == GranularSolver.Spray ? kind : GranularSolver.Mass, radius, kind == GranularSolver.Spray ? 0.2f : 30f, 0);
            }

            // From a quarter of a second after it came to lie (it has come down onto the ground) the ground goes faster than what lies on it follows; it is watched till it has nearly caught up.
            const float from = 0.25f;
            var until = from + ground switch { "rises" => 0.24f, "sinks" => 0.15f, "goes aside" => 0.3f, _ => 0.34f };
            var ways = new Ways();
            var frames = new Frames(0f, grains);
            var turned = new Ways();
            for (var f = 0; grains.Count > 0 && frames.Time < 4f; f++)
            {
                frames.Next(dt =>
                {
                    var all = grains.Particles;
                    for (var i = 0; i < grains.Count; i++)
                    {
                        var p = all[i];
                        if ((p.Flags & GranularSolver.FlagLanded) == 0) continue;
                        var name = Mathf.RoundToInt(p.Radius * 1e5f);
                        var lain = p.Kind == GranularSolver.Settle ? p.Age : GranularSolver.SettleSeconds - (p.Life - p.Age);
                        if (lain > from + 0.07f && lain < until)
                        {
                            ways.See(name, f, grains.Instances[i].Position, dt);
                            turned.See(name, f, grains.Instances[i].Ground, dt);
                        }

                        var foot = p.Position - new float3(0f, p.Radius, 0f);
                        var goes = lain > from;
                        p.To = ground switch
                        {
                            "rises" => foot - new float3(0f, goes ? 0.02f : 0.14f, 0f),
                            "sinks" => foot - new float3(0f, goes ? 0.25f : 0f, 0f),
                            "goes aside" => foot + new float3(goes ? 0.17f : 0f, 0f, 0f),
                            _ => foot,
                        };
                        p.Normal = ground == "tilts" && goes ? math.normalize(new float3(0.8f, 1f, 0.2f)) : new float3(0f, 1f, 0f);
                        p.Flags |= GranularSolver.FlagHasTo;
                        all[i] = p;
                    }
                });
            }

            var report = $"{ways.Looks} looks: at most {ways.Worst * 1000f:F1} mm off an even way ({ways.Where}; the fastest {ways.Fastest:F2} m/s), {math.degrees(turned.Worst):F1}° off an even turn (the fastest {math.degrees(turned.Fastest):F0}° a second)";
            Debug.Log($"[EvenlyDrawn] the ground {ground}, kind {kind}: {report}");
            Assert.Greater(ways.Looks, 100, report);
            if (ground == "tilts") Assert.Greater(turned.Fastest, 1.3f, "(it did turn) " + report);
            else Assert.Greater(ways.Fastest, 0.2f, "(it did go) " + report);
            // (One that was held up by its own size begins to come down as it goes flat: 16 cm a second from one frame to the next, 2.6 mm.)
            Assert.Less(ways.Worst, ground is "rises" or "sinks" ? 0.001f : 0.003f, report);
            Assert.Less(turned.Worst, math.radians(0.4f), report);
        }

        /// <summary>
        /// The ground under what lies goes on by a little now and then, by less than that could go in one step: it goes there too and stays there, and never comes back. (In a long frame that no step had been begun
        /// for it was drawn on as fast as it can go. The next step had no more than that little way before it and took all its time for it: a clod was seen nine millimetres farther down, then four up, then down.)
        /// </summary>
        [Test]
        public void WhatHasALittleWayToGo_DoesNotComeBack([Values("sinks", "rises", "goes aside", "tilts")] string ground, [Values(4f, 10f, 20f)] float by, [Values(GranularSolver.Settle, GranularSolver.Spray)] byte kind)
        {
            var grains = Grains();
            grains.AbsorbDelay = new Vector2(0.05f, 0.06f);
            const int many = 40;
            for (var i = 0; i < many; i++)
            {
                var radius = kind == GranularSolver.Spray ? 0.02f + i * 0.0004f : 0.06f + i * 0.001f;
                var at = new Vector3(4f + i % 8, Top + radius + 0.03f + i * 0.004f, 4f + i / 8 * 1.5f);
                grains.Add(at, Vector3.zero, MeshedGround.Clay, kind == GranularSolver.Spray ? kind : GranularSolver.Mass, radius, kind == GranularSolver.Spray ? 0.2f : 30f, 0);
            }

            // (Some of the long ones come when the grains are ahead by more than a short one, and no step has been begun.)
            var frames = new Frames(new[] { 8.33f, 8.33f, 16.67f, 8.33f, 25f, 8.33f, 8.33f, 25f, 16.67f, 8.33f, 33.3f, 8.33f, 8.33f, 8.33f, 25f }, grains);
            const float from = 0.25f, every = 0.1f; // (a quarter of a second after it came to lie it has come down onto the ground)
            Backs ways = new Backs(), turned = new Backs();
            for (var f = 0; grains.Count > 0 && frames.Time < 4f; f++)
            {
                frames.Next(dt =>
                {
                    var all = grains.Particles;
                    for (var i = 0; i < grains.Count; i++)
                    {
                        var p = all[i];
                        if ((p.Flags & GranularSolver.FlagLanded) == 0) continue;
                        var name = Mathf.RoundToInt(p.Radius * 1e5f);
                        var lain = p.Kind == GranularSolver.Settle ? p.Age : GranularSolver.SettleSeconds - (p.Life - p.Age);
                        if (lain > from)
                        {
                            // (It goes flat all the while: with ground that rises its foot goes up and nothing else, with any other its top goes down and nothing else. Its middle does now this, now that.)
                            var drawn = grains.Instances[i];
                            var half = drawn.Scale * GranularSolver.MeshRadius * GrainInstance.Thickness(drawn.Melted);
                            ways.See(name, f, drawn.Position + drawn.Ground * (ground == "rises" ? 0.004f * drawn.Melted - half * GranularSolver.SettleBed : half), dt);
                            turned.See(name, f, drawn.Ground, dt);
                        }

                        var times = math.max(math.floor((lain - from) / every), 0f);
                        p.To = p.Position - new float3(0f, p.Radius, 0f)
                               + by * 0.001f * (ground switch { "sinks" => new float3(0f, -times, 0f), "rises" => new float3(0f, times - 8f, 0f), "goes aside" => new float3(times, 0f, 0f), _ => float3.zero });
                        p.Normal = math.normalize(new float3(ground == "tilts" ? math.tan(math.radians(by * 0.25f * times)) : 0f, 1f, 0f));
                        p.Flags |= GranularSolver.FlagHasTo;
                        all[i] = p;
                    }
                });
            }

            var report = $"{ways.Looks} looks: back by {ways.Worst * 1000f:F2} mm ({ways.Where}), turned back by {math.degrees(turned.Worst):F2}°; at most {ways.Most * 1000f:F1} mm and {math.degrees(turned.Most):F1}° in a frame";
            Debug.Log($"[EvenlyDrawn] the ground {ground} by {by} now and then, kind {kind}: {report}");
            Assert.Greater(ways.Looks, 1000, report);
            if (ground == "tilts") Assert.Greater(math.degrees(turned.Most), 0.3f, "(it did turn) " + report);
            else Assert.Greater(ways.Most, 0.001f, "(it did go) " + report);
            Assert.Less(ways.Worst, 0.0003f, report);
            Assert.Less(math.degrees(turned.Worst), 0.05f, report);
        }

        /// <summary>What goes somewhere, frame by frame, and by how much it comes back at most: the lesser of two ways that lead against each other in two frames that follow.</summary>
        private sealed class Backs
        {
            private readonly Dictionary<int, (float3 At, float3 Way, int Frame, int Frames)> _was = new Dictionary<int, (float3, float3, int, int)>();
            public int Looks;
            public float Worst, Most;
            public string Where = "";

            public void See(int name, int frame, float3 at, float dt)
            {
                var known = _was.TryGetValue(name, out var was) && was.Frame == frame - 1;
                var way = known ? at - was.At : float3.zero;
                _was[name] = (at, way, frame, known ? was.Frames + 1 : 0);
                Most = math.max(Most, math.length(way));
                if (!known || was.Frames == 0) return;
                Looks++;
                var back = math.min(math.length(way), math.length(was.Way));
                if (math.dot(way, was.Way) >= 0f || back <= Worst) return;
                Worst = back;
                Where = $"{name} in frame {frame} of {dt * 1000f:F1} ms: {was.Way * 1000f}, then {way * 1000f}";
            }
        }

        // ------------------------------------------------------------------ what lies on it is carried down

        /// <summary>
        /// A clod asleep on one or more that go into the ground comes down with them evenly, and never goes up. (A frame that is much longer than the ones before reaches past the step begun for it: there it is drawn on
        /// as it went, and if the ones under it come to lie just then it goes back a few millimetres in the next.)
        /// </summary>
        [Test]
        public void WhatLiesOnAClodThatGoes_IsCarriedDownEvenly([Values(1, 2, 3)] int under, [Values(0.06f, 0.08f, 0.1f)] float radius, [Values("8 and 17 ms", "8 to 33 ms")] string pace)
        {
            var grains = Grains();
            const int many = 12;
            for (var i = 0; i < many; i++)
            for (var k = 0; k <= under; k++)
            {
                var n = grains.Add(new Vector3(4f + i % 4 * 2f, Top + 0.01f + radius + (radius * 2f + 0.0005f) * k, 4f + i / 4 * 2f), Vector3.zero, MeshedGround.Clay, GranularSolver.Mass, radius, 60f, 0);
                var all = grains.Particles;
                var p = all[n];
                p.Flags |= GranularSolver.FlagAsleep;
                p.AbsorbAt = k == under ? 1000f : 0.1f + i * 0.01f + k * 0.05f;
                p.Bounce = k == under ? -(i + 1) : 0f; // (its name)
                all[n] = p;
            }

            var ways = new Ways();
            var evenly = pace == "8 and 17 ms";
            var frames = evenly ? new Frames(new[] { 8.33f, 16.67f, 8.33f, 8.33f, 16.67f, 16.67f }, grains) : new Frames(0f, grains);
            var start = new Dictionary<int, float>();
            var lately = new Dictionary<int, float>();
            float deepest = 0f, back = 0f;
            for (var f = 0; frames.Time < 1.6f; f++)
            {
                frames.Next(dt =>
                {
                    for (var i = 0; i < grains.Count; i++)
                    {
                        var p = grains.Particles[i];
                        if (p.Bounce >= 0f) continue;
                        var name = (int)-p.Bounce;
                        var at = grains.Instances[i].Position;
                        if (!start.ContainsKey(name)) start[name] = at.y;
                        deepest = math.max(deepest, start[name] - at.y);
                        if ((p.Flags & GranularSolver.FlagAsleep) == 0) lately.Remove(name); // (it has come off them, and falls)
                        else
                        {
                            if (lately.TryGetValue(name, out var height)) back = math.max(back, at.y - height);
                            lately[name] = at.y;
                        }

                        if ((p.Flags & GranularSolver.FlagAsleep) != 0) ways.See(name, f, at, dt);
                    }
                });
            }

            var report = $"{ways.Looks} looks: {ways.Mean * 1000f:F2} mm off an even way, at most {ways.Worst * 1000f:F1} ({ways.Where}; the fastest {ways.Fastest:F2} m/s), down by {deepest * 1000f:F0} mm, never up by more than {back * 1000f:F2}";
            Debug.Log($"[EvenlyDrawn] carried down by {under} of {radius} m, {pace}: {report}");
            Assert.Greater(ways.Looks, 300, report);
            Assert.Greater(deepest, radius, "(it came down) " + report);
            Assert.Less(back, evenly ? 0.0005f : 0.005f, report);
            Assert.Less(ways.Mean, evenly ? 0.0003f : 0.0009f, report);
        }

        // ------------------------------------------------------------------ what flies turns

        /// <summary>A clod or a crumb that spins fast (crumbs of a blast do a hundred turns in five seconds) is neither squeezed nor stretched: the turn it is drawn with is one, and no more.</summary>
        [Test]
        public void WhatSpinsFast_KeepsItsSize([Values(GranularSolver.Mass, GranularSolver.Spray, GranularSolver.Homing)] byte kind, [Values(60f, 120f, 240f)] float spin)
        {
            var grains = Grains();
            const int many = 40;
            var random = new Unity.Mathematics.Random(7);
            for (var i = 0; i < many; i++)
            {
                var n = grains.Add(new Vector3(4f + i % 8, Top + 1.2f, 4f + i / 8 * 1.5f), Vector3.up * 2f, MeshedGround.Clay, kind, 0.03f + i * 0.001f, 20f, 0);
                var all = grains.Particles;
                var p = all[n];
                p.Spin = random.NextFloat3Direction() * spin;
                all[n] = p;
            }

            var frames = new Frames(0f, grains);
            var looks = 0;
            float least = 1f, most = 1f;
            for (var f = 0; frames.Time < 0.4f; f++)
            {
                frames.Next(dt =>
                {
                    for (var i = 0; i < grains.Count; i++)
                    {
                        var r = grains.Instances[i].Rotation;
                        var l = math.length(math.f16tof32(new uint4(r.x & 0xFFFF, r.x >> 16, r.y & 0xFFFF, r.y >> 16)));
                        // (What a shader makes of it: what stands across the axis is as wide as the turn is long, squared.)
                        least = math.min(least, l * l);
                        most = math.max(most, l * l);
                        looks++;
                    }
                });
            }

            var report = $"{looks} looks at what spins {spin} rad/s: its width was {least:F3} to {most:F3} of its own";
            Debug.Log($"[EvenlyDrawn] kind {kind}: {report}");
            Assert.Greater(looks, 600, report);
            Assert.Greater(least, 0.99f, report);
            Assert.Less(most, 1.01f, report);
        }

        /// <summary>What turns in the air is seen turning evenly.</summary>
        [Test]
        public void WhatTurnsInTheAir_TurnsEvenly([Values("a clod", "a crumb", "a piece levered out", "a piece sucked in")] string what, [Values(3f, 8f)] float spin)
        {
            var grains = Grains();
            const int many = 40;
            var random = new Unity.Mathematics.Random(5);
            for (var i = 0; i < many; i++)
            {
                var kind = what == "a clod" ? GranularSolver.Mass : what == "a crumb" ? GranularSolver.Spray : GranularSolver.Homing;
                var n = grains.Add(new Vector3(4f + i % 8, Top + 1.2f, 4f + i / 8 * 1.5f), Vector3.up * 2f, MeshedGround.Clay, kind, 0.05f + i * 0.001f, what == "a piece sucked in" ? 0.9f : 20f, 0);
                var all = grains.Particles;
                var p = all[n];
                p.Spin = random.NextFloat3Direction() * spin;
                p.Bounce = -(i + 1);
                if (what == "a piece levered out")
                {
                    p.Flags |= GranularSolver.FlagHeave;
                    p.Age = -2f;
                }

                if (what == "a piece sucked in") p.From = p.Position;
                all[n] = p;
            }

            var was = new Dictionary<int, (quaternion at, float speed, float dt)>();
            var frames = new Frames(0f, grains);
            int looks = 0, f = 0;
            float worst = 0f, fastest = 0f;
            var where = "";
            for (; frames.Time < 0.6f; f++)
            {
                frames.Next(dt =>
                {
                    for (var i = 0; i < grains.Count; i++)
                    {
                        var p = grains.Particles[i];
                        if (p.Bounce >= 0f) continue;
                        var name = (int)-p.Bounce;
                        var r = grains.Instances[i].Rotation;
                        var at = math.normalize(new quaternion(math.f16tof32(new uint4(r.x & 0xFFFF, r.x >> 16, r.y & 0xFFFF, r.y >> 16))));
                        if (!was.TryGetValue(name, out var one))
                        {
                            was[name] = (at, -1f, dt);
                            continue;
                        }

                        var q = math.mul(math.conjugate(one.at), at).value;
                        var turned = 2f * math.asin(math.min(math.length(q.xyz), 1f)) / dt;
                        was[name] = (at, turned, dt);
                        if (one.speed < 0f || f < 4) continue; // (one just added stands till its first step is made)
                        looks++;
                        fastest = math.max(fastest, turned);
                        var off = math.abs(turned - one.speed) * math.min(dt, one.dt);
                        if (off <= worst) continue;
                        worst = off;
                        where = $"{one.speed:F1} rad/s in {one.dt * 1000f:F1} ms, then {turned:F1} in {dt * 1000f:F1} ms";
                    }
                });
            }

            var report = $"{looks} looks: at most {math.degrees(worst):F1}° off an even turn ({where}; the fastest {fastest:F1} rad/s)";
            Debug.Log($"[EvenlyDrawn] {what} turning {spin} rad/s: {report}");
            Assert.Greater(looks, 800, report);
            Assert.Greater(fastest, spin * 0.8f, "(they did turn) " + report);
            Assert.Less(math.degrees(worst), 2f, report);
        }
    }
}
