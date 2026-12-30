using System;
using System.Collections.Generic;
using NUnit.Framework;
using Unity.Collections;
using Unity.Mathematics;
using UnityEngine;

namespace Loam.Tests
{
    /// <summary>
    /// A step in two halves (<see cref="GranularSolver.BeginStep"/>, <see cref="GranularSolver.EndStep"/>): the grains move on the worker threads
    /// while the host does something else. It is the very step it would have been at once, whatever is asked of the solver between the halves,
    /// and no ground is lost or made by it.
    /// </summary>
    public class StepAheadTests
    {
        private const byte Soil = 0, Rock = 1;
        private const int N = 32;
        private const float Cell = 0.5f, Dt = 1f / 60f;
        private static readonly Vector3 Middle = new Vector3(8f, 6f, 8f);
        private readonly List<IDisposable> _made = new List<IDisposable>();

        [TearDown]
        public void TearDown()
        {
            for (var i = _made.Count - 1; i >= 0; i--) _made[i].Dispose();
            _made.Clear();
        }

        /// <summary>A flat field with grains over it, and what gives their ground back to it: a host as small as can be.</summary>
        private sealed class Field : IDisposable
        {
            public readonly VoxelGrid Grid = new VoxelGrid(N, N, N, Cell);
            public readonly GroundPalette Palette = new GroundPalette(new[]
            {
                new GroundMaterial { Name = "Soil", Hardness = 1, Color = Color.yellow, Granular = true, ReposeAngle = 34f, CohesionHeight = 0 },
                new GroundMaterial { Name = "Rock", Hardness = 3, Color = Color.gray, ReposeAngle = 45f },
                GroundMaterial.Bedrock(Color.black),
            });
            public readonly GranularSolver Grains;
            private NativeList<int> _given = new NativeList<int>(256, Allocator.Persistent), _ends = new NativeList<int>(256, Allocator.Persistent);
            public int Impacts;

            public Field(string scene)
            {
                for (var y = 0; y <= 7; y++)
                for (var z = 0; z < N; z++)
                for (var x = 0; x < N; x++)
                {
                    var i = Grid.Index(x, y, z);
                    Grid.Density[i] = 255;
                    Grid.Material[i] = y < 3 ? Rock : Soil;
                }

                Grains = new GranularSolver(Grid, Palette, 4096);
                switch (scene)
                {
                    case "poured": // a load tipped out: it falls, piles up and goes into the ground
                        Grains.EmitVolume(Middle, Vector3.one * 0.7f, Vector3.down, 0.4f, Soil, 3000, 0, 0);
                        break;
                    case "thrown": // lumps thrown hard: they break where they land, and tell of it
                        Grains.Clumps = ClumpSettings.Natural;
                        Grains.EmitVolume(Middle, Vector3.one * 0.6f, new Vector3(2f, -7f, 1f), 2f, Soil, 4000, 0, 0);
                        break;
                    case "rubble": // stones, a few of them coated
                        Grains.EmitVolume(Middle, Vector3.one * 0.5f, new Vector3(-1f, -3f, 0f), 1f, Rock, 1500, 0, 2);
                        Grains.Coat(Middle, 0.4f);
                        break;
                    default: throw new ArgumentException(scene);
                }
            }

            public void GiveBack()
            {
                if (Grains.Deposits.Length > 0) VoxelEditor.DepositAll(Grid, Palette, Grains.Deposits.AsArray(), true, _given, _ends);
                Grains.Deposits.Clear();
                while (Grains.Impacts.TryDequeue(out _)) Impacts++;
            }

            public void Step(float dt = Dt)
            {
                Grains.Step(dt, default, false);
                GiveBack();
            }

            /// <summary>The same step in two halves.</summary>
            public void StepAhead(Action between = null, float dt = Dt)
            {
                Grains.BeginStep(dt, default, false);
                between?.Invoke();
                Grains.EndStep();
                GiveBack();
            }

            public long Ground
            {
                get
                {
                    long sum = 0;
                    foreach (var d in Grid.Density) sum += d;
                    return sum + Grains.UnitsInFlight;
                }
            }

            public void Dispose()
            {
                Grains.Dispose();
                _given.Dispose();
                _ends.Dispose();
                Grid.Dispose();
            }
        }

        private Field Make(string scene)
        {
            var f = new Field(scene);
            _made.Add(f);
            return f;
        }

        private static void Same(Field expected, Field actual, string when)
        {
            Assert.IsTrue(expected.Grid.Density.AsSpan().SequenceEqual(actual.Grid.Density), $"{when}: the ground");
            Assert.IsTrue(expected.Grid.Loose.AsSpan().SequenceEqual(actual.Grid.Loose), $"{when}: what is loose of it");
            Assert.IsTrue(expected.Grains.Capture().AsSpan().SequenceEqual(actual.Grains.Capture()), $"{when}: the grains, every one");
            Assert.AreEqual(expected.Impacts, actual.Impacts, $"{when}: how many hit the ground hard");
            for (var i = 0; i < expected.Grains.Count; i++)
                Assert.AreEqual(expected.Grains.Instances[i], actual.Grains.Instances[i], $"{when}: how grain {i} is drawn");
        }

        // ------------------------------------------------------------------ it is the same step

        [TestCase("poured", 5f)]
        [TestCase("thrown", 5f)]
        [TestCase("rubble", 4f)]
        public void AStepInTwoHalves_IsTheStepAtOnce_ToTheLastBit(string scene, float seconds)
        {
            var at = Make(scene);
            var ahead = Make(scene);
            var all = 0L;
            var most = 0;
            for (var k = 0; k < seconds / Dt; k++)
            {
                at.Step();
                ahead.StepAhead();
                if (k == 0) all = at.Ground; // (what was thrown is counted from its first step on)
                most = math.max(most, ahead.Grains.LandedCount);
                if (k % 30 == 0) Same(at, ahead, $"after {(k + 1) * Dt:F1} s");
                Assert.AreEqual(all, ahead.Ground, $"after {(k + 1) * Dt:F1} s no ground is lost or made");
            }

            Same(at, ahead, "at the end");
            Assert.Greater(most, 20, "(grains lay and went into the ground)");
        }

        /// <summary>Whatever a host asks of the solver between the two halves: it waits for the grains, and the step is the same.</summary>
        [TestCase("Particles")]
        [TestCase("Impacts")]
        [TestCase("Clumps")]
        [TestCase("WakeCells of nothing near")]
        [TestCase("IsLeaving")]
        [TestCase("GapUnder")]
        [TestCase("NearestSurface")]
        [TestCase("Wait, twice")]
        public void WhatIsOnlyAsked_BetweenTheHalves_ChangesNothing(string what)
        {
            var at = Make("thrown");
            var ahead = Make("thrown");
            var g = ahead.Grains;
            using var cells = new NativeList<int>(1, Allocator.Persistent) { ahead.Grid.Index(1, 7, 1) };
            var seen = 0f;
            for (var k = 0; k < 150; k++)
            {
                at.Step();
                ahead.StepAhead(() =>
                {
                    switch (what)
                    {
                        case "Particles": seen += g.Particles[k % g.Count].Position.y; break;
                        case "Impacts": seen += g.Impacts.Count; break;
                        case "Clumps": g.Clumps = g.Clumps; break;
                        case "WakeCells of nothing near": g.WakeCells(cells); break;
                        case "IsLeaving": seen += g.IsLeaving(k % g.Count) ? 1f : 0f; break;
                        case "GapUnder": seen += g.GapUnder(k % g.Count); break;
                        case "NearestSurface": seen += g.NearestSurface(Middle, out var d, out _, out _) ? d : 0f; break;
                        case "Wait, twice":
                            g.Wait();
                            g.Wait();
                            break;
                        default: throw new ArgumentException(what);
                    }

                    Assert.IsTrue(g.Stepping, "the step is still to be ended");
                });
            }

            Same(at, ahead, what);
        }

        // ------------------------------------------------------------------ what changes the grains

        [TestCase("EmitVolume", 0.3f)]
        [TestCase("AddLump", 0.3f)]
        [TestCase("Coat", 0.3f)]
        [TestCase("WakeBox", 1.5f)]
        [TestCase("AbsorbWithin", 1.5f)]
        [TestCase("AbsorbAll", 1.5f)]
        [TestCase("another BeginStep", 1.5f)]
        [TestCase("a Step", 1.5f)]
        public void WhatChangesTheGrains_BetweenTheHalves_LosesNoGround(string what, float at)
        {
            var f = Make("poured");
            var g = f.Grains;
            for (var t = 0f; t < at; t += Dt) f.StepAhead();
            var all = f.Ground;
            var given = 0;
            // (Again and again: some grain comes to rest in one of the steps it is done in.)
            for (var k = 0; k < 40; k++)
            {
                f.StepAhead(() =>
                {
                    switch (what)
                    {
                        case "EmitVolume": given += 80 - g.EmitVolume(Middle, Vector3.one * 0.3f, Vector3.zero, 0.2f, Soil, 80, 0, 0); break;
                        case "AddLump": given += g.AddLump(Middle, Vector3.down, Soil, 4, 32) >= 0 ? 32 : 0; break;
                        case "Coat": g.Coat(Middle + Vector3.down * 2f, 0.6f); break;
                        case "WakeBox": g.WakeBox(Middle - Vector3.one * 4f, Middle + Vector3.one * 4f); break;
                        case "AbsorbWithin": g.AbsorbWithin(Middle + Vector3.down * 2f, 0.15f * k % 1f); break;
                        case "AbsorbAll":
                            if (k == 20) g.AbsorbAll();
                            break;
                        case "another BeginStep": g.BeginStep(Dt, default, false); break;
                        case "a Step": g.Step(Dt, default, false); break;
                        default: throw new ArgumentException(what);
                    }
                });
                Assert.AreEqual(all + given, f.Ground, $"step {k}: all the ground is there");
            }

            if (what == "EmitVolume" || what == "AddLump") Assert.Greater(given, 1000, "(ground was added)");
            if (what == "AbsorbAll") Assert.AreEqual(0, g.Count);
        }

        [Test]
        public void GrainsAddedBetweenTheHalves_AreDrawnWhereTheyCameOut([Values(1, 7, 200)] int grains)
        {
            var f = Make("poured");
            f.StepAhead();
            var before = 0;
            f.StepAhead(() =>
            {
                before = f.Grains.Count;
                for (var i = 0; i < grains; i++) f.Grains.Add(Middle + Vector3.right * (0.02f * i), Vector3.up * 5f, Soil, GranularSolver.Mass, 0.1f, 12f, 8);
            });
            Assert.AreEqual(before + grains, f.Grains.Count);
            for (var i = before; i < before + grains; i++)
                Assert.Less(math.distance(f.Grains.Instances[i].Position, (float3)(Middle + Vector3.right * (0.02f * (i - before)))), 0.2f, $"grain {i}");
        }

        /// <summary>Grains thrown after the frame's step: the renderer is told where they are before their first one.</summary>
        [Test]
        public void GrainsAddedAfterTheStep_AreToldToTheRenderer([Values(1, 40, 1500)] int grains, [Values("poured", "thrown")] string scene)
        {
            var f = Make(scene);
            var g = f.Grains;
            for (var k = 0; k < 10; k++) f.StepAhead();
            var before = g.Count;
            var told = new NativeArray<GrainInstance>(g.Instances.GetSubArray(0, before), Allocator.Temp);
            for (var i = 0; i < grains; i++) g.Add(new Vector3(2f + 0.01f * i, 9f, 3f), Vector3.up * 5f, Soil, GranularSolver.Mass, 0.1f, 12f, 8);
            g.Place(before);
            for (var i = 0; i < before; i++) Assert.AreEqual(told[i], g.Instances[i], $"grain {i} is not told anew");
            for (var i = 0; i < grains; i++)
            {
                var drawn = g.Instances[before + i];
                Assert.Less(math.distance(drawn.Position.xz, new float2(2f + 0.01f * i, 3f)), 0.001f, $"the new grain {i}");
                Assert.AreEqual(9f, drawn.Position.y, 0.06f, $"the new grain {i} (a small one is drawn a little lower: SitDown)");
                Assert.Greater(drawn.Scale, 0.05f, $"the new grain {i} is seen");
            }

            Assert.DoesNotThrow(() => g.Place(g.Count)); // (none is new)
            Assert.DoesNotThrow(() => g.Place(g.Count + 5));
        }

        [Test]
        public void PlacedOnceMore_TheyAreWhereTheStepWouldHaveDrawnThem([Values(0.003f, 0.012f, -0.005f)] float ahead)
        {
            var a = Make("thrown");
            var b = Make("thrown");
            for (var k = 0; k < 40; k++)
            {
                a.StepAhead();
                b.StepAhead();
            }

            a.Grains.BeginStep(Dt, default, false);
            a.Grains.EndStep(ahead);
            b.Grains.BeginStep(Dt, default, false);
            b.Grains.EndStep();
            b.Grains.Place(0, ahead);
            var moved = 0;
            for (var i = 0; i < a.Grains.Count; i++)
            {
                Assert.AreEqual(a.Grains.Instances[i], b.Grains.Instances[i], $"grain {i}");
                if (math.distance(a.Grains.Instances[i].Position, a.Grains.Particles[i].Position) > 0.001f) moved++;
            }

            Assert.Greater(moved, 10, "(some are in flight)");
        }

        // ------------------------------------------------------------------ the grid

        /// <summary>After <see cref="GranularSolver.Wait"/> the ground may be written: the grains have looked at it already.</summary>
        [TestCase(0.4f)]
        [TestCase(1.2f)]
        [TestCase(2.5f)]
        public void TheGroundDugAfterWaiting_IsDugAfterTheStep(float at)
        {
            var a = Make("poured");
            var b = Make("poured");
            for (var t = 0f; t < at; t += Dt)
            {
                a.Step();
                b.StepAhead();
            }

            void Dig(Field f)
            {
                for (var y = 5; y <= 9; y++)
                for (var z = 14; z <= 18; z++)
                for (var x = 14; x <= 18; x++)
                    f.Grid.Density[f.Grid.Index(x, y, z)] = 0;
            }

            // At once: the step, then the hole, then what came to rest is given back.
            a.Grains.Step(Dt, default, false);
            Dig(a);
            a.GiveBack();
            b.Grains.BeginStep(Dt, default, false);
            b.Grains.Wait();
            Dig(b);
            b.Grains.EndStep();
            b.GiveBack();
            Same(a, b, "the step in which the hole was dug");
        }

        // ------------------------------------------------------------------ saved, put back, thrown away, no time

        [TestCase("poured", 0.5f)]
        [TestCase("thrown", 0.8f)]
        [TestCase("rubble", 1.5f)]
        public void AStateTakenBetweenTheHalves_IsTheStateAfterTheStep(string scene, float at)
        {
            var a = Make(scene);
            var b = Make(scene);
            for (var t = 0f; t < at; t += Dt)
            {
                a.Step();
                b.StepAhead();
            }

            a.Step();
            b.Grains.BeginStep(Dt, default, false);
            var state = b.Grains.Capture();
            Assert.IsFalse(b.Grains.Stepping, "it is ended with it");
            b.GiveBack(); // (what came to rest in it goes to the grid before that is saved)
            Assert.IsTrue(a.Grains.Capture().AsSpan().SequenceEqual(state));
            Same(a, b, "and the ground");
        }

        [Test]
        public void AStatePutBackBetweenTheHalves_DropsTheStep([Values("poured", "thrown", "rubble")] string scene)
        {
            var f = Make(scene);
            for (var t = 0f; t < 1f; t += Dt) f.StepAhead();
            var state = f.Grains.Capture();
            for (var t = 0f; t < 0.5f; t += Dt) f.StepAhead();
            f.Grains.BeginStep(Dt, default, false);
            Assert.IsTrue(f.Grains.Restore(state));
            Assert.IsFalse(f.Grains.Stepping);
            f.Grains.EndStep(); // (nothing to end)
            Assert.AreEqual(0, f.Grains.Deposits.Length, "nothing of the grains that were dropped is handed over");
            Assert.AreEqual(0, f.Grains.Impacts.Count);
            Assert.IsTrue(state.AsSpan().SequenceEqual(f.Grains.Capture()), "the grains are those that were put back");
        }

        [Test]
        public void ASolverThrownAwayBetweenTheHalves_WaitsForItsJobs([Values("poured", "thrown", "rubble")] string scene)
        {
            var f = Make(scene);
            for (var k = 0; k < 20; k++) f.StepAhead();
            f.Grains.BeginStep(Dt, default, false);
            Assert.DoesNotThrow(() => f.Grains.Dispose()); // (its arrays, and the grid's, may be freed: no job reads them; again in TearDown)
            Assert.IsFalse(f.Grains.Stepping);
        }

        [TestCase(0f)]
        [TestCase(-0.01f)]
        [TestCase(float.NaN)]
        public void AStepOfNoTime_IsNotBegun(float dt)
        {
            var f = Make("poured");
            for (var k = 0; k < 20; k++) f.StepAhead();
            var before = f.Grains.Capture();
            f.Grains.BeginStep(dt, default, false);
            Assert.IsFalse(f.Grains.Stepping);
            f.Grains.EndStep();
            Assert.IsTrue(before.AsSpan().SequenceEqual(f.Grains.Capture()));
        }

        // ------------------------------------------------------------------ drawn at the frame's own time

        /// <summary>
        /// A step a little too short or too long for its frame: what flies is drawn where it is at the frame's time, what lies stays where it lies.
        /// </summary>
        [TestCase(0.004f)]
        [TestCase(0.008f)]
        [TestCase(-0.006f)]
        public void WhatFlies_IsDrawnOnByTheTimeTheStepWasShortOf(float ahead)
        {
            var f = Make("poured");
            var g = f.Grains;
            g.AbsorbAll();
            f.GiveBack();
            var flying = g.Add(Middle, new Vector3(3f, 4f, -2f), Soil, GranularSolver.Mass, 0.1f, 12f, 8);
            var homing = g.Add(Middle, Vector3.zero, Soil, GranularSolver.Homing, 0.1f, 0.5f, 0);
            var lying = g.Add(new Vector3(4f, 7.5f * Cell + 0.1f, 4f), Vector3.zero, Soil, GranularSolver.Mass, 0.1f, 1e6f, 8);
            for (var k = 0; k < 12; k++)
            {
                g.Step(Dt, Middle + Vector3.right * 4f, true);
                g.Deposits.Clear();
            }

            // The same moment stepped whole, and one stepped short and drawn on. (A solver of its own state: both begin from the same bytes.)
            var state = g.Capture();
            g.Step(Dt, Middle + Vector3.right * 4f, true);
            var whole = new[] { g.Instances[flying].Position, g.Instances[homing].Position, g.Instances[lying].Position };
            Assert.IsTrue(g.Restore(state));
            g.BeginStep(Dt - ahead, Middle + Vector3.right * 4f, true);
            g.EndStep(ahead);
            var drawn = new[] { g.Instances[flying].Position, g.Instances[homing].Position, g.Instances[lying].Position };
            Assert.IsTrue(g.Restore(state));
            g.BeginStep(Dt - ahead, Middle + Vector3.right * 4f, true);
            g.EndStep();
            var moved = math.distance(whole[0], g.Instances[flying].Position);
            Assert.Greater(moved, math.abs(ahead) * 3f, "(left as the short step has it, it would be off by this much)");
            Assert.Less(math.distance(whole[0], drawn[0]), moved * 0.1f, "the flying one");
            Assert.Less(math.distance(whole[1], drawn[1]), math.distance(whole[1], g.Instances[homing].Position) * 0.35f, "the one drawn in");
            Assert.Less(math.distance(whole[2], drawn[2]), 0.002f, "the one that lies");
        }
    }
}
