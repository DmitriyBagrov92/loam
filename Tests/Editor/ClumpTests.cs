using System;
using System.Collections.Generic;
using NUnit.Framework;
using Unity.Mathematics;
using UnityEngine;

namespace Loam.Tests
{
    /// <summary>
    /// Clods (<see cref="ClumpSettings"/>): some thrown ground flies as lumps — one piece, one body — that break into
    /// smaller ones where they land hard, and those into grains. No ground is lost or made on the way.
    /// </summary>
    public class ClumpTests
    {
        /// <summary>Two byte arrays alike (NUnit's CollectionAssert boxes every byte: a whole state took seconds to compare).</summary>
        private static void Same(byte[] expected, byte[] actual, string message = "")
        {
            Assert.IsNotNull(actual, message);
            if (expected.AsSpan().SequenceEqual(actual)) return;
            var at = 0;
            var n = Math.Min(expected.Length, actual.Length);
            while (at < n && expected[at] == actual[at]) at++;
            Assert.Fail($"{message} — {actual.Length} bytes where {expected.Length} were expected; the first that differs is at {at}");
        }

        private const byte Soil = 0, Clay = 1, Rock = 2;
        private const int N = 32;
        private const float Cell = 0.5f;
        /// <summary>World height of the floor's surface: full cells up to level 7, air from level 8.</summary>
        private const float Floor = 7.5f * Cell;
        private VoxelGrid _g;
        private GroundPalette _palette;
        private GranularSolver _grains;
        private readonly List<int> _touched = new List<int>();
        private long _givenBack;

        [SetUp]
        public void SetUp()
        {
            _palette = new GroundPalette(new[]
            {
                new GroundMaterial { Name = "Soil", Hardness = 1, Color = Color.yellow, Granular = true, ReposeAngle = 34f, CohesionHeight = 0 },
                new GroundMaterial { Name = "Clay", Hardness = 2, Color = Color.red, Granular = true, ReposeAngle = 50f, CohesionHeight = 3 },
                new GroundMaterial { Name = "Rock", Hardness = 3, Color = Color.gray, ReposeAngle = 45f },
                GroundMaterial.Bedrock(Color.black),
            });
            _g = new VoxelGrid(N, N, N, Cell);
            Fill(0, N - 1, 0, 7, 0, N - 1, Soil);
            _grains = new GranularSolver(_g, _palette, 4096);
            _givenBack = 0;
        }

        [TearDown]
        public void TearDown()
        {
            _grains.Dispose();
            _g.Dispose();
        }

        private void Fill(int x0, int x1, int y0, int y1, int z0, int z1, byte material)
        {
            for (var y = y0; y <= y1; y++)
            for (var z = z0; z <= z1; z++)
            for (var x = x0; x <= x1; x++)
            {
                var i = _g.Index(x, y, z);
                _g.Density[i] = 255;
                _g.Material[i] = material;
            }
        }

        /// <summary>One frame of the grains, as a host runs it: what they give back goes into the grid.</summary>
        private void Frame(GranularSolver grains = null)
        {
            grains ??= _grains;
            grains.Step(1f / 60f, default, false);
            var deposits = grains.Deposits;
            for (var k = 0; k < deposits.Length; k++)
            {
                _givenBack += deposits[k].Units;
                _touched.Clear();
                VoxelEditor.Deposit(_g, _palette.Granular, deposits[k].Cell, deposits[k].Material, deposits[k].Units, _touched);
            }

            while (grains.Impacts.TryDequeue(out _)) { }
        }

        private void Run(float seconds, System.Action each = null)
        {
            for (var f = 0; f < Mathf.RoundToInt(seconds * 60f); f++)
            {
                Frame();
                each?.Invoke();
            }
        }

        /// <summary>Ground in one grain of the lumps made here (a lump of n pieces carries n times this).</summary>
        private const int Units = GranularSolver.UnitsPerGrain;

        /// <summary>One lump of so many grains' worth. Returns its index.</summary>
        private int Lump(Vector3 at, int pieces, Vector3 velocity, byte material = Soil)
        {
            var i = _grains.AddLump(at, velocity, material, pieces, pieces * Units);
            Assert.GreaterOrEqual(i, 0);
            return i;
        }

        private long UnitsInGrains(GranularSolver grains = null)
        {
            grains ??= _grains;
            long sum = 0;
            for (var i = 0; i < grains.Count; i++) sum += grains.Particles[i].Units;
            return sum;
        }

        private int PiecesInGrains()
        {
            var sum = 0;
            for (var i = 0; i < _grains.Count; i++) sum += Mathf.Max(1, _grains.Particles[i].Pieces);
            return sum;
        }

        private int Lumps()
        {
            var n = 0;
            for (var i = 0; i < _grains.Count; i++)
                if (_grains.Particles[i].Pieces >= 2) n++;
            return n;
        }

        private float Lowest()
        {
            var low = float.MaxValue;
            for (var i = 0; i < _grains.Count; i++) low = Mathf.Min(low, _grains.Particles[i].Position.y);
            return low;
        }

        /// <summary>Runs until the lump has broken (there is more than one grain). Returns false if it never did.</summary>
        private bool UntilItBreaks(float limit = 2f)
        {
            for (var f = 0; f < Mathf.RoundToInt(limit * 60f) && _grains.Count == 1; f++) Frame();
            return _grains.Count > 1;
        }

        // ------------------------------------------------------------------ one piece in flight

        [TestCase(0f, 0f, 0f)]
        [TestCase(3f, 4f, 0f)]
        [TestCase(-5f, 7f, 2f)]
        public void ALump_IsOnePiece_AllTheWayThroughTheAir(float vx, float vy, float vz)
        {
            var start = new Vector3(8f, 10f, 8f);
            var velocity = new Vector3(vx, vy, vz);
            Lump(start, 8, velocity);
            var single = _grains.RadiusFor(Units);
            Assert.Greater(_grains.Particles[0].Radius, single * 1.6f, "a lump of eight is a piece about twice a grain across");
            Run(0.5f);
            Assert.AreEqual(1, _grains.Count, "one grain of the solver, not eight");
            Assert.AreEqual(1, _grains.ClumpCount);
            Assert.AreEqual(8, _grains.ClumpedGrains);
            Assert.AreEqual(8 * Units, _grains.Particles[0].Units, "carrying all its ground");
            var expected = start + velocity * 0.5f + Physics.gravity * (0.5f * 0.5f * 0.5f);
            Assert.Less(Vector3.Distance(_grains.Particles[0].Position, expected), 0.3f, "it flew along the arc of a thrown body");
        }

        // ------------------------------------------------------------------ breaking

        [TestCase(Soil, 2.5f)]
        [TestCase(Clay, 2.5f)]
        [TestCase(Soil, 0.8f)]
        public void AHardLanding_BreaksIt_IntoPiecesThatShareItsGround(byte material, float height)
        {
            Lump(new Vector3(8f, Floor + height + 0.2f, 8f), 8, Vector3.zero, material);
            var at = (Vector3)_grains.Particles[0].Position;
            var radius = _grains.Particles[0].Radius;
            Assert.IsTrue(UntilItBreaks(), "it broke when it hit the ground");
            Assert.GreaterOrEqual(_grains.Count, 2);
            Assert.AreEqual(8 * Units, UnitsInGrains(), "the pieces carry the lump's ground, to the unit");
            Assert.AreEqual(8, PiecesInGrains(), "and are as many grains' worth as it was");
            for (var i = 0; i < _grains.Count; i++)
            {
                var p = _grains.Particles[i];
                Assert.Less(p.Radius, radius, "every piece is smaller than the lump");
                var flat = new Vector2(p.Position.x - at.x, p.Position.z - at.z).magnitude;
                Assert.Less(flat, radius + 0.1f, "and starts inside the room the lump took");
                Assert.Greater(p.Position.y, Floor - 0.05f, "above the ground it hit");
                Assert.AreEqual(0, p.Flags & GranularSolver.FlagNoContacts, "small enough to lie among the grains");
            }
        }

        [Test]
        public void TheHarderTheBlow_TheSmallerThePieces()
        {
            // Soil with no cohesion breaks at 2.6 m/s: just over it, one and a half times, more than twice.
            var counts = new List<int>();
            var lumps = new List<int>();
            foreach (var speed in new[] { 2.65f, 3.9f, 6.2f })
            {
                TearDown();
                SetUp();
                Lump(new Vector3(8f, Floor + speed * speed / (2f * 9.81f) + 0.17f, 8f), 8, Vector3.zero);
                Assert.IsTrue(UntilItBreaks(), $"at {speed} m/s it broke");
                counts.Add(_grains.Count);
                lumps.Add(Lumps());
            }

            Assert.AreEqual(2, counts[0], "just over the breaking speed: in two");
            Assert.Greater(counts[1], counts[0], "harder: into more pieces");
            Assert.Greater(counts[2], counts[1]);
            Assert.AreEqual(8, counts[2], "at twice the breaking speed: into single grains");
            Assert.AreEqual(0, lumps[2]);
            Assert.AreEqual(2, lumps[0], "the two halves are lumps themselves: they can break again");
        }

        [TestCase(Soil, 0.12f)]
        [TestCase(Clay, 0.12f)]
        [TestCase(Clay, 0.8f)] // clay holds where soil breaks (soil from 0.8 m: see above)
        public void ASmallLumpLandingSoftly_StaysWhole_AndGoesIntoTheGroundWhole(byte material, float height)
        {
            Lump(new Vector3(8f, Floor + height + 0.13f, 8f), 3, Vector3.zero, material);
            Assert.AreEqual(0, _grains.Particles[0].Flags & GranularSolver.FlagNoContacts, "(a lump of three lies among the grains like one of them)");
            Run(Mathf.Sqrt(2f * height / 9.81f) + 0.3f);
            Assert.AreEqual(1, _grains.Count, "it landed and is still one piece");
            Assert.AreEqual(3, _grains.Particles[0].Pieces);
            Run(30f);
            Assert.AreEqual(0, _grains.Count, "lying still, it went into the ground");
            Assert.AreEqual(3 * Units, _givenBack, "with all of its ground");
        }

        [TestCase(0.05f)]
        [TestCase(0.15f)]
        [TestCase(0.3f)]
        public void ABigLump_BreaksHoweverSoftlyItLands_IntoPiecesThatLieAmongTheGrains(float height)
        {
            Lump(new Vector3(8f, Floor + height + 0.17f, 8f), 8, Vector3.zero);
            Assert.AreNotEqual(0, _grains.Particles[0].Flags & GranularSolver.FlagNoContacts, "(a lump of eight is too big for the grains' neighbour search)");
            Assert.IsTrue(UntilItBreaks(), "it broke as it touched the ground");
            Assert.AreEqual(8 * Units, UnitsInGrains());
            for (var i = 0; i < _grains.Count; i++)
                Assert.AreEqual(0, _grains.Particles[i].Flags & GranularSolver.FlagNoContacts, "every piece takes part in the contacts between grains");
            Run(30f);
            Assert.AreEqual(0, _grains.Count);
            Assert.AreEqual(8 * Units, _givenBack);
        }

        [Test]
        public void ALumpLandingHardOnGrainsLyingStill_BreaksToo()
        {
            // A deep bed of single grains, lying: then a lump of three comes down on it (it never reaches the ground).
            var r = _grains.RadiusFor(Units);
            _grains.AbsorbDelay = new Vector2(30f, 30f); // (the bed stays a bed for this test)
            for (var y = 0; y < 5; y++)
            for (var z = -5; z <= 5; z++)
            for (var x = -5; x <= 5; x++)
                _grains.Add(new Vector3(8f + x * 2.05f * r, Floor + r + y * 2.05f * r, 8f + z * 2.05f * r), Vector3.zero, Soil, GranularSolver.Mass, r, 12f, Units);
            Run(3f); // (the block of grains runs out into a heap and comes to lie)
            var bed = _grains.Count;
            var top = float.MinValue;
            for (var i = 0; i < bed; i++)
            {
                var q = _grains.Particles[i];
                if (math.abs(q.Position.x - 8f) < 0.2f && math.abs(q.Position.z - 8f) < 0.2f) top = Mathf.Max(top, q.Position.y + q.Radius);
            }

            Assert.Greater(top, Floor + 4f * r, "(the heap is several grains deep in the middle)");
            Lump(new Vector3(8f, top + 2.2f, 8f), 3, Vector3.zero);
            var lowest = float.MaxValue;
            for (var f = 0; f < 90 && _grains.Count == bed + 1; f++)
            {
                Frame();
                for (var i = 0; i < _grains.Count; i++)
                    if (_grains.Particles[i].Pieces >= 2) lowest = Mathf.Min(lowest, _grains.Particles[i].Position.y);
            }

            Assert.Greater(_grains.Count, bed + 1, "the lump broke");
            Assert.Greater(lowest, Floor + 2f * r, "on the bed of grains, well above the ground");
        }

        // ------------------------------------------------------------------ how thrown ground is lumped

        [TestCase(0.25f)]
        [TestCase(0.5f)]
        [TestCase(0.8f)]
        public void ThrownGround_FliesInLumps_AsTheSettingsSay(float share)
        {
            _grains.Clumps = new ClumpSettings { Share = share, MinPieces = 3, MaxPieces = 6, BreakSpeed = 3f };
            const int asked = 500 * Units;
            var left = _grains.EmitVolume(new Vector3(8f, 10f, 8f), new Vector3(0.9f, 0.6f, 0.9f), Vector3.zero, 0f, Soil, asked, 0, 0);
            Assert.AreEqual(0, left);
            Assert.AreEqual(asked, UnitsInGrains(), "all the ground asked for is in the air, to the unit");
            var single = _grains.RadiusFor(Units);
            var sizes = new HashSet<int>();
            long lumped = 0;
            var lumps = 0;
            for (var i = 0; i < _grains.Count; i++)
            {
                var p = _grains.Particles[i];
                Assert.AreEqual(0, p.Dead, "no grain that went into a lump is left in the pool");
                if (p.Pieces == 0) continue;
                lumps++;
                lumped += p.Units;
                sizes.Add(p.Pieces);
                Assert.GreaterOrEqual(p.Pieces, 2, "a lump is two grains' worth or more");
                Assert.LessOrEqual(p.Pieces, 6, "and no more than the settings allow");
                Assert.AreEqual(p.Pieces * Units, p.Units, "it carries the ground of the grains it is made of");
                Assert.Greater(p.Radius, single * 1.1f, "and is a bigger piece than a grain");
            }

            Assert.AreEqual(share, lumped / (float)asked, 0.06f, "the share of the ground that flies as lumps");
            Assert.Greater(sizes.Count, 1, "lumps come in different sizes");
            Assert.AreEqual(500 - (int)(lumped / Units) + lumps, _grains.Count, "a lump is one grain of the solver: fewer of them to move");
            Frame();
            Assert.AreEqual(lumps, _grains.ClumpCount);
            Assert.AreEqual(lumped / Units, _grains.ClumpedGrains);
        }

        [Test]
        public void WithNoSettings_EveryGrainFliesAlone_AsBefore()
        {
            Assert.AreEqual(0f, _grains.Clumps.Share, "lumps are off unless asked for");
            _grains.EmitVolume(new Vector3(8f, 10f, 8f), Vector3.one * 0.6f, Vector3.zero, 0f, Soil, 300 * Units, 0, 0);
            Assert.AreEqual(300, _grains.Count);
            for (var i = 0; i < _grains.Count; i++) Assert.AreEqual(0, _grains.Particles[i].Pieces);
            Run(0.2f);
            Assert.AreEqual(0, _grains.ClumpCount);
        }

        [Test]
        public void RubbleDoesNotLump()
        {
            _grains.Clumps = ClumpSettings.Natural;
            _grains.EmitVolume(new Vector3(6f, 10f, 8f), Vector3.one * 0.5f, Vector3.zero, 0f, Rock, 200 * Units, 0, 2);
            _grains.EmitVolume(new Vector3(10f, 10f, 8f), Vector3.one * 0.5f, Vector3.zero, 0f, Rock, 200 * Units, 0, 0);
            _grains.EmitVolume(new Vector3(8f, 10f, 12f), Vector3.one * 0.5f, Vector3.zero, 0f, Soil, 200 * Units, 0, 2);
            Assert.AreEqual(600, _grains.Count);
            for (var i = 0; i < _grains.Count; i++) Assert.AreEqual(0, _grains.Particles[i].Pieces, "broken rock flies stone by stone");
        }

        // ------------------------------------------------------------------ nothing lost, nothing left hanging

        [TestCase(8)]
        [TestCase(16)]
        [TestCase(40)]
        public void EveryThrownLump_ComesBackIntoTheGround_WithAllItsGround(int unitsPerGrain)
        {
            _grains.Clumps = ClumpSettings.Natural;
            long thrown = 0;
            var throws = new[] { new Vector3(3f, 6f, 0f), new Vector3(-2f, 8f, 2f), new Vector3(0f, 1f, -4f), new Vector3(1f, -6f, 1f) };
            for (var k = 0; k < throws.Length; k++)
            {
                var units = 150 * unitsPerGrain;
                var left = _grains.EmitVolume(new Vector3(7f + k, Floor + 1.5f + k * 0.6f, 8f), Vector3.one * 0.35f, throws[k], 0.8f, k == 2 ? Clay : Soil, units, 0, 0,
                    unitsPerGrain);
                thrown += units - left;
            }

            Assert.AreEqual(thrown, UnitsInGrains());
            Assert.Greater(Lumps(), 20);
            var deepest = float.MaxValue;
            var notANumber = false;
            var seconds = 0f;
            for (; seconds < 60f && _grains.Count > 0; seconds += 1f / 60f)
            {
                Frame();
                for (var i = 0; i < _grains.Count; i++)
                {
                    var p = _grains.Particles[i];
                    notANumber |= !math.all(math.isfinite(p.Position));
                    if (p.Kind == GranularSolver.Mass) deepest = Mathf.Min(deepest, p.Position.y);
                }
            }

            Assert.IsFalse(notANumber, "every place stayed a number");
            Assert.AreEqual(0, _grains.Count, $"no grain is left — none hangs, none sleeps on in the air (after {seconds:0.0} s)");
            Assert.AreEqual(0, _grains.ClumpCount);
            Assert.AreEqual(thrown, _givenBack, "the ground that was thrown is the ground that came back, to the unit");
            Assert.Greater(deepest, Floor - 0.3f, "nothing went through the ground");
        }

        [TestCase(0f, -30f, 0f)]
        [TestCase(12f, -25f, 0f)]
        [TestCase(-8f, -40f, 8f)]
        public void ALumpThrownHardAtTheGround_DoesNotGoThroughIt_NorDoItsPieces(float vx, float vy, float vz)
        {
            Lump(new Vector3(8f, Floor + 3f, 8f), 10, new Vector3(vx, vy, vz));
            var deepest = float.MaxValue;
            Run(1.0f, () => deepest = Mathf.Min(deepest, Lowest()));
            Assert.Greater(_grains.Count, 1, "(it broke)");
            Assert.Greater(deepest, Floor - 0.3f, "it and its pieces stayed above the ground they hit");
            Assert.AreEqual(10 * Units, UnitsInGrains() + _givenBack);
        }

        [Test]
        public void ALumpThrownAtAWall_DoesNotGoThroughIt_NorDoItsPieces()
        {
            Fill(20, N - 1, 8, 20, 0, N - 1, Clay); // a wall from x = 10 m on
            Lump(new Vector3(7f, Floor + 2f, 8f), 10, new Vector3(28f, 2f, 0f));
            var furthest = float.MinValue;
            Run(1.0f, () =>
            {
                for (var i = 0; i < _grains.Count; i++) furthest = Mathf.Max(furthest, _grains.Particles[i].Position.x);
            });
            Assert.Greater(_grains.Count, 1, "(it broke on the wall)");
            Assert.Less(furthest, 19.5f * Cell + 0.3f, "it and its pieces stayed on their side of the wall");
        }

        // ------------------------------------------------------------------ a step of no time

        [TestCase(0f)]
        [TestCase(-0.02f)]
        [TestCase(float.NaN)]
        public void AStepOfNoTime_ChangesNothing(float dt)
        {
            // A host on pause hands the frame's time on as it is — nothing, or worse. The grains must still be there after.
            Throw(_grains);
            Run(0.3f);
            var before = _grains.Capture();
            var count = _grains.Count;
            for (var k = 0; k < 5; k++) _grains.Step(dt, default, false);
            Assert.AreEqual(count, _grains.Count);
            for (var i = 0; i < _grains.Count; i++)
            {
                var p = _grains.Particles[i];
                Assert.IsTrue(math.all(math.isfinite(p.Position)) && math.all(math.isfinite(p.Velocity)), $"grain {i} is still at a place that is a number, moving at a speed that is one");
            }

            Same(before, _grains.Capture(), "not a grain has changed");
            Assert.AreEqual(0, _grains.Deposits.Length, "and nothing was handed to the ground");
            // …and they fly on when time goes on.
            Run(0.2f);
            for (var i = 0; i < _grains.Count; i++) Assert.IsTrue(math.all(math.isfinite(_grains.Particles[i].Position)));
        }

        // ------------------------------------------------------------------ the pool of grains

        [Test]
        public void WithNoRoomForItsPieces_ALumpStaysWhole_AndNothingIsLost()
        {
            using var small = new GranularSolver(_g, _palette, 96);
            var lump = small.AddLump(new Vector3(8f, Floor + 2f, 8f), Vector3.zero, Soil, 8, 8 * Units);
            Assert.AreEqual(0, lump);
            // The rest of the pool is taken by grains in flight, far away and high up.
            for (var k = 0; small.Free > 0; k++)
                small.Add(new Vector3(3f + k % 10 * 0.4f, 13f + k / 10 * 0.4f, 12f), new Vector3(0f, 6f, 0f), Clay, GranularSolver.Mass, 0.08f, 12f, Units);
            long all = 0;
            for (var i = 0; i < small.Count; i++) all += small.Particles[i].Units;
            var broke = false;
            Assert.DoesNotThrow(() =>
            {
                for (var f = 0; f < 50; f++)
                {
                    Frame(small);
                    Assert.LessOrEqual(small.Count, small.Capacity);
                }
            });
            for (var i = 0; i < small.Count; i++) broke |= small.Particles[i].Pieces == 0 && small.Particles[i].Material == Soil;
            Assert.IsFalse(broke, "it landed hard with the pool full: it is still one piece");
            for (var f = 0; f < 60 * 60 && small.Count > 0; f++) Frame(small);
            Assert.AreEqual(0, small.Count, "and in the end everything went into the ground");
            Assert.AreEqual(all, _givenBack, "with all the ground there was");
        }

        [Test]
        public void WhenThePoolIsNearlyFull_WhatFitsIsThrown_AndNothingIsLost()
        {
            using var small = new GranularSolver(_g, _palette, 40) { Clumps = ClumpSettings.Natural };
            var asked = 100 * Units;
            var left = small.EmitVolume(new Vector3(8f, 10f, 8f), Vector3.one * 0.5f, new Vector3(1f, 3f, 0f), 0.5f, Soil, asked, 0, 0);
            Assert.LessOrEqual(small.Count, 40);
            Assert.AreEqual(asked, UnitsInGrains(small) + left, "nothing is lost: what did not fit in the grains is handed back");
            Assert.DoesNotThrow(() =>
            {
                for (var f = 0; f < 120; f++) Frame(small);
            });
            Assert.AreEqual(asked, UnitsInGrains(small) + left + _givenBack);
        }

        // ------------------------------------------------------------------ water, bodies, ground dug away

        [Test]
        public void ALumpFallingIntoWater_FallsApart()
        {
            for (var y = 8; y <= 12; y++)
            for (var z = 0; z < N; z++)
            for (var x = 0; x < N; x++)
            {
                var i = _g.Index(x, y, z);
                _g.LiquidType[i] = 1;
                _g.LiquidAmount[i] = 255;
            }

            Lump(new Vector3(8f, 13.5f * Cell + 0.5f, 8f), 8, Vector3.zero);
            Run(0.15f);
            Assert.AreEqual(1, _grains.Count, "above the water it is one piece");
            Run(0.8f);
            Assert.AreEqual(8, _grains.Count, "in the water it has fallen apart into its grains");
            Assert.AreEqual(0, Lumps());
            Assert.AreEqual(8 * Units, UnitsInGrains());
            Run(40f);
            Assert.AreEqual(0, _grains.Count, "and its grains do not stay in the water for ever");
        }

        [Test]
        public void ABodyWalkingIntoALump_BreaksItUp()
        {
            Lump(new Vector3(8f, Floor + 0.2f, 8f), 3, Vector3.zero);
            Run(0.3f);
            Assert.AreEqual(1, _grains.Count, "it landed softly and is whole");
            _grains.CapsuleRadius = 0.4f;
            for (var f = 0; f < 60 && _grains.Count == 1; f++) // walking into it at 1.5 m/s from 1.5 m off
            {
                var x = 6.5f + 1.5f * f / 60f;
                _grains.CapsuleA = new float3(x, Floor + 0.4f, 8f);
                _grains.CapsuleB = new float3(x, Floor + 1.5f, 8f);
                Run(1f / 60f);
            }

            Run(0.1f);
            Assert.AreEqual(3, _grains.Count, "the body pushed it apart into its grains");
            Assert.AreEqual(3 * Units, UnitsInGrains());
        }

        [TestCase(0.3f)]
        [TestCase(0.9f)]
        [TestCase(2.0f)]
        public void WhenTheGroundIsDugFromUnderALumpThatLay_ItComesDown(float after)
        {
            _grains.AbsorbDelay = new Vector2(3f, 3f); // (it lies a while before it goes into the ground)
            Lump(new Vector3(8f, Floor + 0.2f, 8f), 3, Vector3.zero);
            Lump(new Vector3(8.4f, Floor + 0.2f, 8.2f), 4, Vector3.zero, Clay);
            Run(after);
            var lay = Lowest();
            Assert.Greater(lay, Floor - 0.1f);
            var dug = VoxelEditor.DigSphere(_g, new Vector3(16f, 6f, 16f), 3f, 255f, 5, _palette.Hardness);
            Assert.IsTrue(dug.Changed);
            _grains.WakeBox(new Vector3(5f, 0f, 5f), new Vector3(11f, 8f, 11f));
            Run(1.0f);
            Assert.Less(Lowest(), lay - 0.5f, "they came down into the pit, none stayed where the ground had been");
            Run(40f);
            Assert.AreEqual(0, _grains.Count, "and all of it went into the ground in the end");
            Assert.AreEqual(7 * Units, _givenBack);
        }

        // ------------------------------------------------------------------ saving

        private static void AssertSameGrains(GranularSolver a, GranularSolver b, string what)
        {
            Assert.AreEqual(a.Count, b.Count, what + ": as many grains");
            for (var i = 0; i < a.Count; i++)
            {
                var p = a.Particles[i];
                var q = b.Particles[i];
                var same = p.Position.Equals(q.Position) && p.Velocity.Equals(q.Velocity) && p.Rotation.value.Equals(q.Rotation.value)
                           && p.Pieces == q.Pieces && p.Radius == q.Radius && p.Flags == q.Flags && p.Kind == q.Kind && p.Units == q.Units
                           && p.Seed == q.Seed && p.Rest == q.Rest && p.Age == q.Age;
                if (!same) Assert.Fail($"{what}: grain {i} differs — {p.Position} / {q.Position}, pieces {p.Pieces} / {q.Pieces}, flags {p.Flags} / {q.Flags}");
            }
        }

        private void Throw(GranularSolver grains)
        {
            grains.Clumps = ClumpSettings.Natural;
            grains.EmitVolume(new Vector3(8f, Floor + 2f, 8f), Vector3.one * 0.4f, new Vector3(2f, 7f, 1f), 1.0f, Soil, 220 * Units, 0, 0);
            grains.EmitVolume(new Vector3(9f, Floor + 2.5f, 7f), Vector3.one * 0.3f, new Vector3(-3f, 5f, 0f), 0.6f, Clay, 120 * Units, 0, 0);
        }

        [TestCase(0.05f)]
        [TestCase(0.9f)]
        [TestCase(1.7f)] // (lumps are landing and breaking at this moment)
        public void LumpsSavedInFlight_FlyOnFromWhereTheyWere(float savedAt)
        {
            Throw(_grains);
            for (var f = 0; f < Mathf.RoundToInt(savedAt * 60f); f++) _grains.Step(1f / 60f, default, false);
            Assert.Greater(_grains.ClumpCount, 10, "lumps are in the air at the moment of saving");
            var state = _grains.Capture();
            using var other = new GranularSolver(_g, _palette, 4096) { Clumps = ClumpSettings.Natural };
            Assert.IsTrue(other.Restore(state));
            Assert.AreEqual(_grains.ClumpCount, other.ClumpCount, "the lumps are known as soon as they are restored");
            Assert.AreEqual(_grains.ClumpedGrains, other.ClumpedGrains);
            AssertSameGrains(_grains, other, "right after restoring");
            Same(state, other.Capture(), "what was restored saves as the very same bytes");
            for (var f = 0; f < 30; f++)
            {
                _grains.Step(1f / 60f, default, false);
                other.Step(1f / 60f, default, false);
            }

            AssertSameGrains(_grains, other, "half a second later");
            Assert.AreEqual(_grains.ClumpCount, other.ClumpCount);
        }

        [Test]
        public void TheSameThrowTwice_IsTheSameFlight_AndTheSameBreaking()
        {
            using var other = new GranularSolver(_g, _palette, 4096);
            Throw(_grains);
            Throw(other);
            var thrown = _grains.Count;
            for (var f = 0; f < 110; f++)
            {
                _grains.Step(1f / 60f, default, false);
                other.Step(1f / 60f, default, false);
            }

            Assert.Greater(_grains.Count, thrown, "(lumps have landed and broken by now)");
            AssertSameGrains(_grains, other, "after 110 frames, through the landing");
        }

        [Test]
        public void AStateThatIsNotOne_IsRefused_AndNothingChanges()
        {
            Throw(_grains);
            Run(0.3f);
            var good = _grains.Capture();
            using var other = new GranularSolver(_g, _palette, 4096);
            other.EmitVolume(new Vector3(5f, 9f, 5f), Vector3.one * 0.3f, Vector3.zero, 0f, Soil, 50 * Units, 0, 0);
            var own = other.Capture();

            byte[] Broken(System.Action<byte[]> how, int length = -1)
            {
                var bytes = (byte[])good.Clone();
                if (length >= 0) System.Array.Resize(ref bytes, length);
                how?.Invoke(bytes);
                return bytes;
            }

            var cases = new (string what, byte[] bytes)[]
            {
                ("nothing", null),
                ("no bytes", new byte[0]),
                ("cut short in the header", Broken(null, 10)),
                ("cut short in the grains", Broken(null, good.Length - 7)),
                ("with bytes added", Broken(null, good.Length + 4)),
                ("another kind of data", Broken(b => b[0] ^= 0xFF)),
                ("another size of grain", Broken(b => b[4] += 4)),
                ("more grains than it says it has room for", Broken(b => System.BitConverter.GetBytes(1 << 30).CopyTo(b, 8))),
                ("a negative count", Broken(b => System.BitConverter.GetBytes(-5).CopyTo(b, 8))),
                ("a grain at a place that is not a number", Broken(b => System.BitConverter.GetBytes(float.NaN).CopyTo(b, 16))),
                ("a grain moving at a speed that is not a number", Broken(b => System.BitConverter.GetBytes(float.PositiveInfinity).CopyTo(b, 16 + GrainBytes() + 24))),
            };
            foreach (var (what, bytes) in cases)
            {
                Assert.IsFalse(other.Restore(bytes), what + " is refused");
                Same(own, other.Capture(), what + ": the grains it had are untouched");
            }

            // A pool too small for the saved grains refuses them too.
            using var small = new GranularSolver(_g, _palette, 64);
            Assert.Greater(_grains.Count, 64);
            Assert.IsFalse(small.Restore(good));
            Assert.AreEqual(0, small.Count);
            // …and the good state is still good, twice over.
            Assert.IsTrue(other.Restore(good));
            Assert.IsTrue(other.Restore(good));
            Same(good, other.Capture());
        }

        private static int GrainBytes() => Unity.Collections.LowLevel.Unsafe.UnsafeUtility.SizeOf<SoilParticle>();

        [Test]
        public void AFullPool_IsSavedAndRestoredWhole()
        {
            using var full = new GranularSolver(_g, _palette, 96) { Clumps = ClumpSettings.Natural };
            full.EmitVolume(new Vector3(8f, 10f, 8f), Vector3.one * 0.3f, new Vector3(0f, 2f, 0f), 0.4f, Soil, 60 * Units, 0, 0);
            for (var k = 0; full.Free > 0; k++) full.Add(new Vector3(4f + k * 0.3f, 11f, 4f), Vector3.up, Clay, GranularSolver.Mass, 0.1f, 12f, 16);
            Assert.AreEqual(96, full.Count);
            var state = full.Capture();
            using var same = new GranularSolver(_g, _palette, 96) { Clumps = ClumpSettings.Natural };
            Assert.IsTrue(same.Restore(state));
            Assert.AreEqual(96, same.Count);
            Assert.AreEqual(0, same.Free);
            Assert.Greater(same.ClumpCount, 3);
            for (var f = 0; f < 30; f++)
            {
                full.Step(1f / 60f, default, false);
                same.Step(1f / 60f, default, false);
            }

            AssertSameGrains(full, same, "after half a second");
        }
    }
}
