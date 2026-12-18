using System;
using System.Collections.Generic;
using NUnit.Framework;
using Unity.Mathematics;
using UnityEngine;

namespace Loam.Tests
{
    /// <summary>
    /// Boxes the grains collide with as with the ground (<see cref="VoxelGrid.SetSolids"/>): a conveyor belt lying on the
    /// floor. Clods land on it and lie there, roll off its edges, ride its top off its end while it runs, are pushed out of
    /// it when it is laid over them, and never go into the ground under it — that ground grew into the belt from below until
    /// physics lifted it off.
    /// </summary>
    public class SolidBoxTests
    {
        private const byte Soil = 0, Rock = 2;
        private const float Dt = 1f / 60f;
        /// <summary>A game frame, for the ground as a game runs it (<see cref="LiveGround"/>).</summary>
        private const float Frame = 1f / 30f;
        private const float FloorTop = 1.25f; // rock cells y = 0..2 full → surface at 2.5 voxels
        private VoxelGrid _g;
        private GroundPalette _palette;
        private GranularSolver _solver;
        private readonly List<int> _touched = new List<int>();
        private readonly SolidBox[] _boxes = new SolidBox[1];
        private readonly List<IDisposable> _made = new List<IDisposable>();

        [SetUp]
        public void SetUp()
        {
            _palette = new GroundPalette(new[]
            {
                new GroundMaterial { Name = "Soil", Hardness = 1, Color = Color.yellow, Granular = true, ReposeAngle = 34f, CohesionHeight = 0 },
                new GroundMaterial { Name = "Clay", Hardness = 2, Color = Color.red, Granular = true, ReposeAngle = 50f, CohesionHeight = 3 },
                new GroundMaterial { Name = "Rock", Hardness = 3, Color = Color.gray, Granular = false, ReposeAngle = 38f, CohesionHeight = 0 },
                GroundMaterial.Bedrock(Color.black),
            });
            _g = new VoxelGrid(32, 24, 32, 0.5f);
            for (var y = 0; y <= 2; y++)
            for (var z = 0; z < 32; z++)
            for (var x = 0; x < 32; x++)
            {
                var i = _g.Index(x, y, z);
                _g.Density[i] = 255;
                _g.Material[i] = Rock;
            }

            _solver = new GranularSolver(_g, _palette, 8192);
        }

        [TearDown]
        public void TearDown()
        {
            _solver.Dispose();
            _g.Dispose();
            foreach (var d in _made) d.Dispose();
            _made.Clear();
        }

        /// <summary>A conveyor belt's body (0.84 × 0.3 × 4 m) lying on the floor, its middle over <paramref name="x"/>, <paramref name="z"/>.</summary>
        private static SolidBox Belt(float x, float z) => new SolidBox
        {
            Center = new float3(x, FloorTop + 0.15f, z), Rotation = quaternion.identity, Half = new float3(0.42f, 0.15f, 2f),
        };

        /// <summary>Steps the grains for <paramref name="seconds"/> with <paramref name="box"/> in the field (null: none).</summary>
        private void Run(float seconds, SolidBox? box, ref int worstInside)
        {
            for (var t = 0f; t < seconds; t += Dt)
            {
                if (box.HasValue) _boxes[0] = box.Value;
                _g.SetSolids(_boxes, box.HasValue ? 1 : 0);
                _solver.Step(Dt, float3.zero, false);
                var deposits = _solver.Deposits;
                for (var k = 0; k < deposits.Length; k++)
                {
                    var d = deposits[k];
                    Assert.AreEqual(0, VoxelEditor.Deposit(_g, _palette.Granular, d.Cell, d.Material, d.Units, _touched));
                }

                deposits.Clear();
                if (box.HasValue) worstInside = math.max(worstInside, Inside(box.Value));
            }
        }

        /// <summary>Grains more than 2 cm deep in the box.</summary>
        private int Inside(SolidBox box)
        {
            var n = 0;
            var p = _solver.Particles;
            for (var i = 0; i < _solver.Count; i++)
            {
                if (p[i].Dead != 0 || p[i].Kind == GranularSolver.Homing) continue;
                if (box.Penetration(p[i].Position, p[i].Radius - 0.02f, out _) > 0f) n++;
            }

            return n;
        }

        /// <summary>Grains lying on the box's top (their middle over it, above its top).</summary>
        private int OnTop(SolidBox box)
        {
            var n = 0;
            var p = _solver.Particles;
            for (var i = 0; i < _solver.Count; i++)
            {
                if (p[i].Dead != 0 || p[i].Kind != GranularSolver.Mass) continue;
                var local = p[i].Position - box.Center;
                if (math.abs(local.x) < box.Half.x && math.abs(local.z) < box.Half.z && local.y > box.Half.y) n++;
            }

            return n;
        }

        /// <summary>
        /// The clods on the box's top (their middle over it, above its top): how many, and how far along it toward its end
        /// at +z their middle lies (m, mean; its own axes — it may be turned); how many lie past that end.
        /// </summary>
        private float Along(SolidBox box, out int on, out int past)
        {
            on = past = 0;
            var along = 0f;
            var p = _solver.Particles;
            for (var i = 0; i < _solver.Count; i++)
            {
                if (p[i].Dead != 0 || p[i].Kind != GranularSolver.Mass) continue;
                var local = math.mul(math.conjugate(box.Rotation), p[i].Position - box.Center);
                if (local.z > box.Half.z) past++;
                else if (math.abs(local.x) < box.Half.x && local.y > box.Half.y)
                {
                    on++;
                    along += local.z;
                }
            }

            return on > 0 ? along / on : float.NaN;
        }

        /// <summary>Density units of ground over the rock floor in the columns under the box, and in a strip a cell wide beside it.</summary>
        private void Ground(SolidBox box, out long under, out long beside)
        {
            under = beside = 0;
            for (var z = 0; z < _g.SizeZ; z++)
            for (var x = 0; x < _g.SizeX; x++)
            {
                var dx = math.abs(x * _g.VoxelSize - box.Center.x);
                var dz = math.abs(z * _g.VoxelSize - box.Center.z);
                var isUnder = dx < box.Half.x && dz < box.Half.z;
                var isBeside = !isUnder && dx < box.Half.x + _g.VoxelSize * 1.5f && dz < box.Half.z;
                if (!isUnder && !isBeside) continue;
                long units = 0;
                for (var y = 3; y < _g.SizeY; y++) units += _g.Density[_g.Index(x, y, z)];
                if (isUnder) under += units;
                else beside += units;
            }
        }

        private int Grains()
        {
            var n = 0;
            for (var i = 0; i < _solver.Count; i++)
                if (_solver.Particles[i].Dead == 0 && _solver.Particles[i].Kind == GranularSolver.Mass) n++;
            return n;
        }

        /// <summary>
        /// Clods lying on a box whose top moves (a running belt: <see cref="SolidBox.Surface"/>) ride it and go off its end,
        /// whichever way it lies. (To clods a top standing still stopped what a belt poured off its own head on its last
        /// centimetres, and the belt took it back: 17.12.)
        /// </summary>
        [TestCase(0f)]
        [TestCase(45f)]
        [TestCase(-120f)]
        public void ClodsOnAMovingTop_RideItOffItsEnd(float yaw)
        {
            _solver.AbsorbDelay = new Vector2(60f, 60f); // (they stay clods while it is tried)
            var turn = quaternion.RotateY(math.radians(yaw));
            // (Held up a metre over the floor, as over a dump body: on the floor, what it poured heaped up at its end to its
            // top and held back the last of them — a jam, as it should be, but not what is tried here.)
            var box = new SolidBox
            {
                Center = new float3(8f, FloorTop + 1.15f, 8f), Rotation = turn, Half = new float3(0.42f, 0.15f, 2f),
                Surface = math.mul(turn, new float3(0f, 0f, 1f)), // 1 m/s toward its end at +z
            };
            var inside = 0;
            Run(0.05f, box, ref inside); // (it lies in the field before they come)
            var at = box.Center + math.mul(turn, new float3(0f, box.Half.y + 0.14f, -1.4f));
            Assert.Less(_solver.EmitVolume(at, new Vector3(0.12f, 0.04f, 0.12f), Vector3.zero, 0f, Soil, 255, 0, 0), 255);
            var count = Grains();
            Run(1f, box, ref inside);
            var riding = Along(box, out var onAfterOne, out _);
            Run(5f, box, ref inside);
            Along(box, out var on, out var past);
            var report = $"{count} clods laid 1.4 m from its start; a second on {onAfterOne} on it, {riding + 1.4f:F2} m on from there; " +
                         $"after six {on} on it, {past} past its end, worst {inside} inside it";
            Assert.Greater(riding + 1.4f, 0.4f, "they ride it: " + report);
            Assert.AreEqual(0, on, "none is left on it: " + report);
            Assert.AreEqual(count, past, "all of them went off its end: " + report);
            Assert.AreEqual(0, inside, "none went into it: " + report);
        }

        /// <summary>Clods falling onto a belt lie on it — none falls through it, none goes into the ground under it.</summary>
        [Test]
        public void ClodsFallingOnABox_LieOnIt_AndComeDownWhenItGoes()
        {
            var box = Belt(8f, 8f);
            Assert.Less(_solver.EmitVolume(new Vector3(8f, 2.4f, 8f), new Vector3(0.25f, 0.15f, 1.4f), Vector3.zero, 0.1f, Soil, 255 * 3, 0, 0), 255);
            var inside = 0;
            Run(5f, box, ref inside);
            Ground(box, out var under, out _);
            var onTop = OnTop(box);
            var report = $"{Grains()} clods, {onTop} on its top, at worst {inside} inside it; ground under it {under / 255f:F2} cells";
            Assert.AreEqual(0, inside, "none fell into the box: " + report);
            Assert.AreEqual(0, under, "none went into the ground under it: " + report);
            Assert.Greater(onTop, 10, "they lie on it: " + report);

            // The box taken away: what lay on it comes down onto the floor.
            Run(2f, null, ref inside);
            var p = _solver.Particles;
            var high = 0;
            for (var i = 0; i < _solver.Count; i++)
                if (p[i].Dead == 0 && p[i].Kind == GranularSolver.Mass && p[i].Position.y > FloorTop + 0.45f) high++;
            Assert.AreEqual(0, high, "with the box gone, none stays up where its top was");
        }

        /// <summary>
        /// Clods falling onto a belt's edge roll off beside it — not into it or under it — and lie there against its side:
        /// their ground has no room there (<see cref="VoxelGrid.SetSolids"/>).
        /// </summary>
        [Test]
        public void ClodsFallingOnABoxsEdge_RollOffBesideIt()
        {
            var box = Belt(8f, 8f);
            Assert.Less(_solver.EmitVolume(new Vector3(8.42f, 2.4f, 8f), new Vector3(0.2f, 0.15f, 1.4f), Vector3.zero, 0.1f, Soil, 255 * 3, 0, 0), 255);
            var inside = 0;
            Run(6f, box, ref inside);
            Ground(box, out var under, out var beside);
            var off = 0;
            var p = _solver.Particles;
            for (var i = 0; i < _solver.Count; i++)
                if (p[i].Dead == 0 && p[i].Kind == GranularSolver.Mass && p[i].Position.x > 8.42f && p[i].Position.y < FloorTop + 0.3f) off++;
            var report = $"{Grains()} clods, {off} of them beside it, {OnTop(box)} on its top, at worst {inside} inside it; " +
                         $"ground under it {under / 255f:F2} cells, beside it {beside / 255f:F2}";
            Assert.AreEqual(0, inside, "none fell into the box: " + report);
            Assert.AreEqual(0, under, "none went into the ground under it: " + report);
            Assert.Greater(off, 10, "they rolled off and lie beside it: " + report);
        }

        // ------------------------------------------------------------------ the ground does not rise into a box

        /// <summary>
        /// Ground as a game runs it (<see cref="LiveGround"/>: the soil ticking, clods giving their ground back at its angle),
        /// flat at 6 m, with a belt's body (0.84 × 0.3 × 4 m) lying on it along z, its middle at (10, 10).
        /// </summary>
        private LiveGround Flat(GroundPalette palette, out SolidBox belt)
        {
            const int n = 40, h = 30;
            var grid = new VoxelGrid(n, h, n, 0.5f);
            _made.Add(grid);
            for (var z = 0; z < n; z++)
            for (var x = 0; x < n; x++)
            {
                grid.Surface[z * n + x] = 12f;
                for (var y = 0; y < h; y++)
                {
                    var i = grid.Index(x, y, z);
                    grid.Density[i] = VoxelGrid.SurfaceDensity(12f, y);
                    grid.Material[i] = y < 2 ? Rock : Soil;
                }
            }

            belt = new SolidBox { Center = new float3(10f, 6.15f, 10f), Rotation = quaternion.identity, Half = new float3(0.42f, 0.15f, 2f) };
            grid.SetSolids(new[] { belt }, 1);
            var ground = new LiveGround(grid, palette, 8192) { DepositsAtRepose = true, GrainsHoldGround = true };
            _made.Insert(0, ground); // (the ground before its grid)
            return ground;
        }

        /// <summary>The columns under the belt and a cell from it: x 9.5 … 10.5 m, z 7.5 … 12.5 m.</summary>
        private static bool Near(int x, int z) => x >= 19 && x <= 21 && z >= 15 && z <= 25;

        private static float[] Levels(VoxelGrid g)
        {
            var levels = new float[g.SizeX * g.SizeZ];
            for (var z = 0; z < g.SizeZ; z++)
            for (var x = 0; x < g.SizeX; x++)
                levels[z * g.SizeX + x] = VoxelGrid.ColumnLevel(g.Density, g.SizeX, g.SizeY, g.SizeZ, x, z, 12, 8);
            return levels;
        }

        /// <summary>The most any column under the belt or a cell from it rose (m), and where.</summary>
        private static float Rise(VoxelGrid g, float[] before, out string where)
        {
            var now = Levels(g);
            var worst = 0f;
            where = "-";
            for (var z = 0; z < g.SizeZ; z++)
            for (var x = 0; x < g.SizeX; x++)
            {
                if (!Near(x, z)) continue;
                var rise = (now[z * g.SizeX + x] - before[z * g.SizeX + x]) * g.VoxelSize;
                if (rise <= worst) continue;
                worst = rise;
                where = $"column ({x}, {z})";
            }

            return worst;
        }

        /// <summary>Density units of ground in the columns 1.5 m beside the belt on its +x side, beyond a cell from it.</summary>
        private static long Beyond(VoxelGrid g)
        {
            long units = 0;
            for (var z = 15; z <= 25; z++)
            for (var x = 22; x <= 24; x++)
            for (var y = 0; y < g.SizeY; y++)
                units += g.Density[g.Index(x, y, z)];
            return units;
        }

        /// <summary>Clods lying (not on the belt's top) in the columns under it or a cell from it.</summary>
        private static int Leaning(GranularSolver grains)
        {
            var n = 0;
            for (var i = 0; i < grains.Count; i++)
            {
                var p = grains.Particles[i];
                if (p.Dead != 0 || p.Kind != GranularSolver.Mass || p.Position.y > 6.3f) continue;
                if (Near((int)math.round(p.Position.x / 0.5f), (int)math.round(p.Position.z / 0.5f))) n++;
            }

            return n;
        }

        /// <summary>
        /// Clods thrown against a belt's side lean on it and stay clods; those further off go into the ground. The ground
        /// under the belt and a cell from it does not rise: it was laid at its angle in under it, and drawn up under its
        /// edge with the heap against its side, until physics lifted the belt off (a TNT blast 8 m off, 17.12). Taken away,
        /// what leaned on it goes into the ground where it lies.
        /// </summary>
        [Test]
        public void ClodsThrownAgainstABox_LeanOnIt_AndTheGroundUnderItDoesNotRise()
        {
            var ground = Flat(_palette, out _);
            var g = ground.Grid;
            var before = Levels(g);
            var beyond = Beyond(g);
            Assert.Less(ground.Grains.EmitVolume(new Vector3(10.75f, 6.9f, 10f), new Vector3(0.3f, 0.4f, 1.5f), Vector3.zero, 0.1f, Soil, 255 * 6, 0, 0), 255);
            for (var t = 0f; t < 8f; t += Frame) ground.Step(Frame);
            var rise = Rise(g, before, out var where);
            var leaning = Leaning(ground.Grains);
            var report = $"the ground under it rose {rise:F3} m at most ({where}); {leaning} clods lean on it; " +
                         $"{(Beyond(g) - beyond) / 255f:F2} cells of ground went in beside it";
            Assert.Less(rise, 0.005f, "the ground under the belt and a cell from it did not rise: " + report);
            Assert.Greater(leaning, 5, "the clods against its side lean on it: " + report);
            Assert.Greater(Beyond(g) - beyond, 255, "those further off went into the ground: " + report);
            Assert.AreEqual(ground.Grains.Count, ground.Grains.HeldCount, "every clod left is held, lying against it — the ground is at rest: " + report);

            g.SetSolids(null, 0);
            for (var t = 0f; t < 4f; t += Frame) ground.Step(Frame);
            Assert.AreEqual(0, Leaning(ground.Grains), "with the belt gone, what leaned on it went into the ground");
            Assert.Greater(Rise(g, before, out _), 0.05f, "where it lay");
        }

        /// <summary>Ground laid at its angle beside a belt runs down away from it, not in under it.</summary>
        [Test]
        public void GroundLaidAtItsAngleBesideABox_DoesNotRunInUnderIt()
        {
            var ground = Flat(_palette, out _);
            var g = ground.Grid;
            var before = Levels(g);
            // The column 0.58 m off its −x side: of its four neighbours, all as low, the ground runs first to the one at
            // x + 1 — a cell from the belt.
            var cell = g.Index(18, 12, 20);
            var left = VoxelEditor.DepositAtRepose(g, _palette.Granular, math.tan(math.radians(34f)), cell, Soil, 255 * 8, _touched);
            var rise = Rise(g, before, out var where);
            Assert.AreEqual(0, left, "it all found room");
            Assert.Less(rise, 0.005f, $"none ran in under the belt or a cell from it (rose {rise:F3} m at {where})");
        }

        /// <summary>A loose step beside a belt slides and creeps down away from it, never in under it.</summary>
        [Test]
        public void LooseGroundBesideABox_DoesNotSlideInUnderIt()
        {
            var ground = Flat(_palette, out _);
            var g = ground.Grid;
            var before = Levels(g);
            for (var z = 16; z <= 24; z++)
            for (var x = 22; x <= 23; x++)
            for (var y = 12; y <= 14; y++)
            {
                var i = g.Index(x, y, z);
                g.Density[i] = 255;
                g.Material[i] = Soil;
                g.Loose[i] = 1;
            }

            ground.Soil.ActivateRegion(new Vector3Int(20, 10, 14), new Vector3Int(25, 16, 26));
            for (var t = 0f; t < 6f; t += Frame) ground.Step(Frame);
            var rise = Rise(g, before, out var where);
            Assert.Less(rise, 0.005f, $"none crept or slid in under the belt or a cell from it (rose {rise:F3} m at {where}); " +
                                      $"{Leaning(ground.Grains)} clods lean on it");
        }

        /// <summary>
        /// Ground a belt held back slides in where it was when the belt lets it go — taken away, moved off, lifted — though
        /// nothing else in the field moves. (The soil looked at the columns a box let go of only inside its step, and a host
        /// steps the soil only while some of it is awake: a bank at rest against a belt that went stood there as a wall
        /// until some other ground moved.)
        /// </summary>
        [TestCase("taken away")]
        [TestCase("moved off")]
        [TestCase("lifted")]
        public void GroundABoxHeldBack_Slides_WhenTheBoxLetsItGo(string how)
        {
            var ground = Flat(_palette, out var belt);
            var g = ground.Grid;
            var soil = ground.Soil; // (alone: no grains thrown off, none left lying against the belt)
            var time = 0f;
            void Run(float seconds) // as a host runs it: a tick while some of it is awake
            {
                for (var t = 0f; t < seconds; t += 1f / LiveGround.SoilRate)
                {
                    time += 1f / LiveGround.SoilRate;
                    if (soil.ActiveCount > 0) soil.Step(time, null);
                }
            }

            // A loose bank against the belt's side, 2.5 m high: it slides away from the belt and stands at the columns the
            // belt bounds (under it, and a cell from it).
            for (var z = 16; z <= 24; z++)
            for (var x = 22; x <= 24; x++)
            for (var y = 12; y <= 16; y++)
            {
                var i = g.Index(x, y, z);
                g.Density[i] = 255;
                g.Material[i] = Soil;
                g.Loose[i] = 1;
            }

            soil.ActivateRegion(new Vector3Int(20, 10, 14), new Vector3Int(27, 18, 26));
            Run(30f);
            Assert.AreEqual(0, soil.ActiveCount, "(the bank came to rest)");
            var before = Levels(g);
            var standing = (before[20 * g.SizeX + 22] - before[20 * g.SizeX + 21]) * g.VoxelSize;
            Assert.Greater(standing, 0.5f, $"(the belt held the bank back: it stands {standing:F2} m over the column beside it)");

            var moved = belt;
            if (how == "moved off") moved.Center.x = 4f;
            if (how == "lifted") moved.Center.y += 2f;
            g.SetSolids(how == "taken away" ? null : new[] { moved }, how == "taken away" ? 0 : 1);
            Run(4f);
            var rise = Rise(g, before, out var where);
            Assert.Greater(rise, 0.25f, $"the bank slid in where the belt held it back ({how}): the columns there rose {rise:F2} m at most ({where})");
        }

        /// <summary>
        /// A belt let down onto clods lying on the floor (a layer of them, lower than it is tall) pushes them out of its body
        /// to its sides. (Clods lying higher than its top stay on it, as on a plank pushed into a heap.)
        /// </summary>
        [Test]
        public void ABoxLaidOverLyingClods_PushesThemOut()
        {
            _solver.AbsorbDelay = new Vector2(60f, 60f); // (they lie on: none goes into the ground while it is tried)
            Assert.Less(_solver.EmitVolume(new Vector3(8f, FloorTop + 0.15f, 8f), new Vector3(0.4f, 0.04f, 1.8f), Vector3.zero, 0.05f, Soil, 255, 0, 0), 255);
            var none = 0;
            Run(3f, null, ref none);
            var box = Belt(8f, 8f);
            var before = Inside(box);
            Assert.Greater(before, 10, "(clods lie where the belt is laid)");
            var inside = 0;
            Run(1f, box, ref inside);
            var after = Inside(box);
            Run(2f, box, ref inside);
            var report = $"{Grains()} clods; {before} inside it as it was laid, {after} a second later, {Inside(box)} after three, " +
                         $"{OnTop(box)} on its top";
            Assert.AreEqual(0, Inside(box), "they were pushed out of it: " + report);
            Assert.Less(after, before / 3, "most of them within a second: " + report);
            // (Out through the nearest face, they came out on its top — a belt is thinner than it is wide — and rode off on it.)
            Assert.AreEqual(0, OnTop(box), "out to its sides, as a belt let down onto them squeezes them: " + report);
        }
    }
}
